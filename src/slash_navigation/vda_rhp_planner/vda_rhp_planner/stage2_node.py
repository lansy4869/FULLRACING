"""Fail-closed ROS 2 adapter for the Stage 2 local reference pipeline.

Stage 2 remains a current-scan controller.  It extracts a local corridor from
one ``LaserScan``, applies the paper-compatible minimum-curvature schedule,
profiles speed from the hash-bound vehicle contract, and tracks the resulting
``base_link`` trajectory.  Odometry contributes only its stamped forward
speed; pose, map, TF, ground truth, centreline, and raceline data are not
controller inputs.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path as FilePath

from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import LaserScan

from vda_rhp_core.models import Trajectory
from vda_rhp_core.pure_pursuit import (
    PurePursuitCommand,
    track_trajectory,
)
from vda_rhp_core.reference_pipeline import (
    CurrentScanReferencePipeline,
    ReferencePipelineConfig,
    ReferencePipelineResult,
)
from vda_rhp_core.scan_geometry import (
    CurrentScanLocalMap,
    extract_current_scan_local_map,
)
from vda_rhp_core.vehicle_contract import (
    VehicleContract,
    load_vehicle_contract,
)
from vda_rhp_planner.stage1_node import (
    COMMAND_TOPIC,
    FORBIDDEN_COMMAND_TOPICS,
    FORBIDDEN_CONTROLLER_INPUT_TOPICS,
    ODOM_TOPIC,
    SCAN_QOS_DEPTH,
    SCAN_QOS_RELIABILITY,
    SCAN_TOPIC,
    EXPECTED_SCAN_FRAME_ID,
    CommandSupervisor,
    OdomSpeedSample,
    SourceStamp,
    Stage1Settings,
    _assign_source_stamp,
    odometry_message_to_sample,
    require_wall_time_parameter,
    scan_message_to_frame,
    validate_output_topic,
)


PATH_TOPIC = "/vda_rhp/stage2_reference"
SUBSCRIPTION_TOPICS = (SCAN_TOPIC, ODOM_TOPIC)
OUTPUT_TOPICS = (COMMAND_TOPIC, PATH_TOPIC)
EXPECTED_VEHICLE_CONTRACT_SHA256 = (
    "ac5b5a12d6452c08e65155e42f9ef03f"
    "a6ca3df09493d031d0c3d84e9c7c13c7"
)
_PACKAGE_NAME = "vda_rhp_planner"
_VEHICLE_RESOURCE = FilePath("config") / "vehicle.yaml"
_TIME_TOLERANCE_S = 1.0e-9
_CLEARANCE_TOLERANCE_M = 1.0e-9


def _require_finite(description, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))
    return float(value)


def _require_positive(description, value):
    result = _require_finite(description, value)
    if result <= 0.0:
        raise ValueError("{} must be positive".format(description))
    return result


def _require_nonnegative(description, value):
    result = _require_finite(description, value)
    if result < 0.0:
        raise ValueError("{} must be non-negative".format(description))
    return result


@dataclass(frozen=True)
class Stage2Settings:
    """Non-vehicle Stage 2 policy values, frozen to the low-speed gate."""

    maximum_speed_mps: float = 1.0
    lookahead_m: float = 1.2
    minimum_horizon_m: float = 0.75
    minimum_lookahead_m: float = 0.55
    horizon_reserve_m: float = 0.10
    scan_stale_timeout_s: float = 0.20
    odom_stale_timeout_s: float = 0.20
    watchdog_period_s: float = 0.05
    nominal_track_width_m: float = 1.8
    resample_step_m: float = 0.25
    minimum_segments: int = 3
    optimizer_safety_margin_m: float = 0.05
    expected_scan_frame_id: str = EXPECTED_SCAN_FRAME_ID

    def __post_init__(self):
        for description, value in (
            ("maximum speed", self.maximum_speed_mps),
            ("lookahead", self.lookahead_m),
            ("minimum horizon", self.minimum_horizon_m),
            ("minimum lookahead", self.minimum_lookahead_m),
            ("horizon reserve", self.horizon_reserve_m),
            ("scan stale timeout", self.scan_stale_timeout_s),
            ("odometry stale timeout", self.odom_stale_timeout_s),
            ("watchdog period", self.watchdog_period_s),
            ("nominal track width", self.nominal_track_width_m),
            ("resample step", self.resample_step_m),
        ):
            _require_positive(description, value)
        _require_nonnegative(
            "optimizer safety margin", self.optimizer_safety_margin_m
        )
        if self.minimum_lookahead_m > self.lookahead_m:
            raise ValueError(
                "minimum lookahead must not exceed nominal lookahead"
            )
        if (
            self.minimum_horizon_m
            < self.minimum_lookahead_m + self.horizon_reserve_m
        ):
            raise ValueError(
                "minimum horizon must cover lookahead and horizon reserve"
            )
        if (
            isinstance(self.minimum_segments, bool)
            or not isinstance(self.minimum_segments, Integral)
            or self.minimum_segments <= 0
        ):
            raise ValueError("minimum segments must be a positive integer")
        if self.expected_scan_frame_id != EXPECTED_SCAN_FRAME_ID:
            raise ValueError("expected scan frame must remain laser")

    def controller_settings(self, contract):
        """Bind Stage 1's proven supervisor/tracker shell to one contract."""

        if not isinstance(contract, VehicleContract):
            raise ValueError("vehicle contract must be a VehicleContract")
        if self.maximum_speed_mps > contract.hardware_speed_limit_mps:
            raise ValueError(
                "Stage 2 maximum speed exceeds the vehicle contract"
            )
        return Stage1Settings(
            target_speed_mps=self.maximum_speed_mps,
            lookahead_m=self.lookahead_m,
            wheelbase_m=contract.wheelbase_m,
            maximum_steering_rad=contract.maximum_angle_rad,
            maximum_steering_rate_radps=contract.maximum_rate_radps,
            minimum_horizon_m=self.minimum_horizon_m,
            minimum_lookahead_m=self.minimum_lookahead_m,
            horizon_reserve_m=self.horizon_reserve_m,
            scan_stale_timeout_s=self.scan_stale_timeout_s,
            odom_stale_timeout_s=self.odom_stale_timeout_s,
            brake_deceleration_mps2=(
                contract.conservative_brake_deceleration_mps2
            ),
            watchdog_period_s=self.watchdog_period_s,
            laser_x_offset_m=contract.laser_x_offset_m,
            nominal_track_width_m=self.nominal_track_width_m,
            resample_step_m=self.resample_step_m,
            minimum_segments=self.minimum_segments,
            expected_scan_frame_id=self.expected_scan_frame_id,
        )


@dataclass(frozen=True)
class Stage2Plan:
    """One fully checked current-scan trajectory and tracking command."""

    local_map: CurrentScanLocalMap
    pipeline_result: ReferencePipelineResult
    command: PurePursuitCommand

    def __post_init__(self):
        if not isinstance(self.local_map, CurrentScanLocalMap):
            raise ValueError("Stage 2 plan local map is invalid")
        if not isinstance(self.pipeline_result, ReferencePipelineResult):
            raise ValueError("Stage 2 pipeline result is invalid")
        if not isinstance(self.command, PurePursuitCommand):
            raise ValueError("Stage 2 tracking command is invalid")


def resolve_vehicle_contract_path(configured_path="", share_resolver=None):
    """Resolve the installed default while preserving explicit-path checks."""

    if not isinstance(configured_path, str):
        raise ValueError("vehicle contract path must be a string")
    stripped = configured_path.strip()
    if stripped:
        return FilePath(stripped)

    resolver = share_resolver or get_package_share_directory
    try:
        share_path = FilePath(resolver(_PACKAGE_NAME))
        # ``--symlink-install`` makes package data a symlink.  Resolve only this
        # trusted, ament-discovered default before the hardened loader opens it;
        # an explicitly configured symlink is still rejected by that loader.
        return (share_path / _VEHICLE_RESOURCE).resolve(strict=True)
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(
            "installed Stage 2 vehicle contract is unavailable"
        ) from error


def load_hash_bound_vehicle_contract(configured_path="", share_resolver=None):
    """Load exactly the frozen vehicle.yaml contents from a chosen location."""

    path = resolve_vehicle_contract_path(configured_path, share_resolver)
    return load_vehicle_contract(
        path,
        expected_sha256=EXPECTED_VEHICLE_CONTRACT_SHA256,
    )


def require_fresh_odom_forward_speed(
    sample,
    received_at_s,
    now_s,
    maximum_age_s,
    hardware_speed_limit_mps,
):
    """Return the sole admitted odometry scalar or reject the whole sample."""

    if not isinstance(sample, OdomSpeedSample):
        raise ValueError("odometry sample must be OdomSpeedSample")
    received = _require_nonnegative(
        "odometry receipt time", received_at_s
    )
    now = _require_nonnegative("controller time", now_s)
    maximum_age = _require_positive("odometry maximum age", maximum_age_s)
    hardware_limit = _require_positive(
        "hardware speed limit", hardware_speed_limit_mps
    )
    speed = _require_nonnegative(
        "odometry forward speed", sample.forward_speed_mps
    )
    if speed > hardware_limit + _TIME_TOLERANCE_S:
        raise ValueError("odometry forward speed exceeds the vehicle contract")
    if not CommandSupervisor._fresh(
        now,
        sample.source_stamp,
        received,
        maximum_age,
    ):
        raise ValueError("odometry source or receipt time is stale")
    return speed


def build_stage2_plan(
    local_map,
    initial_speed_mps,
    pipeline,
    tracker_config,
    minimum_clearance_m,
):
    """Optimize, profile, and track one already extracted current-scan map."""

    if not isinstance(local_map, CurrentScanLocalMap):
        raise ValueError("Stage 2 requires a CurrentScanLocalMap")
    result = pipeline.build(local_map, initial_speed_mps=initial_speed_mps)
    if not isinstance(result, ReferencePipelineResult):
        raise ValueError("Stage 2 pipeline returned an invalid result")
    both_sides_directly_observed = bool(
        local_map.left_directly_observed
        and local_map.right_directly_observed
    )
    command = track_trajectory(
        result.trajectory,
        tracker_config,
        minimum_clearance_m=minimum_clearance_m,
        both_sides_directly_observed=both_sides_directly_observed,
    )
    return Stage2Plan(local_map, result, command)


def trajectory_to_path_message(
    trajectory,
    source_stamp,
    minimum_clearance_m,
):
    """Convert only a scan-bound, clearance-proven trajectory to RViz Path."""

    if not isinstance(trajectory, Trajectory):
        raise ValueError("reference Path requires a Trajectory")
    if not isinstance(source_stamp, SourceStamp):
        raise ValueError("reference Path source stamp must be a SourceStamp")
    required_clearance = _require_positive(
        "minimum trajectory clearance", minimum_clearance_m
    )
    if trajectory.frame_id != "base_link":
        raise ValueError("reference trajectory must use base_link")
    if trajectory.reference_stamp_s != source_stamp.seconds:
        raise ValueError("reference trajectory is not bound to the scan stamp")
    if (
        trajectory.minimum_clearance_m + _CLEARANCE_TOLERANCE_M
        < required_clearance
    ):
        raise ValueError("reference trajectory clearance is below contract")
    if len(trajectory.samples) < 3:
        raise ValueError("reference trajectory has too few samples")

    path = Path()
    path.header.frame_id = "base_link"
    _assign_source_stamp(path.header.stamp, source_stamp)
    for sample in trajectory.samples:
        pose = PoseStamped()
        pose.header.frame_id = "base_link"
        _assign_source_stamp(pose.header.stamp, source_stamp)
        pose.pose.position.x = float(sample.x_m)
        pose.pose.position.y = float(sample.y_m)
        pose.pose.orientation.z = math.sin(0.5 * sample.yaw_rad)
        pose.pose.orientation.w = math.cos(0.5 * sample.yaw_rad)
        path.poses.append(pose)
    return path


class Stage2Node(Node):
    """ROS boundary for the current-scan minimum-curvature reference."""

    def __init__(self):
        super().__init__("vda_rhp_stage2")
        require_wall_time_parameter(self)
        defaults = Stage2Settings()
        output_topic = self.declare_parameter(
            "output_topic", COMMAND_TOPIC
        ).value
        validate_output_topic(output_topic)
        contract_path = self.declare_parameter(
            "vehicle_contract_path", ""
        ).value
        self._vehicle_contract = load_hash_bound_vehicle_contract(
            contract_path
        )
        settings = Stage2Settings(
            maximum_speed_mps=self.declare_parameter(
                "maximum_speed_mps", defaults.maximum_speed_mps
            ).value,
            lookahead_m=self.declare_parameter(
                "lookahead_m", defaults.lookahead_m
            ).value,
            minimum_horizon_m=self.declare_parameter(
                "minimum_horizon_m", defaults.minimum_horizon_m
            ).value,
            minimum_lookahead_m=self.declare_parameter(
                "minimum_lookahead_m", defaults.minimum_lookahead_m
            ).value,
            horizon_reserve_m=self.declare_parameter(
                "horizon_reserve_m", defaults.horizon_reserve_m
            ).value,
            scan_stale_timeout_s=self.declare_parameter(
                "scan_stale_timeout_s", defaults.scan_stale_timeout_s
            ).value,
            odom_stale_timeout_s=self.declare_parameter(
                "odom_stale_timeout_s", defaults.odom_stale_timeout_s
            ).value,
            watchdog_period_s=self.declare_parameter(
                "watchdog_period_s", defaults.watchdog_period_s
            ).value,
            nominal_track_width_m=self.declare_parameter(
                "nominal_track_width_m", defaults.nominal_track_width_m
            ).value,
            resample_step_m=self.declare_parameter(
                "resample_step_m", defaults.resample_step_m
            ).value,
            minimum_segments=self.declare_parameter(
                "minimum_segments", defaults.minimum_segments
            ).value,
            optimizer_safety_margin_m=self.declare_parameter(
                "optimizer_safety_margin_m",
                defaults.optimizer_safety_margin_m,
            ).value,
            expected_scan_frame_id=self.declare_parameter(
                "expected_scan_frame_id", defaults.expected_scan_frame_id
            ).value,
        )
        self._settings = settings
        self._controller_settings = settings.controller_settings(
            self._vehicle_contract
        )
        self._scan_geometry_config = (
            self._controller_settings.scan_geometry_config()
        )
        self._tracker_config = (
            self._controller_settings.pure_pursuit_config()
        )
        self._pipeline = CurrentScanReferencePipeline(
            self._vehicle_contract,
            ReferencePipelineConfig(
                maximum_speed_mps=settings.maximum_speed_mps,
                optimizer_safety_margin_m=(
                    settings.optimizer_safety_margin_m
                ),
            ),
        )
        self._supervisor = CommandSupervisor(self._controller_settings)
        self._latest_odom_sample = None
        self._latest_odom_received_at_s = None

        self._command_publisher = self.create_publisher(
            AckermannDriveStamped, output_topic, 1
        )
        validate_output_topic(self._command_publisher.topic_name)
        self._path_publisher = self.create_publisher(Path, PATH_TOPIC, 1)
        if self._path_publisher.topic_name != PATH_TOPIC:
            raise ValueError("Stage 2 reference Path must remain output-only")

        scan_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=SCAN_QOS_DEPTH,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        odom_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self._scan_subscription = self.create_subscription(
            LaserScan, SCAN_TOPIC, self._scan_callback, scan_qos
        )
        self._odom_subscription = self.create_subscription(
            Odometry, ODOM_TOPIC, self._odom_callback, odom_qos
        )
        resolved_inputs = (
            self._scan_subscription.topic_name,
            self._odom_subscription.topic_name,
        )
        if resolved_inputs != SUBSCRIPTION_TOPICS:
            raise ValueError(
                "Stage 2 subscriptions must remain exactly scan and odometry"
            )
        self._watchdog_timer = self.create_timer(
            settings.watchdog_period_s, self._watchdog_callback
        )

    def _now_s(self):
        return 1.0e-9 * float(self.get_clock().now().nanoseconds)

    def _odom_callback(self, message):
        received_at_s = self._now_s()
        try:
            sample = odometry_message_to_sample(message)
            _require_nonnegative(
                "odometry forward speed", sample.forward_speed_mps
            )
            if (
                sample.forward_speed_mps
                > self._vehicle_contract.hardware_speed_limit_mps
                + _TIME_TOLERANCE_S
            ):
                raise ValueError(
                    "odometry forward speed exceeds the vehicle contract"
                )
            self._latest_odom_sample = sample
            self._latest_odom_received_at_s = received_at_s
            self._supervisor.observe_odom(sample, received_at_s)
        except Exception as error:  # Invalid odometry revokes authorization.
            self._latest_odom_sample = None
            self._latest_odom_received_at_s = None
            self._supervisor.invalidate_odom()
            self.get_logger().warning(
                "Stage 2 rejected odometry: {}".format(error),
                throttle_duration_sec=1.0,
            )
        self._publish_supervised_command(self._now_s())

    def _scan_callback(self, message):
        received_at_s = self._now_s()
        source_stamp = None
        try:
            frame, source_stamp = scan_message_to_frame(
                message, self._settings.expected_scan_frame_id
            )
            initial_speed_mps = require_fresh_odom_forward_speed(
                self._latest_odom_sample,
                self._latest_odom_received_at_s,
                received_at_s,
                self._settings.odom_stale_timeout_s,
                self._vehicle_contract.hardware_speed_limit_mps,
            )
            local_map = extract_current_scan_local_map(
                frame, self._scan_geometry_config
            )
            plan = build_stage2_plan(
                local_map,
                initial_speed_mps,
                self._pipeline,
                self._tracker_config,
                self._vehicle_contract.minimum_footprint_clearance_m,
            )
            path_message = trajectory_to_path_message(
                plan.pipeline_result.trajectory,
                source_stamp,
                self._vehicle_contract.minimum_footprint_clearance_m,
            )
            self._supervisor.accept_scan(
                plan.command.speed_mps,
                plan.command.steering_rad,
                source_stamp,
                received_at_s,
            )
            self._path_publisher.publish(path_message)
        except Exception as error:  # Every pipeline/tracking failure brakes.
            self._supervisor.reject_scan(source_stamp, received_at_s)
            self.get_logger().warning(
                "Stage 2 rejected scan: {}".format(error),
                throttle_duration_sec=1.0,
            )
        self._publish_supervised_command(self._now_s())

    def _watchdog_callback(self):
        self._publish_supervised_command(self._now_s())

    def _publish_supervised_command(self, now_s):
        output = self._supervisor.step(now_s)
        if output is None:
            return
        message = AckermannDriveStamped()
        message.header.frame_id = "base_link"
        _assign_source_stamp(message.header.stamp, output.source_stamp)
        message.drive.speed = float(output.speed_mps)
        message.drive.steering_angle = float(output.steering_rad)
        message.drive.steering_angle_velocity = float(
            output.steering_rate_radps
        )
        message.drive.jerk = 0.0
        if output.mode == "BRAKING":
            message.drive.acceleration = float(
                -self._controller_settings.brake_deceleration_mps2
            )
        else:
            message.drive.acceleration = 0.0
        self._command_publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Stage2Node()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


__all__ = (
    "SCAN_TOPIC",
    "ODOM_TOPIC",
    "COMMAND_TOPIC",
    "PATH_TOPIC",
    "SUBSCRIPTION_TOPICS",
    "OUTPUT_TOPICS",
    "FORBIDDEN_CONTROLLER_INPUT_TOPICS",
    "FORBIDDEN_COMMAND_TOPICS",
    "SCAN_QOS_RELIABILITY",
    "SCAN_QOS_DEPTH",
    "EXPECTED_VEHICLE_CONTRACT_SHA256",
    "SourceStamp",
    "OdomSpeedSample",
    "Stage2Settings",
    "Stage2Plan",
    "CommandSupervisor",
    "scan_message_to_frame",
    "odometry_message_to_sample",
    "resolve_vehicle_contract_path",
    "load_hash_bound_vehicle_contract",
    "require_fresh_odom_forward_speed",
    "build_stage2_plan",
    "trajectory_to_path_message",
    "validate_output_topic",
    "Stage2Node",
    "main",
)
