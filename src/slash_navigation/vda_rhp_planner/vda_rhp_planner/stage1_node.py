"""Fail-closed ROS 2 adapter for the Stage 1 mapless planner.

The controller derives every command from one current ``LaserScan``.  Odometry
is used only for its stamped forward speed and freshness; no odometry pose,
map, TF, ground-truth, centreline, or raceline enters the planning path.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import LaserScan

from vda_rhp_core.pure_pursuit import PurePursuitConfig, track_local_map
from vda_rhp_core.scan_geometry import (
    CurrentScanLocalMap,
    LaserScanFrame,
    ScanGeometryConfig,
    extract_current_scan_local_map,
)


SCAN_TOPIC = "/scan"
ODOM_TOPIC = "/odom"
COMMAND_TOPIC = "/drive_vda_shadow"
PATH_TOPIC = "/vda_rhp/stage1_local_path"

SUBSCRIPTION_TOPICS = (SCAN_TOPIC, ODOM_TOPIC)
OUTPUT_TOPICS = (COMMAND_TOPIC, PATH_TOPIC)
FORBIDDEN_CONTROLLER_INPUT_TOPICS = (
    "/map",
    "/tf",
    "/tf_static",
    "/clock",
    "/ground_truth",
    "/ego_racecar/odom",
    "/centerline",
    "/centreline",
    "/raceline",
    "/racerline",
)
FORBIDDEN_COMMAND_TOPICS = ("/drive", "/drive_sim")

SCAN_QOS_RELIABILITY = "BEST_EFFORT"
SCAN_QOS_DEPTH = 1
EXPECTED_SCAN_FRAME_ID = "laser"
_TIME_TOLERANCE_S = 1.0e-9


def _require_finite(description, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))


def _require_positive(description, value):
    _require_finite(description, value)
    if value <= 0.0:
        raise ValueError("{} must be positive".format(description))


def _require_nonnegative(description, value):
    _require_finite(description, value)
    if value < 0.0:
        raise ValueError("{} must be non-negative".format(description))


@dataclass(frozen=True)
class SourceStamp:
    """An exact ROS source timestamp, retained without float roundoff."""

    sec: int
    nanosec: int

    def __post_init__(self):
        if (
            isinstance(self.sec, bool)
            or not isinstance(self.sec, Integral)
            or self.sec < 0
        ):
            raise ValueError("stamp seconds must be a non-negative integer")
        if (
            isinstance(self.nanosec, bool)
            or not isinstance(self.nanosec, Integral)
            or not 0 <= self.nanosec < 1_000_000_000
        ):
            raise ValueError(
                "stamp nanoseconds must be an integer below one second"
            )
        object.__setattr__(self, "sec", int(self.sec))
        object.__setattr__(self, "nanosec", int(self.nanosec))

    @property
    def seconds(self):
        return float(self.sec) + 1.0e-9 * float(self.nanosec)


@dataclass(frozen=True)
class OdomSpeedSample:
    """The only odometry fields admitted to the Stage 1 controller."""

    source_stamp: SourceStamp
    forward_speed_mps: float

    def __post_init__(self):
        if not isinstance(self.source_stamp, SourceStamp):
            raise ValueError("odometry source stamp must be a SourceStamp")
        _require_finite("odometry forward speed", self.forward_speed_mps)


@dataclass(frozen=True)
class Stage1Settings:
    """Frozen low-speed defaults and safety bounds for Stage 1."""

    target_speed_mps: float = 0.9
    lookahead_m: float = 1.2
    wheelbase_m: float = 0.25
    maximum_steering_rad: float = 0.42
    maximum_steering_rate_radps: float = 1.40
    minimum_horizon_m: float = 0.75
    minimum_lookahead_m: float = 0.55
    horizon_reserve_m: float = 0.10
    scan_stale_timeout_s: float = 0.20
    odom_stale_timeout_s: float = 0.20
    brake_deceleration_mps2: float = 5.0
    watchdog_period_s: float = 0.05
    laser_x_offset_m: float = 0.12
    nominal_track_width_m: float = 1.8
    resample_step_m: float = 0.25
    minimum_segments: int = 3
    expected_scan_frame_id: str = EXPECTED_SCAN_FRAME_ID

    def __post_init__(self):
        for description, value in (
            ("target speed", self.target_speed_mps),
            ("lookahead", self.lookahead_m),
            ("wheelbase", self.wheelbase_m),
            ("maximum steering", self.maximum_steering_rad),
            ("maximum steering rate", self.maximum_steering_rate_radps),
            ("minimum horizon", self.minimum_horizon_m),
            ("minimum lookahead", self.minimum_lookahead_m),
            ("horizon reserve", self.horizon_reserve_m),
            ("scan stale timeout", self.scan_stale_timeout_s),
            ("odometry stale timeout", self.odom_stale_timeout_s),
            ("brake deceleration", self.brake_deceleration_mps2),
            ("watchdog period", self.watchdog_period_s),
            ("nominal track width", self.nominal_track_width_m),
            ("resample step", self.resample_step_m),
        ):
            _require_positive(description, value)
        _require_nonnegative("laser x offset", self.laser_x_offset_m)
        if (
            isinstance(self.minimum_segments, bool)
            or not isinstance(self.minimum_segments, Integral)
            or self.minimum_segments <= 0
        ):
            raise ValueError("minimum segments must be a positive integer")
        if self.expected_scan_frame_id != EXPECTED_SCAN_FRAME_ID:
            raise ValueError("expected scan frame must remain laser")

    def scan_geometry_config(self):
        return ScanGeometryConfig(
            laser_x_offset_m=self.laser_x_offset_m,
            nominal_track_width_m=self.nominal_track_width_m,
            resample_step_m=self.resample_step_m,
            minimum_segments=self.minimum_segments,
        )

    def pure_pursuit_config(self):
        return PurePursuitConfig(
            wheelbase_m=self.wheelbase_m,
            lookahead_m=self.lookahead_m,
            target_speed_mps=self.target_speed_mps,
            maximum_steering_rad=self.maximum_steering_rad,
            minimum_horizon_m=self.minimum_horizon_m,
            minimum_lookahead_m=self.minimum_lookahead_m,
            horizon_reserve_m=self.horizon_reserve_m,
        )


@dataclass(frozen=True)
class SupervisedCommand:
    """One finite command selected by the ROS-free safety supervisor."""

    speed_mps: float
    steering_rad: float
    steering_rate_radps: float
    source_stamp: SourceStamp
    emitted_at_s: float
    mode: str

    def __post_init__(self):
        _require_nonnegative("supervised speed", self.speed_mps)
        _require_finite("supervised steering", self.steering_rad)
        _require_nonnegative(
            "supervised steering rate", self.steering_rate_radps
        )
        _require_nonnegative("command emission time", self.emitted_at_s)
        if not isinstance(self.source_stamp, SourceStamp):
            raise ValueError("command source stamp must be a SourceStamp")
        if self.mode not in ("TRACKING", "BRAKING", "STOPPED"):
            raise ValueError("command mode is invalid")


def validate_output_topic(topic):
    """Reject every command destination except the private shadow topic."""

    if topic != COMMAND_TOPIC:
        raise ValueError(
            "Stage 1 command output must remain on the private shadow topic"
        )
    return topic


def require_wall_time_parameter(node):
    """Forbid the implicit ``/clock`` subscription created by sim time."""

    try:
        use_sim_time = node.get_parameter("use_sim_time").value
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("use_sim_time parameter is unavailable") from error
    if not isinstance(use_sim_time, bool):
        raise ValueError("use_sim_time must be a boolean")
    if use_sim_time:
        raise ValueError("use_sim_time must remain false")
    return False


def _source_stamp_from_message(message):
    try:
        stamp = message.header.stamp
        return SourceStamp(stamp.sec, stamp.nanosec)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("message has an invalid source stamp") from error


def scan_message_to_frame(
    message, expected_frame_id=EXPECTED_SCAN_FRAME_ID
):
    """Snapshot one LaserScan using all angular and range metadata as sent."""

    if expected_frame_id != EXPECTED_SCAN_FRAME_ID:
        raise ValueError("expected scan frame must remain laser")
    source_stamp = _source_stamp_from_message(message)
    try:
        frame_id = message.header.frame_id
    except AttributeError as error:
        raise ValueError("LaserScan message metadata is invalid") from error
    if frame_id != expected_frame_id:
        raise ValueError("LaserScan frame_id must be laser")
    try:
        frame = LaserScanFrame(
            ranges=tuple(message.ranges),
            angle_min_rad=message.angle_min,
            angle_increment_rad=message.angle_increment,
            range_min_m=message.range_min,
            range_max_m=message.range_max,
            stamp_s=source_stamp.seconds,
            frame_id=frame_id,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("LaserScan message metadata is invalid") from error
    return frame, source_stamp


def odometry_message_to_sample(message):
    """Extract only stamped forward speed; deliberately never touch pose."""

    source_stamp = _source_stamp_from_message(message)
    try:
        forward_speed_mps = message.twist.twist.linear.x
    except (AttributeError, TypeError) as error:
        raise ValueError("Odometry message has no forward speed") from error
    return OdomSpeedSample(source_stamp, forward_speed_mps)


def _assign_source_stamp(message_stamp, source_stamp):
    message_stamp.sec = source_stamp.sec
    message_stamp.nanosec = source_stamp.nanosec


def local_map_to_path_message(local_map, source_stamp):
    """Convert the extracted centreline to an output-only RViz Path."""

    if not isinstance(local_map, CurrentScanLocalMap):
        raise ValueError("local path requires a CurrentScanLocalMap")
    if not isinstance(source_stamp, SourceStamp):
        raise ValueError("local path source stamp must be a SourceStamp")

    path = Path()
    path.header.frame_id = "base_link"
    _assign_source_stamp(path.header.stamp, source_stamp)
    for segment in local_map.segments:
        pose = PoseStamped()
        pose.header.frame_id = "base_link"
        _assign_source_stamp(pose.header.stamp, source_stamp)
        pose.pose.position.x = float(segment.center.x)
        pose.pose.position.y = float(segment.center.y)
        pose.pose.orientation.w = 1.0
        path.poses.append(pose)
    return path


class CommandSupervisor:
    """Authorize fresh commands and ramp any failure to a finite zero."""

    def __init__(self, settings):
        if not isinstance(settings, Stage1Settings):
            raise ValueError("supervisor settings must be Stage1Settings")
        self._settings = settings
        self._scan_valid = False
        self._scan_source_stamp = None
        self._scan_received_at_s = None
        self._desired_speed_mps = 0.0
        self._desired_steering_rad = 0.0
        self._odom_sample = None
        self._odom_received_at_s = None
        self._last_output = None
        self._tracking_update_pending = False
        self._braking_active = False

    @property
    def last_output(self):
        """Return the immutable command most recently emitted/committed."""

        return self._last_output

    def observe_odom(self, sample, received_at_s):
        if not isinstance(sample, OdomSpeedSample):
            raise ValueError("odometry sample must be OdomSpeedSample")
        _require_nonnegative("odometry receipt time", received_at_s)
        self._odom_sample = sample
        self._odom_received_at_s = float(received_at_s)

    def invalidate_odom(self):
        self._odom_sample = None
        self._odom_received_at_s = None

    def accept_scan(
        self,
        speed_mps,
        steering_rad,
        source_stamp,
        received_at_s,
    ):
        _require_nonnegative("scan command speed", speed_mps)
        _require_finite("scan command steering", steering_rad)
        _require_nonnegative("scan receipt time", received_at_s)
        if not isinstance(source_stamp, SourceStamp):
            raise ValueError("scan source stamp must be a SourceStamp")
        if speed_mps > self._settings.target_speed_mps + 1.0e-12:
            raise ValueError("scan command speed exceeds the Stage 1 bound")
        if (
            abs(steering_rad)
            > self._settings.maximum_steering_rad + 1.0e-12
        ):
            raise ValueError("scan command steering exceeds the Stage 1 bound")
        self._scan_source_stamp = source_stamp
        self._scan_received_at_s = float(received_at_s)
        self._desired_speed_mps = float(speed_mps)
        self._desired_steering_rad = float(steering_rad)
        self._scan_valid = True
        self._tracking_update_pending = True
        self._braking_active = False

    def preview_tracking_command(
        self,
        speed_mps,
        steering_rad,
        source_stamp,
        received_at_s,
        now_s,
    ):
        """Return the exact next tracking output without changing state."""

        _require_nonnegative("scan command speed", speed_mps)
        _require_finite("scan command steering", steering_rad)
        _require_nonnegative("scan receipt time", received_at_s)
        _require_nonnegative("supervisor time", now_s)
        speed = float(speed_mps)
        desired_steering = float(steering_rad)
        emitted_at_s = float(now_s)
        if not isinstance(source_stamp, SourceStamp):
            raise ValueError("scan source stamp must be a SourceStamp")
        if speed > self._settings.target_speed_mps + 1.0e-12:
            raise ValueError("scan command speed exceeds the Stage 1 bound")
        if (
            abs(desired_steering)
            > self._settings.maximum_steering_rad + 1.0e-12
        ):
            raise ValueError("scan command steering exceeds the Stage 1 bound")

        previous_steering_rad = 0.0
        elapsed_s = 0.0
        if self._last_output is not None:
            previous_steering_rad = self._last_output.steering_rad
            elapsed_s = max(
                0.0, emitted_at_s - self._last_output.emitted_at_s
            )
        maximum_change_rad = (
            self._settings.maximum_steering_rate_radps * elapsed_s
        )
        requested_change_rad = desired_steering - previous_steering_rad
        applied_change_rad = max(
            -maximum_change_rad,
            min(maximum_change_rad, requested_change_rad),
        )
        preview_steering_rad = previous_steering_rad + applied_change_rad
        steering_rate_radps = (
            abs(applied_change_rad) / elapsed_s
            if elapsed_s > _TIME_TOLERANCE_S
            else 0.0
        )
        return SupervisedCommand(
            speed_mps=speed,
            steering_rad=preview_steering_rad,
            steering_rate_radps=steering_rate_radps,
            source_stamp=source_stamp,
            emitted_at_s=emitted_at_s,
            mode="TRACKING",
        )

    def commit_tracking_preview(
        self, preview, received_at_s, emitted_at_s=None
    ):
        """Commit a previously certified preview without changing its command."""

        if not isinstance(preview, SupervisedCommand) or preview.mode != (
            "TRACKING"
        ):
            raise ValueError("tracking preview must be a tracking command")
        _require_nonnegative("scan receipt time", received_at_s)
        received = float(received_at_s)
        committed_at_s = (
            preview.emitted_at_s
            if emitted_at_s is None
            else emitted_at_s
        )
        _require_nonnegative("supervisor time", committed_at_s)
        committed_at_s = float(committed_at_s)
        if committed_at_s + _TIME_TOLERANCE_S < preview.emitted_at_s:
            raise ValueError("tracking preview cannot be committed in the past")
        if (
            preview.speed_mps
            > self._settings.target_speed_mps + 1.0e-12
            or abs(preview.steering_rad)
            > self._settings.maximum_steering_rad + 1.0e-12
        ):
            raise ValueError("tracking preview exceeds the supervisor bounds")

        previous_steering_rad = 0.0
        elapsed_to_preview_s = 0.0
        elapsed_to_commit_s = 0.0
        if self._last_output is not None:
            previous_steering_rad = self._last_output.steering_rad
            elapsed_to_preview_s = max(
                0.0,
                preview.emitted_at_s - self._last_output.emitted_at_s,
            )
            elapsed_to_commit_s = max(
                0.0, committed_at_s - self._last_output.emitted_at_s
            )
        maximum_preview_change_rad = (
            self._settings.maximum_steering_rate_radps
            * elapsed_to_preview_s
        )
        applied_change_rad = preview.steering_rad - previous_steering_rad
        if abs(applied_change_rad) > (
            maximum_preview_change_rad + 1.0e-12
        ):
            raise ValueError("tracking preview no longer matches supervisor state")
        steering_rate_radps = (
            abs(applied_change_rad) / elapsed_to_commit_s
            if elapsed_to_commit_s > _TIME_TOLERANCE_S
            else 0.0
        )
        committed = SupervisedCommand(
            speed_mps=preview.speed_mps,
            steering_rad=preview.steering_rad,
            steering_rate_radps=steering_rate_radps,
            source_stamp=preview.source_stamp,
            emitted_at_s=committed_at_s,
            mode="TRACKING",
        )
        self._scan_source_stamp = preview.source_stamp
        self._scan_received_at_s = float(received)
        self._desired_speed_mps = committed.speed_mps
        self._desired_steering_rad = committed.steering_rad
        self._scan_valid = True
        self._tracking_update_pending = False
        self._braking_active = False
        self._last_output = committed
        return committed

    def reject_scan(self, source_stamp, received_at_s):
        _require_nonnegative("scan receipt time", received_at_s)
        if source_stamp is not None and not isinstance(
            source_stamp, SourceStamp
        ):
            raise ValueError("scan source stamp must be SourceStamp or None")
        if source_stamp is not None:
            self._scan_source_stamp = source_stamp
        self._scan_received_at_s = float(received_at_s)
        self._desired_speed_mps = 0.0
        self._desired_steering_rad = 0.0
        self._scan_valid = False
        self._tracking_update_pending = False

    @staticmethod
    def _fresh(now_s, source_stamp, receipt_s, maximum_age_s):
        if source_stamp is None or receipt_s is None:
            return False
        source_age_s = now_s - source_stamp.seconds
        receipt_age_s = now_s - receipt_s
        return (
            -_TIME_TOLERANCE_S <= source_age_s <= maximum_age_s
            and -_TIME_TOLERANCE_S <= receipt_age_s <= maximum_age_s
        )

    def _inputs_are_fresh(self, now_s):
        scan_fresh = self._fresh(
            now_s,
            self._scan_source_stamp,
            self._scan_received_at_s,
            self._settings.scan_stale_timeout_s,
        )
        if self._odom_sample is None:
            return False
        odom_fresh = self._fresh(
            now_s,
            self._odom_sample.source_stamp,
            self._odom_received_at_s,
            self._settings.odom_stale_timeout_s,
        )
        return self._scan_valid and scan_fresh and odom_fresh

    def step(self, now_s):
        _require_nonnegative("supervisor time", now_s)
        now_s = float(now_s)
        if self._scan_source_stamp is None:
            return None

        tracking = self._inputs_are_fresh(now_s)
        if tracking:
            if self._tracking_update_pending or self._last_output is None:
                preview = self.preview_tracking_command(
                    self._desired_speed_mps,
                    self._desired_steering_rad,
                    self._scan_source_stamp,
                    self._scan_received_at_s,
                    now_s,
                )
                return self.commit_tracking_preview(
                    preview, self._scan_received_at_s, now_s
                )
            # A fresh watchdog has no new certified control to publish.  Do
            # not refresh the actual-emission clock or keep chasing the raw
            # steering target between admitted scan decisions.
            return None

        previous_speed_mps = 0.0
        previous_steering_rad = 0.0
        elapsed_s = 0.0
        if self._last_output is None:
            if self._odom_sample is not None:
                previous_speed_mps = min(
                    self._settings.target_speed_mps,
                    max(0.0, self._odom_sample.forward_speed_mps),
                )
        else:
            previous_speed_mps = self._last_output.speed_mps
            previous_steering_rad = self._last_output.steering_rad
            elapsed_s = max(
                0.0, now_s - self._last_output.emitted_at_s
            )
        if not self._braking_active:
            # Staleness/rejection activates braking now.  Time spent holding
            # the last certified tracking command is reaction time, not time
            # that may be retrospectively credited as deceleration.
            if self._last_output is None and self._odom_sample is not None:
                previous_speed_mps = max(
                    previous_speed_mps,
                    min(
                        self._settings.target_speed_mps,
                        max(0.0, self._odom_sample.forward_speed_mps),
                    ),
                )
            elapsed_s = 0.0
            self._braking_active = True
        speed_mps = max(
            0.0,
            previous_speed_mps
            - self._settings.brake_deceleration_mps2 * elapsed_s,
        )
        if speed_mps > 0.0:
            steering_rad = previous_steering_rad
            steering_rate_radps = 0.0
            mode = "BRAKING"
        else:
            # A stopped Ackermann vehicle has an unchanged swept footprint.
            # Preserve the last actually emitted steering angle so a
            # current-scan-certified zero-speed presteer is not erased by a
            # watchdog/rejected frame before the next admitted scan.  This
            # also keeps the controller's steering state equal to the command
            # consumed by the simulator or vehicle boundary.
            steering_rad = previous_steering_rad
            steering_rate_radps = 0.0
            mode = "STOPPED"

        output = SupervisedCommand(
            speed_mps=speed_mps,
            steering_rad=steering_rad,
            steering_rate_radps=steering_rate_radps,
            source_stamp=self._scan_source_stamp,
            emitted_at_s=now_s,
            mode=mode,
        )
        self._last_output = output
        return output


class Stage1Node(Node):
    """ROS boundary for current-scan corridor extraction and Pure Pursuit."""

    def __init__(self):
        super().__init__("vda_rhp_stage1")
        require_wall_time_parameter(self)
        defaults = Stage1Settings()
        output_topic = self.declare_parameter(
            "output_topic", COMMAND_TOPIC
        ).value
        validate_output_topic(output_topic)
        settings = Stage1Settings(
            target_speed_mps=self.declare_parameter(
                "target_speed_mps", defaults.target_speed_mps
            ).value,
            lookahead_m=self.declare_parameter(
                "lookahead_m", defaults.lookahead_m
            ).value,
            wheelbase_m=self.declare_parameter(
                "wheelbase_m", defaults.wheelbase_m
            ).value,
            maximum_steering_rad=self.declare_parameter(
                "maximum_steering_rad", defaults.maximum_steering_rad
            ).value,
            maximum_steering_rate_radps=self.declare_parameter(
                "maximum_steering_rate_radps",
                defaults.maximum_steering_rate_radps,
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
            brake_deceleration_mps2=self.declare_parameter(
                "brake_deceleration_mps2",
                defaults.brake_deceleration_mps2,
            ).value,
            watchdog_period_s=self.declare_parameter(
                "watchdog_period_s", defaults.watchdog_period_s
            ).value,
            laser_x_offset_m=self.declare_parameter(
                "laser_x_offset_m", defaults.laser_x_offset_m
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
            expected_scan_frame_id=self.declare_parameter(
                "expected_scan_frame_id", defaults.expected_scan_frame_id
            ).value,
        )
        self._settings = settings
        self._scan_geometry_config = settings.scan_geometry_config()
        self._pure_pursuit_config = settings.pure_pursuit_config()
        self._supervisor = CommandSupervisor(settings)

        self._command_publisher = self.create_publisher(
            AckermannDriveStamped, output_topic, 1
        )
        validate_output_topic(self._command_publisher.topic_name)
        self._path_publisher = self.create_publisher(Path, PATH_TOPIC, 1)
        if self._path_publisher.topic_name != PATH_TOPIC:
            raise ValueError("Stage 1 local Path must remain output-only")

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
                "Stage 1 subscriptions must remain exactly scan and odometry"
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
            self._supervisor.observe_odom(sample, received_at_s)
        except Exception as error:  # A ROS adapter must fail closed.
            self._supervisor.invalidate_odom()
            self.get_logger().warning(
                "Stage 1 rejected odometry: {}".format(error),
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
            local_map = extract_current_scan_local_map(
                frame, self._scan_geometry_config
            )
            self._path_publisher.publish(
                local_map_to_path_message(local_map, source_stamp)
            )
            command = track_local_map(
                local_map, self._pure_pursuit_config
            )
            self._supervisor.accept_scan(
                command.speed_mps,
                command.steering_rad,
                source_stamp,
                received_at_s,
            )
        except Exception as error:  # Geometry and tracking failures brake.
            self._supervisor.reject_scan(source_stamp, received_at_s)
            self.get_logger().warning(
                "Stage 1 rejected scan: {}".format(error),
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
                -self._settings.brake_deceleration_mps2
            )
        else:
            message.drive.acceleration = 0.0
        self._command_publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Stage1Node()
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
    "EXPECTED_SCAN_FRAME_ID",
    "SourceStamp",
    "OdomSpeedSample",
    "Stage1Settings",
    "SupervisedCommand",
    "CommandSupervisor",
    "scan_message_to_frame",
    "odometry_message_to_sample",
    "local_map_to_path_message",
    "validate_output_topic",
    "require_wall_time_parameter",
    "Stage1Node",
    "main",
)
