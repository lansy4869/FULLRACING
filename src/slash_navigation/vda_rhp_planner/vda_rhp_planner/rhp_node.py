"""Fail-closed ROS 2 boundary for the complete mapless RHP controller.

The adapter intentionally has only two controller inputs: a current
``LaserScan`` and benchmark-relative ``odom -> base_link`` odometry.  The
odometry pose is used exclusively to transport a committed local reference;
the MPC state pose is always the current ``base_link`` origin.  Commands stay
on the private shadow topic and therefore require an explicit benchmark relay
before they can move a simulated vehicle.

The tracker is the auditable OSQP LTV functional substitution for the paper's
reported nonlinear program.  The canonical backend identity comes directly
from :mod:`vda_rhp_core.ltv_mpc`; its paper-shaped horizon remains N=5 at
T=0.125 s.
"""

import math
import time
from collections import deque
from dataclasses import dataclass, replace
from numbers import Integral, Real

from ackermann_msgs.msg import AckermannDriveStamped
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
from vda_rhp_msgs.msg import PlannerDebug, PlannerProfiling

from vda_rhp_core.adaptive_handoff import (
    AdaptiveHandoffConfig,
    PAPER_FIXED_PROGRESS_THRESHOLD,
)
from vda_rhp_core.committed_reference import (
    DEFAULT_ODOM_POSITION_TOLERANCE_M,
    maximum_ackermann_yaw_rate_radps,
    odom_transition_is_continuous,
    reference_stamp_is_admissible,
)
from vda_rhp_core.ltv_mpc import (
    MpcCommand,
    MpcConfig,
    TRACKER_BACKEND_IDENTITY,
    TrackingState,
)
from vda_rhp_core.models import Trajectory
from vda_rhp_core.reference_pipeline import (
    CurrentScanClearanceContext,
    ReferencePipelineConfig,
    ReferencePipelineError,
)
from vda_rhp_core.rhp_controller import (
    ADAPTIVE_MODE,
    FIXED_MODE,
    RhpController,
    RhpControllerResult,
    certify_supervised_command_against_current_scan,
)
from vda_rhp_core.scan_geometry import (
    LaserScanFrame,
    ScanGeometryConfig,
    extract_current_scan_local_map,
)
from vda_rhp_core.se2 import OdomPose2D
from vda_rhp_core.vehicle_contract import VehicleContract
from vda_rhp_planner.stage1_node import (
    CommandSupervisor,
    OdomSpeedSample,
    SourceStamp,
    Stage1Settings,
    EXPECTED_SCAN_FRAME_ID,
    _assign_source_stamp,
    require_wall_time_parameter,
    scan_message_to_frame,
)
from vda_rhp_planner.stage2_node import load_hash_bound_vehicle_contract
from vda_rhp_planner.message_conversions import (
    EvidenceCounters,
    PLANNER_DEBUG_TOPIC,
    PLANNER_PROFILING_TOPIC,
    PlannerEvidenceFrame,
    planner_evidence_messages,
)


SCAN_TOPIC = "/scan"
ODOM_TOPIC = "/odom"
COMMAND_TOPIC = "/drive_vda_shadow"
COMMITTED_TRAJECTORY_TOPIC = "/vda_rhp/committed_trajectory"

SUBSCRIPTION_TOPICS = (SCAN_TOPIC, ODOM_TOPIC)
OUTPUT_TOPICS = (
    COMMAND_TOPIC,
    COMMITTED_TRAJECTORY_TOPIC,
    PLANNER_DEBUG_TOPIC,
    PLANNER_PROFILING_TOPIC,
)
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
    "/vda_rhp/planner_debug",
    "/vda_rhp/planner_profiling",
    "/vda_rhp/committed_trajectory",
    "/vda_rhp/temporal_corridor",
)
FORBIDDEN_COMMAND_TOPICS = ("/drive", "/drive_sim")

SCAN_QOS_RELIABILITY = "BEST_EFFORT"
SCAN_QOS_DEPTH = 1
ODOM_PAIRING_BUFFER_CAPACITY = 32
# DDS retains only the newest odometry sample; a deeper middleware queue made
# a deferred scan wait behind obsolete callbacks and consumed its 125 ms
# whole-chain budget.  The source-time history above is populated only from
# samples the controller actually validated.
ODOM_QOS_DEPTH = 1
PAPER_HORIZON_STEPS = 5
PAPER_SAMPLE_TIME_S = 0.125
CONTROLLER_BACKEND_IDENTITY = TRACKER_BACKEND_IDENTITY

_TIME_TOLERANCE_S = 1.0e-9
_QUATERNION_NORM_TOLERANCE = 1.0e-3
_PLANAR_QUATERNION_TOLERANCE = 1.0e-6
_CLEARANCE_TOLERANCE_M = 1.0e-9
# The optimizer can move the requested steering by floating-point-scale
# amounts on an otherwise unchanged scan.  Treat sub-milliradian changes as
# already prepared so that harmless steering jitter cannot postpone a
# certified crawl indefinitely.
_STATIONARY_STEERING_TOLERANCE_RAD = 1.0e-3
_CERTIFIED_CRAWL_ATTEMPTS = 4


def _require_finite(description, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        number = float(value)
        finite = math.isfinite(number)
    except (OverflowError, TypeError, ValueError):
        number = 0.0
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))
    return number


def _require_positive(description, value):
    number = _require_finite(description, value)
    if number <= 0.0:
        raise ValueError("{} must be positive".format(description))
    return number


def _require_nonnegative(description, value):
    number = _require_finite(description, value)
    if number < 0.0:
        raise ValueError("{} must be non-negative".format(description))
    return number


def validate_output_topic(topic):
    """Keep the complete controller incapable of publishing vehicle topics."""

    if topic != COMMAND_TOPIC:
        raise ValueError("RHP command output must remain on the shadow topic")
    return topic


@dataclass(frozen=True)
class RhpSettings:
    """ROS scheduling and non-vehicle RHP policy values."""

    mode: str = FIXED_MODE
    maximum_speed_mps: float = 1.0
    turning_speed_ratio: float = 0.55
    near_turn_speed_ratio: float = 0.80
    curvature_turning_threshold_inv_m: float = 0.75
    control_period_s: float = PAPER_SAMPLE_TIME_S
    scan_stale_timeout_s: float = 0.20
    odom_stale_timeout_s: float = 0.20
    maximum_scan_odom_skew_s: float = 0.05
    watchdog_period_s: float = 0.05
    nominal_track_width_m: float = 1.8
    resample_step_m: float = 0.25
    minimum_segments: int = 3
    boundary_position_half_window_points: int = 2
    boundary_tangent_half_window_points: int = 3
    maximum_local_horizon_m: float = 4.0
    optimizer_safety_margin_m: float = 0.05
    minimum_remaining_distance_m: float = 0.35
    maximum_candidate_age_s: float = 0.25
    maximum_odom_step_distance_m: float = 3.0
    maximum_odom_step_yaw_rad: float = 0.75
    maximum_odom_step_time_s: float = 1.5
    odom_position_tolerance_m: float = DEFAULT_ODOM_POSITION_TOLERANCE_M
    mpc_horizon_steps: int = PAPER_HORIZON_STEPS
    mpc_sample_time_s: float = PAPER_SAMPLE_TIME_S
    tracker_backend_identity: str = CONTROLLER_BACKEND_IDENTITY
    adaptive_eta: float = 0.35
    adaptive_consecutive_scans: int = 3
    adaptive_minimum_hold_time_s: float = 0.50
    adaptive_sample_spacing_m: float = 0.20
    adaptive_minimum_overlap_m: float = 0.80
    adaptive_minimum_sample_count: int = 4
    adaptive_maximum_source_stamp_skew_s: float = 1.0e-6
    adaptive_minimum_fresh_clearance_m: float = 0.53
    adaptive_minimum_committed_progress: float = 0.30
    expected_scan_frame_id: str = EXPECTED_SCAN_FRAME_ID

    def __post_init__(self):
        if self.mode not in (FIXED_MODE, ADAPTIVE_MODE):
            raise ValueError("RHP mode must be fixed or adaptive")
        for description, value in (
            ("maximum speed", self.maximum_speed_mps),
            ("turning speed ratio", self.turning_speed_ratio),
            ("near-turn speed ratio", self.near_turn_speed_ratio),
            (
                "curvature turning threshold",
                self.curvature_turning_threshold_inv_m,
            ),
            ("control period", self.control_period_s),
            ("scan stale timeout", self.scan_stale_timeout_s),
            ("odometry stale timeout", self.odom_stale_timeout_s),
            ("scan/odometry skew", self.maximum_scan_odom_skew_s),
            ("watchdog period", self.watchdog_period_s),
            ("nominal track width", self.nominal_track_width_m),
            ("resample step", self.resample_step_m),
            ("maximum local horizon", self.maximum_local_horizon_m),
            ("minimum remaining distance", self.minimum_remaining_distance_m),
            ("maximum candidate age", self.maximum_candidate_age_s),
            ("maximum odometry step", self.maximum_odom_step_distance_m),
            ("maximum odometry yaw step", self.maximum_odom_step_yaw_rad),
            ("maximum odometry step time", self.maximum_odom_step_time_s),
            ("MPC sample time", self.mpc_sample_time_s),
            ("adaptive eta", self.adaptive_eta),
            ("adaptive sample spacing", self.adaptive_sample_spacing_m),
            ("adaptive minimum overlap", self.adaptive_minimum_overlap_m),
        ):
            _require_positive(description, value)
        if self.turning_speed_ratio > self.near_turn_speed_ratio:
            raise ValueError(
                "turning speed ratio must not exceed near-turn ratio"
            )
        if self.near_turn_speed_ratio > 1.0:
            raise ValueError("near-turn speed ratio must not exceed one")
        for description, value in (
            ("optimizer safety margin", self.optimizer_safety_margin_m),
            ("odometry position tolerance", self.odom_position_tolerance_m),
            ("adaptive hold", self.adaptive_minimum_hold_time_s),
            (
                "adaptive source stamp skew",
                self.adaptive_maximum_source_stamp_skew_s,
            ),
            (
                "adaptive minimum fresh clearance",
                self.adaptive_minimum_fresh_clearance_m,
            ),
            (
                "adaptive minimum committed progress",
                self.adaptive_minimum_committed_progress,
            ),
        ):
            _require_nonnegative(description, value)
        if (
            self.adaptive_minimum_committed_progress
            >= PAPER_FIXED_PROGRESS_THRESHOLD
        ):
            raise ValueError(
                "adaptive minimum committed progress must remain below the "
                "paper's fixed progress threshold"
            )
        for description, value, minimum in (
            ("minimum segments", self.minimum_segments, 1),
            (
                "boundary position half window",
                self.boundary_position_half_window_points,
                1,
            ),
            (
                "boundary tangent half window",
                self.boundary_tangent_half_window_points,
                1,
            ),
            ("MPC horizon", self.mpc_horizon_steps, 1),
            ("adaptive consecutive scans", self.adaptive_consecutive_scans, 1),
            ("adaptive minimum sample count", self.adaptive_minimum_sample_count, 2),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(
                    "{} must be an integer >= {}".format(description, minimum)
                )
        if not math.isclose(
            self.control_period_s,
            PAPER_SAMPLE_TIME_S,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("RHP solve period must remain 0.125 s")
        if self.mpc_horizon_steps != PAPER_HORIZON_STEPS:
            raise ValueError("RHP MPC horizon must remain N=5")
        if not math.isclose(
            self.mpc_sample_time_s,
            PAPER_SAMPLE_TIME_S,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("RHP MPC sample time must remain 0.125 s")
        if self.tracker_backend_identity != CONTROLLER_BACKEND_IDENTITY:
            raise ValueError("RHP tracker backend identity is not the LTV substitution")
        if self.expected_scan_frame_id != EXPECTED_SCAN_FRAME_ID:
            raise ValueError("expected scan frame must remain laser")

    def scan_geometry_config(self, contract):
        if not isinstance(contract, VehicleContract):
            raise ValueError("vehicle contract must be a VehicleContract")
        return ScanGeometryConfig(
            laser_x_offset_m=contract.laser_x_offset_m,
            nominal_track_width_m=self.nominal_track_width_m,
            resample_step_m=self.resample_step_m,
            minimum_segments=self.minimum_segments,
            boundary_position_half_window_points=(
                self.boundary_position_half_window_points
            ),
            boundary_tangent_half_window_points=(
                self.boundary_tangent_half_window_points
            ),
            maximum_local_horizon_m=self.maximum_local_horizon_m,
        )

    def supervisor_settings(self, contract):
        if not isinstance(contract, VehicleContract):
            raise ValueError("vehicle contract must be a VehicleContract")
        if self.maximum_speed_mps > contract.hardware_speed_limit_mps:
            raise ValueError("RHP maximum speed exceeds the vehicle contract")
        return Stage1Settings(
            target_speed_mps=self.maximum_speed_mps,
            wheelbase_m=contract.wheelbase_m,
            maximum_steering_rad=contract.maximum_angle_rad,
            maximum_steering_rate_radps=contract.maximum_rate_radps,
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

    def reference_config(self):
        return ReferencePipelineConfig(
            maximum_speed_mps=self.maximum_speed_mps,
            turning_speed_ratio=self.turning_speed_ratio,
            near_turn_speed_ratio=self.near_turn_speed_ratio,
            curvature_turning_threshold_inv_m=(
                self.curvature_turning_threshold_inv_m
            ),
            optimizer_safety_margin_m=self.optimizer_safety_margin_m,
            minimum_safe_prefix_length_m=(
                self.minimum_remaining_distance_m
            ),
        )

    def mpc_config(self):
        return MpcConfig(
            horizon_steps=self.mpc_horizon_steps,
            sample_time_s=self.mpc_sample_time_s,
            maximum_speed_mps=self.maximum_speed_mps,
        )

    def adaptive_config(self):
        return AdaptiveHandoffConfig(
            eta=self.adaptive_eta,
            consecutive_scans=self.adaptive_consecutive_scans,
            minimum_hold_time_s=self.adaptive_minimum_hold_time_s,
            sample_spacing_m=self.adaptive_sample_spacing_m,
            minimum_overlap_m=self.adaptive_minimum_overlap_m,
            minimum_sample_count=self.adaptive_minimum_sample_count,
            maximum_source_stamp_skew_s=(
                self.adaptive_maximum_source_stamp_skew_s
            ),
            minimum_fresh_clearance_m=(
                self.adaptive_minimum_fresh_clearance_m
            ),
            minimum_committed_progress=(
                self.adaptive_minimum_committed_progress
            ),
        )


@dataclass(frozen=True)
class OdomStateSample:
    """One atomically stamped relative pose and forward-speed observation."""

    source_stamp: SourceStamp
    pose_odom: OdomPose2D
    forward_speed_mps: float

    def __post_init__(self):
        if not isinstance(self.source_stamp, SourceStamp):
            raise ValueError("odometry source stamp must be a SourceStamp")
        if not isinstance(self.pose_odom, OdomPose2D):
            raise ValueError("odometry pose must be an OdomPose2D")
        speed = _require_nonnegative(
            "odometry forward speed", self.forward_speed_mps
        )
        if not math.isclose(
            self.pose_odom.stamp_s,
            self.source_stamp.seconds,
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE_S,
        ):
            raise ValueError("odometry pose and speed must share one source stamp")
        object.__setattr__(self, "forward_speed_mps", speed)

    @property
    def speed_sample(self):
        return OdomSpeedSample(self.source_stamp, self.forward_speed_mps)


@dataclass(frozen=True)
class ReceivedOdomState:
    """One validated odometry sample with its local receipt time."""

    sample: OdomStateSample
    received_at_s: float

    def __post_init__(self):
        if not isinstance(self.sample, OdomStateSample):
            raise ValueError("received odometry sample is invalid")
        object.__setattr__(
            self,
            "received_at_s",
            _require_nonnegative("odometry receipt time", self.received_at_s),
        )


class OdomPairingBuffer:
    """Bounded source-time buffer used to pair independent DDS topics.

    The simulator publishes scan and odometry with a shared source stamp, but
    DDS does not guarantee cross-topic callback order.  Keeping a small,
    strictly ordered odometry history lets a scan select the closest pose at
    or after its own source time without weakening the 50 ms synchronization
    gate or reusing an arbitrarily old latest sample.
    """

    def __init__(
        self,
        capacity=ODOM_PAIRING_BUFFER_CAPACITY,
        maximum_skew_s=0.05,
    ):
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, Integral)
            or capacity < 1
        ):
            raise ValueError("odometry pairing capacity must be positive")
        self._capacity = int(capacity)
        self._maximum_skew_s = _require_nonnegative(
            "scan/odometry maximum skew", maximum_skew_s
        )
        self._samples = deque(maxlen=self._capacity)

    @property
    def size(self):
        return len(self._samples)

    def clear(self):
        self._samples.clear()

    def observe(self, sample, received_at_s):
        received = ReceivedOdomState(sample, received_at_s)
        if self._samples:
            previous = self._samples[-1].sample.source_stamp
            current = sample.source_stamp
            if (current.sec, current.nanosec) <= (
                previous.sec,
                previous.nanosec,
            ):
                raise ValueError(
                    "odometry pairing source stamps must be strictly increasing"
                )
        self._samples.append(received)
        return received

    def select(self, scan_source_stamp):
        if not isinstance(scan_source_stamp, SourceStamp):
            raise ValueError("scan source stamp must be a SourceStamp")
        scan_s = scan_source_stamp.seconds
        for received in self._samples:
            delta_s = received.sample.source_stamp.seconds - scan_s
            if delta_s < -_TIME_TOLERANCE_S:
                continue
            if delta_s <= self._maximum_skew_s + _TIME_TOLERANCE_S:
                return received
            break
        return None

    def can_still_match(self, scan_source_stamp):
        if not isinstance(scan_source_stamp, SourceStamp):
            raise ValueError("scan source stamp must be a SourceStamp")
        if not self._samples:
            return True
        latest_s = self._samples[-1].sample.source_stamp.seconds
        return latest_s <= scan_source_stamp.seconds + _TIME_TOLERANCE_S


@dataclass(frozen=True)
class PendingScan:
    """One bounded deferred scan awaiting its matching odometry callback."""

    frame: LaserScanFrame
    source_stamp: SourceStamp
    received_at_s: float
    received_monotonic_s: float
    frame_sequence: int

    def __post_init__(self):
        if not isinstance(self.frame, LaserScanFrame):
            raise ValueError("pending scan frame is invalid")
        if not isinstance(self.source_stamp, SourceStamp):
            raise ValueError("pending scan source stamp is invalid")
        _require_nonnegative("scan receipt time", self.received_at_s)
        _require_nonnegative(
            "monotonic scan receipt", self.received_monotonic_s
        )
        if (
            isinstance(self.frame_sequence, bool)
            or not isinstance(self.frame_sequence, Integral)
            or self.frame_sequence < 0
        ):
            raise ValueError("pending scan frame sequence is invalid")
        if not math.isclose(
            self.frame.stamp_s,
            self.source_stamp.seconds,
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE_S,
        ):
            raise ValueError("pending scan source stamp disagrees with frame")


class ControlCadenceGate:
    """Admit at most one expensive solve per paper sample period."""

    def __init__(self, period_s=PAPER_SAMPLE_TIME_S):
        self._period_s = _require_positive("control period", period_s)
        if not math.isclose(
            self._period_s,
            PAPER_SAMPLE_TIME_S,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("control cadence must remain 0.125 s")
        self._last_admitted_s = None

    @property
    def last_admitted_s(self):
        return self._last_admitted_s

    def admit(self, receipt_monotonic_s):
        receipt = _require_nonnegative(
            "monotonic scan receipt", receipt_monotonic_s
        )
        if (
            self._last_admitted_s is not None
            and receipt + _TIME_TOLERANCE_S < self._last_admitted_s
        ):
            raise ValueError("monotonic scan receipt moved backwards")
        if self._last_admitted_s is None or (
            receipt - self._last_admitted_s
            >= self._period_s - _TIME_TOLERANCE_S
        ):
            self._last_admitted_s = receipt
            return True
        return False


def _source_stamp_from_message(message):
    try:
        return SourceStamp(message.header.stamp.sec, message.header.stamp.nanosec)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("message has an invalid source stamp") from error


def _planar_quaternion_to_yaw(orientation):
    try:
        x = _require_finite("odometry quaternion x", orientation.x)
        y = _require_finite("odometry quaternion y", orientation.y)
        z = _require_finite("odometry quaternion z", orientation.z)
        w = _require_finite("odometry quaternion w", orientation.w)
    except AttributeError as error:
        raise ValueError("odometry orientation is unavailable") from error
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isclose(
        norm,
        1.0,
        rel_tol=0.0,
        abs_tol=_QUATERNION_NORM_TOLERANCE,
    ):
        raise ValueError("odometry quaternion must be normalized")
    if abs(x) > _PLANAR_QUATERNION_TOLERANCE or abs(y) > (
        _PLANAR_QUATERNION_TOLERANCE
    ):
        raise ValueError("odometry quaternion must represent planar yaw")
    yaw = math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)
    return _require_finite("odometry yaw", yaw)


def odometry_message_to_state_sample(message):
    """Strictly parse one benchmark-relative ``odom -> base_link`` sample."""

    try:
        if message.header.frame_id != "odom":
            raise ValueError("odometry frame_id must be odom")
        if message.child_frame_id != "base_link":
            raise ValueError("odometry child_frame_id must be base_link")
        source_stamp = _source_stamp_from_message(message)
        x_m = _require_finite("odometry x", message.pose.pose.position.x)
        y_m = _require_finite("odometry y", message.pose.pose.position.y)
        yaw_rad = _planar_quaternion_to_yaw(message.pose.pose.orientation)
        speed_mps = _require_nonnegative(
            "odometry forward speed", message.twist.twist.linear.x
        )
    except AttributeError as error:
        raise ValueError("odometry message fields are unavailable") from error
    return OdomStateSample(
        source_stamp,
        OdomPose2D(x_m, y_m, yaw_rad, source_stamp.seconds),
        speed_mps,
    )


def require_fresh_scan_stamp(source_stamp, received_at_s, now_s, maximum_age_s):
    if not isinstance(source_stamp, SourceStamp):
        raise ValueError("scan source stamp must be a SourceStamp")
    received = _require_nonnegative("scan receipt time", received_at_s)
    now = _require_nonnegative("controller time", now_s)
    age = _require_positive("scan maximum age", maximum_age_s)
    if not CommandSupervisor._fresh(now, source_stamp, received, age):
        raise ValueError("scan source or receipt time is stale")
    return source_stamp


def require_synchronized_fresh_odom(
    sample,
    received_at_s,
    scan_source_stamp,
    now_s,
    maximum_age_s,
    maximum_skew_s,
    hardware_speed_limit_mps,
    maximum_candidate_age_s=0.25,
):
    """Admit only the latest fresh odometry from the scan's source step."""

    if not isinstance(sample, OdomStateSample):
        raise ValueError("latest odometry must be an OdomStateSample")
    if not isinstance(scan_source_stamp, SourceStamp):
        raise ValueError("scan source stamp must be a SourceStamp")
    received = _require_nonnegative("odometry receipt time", received_at_s)
    now = _require_nonnegative("controller time", now_s)
    maximum_age = _require_positive("odometry maximum age", maximum_age_s)
    maximum_skew = _require_nonnegative(
        "scan/odometry maximum skew", maximum_skew_s
    )
    hardware_limit = _require_positive(
        "hardware speed limit", hardware_speed_limit_mps
    )
    candidate_age = _require_nonnegative(
        "maximum candidate age", maximum_candidate_age_s
    )
    if sample.forward_speed_mps > hardware_limit + _TIME_TOLERANCE_S:
        raise ValueError("odometry speed exceeds the vehicle contract")
    if not CommandSupervisor._fresh(
        now, sample.source_stamp, received, maximum_age
    ):
        raise ValueError("odometry source or receipt time is stale")
    skew_s = abs(sample.source_stamp.seconds - scan_source_stamp.seconds)
    if skew_s > maximum_skew + _TIME_TOLERANCE_S:
        raise ValueError("scan and odometry source stamps are not synchronized")
    if not reference_stamp_is_admissible(
        scan_source_stamp.seconds,
        sample.pose_odom.stamp_s,
        candidate_age,
    ):
        raise ValueError("scan source stamp is newer than odometry pose")
    return sample


def require_continuous_odom_sample(
    previous_sample,
    current_sample,
    *,
    maximum_step_distance_m,
    maximum_step_yaw_rad,
    maximum_step_time_s,
    hardware_speed_limit_mps,
    maximum_yaw_rate_radps,
    position_tolerance_m,
):
    """Apply the core's source-time pose continuity gate at the ROS edge."""

    if previous_sample is not None and not isinstance(
        previous_sample, OdomStateSample
    ):
        raise ValueError("previous odometry sample is invalid")
    if not isinstance(current_sample, OdomStateSample):
        raise ValueError("current odometry sample is invalid")
    previous_pose = (
        None if previous_sample is None else previous_sample.pose_odom
    )
    if not odom_transition_is_continuous(
        previous_pose,
        current_sample.pose_odom,
        maximum_step_distance_m=maximum_step_distance_m,
        maximum_step_yaw_rad=maximum_step_yaw_rad,
        maximum_step_time_s=maximum_step_time_s,
        maximum_speed_mps=hardware_speed_limit_mps,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=position_tolerance_m,
    ):
        raise ValueError("odometry pose transition is discontinuous")
    return current_sample


def require_completed_control_authorization(
    scan_source_stamp,
    scan_received_at_s,
    odom_sample,
    odom_received_at_s,
    completed_at_s,
    started_monotonic_s,
    completed_monotonic_s,
    *,
    scan_maximum_age_s,
    odom_maximum_age_s,
    maximum_scan_odom_skew_s,
    hardware_speed_limit_mps,
    maximum_candidate_age_s,
    control_period_s,
):
    """Revalidate source inputs and the whole-chain deadline before output."""

    started = _require_nonnegative(
        "control start monotonic time", started_monotonic_s
    )
    completed = _require_nonnegative(
        "control completion monotonic time", completed_monotonic_s
    )
    period = _require_positive("control completion deadline", control_period_s)
    require_fresh_scan_stamp(
        scan_source_stamp,
        scan_received_at_s,
        completed_at_s,
        scan_maximum_age_s,
    )
    admitted_odom = require_synchronized_fresh_odom(
        odom_sample,
        odom_received_at_s,
        scan_source_stamp,
        completed_at_s,
        odom_maximum_age_s,
        maximum_scan_odom_skew_s,
        hardware_speed_limit_mps,
        maximum_candidate_age_s,
    )
    if completed + _TIME_TOLERANCE_S < started:
        raise ValueError("control completion time moved backwards")
    if completed - started >= period:
        raise ValueError("complete RHP control chain missed its deadline")
    return admitted_odom


def tracking_state_from_odom(sample, last_commanded_steering_rad):
    """Build MPC state without admitting odometry pose as local state."""

    if not isinstance(sample, OdomStateSample):
        raise ValueError("tracking state requires an OdomStateSample")
    steering = _require_finite(
        "last commanded steering", last_commanded_steering_rad
    )
    return TrackingState(0.0, 0.0, 0.0, sample.forward_speed_mps, steering)


def controller_result_has_current_scan_validated_commit(result, contract):
    """Return whether core evidence can safely retain only its geometry.

    A tracker, solver, or exact command certificate can fail after the core
    has already transported a committed trajectory and checked its complete
    future footprint against the current scan.  Retaining that geometry does
    not authorize motion: the next admitted scan must transport and validate
    it again before any command can be published.
    """

    if not isinstance(result, RhpControllerResult):
        return False
    if not isinstance(contract, VehicleContract):
        return False
    trajectory = result.trajectory
    if not isinstance(trajectory, Trajectory):
        return False
    if not result.commit.available or trajectory.frame_id != "base_link":
        return False
    if len(trajectory.samples) < 3:
        return False
    try:
        trajectory_clearance_m = _require_nonnegative(
            "committed trajectory clearance",
            trajectory.minimum_clearance_m,
        )
        current_scan_clearance_m = _require_nonnegative(
            "current-scan committed clearance",
            result.current_scan_clearance_m,
        )
    except (AttributeError, TypeError, ValueError):
        return False
    required_clearance_m = contract.minimum_footprint_clearance_m
    return (
        trajectory_clearance_m + _CLEARANCE_TOLERANCE_M
        >= required_clearance_m
        and current_scan_clearance_m + _CLEARANCE_TOLERANCE_M
        >= required_clearance_m
    )


def validate_controller_result(result, contract, maximum_method_speed_mps):
    """Recheck the core output at the process boundary before authorization."""

    if not isinstance(result, RhpControllerResult):
        raise ValueError("RHP controller returned an invalid result")
    if not result.success or result.command is None:
        raise ValueError("RHP controller failed: {}".format(result.reason))
    if result.trajectory is None:
        raise ValueError("RHP controller success has no committed trajectory")
    if not isinstance(contract, VehicleContract):
        raise ValueError("vehicle contract must be a VehicleContract")
    method_limit = _require_positive(
        "method speed limit", maximum_method_speed_mps
    )
    speed_mps = _require_nonnegative(
        "RHP command speed", result.command.speed_mps
    )
    steering_rad = _require_finite(
        "RHP command steering", result.command.steering_rad
    )
    if speed_mps > method_limit + _TIME_TOLERANCE_S:
        raise ValueError("RHP command exceeds the method speed limit")
    if speed_mps > contract.hardware_speed_limit_mps + _TIME_TOLERANCE_S:
        raise ValueError("RHP command exceeds the hardware speed limit")
    if abs(steering_rad) > contract.maximum_angle_rad + _TIME_TOLERANCE_S:
        raise ValueError("RHP command exceeds the steering limit")
    if result.trajectory.frame_id != "base_link":
        raise ValueError("committed trajectory must use base_link")
    if (
        result.trajectory.minimum_clearance_m + _CLEARANCE_TOLERANCE_M
        < contract.minimum_footprint_clearance_m
    ):
        raise ValueError("committed trajectory clearance is below contract")
    return result.command, result.trajectory


def preview_and_certify_tracking_command(
    supervisor,
    requested_command,
    trajectory,
    tracking_state,
    local_map,
    source_stamp,
    received_at_s,
    preview_at_s,
    settings,
    vehicle_contract,
):
    """Return one exact supervised command with a current-scan stop proof.

    A stopped car can otherwise deadlock at a tight bend: the first
    rate-limited steering increment is safe only while stationary, whereas
    applying the MPC's simultaneous positive speed makes its braking backup
    touch the current wall evidence.  In that bounded case, first authorize a
    zero-speed steering-preparation command.  Once the reachable steering no
    longer changes, test successively halved crawl speeds and use the largest
    one whose complete contingency still passes.  Every returned command uses
    the exact supervisor preview and the same old-command, watchdog and
    discrete-brake certificate; no clearance or dynamics threshold is relaxed.
    """

    if not isinstance(supervisor, CommandSupervisor):
        raise ValueError("tracking preview requires a CommandSupervisor")
    if not isinstance(requested_command, MpcCommand):
        raise ValueError("tracking preview requires an MPC command")
    if not isinstance(trajectory, Trajectory):
        raise ValueError("tracking preview requires a Trajectory")
    if not isinstance(tracking_state, TrackingState):
        raise ValueError("tracking preview requires a TrackingState")
    if not isinstance(settings, RhpSettings):
        raise ValueError("tracking preview requires RhpSettings")
    if not isinstance(vehicle_contract, VehicleContract):
        raise ValueError("tracking preview requires a VehicleContract")
    clearance_context = CurrentScanClearanceContext(
        local_map, vehicle_contract
    )

    previous_output = supervisor.last_output
    prior_command = (
        None
        if previous_output is None
        else MpcCommand(
            previous_output.speed_mps,
            previous_output.steering_rad,
        )
    )

    def preview_and_certify(speed_mps):
        preview = supervisor.preview_tracking_command(
            speed_mps,
            requested_command.steering_rad,
            source_stamp,
            received_at_s,
            preview_at_s,
        )
        command = MpcCommand(preview.speed_mps, preview.steering_rad)
        clearance_m = certify_supervised_command_against_current_scan(
            tracking_state,
            command,
            trajectory,
            local_map,
            vehicle_contract,
            control_period_s=settings.control_period_s,
            maximum_method_speed_mps=settings.maximum_speed_mps,
            prior_command=prior_command,
            prior_control_hold_s=settings.control_period_s,
            fallback_activation_s=(
                settings.scan_stale_timeout_s + settings.watchdog_period_s
            ),
            braking_control_period_s=settings.watchdog_period_s,
            clearance_context=clearance_context,
        )
        return preview, command, clearance_m

    try:
        preview, command, clearance_m = preview_and_certify(
            requested_command.speed_mps
        )
        return preview, command, clearance_m, False
    except (ReferencePipelineError, ValueError) as requested_error:
        maximum_one_step_brake_mps = (
            vehicle_contract.conservative_brake_deceleration_mps2
            * settings.control_period_s
        )
        if (
            requested_command.speed_mps
            <= _STATIONARY_STEERING_TOLERANCE_RAD
            or tracking_state.speed_mps
            > maximum_one_step_brake_mps + _TIME_TOLERANCE_S
        ):
            raise requested_error

        try:
            preview, command, clearance_m = preview_and_certify(0.0)
            if abs(
                preview.steering_rad - tracking_state.steering_rad
            ) > _STATIONARY_STEERING_TOLERANCE_RAD:
                return preview, command, clearance_m, True
        except (ReferencePipelineError, ValueError):
            pass

        for attempt in range(1, _CERTIFIED_CRAWL_ATTEMPTS + 1):
            crawl_speed_mps = requested_command.speed_mps / float(
                2 ** attempt
            )
            try:
                preview, command, clearance_m = preview_and_certify(
                    crawl_speed_mps
                )
            except (ReferencePipelineError, ValueError):
                continue
            return preview, command, clearance_m, True
        raise requested_error


def committed_trajectory_to_path_message(
    trajectory, decision_stamp, minimum_clearance_m
):
    """Publish the exact current-frame trajectory from one core decision."""

    if not isinstance(trajectory, Trajectory):
        raise ValueError("committed Path requires a Trajectory")
    if not isinstance(decision_stamp, SourceStamp):
        raise ValueError("committed Path stamp must be a SourceStamp")
    required_clearance = _require_positive(
        "minimum trajectory clearance", minimum_clearance_m
    )
    if trajectory.frame_id != "base_link":
        raise ValueError("committed trajectory must use base_link")
    if trajectory.reference_stamp_s > (
        decision_stamp.seconds + _TIME_TOLERANCE_S
    ):
        raise ValueError("committed trajectory source stamp is in the future")
    if (
        trajectory.minimum_clearance_m + _CLEARANCE_TOLERANCE_M
        < required_clearance
    ):
        raise ValueError("committed trajectory clearance is below contract")
    if len(trajectory.samples) < 3:
        raise ValueError("committed trajectory has too few samples")

    path = Path()
    path.header.frame_id = "base_link"
    _assign_source_stamp(path.header.stamp, decision_stamp)
    for sample in trajectory.samples:
        pose = PoseStamped()
        pose.header.frame_id = "base_link"
        _assign_source_stamp(pose.header.stamp, decision_stamp)
        pose.pose.position.x = float(sample.x_m)
        pose.pose.position.y = float(sample.y_m)
        pose.pose.orientation.z = math.sin(0.5 * sample.yaw_rad)
        pose.pose.orientation.w = math.cos(0.5 * sample.yaw_rad)
        path.poses.append(pose)
    return path


def _declare_settings(node):
    defaults = RhpSettings()
    return RhpSettings(
        mode=node.declare_parameter("mode", defaults.mode).value,
        maximum_speed_mps=node.declare_parameter(
            "maximum_speed_mps", defaults.maximum_speed_mps
        ).value,
        turning_speed_ratio=node.declare_parameter(
            "turning_speed_ratio", defaults.turning_speed_ratio
        ).value,
        near_turn_speed_ratio=node.declare_parameter(
            "near_turn_speed_ratio", defaults.near_turn_speed_ratio
        ).value,
        curvature_turning_threshold_inv_m=node.declare_parameter(
            "curvature_turning_threshold_inv_m",
            defaults.curvature_turning_threshold_inv_m,
        ).value,
        control_period_s=node.declare_parameter(
            "control_period_s", defaults.control_period_s
        ).value,
        scan_stale_timeout_s=node.declare_parameter(
            "scan_stale_timeout_s", defaults.scan_stale_timeout_s
        ).value,
        odom_stale_timeout_s=node.declare_parameter(
            "odom_stale_timeout_s", defaults.odom_stale_timeout_s
        ).value,
        maximum_scan_odom_skew_s=node.declare_parameter(
            "maximum_scan_odom_skew_s", defaults.maximum_scan_odom_skew_s
        ).value,
        watchdog_period_s=node.declare_parameter(
            "watchdog_period_s", defaults.watchdog_period_s
        ).value,
        nominal_track_width_m=node.declare_parameter(
            "nominal_track_width_m", defaults.nominal_track_width_m
        ).value,
        resample_step_m=node.declare_parameter(
            "resample_step_m", defaults.resample_step_m
        ).value,
        minimum_segments=node.declare_parameter(
            "minimum_segments", defaults.minimum_segments
        ).value,
        boundary_position_half_window_points=node.declare_parameter(
            "boundary_position_half_window_points",
            defaults.boundary_position_half_window_points,
        ).value,
        boundary_tangent_half_window_points=node.declare_parameter(
            "boundary_tangent_half_window_points",
            defaults.boundary_tangent_half_window_points,
        ).value,
        maximum_local_horizon_m=node.declare_parameter(
            "maximum_local_horizon_m", defaults.maximum_local_horizon_m
        ).value,
        optimizer_safety_margin_m=node.declare_parameter(
            "optimizer_safety_margin_m", defaults.optimizer_safety_margin_m
        ).value,
        minimum_remaining_distance_m=node.declare_parameter(
            "minimum_remaining_distance_m",
            defaults.minimum_remaining_distance_m,
        ).value,
        maximum_candidate_age_s=node.declare_parameter(
            "maximum_candidate_age_s", defaults.maximum_candidate_age_s
        ).value,
        maximum_odom_step_distance_m=node.declare_parameter(
            "maximum_odom_step_distance_m",
            defaults.maximum_odom_step_distance_m,
        ).value,
        maximum_odom_step_yaw_rad=node.declare_parameter(
            "maximum_odom_step_yaw_rad",
            defaults.maximum_odom_step_yaw_rad,
        ).value,
        maximum_odom_step_time_s=node.declare_parameter(
            "maximum_odom_step_time_s",
            defaults.maximum_odom_step_time_s,
        ).value,
        odom_position_tolerance_m=node.declare_parameter(
            "odom_position_tolerance_m",
            defaults.odom_position_tolerance_m,
        ).value,
        mpc_horizon_steps=node.declare_parameter(
            "mpc_horizon_steps", defaults.mpc_horizon_steps
        ).value,
        mpc_sample_time_s=node.declare_parameter(
            "mpc_sample_time_s", defaults.mpc_sample_time_s
        ).value,
        tracker_backend_identity=node.declare_parameter(
            "tracker_backend_identity", defaults.tracker_backend_identity
        ).value,
        adaptive_eta=node.declare_parameter(
            "adaptive_eta", defaults.adaptive_eta
        ).value,
        adaptive_consecutive_scans=node.declare_parameter(
            "adaptive_consecutive_scans", defaults.adaptive_consecutive_scans
        ).value,
        adaptive_minimum_hold_time_s=node.declare_parameter(
            "adaptive_minimum_hold_time_s",
            defaults.adaptive_minimum_hold_time_s,
        ).value,
        adaptive_sample_spacing_m=node.declare_parameter(
            "adaptive_sample_spacing_m", defaults.adaptive_sample_spacing_m
        ).value,
        adaptive_minimum_overlap_m=node.declare_parameter(
            "adaptive_minimum_overlap_m", defaults.adaptive_minimum_overlap_m
        ).value,
        adaptive_minimum_sample_count=node.declare_parameter(
            "adaptive_minimum_sample_count",
            defaults.adaptive_minimum_sample_count,
        ).value,
        adaptive_maximum_source_stamp_skew_s=node.declare_parameter(
            "adaptive_maximum_source_stamp_skew_s",
            defaults.adaptive_maximum_source_stamp_skew_s,
        ).value,
        adaptive_minimum_fresh_clearance_m=node.declare_parameter(
            "adaptive_minimum_fresh_clearance_m",
            defaults.adaptive_minimum_fresh_clearance_m,
        ).value,
        adaptive_minimum_committed_progress=node.declare_parameter(
            "adaptive_minimum_committed_progress",
            defaults.adaptive_minimum_committed_progress,
        ).value,
        expected_scan_frame_id=node.declare_parameter(
            "expected_scan_frame_id", defaults.expected_scan_frame_id
        ).value,
    )


class RhpNode(Node):
    """Complete fixed/adaptive RHP ROS boundary with shadow-only authority."""

    def __init__(self):
        super().__init__("vda_rhp_controller")
        require_wall_time_parameter(self)
        output_topic = self.declare_parameter(
            "output_topic", COMMAND_TOPIC
        ).value
        validate_output_topic(output_topic)
        contract_path = self.declare_parameter(
            "vehicle_contract_path", ""
        ).value
        self._vehicle_contract = load_hash_bound_vehicle_contract(contract_path)
        self._maximum_odom_yaw_rate_radps = (
            maximum_ackermann_yaw_rate_radps(
                self._vehicle_contract.hardware_speed_limit_mps,
                self._vehicle_contract.maximum_angle_rad,
                self._vehicle_contract.wheelbase_m,
            )
        )
        self._settings = _declare_settings(self)
        supervisor_settings = self._settings.supervisor_settings(
            self._vehicle_contract
        )
        self._scan_geometry_config = self._settings.scan_geometry_config(
            self._vehicle_contract
        )
        self._supervisor = CommandSupervisor(supervisor_settings)
        self._controller = RhpController(
            self._vehicle_contract,
            self._settings.reference_config(),
            self._settings.mpc_config(),
            mode=self._settings.mode,
            adaptive_config=self._settings.adaptive_config(),
            minimum_remaining_distance_m=(
                self._settings.minimum_remaining_distance_m
            ),
            maximum_candidate_age_s=self._settings.maximum_candidate_age_s,
            maximum_odom_step_distance_m=(
                self._settings.maximum_odom_step_distance_m
            ),
            maximum_odom_step_yaw_rad=(
                self._settings.maximum_odom_step_yaw_rad
            ),
            maximum_odom_step_time_s=(
                self._settings.maximum_odom_step_time_s
            ),
            odom_position_tolerance_m=(
                self._settings.odom_position_tolerance_m
            ),
        )
        self._cadence = ControlCadenceGate(self._settings.control_period_s)
        self._latest_odom = None
        self._latest_odom_received_at_s = None
        self._odom_pairing_buffer = OdomPairingBuffer(
            capacity=ODOM_PAIRING_BUFFER_CAPACITY,
            maximum_skew_s=self._settings.maximum_scan_odom_skew_s,
        )
        self._pending_scan = None
        self._last_commanded_steering_rad = 0.0
        self._frame_sequence = 0
        self._dropped_scan_count = 0
        self._dropped_odom_count = 0
        self._invalid_scan_count = 0
        self._invalid_odom_count = 0
        self._trajectory_switch_count = 0

        self._command_publisher = self.create_publisher(
            AckermannDriveStamped, output_topic, 1
        )
        validate_output_topic(self._command_publisher.topic_name)
        self._path_publisher = self.create_publisher(
            Path, COMMITTED_TRAJECTORY_TOPIC, 1
        )
        if self._path_publisher.topic_name != COMMITTED_TRAJECTORY_TOPIC:
            raise ValueError("committed trajectory Path must remain output-only")
        self._debug_publisher = self.create_publisher(
            PlannerDebug, PLANNER_DEBUG_TOPIC, 10
        )
        self._profiling_publisher = self.create_publisher(
            PlannerProfiling, PLANNER_PROFILING_TOPIC, 10
        )
        if (
            self._debug_publisher.topic_name != PLANNER_DEBUG_TOPIC
            or self._profiling_publisher.topic_name
            != PLANNER_PROFILING_TOPIC
        ):
            raise ValueError("RHP evidence publishers resolved unexpectedly")

        scan_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=SCAN_QOS_DEPTH,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        odom_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=ODOM_QOS_DEPTH,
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
            raise ValueError("RHP subscriptions must remain scan and odometry")
        self._watchdog_timer = self.create_timer(
            self._settings.watchdog_period_s, self._watchdog_callback
        )

    def _now_s(self):
        return 1.0e-9 * float(self.get_clock().now().nanoseconds)

    def _odom_callback(self, message):
        received_at_s = self._now_s()
        accepted = False
        try:
            sample = odometry_message_to_state_sample(message)
            if sample.forward_speed_mps > (
                self._vehicle_contract.hardware_speed_limit_mps
                + _TIME_TOLERANCE_S
            ):
                raise ValueError("odometry speed exceeds vehicle contract")
            require_continuous_odom_sample(
                self._latest_odom,
                sample,
                maximum_step_distance_m=(
                    self._settings.maximum_odom_step_distance_m
                ),
                maximum_step_yaw_rad=(
                    self._settings.maximum_odom_step_yaw_rad
                ),
                maximum_step_time_s=(
                    self._settings.maximum_odom_step_time_s
                ),
                hardware_speed_limit_mps=(
                    self._vehicle_contract.hardware_speed_limit_mps
                ),
                maximum_yaw_rate_radps=(
                    self._maximum_odom_yaw_rate_radps
                ),
                position_tolerance_m=(
                    self._settings.odom_position_tolerance_m
                ),
            )
            self._odom_pairing_buffer.observe(sample, received_at_s)
            self._latest_odom = sample
            self._latest_odom_received_at_s = received_at_s
            self._supervisor.observe_odom(sample.speed_sample, received_at_s)
            accepted = True
        except Exception as error:
            self._invalid_odom_count += 1
            self._latest_odom = None
            self._latest_odom_received_at_s = None
            self._odom_pairing_buffer.clear()
            self._supervisor.invalidate_odom()
            self._controller.invalidate_commit()
            self.get_logger().warning(
                "RHP rejected odometry: {}".format(error),
                throttle_duration_sec=1.0,
            )
        if accepted and self._drain_pending_scan():
            return
        self._publish_supervised_command(self._now_s())

    def _scan_callback(self, message):
        received_at_s = self._now_s()
        received_monotonic_s = time.monotonic()
        frame_sequence = self._frame_sequence
        self._frame_sequence += 1
        source_stamp = None
        try:
            frame, source_stamp = scan_message_to_frame(
                message, self._settings.expected_scan_frame_id
            )
            require_fresh_scan_stamp(
                source_stamp,
                received_at_s,
                received_at_s,
                self._settings.scan_stale_timeout_s,
            )
            pending = PendingScan(
                frame=frame,
                source_stamp=source_stamp,
                received_at_s=received_at_s,
                received_monotonic_s=received_monotonic_s,
                frame_sequence=frame_sequence,
            )
        except Exception as error:
            self._finish_rejected_scan(
                frame_sequence=frame_sequence,
                source_stamp=source_stamp,
                admitted_scan_stamp=None,
                received_at_s=received_at_s,
                received_monotonic_s=received_monotonic_s,
                odom=None,
                odom_received_at_s=None,
                result=None,
                failure_reason=(
                    str(error).strip() or "RHP scan admission failed"
                ),
                count_invalid_scan=True,
            )
            return

        paired_odom = self._odom_pairing_buffer.select(source_stamp)
        if paired_odom is not None:
            if self._pending_scan is not None:
                self._dropped_scan_count += 1
                self._pending_scan = None
            self._process_admitted_scan(pending, paired_odom)
            return
        if self._odom_pairing_buffer.can_still_match(source_stamp):
            if self._pending_scan is not None:
                self._dropped_scan_count += 1
            self._pending_scan = pending
            self._publish_supervised_command(self._now_s())
            return
        self._finish_rejected_scan(
            frame_sequence=frame_sequence,
            source_stamp=source_stamp,
            admitted_scan_stamp=source_stamp,
            received_at_s=received_at_s,
            received_monotonic_s=received_monotonic_s,
            odom=None,
            odom_received_at_s=None,
            result=None,
            failure_reason="no source-synchronized odometry remains available",
            count_invalid_scan=True,
        )

    def _drain_pending_scan(self):
        pending = self._pending_scan
        if pending is None:
            return False
        paired_odom = self._odom_pairing_buffer.select(
            pending.source_stamp
        )
        if paired_odom is None:
            if self._odom_pairing_buffer.can_still_match(
                pending.source_stamp
            ):
                return False
            self._pending_scan = None
            self._finish_rejected_scan(
                frame_sequence=pending.frame_sequence,
                source_stamp=pending.source_stamp,
                admitted_scan_stamp=pending.source_stamp,
                received_at_s=pending.received_at_s,
                received_monotonic_s=pending.received_monotonic_s,
                odom=None,
                odom_received_at_s=None,
                result=None,
                failure_reason=(
                    "no source-synchronized odometry arrived for pending scan"
                ),
                count_invalid_scan=True,
            )
            return True
        self._pending_scan = None
        self._process_admitted_scan(pending, paired_odom)
        return True

    def _process_admitted_scan(self, pending, received_odom):
        if not isinstance(pending, PendingScan):
            raise ValueError("admitted scan is invalid")
        if not isinstance(received_odom, ReceivedOdomState):
            raise ValueError("paired odometry is invalid")
        source_stamp = pending.source_stamp
        admitted_scan_stamp = None
        admitted_odom = None
        result = None
        authorized = False
        committed_output = None
        command_published = False
        failure_reason = ""
        controller_called = False
        validated_commit_ready = False
        committed_path_published = False
        try:
            admitted_scan_stamp = require_fresh_scan_stamp(
                source_stamp,
                pending.received_at_s,
                self._now_s(),
                self._settings.scan_stale_timeout_s,
            )
            admitted_odom = require_synchronized_fresh_odom(
                received_odom.sample,
                received_odom.received_at_s,
                admitted_scan_stamp,
                self._now_s(),
                self._settings.odom_stale_timeout_s,
                self._settings.maximum_scan_odom_skew_s,
                self._vehicle_contract.hardware_speed_limit_mps,
                self._settings.maximum_candidate_age_s,
            )
            # Pair before cadence admission: skipped high-rate scans never
            # refresh command authorization, while cross-topic callback order
            # cannot create a false synchronization failure.
            if not self._cadence.admit(pending.received_monotonic_s):
                self._dropped_scan_count += 1
                self._publish_supervised_command(self._now_s())
                return
            local_map = extract_current_scan_local_map(
                pending.frame, self._scan_geometry_config
            )
            tracking_state = tracking_state_from_odom(
                admitted_odom, self._last_commanded_steering_rad
            )
            controller_called = True
            # A pending scan may be paired only after a slightly newer odom
            # callback arrives.  The tracker freshness clock is the actual
            # invocation time, not the earlier scan-receipt time; otherwise a
            # valid odom validation stamp can appear to come from the future.
            controller_now_s = self._now_s()
            result = self._controller.step(
                local_map,
                admitted_odom.pose_odom,
                tracking_state,
                controller_now_s,
            )
            validated_commit_ready = (
                controller_result_has_current_scan_validated_commit(
                    result, self._vehicle_contract
                )
            )
            if validated_commit_ready:
                path_message = committed_trajectory_to_path_message(
                    result.trajectory,
                    source_stamp,
                    self._vehicle_contract.minimum_footprint_clearance_m,
                )
                # Publish geometry before any command authorization.  A later
                # MPC-command, exact-certificate, or completion-time failure
                # can still brake while this independently current-scan-
                # validated Path remains auditable for the same decision.
                self._path_publisher.publish(path_message)
                committed_path_published = True
                if result.commit.switched:
                    self._trajectory_switch_count += 1
            requested_command, trajectory = validate_controller_result(
                result,
                self._vehicle_contract,
                self._settings.maximum_speed_mps,
            )
            # A successful core result has already transported and validated
            # this committed trajectory against the current raw scan.  Keep
            # that geometry if the exact process-boundary command later fails
            # its stricter old-command/stop certificate: only the command is
            # rejected, and the next admitted scan must revalidate the commit
            # before it can authorize any motion.
            if not validated_commit_ready:
                raise ValueError(
                    "RHP success lacks current-scan validated commit evidence"
                )
            preview_at_s = self._now_s()
            (
                tracking_preview,
                command,
                supervised_clearance_m,
                unused_stationary_steering_preparation,
            ) = preview_and_certify_tracking_command(
                self._supervisor,
                requested_command,
                trajectory,
                tracking_state,
                local_map,
                source_stamp,
                pending.received_at_s,
                preview_at_s,
                self._settings,
                self._vehicle_contract,
            )
            result = replace(
                result,
                command=command,
                current_scan_clearance_m=min(
                    result.current_scan_clearance_m,
                    supervised_clearance_m,
                ),
            )
            command, trajectory = validate_controller_result(
                result,
                self._vehicle_contract,
                self._settings.maximum_speed_mps,
            )
            completed_monotonic_s = time.monotonic()
            completed_at_s = self._now_s()
            require_completed_control_authorization(
                source_stamp,
                pending.received_at_s,
                admitted_odom,
                received_odom.received_at_s,
                completed_at_s,
                pending.received_monotonic_s,
                completed_monotonic_s,
                scan_maximum_age_s=min(
                    self._settings.scan_stale_timeout_s,
                    self._settings.control_period_s,
                ),
                odom_maximum_age_s=min(
                    self._settings.odom_stale_timeout_s,
                    self._settings.control_period_s,
                ),
                maximum_scan_odom_skew_s=(
                    self._settings.maximum_scan_odom_skew_s
                ),
                hardware_speed_limit_mps=(
                    self._vehicle_contract.hardware_speed_limit_mps
                ),
                maximum_candidate_age_s=(
                    self._settings.maximum_candidate_age_s
                ),
                control_period_s=self._settings.control_period_s,
            )
            committed_output = self._supervisor.commit_tracking_preview(
                tracking_preview,
                pending.received_at_s,
                completed_at_s,
            )
            # The source-age and whole-chain gates above are the final work
            # before vehicle authorization.  Publish the exact certified
            # preview immediately; path/evidence I/O cannot consume its
            # source-to-output control-period budget.
            self._publish_supervised_output(committed_output)
            command_published = True
            authorized = True
        except Exception as error:
            failure_reason = str(error).strip() or "RHP control decision failed"
            if not controller_called:
                self._invalid_scan_count += 1
            self._reject_control_decision(
                source_stamp,
                pending.received_at_s,
                validated_commit_ready=validated_commit_ready,
            )
            committed_output = None
            command_published = False
            self.get_logger().warning(
                "RHP rejected scan/control decision: {}".format(error),
                throttle_duration_sec=1.0,
            )
        completed_monotonic_s = time.monotonic()
        completed_at_s = self._now_s()
        deadline_missed = bool(
            completed_monotonic_s - pending.received_monotonic_s
            >= self._settings.control_period_s
        )
        try:
            self._publish_planner_evidence(
                frame_sequence=pending.frame_sequence,
                source_stamp=admitted_scan_stamp,
                odom=admitted_odom,
                scan_received_at_s=pending.received_at_s,
                odom_received_at_s=received_odom.received_at_s,
                started_monotonic_s=pending.received_monotonic_s,
                completed_monotonic_s=completed_monotonic_s,
                completed_at_s=completed_at_s,
                result=result,
                committed_valid=committed_path_published,
                authorized=authorized,
                failure_reason=failure_reason,
                deadline_missed=deadline_missed,
            )
        except Exception as error:
            # Evidence is observational and is deliberately downstream of
            # vehicle authorization.  Once the exact certified command has
            # been published, an evidence transport fault cannot retract that
            # physical fact or replace it with an unplanned braking command.
            self.get_logger().warning(
                "RHP evidence publication failed: {}".format(error),
                throttle_duration_sec=1.0,
            )
        if not command_published:
            self._publish_supervised_command(self._now_s())

    def _reject_control_decision(
        self,
        source_stamp,
        received_at_s,
        *,
        validated_commit_ready,
    ):
        """Reject one command while retaining only contract-validated geometry."""

        if not isinstance(validated_commit_ready, bool):
            raise ValueError("validated commit readiness must be bool")
        if not validated_commit_ready:
            self._controller.invalidate_commit()
        self._supervisor.reject_scan(source_stamp, received_at_s)

    def _finish_rejected_scan(
        self,
        *,
        frame_sequence,
        source_stamp,
        admitted_scan_stamp,
        received_at_s,
        received_monotonic_s,
        odom,
        odom_received_at_s,
        result,
        failure_reason,
        count_invalid_scan,
    ):
        if count_invalid_scan:
            self._invalid_scan_count += 1
        self._controller.invalidate_commit()
        self._supervisor.reject_scan(source_stamp, received_at_s)
        self.get_logger().warning(
            "RHP rejected scan/control decision: {}".format(failure_reason),
            throttle_duration_sec=1.0,
        )
        completed_monotonic_s = time.monotonic()
        completed_at_s = self._now_s()
        deadline_missed = bool(
            completed_monotonic_s - received_monotonic_s
            >= self._settings.control_period_s
        )
        try:
            self._publish_planner_evidence(
                frame_sequence=frame_sequence,
                source_stamp=admitted_scan_stamp,
                odom=odom,
                scan_received_at_s=received_at_s,
                odom_received_at_s=odom_received_at_s,
                started_monotonic_s=received_monotonic_s,
                completed_monotonic_s=completed_monotonic_s,
                completed_at_s=completed_at_s,
                result=result,
                committed_valid=False,
                authorized=False,
                failure_reason=failure_reason,
                deadline_missed=deadline_missed,
            )
        except Exception as error:
            self.get_logger().warning(
                "RHP evidence publication failed: {}".format(error),
                throttle_duration_sec=1.0,
            )
        self._publish_supervised_command(self._now_s())

    def _publish_planner_evidence(
        self,
        *,
        frame_sequence,
        source_stamp,
        odom,
        scan_received_at_s,
        odom_received_at_s,
        started_monotonic_s,
        completed_monotonic_s,
        completed_at_s,
        result,
        committed_valid,
        authorized,
        failure_reason,
        deadline_missed,
    ):
        """Publish one centralized debug/profiling pair without inference."""

        counters = EvidenceCounters(
            frame_sequence=frame_sequence,
            dropped_scan_count=self._dropped_scan_count,
            dropped_odom_count=self._dropped_odom_count,
            invalid_scan_count=self._invalid_scan_count,
            invalid_odom_count=self._invalid_odom_count,
            trajectory_switch_count=self._trajectory_switch_count,
        )
        odom_stamp = None if odom is None else odom.source_stamp
        evidence = PlannerEvidenceFrame(
            counters=counters,
            completed_at_s=completed_at_s,
            started_monotonic_s=started_monotonic_s,
            completed_monotonic_s=completed_monotonic_s,
            deadline_s=self._settings.control_period_s,
            scan_stamp=source_stamp,
            odom_stamp=odom_stamp,
            scan_received_at_s=scan_received_at_s,
            odom_received_at_s=odom_received_at_s,
            result=result,
            committed_valid=committed_valid,
            authorized=authorized,
            failure_reason=failure_reason,
            deadline_missed=deadline_missed,
        )
        debug, profiling = planner_evidence_messages(
            evidence, self._vehicle_contract
        )
        self._debug_publisher.publish(debug)
        self._profiling_publisher.publish(profiling)

    def _watchdog_callback(self):
        self._publish_supervised_command(self._now_s())

    def _publish_supervised_command(self, now_s):
        output = self._supervisor.step(now_s)
        self._publish_supervised_output(output)

    def _publish_supervised_output(self, output):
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
                -self._vehicle_contract.conservative_brake_deceleration_mps2
            )
        else:
            message.drive.acceleration = 0.0
        self._command_publisher.publish(message)
        self._last_commanded_steering_rad = float(output.steering_rad)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RhpNode()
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
    "COMMITTED_TRAJECTORY_TOPIC",
    "PLANNER_DEBUG_TOPIC",
    "PLANNER_PROFILING_TOPIC",
    "SUBSCRIPTION_TOPICS",
    "OUTPUT_TOPICS",
    "FORBIDDEN_CONTROLLER_INPUT_TOPICS",
    "FORBIDDEN_COMMAND_TOPICS",
    "SCAN_QOS_RELIABILITY",
    "SCAN_QOS_DEPTH",
    "ODOM_PAIRING_BUFFER_CAPACITY",
    "ODOM_QOS_DEPTH",
    "PAPER_HORIZON_STEPS",
    "PAPER_SAMPLE_TIME_S",
    "CONTROLLER_BACKEND_IDENTITY",
    "RhpSettings",
    "OdomStateSample",
    "ReceivedOdomState",
    "OdomPairingBuffer",
    "PendingScan",
    "ControlCadenceGate",
    "validate_output_topic",
    "odometry_message_to_state_sample",
    "require_fresh_scan_stamp",
    "require_synchronized_fresh_odom",
    "require_continuous_odom_sample",
    "require_completed_control_authorization",
    "tracking_state_from_odom",
    "controller_result_has_current_scan_validated_commit",
    "validate_controller_result",
    "preview_and_certify_tracking_command",
    "committed_trajectory_to_path_message",
    "RhpNode",
    "main",
)
