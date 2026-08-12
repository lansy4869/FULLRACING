"""ROS-free orchestration for the fixed and adaptive VDA-RHP controllers.

One :class:`RhpController` owns the current-scan reference pipeline, the
committed-reference lifecycle, the persistent paper-shaped LTV tracker, and
(only in adaptive mode) the scan-consistency handoff gate.  It deliberately
accepts already validated domain objects rather than ROS messages and returns
no command whenever the chain cannot prove a usable current-frame reference
and a timely finite MPC solution.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional

from vda_rhp_core.adaptive_handoff import (
    AdaptiveHandoffConfig,
    AdaptiveHandoffDecision,
    ScanConsistencyHandoff,
)
from vda_rhp_core.committed_reference import (
    CommittedReferenceDecision,
    CommittedReferenceManager,
    maximum_ackermann_yaw_rate_radps,
)
from vda_rhp_core.ltv_mpc import (
    MpcCommand,
    MpcConfig,
    MpcResult,
    PaperLtvTracker,
    TrackingState,
    ValidatedTrackingReference,
)
from vda_rhp_core.models import Trajectory, VehicleState
from vda_rhp_core.reference_pipeline import (
    CurrentScanClearanceContext,
    CurrentScanReferencePipeline,
    ReferencePipelineConfig,
    ReferencePipelineDiagnostics,
    validate_committed_trajectory_against_current_scan,
    validate_predicted_poses_against_current_scan,
)
from vda_rhp_core.scan_geometry import CurrentScanLocalMap
from vda_rhp_core.se2 import OdomPose2D
from vda_rhp_core.vehicle_contract import VehicleContract


FIXED_MODE = "fixed"
ADAPTIVE_MODE = "adaptive"
_MODES = frozenset((FIXED_MODE, ADAPTIVE_MODE))
_SECTIONS = frozenset(
    ("unknown", "turning", "near_turn", "long_straight")
)
_COMMAND_BOUNDARY_TOLERANCE = 1.0e-7
_BACKUP_GEOMETRY_TOLERANCE_M = 1.0e-9
_BACKUP_LATERAL_ACCELERATION_TOLERANCE_MPS2 = 1.0e-6
_STATIONARY_RECOVERY_SPEED_TOLERANCE_MPS = 1.0e-3
_STATIONARY_RECOVERY_STEERING_TOLERANCE_RAD = 1.0e-3
_STATIONARY_RECOVERY_CRAWL_ATTEMPTS = 4
# The functional baseline's ``turning`` section is capped at 0.55 m/s.  Admit
# its whole bounded range (with a small measurement/solver margin) so a large
# visible bearing or steering demand can brake and prepare steering before the
# short-horizon bend consumes the current-scan clearance.  Every selected
# zero-speed command is still authorized by the complete-stop current-scan
# certificate below.
_HEADING_RECOVERY_MAXIMUM_SPEED_MPS = 0.60
_HEADING_RECOVERY_MINIMUM_BEARING_RAD = 0.15
_HEADING_RECOVERY_EXIT_BEARING_RAD = 0.08
_HEADING_RECOVERY_MINIMUM_HEADING_ERROR_RAD = 0.30
_HEADING_RECOVERY_MINIMUM_TARGET_DISTANCE_M = 0.20
_HEADING_RECOVERY_LOOKAHEAD_M = 0.40
_HEADING_RECOVERY_CRAWL_SPEED_MPS = 0.15
_HEADING_RECOVERY_OPPOSITE_MINIMUM_STEERING_RAD = 0.12
_HEADING_RECOVERY_OPPOSITE_CONSECUTIVE = 3


def _is_finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _nonempty_reason(reason: object, fallback: str) -> str:
    try:
        text = str(reason).strip()
    except (AttributeError, TypeError, ValueError):
        text = ""
    if text:
        return text
    return fallback


@dataclass(frozen=True)
class CandidateAudit:
    """Evidence emitted by the current-scan reference stage."""

    feasible: bool
    reason: str
    section: str
    point_count: int
    reference_source: str
    optimizer_status: str
    optimizer_iterations: int
    optimizer_workspace_reused: bool
    minimum_clearance_m: Optional[float]
    safe_prefix_applied: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.feasible, bool):
            raise ValueError("candidate feasible flag must be bool")
        if not isinstance(self.reason, str):
            raise ValueError("candidate reason must be a string")
        if self.section not in _SECTIONS:
            raise ValueError("candidate section is invalid")
        for name, value in (
            ("point count", self.point_count),
            ("optimizer iterations", self.optimizer_iterations),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 0
            ):
                raise ValueError("candidate {} is invalid".format(name))
        if not isinstance(self.optimizer_workspace_reused, bool):
            raise ValueError("candidate workspace flag must be bool")
        if not isinstance(self.safe_prefix_applied, bool):
            raise ValueError("candidate safe-prefix flag must be bool")
        if self.minimum_clearance_m is not None and (
            not _is_finite(self.minimum_clearance_m)
            or self.minimum_clearance_m < 0.0
        ):
            raise ValueError("candidate clearance is invalid")
        if self.feasible:
            if self.reason:
                raise ValueError("feasible candidate cannot have a failure reason")
            if self.section == "unknown" or self.point_count < 3:
                raise ValueError("feasible candidate requires diagnostics")
            if self.minimum_clearance_m is None:
                raise ValueError("feasible candidate requires clearance evidence")


@dataclass(frozen=True)
class CommitAudit:
    """The baseline or explicit-adaptive lifecycle decision."""

    available: bool
    switched: bool
    reason: str
    progress: float
    displacement_m: float
    position_discontinuity_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.available, bool) or not isinstance(
            self.switched, bool
        ):
            raise ValueError("commit availability/switch flags must be bool")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("commit reason must be non-empty")
        for description, value in (
            ("progress", self.progress),
            ("displacement", self.displacement_m),
            ("discontinuity", self.position_discontinuity_m),
        ):
            if not _is_finite(value) or value < 0.0:
                raise ValueError("commit {} is invalid".format(description))
        if self.progress > 1.0 + 1.0e-9:
            raise ValueError("commit progress must be in [0, 1]")
        if self.switched and not self.available:
            raise ValueError("a switched commit must be available")


@dataclass(frozen=True)
class AdaptiveAudit:
    """Optional scan-consistency evidence and early-handoff outcome."""

    enabled: bool
    evaluated: bool
    triggered: bool
    reason: str
    e_cons: Optional[float]
    consecutive: int
    hold_elapsed_s: float
    hold_satisfied: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("enabled", self.enabled),
            ("evaluated", self.evaluated),
            ("triggered", self.triggered),
            ("hold satisfied", self.hold_satisfied),
        ):
            if not isinstance(value, bool):
                raise ValueError("adaptive {} flag must be bool".format(name))
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("adaptive reason must be non-empty")
        if self.e_cons is not None and (
            not _is_finite(self.e_cons) or self.e_cons < 0.0
        ):
            raise ValueError("adaptive consistency score is invalid")
        if (
            isinstance(self.consecutive, bool)
            or not isinstance(self.consecutive, Integral)
            or self.consecutive < 0
        ):
            raise ValueError("adaptive consecutive count is invalid")
        if not _is_finite(self.hold_elapsed_s) or self.hold_elapsed_s < 0.0:
            raise ValueError("adaptive hold time is invalid")
        if self.triggered and not (self.enabled and self.evaluated):
            raise ValueError("adaptive trigger requires an evaluation")


@dataclass(frozen=True)
class MpcAudit:
    """Tracker status copied without exposing a failed command."""

    attempted: bool
    success: bool
    status: str
    failure_reason: str
    solve_time_s: float
    deadline_miss: bool
    workspace_reused: bool
    section: str

    def __post_init__(self) -> None:
        for name, value in (
            ("attempted", self.attempted),
            ("success", self.success),
            ("deadline miss", self.deadline_miss),
            ("workspace reused", self.workspace_reused),
        ):
            if not isinstance(value, bool):
                raise ValueError("MPC {} flag must be bool".format(name))
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("MPC status must be non-empty")
        if not isinstance(self.failure_reason, str):
            raise ValueError("MPC failure reason must be a string")
        if not _is_finite(self.solve_time_s) or self.solve_time_s < 0.0:
            raise ValueError("MPC solve time is invalid")
        if self.section not in _SECTIONS:
            raise ValueError("MPC section is invalid")
        if self.success and (not self.attempted or self.failure_reason):
            raise ValueError("successful MPC audit is inconsistent")


@dataclass(frozen=True)
class RhpControllerResult:
    """One fully audited control decision; failures expose no command."""

    success: bool
    command: Optional[MpcCommand]
    candidate: CandidateAudit
    commit: CommitAudit
    adaptive: AdaptiveAudit
    mpc: MpcAudit
    solve_time_s: float
    section: str
    reason: str
    trajectory: Optional[Trajectory] = None
    current_scan_clearance_m: Optional[float] = None
    tracking_error_valid: bool = False
    tracking_lateral_error_m: Optional[float] = None
    tracking_heading_error_rad: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool):
            raise ValueError("controller success must be bool")
        if self.command is not None and not isinstance(self.command, MpcCommand):
            raise ValueError("controller command must be MpcCommand or None")
        if not isinstance(self.candidate, CandidateAudit):
            raise ValueError("controller candidate audit is invalid")
        if not isinstance(self.commit, CommitAudit):
            raise ValueError("controller commit audit is invalid")
        if not isinstance(self.adaptive, AdaptiveAudit):
            raise ValueError("controller adaptive audit is invalid")
        if not isinstance(self.mpc, MpcAudit):
            raise ValueError("controller MPC audit is invalid")
        if not _is_finite(self.solve_time_s) or self.solve_time_s < 0.0:
            raise ValueError("controller solve time is invalid")
        if self.section not in _SECTIONS:
            raise ValueError("controller section is invalid")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("controller reason must be non-empty")
        if self.trajectory is not None and not isinstance(
            self.trajectory, Trajectory
        ):
            raise ValueError(
                "controller trajectory must be a Trajectory or None"
            )
        if self.current_scan_clearance_m is not None and (
            not _is_finite(self.current_scan_clearance_m)
            or self.current_scan_clearance_m < 0.0
        ):
            raise ValueError("current-scan clearance is invalid")
        if not isinstance(self.tracking_error_valid, bool):
            raise ValueError("tracking error validity must be bool")
        tracking_errors = (
            self.tracking_lateral_error_m,
            self.tracking_heading_error_rad,
        )
        if self.tracking_error_valid:
            if any(not _is_finite(value) for value in tracking_errors):
                raise ValueError(
                    "valid tracking errors must both be finite"
                )
        elif any(value is not None for value in tracking_errors):
            raise ValueError(
                "invalid tracking errors must not expose numeric values"
            )
        if self.success:
            if (
                self.command is None
                or not self.mpc.success
                or self.trajectory is None
                or self.current_scan_clearance_m is None
                or not self.tracking_error_valid
            ):
                raise ValueError(
                    "successful controller result requires MPC command and "
                    "current-scan validated committed trajectory"
                )
        elif self.command is not None:
            raise ValueError("failed controller result cannot expose a command")


def _empty_candidate(reason: str) -> CandidateAudit:
    return CandidateAudit(
        False,
        reason,
        "unknown",
        0,
        "",
        "not_run",
        0,
        False,
        None,
        False,
    )


def _candidate_from_diagnostics(
    diagnostics: ReferencePipelineDiagnostics,
) -> CandidateAudit:
    return CandidateAudit(
        True,
        "",
        diagnostics.section,
        diagnostics.point_count,
        diagnostics.reference_source,
        diagnostics.optimizer_status,
        diagnostics.optimizer_iterations,
        diagnostics.optimizer_workspace_reused,
        diagnostics.measured_minimum_clearance_m,
        diagnostics.safe_prefix_applied,
    )


def _empty_commit(reason: str = "not_run") -> CommitAudit:
    return CommitAudit(False, False, reason, 0.0, 0.0, 0.0)


def _commit_from_decision(decision: CommittedReferenceDecision) -> CommitAudit:
    return CommitAudit(
        decision.trajectory is not None,
        decision.switched,
        decision.reason,
        decision.progress,
        decision.displacement,
        decision.position_discontinuity,
    )


def _fixed_adaptive_audit() -> AdaptiveAudit:
    return AdaptiveAudit(
        False, False, False, "disabled", None, 0, 0.0, False
    )


def _adaptive_not_evaluated(reason: str) -> AdaptiveAudit:
    return AdaptiveAudit(
        True, False, False, reason, None, 0, 0.0, False
    )


def _adaptive_from_decision(
    decision: AdaptiveHandoffDecision,
) -> AdaptiveAudit:
    return AdaptiveAudit(
        True,
        True,
        decision.trigger,
        decision.reason,
        decision.e_cons,
        decision.consecutive,
        decision.hold_elapsed_s,
        decision.hold_satisfied,
    )


def _empty_mpc(reason: str = "not_run") -> MpcAudit:
    return MpcAudit(
        False, False, "not_run", reason, 0.0, False, False, "unknown"
    )


def _mpc_from_result(result: MpcResult) -> MpcAudit:
    return MpcAudit(
        True,
        result.success,
        result.status,
        result.failure_reason,
        result.solve_time_s,
        result.deadline_miss,
        result.workspace_reused,
        result.section,
    )


def _tracking_errors_at_vehicle_origin(
    trajectory: Trajectory,
) -> tuple:
    """Project the current ``base_link`` origin onto a committed path.

    The committed-reference manager has already transported ``trajectory``
    into the current vehicle frame.  The vehicle pose is therefore exactly
    ``(0, 0, 0)`` and this projection yields measured instantaneous tracking
    error without relabelling odometry or an MPC prediction as ground truth.
    """

    if not isinstance(trajectory, Trajectory):
        raise ValueError("tracking error requires a Trajectory")
    samples = tuple(trajectory.samples)
    if len(samples) < 2:
        raise ValueError("tracking error requires two trajectory samples")
    best = None
    for segment_index, (start, end) in enumerate(
        zip(samples, samples[1:])
    ):
        dx_m = float(end.x_m - start.x_m)
        dy_m = float(end.y_m - start.y_m)
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        if not math.isfinite(length_squared_m2) or length_squared_m2 <= 0.0:
            raise ValueError("tracking-error reference segment is invalid")
        fraction = (
            -float(start.x_m) * dx_m - float(start.y_m) * dy_m
        ) / length_squared_m2
        fraction = min(1.0, max(0.0, fraction))
        projected_x_m = float(start.x_m) + fraction * dx_m
        projected_y_m = float(start.y_m) + fraction * dy_m
        distance_squared_m2 = (
            projected_x_m * projected_x_m
            + projected_y_m * projected_y_m
        )
        station_m = float(start.s_m) + fraction * (
            float(end.s_m) - float(start.s_m)
        )
        key = (distance_squared_m2, -station_m, segment_index)
        if best is None or key < best[0]:
            yaw_delta_rad = math.atan2(
                math.sin(float(end.yaw_rad) - float(start.yaw_rad)),
                math.cos(float(end.yaw_rad) - float(start.yaw_rad)),
            )
            reference_yaw_rad = float(start.yaw_rad) + (
                fraction * yaw_delta_rad
            )
            best = (
                key,
                projected_x_m,
                projected_y_m,
                reference_yaw_rad,
            )
    if best is None:
        raise ValueError("tracking-error projection is unavailable")
    _, projected_x_m, projected_y_m, reference_yaw_rad = best
    # Signed cross-track error in the reference pose's left-positive frame.
    lateral_error_m = (
        math.sin(reference_yaw_rad) * projected_x_m
        - math.cos(reference_yaw_rad) * projected_y_m
    )
    heading_error_rad = math.atan2(
        math.sin(-reference_yaw_rad), math.cos(-reference_yaw_rad)
    )
    if not _is_finite(lateral_error_m) or not _is_finite(
        heading_error_rad
    ):
        raise ValueError("tracking error is non-finite")
    return lateral_error_m, heading_error_rad


def _low_speed_heading_recovery_steering(
    trajectory: Trajectory,
    vehicle_contract: VehicleContract,
    minimum_curvature_inv_m: float,
    tracking_heading_error_rad: float,
    active_steering_rad: Optional[float],
) -> Optional[float]:
    """Return a pure-pursuit steering target for a sharp visible bend.

    The trajectory has already passed the complete current-scan footprint
    contract.  This helper supplies only a geometric steering target; the
    caller must rate-limit it and certify every zero-speed or crawl command
    through the same dynamically bounded complete-stop rollout.
    """

    if not isinstance(trajectory, Trajectory):
        raise ValueError("heading recovery requires a Trajectory")
    if not isinstance(vehicle_contract, VehicleContract):
        raise ValueError("heading recovery requires a vehicle contract")
    if (
        not _is_finite(minimum_curvature_inv_m)
        or minimum_curvature_inv_m <= 0.0
    ):
        raise ValueError("heading recovery curvature gate must be positive")
    if not _is_finite(tracking_heading_error_rad):
        raise ValueError("heading recovery tracking error must be finite")
    if active_steering_rad is not None and not _is_finite(
        active_steering_rad
    ):
        raise ValueError("active heading recovery steering must be finite")
    recovery_active = active_steering_rad is not None
    samples = tuple(trajectory.samples)
    if len(samples) < 3:
        raise ValueError("heading recovery requires three trajectory samples")
    sharp_visible_bend = max(
        abs(sample.curvature_inv_m) for sample in samples
    ) >= minimum_curvature_inv_m
    large_existing_misalignment = abs(tracking_heading_error_rad) >= (
        _HEADING_RECOVERY_MINIMUM_HEADING_ERROR_RAD
    )

    target = samples[-1]
    for sample in samples[1:]:
        distance_m = math.hypot(sample.x_m, sample.y_m)
        if distance_m >= _HEADING_RECOVERY_LOOKAHEAD_M:
            target = sample
            break
    target_distance_m = math.hypot(target.x_m, target.y_m)
    if target.x_m <= _BACKUP_GEOMETRY_TOLERANCE_M:
        # A reference whose lookahead has passed behind the front axle is
        # explicit evidence that this forward recovery turn is complete (or
        # no longer trackable).  Release before an S-bend rather than carrying
        # the previous steering direction around another half turn.
        return None
    if target_distance_m < _HEADING_RECOVERY_MINIMUM_TARGET_DISTANCE_M:
        # A terminal safe prefix can briefly shrink below the lookahead while
        # the vehicle is inside a hairpin.  It is not positive evidence that
        # the turn direction changed, so retain an already certified recovery
        # target until a usable aligned prefix explicitly releases it.
        return active_steering_rad
    bearing_rad = math.atan2(target.y_m, target.x_m)
    target_heading_rad = math.atan2(
        math.sin(target.yaw_rad), math.cos(target.yaw_rad)
    )
    if (
        bearing_rad * target_heading_rad < 0.0
        and abs(bearing_rad) >= _HEADING_RECOVERY_MINIMUM_BEARING_RAD
        and abs(target_heading_rad)
        >= _HEADING_RECOVERY_MINIMUM_BEARING_RAD
    ):
        # A coarse local reference can place its first lookahead knot on one
        # side of the vehicle while its already-established tangent turns the
        # other way.  That is a lateral transition, not reliable evidence for
        # overriding the MPC turn direction.  Clear any old recovery latch and
        # let the tracker handle this signed cross-track/heading compromise.
        return None
    if recovery_active:
        # Once entered, do not drop recovery merely because a newly optimized
        # short chord is momentarily aligned.  Exit only when chord bearing,
        # visible curvature, and existing heading mismatch are all small.
        if (
            abs(bearing_rad) < _HEADING_RECOVERY_EXIT_BEARING_RAD
            and not sharp_visible_bend
            and not large_existing_misalignment
        ):
            return None
    elif (
        abs(bearing_rad) < _HEADING_RECOVERY_MINIMUM_BEARING_RAD
        or (not sharp_visible_bend and not large_existing_misalignment)
    ):
        return None

    steering_rad = math.atan2(
        2.0 * vehicle_contract.wheelbase_m * math.sin(bearing_rad),
        target_distance_m,
    )
    # Pure pursuit can under-steer a short, sharply curving reference because
    # its finite lookahead chord is much flatter than the most demanding
    # visible segment.  Add an anticipatory Ackermann curvature feedforward,
    # but only from samples turning in the same direction as the visible
    # bearing; an opposite later bend in an S-shaped prefix cannot reverse the
    # immediate recovery target.  The caller still rate-limits and certifies
    # the exact selected command against the current scan.
    supporting_curvatures = tuple(
        sample.curvature_inv_m
        for sample in samples
        if sample.curvature_inv_m * bearing_rad > 0.0
    )
    if supporting_curvatures:
        strongest_curvature_inv_m = max(
            supporting_curvatures, key=abs
        )
        feedforward_steering_rad = math.atan(
            vehicle_contract.wheelbase_m * strongest_curvature_inv_m
        )
        if abs(feedforward_steering_rad) > abs(steering_rad):
            steering_rad = feedforward_steering_rad
    minimum_steering_rad = max(
        -vehicle_contract.maximum_angle_rad, vehicle_contract.s_min
    )
    maximum_steering_rad = min(
        vehicle_contract.maximum_angle_rad, vehicle_contract.s_max
    )
    return max(
        minimum_steering_rad,
        min(maximum_steering_rad, steering_rad),
    )


def _reference_remaining_length_at_vehicle_origin(
    trajectory: Trajectory,
) -> float:
    """Return geometric arc length after the origin's closest projection."""

    if not isinstance(trajectory, Trajectory):
        raise ValueError("backup rollout requires a Trajectory")
    samples = tuple(trajectory.samples)
    if len(samples) < 2:
        raise ValueError("backup rollout requires two trajectory samples")
    best = None
    for segment_index, (start, end) in enumerate(
        zip(samples, samples[1:])
    ):
        dx_m = float(end.x_m - start.x_m)
        dy_m = float(end.y_m - start.y_m)
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        if not math.isfinite(length_squared_m2) or length_squared_m2 <= 0.0:
            raise ValueError("backup reference segment is invalid")
        fraction = (
            -float(start.x_m) * dx_m - float(start.y_m) * dy_m
        ) / length_squared_m2
        fraction = min(1.0, max(0.0, fraction))
        projected_x_m = float(start.x_m) + fraction * dx_m
        projected_y_m = float(start.y_m) + fraction * dy_m
        distance_squared_m2 = (
            projected_x_m * projected_x_m
            + projected_y_m * projected_y_m
        )
        station_m = float(start.s_m) + fraction * (
            float(end.s_m) - float(start.s_m)
        )
        key = (distance_squared_m2, -station_m, segment_index)
        if best is None or key < best[0]:
            best = (key, station_m)
    if best is None:
        raise ValueError("backup reference projection is unavailable")
    remaining_m = float(samples[-1].s_m) - best[1]
    if not math.isfinite(remaining_m) or remaining_m < 0.0:
        raise ValueError("backup reference remainder is invalid")
    return remaining_m


def _validate_mpc_first_command_dynamics(
    state: object,
    command: MpcCommand,
    vehicle_contract: VehicleContract,
    sample_time_s: float,
    maximum_method_speed_mps: float,
) -> None:
    """Reject a forged/invalid MPC control before any safe substitution.

    Finite-reference stopping distance is deliberately excluded: a slower or
    zero-speed recovery command may legitimately repair that property and will
    receive its own complete-stop proof.  This gate preserves the immutable
    physical and one-step dynamics contract of the original tracker output.
    """

    if not isinstance(state, (TrackingState, VehicleState)):
        raise ValueError("backup rollout requires a vehicle state")
    if not isinstance(command, MpcCommand):
        raise ValueError("backup rollout requires an MPC command")
    if not isinstance(vehicle_contract, VehicleContract):
        raise ValueError("backup rollout requires a vehicle contract")
    if not _is_finite(sample_time_s) or sample_time_s <= 0.0:
        raise ValueError("backup sample time is invalid")
    if (
        not _is_finite(maximum_method_speed_mps)
        or maximum_method_speed_mps <= 0.0
    ):
        raise ValueError("backup method speed limit is invalid")

    current_speed_mps = float(state.speed_mps)
    current_steering_rad = float(state.steering_rad)
    command_speed_mps = float(command.speed_mps)
    command_steering_rad = float(command.steering_rad)
    if not all(
        math.isfinite(value)
        for value in (
            current_speed_mps,
            current_steering_rad,
            command_speed_mps,
            command_steering_rad,
        )
    ):
        raise ValueError("backup state and command must be finite")
    if current_speed_mps < 0.0 or command_speed_mps < 0.0:
        raise ValueError("backup speeds must be non-negative")

    maximum_speed_mps = min(
        maximum_method_speed_mps,
        vehicle_contract.hardware_speed_limit_mps,
        vehicle_contract.v_max,
    )
    minimum_steering_rad = max(
        -vehicle_contract.maximum_angle_rad, vehicle_contract.s_min
    )
    maximum_steering_rad = min(
        vehicle_contract.maximum_angle_rad, vehicle_contract.s_max
    )
    if command_speed_mps > maximum_speed_mps + _COMMAND_BOUNDARY_TOLERANCE:
        raise ValueError("backup first speed exceeds vehicle authority")
    if current_speed_mps > maximum_speed_mps + _COMMAND_BOUNDARY_TOLERANCE:
        raise ValueError("backup current speed exceeds vehicle authority")
    if (
        current_steering_rad
        < minimum_steering_rad - _COMMAND_BOUNDARY_TOLERANCE
        or current_steering_rad
        > maximum_steering_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup current steering exceeds vehicle authority")
    if (
        command_steering_rad
        < minimum_steering_rad - _COMMAND_BOUNDARY_TOLERANCE
        or command_steering_rad
        > maximum_steering_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup first steering exceeds vehicle authority")

    acceleration_step_mps = (
        vehicle_contract.maximum_acceleration_mps2 * sample_time_s
    )
    braking_step_mps = (
        vehicle_contract.conservative_brake_deceleration_mps2 * sample_time_s
    )
    steering_step_rad = vehicle_contract.maximum_rate_radps * sample_time_s
    if command_speed_mps - current_speed_mps > (
        acceleration_step_mps + _COMMAND_BOUNDARY_TOLERANCE
    ) or current_speed_mps - command_speed_mps > (
        braking_step_mps + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup first speed violates longitudinal rate")
    if abs(command_steering_rad - current_steering_rad) > (
        steering_step_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup first steering violates steering rate")

    for description, speed_mps, steering_rad in (
        ("prior control", current_speed_mps, current_steering_rad),
        (
            "first control",
            max(current_speed_mps, command_speed_mps),
            command_steering_rad,
        ),
    ):
        lateral_acceleration_mps2 = (
            speed_mps
            * speed_mps
            * abs(math.tan(steering_rad))
            / vehicle_contract.wheelbase_m
        )
        if (
            not math.isfinite(lateral_acceleration_mps2)
            or lateral_acceleration_mps2
            > vehicle_contract.maximum_lateral_acceleration_mps2
            + _BACKUP_LATERAL_ACCELERATION_TOLERANCE_MPS2
        ):
            raise ValueError(
                "backup {} violates lateral acceleration".format(description)
            )


def _certified_braking_backup_prediction(
    state: object,
    first_command: MpcCommand,
    trajectory: Trajectory,
    vehicle_contract: VehicleContract,
    sample_time_s: float,
    maximum_method_speed_mps: float,
    *,
    prior_command: Optional[MpcCommand] = None,
    prior_control_hold_s: float = 0.0,
    fallback_activation_s: Optional[float] = None,
    braking_control_period_s: Optional[float] = None,
) -> tuple:
    """Roll out a dynamically bounded contingency through a complete stop.

    ``prior_control_hold_s`` explicitly covers source-state age before the
    newly authorized control can be emitted.  The exact emitted control is
    then held for ``fallback_activation_s`` before a conservative zero-order-
    hold brake at ``braking_control_period_s``, with its steering frozen
    through the stop.  This explicitly covers command consumers which ignore
    the Ackermann acceleration field and apply only speed/steering targets.
    Every phase is sampled on the exact constant-curvature Ackermann arc.  The
    returned poses are only a kinematic certificate; the caller must still
    validate their complete swept rectangular footprint against the current
    scan before publishing ``first_command``.
    """

    if not isinstance(state, (TrackingState, VehicleState)):
        raise ValueError("backup rollout requires a vehicle state")
    if not isinstance(first_command, MpcCommand):
        raise ValueError("backup rollout requires an MPC command")
    if prior_command is not None and not isinstance(prior_command, MpcCommand):
        raise ValueError("backup prior control must be an MPC command")
    if not isinstance(vehicle_contract, VehicleContract):
        raise ValueError("backup rollout requires a vehicle contract")
    if not _is_finite(sample_time_s) or sample_time_s <= 0.0:
        raise ValueError("backup sample time is invalid")
    if not _is_finite(prior_control_hold_s) or prior_control_hold_s < 0.0:
        raise ValueError("backup prior-control hold is invalid")
    if fallback_activation_s is None:
        fallback_activation_s = sample_time_s
    if (
        not _is_finite(fallback_activation_s)
        or fallback_activation_s < 0.0
    ):
        raise ValueError("backup fallback activation is invalid")
    if braking_control_period_s is None:
        braking_control_period_s = sample_time_s
    if (
        not _is_finite(braking_control_period_s)
        or braking_control_period_s <= 0.0
    ):
        raise ValueError("backup braking control period is invalid")
    if (
        not _is_finite(maximum_method_speed_mps)
        or maximum_method_speed_mps <= 0.0
    ):
        raise ValueError("backup method speed limit is invalid")

    current_speed_mps = float(state.speed_mps)
    current_steering_rad = float(state.steering_rad)
    first_speed_mps = float(first_command.speed_mps)
    first_steering_rad = float(first_command.steering_rad)
    prior_speed_mps = current_speed_mps
    prior_steering_rad = current_steering_rad
    if prior_command is not None:
        prior_speed_mps = max(
            current_speed_mps, float(prior_command.speed_mps)
        )
        prior_steering_rad = float(prior_command.steering_rad)
    first_phase_speed_mps = max(
        current_speed_mps, prior_speed_mps, first_speed_mps
    )
    values = (
        current_speed_mps,
        current_steering_rad,
        prior_speed_mps,
        prior_steering_rad,
        first_speed_mps,
        first_steering_rad,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("backup state and command must be finite")
    if (
        current_speed_mps < 0.0
        or prior_speed_mps < 0.0
        or first_speed_mps < 0.0
    ):
        raise ValueError("backup speeds must be non-negative")

    maximum_speed_mps = min(
        maximum_method_speed_mps,
        vehicle_contract.hardware_speed_limit_mps,
        vehicle_contract.v_max,
    )
    minimum_steering_rad = max(
        -vehicle_contract.maximum_angle_rad, vehicle_contract.s_min
    )
    maximum_steering_rad = min(
        vehicle_contract.maximum_angle_rad, vehicle_contract.s_max
    )
    if first_speed_mps > maximum_speed_mps + _COMMAND_BOUNDARY_TOLERANCE:
        raise ValueError("backup first speed exceeds vehicle authority")
    if current_speed_mps > maximum_speed_mps + _COMMAND_BOUNDARY_TOLERANCE:
        raise ValueError("backup current speed exceeds vehicle authority")
    if prior_speed_mps > maximum_speed_mps + _COMMAND_BOUNDARY_TOLERANCE:
        raise ValueError("backup prior speed exceeds vehicle authority")
    if (
        current_steering_rad
        < minimum_steering_rad - _COMMAND_BOUNDARY_TOLERANCE
        or current_steering_rad
        > maximum_steering_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup current steering exceeds vehicle authority")
    if (
        prior_steering_rad
        < minimum_steering_rad - _COMMAND_BOUNDARY_TOLERANCE
        or prior_steering_rad
        > maximum_steering_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup prior steering exceeds vehicle authority")
    if prior_command is not None and abs(
        prior_steering_rad - current_steering_rad
    ) > _COMMAND_BOUNDARY_TOLERANCE:
        raise ValueError("backup prior steering disagrees with vehicle state")
    if (
        first_steering_rad
        < minimum_steering_rad - _COMMAND_BOUNDARY_TOLERANCE
        or first_steering_rad
        > maximum_steering_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup first steering exceeds vehicle authority")

    acceleration_step_mps = (
        vehicle_contract.maximum_acceleration_mps2 * sample_time_s
    )
    braking_step_mps = (
        vehicle_contract.conservative_brake_deceleration_mps2
        * sample_time_s
    )
    steering_step_rad = (
        vehicle_contract.maximum_rate_radps * sample_time_s
    )
    if first_speed_mps - current_speed_mps > (
        acceleration_step_mps + _COMMAND_BOUNDARY_TOLERANCE
    ) or current_speed_mps - first_speed_mps > (
        braking_step_mps + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup first speed violates longitudinal rate")
    if abs(first_steering_rad - prior_steering_rad) > (
        steering_step_rad + _COMMAND_BOUNDARY_TOLERANCE
    ):
        raise ValueError("backup first steering violates steering rate")

    def require_lateral_acceleration(
        description: str, speed_mps: float, steering_rad: float
    ) -> None:
        try:
            lateral_acceleration_mps2 = (
                speed_mps
                * speed_mps
                * abs(math.tan(steering_rad))
                / vehicle_contract.wheelbase_m
            )
        except (OverflowError, ValueError, ZeroDivisionError):
            lateral_acceleration_mps2 = math.inf
        if (
            not math.isfinite(lateral_acceleration_mps2)
            or lateral_acceleration_mps2
            > vehicle_contract.maximum_lateral_acceleration_mps2
            + _BACKUP_LATERAL_ACCELERATION_TOLERANCE_MPS2
        ):
            raise ValueError(
                "backup {} violates lateral acceleration".format(description)
            )

    require_lateral_acceleration(
        "prior control", prior_speed_mps, prior_steering_rad
    )
    require_lateral_acceleration(
        "first control",
        first_phase_speed_mps,
        first_steering_rad,
    )

    remaining_m = _reference_remaining_length_at_vehicle_origin(trajectory)
    fallback_braking_step_mps = (
        vehicle_contract.conservative_brake_deceleration_mps2
        * braking_control_period_s
    )
    braking_arc_lengths_m = []
    braking_speed_mps = first_phase_speed_mps
    maximum_braking_steps = int(
        math.ceil(maximum_speed_mps / fallback_braking_step_mps)
    ) + 2
    for unused_step in range(maximum_braking_steps):
        braking_arc_lengths_m.append(
            braking_speed_mps * braking_control_period_s
        )
        next_braking_speed_mps = max(
            0.0, braking_speed_mps - fallback_braking_step_mps
        )
        if next_braking_speed_mps <= _BACKUP_GEOMETRY_TOLERANCE_M:
            break
        braking_speed_mps = next_braking_speed_mps
    else:
        raise ValueError("backup did not reach a complete stop")
    required_stop_arc_m = (
        prior_speed_mps * prior_control_hold_s
        + first_phase_speed_mps * fallback_activation_s
        + sum(braking_arc_lengths_m)
    )
    if required_stop_arc_m > (
        remaining_m + _BACKUP_GEOMETRY_TOLERANCE_M
    ):
        raise ValueError("backup cannot stop inside finite reference")

    terminal_start = trajectory.samples[-2]
    terminal_end = trajectory.samples[-1]
    terminal_dx_m = float(terminal_end.x_m - terminal_start.x_m)
    terminal_dy_m = float(terminal_end.y_m - terminal_start.y_m)
    terminal_length_m = math.hypot(terminal_dx_m, terminal_dy_m)
    if terminal_length_m <= _BACKUP_GEOMETRY_TOLERANCE_M:
        raise ValueError("backup terminal reference segment is invalid")
    terminal_tangent_x = terminal_dx_m / terminal_length_m
    terminal_tangent_y = terminal_dy_m / terminal_length_m
    terminal_projection_m = (
        terminal_tangent_x * float(terminal_end.x_m)
        + terminal_tangent_y * float(terminal_end.y_m)
    )
    if terminal_projection_m <= _BACKUP_GEOMETRY_TOLERANCE_M:
        # The same three-knot hairpin geometry handled by the MPC can finish
        # with a terminal segment pointing back toward the vehicle.  Its raw
        # tangent plane would reject the very first positive-length backup
        # arc.  Use the origin-to-endpoint chord as the forward separator;
        # the independent arc-length stop bound above and the caller's exact
        # current-scan swept-footprint check remain mandatory.
        terminal_chord_length_m = math.hypot(
            float(terminal_end.x_m), float(terminal_end.y_m)
        )
        if terminal_chord_length_m <= _BACKUP_GEOMETRY_TOLERANCE_M:
            raise ValueError(
                "backup terminal endpoint cannot define a forward stop plane"
            )
        terminal_tangent_x = (
            float(terminal_end.x_m) / terminal_chord_length_m
        )
        terminal_tangent_y = (
            float(terminal_end.y_m) / terminal_chord_length_m
        )
        terminal_projection_m = terminal_chord_length_m

    poses = [(0.0, 0.0, 0.0)]
    x_m = 0.0
    y_m = 0.0
    yaw_rad = 0.0

    def append_constant_steering_arc(
        arc_length_m: float, steering_rad: float
    ) -> None:
        nonlocal x_m, y_m, yaw_rad
        if not math.isfinite(arc_length_m) or arc_length_m < 0.0:
            raise ValueError("backup arc length is invalid")
        if arc_length_m <= _BACKUP_GEOMETRY_TOLERANCE_M:
            return
        maximum_arc_step_m = max(
            _BACKUP_GEOMETRY_TOLERANCE_M,
            0.5 * vehicle_contract.collision_check_ds_m,
        )
        subdivisions = max(
            1, int(math.ceil(arc_length_m / maximum_arc_step_m))
        )
        step_arc_m = arc_length_m / float(subdivisions)
        curvature_inv_m = math.tan(steering_rad) / vehicle_contract.wheelbase_m
        for unused_step in range(subdivisions):
            if abs(curvature_inv_m) <= _BACKUP_GEOMETRY_TOLERANCE_M:
                x_m += step_arc_m * math.cos(yaw_rad)
                y_m += step_arc_m * math.sin(yaw_rad)
            else:
                next_yaw_rad = yaw_rad + curvature_inv_m * step_arc_m
                x_m += (
                    math.sin(next_yaw_rad) - math.sin(yaw_rad)
                ) / curvature_inv_m
                y_m += (
                    math.cos(yaw_rad) - math.cos(next_yaw_rad)
                ) / curvature_inv_m
                yaw_rad = next_yaw_rad
            pose = (x_m, y_m, yaw_rad)
            if not all(math.isfinite(value) for value in pose):
                raise ValueError("backup prediction is non-finite")
            if (
                terminal_tangent_x * x_m + terminal_tangent_y * y_m
                > terminal_projection_m + _BACKUP_GEOMETRY_TOLERANCE_M
            ):
                raise ValueError("backup crosses finite reference endpoint")
            poses.append(pose)

    append_constant_steering_arc(
        prior_speed_mps * prior_control_hold_s,
        prior_steering_rad,
    )
    append_constant_steering_arc(
        first_phase_speed_mps * fallback_activation_s,
        first_steering_rad,
    )
    for braking_arc_length_m in braking_arc_lengths_m:
        append_constant_steering_arc(
            braking_arc_length_m, first_steering_rad
        )
    if len(poses) == 1:
        poses.append(poses[0])
    return tuple(poses)


def certify_supervised_command_against_current_scan(
    state: object,
    command: MpcCommand,
    trajectory: Trajectory,
    current_local_map: CurrentScanLocalMap,
    vehicle_contract: VehicleContract,
    *,
    control_period_s: float,
    maximum_method_speed_mps: float,
    prior_command: Optional[MpcCommand],
    prior_control_hold_s: float,
    fallback_activation_s: float,
    braking_control_period_s: float,
    clearance_context: Optional[CurrentScanClearanceContext] = None,
) -> float:
    """Certify the exact command that the process boundary will publish."""

    prediction = _certified_braking_backup_prediction(
        state,
        command,
        trajectory,
        vehicle_contract,
        control_period_s,
        maximum_method_speed_mps,
        prior_command=prior_command,
        prior_control_hold_s=prior_control_hold_s,
        fallback_activation_s=fallback_activation_s,
        braking_control_period_s=braking_control_period_s,
    )
    return validate_predicted_poses_against_current_scan(
        prediction,
        current_local_map,
        vehicle_contract,
        clearance_context,
    )


class RhpController:
    """Own and run the complete current-scan receding-horizon chain."""

    def __init__(
        self,
        vehicle_contract: VehicleContract,
        reference_config: ReferencePipelineConfig,
        mpc_config: MpcConfig,
        *,
        mode: str = FIXED_MODE,
        adaptive_config: AdaptiveHandoffConfig = AdaptiveHandoffConfig(),
        minimum_remaining_distance_m: float = 0.35,
        maximum_candidate_age_s: float = 0.25,
        maximum_odom_step_distance_m: float = 3.0,
        maximum_odom_step_yaw_rad: float = 0.75,
        maximum_odom_step_time_s: float = 1.5,
        odom_position_tolerance_m: float = 0.10,
    ) -> None:
        if mode not in _MODES:
            raise ValueError("controller mode must be fixed or adaptive")
        if not isinstance(adaptive_config, AdaptiveHandoffConfig):
            raise ValueError("adaptive config must be AdaptiveHandoffConfig")
        self._mode = mode
        self._vehicle_contract = vehicle_contract
        self._maximum_method_speed_mps = reference_config.maximum_speed_mps
        self._heading_recovery_minimum_curvature_inv_m = (
            reference_config.curvature_turning_threshold_inv_m
        )
        self._heading_recovery_steering_rad = None
        self._heading_recovery_opposite_count = 0
        self._heading_recovery_direction_pending = False
        self._sample_time_s = mpc_config.sample_time_s
        self._pipeline = CurrentScanReferencePipeline(
            vehicle_contract, reference_config
        )
        self._manager = CommittedReferenceManager(
            minimum_remaining_distance_m=minimum_remaining_distance_m,
            minimum_terminal_stop_remaining_distance_m=(
                mpc_config.minimum_remaining_reference_m
            ),
            maximum_candidate_age_s=maximum_candidate_age_s,
            maximum_odom_step_distance_m=maximum_odom_step_distance_m,
            maximum_odom_step_yaw_rad=maximum_odom_step_yaw_rad,
            maximum_odom_step_time_s=maximum_odom_step_time_s,
            maximum_odom_speed_mps=(
                vehicle_contract.hardware_speed_limit_mps
            ),
            maximum_odom_yaw_rate_radps=(
                maximum_ackermann_yaw_rate_radps(
                    vehicle_contract.hardware_speed_limit_mps,
                    vehicle_contract.maximum_angle_rad,
                    vehicle_contract.wheelbase_m,
                )
            ),
            odom_position_tolerance_m=odom_position_tolerance_m,
        )
        self._tracker = PaperLtvTracker(vehicle_contract, mpc_config)
        self._handoff = (
            ScanConsistencyHandoff(adaptive_config)
            if mode == ADAPTIVE_MODE
            else None
        )

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def has_commit(self) -> bool:
        return self._manager.has_commit

    def invalidate_commit(self) -> None:
        """Revoke all trajectory and odometry transport authorization."""

        self._manager.invalidate()
        self._heading_recovery_steering_rad = None
        self._heading_recovery_opposite_count = 0
        self._heading_recovery_direction_pending = False

    def _select_heading_recovery_steering(
        self, proposed_steering_rad: Optional[float]
    ) -> Optional[float]:
        """Latch the strongest same-direction target until recovery exits."""

        if proposed_steering_rad is None:
            self._heading_recovery_steering_rad = None
            self._heading_recovery_opposite_count = 0
            self._heading_recovery_direction_pending = False
            return None
        if not _is_finite(proposed_steering_rad):
            raise ValueError("heading recovery steering must be finite")
        proposed = float(proposed_steering_rad)
        latched = self._heading_recovery_steering_rad
        if abs(proposed) <= _COMMAND_BOUNDARY_TOLERANCE:
            if self._heading_recovery_direction_pending:
                return 0.0
            return latched
        if latched is not None and proposed * latched < 0.0:
            # Candidate optimization can make a near-zero lookahead bearing
            # flicker across zero inside a hairpin.  Small reversals never
            # unlock.  A substantial opposite direction must persist for
            # several admitted scans; pending frames stop and return steering
            # toward neutral, then the confirming frame admits the new target.
            if abs(proposed) < (
                _HEADING_RECOVERY_OPPOSITE_MINIMUM_STEERING_RAD
            ):
                self._heading_recovery_opposite_count = 0
                self._heading_recovery_direction_pending = False
                return latched
            self._heading_recovery_opposite_count += 1
            if self._heading_recovery_opposite_count < (
                _HEADING_RECOVERY_OPPOSITE_CONSECUTIVE
            ):
                # Debounce a genuine reversal without ever crawling farther
                # along the now-opposed old direction.  The caller treats this
                # neutral target as a mandatory zero-speed presteer.
                self._heading_recovery_direction_pending = True
                return 0.0
            self._heading_recovery_steering_rad = proposed
            self._heading_recovery_opposite_count = 0
            self._heading_recovery_direction_pending = False
            return proposed
        self._heading_recovery_opposite_count = 0
        self._heading_recovery_direction_pending = False
        if (
            latched is None
            or abs(proposed) > abs(latched)
        ):
            latched = proposed
        self._heading_recovery_steering_rad = latched
        return latched

    def _failure(
        self,
        reason: str,
        candidate: CandidateAudit,
        commit: CommitAudit,
        adaptive: AdaptiveAudit,
        mpc: Optional[MpcAudit] = None,
        trajectory: Optional[Trajectory] = None,
        current_scan_clearance_m: Optional[float] = None,
        tracking_errors: Optional[tuple] = None,
    ) -> RhpControllerResult:
        mpc_audit = mpc if mpc is not None else _empty_mpc(reason)
        section = (
            mpc_audit.section
            if mpc_audit.section != "unknown"
            else candidate.section
        )
        return RhpControllerResult(
            False,
            None,
            candidate,
            commit,
            adaptive,
            mpc_audit,
            mpc_audit.solve_time_s,
            section,
            _nonempty_reason(reason, "controller_failed"),
            trajectory,
            current_scan_clearance_m,
            tracking_errors is not None,
            None if tracking_errors is None else tracking_errors[0],
            None if tracking_errors is None else tracking_errors[1],
        )

    def _validated_state(self, state: object) -> object:
        if isinstance(state, TrackingState):
            if (
                abs(state.x_m) > 1.0e-12
                or abs(state.y_m) > 1.0e-12
                or abs(state.yaw_rad) > 1.0e-12
            ):
                raise ValueError(
                    "TrackingState pose must be the current base_link origin"
                )
            return TrackingState(
                0.0,
                0.0,
                0.0,
                state.speed_mps,
                state.steering_rad,
            )
        if isinstance(state, VehicleState):
            return VehicleState(
                state.speed_mps, state.steering_rad, state.yaw_rate_radps
            )
        raise ValueError("state must be VehicleState or TrackingState")

    def step(
        self,
        current_local_map: CurrentScanLocalMap,
        current_pose_odom: OdomPose2D,
        state: object,
        now_s: float,
    ) -> RhpControllerResult:
        """Generate, hand off, and track one current-scan trajectory."""

        candidate_audit = _empty_candidate("not_run")
        commit_audit = _empty_commit()
        adaptive_audit = (
            _fixed_adaptive_audit()
            if self._handoff is None
            else _adaptive_not_evaluated("not_run")
        )
        if not _is_finite(now_s) or now_s < 0.0:
            return self._failure(
                "tracking time must be finite and non-negative",
                candidate_audit,
                commit_audit,
                adaptive_audit,
            )
        try:
            pose = OdomPose2D(
                current_pose_odom.x_m,
                current_pose_odom.y_m,
                current_pose_odom.yaw_rad,
                current_pose_odom.stamp_s,
            )
        except (AttributeError, TypeError, ValueError) as error:
            return self._failure(
                "invalid odometry: {}".format(error),
                candidate_audit,
                commit_audit,
                adaptive_audit,
            )
        try:
            tracking_state = self._validated_state(state)
        except (AttributeError, TypeError, ValueError) as error:
            return self._failure(
                "invalid vehicle state: {}".format(error),
                candidate_audit,
                commit_audit,
                adaptive_audit,
            )

        try:
            clearance_context = CurrentScanClearanceContext(
                current_local_map, self._vehicle_contract
            )
        except Exception as error:
            return self._failure(
                "invalid current-scan clearance evidence: {}".format(error),
                candidate_audit,
                commit_audit,
                adaptive_audit,
            )

        candidate = None
        try:
            built = self._pipeline.build(
                current_local_map,
                initial_speed_mps=tracking_state.speed_mps,
                clearance_context=clearance_context,
            )
            candidate = built.trajectory
            candidate_audit = _candidate_from_diagnostics(built.diagnostics)
        except Exception as error:
            candidate_audit = _empty_candidate(
                _nonempty_reason(error, "candidate generation failed")
            )

        try:
            commit_decision = self._manager.update(
                pose,
                candidate,
                terminal_safety_handoff=(
                    candidate_audit.safe_prefix_applied
                ),
            )
            commit_audit = _commit_from_decision(commit_decision)
        except Exception as error:
            return self._failure(
                "committed-reference update failed: {}".format(error),
                candidate_audit,
                commit_audit,
                adaptive_audit,
            )

        if self._handoff is not None:
            try:
                if commit_decision.switched:
                    # Initial/progress/displacement commits are mandatory and
                    # always take precedence over an optional early handoff.
                    self._handoff.record_commit(float(now_s))
                    adaptive_audit = _adaptive_not_evaluated(
                        "baseline_{}".format(commit_decision.reason)
                    )
                elif candidate is None:
                    gate_decision = self._handoff.report_fresh_infeasible(
                        float(now_s)
                    )
                    adaptive_audit = _adaptive_from_decision(gate_decision)
                elif commit_decision.trajectory is None:
                    gate_decision = self._handoff.report_fresh_infeasible(
                        float(now_s)
                    )
                    adaptive_audit = _adaptive_from_decision(gate_decision)
                else:
                    gate_decision = self._handoff.update(
                        committed=commit_decision.trajectory,
                        fresh=candidate,
                        corridor=current_local_map,
                        fresh_feasible=True,
                        fresh_safety_clearance_m=(
                            candidate_audit.minimum_clearance_m
                        ),
                        committed_progress=commit_decision.progress,
                        now_s=float(now_s),
                    )
                    adaptive_audit = _adaptive_from_decision(gate_decision)
                    if gate_decision.trigger:
                        commit_decision = (
                            self._manager.commit_fresh_for_adaptive(
                                pose, candidate
                            )
                        )
                        commit_audit = _commit_from_decision(commit_decision)
                        self._handoff.record_commit(float(now_s))
            except Exception as error:
                return self._failure(
                    "adaptive handoff failed: {}".format(error),
                    candidate_audit,
                    commit_audit,
                    adaptive_audit,
                )

        if commit_decision.trajectory is None:
            return self._failure(
                "no usable committed reference",
                candidate_audit,
                commit_audit,
                adaptive_audit,
            )

        try:
            current_scan_clearance_m = (
                validate_committed_trajectory_against_current_scan(
                    commit_decision.trajectory,
                    current_local_map,
                    self._vehicle_contract,
                    clearance_context,
                )
            )
            tracking_errors = _tracking_errors_at_vehicle_origin(
                commit_decision.trajectory
            )
        except Exception as error:
            # Candidate failure is not evidence that an older path remains
            # safe.  A newly observed raw endpoint or wall conflict revokes
            # the transported commit before the tracker sees it; the next
            # valid frame must establish a fresh initial commit.
            self._manager.invalidate()
            return self._failure(
                "committed reference current-scan conflict: {}".format(
                    error
                ),
                candidate_audit,
                _empty_commit("fallback"),
                adaptive_audit,
            )

        try:
            tracking_reference = ValidatedTrackingReference(
                commit_decision.trajectory, pose.stamp_s
            )
            mpc_result = self._tracker.track(
                tracking_state, tracking_reference, float(now_s)
            )
            if not isinstance(mpc_result, MpcResult):
                raise ValueError("tracker returned an invalid result")
            mpc_audit = _mpc_from_result(mpc_result)
        except Exception as error:
            return self._failure(
                "MPC tracking failed: {}".format(error),
                candidate_audit,
                commit_audit,
                adaptive_audit,
                _empty_mpc("MPC tracking failed"),
                commit_decision.trajectory,
                current_scan_clearance_m,
                tracking_errors,
            )

        command = mpc_result.command
        command_is_finite = (
            isinstance(command, MpcCommand)
            and _is_finite(command.speed_mps)
            and command.speed_mps >= 0.0
            and _is_finite(command.steering_rad)
        )
        if (
            not mpc_result.success
            or mpc_result.deadline_miss
            or not command_is_finite
        ):
            reason = _nonempty_reason(
                mpc_result.failure_reason,
                "MPC failed or returned no timely finite command",
            )
            return self._failure(
                reason,
                candidate_audit,
                commit_audit,
                adaptive_audit,
                mpc_audit,
                commit_decision.trajectory,
                current_scan_clearance_m,
                tracking_errors,
            )
        if command.speed_mps > (
            self._maximum_method_speed_mps
            + _COMMAND_BOUNDARY_TOLERANCE
        ):
            return self._failure(
                "MPC command exceeds configured method speed limit",
                candidate_audit,
                commit_audit,
                adaptive_audit,
                mpc_audit,
                commit_decision.trajectory,
                current_scan_clearance_m,
                tracking_errors,
            )

        # Recovery may replace a current-scan-conflicting or finite-reference-
        # limited first control, but it must never hide a broken MPC physical
        # dynamics contract.  The selected command below independently proves
        # its finite-reference stop and current-scan clearance.
        try:
            _validate_mpc_first_command_dynamics(
                tracking_state,
                command,
                self._vehicle_contract,
                self._sample_time_s,
                self._maximum_method_speed_mps,
            )
        except Exception as original_dynamics_error:
            return self._failure(
                "MPC command braking backup unavailable: {}".format(
                    original_dynamics_error
                ),
                candidate_audit,
                commit_audit,
                adaptive_audit,
                mpc_audit,
                commit_decision.trajectory,
                current_scan_clearance_m,
                tracking_errors,
            )

        clearance_filter_mode = None
        if tracking_state.speed_mps <= (
            _HEADING_RECOVERY_MAXIMUM_SPEED_MPS
            + _COMMAND_BOUNDARY_TOLERANCE
        ):
            proposed_recovery_steering_rad = (
                _low_speed_heading_recovery_steering(
                    commit_decision.trajectory,
                    self._vehicle_contract,
                    self._heading_recovery_minimum_curvature_inv_m,
                    tracking_errors[1],
                    self._heading_recovery_steering_rad,
                )
            )
            recovery_steering_rad = self._select_heading_recovery_steering(
                proposed_recovery_steering_rad
            )
            if recovery_steering_rad is not None:
                recovery_direction_pending = (
                    self._heading_recovery_direction_pending
                )
                maximum_steering_step_rad = (
                    self._vehicle_contract.maximum_rate_radps
                    * self._sample_time_s
                )
                requested_steering_change_rad = (
                    recovery_steering_rad
                    - tracking_state.steering_rad
                )
                prepared_steering_rad = (
                    tracking_state.steering_rad
                    + max(
                        -maximum_steering_step_rad,
                        min(
                            maximum_steering_step_rad,
                            requested_steering_change_rad,
                        ),
                    )
                )
                if (
                    recovery_direction_pending
                    or abs(requested_steering_change_rad)
                    > _STATIONARY_RECOVERY_STEERING_TOLERANCE_RAD
                ):
                    command = MpcCommand(0.0, prepared_steering_rad)
                    clearance_filter_mode = "heading_presteer"
                else:
                    command = MpcCommand(
                        min(
                            _HEADING_RECOVERY_CRAWL_SPEED_MPS,
                            self._maximum_method_speed_mps,
                        ),
                        recovery_steering_rad,
                    )
                    clearance_filter_mode = "heading_crawl"
        else:
            self._select_heading_recovery_steering(None)
        if mpc_result.success:
            prediction_error = None
            try:
                prediction_clearance_m = (
                    validate_predicted_poses_against_current_scan(
                        tuple(
                            (state.x_m, state.y_m, state.yaw_rad)
                            for state in mpc_result.prediction
                        ),
                        current_local_map,
                        self._vehicle_contract,
                        clearance_context,
                    )
                )
                current_scan_clearance_m = min(
                    current_scan_clearance_m, prediction_clearance_m
                )
            except Exception as error:
                prediction_error = error

            # The optimized state sequence is supporting evidence, not an
            # independent authorization surface for its first control.  Bind
            # every successful command -- including one accompanied by an
            # apparently safe but inconsistent/forged prediction -- to a
            # dynamically bounded complete-stop contingency whose exact
            # swept rectangle is safe in this same current scan.
            try:
                backup_prediction = _certified_braking_backup_prediction(
                    tracking_state,
                    command,
                    commit_decision.trajectory,
                    self._vehicle_contract,
                    self._sample_time_s,
                    self._maximum_method_speed_mps,
                )
            except Exception as backup_error:
                if prediction_error is None:
                    failure_reason = (
                        "MPC command braking backup unavailable: {}".format(
                            backup_error
                        )
                    )
                else:
                    failure_reason = (
                        "MPC prediction current-scan conflict: {}; "
                        "braking backup unavailable: {}".format(
                            prediction_error, backup_error
                        )
                    )
                return self._failure(
                    failure_reason,
                    candidate_audit,
                    commit_audit,
                    adaptive_audit,
                    mpc_audit,
                    commit_decision.trajectory,
                    current_scan_clearance_m,
                    tracking_errors,
                )

            try:
                backup_clearance_m = (
                    validate_predicted_poses_against_current_scan(
                        backup_prediction,
                        current_local_map,
                        self._vehicle_contract,
                        clearance_context,
                    )
                )
                current_scan_clearance_m = min(
                    current_scan_clearance_m, backup_clearance_m
                )
            except Exception as backup_clearance_error:
                # At a tight bend a dynamically valid MPC control can be
                # unsafe only because it combines forward motion with the
                # first steering increment.  When the measured vehicle is
                # genuinely stationary, retain the exact same current-scan
                # rectangle and complete-stop proof while first selecting a
                # rate-bounded zero-speed steering command.  Once steering is
                # already prepared, select the largest successively halved
                # crawl speed that passes the full proof.  No recovery is
                # allowed for a dynamically invalid MPC command, a moving
                # vehicle, or a zero-speed footprint conflict.
                recovery = None
                if (
                    tracking_state.speed_mps
                    <= _STATIONARY_RECOVERY_SPEED_TOLERANCE_MPS
                    and command.speed_mps
                    > _STATIONARY_RECOVERY_SPEED_TOLERANCE_MPS
                ):
                    maximum_steering_step_rad = (
                        self._vehicle_contract.maximum_rate_radps
                        * self._sample_time_s
                    )
                    requested_steering_change_rad = (
                        command.steering_rad
                        - tracking_state.steering_rad
                    )
                    prepared_steering_rad = (
                        tracking_state.steering_rad
                        + max(
                            -maximum_steering_step_rad,
                            min(
                                maximum_steering_step_rad,
                                requested_steering_change_rad,
                            ),
                        )
                    )
                    stationary_command = MpcCommand(
                        0.0, prepared_steering_rad
                    )
                    try:
                        stationary_prediction = (
                            _certified_braking_backup_prediction(
                                tracking_state,
                                stationary_command,
                                commit_decision.trajectory,
                                self._vehicle_contract,
                                self._sample_time_s,
                                self._maximum_method_speed_mps,
                            )
                        )
                        stationary_clearance_m = (
                            validate_predicted_poses_against_current_scan(
                                stationary_prediction,
                                current_local_map,
                                self._vehicle_contract,
                                clearance_context,
                            )
                        )
                    except Exception:
                        stationary_clearance_m = None

                    if stationary_clearance_m is not None:
                        if abs(
                            prepared_steering_rad
                            - tracking_state.steering_rad
                        ) > (
                            _STATIONARY_RECOVERY_STEERING_TOLERANCE_RAD
                        ):
                            recovery = (
                                stationary_command,
                                stationary_clearance_m,
                                "stationary_presteer",
                            )
                        else:
                            for attempt in range(
                                1,
                                _STATIONARY_RECOVERY_CRAWL_ATTEMPTS + 1,
                            ):
                                crawl_command = MpcCommand(
                                    command.speed_mps / float(2 ** attempt),
                                    command.steering_rad,
                                )
                                try:
                                    crawl_prediction = (
                                        _certified_braking_backup_prediction(
                                            tracking_state,
                                            crawl_command,
                                            commit_decision.trajectory,
                                            self._vehicle_contract,
                                            self._sample_time_s,
                                            self._maximum_method_speed_mps,
                                        )
                                    )
                                    crawl_clearance_m = (
                                        validate_predicted_poses_against_current_scan(
                                            crawl_prediction,
                                            current_local_map,
                                            self._vehicle_contract,
                                            clearance_context,
                                        )
                                    )
                                except Exception:
                                    continue
                                recovery = (
                                    crawl_command,
                                    crawl_clearance_m,
                                    (
                                        clearance_filter_mode
                                        if clearance_filter_mode
                                        == "heading_crawl"
                                        else "crawl"
                                    ),
                                )
                                break

                if recovery is not None:
                    command, recovery_clearance_m, clearance_filter_mode = (
                        recovery
                    )
                    current_scan_clearance_m = min(
                        current_scan_clearance_m,
                        recovery_clearance_m,
                    )
                else:
                    backup_error = backup_clearance_error
                    if prediction_error is None:
                        failure_reason = (
                            "MPC command braking backup unavailable: {}".format(
                                backup_error
                            )
                        )
                    else:
                        failure_reason = (
                            "MPC prediction current-scan conflict: {}; "
                            "braking backup unavailable: {}".format(
                                prediction_error, backup_error
                            )
                        )
                    return self._failure(
                        failure_reason,
                        candidate_audit,
                        commit_audit,
                        adaptive_audit,
                        mpc_audit,
                        commit_decision.trajectory,
                        current_scan_clearance_m,
                        tracking_errors,
                    )

            if clearance_filter_mode is not None:
                mpc_audit = MpcAudit(
                    attempted=mpc_audit.attempted,
                    success=mpc_audit.success,
                    status="{}_{}_certified".format(
                        mpc_audit.status, clearance_filter_mode
                    ),
                    failure_reason=mpc_audit.failure_reason,
                    solve_time_s=mpc_audit.solve_time_s,
                    deadline_miss=mpc_audit.deadline_miss,
                    workspace_reused=mpc_audit.workspace_reused,
                    section=mpc_audit.section,
                )
            elif prediction_error is not None:
                clearance_filter_mode = "backup"
                mpc_audit = MpcAudit(
                    attempted=mpc_audit.attempted,
                    success=mpc_audit.success,
                    status="{}_backup_certified".format(mpc_audit.status),
                    failure_reason=mpc_audit.failure_reason,
                    solve_time_s=mpc_audit.solve_time_s,
                    deadline_miss=mpc_audit.deadline_miss,
                    workspace_reused=mpc_audit.workspace_reused,
                    section=mpc_audit.section,
                )

        if command.speed_mps > self._maximum_method_speed_mps:
            # OSQP may return a few ulps outside a finite QP bound.  Never
            # publish that overshoot, but distinguish it from a substantive
            # method-limit violation above.
            command = MpcCommand(
                self._maximum_method_speed_mps,
                command.steering_rad,
            )

        if clearance_filter_mode is not None:
            result_reason = "clearance_filtered_{}".format(
                clearance_filter_mode
            )
        elif not candidate_audit.feasible:
            result_reason = "candidate_fallback"
        else:
            result_reason = "ok"
        return RhpControllerResult(
            True,
            command,
            candidate_audit,
            commit_audit,
            adaptive_audit,
            mpc_audit,
            mpc_result.solve_time_s,
            mpc_result.section,
            result_reason,
            commit_decision.trajectory,
            current_scan_clearance_m,
            True,
            tracking_errors[0],
            tracking_errors[1],
        )


__all__ = (
    "ADAPTIVE_MODE",
    "FIXED_MODE",
    "AdaptiveAudit",
    "CandidateAudit",
    "CommitAudit",
    "MpcAudit",
    "RhpController",
    "RhpControllerResult",
    "certify_supervised_command_against_current_scan",
    "_low_speed_heading_recovery_steering",
    "_tracking_errors_at_vehicle_origin",
)
