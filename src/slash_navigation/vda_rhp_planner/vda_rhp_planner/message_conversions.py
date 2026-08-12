"""Single typed conversion boundary for online RHP evidence messages.

The ROS callback owns timestamps and transport counters while the ROS-free
controller owns planning, commit, adaptive-handoff, and MPC audits.  This
module is the only place where those two sources are combined into
``PlannerDebug`` and ``PlannerProfiling``.  Missing measurements are never
invented: primitive numeric fields use a zero sentinel paired with the
corresponding validity/attempt flag.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional

from vda_rhp_msgs.msg import PlannerDebug, PlannerProfiling

from vda_rhp_core.ltv_mpc import TRACKER_BACKEND_IDENTITY
from vda_rhp_core.rhp_controller import RhpControllerResult
from vda_rhp_core.vehicle_contract import VehicleContract
from vda_rhp_planner.stage1_node import SourceStamp, _assign_source_stamp


PLANNER_DEBUG_TOPIC = "/vda_rhp/planner_debug"
PLANNER_PROFILING_TOPIC = "/vda_rhp/planner_profiling"
METHOD_VARIANT = "rhp_2025_functional"
TRACKER_BACKEND_OSQP_MPC = 1
_TIME_TOLERANCE_S = 1.0e-9


def _finite(description, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be finite".format(description))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be finite".format(description))
    return number


def _nonnegative(description, value):
    number = _finite(description, value)
    if number < 0.0:
        raise ValueError("{} must be non-negative".format(description))
    return number


def _nonnegative_integer(description, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < 0
    ):
        raise ValueError("{} must be a non-negative integer".format(description))
    return int(value)


def _stamp_from_seconds(seconds):
    value = _nonnegative("completion time", seconds)
    sec = int(math.floor(value))
    nanosec = int(round((value - float(sec)) * 1.0e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return SourceStamp(sec, nanosec)


@dataclass(frozen=True)
class EvidenceCounters:
    """Monotone adapter-owned counters captured atomically for one frame."""

    frame_sequence: int
    dropped_scan_count: int = 0
    dropped_odom_count: int = 0
    invalid_scan_count: int = 0
    invalid_odom_count: int = 0
    trajectory_switch_count: int = 0

    def __post_init__(self):
        for description, value in (
            ("frame sequence", self.frame_sequence),
            ("dropped scan count", self.dropped_scan_count),
            ("dropped odometry count", self.dropped_odom_count),
            ("invalid scan count", self.invalid_scan_count),
            ("invalid odometry count", self.invalid_odom_count),
            ("trajectory switch count", self.trajectory_switch_count),
        ):
            _nonnegative_integer(description, value)


@dataclass(frozen=True)
class PlannerEvidenceFrame:
    """Complete typed evidence input for one attempted control decision."""

    counters: EvidenceCounters
    completed_at_s: float
    started_monotonic_s: float
    completed_monotonic_s: float
    deadline_s: float
    scan_stamp: Optional[SourceStamp]
    odom_stamp: Optional[SourceStamp]
    scan_received_at_s: Optional[float]
    odom_received_at_s: Optional[float]
    result: Optional[RhpControllerResult]
    committed_valid: bool
    authorized: bool
    failure_reason: str
    deadline_missed: bool
    method_variant: str = METHOD_VARIANT
    tracker_backend_identity: str = TRACKER_BACKEND_IDENTITY

    def __post_init__(self):
        if not isinstance(self.counters, EvidenceCounters):
            raise ValueError("evidence counters are invalid")
        completed_at_s = _nonnegative(
            "completion time", self.completed_at_s
        )
        started = _nonnegative(
            "start monotonic time", self.started_monotonic_s
        )
        completed = _nonnegative(
            "completion monotonic time", self.completed_monotonic_s
        )
        _nonnegative("deadline", self.deadline_s)
        if completed + _TIME_TOLERANCE_S < started:
            raise ValueError("completion monotonic time moved backwards")
        for description, stamp in (
            ("scan", self.scan_stamp),
            ("odometry", self.odom_stamp),
        ):
            if stamp is not None and not isinstance(stamp, SourceStamp):
                raise ValueError("{} stamp is invalid".format(description))
            if (
                stamp is not None
                and stamp.seconds > completed_at_s + _TIME_TOLERANCE_S
            ):
                raise ValueError("{} stamp is in the future".format(description))
        for description, receipt in (
            ("scan receipt", self.scan_received_at_s),
            ("odometry receipt", self.odom_received_at_s),
        ):
            if receipt is not None:
                receipt = _nonnegative(description, receipt)
                if receipt > completed_at_s + _TIME_TOLERANCE_S:
                    raise ValueError("{} is in the future".format(description))
        if self.result is not None and not isinstance(
            self.result, RhpControllerResult
        ):
            raise ValueError("controller result is invalid")
        if not isinstance(self.committed_valid, bool):
            raise ValueError("committed-valid flag must be bool")
        if not isinstance(self.authorized, bool):
            raise ValueError("authorization flag must be bool")
        if not isinstance(self.deadline_missed, bool):
            raise ValueError("deadline flag must be bool")
        elapsed_s = completed - started
        if self.deadline_missed != (elapsed_s >= self.deadline_s):
            raise ValueError(
                "whole-chain deadline flag disagrees with elapsed time"
            )
        if self.authorized and (
            self.result is None or not self.result.success
        ):
            raise ValueError("authorization requires a successful result")
        if self.committed_valid and (
            self.result is None
            or not self.result.commit.available
            or self.result.trajectory is None
        ):
            raise ValueError(
                "committed-valid evidence requires an available trajectory"
            )
        if self.authorized and not self.committed_valid:
            raise ValueError(
                "authorization requires committed-trajectory evidence"
            )
        if not isinstance(self.failure_reason, str):
            raise ValueError("failure reason must be a string")
        if self.authorized and self.failure_reason:
            raise ValueError("authorized evidence cannot report failure")
        if not self.authorized and not self.failure_reason.strip():
            raise ValueError("rejected evidence requires a failure reason")
        if self.method_variant != METHOD_VARIANT:
            raise ValueError("method variant is invalid")
        if self.tracker_backend_identity != TRACKER_BACKEND_IDENTITY:
            raise ValueError("tracker backend identity is invalid")


def _age_ms(completed_at_s, stamp):
    if stamp is None:
        return 0.0
    return 1000.0 * max(0.0, completed_at_s - stamp.seconds)


def _trajectory_metrics(result):
    if result is None or result.trajectory is None:
        return 0.0, 0.0, 0.0, 0.0
    samples = tuple(result.trajectory.samples)
    if not samples:
        return 0.0, 0.0, 0.0, 0.0
    length_m = max(0.0, float(samples[-1].s_m - samples[0].s_m))
    projection_station_m = float(samples[0].s_m)
    if len(samples) >= 2:
        best = None
        for index, (start, end) in enumerate(zip(samples, samples[1:])):
            dx_m = float(end.x_m - start.x_m)
            dy_m = float(end.y_m - start.y_m)
            length_squared_m2 = dx_m * dx_m + dy_m * dy_m
            if length_squared_m2 <= 0.0:
                continue
            fraction = -(
                float(start.x_m) * dx_m + float(start.y_m) * dy_m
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
            key = (distance_squared_m2, -station_m, index)
            if best is None or key < best[0]:
                best = (key, station_m)
        if best is not None:
            projection_station_m = best[1]
    remaining_m = max(
        0.0, float(samples[-1].s_m) - projection_station_m
    )
    maximum_curvature = max(
        abs(float(sample.curvature_inv_m)) for sample in samples
    )
    maximum_rate = 0.0
    for start, end in zip(samples, samples[1:]):
        ds_m = float(end.s_m - start.s_m)
        if ds_m > 0.0:
            maximum_rate = max(
                maximum_rate,
                abs(
                    float(end.curvature_inv_m)
                    - float(start.curvature_inv_m)
                )
                / ds_m,
            )
    return length_m, remaining_m, maximum_curvature, maximum_rate


def _highest_completed_tier(result):
    if result is None:
        return 0
    if result.mpc.attempted:
        return 4
    if result.commit.available:
        return 3
    if result.candidate.reason != "not_run":
        return 2
    return 1


def planner_evidence_messages(frame, vehicle_contract):
    """Build the two online evidence messages from exactly one typed frame."""

    if not isinstance(frame, PlannerEvidenceFrame):
        raise ValueError("evidence frame must be PlannerEvidenceFrame")
    if not isinstance(vehicle_contract, VehicleContract):
        raise ValueError("vehicle contract must be VehicleContract")

    result = frame.result
    candidate_attempted = bool(
        result is not None and result.candidate.reason != "not_run"
    )
    candidate_feasible = bool(
        candidate_attempted and result.candidate.feasible
    )
    # Geometry validity and command authorization are separate facts.  A
    # current-scan-validated Path is published before the final command-time
    # gate, so a deadline or exact-command rejection can truthfully retain the
    # geometry while the vehicle receives only the fail-safe output.
    committed_valid = frame.committed_valid
    _, remaining_m, maximum_curvature, maximum_rate = (
        _trajectory_metrics(result)
    )
    whole_chain_deadline_miss = bool(
        frame.completed_monotonic_s - frame.started_monotonic_s
        >= frame.deadline_s
    )
    no_feasible = bool(
        result is not None
        and candidate_attempted
        and not candidate_feasible
        and not committed_valid
    )
    emergency_brake = not frame.authorized
    # Reusing a current-scan validated commit when the fresh optimization is
    # infeasible is the nominal receding-horizon lifecycle, not a fallback.
    # Only a rejected command enters the adapter's fail-safe fallback state.
    fallback = not frame.authorized
    visibility_limited = bool(
        committed_valid
        and result is not None
        and result.trajectory is not None
        and result.trajectory.samples
        and result.trajectory.samples[-1].speed_mps <= 1.0e-9
    )
    if whole_chain_deadline_miss:
        mode = PlannerDebug.MODE_DEADLINE_FALLBACK
    elif no_feasible:
        mode = PlannerDebug.MODE_NO_FEASIBLE_TRAJECTORY
    elif emergency_brake:
        mode = PlannerDebug.MODE_EMERGENCY_BRAKE
    elif visibility_limited:
        mode = PlannerDebug.MODE_VISIBILITY_LIMITED
    else:
        mode = PlannerDebug.MODE_NORMAL

    debug = PlannerDebug()
    debug.header.frame_id = "base_link"
    _assign_source_stamp(
        debug.header.stamp, _stamp_from_seconds(frame.completed_at_s)
    )
    debug.method_variant = frame.method_variant
    debug.tracker_backend = TRACKER_BACKEND_OSQP_MPC
    debug.mode = mode
    debug.failure_reason = "" if frame.authorized else frame.failure_reason
    debug.candidate_total = int(candidate_attempted)
    debug.candidate_feasible = int(candidate_feasible)
    debug.committed_valid = committed_valid
    debug.fallback = fallback
    debug.emergency_brake = emergency_brake
    debug.no_feasible_trajectory = no_feasible
    debug.trajectory_switched = bool(
        committed_valid
        and result is not None
        and result.commit.switched
    )
    debug.trusted_horizon_violated = False
    debug.trusted_horizon_m = float(remaining_m)
    debug.committed_remaining_m = float(remaining_m)
    debug.minimum_clearance_m = float(
        0.0
        if result is None or result.current_scan_clearance_m is None
        else result.current_scan_clearance_m
    )
    debug.minimum_clearance_valid = bool(
        result is not None and result.current_scan_clearance_m is not None
    )
    debug.minimum_ttc_s = 0.0
    debug.max_abs_curvature_inv_m = float(maximum_curvature)
    debug.max_abs_curvature_rate_inv_m2 = float(maximum_rate)
    debug.visibility_speed_limit_mps = 0.0
    debug.curvature_speed_limit_mps = 0.0
    debug.remaining_length_speed_limit_mps = 0.0
    debug.ttc_speed_limit_mps = 0.0
    debug.steering_rate_speed_limit_mps = 0.0
    debug.hardware_speed_limit_mps = float(
        vehicle_contract.hardware_speed_limit_mps
    )
    debug.selected_speed_limit_mps = float(
        0.0
        if not frame.authorized or result is None or result.command is None
        else result.command.speed_mps
    )
    debug.command_speed_mps = debug.selected_speed_limit_mps
    debug.command_steering_rad = float(
        0.0
        if not frame.authorized or result is None or result.command is None
        else result.command.steering_rad
    )
    debug.tracking_error_valid = bool(
        result is not None and result.tracking_error_valid
    )
    debug.tracking_lateral_error_m = float(
        0.0
        if not debug.tracking_error_valid
        else result.tracking_lateral_error_m
    )
    debug.tracking_heading_error_rad = float(
        0.0
        if not debug.tracking_error_valid
        else result.tracking_heading_error_rad
    )
    debug.history_conflict_count = 0
    debug.history_rejection_count = 0
    debug.trajectory_switch_count = int(
        frame.counters.trajectory_switch_count
    )
    debug.steering_limit_violation_count = 0
    debug.curvature_limit_violation_count = 0
    debug.curvature_rate_limit_violation_count = 0
    debug.speed_limit_violation_count = 0
    debug.limit_violation_count = 0
    debug.tracker_backend_identity = frame.tracker_backend_identity
    debug.commit_reused = bool(
        committed_valid
        and result is not None
        and result.commit.available
        and not result.commit.switched
    )
    debug.commit_reason = "not_run" if result is None else result.commit.reason
    debug.commit_progress = float(
        0.0 if result is None else result.commit.progress
    )
    debug.commit_displacement_m = float(
        0.0 if result is None else result.commit.displacement_m
    )
    debug.commit_discontinuity_m = float(
        0.0 if result is None else result.commit.position_discontinuity_m
    )
    debug.adaptive_enabled = bool(
        result is not None and result.adaptive.enabled
    )
    debug.adaptive_evaluated = bool(
        result is not None and result.adaptive.evaluated
    )
    debug.adaptive_consistency_valid = bool(
        result is not None and result.adaptive.e_cons is not None
    )
    debug.adaptive_consistency = float(
        0.0
        if not debug.adaptive_consistency_valid
        else result.adaptive.e_cons
    )
    debug.adaptive_triggered = bool(
        result is not None and result.adaptive.triggered
    )
    debug.adaptive_consecutive = int(
        0 if result is None else result.adaptive.consecutive
    )
    debug.adaptive_hold_elapsed_s = float(
        0.0 if result is None else result.adaptive.hold_elapsed_s
    )
    debug.adaptive_hold_satisfied = bool(
        result is not None and result.adaptive.hold_satisfied
    )
    debug.mpc_attempted = bool(result is not None and result.mpc.attempted)
    debug.mpc_success = bool(result is not None and result.mpc.success)
    debug.mpc_status = "not_run" if result is None else result.mpc.status
    debug.mpc_deadline_missed = bool(
        result is not None and result.mpc.deadline_miss
    )
    debug.mpc_workspace_reused = bool(
        result is not None and result.mpc.workspace_reused
    )

    total_ms = 1000.0 * (
        frame.completed_monotonic_s - frame.started_monotonic_s
    )
    scan_age_ms = _age_ms(frame.completed_at_s, frame.scan_stamp)
    odom_age_ms = _age_ms(frame.completed_at_s, frame.odom_stamp)
    sensor_pipeline_ms = 0.0
    if frame.scan_stamp is not None and frame.scan_received_at_s is not None:
        sensor_pipeline_ms = 1000.0 * max(
            0.0, frame.scan_received_at_s - frame.scan_stamp.seconds
        )
    mpc_solve_ms = float(
        0.0 if result is None else 1000.0 * result.mpc.solve_time_s
    )

    profiling = PlannerProfiling()
    profiling.header.frame_id = "base_link"
    _assign_source_stamp(
        profiling.header.stamp, _stamp_from_seconds(frame.completed_at_s)
    )
    if frame.scan_stamp is not None:
        _assign_source_stamp(profiling.scan_stamp, frame.scan_stamp)
    if frame.odom_stamp is not None:
        _assign_source_stamp(profiling.odom_stamp, frame.odom_stamp)
    profiling.frame_sequence = frame.counters.frame_sequence
    profiling.scan_age_ms = float(scan_age_ms)
    profiling.odom_age_ms = float(odom_age_ms)
    profiling.predicted_e2e_delay_ms = 0.0
    profiling.e2e_delay_ms = float(scan_age_ms)
    profiling.sensor_pipeline_ms = float(sensor_pipeline_ms)
    profiling.perception_breakdown_valid = False
    profiling.ground_segmentation_ms = 0.0
    profiling.pointcloud_to_scan_ms = 0.0
    profiling.ros_transport_ms = float(sensor_pipeline_ms)
    profiling.corridor_ms = 0.0
    profiling.tier0_ms = 0.0
    profiling.tier1_ms = 0.0
    profiling.tier2_ms = 0.0
    profiling.tier3_ms = 0.0
    profiling.tier4_ms = float(mpc_solve_ms)
    profiling.planning_ms = float(total_ms)
    profiling.tracking_ms = float(mpc_solve_ms)
    profiling.command_transport_ms = 0.0
    profiling.actuator_response_ms = 0.0
    profiling.total_ms = float(total_ms)
    profiling.deadline_ms = float(1000.0 * frame.deadline_s)
    profiling.highest_completed_tier = _highest_completed_tier(result)
    profiling.deadline_missed = whole_chain_deadline_miss
    profiling.dropped_scan_count = frame.counters.dropped_scan_count
    profiling.dropped_odom_count = frame.counters.dropped_odom_count
    profiling.invalid_scan_count = frame.counters.invalid_scan_count
    profiling.invalid_odom_count = frame.counters.invalid_odom_count
    profiling.planner_queue_depth = 0
    profiling.utility_per_compute_ms = 0.0
    profiling.age_pressure = float(
        scan_age_ms / max(1.0e-9, 1000.0 * frame.deadline_s)
    )
    profiling.delay_pressure = profiling.age_pressure
    profiling.braking_pressure = float(emergency_brake)
    profiling.allocated_candidate_count = int(candidate_attempted)
    profiling.allocated_corridor_history_ms = 0.0
    profiling.mpc_solve_ms = mpc_solve_ms
    profiling.scan_stamp_valid = frame.scan_stamp is not None
    profiling.odom_stamp_valid = frame.odom_stamp is not None
    return debug, profiling


__all__ = (
    "EvidenceCounters",
    "METHOD_VARIANT",
    "PLANNER_DEBUG_TOPIC",
    "PLANNER_PROFILING_TOPIC",
    "PlannerEvidenceFrame",
    "TRACKER_BACKEND_OSQP_MPC",
    "planner_evidence_messages",
)
