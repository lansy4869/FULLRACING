"""One-frame pulse-consistent rollout primitives for SN-LPTG v12.

This module is deliberately ROS-independent and does not modify the frozen
SN-LPTG core.  It evaluates a finite pulse policy: propagate the previously
executed steering through the inherited control delay, apply one candidate
steering pulse (20 ms by default), and then return to the frozen v8 base
steering for the remainder of the scan-local horizon.

The existing audited footprint, braking/reachability, common-gate passage and
terminal-reentry kernels remain authoritative.  This module only supplies the
piecewise-exact SE(2) poses and a strict single-candidate adapter around those
kernels.  It does not itself authorize an online command.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from .sn_lptg import (
    SnLptgArcEvaluation,
    SnLptgConfig,
    SnLptgScan,
    _arc_evaluation,
    _make_terminal_reentry_context,
    _terminal_reentry_metrics,
    footprint_clearance_profiles,
)


PULSE_DURATION_S = 0.020
PULSE_ROLLOUT_MODEL = "previous_then_one_frame_candidate_then_v8_base"


def _readonly(values, dtype=np.float64):
    array = np.asarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def _finite_scalar(value):
    try:
        resolved = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return resolved if math.isfinite(resolved) else None


def _arc_displacement(curvature_inv_m, distance_m):
    """Return exact local-frame ``x, y, yaw`` for constant curvature."""

    curvature = np.asarray(curvature_inv_m, dtype=np.float64)
    distance = np.asarray(distance_m, dtype=np.float64)
    curvature, distance = np.broadcast_arrays(curvature, distance)
    yaw = curvature * distance
    x = np.empty_like(yaw)
    y = np.empty_like(yaw)
    straight = np.abs(curvature) <= 1.0e-12
    x[straight] = distance[straight]
    y[straight] = 0.0
    curved = ~straight
    x[curved] = np.sin(yaw[curved]) / curvature[curved]
    y[curved] = (1.0 - np.cos(yaw[curved])) / curvature[curved]
    return x, y, yaw


def _compose_pose(x, y, yaw, local_x, local_y, local_yaw):
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    return (
        x + cosine * local_x - sine * local_y,
        y + sine * local_x + cosine * local_y,
        yaw + local_yaw,
    )


def _stations_with_switch_boundaries(path_length_m, rollout_step_m,
                                    switch_boundaries_m):
    """Return a monotone grid that samples every policy switch exactly.

    Adding the switch stations can only split an existing interval, so the
    maximum spacing remains bounded by ``rollout_step_m``.  A boundary that is
    numerically coincident with an existing station replaces that station
    instead of creating a near-zero interval.
    """

    segment_count = int(math.ceil(path_length_m / rollout_step_m))
    stations = np.linspace(
        0.0, path_length_m, segment_count + 1, dtype=np.float64,
    )
    tolerance = max(1.0e-12, rollout_step_m * 1.0e-12)
    for boundary in switch_boundaries_m:
        boundary = float(boundary)
        nearest = int(np.argmin(np.abs(stations - boundary)))
        if abs(float(stations[nearest]) - boundary) <= tolerance:
            # Preserve the frozen uniform-grid bit pattern when it already
            # represents the switch to numerical precision.
            continue
        else:
            stations = np.sort(np.append(stations, boundary))
    if (
        stations.size < 2
        or np.any(np.diff(stations) <= 0.0)
        or float(np.max(np.diff(stations))) > rollout_step_m + tolerance
    ):
        raise ValueError("pulse station grid is invalid")
    return stations


def _larger_magnitude_curvature(left, right):
    """Choose the adjacent curvature that gives the tighter lateral cap."""

    left_array, right_array = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    return np.where(
        np.abs(left_array) >= np.abs(right_array), left_array, right_array,
    )


@dataclass(frozen=True)
class PulseRolloutBatch:
    """Immutable exact poses for one or more candidate pulse actions."""

    stations_m: np.ndarray
    poses_vehicle_m: np.ndarray
    curvature_inv_m: np.ndarray
    candidate_steering_rad: np.ndarray
    previous_steering_rad: float
    base_steering_rad: float
    reference_speed_mps: float
    delay_distance_m: float
    pulse_distance_m: float
    pulse_duration_s: float = PULSE_DURATION_S


@dataclass(frozen=True)
class PulseCandidateEvidence:
    """Finite summary of one base-versus-pulse exact evaluation.

    ``evaluated`` is true only when both audited arc evaluations are valid.
    ``admissible_geometry`` additionally requires non-decreasing clearance and
    the unchanged terminal/re-entry gate.  Robust time bounds and asynchronous
    handoff identity intentionally remain responsibilities of the caller.

    Invalid inputs and infeasible arcs return finite sentinel scalars and no
    arc object; they never raise an optimistic result.
    """

    evaluated: bool
    admissible_geometry: bool
    reason: str
    base_reason: str
    candidate_reason: str
    base_evaluation: Optional[SnLptgArcEvaluation]
    candidate_evaluation: Optional[SnLptgArcEvaluation]
    passage_time_gain_s: float
    base_minimum_clearance_m: float
    candidate_minimum_clearance_m: float
    candidate_minimum_braking_speed_mps: float
    candidate_minimum_reachable_speed_mps: float
    terminal_lateral_delta_m: float
    terminal_heading_delta_rad: float
    terminal_heading_degradation_rad: float
    terminal_rejoin_time_s: float
    terminal_gate_passed: bool
    delay_distance_m: float
    pulse_distance_m: float
    pulse_duration_s: float = PULSE_DURATION_S


def _invalid_evidence(reason, *, base_reason="not_evaluated",
                      candidate_reason="not_evaluated",
                      delay_distance_m=0.0, pulse_distance_m=0.0,
                      pulse_duration_s=PULSE_DURATION_S,
                      base_evaluation=None, candidate_evaluation=None):
    duration = _finite_scalar(pulse_duration_s)
    return PulseCandidateEvidence(
        evaluated=False,
        admissible_geometry=False,
        reason=str(reason),
        base_reason=str(base_reason),
        candidate_reason=str(candidate_reason),
        base_evaluation=base_evaluation,
        candidate_evaluation=candidate_evaluation,
        passage_time_gain_s=0.0,
        base_minimum_clearance_m=(
            float(base_evaluation.minimum_clearance_m)
            if base_evaluation is not None and base_evaluation.valid
            else -1.0
        ),
        candidate_minimum_clearance_m=(
            float(candidate_evaluation.minimum_clearance_m)
            if candidate_evaluation is not None and candidate_evaluation.valid
            else -1.0
        ),
        candidate_minimum_braking_speed_mps=(
            float(candidate_evaluation.minimum_braking_speed_mps)
            if candidate_evaluation is not None and candidate_evaluation.valid
            else -1.0
        ),
        candidate_minimum_reachable_speed_mps=(
            float(candidate_evaluation.minimum_reachable_speed_mps)
            if candidate_evaluation is not None and candidate_evaluation.valid
            else -1.0
        ),
        terminal_lateral_delta_m=0.0,
        terminal_heading_delta_rad=0.0,
        terminal_heading_degradation_rad=0.0,
        terminal_rejoin_time_s=0.0,
        terminal_gate_passed=False,
        delay_distance_m=max(float(delay_distance_m), 0.0),
        pulse_distance_m=max(float(pulse_distance_m), 0.0),
        pulse_duration_s=max(duration, 0.0) if duration is not None else 0.0,
    )


def _validated_rollout_inputs(
    candidate_steering_rad,
    previous_steering_rad,
    base_steering_rad,
    reference_speed_mps,
    config,
):
    if not isinstance(config, SnLptgConfig):
        raise TypeError("config must be SnLptgConfig")
    candidate = np.asarray(candidate_steering_rad, dtype=np.float64)
    if candidate.ndim == 0:
        candidate = candidate.reshape(1)
    if candidate.ndim != 1 or candidate.size == 0:
        raise ValueError("candidate steering must be a non-empty vector")
    previous = _finite_scalar(previous_steering_rad)
    base = _finite_scalar(base_steering_rad)
    speed = _finite_scalar(reference_speed_mps)
    if (
        previous is None
        or base is None
        or speed is None
        or not np.all(np.isfinite(candidate))
    ):
        raise ValueError("pulse rollout inputs must be finite")
    if speed < 0.0 or speed > config.hardware_max_speed_mps:
        raise ValueError("reference speed is outside the hardware interval")
    steering = np.concatenate((candidate, np.asarray((previous, base))))
    if np.any(np.abs(steering) > config.maximum_steering_rad):
        raise ValueError("steering is outside the configured interval")
    return candidate, previous, base, speed


def rollout_one_frame_pulse_arcs(
    candidate_steering_rad,
    previous_steering_rad,
    base_steering_rad,
    reference_speed_mps,
    config=None,
    *,
    pulse_duration_s=PULSE_DURATION_S,
):
    """Roll out exact ``previous -> candidate pulse -> base`` policies.

    The finite pulse duration is converted to arc length with the same frozen
    reference-speed convention used by the inherited control-delay prefix.
    The default remains one nominal 20 ms frame.  Every returned array owns
    immutable storage.
    """

    cfg = config or SnLptgConfig()
    candidate, previous, base, speed = _validated_rollout_inputs(
        candidate_steering_rad,
        previous_steering_rad,
        base_steering_rad,
        reference_speed_mps,
        cfg,
    )
    pulse_duration = _finite_scalar(pulse_duration_s)
    if pulse_duration is None or pulse_duration <= 0.0:
        raise ValueError("pulse duration must be finite and positive")
    effective_speed = max(speed, cfg.minimum_speed_mps)
    delay_distance = effective_speed * cfg.control_delay_s
    pulse_distance = effective_speed * pulse_duration
    if delay_distance + pulse_distance >= cfg.maximum_path_length_m:
        raise ValueError("delay and pulse leave no v8 base suffix")

    pulse_end_distance = delay_distance + pulse_distance
    stations = _stations_with_switch_boundaries(
        cfg.maximum_path_length_m,
        cfg.rollout_step_m,
        (delay_distance, pulse_end_distance),
    )
    count = candidate.size
    station_grid = np.broadcast_to(stations[None, :], (count, stations.size))
    previous_curvature = math.tan(previous) / cfg.wheelbase_m
    candidate_curvature = np.tan(candidate) / cfg.wheelbase_m
    base_curvature = math.tan(base) / cfg.wheelbase_m

    previous_distance = np.minimum(station_grid, delay_distance)
    x, y, yaw = _arc_displacement(
        np.full_like(station_grid, previous_curvature), previous_distance
    )

    pulse_station = np.clip(
        station_grid - delay_distance, 0.0, pulse_distance
    )
    px, py, pyaw = _arc_displacement(
        candidate_curvature[:, None], pulse_station
    )
    x, y, yaw = _compose_pose(x, y, yaw, px, py, pyaw)

    suffix_station = np.maximum(
        station_grid - delay_distance - pulse_distance, 0.0
    )
    sx, sy, syaw = _arc_displacement(base_curvature, suffix_station)
    x, y, yaw = _compose_pose(x, y, yaw, sx, sy, syaw)

    poses = np.stack((x, y, yaw), axis=2)
    curvature = np.full_like(station_grid, base_curvature)
    pulse_interior = (
        (station_grid > delay_distance)
        & (station_grid < pulse_end_distance)
    )
    curvature[pulse_interior] = np.broadcast_to(
        candidate_curvature[:, None], station_grid.shape
    )[pulse_interior]
    curvature[station_grid < delay_distance] = previous_curvature

    # Curvature is sampled at poses while the speed recurrence operates across
    # station intervals.  At both discontinuities retain the tighter of the
    # two adjacent lateral-acceleration limits; otherwise a sub-step pulse can
    # disappear from the dynamic profile even though its exact SE(2) motion is
    # present in the poses.
    delay_index = int(np.argmin(np.abs(stations - delay_distance)))
    pulse_end_index = int(np.argmin(np.abs(stations - pulse_end_distance)))
    boundary_tolerance = max(1.0e-12, cfg.rollout_step_m * 1.0e-12)
    if (
        abs(float(stations[delay_index]) - delay_distance) > boundary_tolerance
        or abs(
            float(stations[pulse_end_index]) - pulse_end_distance
        ) > boundary_tolerance
    ):
        raise RuntimeError("pulse switch boundary is missing from station grid")
    curvature[:, delay_index] = _larger_magnitude_curvature(
        previous_curvature, candidate_curvature,
    )
    curvature[:, pulse_end_index] = _larger_magnitude_curvature(
        candidate_curvature, base_curvature,
    )

    return PulseRolloutBatch(
        stations_m=_readonly(np.array(stations, copy=True)),
        poses_vehicle_m=_readonly(np.array(poses, copy=True)),
        curvature_inv_m=_readonly(np.array(curvature, copy=True)),
        candidate_steering_rad=_readonly(np.array(candidate, copy=True)),
        previous_steering_rad=float(previous),
        base_steering_rad=float(base),
        reference_speed_mps=float(speed),
        delay_distance_m=float(delay_distance),
        pulse_distance_m=float(pulse_distance),
        pulse_duration_s=float(pulse_duration),
    )


def _scan_is_strict(scan, config):
    if not isinstance(scan, SnLptgScan):
        return False, "invalid_scan"
    points = np.asarray(scan.points_vehicle_m)
    uncertainty = np.asarray(scan.point_uncertainty_m)
    angles = np.asarray(scan.beam_angles_rad)
    free_ranges = np.asarray(scan.free_ranges_m)
    known = np.asarray(scan.known_beam_mask)
    arrays = (points, uncertainty, angles, free_ranges, known)
    if any(bool(array.flags.writeable) for array in arrays):
        return False, "mutable_scan"
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or uncertainty.shape != (points.shape[0],)
        or angles.ndim != 1
        or free_ranges.shape != angles.shape
        or known.shape != angles.shape
        or known.dtype != np.bool_
    ):
        return False, "invalid_scan_shape"
    if (
        not np.all(np.isfinite(points))
        or not np.all(np.isfinite(uncertainty))
        or np.any(uncertainty < 0.0)
        or not np.all(np.isfinite(angles))
        or not np.all(np.isfinite(free_ranges[known]))
    ):
        return False, "nonfinite_scan"
    scalar = (
        scan.receipt_age_s,
        scan.range_max_m,
    )
    if any(_finite_scalar(value) is None for value in scalar):
        return False, "nonfinite_scan"
    if (
        isinstance(scan.source_stamp_ns, bool)
        or not isinstance(scan.source_stamp_ns, int)
        or scan.source_stamp_ns < 0
        or isinstance(scan.receipt_stamp_ns, bool)
        or not isinstance(scan.receipt_stamp_ns, int)
        or scan.receipt_stamp_ns < 0
        or scan.receipt_age_s < 0.0
        or scan.receipt_age_s > config.maximum_scan_age_s
        or scan.range_max_m <= 0.0
        or scan.informed_beam_count < config.minimum_informed_beams
    ):
        return False, "invalid_scan_identity"
    return True, "valid"


def evaluate_pulse_candidate_once(
    prepared_scan,
    candidate_steering_rad,
    base_steering_rad,
    previous_steering_rad,
    reference_speed_mps,
    initial_speed_mps,
    common_gate_distance_m,
    target_heading_rad,
    *,
    allowed_steering_interval_rad=None,
    config=None,
    pulse_duration_s=PULSE_DURATION_S,
):
    """Evaluate one exact pulse against the exact zero-residual baseline.

    This function is fail-closed: malformed, mutable or non-finite evidence
    returns ``evaluated=False`` with finite sentinel summaries.  A successful
    return has two valid audited arc evaluations whose profile arrays are
    immutable.  It does not apply the robust-time or asynchronous certificate
    gates, so ``admissible_geometry`` must not be treated as online authority.
    """

    cfg = config or SnLptgConfig()
    if not isinstance(cfg, SnLptgConfig):
        return _invalid_evidence("invalid_config")
    scan_valid, scan_reason = _scan_is_strict(prepared_scan, cfg)
    if not scan_valid:
        return _invalid_evidence(scan_reason)

    numeric = tuple(_finite_scalar(value) for value in (
        candidate_steering_rad,
        base_steering_rad,
        previous_steering_rad,
        reference_speed_mps,
        initial_speed_mps,
        common_gate_distance_m,
        target_heading_rad,
        pulse_duration_s,
    ))
    if any(value is None for value in numeric):
        return _invalid_evidence("nonfinite_input")
    candidate, base, previous, reference, initial, gate, heading, duration = numeric
    if (
        reference < 0.0
        or reference > cfg.hardware_max_speed_mps
        or initial < 0.0
        or initial > cfg.hardware_max_speed_mps
        or duration <= 0.0
        or gate < cfg.gate_min_distance_m
        or gate > cfg.gate_max_distance_m
        or math.cos(heading) < cfg.minimum_gate_crossing_cosine
    ):
        return _invalid_evidence("input_out_of_bounds")

    lower = -cfg.maximum_steering_rad
    upper = cfg.maximum_steering_rad
    if allowed_steering_interval_rad is not None:
        try:
            interval = tuple(float(value) for value in allowed_steering_interval_rad)
        except (TypeError, ValueError, OverflowError):
            return _invalid_evidence("invalid_steering_interval")
        if (
            len(interval) != 2
            or not all(math.isfinite(value) for value in interval)
        ):
            return _invalid_evidence("invalid_steering_interval")
        lower = max(lower, interval[0])
        upper = min(upper, interval[1])
    if lower > upper or any(
        steering < lower or steering > upper
        for steering in (candidate, base, previous)
    ):
        return _invalid_evidence("steering_out_of_bounds")

    try:
        rollout = rollout_one_frame_pulse_arcs(
            (base, candidate), previous, base, reference, cfg,
            pulse_duration_s=duration,
        )
        clearances = footprint_clearance_profiles(
            prepared_scan.points_vehicle_m,
            prepared_scan.point_uncertainty_m,
            rollout.poses_vehicle_m,
            cfg,
        )
        base_eval = _arc_evaluation(
            0, base, rollout.stations_m,
            rollout.poses_vehicle_m[0], rollout.curvature_inv_m[0],
            clearances[0], gate, heading, prepared_scan.receipt_age_s,
            initial, cfg,
        )
        candidate_eval = _arc_evaluation(
            3, candidate, rollout.stations_m,
            rollout.poses_vehicle_m[1], rollout.curvature_inv_m[1],
            clearances[1], gate, heading, prepared_scan.receipt_age_s,
            initial, cfg,
        )
    except (ArithmeticError, TypeError, ValueError, OverflowError):
        return _invalid_evidence("evaluation_fault")

    if not base_eval.valid or not candidate_eval.valid:
        return _invalid_evidence(
            "base_infeasible" if not base_eval.valid else "candidate_infeasible",
            base_reason=base_eval.reason,
            candidate_reason=candidate_eval.reason,
            delay_distance_m=rollout.delay_distance_m,
            pulse_distance_m=rollout.pulse_distance_m,
            pulse_duration_s=rollout.pulse_duration_s,
            base_evaluation=base_eval if base_eval.valid else None,
            candidate_evaluation=(candidate_eval if candidate_eval.valid else None),
        )

    clearance_not_worse = bool(
        candidate_eval.minimum_clearance_m
        + cfg.clearance_comparison_tolerance_m
        >= base_eval.minimum_clearance_m
    )
    terminal_context = _make_terminal_reentry_context(
        base_eval, heading, base, lower, upper, cfg,
        stations_m=rollout.stations_m,
    )
    terminal = _terminal_reentry_metrics(
        base_eval, candidate_eval, heading, base, lower, upper, cfg,
        terminal_context=terminal_context,
    )
    terminal_values = (
        terminal.lateral_delta_m,
        terminal.heading_delta_rad,
        terminal.heading_degradation_rad,
        terminal.rejoin_time_s,
    )
    if not all(math.isfinite(float(value)) for value in terminal_values):
        return _invalid_evidence(
            "terminal_nonfinite",
            base_reason=base_eval.reason,
            candidate_reason=candidate_eval.reason,
            delay_distance_m=rollout.delay_distance_m,
            pulse_distance_m=rollout.pulse_distance_m,
            pulse_duration_s=rollout.pulse_duration_s,
            base_evaluation=base_eval,
            candidate_evaluation=candidate_eval,
        )

    if not clearance_not_worse:
        reason = "candidate_clearance_below_base"
    elif not terminal.passed:
        reason = "terminal_reentry_gate"
    else:
        reason = "valid"
    gain = base_eval.passage_time_s - candidate_eval.passage_time_s
    evidence = PulseCandidateEvidence(
        evaluated=True,
        admissible_geometry=bool(clearance_not_worse and terminal.passed),
        reason=reason,
        base_reason=base_eval.reason,
        candidate_reason=candidate_eval.reason,
        base_evaluation=base_eval,
        candidate_evaluation=candidate_eval,
        passage_time_gain_s=float(gain),
        base_minimum_clearance_m=float(base_eval.minimum_clearance_m),
        candidate_minimum_clearance_m=float(
            candidate_eval.minimum_clearance_m
        ),
        candidate_minimum_braking_speed_mps=float(
            candidate_eval.minimum_braking_speed_mps
        ),
        candidate_minimum_reachable_speed_mps=float(
            candidate_eval.minimum_reachable_speed_mps
        ),
        terminal_lateral_delta_m=float(terminal.lateral_delta_m),
        terminal_heading_delta_rad=float(terminal.heading_delta_rad),
        terminal_heading_degradation_rad=float(
            terminal.heading_degradation_rad
        ),
        terminal_rejoin_time_s=float(terminal.rejoin_time_s),
        terminal_gate_passed=bool(terminal.passed),
        delay_distance_m=float(rollout.delay_distance_m),
        pulse_distance_m=float(rollout.pulse_distance_m),
        pulse_duration_s=float(rollout.pulse_duration_s),
    )
    scalar_evidence = (
        evidence.passage_time_gain_s,
        evidence.base_minimum_clearance_m,
        evidence.candidate_minimum_clearance_m,
        evidence.candidate_minimum_braking_speed_mps,
        evidence.candidate_minimum_reachable_speed_mps,
        evidence.terminal_lateral_delta_m,
        evidence.terminal_heading_delta_rad,
        evidence.terminal_heading_degradation_rad,
        evidence.terminal_rejoin_time_s,
        evidence.delay_distance_m,
        evidence.pulse_distance_m,
        evidence.pulse_duration_s,
    )
    if not all(math.isfinite(value) for value in scalar_evidence):
        return _invalid_evidence("nonfinite_output")
    return evidence


__all__: Tuple[str, ...] = (
    "PULSE_DURATION_S",
    "PULSE_ROLLOUT_MODEL",
    "PulseCandidateEvidence",
    "PulseRolloutBatch",
    "evaluate_pulse_candidate_once",
    "rollout_one_frame_pulse_arcs",
)
