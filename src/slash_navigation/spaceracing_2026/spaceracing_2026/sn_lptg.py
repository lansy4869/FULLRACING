"""Scan-native local passage-time gradient (SN-LPTG), without ROS.

The selector compares the inherited steering command with two symmetric
counterfactuals at one common, scan-native progress gate.  Their passage
times are physical seconds obtained from curvature, braking and longitudinal
reachability limits.  A central difference proposes one residual, which is
rolled out again and admitted only when its conservative time upper bound is
below the parent's lower bound.  Every invalid or inconclusive path returns
the parent command exactly.

This module is a deterministic performance selector, not a collision-avoidance
or emergency-stop certificate.  The configured error bounds only have a
statistical meaning after calibration against same-state counterfactual data.
"""

from dataclasses import dataclass
import math
import time
from typing import Optional, Tuple

import numba
from numba import njit, prange
import numpy as np


SN_LPTG_FOOTPRINT_BACKEND = "numba_float64_exact"
SN_LPTG_NUMBA_VERSION = str(numba.__version__)
SN_LPTG_NUMBA_FASTMATH = False
SN_LPTG_NUMBA_PARALLEL = True
SN_LPTG_NUMBA_THREADS = 4
_SN_LPTG_KERNEL_WARMED = False


@dataclass(frozen=True)
class SnLptgConfig:
    """Geometry, dynamics and admission limits for SN-LPTG."""

    gate_horizon_s: float = 0.90
    gate_min_distance_m: float = 0.80
    gate_max_distance_m: float = 2.50
    neighbor_step_rad: float = 0.0175
    gradient_gain_rad2_per_s: float = 0.015
    maximum_residual_rad: float = 0.035
    minimum_residual_rad: float = 0.001
    rollout_step_m: float = 0.05
    maximum_path_length_m: float = 4.0
    wheelbase_m: float = 0.25
    vehicle_length_m: float = 0.55
    vehicle_width_m: float = 0.293
    laser_x_offset_m: float = 0.12
    maximum_steering_rad: float = 0.4189
    minimum_clearance_m: float = 0.05
    clearance_comparison_tolerance_m: float = 1.0e-9
    hardware_max_speed_mps: float = 3.2
    lateral_accel_mps2: float = 4.5
    braking_decel_mps2: float = 5.0
    longitudinal_accel_mps2: float = 3.0
    minimum_speed_mps: float = 0.10
    control_delay_s: float = 0.10
    maximum_scan_age_s: float = 0.05
    base_error_bound_s: float = 0.0
    candidate_error_bound_s: float = 0.0
    minimum_robust_time_gain_s: float = 0.002
    stopping_buffer_m: float = 0.10
    range_roi_m: float = 6.0
    roi_half_angle_rad: float = 2.40
    minimum_informed_beams: int = 20
    maximum_scan_points: int = 360
    # Leaves roughly 5 ms of a 50 Hz cycle for ROS glue/publication.  The
    # deadline is checked again after the exact candidate and after every
    # analytic refinement rollout.
    compute_budget_ms: float = 15.0
    gate_visibility_half_angle_rad: float = 0.12
    gate_visibility_quantile: float = 0.20
    gate_visibility_minimum_beams: int = 3
    gate_visibility_margin_m: float = 0.02
    minimum_gate_crossing_cosine: float = 0.10
    minimum_probe_time_gain_s: float = 0.0
    speed_feasibility_tolerance_mps: float = 0.05
    collision_tolerance_m: float = 1.0e-6
    curvature_epsilon_inv_m: float = 1.0e-6
    maximum_terminal_lateral_delta_m: float = 0.05
    maximum_terminal_heading_delta_rad: float = 0.06
    maximum_terminal_heading_degradation_rad: float = 0.02
    maximum_terminal_rejoin_time_s: float = 0.65
    terminal_scale_safety_factor: float = 0.98
    maximum_refinement_rollouts: int = 2

    def __post_init__(self):
        positive = (
            self.gate_horizon_s,
            self.gate_min_distance_m,
            self.gate_max_distance_m,
            self.neighbor_step_rad,
            self.gradient_gain_rad2_per_s,
            self.maximum_residual_rad,
            self.rollout_step_m,
            self.maximum_path_length_m,
            self.wheelbase_m,
            self.vehicle_length_m,
            self.vehicle_width_m,
            self.maximum_steering_rad,
            self.hardware_max_speed_mps,
            self.lateral_accel_mps2,
            self.braking_decel_mps2,
            self.longitudinal_accel_mps2,
            self.minimum_speed_mps,
            self.maximum_scan_age_s,
            self.range_roi_m,
            self.roi_half_angle_rad,
            self.compute_budget_ms,
            self.gate_visibility_half_angle_rad,
            self.curvature_epsilon_inv_m,
            self.maximum_terminal_lateral_delta_m,
            self.maximum_terminal_heading_delta_rad,
            self.maximum_terminal_rejoin_time_s,
            self.terminal_scale_safety_factor,
        )
        if any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in positive):
            raise ValueError("SN-LPTG positive limits are invalid")
        nonnegative = (
            self.laser_x_offset_m,
            self.minimum_residual_rad,
            self.minimum_clearance_m,
            self.clearance_comparison_tolerance_m,
            self.control_delay_s,
            self.base_error_bound_s,
            self.candidate_error_bound_s,
            self.minimum_robust_time_gain_s,
            self.stopping_buffer_m,
            self.gate_visibility_margin_m,
            self.minimum_probe_time_gain_s,
            self.speed_feasibility_tolerance_mps,
            self.collision_tolerance_m,
            self.maximum_terminal_heading_degradation_rad,
        )
        if any(not math.isfinite(float(v)) or float(v) < 0.0 for v in nonnegative):
            raise ValueError("SN-LPTG non-negative limits are invalid")
        if self.gate_min_distance_m > self.gate_max_distance_m:
            raise ValueError("gate distance interval is invalid")
        if self.gate_max_distance_m >= self.maximum_path_length_m:
            raise ValueError("rollout must extend beyond the common gate")
        if self.vehicle_length_m < self.wheelbase_m:
            raise ValueError("vehicle length cannot be shorter than wheelbase")
        if self.minimum_residual_rad > self.maximum_residual_rad:
            raise ValueError("residual interval is invalid")
        if not 0.0 <= self.gate_visibility_quantile <= 1.0:
            raise ValueError("gate visibility quantile is invalid")
        if not 0.0 < self.minimum_gate_crossing_cosine <= 1.0:
            raise ValueError("gate crossing cosine is invalid")
        if self.terminal_scale_safety_factor > 1.0:
            raise ValueError("terminal_scale_safety_factor cannot exceed one")
        for name, value in (
            ("minimum_informed_beams", self.minimum_informed_beams),
            ("maximum_scan_points", self.maximum_scan_points),
            ("gate_visibility_minimum_beams", self.gate_visibility_minimum_beams),
        ):
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError("{} must be a positive integer".format(name))
        if (
            isinstance(self.maximum_refinement_rollouts, bool)
            or int(self.maximum_refinement_rollouts) != 2
        ):
            raise ValueError(
                "maximum_refinement_rollouts must remain fixed at two"
            )


@dataclass(frozen=True)
class SnLptgScan:
    """Immutable evidence extracted from exactly one LaserScan."""

    points_vehicle_m: np.ndarray
    point_uncertainty_m: np.ndarray
    beam_angles_rad: np.ndarray
    free_ranges_m: np.ndarray
    known_beam_mask: np.ndarray
    source_stamp_ns: int
    receipt_stamp_ns: int
    receipt_age_s: float
    informed_beam_count: int
    range_max_m: float


@dataclass(frozen=True)
class SnLptgArcEvaluation:
    """Passage-time result for one exact steering candidate."""

    candidate_id: int
    steering_rad: float
    valid: bool
    reason: str
    passage_time_s: float
    gate_arc_length_m: float
    gate_progress_m: float
    minimum_clearance_m: float
    minimum_lateral_speed_mps: float
    minimum_braking_speed_mps: float
    minimum_reachable_speed_mps: float
    trajectory_vehicle_m: np.ndarray
    clearance_profile_m: np.ndarray
    speed_profile_mps: np.ndarray


@dataclass(frozen=True)
class SnLptgDecision:
    """Robust base-versus-gradient decision; the caller chooses shadow/active."""

    selected_steering_rad: float
    selected_speed_mps: float
    proposed_steering_rad: float
    proposed_residual_rad: float
    admitted: bool
    reason: str
    common_gate_distance_m: float
    target_heading_rad: float
    time_gradient_s_per_rad: float
    predicted_time_gain_s: float
    required_time_gain_s: float
    compute_time_ms: float
    source_stamp_ns: int
    receipt_stamp_ns: int
    scan_age_s: float
    evaluations: Tuple[SnLptgArcEvaluation, ...]
    # Finite zero defaults keep legacy fixture construction and pickle
    # equality stable.  ``terminal_reentry_gate_passed=False`` distinguishes
    # those defaults from an actually evaluated zero-error terminal state;
    # core fallbacks with unavailable evidence still report explicit NaNs.
    terminal_lateral_delta_m: float = 0.0
    terminal_heading_delta_rad: float = 0.0
    terminal_heading_degradation_rad: float = 0.0
    terminal_rejoin_time_s: float = 0.0
    residual_scale: float = 0.0
    residual_refinement_rollouts: int = 0
    terminal_reentry_gate_passed: bool = False
    rollout_evaluation_count: int = 0


@dataclass(frozen=True)
class _TerminalReentryMetrics:
    lateral_delta_m: float
    heading_delta_rad: float
    heading_degradation_rad: float
    rejoin_time_s: float
    passed: bool


@dataclass(frozen=True)
class _RolloutContext:
    """Immutable geometry shared only within one scan decision."""

    stations_m: np.ndarray
    prefix_x_m: np.ndarray
    prefix_y_m: np.ndarray
    prefix_yaw_rad: np.ndarray
    suffix_s_m: np.ndarray
    prefix_cosine: np.ndarray
    prefix_sine: np.ndarray
    delay_distance_m: float
    previous_curvature_inv_m: float


@dataclass(frozen=True)
class _TerminalReentryContext:
    """Parent terminal state reused by exact candidates from one decision."""

    stations_m: np.ndarray
    base_x_m: float
    base_y_m: float
    base_yaw_rad: float
    base_gate_speed_mps: float
    target_heading_rad: float
    normal_x: float
    normal_y: float
    base_heading_error_rad: float
    correction_curvature_inv_m: float


def _readonly(values, dtype=np.float64):
    array = np.asarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def _wrapped_angle(values):
    return (values + math.pi) % (2.0 * math.pi) - math.pi


@njit(cache=True, fastmath=False, parallel=True, nogil=True)
def _footprint_clearance_kernel(
    points,
    uncertainty,
    trajectory,
    vehicle_length_m,
    vehicle_width_m,
    wheelbase_m,
):
    """Float64 rectangle-distance kernel with the NumPy operation order."""

    candidate_count = trajectory.shape[0]
    station_count = trajectory.shape[1]
    point_count = points.shape[0]
    result = np.empty((candidate_count, station_count), dtype=np.float64)
    for cell in prange(candidate_count * station_count):
        i = cell // station_count
        j = cell - i * station_count
        yaw = trajectory[i, j, 2]
        cosine = np.cos(yaw)
        sine = np.sin(yaw)
        centre_x = (
            trajectory[i, j, 0]
            + 0.5 * wheelbase_m * cosine
        )
        centre_y = (
            trajectory[i, j, 1]
            + 0.5 * wheelbase_m * sine
        )
        best = np.inf
        for q in range(point_count):
            rel_x = points[q, 0] - centre_x
            rel_y = points[q, 1] - centre_y
            local_x = cosine * rel_x + sine * rel_y
            local_y = -sine * rel_x + cosine * rel_y
            outside_x = max(
                abs(local_x) - 0.5 * vehicle_length_m,
                0.0,
            )
            outside_y = max(
                abs(local_y) - 0.5 * vehicle_width_m,
                0.0,
            )
            distance = np.hypot(outside_x, outside_y) - uncertainty[q]
            # np.min(axis=2) propagates NaN.  Points and uncertainty are
            # validated by the wrapper; retain the historic pose behavior.
            if np.isnan(distance):
                best = np.nan
                break
            if distance < best:
                best = distance
        result[i, j] = best
    return result


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _reachable_speed_profile_kernel(
    stations,
    cap,
    initial,
    longitudinal_accel_mps2,
    braking_decel_mps2,
    hardware_max_speed_mps,
    square_exponent,
):
    """The original forward/backward float64 recurrence, compiled as-is."""

    forward = np.empty_like(cap)
    forward[0] = initial
    for j in range(stations.size - 1):
        ds = stations[j + 1] - stations[j]
        reachable = math.sqrt(max(
            math.pow(forward[j], square_exponent)
            + 2.0 * longitudinal_accel_mps2 * ds,
            0.0,
        ))
        forward[j + 1] = min(
            cap[j + 1],
            reachable,
            hardware_max_speed_mps,
        )
    profile = forward.copy()
    for j in range(profile.size - 2, -1, -1):
        ds = stations[j + 1] - stations[j]
        reachable = math.sqrt(max(
            math.pow(profile[j + 1], square_exponent)
            + 2.0 * braking_decel_mps2 * ds,
            0.0,
        ))
        profile[j] = min(profile[j], reachable)
    return profile


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _integrate_passage_time_kernel(
    stations,
    speeds,
    gate,
    hi,
    square_exponent,
):
    """The original trapezoid/event interpolation recurrence, compiled."""

    total = 0.0
    for j in range(hi - 1):
        denominator = speeds[j] + speeds[j + 1]
        if denominator <= 0.0:
            return math.inf
        total += 2.0 * (stations[j + 1] - stations[j]) / denominator
    lo = hi - 1
    segment = stations[hi] - stations[lo]
    fraction = (gate - stations[lo]) / segment
    gate_speed = math.sqrt(max(
        (1.0 - fraction) * math.pow(speeds[lo], square_exponent)
        + fraction * math.pow(speeds[hi], square_exponent),
        0.0,
    ))
    denominator = speeds[lo] + gate_speed
    if gate > stations[lo] and denominator <= 0.0:
        return math.inf
    total += 2.0 * (gate - stations[lo]) / max(denominator, 1.0e-15)
    return total


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _stopping_room_kernel(clearance, stations, collision_tolerance_m):
    """Distance to the next colliding rollout station, preserving the loop."""

    next_stop = clearance.size - 1
    stopping_room = np.empty_like(clearance)
    for j in range(clearance.size - 1, -1, -1):
        if clearance[j] <= collision_tolerance_m:
            next_stop = j
        stopping_room[j] = max(stations[next_stop] - stations[j], 0.0)
    return stopping_room


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _linear_quantile_kernel(values, quantile):
    """NumPy 1.22 ``method=linear`` scalar quantile, operation-for-operation."""

    ordered = np.sort(values)
    virtual_index = (ordered.size - 1) * quantile
    previous_index = int(math.floor(virtual_index))
    next_index = int(math.ceil(virtual_index))
    gamma = virtual_index - previous_index
    difference = ordered[next_index] - ordered[previous_index]
    result = ordered[previous_index] + difference * gamma
    if gamma >= 0.5:
        result = ordered[next_index] - difference * (1.0 - gamma)
    return result


def warm_sn_lptg_kernels():
    """Compile the exact readonly-array signature before ROS starts spinning."""

    global _SN_LPTG_KERNEL_WARMED
    if _SN_LPTG_KERNEL_WARMED:
        return
    numba.set_num_threads(SN_LPTG_NUMBA_THREADS)
    if numba.get_num_threads() != SN_LPTG_NUMBA_THREADS:
        raise RuntimeError("SN-LPTG could not bind the audited Numba thread count")
    points = np.zeros((1, 2), dtype=np.float64)
    uncertainty = np.zeros((1,), dtype=np.float64)
    poses = np.zeros((1, 2, 3), dtype=np.float64)
    for array in (points, uncertainty, poses):
        array.setflags(write=False)
    probe = _footprint_clearance_kernel(
        points,
        uncertainty,
        poses,
        0.55,
        0.293,
        0.25,
    )
    if probe.shape != (1, 2) or not np.all(np.isfinite(probe)):
        raise RuntimeError("SN-LPTG footprint kernel warm-up failed")
    stations = np.asarray((0.0, 0.05), dtype=np.float64)
    stations.setflags(write=False)
    cap = np.asarray((1.0, 1.0), dtype=np.float64)
    speed_probe = _reachable_speed_profile_kernel(
        stations,
        cap,
        1.0,
        3.0,
        5.0,
        3.2,
        2.0,
    )
    speed_probe.setflags(write=False)
    time_probe = _integrate_passage_time_kernel(
        stations,
        speed_probe,
        0.05,
        1,
        2.0,
    )
    clearance = np.asarray((1.0, 1.0), dtype=np.float64)
    clearance.setflags(write=False)
    room_probe = _stopping_room_kernel(clearance, stations, 1.0e-6)
    quantile_probe = _linear_quantile_kernel(
        np.asarray((1.0, 2.0, 3.0), dtype=np.float64),
        0.20,
    )
    if (
        speed_probe.shape != (2,)
        or not np.all(np.isfinite(speed_probe))
        or not math.isfinite(float(time_probe))
        or room_probe.shape != (2,)
        or not np.all(np.isfinite(room_probe))
        or not math.isfinite(float(quantile_probe))
    ):
        raise RuntimeError("SN-LPTG dynamics kernel warm-up failed")
    _SN_LPTG_KERNEL_WARMED = True


def prepare_sn_lptg_scan(
    ranges,
    angle_min_rad,
    angle_increment_rad,
    range_min_m,
    range_max_m,
    source_stamp_ns,
    receipt_age_s,
    *,
    receipt_stamp_ns=0,
    config=None,
):
    """Convert one LaserScan into immutable rear-axle-frame evidence."""

    cfg = config or SnLptgConfig()
    try:
        scan = np.asarray(ranges, dtype=np.float64).ravel()
        angle_min = float(angle_min_rad)
        angle_increment = float(angle_increment_rad)
        range_min = float(range_min_m)
        range_max = float(range_max_m)
        age = float(receipt_age_s)
        source = int(source_stamp_ns)
        receipt = int(receipt_stamp_ns)
    except (TypeError, ValueError, OverflowError):
        return None
    numeric = (angle_min, angle_increment, range_min, range_max, age)
    if (
        scan.size < 5
        or any(not math.isfinite(v) for v in numeric)
        or angle_increment == 0.0
        or range_min < 0.0
        or range_max <= max(range_min, 0.05)
        or age < 0.0
        or source < 0
        or receipt < 0
    ):
        return None

    angles = angle_min + np.arange(scan.size, dtype=np.float64) * angle_increment
    lower = max(range_min, 0.05)
    upper = range_max * 0.999
    finite = np.isfinite(scan)
    obstacle = finite & (scan > lower) & (scan < upper)
    known = np.isposinf(scan) | (finite & (scan > lower))
    free_ranges = np.full(scan.shape, np.nan, dtype=np.float64)
    free_ranges[known] = np.minimum(scan[known], cfg.range_roi_m)
    free_ranges[np.isposinf(scan)] = min(range_max, cfg.range_roi_m)

    obstacle_ranges = scan[obstacle]
    obstacle_angles = angles[obstacle]
    x = cfg.laser_x_offset_m + obstacle_ranges * np.cos(obstacle_angles)
    y = obstacle_ranges * np.sin(obstacle_angles)
    radii = np.hypot(x, y)
    bearings = np.arctan2(y, x)
    roi = (radii <= cfg.range_roi_m) & (np.abs(bearings) <= cfg.roi_half_angle_rad)
    x, y, radii, bearings = x[roi], y[roi], radii[roi], bearings[roi]

    bucket_width = abs(angle_increment)
    if x.size > cfg.maximum_scan_points:
        bucket_width = 2.0 * cfg.roi_half_angle_rad / float(cfg.maximum_scan_points)
        bucket = np.clip(
            ((bearings + cfg.roi_half_angle_rad) / (2.0 * cfg.roi_half_angle_rad)
             * cfg.maximum_scan_points).astype(np.int64),
            0,
            cfg.maximum_scan_points - 1,
        )
        order = np.lexsort((radii, bucket))
        _, first = np.unique(bucket[order], return_index=True)
        keep = order[first]
        x, y, radii = x[keep], y[keep], radii[keep]

    points = np.column_stack((x, y)) if x.size else np.empty((0, 2), dtype=np.float64)
    uncertainty = radii * math.sin(min(abs(bucket_width), math.pi) * 0.5)
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(uncertainty)):
        return None
    return SnLptgScan(
        points_vehicle_m=_readonly(points),
        point_uncertainty_m=_readonly(uncertainty),
        beam_angles_rad=_readonly(angles),
        free_ranges_m=_readonly(free_ranges),
        known_beam_mask=_readonly(known, dtype=np.bool_),
        source_stamp_ns=source,
        receipt_stamp_ns=receipt,
        receipt_age_s=age,
        informed_beam_count=int(np.count_nonzero(known)),
        range_max_m=range_max,
    )


def compute_common_progress_gate(scan, target_heading_rad, reference_speed_mps, config=None):
    """Return one candidate-independent gate distance, or ``None``."""

    cfg = config or SnLptgConfig()
    if not isinstance(scan, SnLptgScan):
        return None
    try:
        heading = float(target_heading_rad)
        speed = float(reference_speed_mps)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        not math.isfinite(heading)
        or not math.isfinite(speed)
        or speed < 0.0
        or math.cos(heading) < cfg.minimum_gate_crossing_cosine
    ):
        return None
    angular_error = np.abs(_wrapped_angle(scan.beam_angles_rad - heading))
    visible = scan.known_beam_mask & (angular_error <= cfg.gate_visibility_half_angle_rad)
    if int(np.count_nonzero(visible)) < cfg.gate_visibility_minimum_beams:
        return None
    projection = (
        cfg.laser_x_offset_m * math.cos(heading)
        + scan.free_ranges_m[visible]
        * np.cos(scan.beam_angles_rad[visible] - heading)
    )
    projection = projection[np.isfinite(projection)]
    if projection.size < cfg.gate_visibility_minimum_beams:
        return None
    front_overhang = 0.5 * (cfg.vehicle_length_m - cfg.wheelbase_m)
    body_front_from_rear_axle = cfg.wheelbase_m + front_overhang
    visible_gate = (
        float(_linear_quantile_kernel(
            projection,
            cfg.gate_visibility_quantile,
        ))
        - body_front_from_rear_axle
        - cfg.gate_visibility_margin_m
    )
    requested = float(np.clip(
        max(speed, cfg.minimum_speed_mps)
        * (cfg.gate_horizon_s + scan.receipt_age_s),
        cfg.gate_min_distance_m,
        cfg.gate_max_distance_m,
    ))
    gate = min(requested, visible_gate)
    return gate if math.isfinite(gate) and gate >= cfg.gate_min_distance_m else None


def _make_rollout_context(previous_steering_rad, reference_speed_mps, config):
    """Build immutable geometry shared only within one scan decision."""

    cfg = config
    previous = float(previous_steering_rad)
    speed = float(reference_speed_mps)
    if not math.isfinite(previous) or not math.isfinite(speed) or speed < 0.0:
        raise ValueError("rollout state is invalid")
    segment_count = int(math.ceil(cfg.maximum_path_length_m / cfg.rollout_step_m))
    stations = np.linspace(0.0, cfg.maximum_path_length_m, segment_count + 1)
    delay_distance = max(speed, cfg.minimum_speed_mps) * cfg.control_delay_s
    previous_curvature = math.tan(previous) / cfg.wheelbase_m
    prefix_s = np.minimum(stations, delay_distance)
    if abs(previous_curvature) <= cfg.curvature_epsilon_inv_m:
        prefix_x = prefix_s
        prefix_y = np.zeros_like(prefix_s)
    else:
        prefix_yaw = previous_curvature * prefix_s
        prefix_x = np.sin(prefix_yaw) / previous_curvature
        prefix_y = (1.0 - np.cos(prefix_yaw)) / previous_curvature
    prefix_yaw = previous_curvature * prefix_s
    suffix_s = np.maximum(stations - delay_distance, 0.0)[None, :]
    return _RolloutContext(
        stations_m=_readonly(stations),
        prefix_x_m=_readonly(prefix_x),
        prefix_y_m=_readonly(prefix_y),
        prefix_yaw_rad=_readonly(prefix_yaw),
        suffix_s_m=_readonly(suffix_s),
        prefix_cosine=_readonly(np.cos(prefix_yaw)[None, :]),
        prefix_sine=_readonly(np.sin(prefix_yaw)[None, :]),
        delay_distance_m=float(delay_distance),
        previous_curvature_inv_m=float(previous_curvature),
    )


def _rollout_constant_steering_arcs_from_context(
    steering_rad,
    context,
    config,
):
    """Roll out exact candidates from one immutable scan-local context."""

    cfg = config
    if not isinstance(context, _RolloutContext):
        raise TypeError("rollout context is invalid")
    steering = np.asarray(steering_rad, dtype=np.float64).ravel()
    if steering.size == 0 or not np.all(np.isfinite(steering)):
        raise ValueError("steering candidates are invalid")
    stations = context.stations_m
    poses = np.zeros((steering.size, stations.size, 3), dtype=np.float64)
    candidate_curvature = np.tan(steering) / cfg.wheelbase_m
    suffix_s = context.suffix_s_m
    curvature = candidate_curvature[:, None]
    suffix_yaw = curvature * suffix_s
    straight = np.abs(curvature) <= cfg.curvature_epsilon_inv_m
    suffix_x = np.where(
        straight,
        suffix_s,
        np.sin(suffix_yaw) / np.where(straight, 1.0, curvature),
    )
    suffix_y = np.where(
        straight,
        0.0,
        (1.0 - np.cos(suffix_yaw)) / np.where(straight, 1.0, curvature),
    )
    poses[:, :, 0] = (
        context.prefix_x_m[None, :]
        + context.prefix_cosine * suffix_x
        - context.prefix_sine * suffix_y
    )
    poses[:, :, 1] = (
        context.prefix_y_m[None, :]
        + context.prefix_sine * suffix_x
        + context.prefix_cosine * suffix_y
    )
    poses[:, :, 2] = context.prefix_yaw_rad[None, :] + suffix_yaw
    node_curvature = np.broadcast_to(
        candidate_curvature[:, None], poses.shape[:2]
    ).copy()
    node_curvature[:, stations < context.delay_distance_m] = (
        context.previous_curvature_inv_m
    )
    return _readonly(stations), _readonly(poses), _readonly(node_curvature)


def rollout_constant_steering_arcs(
    steering_rad,
    previous_steering_rad,
    reference_speed_mps,
    config=None,
):
    """Vectorized piecewise-constant-curvature rollout in arc length."""

    cfg = config or SnLptgConfig()
    steering = np.asarray(steering_rad, dtype=np.float64).ravel()
    if steering.size == 0 or not np.all(np.isfinite(steering)):
        raise ValueError("steering candidates are invalid")
    context = _make_rollout_context(
        previous_steering_rad,
        reference_speed_mps,
        cfg,
    )
    return _rollout_constant_steering_arcs_from_context(
        steering,
        context,
        cfg,
    )


def footprint_clearance_profiles(points_vehicle_m, point_uncertainty_m, poses, config=None):
    """Point-to-oriented-rectangle clearance at every rollout pose.

    The compiled kernel keeps float64, disables fast-math and preserves the
    former NumPy expression order.  It is an execution-backend change only:
    no clearance inflation, approximation or gate relaxation is introduced.
    """

    cfg = config or SnLptgConfig()
    points = np.asarray(points_vehicle_m, dtype=np.float64)
    uncertainty = np.asarray(point_uncertainty_m, dtype=np.float64).ravel()
    trajectory = np.asarray(poses, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (2,) or uncertainty.shape != (points.shape[0],):
        raise ValueError("scan point geometry is invalid")
    if trajectory.ndim != 3 or trajectory.shape[2] != 3:
        raise ValueError("rollout poses are invalid")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(uncertainty)):
        raise ValueError("scan point geometry is non-finite")
    if points.shape[0] == 0:
        return _readonly(np.full(trajectory.shape[:2], cfg.range_roi_m))
    return _readonly(_footprint_clearance_kernel(
        points,
        uncertainty,
        trajectory,
        cfg.vehicle_length_m,
        cfg.vehicle_width_m,
        cfg.wheelbase_m,
    ))


def lateral_speed_limit(curvature_inv_m, config=None):
    cfg = config or SnLptgConfig()
    curvature = np.asarray(curvature_inv_m, dtype=np.float64)
    result = np.sqrt(cfg.lateral_accel_mps2 / (np.abs(curvature) + cfg.curvature_epsilon_inv_m))
    return np.minimum(result, cfg.hardware_max_speed_mps)


def braking_speed_limit(stopping_room_m, latency_s, config=None):
    """Positive root of ``v*tau + v**2/(2*a_b) <= room-buffer``."""

    cfg = config or SnLptgConfig()
    room = np.asarray(stopping_room_m, dtype=np.float64)
    latency = float(latency_s)
    if not math.isfinite(latency) or latency < 0.0:
        raise ValueError("braking latency is invalid")
    usable = np.maximum(room - cfg.stopping_buffer_m, 0.0)
    a = cfg.braking_decel_mps2
    result = -a * latency + np.sqrt((a * latency) ** 2 + 2.0 * a * usable)
    return np.clip(result, 0.0, cfg.hardware_max_speed_mps)


def reachable_speed_profile(stations_m, speed_cap_mps, initial_speed_mps, config=None):
    """Forward acceleration and backward braking reachability envelope."""

    cfg = config or SnLptgConfig()
    stations = np.asarray(stations_m, dtype=np.float64).ravel()
    cap = np.asarray(speed_cap_mps, dtype=np.float64).ravel()
    initial = float(initial_speed_mps)
    if (
        stations.size < 2
        or cap.shape != stations.shape
        or not np.all(np.isfinite(stations))
        or not np.all(np.isfinite(cap))
        or np.any(np.diff(stations) <= 0.0)
        or not math.isfinite(initial)
        or initial < 0.0
    ):
        raise ValueError("speed-profile inputs are invalid")
    if initial > cap[0] + cfg.speed_feasibility_tolerance_mps:
        return _readonly(np.minimum(cap, cfg.hardware_max_speed_mps)), False
    profile = _reachable_speed_profile_kernel(
        stations,
        cap,
        initial,
        cfg.longitudinal_accel_mps2,
        cfg.braking_decel_mps2,
        cfg.hardware_max_speed_mps,
        2.0,
    )
    feasible = bool(profile[0] + cfg.speed_feasibility_tolerance_mps >= initial)
    return _readonly(profile), feasible


def integrate_passage_time(stations_m, speed_profile_mps, gate_arc_length_m):
    """Integrate seconds to an interpolated arc-length event."""

    stations = np.asarray(stations_m, dtype=np.float64).ravel()
    speeds = np.asarray(speed_profile_mps, dtype=np.float64).ravel()
    gate = float(gate_arc_length_m)
    if (
        stations.size < 2
        or speeds.shape != stations.shape
        or not np.all(np.isfinite(stations))
        or not np.all(np.isfinite(speeds))
        or np.any(speeds < 0.0)
        or np.any(np.diff(stations) <= 0.0)
        or not math.isfinite(gate)
        or gate < stations[0]
        or gate > stations[-1]
    ):
        return math.inf
    hi = int(np.searchsorted(stations, gate, side="left"))
    if hi == 0:
        return 0.0
    return float(_integrate_passage_time_kernel(
        stations,
        speeds,
        gate,
        hi,
        2.0,
    ))


def _empty_arc(candidate_id, steering, reason):
    empty_pose = _readonly(np.empty((0, 3)))
    empty = _readonly(np.empty(0))
    return SnLptgArcEvaluation(
        int(candidate_id), float(steering), False, str(reason), math.inf,
        math.nan, math.nan, math.nan, math.nan, math.nan, math.nan,
        empty_pose, empty, empty,
    )


def _arc_evaluation(candidate_id, steering, stations, poses, curvatures, clearance, gate, heading, scan_age, initial_speed, cfg):
    progress = poses[:, 0] * math.cos(heading) + poses[:, 1] * math.sin(heading)
    crossings = np.flatnonzero(progress >= gate)
    if crossings.size == 0 or int(crossings[0]) == 0:
        return _empty_arc(candidate_id, steering, "gate_unreached")
    hi = int(crossings[0])
    lo = hi - 1
    denominator = progress[hi] - progress[lo]
    if denominator <= 1.0e-12:
        return _empty_arc(candidate_id, steering, "gate_not_forward_crossed")
    fraction = float((gate - progress[lo]) / denominator)
    gate_s = float(stations[lo] + fraction * (stations[hi] - stations[lo]))
    gate_yaw = float(poses[lo, 2] + fraction * (poses[hi, 2] - poses[lo, 2]))
    if math.cos(gate_yaw - heading) < cfg.minimum_gate_crossing_cosine:
        return _empty_arc(candidate_id, steering, "gate_not_forward_crossed")
    minimum_clearance = float(np.min(clearance[: hi + 1]))
    if minimum_clearance + cfg.clearance_comparison_tolerance_m < cfg.minimum_clearance_m:
        return _empty_arc(candidate_id, steering, "clearance_below_gate")

    stopping_room = _stopping_room_kernel(
        clearance,
        stations,
        cfg.collision_tolerance_m,
    )
    # The rollout has already propagated the held previous steering through
    # ``control_delay_s``.  Charging that interval again here would count the
    # same delayed motion twice.  Scan age and compute handoff remain latency
    # outside that rollout prefix and are charged to the braking envelope.
    latency = scan_age + cfg.compute_budget_ms * 1.0e-3
    v_lat = lateral_speed_limit(curvatures, cfg)
    v_brk = braking_speed_limit(stopping_room, latency, cfg)
    cap = np.minimum(np.minimum(v_lat, v_brk), cfg.hardware_max_speed_mps)
    # These arrays are constructed and validated inside the rollout path.
    # Calling the exact compiled recurrences directly avoids repeating four
    # full finite/monotonic scans per decision; the public checked functions
    # remain unchanged for external callers.
    if initial_speed > cap[0] + cfg.speed_feasibility_tolerance_mps:
        return _empty_arc(candidate_id, steering, "speed_profile_infeasible")
    speed_profile = _reachable_speed_profile_kernel(
        stations,
        cap,
        initial_speed,
        cfg.longitudinal_accel_mps2,
        cfg.braking_decel_mps2,
        cfg.hardware_max_speed_mps,
        2.0,
    )
    dynamically_feasible = bool(
        speed_profile[0] + cfg.speed_feasibility_tolerance_mps
        >= initial_speed
    )
    if not dynamically_feasible:
        return _empty_arc(candidate_id, steering, "speed_profile_infeasible")
    passage_hi = int(np.searchsorted(stations, gate_s, side="left"))
    if passage_hi == 0:
        passage_time = 0.0
    else:
        passage_time = float(_integrate_passage_time_kernel(
            stations,
            speed_profile,
            gate_s,
            passage_hi,
            2.0,
        ))
    if not math.isfinite(passage_time):
        return _empty_arc(candidate_id, steering, "passage_time_nonfinite")
    trajectory_copy = _readonly(np.array(poses, copy=True))
    clearance_copy = _readonly(np.array(clearance, copy=True))
    speed_copy = _readonly(np.array(speed_profile, copy=True))
    upto = slice(0, hi + 1)
    return SnLptgArcEvaluation(
        candidate_id=int(candidate_id),
        steering_rad=float(steering),
        valid=True,
        reason="valid",
        passage_time_s=float(passage_time),
        gate_arc_length_m=gate_s,
        gate_progress_m=float(gate),
        minimum_clearance_m=minimum_clearance,
        minimum_lateral_speed_mps=float(np.min(v_lat[upto])),
        minimum_braking_speed_mps=float(np.min(v_brk[upto])),
        minimum_reachable_speed_mps=float(np.min(speed_profile[upto])),
        trajectory_vehicle_m=trajectory_copy,
        clearance_profile_m=clearance_copy,
        speed_profile_mps=speed_copy,
    )


def _evaluate_arcs(
    scan,
    steerings,
    ids,
    previous,
    reference_speed,
    initial_speed,
    gate,
    heading,
    cfg,
    rollout_context=None,
):
    context = (
        rollout_context
        if isinstance(rollout_context, _RolloutContext)
        else _make_rollout_context(previous, reference_speed, cfg)
    )
    stations, poses, curvatures = _rollout_constant_steering_arcs_from_context(
        steerings,
        context,
        cfg,
    )
    clearances = footprint_clearance_profiles(
        scan.points_vehicle_m, scan.point_uncertainty_m, poses, cfg
    )
    return tuple(
        _arc_evaluation(
            ids[index], float(steering), stations, poses[index], curvatures[index],
            clearances[index], gate, heading, scan.receipt_age_s, initial_speed, cfg,
        )
        for index, steering in enumerate(steerings)
    )


def central_difference_residual(base_time_s, minus_time_s, plus_time_s, config=None):
    """Return ``(gradient, residual, reason)`` from symmetric probes."""

    cfg = config or SnLptgConfig()
    values = (float(base_time_s), float(minus_time_s), float(plus_time_s))
    if any(not math.isfinite(v) for v in values):
        return math.nan, 0.0, "nonfinite_probe_time"
    base, minus, plus = values
    gradient = (plus - minus) / (2.0 * cfg.neighbor_step_rad)
    descent_time = minus if gradient > 0.0 else plus
    if gradient == 0.0 or base - descent_time + 1.0e-12 < cfg.minimum_probe_time_gain_s:
        return gradient, 0.0, "no_probe_descent"
    residual = float(np.clip(
        -cfg.gradient_gain_rad2_per_s * gradient,
        -cfg.maximum_residual_rad,
        cfg.maximum_residual_rad,
    ))
    if abs(residual) < cfg.minimum_residual_rad:
        return gradient, 0.0, "gradient_deadband"
    return gradient, residual, "gradient_candidate"


def robust_time_admission(base_time_s, candidate_time_s, config=None):
    """Evaluate the robust parent-relative time-decrease inequality."""

    cfg = config or SnLptgConfig()
    base = float(base_time_s)
    candidate = float(candidate_time_s)
    if not math.isfinite(base) or not math.isfinite(candidate):
        return False
    return bool(
        candidate + cfg.candidate_error_bound_s + cfg.minimum_robust_time_gain_s
        <= base - cfg.base_error_bound_s + 1.0e-12
    )


def _interpolate_arc_at_common_gate(evaluation, config, *, stations_m=None):
    """Interpolate pose and physical speed at an arc's common-gate event."""

    cfg = config
    trajectory = np.asarray(evaluation.trajectory_vehicle_m, dtype=np.float64)
    speeds = np.asarray(evaluation.speed_profile_mps, dtype=np.float64).ravel()
    gate_s = float(evaluation.gate_arc_length_m)
    if (
        not evaluation.valid
        or trajectory.ndim != 2
        or trajectory.shape[1:] != (3,)
        or trajectory.shape[0] < 2
        or speeds.shape != (trajectory.shape[0],)
        or not math.isfinite(gate_s)
        or gate_s < 0.0
        or gate_s > cfg.maximum_path_length_m
    ):
        return None
    if stations_m is None:
        stations = np.linspace(
            0.0,
            cfg.maximum_path_length_m,
            trajectory.shape[0],
        )
    else:
        stations = np.asarray(stations_m, dtype=np.float64).ravel()
        if (
            stations.shape != (trajectory.shape[0],)
            or not np.all(np.isfinite(stations))
            or np.any(np.diff(stations) <= 0.0)
        ):
            return None
    hi = int(np.searchsorted(stations, gate_s, side="left"))
    if hi == 0:
        pose = np.array(trajectory[0], copy=True)
        speed = float(speeds[0])
    else:
        lo = hi - 1
        segment = stations[hi] - stations[lo]
        fraction = float((gate_s - stations[lo]) / segment)
        pose = (
            trajectory[lo]
            + fraction * (trajectory[hi] - trajectory[lo])
        )
        # Match the squared-speed interpolation used by the passage-time
        # event calculation rather than introducing a second speed model.
        speed = math.sqrt(max(
            (1.0 - fraction) * math.pow(float(speeds[lo]), 2.0)
            + fraction * math.pow(float(speeds[hi]), 2.0),
            0.0,
        ))
    if not np.all(np.isfinite(pose)) or not math.isfinite(speed):
        return None
    return float(pose[0]), float(pose[1]), float(pose[2]), speed


def _make_terminal_reentry_context(
    base_evaluation,
    target_heading_rad,
    base_steering_rad,
    lower_steering_rad,
    upper_steering_rad,
    config,
    *,
    stations_m=None,
):
    """Cache the parent-side terms shared by exact terminal comparisons."""

    cfg = config
    base_state = _interpolate_arc_at_common_gate(
        base_evaluation,
        cfg,
        stations_m=stations_m,
    )
    if base_state is None:
        return None
    bx, by, byaw, base_gate_speed = base_state
    heading = float(target_heading_rad)
    base_curvature = math.tan(base_steering_rad) / cfg.wheelbase_m
    correction_curvature = max(
        abs(
            math.tan(float(np.clip(
                base_steering_rad - cfg.maximum_residual_rad,
                lower_steering_rad,
                upper_steering_rad,
            ))) / cfg.wheelbase_m
            - base_curvature
        ),
        abs(
            math.tan(float(np.clip(
                base_steering_rad + cfg.maximum_residual_rad,
                lower_steering_rad,
                upper_steering_rad,
            ))) / cfg.wheelbase_m
            - base_curvature
        ),
    )
    if stations_m is None:
        stations = np.linspace(
            0.0,
            cfg.maximum_path_length_m,
            np.asarray(base_evaluation.trajectory_vehicle_m).shape[0],
        )
        stations = _readonly(stations)
    else:
        stations = _readonly(stations_m)
    return _TerminalReentryContext(
        stations_m=stations,
        base_x_m=float(bx),
        base_y_m=float(by),
        base_yaw_rad=float(byaw),
        base_gate_speed_mps=float(base_gate_speed),
        target_heading_rad=heading,
        normal_x=float(-math.sin(heading)),
        normal_y=float(math.cos(heading)),
        base_heading_error_rad=float(_wrapped_angle(byaw - heading)),
        correction_curvature_inv_m=float(correction_curvature),
    )


def _terminal_reentry_metrics(
    base_evaluation,
    candidate_evaluation,
    target_heading_rad,
    base_steering_rad,
    lower_steering_rad,
    upper_steering_rad,
    config,
    *,
    terminal_context=None,
):
    """Parent-relative terminal set and analytic Frenet rejoin budget.

    This is a local performance/re-entry gate.  It is deliberately evaluated
    only after the existing exact feasibility, clearance and robust-time
    gates, and it is not a collision-avoidance certificate.
    """

    cfg = config
    context = (
        terminal_context
        if isinstance(terminal_context, _TerminalReentryContext)
        else _make_terminal_reentry_context(
            base_evaluation,
            target_heading_rad,
            base_steering_rad,
            lower_steering_rad,
            upper_steering_rad,
            cfg,
        )
    )
    if context is None:
        return _TerminalReentryMetrics(
            math.nan, math.nan, math.nan, math.inf, False,
        )
    candidate_state = _interpolate_arc_at_common_gate(
        candidate_evaluation,
        cfg,
        stations_m=context.stations_m,
    )
    if candidate_state is None:
        return _TerminalReentryMetrics(
            math.nan, math.nan, math.nan, math.inf, False,
        )
    cx, cy, cyaw, candidate_gate_speed = candidate_state
    lateral_delta = (
        context.normal_x * (cx - context.base_x_m)
        + context.normal_y * (cy - context.base_y_m)
    )
    heading_delta = float(_wrapped_angle(cyaw - context.base_yaw_rad))
    candidate_heading_error = float(
        _wrapped_angle(cyaw - context.target_heading_rad)
    )
    heading_degradation = (
        abs(candidate_heading_error) - abs(context.base_heading_error_rad)
    )
    gate_speed = max(
        min(context.base_gate_speed_mps, candidate_gate_speed),
        cfg.minimum_speed_mps,
    )
    has_reentry_error = (
        abs(lateral_delta) > 1.0e-12
        or abs(heading_delta) > 1.0e-12
    )
    correction_curvature = context.correction_curvature_inv_m
    if correction_curvature <= cfg.curvature_epsilon_inv_m:
        rejoin_time = math.inf if has_reentry_error else 0.0
    else:
        heading_time = abs(heading_delta) / (
            gate_speed * correction_curvature
        )
        lateral_time = math.sqrt(
            2.0 * abs(lateral_delta)
            / (gate_speed * gate_speed * correction_curvature)
        )
        rejoin_time = heading_time + lateral_time

    tolerance = 1.0e-12
    passed = bool(
        abs(lateral_delta)
        <= cfg.maximum_terminal_lateral_delta_m + tolerance
        and abs(heading_delta)
        <= cfg.maximum_terminal_heading_delta_rad + tolerance
        and heading_degradation
        <= cfg.maximum_terminal_heading_degradation_rad + tolerance
        and rejoin_time
        <= cfg.maximum_terminal_rejoin_time_s + tolerance
    )
    return _TerminalReentryMetrics(
        lateral_delta_m=float(lateral_delta),
        heading_delta_rad=float(heading_delta),
        heading_degradation_rad=float(heading_degradation),
        rejoin_time_s=float(rejoin_time),
        passed=passed,
    )


def _analytic_terminal_scale(current_scale, metrics, config):
    """Return a conservative absolute residual scale from terminal evidence.

    Lateral displacement, heading displacement and positive heading
    degradation are locally first order in residual scale.  The lateral term
    of the analytic re-entry budget is proportional to the square root of
    displacement, so its conservative scale factor is squared.  The 0.98
    default keeps the exact verification rollout just inside the inferred
    boundary; this calculation never admits a candidate by itself.
    """

    cfg = config
    scale = float(current_scale)
    if (
        not isinstance(metrics, _TerminalReentryMetrics)
        or not math.isfinite(scale)
        or scale <= 0.0
        or not math.isfinite(metrics.lateral_delta_m)
        or not math.isfinite(metrics.heading_delta_rad)
        or not math.isfinite(metrics.heading_degradation_rad)
        or math.isnan(metrics.rejoin_time_s)
    ):
        return 0.0

    factors = [1.0]
    lateral = abs(metrics.lateral_delta_m)
    if lateral > cfg.maximum_terminal_lateral_delta_m:
        factors.append(cfg.maximum_terminal_lateral_delta_m / lateral)
    heading = abs(metrics.heading_delta_rad)
    if heading > cfg.maximum_terminal_heading_delta_rad:
        factors.append(cfg.maximum_terminal_heading_delta_rad / heading)
    degradation = metrics.heading_degradation_rad
    if degradation > cfg.maximum_terminal_heading_degradation_rad:
        factors.append(
            cfg.maximum_terminal_heading_degradation_rad / degradation
        )
    rejoin = metrics.rejoin_time_s
    if rejoin > cfg.maximum_terminal_rejoin_time_s:
        if math.isinf(rejoin):
            factors.append(0.0)
        else:
            factors.append(math.pow(
                cfg.maximum_terminal_rejoin_time_s / rejoin,
                2.0,
            ))

    relative_scale = cfg.terminal_scale_safety_factor * min(factors)
    return float(np.clip(scale * relative_scale, 0.0, 1.0))


def _fallback(base, parent_speed, reason, started, scan=None, gate=math.nan,
              heading=math.nan, gradient=math.nan, residual=0.0,
              proposed=None, gain=math.nan, evaluations=(),
              required_gain=math.nan, config=None,
              terminal_metrics=None, residual_scale=0.0,
              refinement_rollouts=0):
    cfg = config or SnLptgConfig()
    if not math.isfinite(float(required_gain)):
        required_gain = (
            cfg.base_error_bound_s
            + cfg.candidate_error_bound_s
            + cfg.minimum_robust_time_gain_s
        )
    source = scan.source_stamp_ns if isinstance(scan, SnLptgScan) else 0
    receipt = scan.receipt_stamp_ns if isinstance(scan, SnLptgScan) else 0
    age = scan.receipt_age_s if isinstance(scan, SnLptgScan) else math.nan
    metrics = terminal_metrics
    if not isinstance(metrics, _TerminalReentryMetrics):
        metrics = _TerminalReentryMetrics(
            math.nan, math.nan, math.nan, math.nan, False,
        )
    return SnLptgDecision(
        selected_steering_rad=float(base),
        selected_speed_mps=float(parent_speed),
        proposed_steering_rad=float(base if proposed is None else proposed),
        proposed_residual_rad=float(residual),
        admitted=False,
        reason=str(reason),
        common_gate_distance_m=float(gate),
        target_heading_rad=float(heading),
        time_gradient_s_per_rad=float(gradient),
        predicted_time_gain_s=float(gain),
        required_time_gain_s=float(required_gain),
        compute_time_ms=(time.perf_counter() - started) * 1000.0,
        source_stamp_ns=int(source),
        receipt_stamp_ns=int(receipt),
        scan_age_s=float(age),
        evaluations=tuple(evaluations),
        terminal_lateral_delta_m=float(metrics.lateral_delta_m),
        terminal_heading_delta_rad=float(metrics.heading_delta_rad),
        terminal_heading_degradation_rad=float(
            metrics.heading_degradation_rad
        ),
        terminal_rejoin_time_s=float(metrics.rejoin_time_s),
        residual_scale=float(residual_scale),
        residual_refinement_rollouts=int(refinement_rollouts),
        terminal_reentry_gate_passed=bool(metrics.passed),
        rollout_evaluation_count=len(tuple(evaluations)),
    )


def evaluate_sn_lptg(
    prepared_scan,
    base_steering_rad,
    parent_speed_mps,
    measured_speed_mps,
    target_heading_rad,
    *,
    previous_steering_rad=None,
    negative_evidence=False,
    allowed_steering_interval_rad=None,
    config=None,
):
    """Evaluate probes, one exact gradient candidate and bounded refinements."""

    started = time.perf_counter()
    cfg = config or SnLptgConfig()

    def fallback(*args, **kwargs):
        kwargs["config"] = cfg
        return _fallback(*args, **kwargs)

    try:
        base = float(base_steering_rad)
        parent_speed = float(parent_speed_mps)
        measured = float(measured_speed_mps)
        heading = float(target_heading_rad)
        previous = base if previous_steering_rad is None else float(previous_steering_rad)
    except (TypeError, ValueError, OverflowError):
        return fallback(0.0, 0.0, "nonfinite_parent", started)
    if any(not math.isfinite(v) for v in (base, parent_speed, measured, heading, previous)):
        safe_base = base if math.isfinite(base) else 0.0
        safe_speed = parent_speed if math.isfinite(parent_speed) else 0.0
        return fallback(safe_base, safe_speed, "nonfinite_parent", started)
    if parent_speed < 0.0 or measured < 0.0 or abs(base) > cfg.maximum_steering_rad:
        return fallback(base, parent_speed, "invalid_parent", started, heading=heading)
    if bool(negative_evidence):
        return fallback(base, parent_speed, "negative_evidence", started, prepared_scan, heading=heading)
    if not isinstance(prepared_scan, SnLptgScan):
        return fallback(base, parent_speed, "no_valid_scan", started, heading=heading)
    if (
        prepared_scan.receipt_age_s > cfg.maximum_scan_age_s
        or prepared_scan.informed_beam_count < cfg.minimum_informed_beams
    ):
        reason = "stale_scan" if prepared_scan.receipt_age_s > cfg.maximum_scan_age_s else "insufficient_scan_evidence"
        return fallback(base, parent_speed, reason, started, prepared_scan, heading=heading)

    lower, upper = -cfg.maximum_steering_rad, cfg.maximum_steering_rad
    if allowed_steering_interval_rad is not None:
        try:
            lower = max(lower, float(allowed_steering_interval_rad[0]))
            upper = min(upper, float(allowed_steering_interval_rad[1]))
        except (TypeError, ValueError, IndexError, OverflowError):
            return fallback(base, parent_speed, "invalid_steering_interval", started, prepared_scan, heading=heading)
    probes = np.asarray((base, base - cfg.neighbor_step_rad, base + cfg.neighbor_step_rad))
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper or np.any(probes < lower) or np.any(probes > upper):
        return fallback(base, parent_speed, "probe_out_of_bounds", started, prepared_scan, heading=heading)

    reference_speed = min(
        max(parent_speed, measured, cfg.minimum_speed_mps),
        cfg.hardware_max_speed_mps,
    )
    gate = compute_common_progress_gate(prepared_scan, heading, reference_speed, cfg)
    if gate is None:
        return fallback(base, parent_speed, "no_common_gate", started, prepared_scan, heading=heading)
    initial_speed = min(measured, cfg.hardware_max_speed_mps)
    rollout_context = _make_rollout_context(previous, reference_speed, cfg)
    first = _evaluate_arcs(
        prepared_scan, probes, (0, 1, 2), previous, reference_speed,
        initial_speed, gate, heading, cfg,
        rollout_context=rollout_context,
    )
    if not first[0].valid:
        return fallback(base, parent_speed, "base_infeasible", started, prepared_scan, gate, heading, evaluations=first)
    if not first[1].valid or not first[2].valid:
        return fallback(base, parent_speed, "probe_infeasible", started, prepared_scan, gate, heading, evaluations=first)
    gradient, residual, proposal_reason = central_difference_residual(
        first[0].passage_time_s, first[1].passage_time_s, first[2].passage_time_s, cfg
    )
    if residual == 0.0:
        return fallback(base, parent_speed, proposal_reason, started, prepared_scan, gate, heading, gradient=gradient, evaluations=first)
    proposed = base + residual
    if proposed < lower or proposed > upper:
        return fallback(base, parent_speed, "candidate_out_of_bounds", started, prepared_scan, gate, heading, gradient, residual, proposed, evaluations=first)
    exact = _evaluate_arcs(
        prepared_scan, (proposed,), (3,), previous, reference_speed,
        initial_speed, gate, heading, cfg,
        rollout_context=rollout_context,
    )[0]
    evaluations = first + (exact,)
    if (time.perf_counter() - started) * 1000.0 > cfg.compute_budget_ms:
        deadline_gain = (
            first[0].passage_time_s - exact.passage_time_s
            if exact.valid
            else math.nan
        )
        return fallback(
            base, parent_speed, "compute_deadline", started,
            prepared_scan, gate, heading, gradient, residual, proposed,
            gain=deadline_gain,
            evaluations=evaluations,
            residual_scale=1.0,
        )
    if not exact.valid:
        return fallback(base, parent_speed, "candidate_infeasible", started, prepared_scan, gate, heading, gradient, residual, proposed, evaluations=evaluations)
    if (
        exact.minimum_clearance_m + cfg.clearance_comparison_tolerance_m
        < first[0].minimum_clearance_m
    ):
        return fallback(base, parent_speed, "candidate_clearance_below_base", started, prepared_scan, gate, heading, gradient, residual, proposed, first[0].passage_time_s - exact.passage_time_s, evaluations)
    predicted_gain = first[0].passage_time_s - exact.passage_time_s
    required_gain = (
        cfg.base_error_bound_s
        + cfg.candidate_error_bound_s
        + cfg.minimum_robust_time_gain_s
    )
    if not robust_time_admission(first[0].passage_time_s, exact.passage_time_s, cfg):
        return fallback(
            base, parent_speed, "robust_time_gate", started,
            prepared_scan, gate, heading, gradient, residual, proposed,
            predicted_gain, evaluations, required_gain,
        )

    terminal_context = _make_terminal_reentry_context(
        first[0],
        heading,
        base,
        lower,
        upper,
        cfg,
        stations_m=rollout_context.stations_m,
    )
    terminal_metrics = _terminal_reentry_metrics(
        first[0], exact, heading, base, lower, upper, cfg,
        terminal_context=terminal_context,
    )
    selected_residual = residual
    selected_proposal = proposed
    selected_gain = predicted_gain
    selected_scale = 1.0
    refinement_rollouts = 0
    selected_reason = "selected_sn_lptg"

    if not terminal_metrics.passed:
        # The scale estimate is only a proposal.  It is derived from the
        # measured terminal errors, then admitted solely after another full
        # exact rollout rechecks every legacy gate and the terminal gate.  At
        # most one additional refinement is permitted: another analytic
        # downscale if terminal geometry still fails, or a midpoint retry if
        # terminal geometry passes but the conservative time gain alone is
        # lost.  There is no best-sample search or unverified interpolation.
        scale = _analytic_terminal_scale(1.0, terminal_metrics, cfg)
        last_terminal_metrics = terminal_metrics
        selected = None
        while refinement_rollouts < cfg.maximum_refinement_rollouts:
            scaled_residual = residual * scale
            scaled_proposal = base + scaled_residual
            candidate = _evaluate_arcs(
                prepared_scan,
                (scaled_proposal,),
                (4 + refinement_rollouts,),
                previous,
                reference_speed,
                initial_speed,
                gate,
                heading,
                cfg,
                rollout_context=rollout_context,
            )[0]
            evaluations = evaluations + (candidate,)
            refinement_rollouts += 1
            if (
                (time.perf_counter() - started) * 1000.0
                > cfg.compute_budget_ms
            ):
                deadline_gain = (
                    first[0].passage_time_s - candidate.passage_time_s
                    if candidate.valid
                    else math.nan
                )
                return fallback(
                    base,
                    parent_speed,
                    "compute_deadline",
                    started,
                    prepared_scan,
                    gate,
                    heading,
                    gradient,
                    scaled_residual,
                    scaled_proposal,
                    gain=deadline_gain,
                    evaluations=evaluations,
                    required_gain=required_gain,
                    terminal_metrics=last_terminal_metrics,
                    residual_scale=scale,
                    refinement_rollouts=refinement_rollouts,
                )
            if not candidate.valid:
                return fallback(
                    base,
                    parent_speed,
                    "candidate_infeasible",
                    started,
                    prepared_scan,
                    gate,
                    heading,
                    gradient,
                    scaled_residual,
                    scaled_proposal,
                    evaluations=evaluations,
                    required_gain=required_gain,
                    terminal_metrics=last_terminal_metrics,
                    residual_scale=0.0,
                    refinement_rollouts=refinement_rollouts,
                )
            if (
                candidate.minimum_clearance_m
                + cfg.clearance_comparison_tolerance_m
                < first[0].minimum_clearance_m
            ):
                return fallback(
                    base,
                    parent_speed,
                    "candidate_clearance_below_base",
                    started,
                    prepared_scan,
                    gate,
                    heading,
                    gradient,
                    scaled_residual,
                    scaled_proposal,
                    first[0].passage_time_s - candidate.passage_time_s,
                    evaluations,
                    required_gain,
                    terminal_metrics=last_terminal_metrics,
                    residual_scale=0.0,
                    refinement_rollouts=refinement_rollouts,
                )
            candidate_gain = (
                first[0].passage_time_s - candidate.passage_time_s
            )
            residual_large_enough = bool(
                abs(scaled_residual) >= cfg.minimum_residual_rad
            )
            robust_gain_passed = robust_time_admission(
                first[0].passage_time_s,
                candidate.passage_time_s,
                cfg,
            )
            candidate_terminal = _terminal_reentry_metrics(
                first[0], candidate, heading, base, lower, upper, cfg,
                terminal_context=terminal_context,
            )
            last_terminal_metrics = candidate_terminal
            if (
                residual_large_enough
                and robust_gain_passed
                and candidate_terminal.passed
            ):
                selected = (
                    scale,
                    scaled_residual,
                    scaled_proposal,
                    candidate_gain,
                    candidate_terminal,
                )
                break

            if refinement_rollouts >= cfg.maximum_refinement_rollouts:
                break
            if not residual_large_enough:
                break
            if not candidate_terminal.passed:
                # Recompute from the exact residual-scale terminal state.  A
                # second failed exact check returns the parent; no third
                # rollout and no optimistic interpolation are allowed.
                scale = _analytic_terminal_scale(
                    scale,
                    candidate_terminal,
                    cfg,
                )
                continue
            if not robust_gain_passed:
                # Terminal geometry is already certified.  One midpoint
                # retry can recover robust gain while remaining below the
                # original, old-gate-certified residual.  It too must pass a
                # complete exact verification.
                scale = 0.5 * (scale + 1.0)
                continue
            break

        if selected is None:
            refinement_reason = (
                "shrink_no_robust_gain"
                if (
                    abs(residual * scale) < cfg.minimum_residual_rad
                    or not robust_time_admission(
                        first[0].passage_time_s,
                        evaluations[-1].passage_time_s,
                        cfg,
                    )
                )
                else "terminal_reentry_gate"
            )
            return fallback(
                base,
                parent_speed,
                refinement_reason,
                started,
                prepared_scan,
                gate,
                heading,
                gradient,
                residual * scale,
                base + residual * scale,
                first[0].passage_time_s - evaluations[-1].passage_time_s,
                evaluations,
                required_gain,
                terminal_metrics=last_terminal_metrics,
                residual_scale=0.0,
                refinement_rollouts=refinement_rollouts,
            )
        (
            selected_scale,
            selected_residual,
            selected_proposal,
            selected_gain,
            terminal_metrics,
        ) = selected
        selected_reason = "selected_sn_lptg_shrunk"

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if elapsed_ms > cfg.compute_budget_ms:
        return fallback(
            base,
            parent_speed,
            "compute_deadline",
            started,
            prepared_scan,
            gate,
            heading,
            gradient,
            selected_residual,
            selected_proposal,
            selected_gain,
            evaluations,
            required_gain,
            terminal_metrics=terminal_metrics,
            residual_scale=selected_scale,
            refinement_rollouts=refinement_rollouts,
        )
    return SnLptgDecision(
        selected_steering_rad=float(selected_proposal),
        selected_speed_mps=float(parent_speed),
        proposed_steering_rad=float(selected_proposal),
        proposed_residual_rad=float(selected_residual),
        admitted=True,
        reason=selected_reason,
        common_gate_distance_m=float(gate),
        target_heading_rad=float(heading),
        time_gradient_s_per_rad=float(gradient),
        predicted_time_gain_s=float(selected_gain),
        required_time_gain_s=float(required_gain),
        compute_time_ms=float(elapsed_ms),
        source_stamp_ns=int(prepared_scan.source_stamp_ns),
        receipt_stamp_ns=int(prepared_scan.receipt_stamp_ns),
        scan_age_s=float(prepared_scan.receipt_age_s),
        evaluations=evaluations,
        terminal_lateral_delta_m=float(terminal_metrics.lateral_delta_m),
        terminal_heading_delta_rad=float(terminal_metrics.heading_delta_rad),
        terminal_heading_degradation_rad=float(
            terminal_metrics.heading_degradation_rad
        ),
        terminal_rejoin_time_s=float(terminal_metrics.rejoin_time_s),
        residual_scale=float(selected_scale),
        residual_refinement_rollouts=int(refinement_rollouts),
        terminal_reentry_gate_passed=True,
        rollout_evaluation_count=len(evaluations),
    )


__all__ = (
    "SnLptgArcEvaluation",
    "SnLptgConfig",
    "SnLptgDecision",
    "SnLptgScan",
    "braking_speed_limit",
    "central_difference_residual",
    "compute_common_progress_gate",
    "evaluate_sn_lptg",
    "footprint_clearance_profiles",
    "integrate_passage_time",
    "lateral_speed_limit",
    "prepare_sn_lptg_scan",
    "reachable_speed_profile",
    "robust_time_admission",
    "rollout_constant_steering_arcs",
)
