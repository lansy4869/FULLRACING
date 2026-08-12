"""Bounded local time-gain steering selection without ROS dependencies.

The selector keeps the inherited Battle/v5 steering command as candidate zero
and evaluates four small residuals around it.  Every candidate is rolled out
with the Ackermann bicycle model against one *current* scan.  Clearance is the
minimum point-to-oriented-rectangle distance over the complete swept vehicle
footprint; it is not a single-beam or centre-point approximation.

This module deliberately does not create a map, centreline, or persistent
racing line.  It only proposes a bounded local steering residual when:

* the scan is fresh and sufficiently informative;
* the residual trajectory has no less clearance than the base trajectory and
  also passes a fixed clearance gate; and
* it improves terminal forward progress or the local curvature-continuity
  proxy by a configured minimum.

The returned ``time_gain_score_s`` is a deterministic ranking proxy.  It must
not be reported as measured lap-time improvement or as a safety certificate.
Temporal candidate confirmation and final command publication belong to the
caller.
"""

from dataclasses import dataclass
import math
import time
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class LocalTimeGainConfig:
    """Geometry, rollout, and admission limits for the local selector."""

    wheelbase_m: float = 0.25
    vehicle_length_m: float = 0.55
    vehicle_width_m: float = 0.293
    laser_x_offset_m: float = 0.12
    prediction_horizon_s: float = 0.90
    prediction_dt_s: float = 0.05
    control_delay_s: float = 0.10
    maximum_scan_age_s: float = 0.05
    maximum_steering_rad: float = math.pi / 4.0
    minimum_clearance_m: float = 0.05
    clearance_comparison_tolerance_m: float = 1.0e-9
    minimum_forward_progress_gain_m: float = 0.002
    minimum_curvature_continuity_gain_inv_m: float = 0.02
    minimum_time_gain_score_s: float = 0.001
    curvature_time_weight_s_m: float = 0.010
    residual_penalty_s_per_rad: float = 0.020
    curvature_transition_weight: float = 0.50
    minimum_speed_mps: float = 0.10
    range_roi_m: float = 6.0
    roi_half_angle_rad: float = 2.40
    minimum_informed_beams: int = 20
    maximum_scan_points: int = 360
    residuals_rad: Tuple[float, ...] = (
        0.0,
        0.035,
        -0.035,
        0.070,
        -0.070,
    )

    def __post_init__(self):
        positive = (
            self.wheelbase_m,
            self.vehicle_length_m,
            self.vehicle_width_m,
            self.prediction_horizon_s,
            self.prediction_dt_s,
            self.maximum_scan_age_s,
            self.maximum_steering_rad,
            self.minimum_speed_mps,
            self.range_roi_m,
            self.roi_half_angle_rad,
        )
        if any(
            not math.isfinite(float(value)) or float(value) <= 0.0
            for value in positive
        ):
            raise ValueError("local time-gain positive limits are invalid")
        nonnegative = (
            self.laser_x_offset_m,
            self.control_delay_s,
            self.minimum_clearance_m,
            self.clearance_comparison_tolerance_m,
            self.minimum_forward_progress_gain_m,
            self.minimum_curvature_continuity_gain_inv_m,
            self.minimum_time_gain_score_s,
            self.curvature_time_weight_s_m,
            self.residual_penalty_s_per_rad,
            self.curvature_transition_weight,
        )
        if any(
            not math.isfinite(float(value)) or float(value) < 0.0
            for value in nonnegative
        ):
            raise ValueError(
                "local time-gain non-negative limits are invalid"
            )
        integer_limits = (
            ("minimum_informed_beams", self.minimum_informed_beams),
            ("maximum_scan_points", self.maximum_scan_points),
        )
        for name, value in integer_limits:
            if (
                isinstance(value, bool)
                or int(value) != value
                or int(value) < 1
            ):
                raise ValueError("{} must be a positive integer".format(name))
        residuals = tuple(float(value) for value in self.residuals_rad)
        expected = (0.0, 0.035, -0.035, 0.070, -0.070)
        if len(residuals) != len(expected) or any(
            not math.isclose(value, reference, abs_tol=1.0e-12)
            for value, reference in zip(residuals, expected)
        ):
            raise ValueError(
                "residuals_rad must be (0, +0.035, -0.035, +0.070, -0.070)"
            )


@dataclass(frozen=True)
class LocalScanEvidence:
    """Immutable obstacle endpoints from one received LaserScan."""

    points_vehicle_m: np.ndarray
    source_stamp_ns: int
    receipt_age_s: float
    informed_beam_count: int
    receipt_stamp_ns: int = 0


@dataclass(frozen=True)
class LocalArcEvaluation:
    """One residual candidate and every quantity used for its decision."""

    candidate_id: int
    residual_rad: float
    steering_rad: float
    minimum_clearance_m: float
    required_clearance_m: float
    terminal_progress_m: float
    terminal_lateral_m: float
    terminal_yaw_rad: float
    path_length_m: float
    curvature_inv_m: float
    curvature_continuity_cost_inv_m: float
    forward_progress_gain_m: float
    curvature_continuity_gain_inv_m: float
    time_gain_score_s: float
    hard_gate_passed: bool
    gain_gate_passed: bool
    selectable: bool
    rejection_reason: str
    trajectory_vehicle_m: np.ndarray


@dataclass(frozen=True)
class LocalTimeGainDecision:
    """Selected residual plus structured diagnostics for all five arcs."""

    selected_candidate_id: int
    selected_steering_rad: float
    selected_residual_rad: float
    applied: bool
    reason: str
    source_stamp_ns: int
    receipt_stamp_ns: int
    scan_age_s: float
    base_minimum_clearance_m: float
    selectable_candidate_count: int
    compute_time_ms: float
    candidates: Tuple[LocalArcEvaluation, ...]


@dataclass(frozen=True)
class PhaseResidualEvaluation:
    """Current-scan certificate for one exact committed residual."""

    residual_rad: float
    steering_rad: float
    base_minimum_clearance_m: float
    minimum_clearance_m: float
    required_clearance_m: float
    base_terminal_progress_m: float
    terminal_progress_m: float
    base_terminal_yaw_rad: float
    terminal_yaw_rad: float
    hard_gate_passed: bool
    progress_gate_passed: bool
    admissible: bool
    reason: str
    compute_time_ms: float
    fixed_clearance_gate_passed: bool = False
    relative_clearance_gate_passed: bool = False
    benefit_gate_passed: bool = False
    base_terminal_lateral_m: float = math.nan
    terminal_lateral_m: float = math.nan
    inward_lateral_gain_m: float = math.nan
    forward_progress_loss_m: float = math.nan
    absolute_yaw_increase_rad: float = math.nan
    inward_progress_ratio: float = math.nan
    relative_clearance_credit_m: float = 0.0
    benefit_mode: str = "entry"


def prepare_local_scan(
    ranges,
    angle_min_rad,
    angle_increment_rad,
    range_min_m,
    range_max_m,
    source_stamp_ns,
    receipt_age_s,
    config=None,
    receipt_stamp_ns=0,
):
    """Convert raw LaserScan values to immutable rear-axle-frame endpoints.

    Positive infinity and returns at ``range_max_m`` are treated as informed
    free space.  NaNs and returns below ``range_min_m`` are unknown and do not
    contribute to the informed-beam count.
    """

    cfg = config or LocalTimeGainConfig()
    numeric = (
        angle_min_rad,
        angle_increment_rad,
        range_min_m,
        range_max_m,
        receipt_age_s,
    )
    try:
        values = tuple(float(value) for value in numeric)
        stamp = int(source_stamp_ns)
        receipt_stamp = int(receipt_stamp_ns)
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not math.isfinite(value) for value in values):
        return None
    angle_min, angle_increment, range_min, range_max, scan_age = values
    if (
        angle_increment == 0.0
        or range_min < 0.0
        or range_max <= max(range_min, 0.05)
        or scan_age < 0.0
        or stamp < 0
        or receipt_stamp < 0
    ):
        return None

    try:
        scan = np.asarray(ranges, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if scan.size < 5:
        return None
    angles = (
        angle_min
        + np.arange(scan.size, dtype=np.float64) * angle_increment
    )
    lower = max(range_min, 0.05)
    upper = range_max * 0.999
    finite = np.isfinite(scan)
    obstacle = finite & (scan > lower) & (scan < upper)
    informed_free = np.isposinf(scan) | (
        finite & (scan >= upper) & (scan > 0.0)
    )
    informed_count = int(
        np.count_nonzero(obstacle) + np.count_nonzero(informed_free)
    )

    ranges_obstacle = scan[obstacle]
    angles_obstacle = angles[obstacle]
    if ranges_obstacle.size:
        x_m = (
            cfg.laser_x_offset_m
            + ranges_obstacle * np.cos(angles_obstacle)
        )
        y_m = ranges_obstacle * np.sin(angles_obstacle)
        radius_m = np.hypot(x_m, y_m)
        bearing_rad = np.arctan2(y_m, x_m)
        roi = (
            (np.abs(bearing_rad) <= cfg.roi_half_angle_rad)
            & (radius_m <= cfg.range_roi_m)
        )
        x_m = x_m[roi]
        y_m = y_m[roi]
        radius_m = radius_m[roi]
        bearing_rad = bearing_rad[roi]
    else:
        x_m = np.empty(0, dtype=np.float64)
        y_m = np.empty(0, dtype=np.float64)
        radius_m = np.empty(0, dtype=np.float64)
        bearing_rad = np.empty(0, dtype=np.float64)

    if x_m.size > cfg.maximum_scan_points:
        span = 2.0 * cfg.roi_half_angle_rad
        bucket = np.clip(
            (
                (bearing_rad + cfg.roi_half_angle_rad)
                / span
                * cfg.maximum_scan_points
            ).astype(np.int64),
            0,
            cfg.maximum_scan_points - 1,
        )
        order = np.lexsort((radius_m, bucket))
        _, first = np.unique(bucket[order], return_index=True)
        keep = order[first]
        x_m = x_m[keep]
        y_m = y_m[keep]

    points = np.column_stack((x_m, y_m)).astype(
        np.float64,
        copy=False,
    )
    if not np.all(np.isfinite(points)):
        return None
    points.setflags(write=False)
    return LocalScanEvidence(
        points_vehicle_m=points,
        source_stamp_ns=stamp,
        receipt_age_s=scan_age,
        informed_beam_count=informed_count,
        receipt_stamp_ns=receipt_stamp,
    )


def _rollout_candidates(
    steering_rad,
    speed_mps,
    previous_steering_rad,
    config,
):
    """Vectorized candidate Ackermann rollout including command delay."""

    steering = np.asarray(steering_rad, dtype=np.float64)
    n_candidates = steering.size
    steps = max(
        int(math.ceil(config.prediction_horizon_s / config.prediction_dt_s)),
        1,
    )
    dt = config.prediction_horizon_s / float(steps)
    poses = np.empty((n_candidates, steps + 1, 3), dtype=np.float64)
    poses[:, 0, :] = 0.0
    x_m = np.zeros(n_candidates, dtype=np.float64)
    y_m = np.zeros(n_candidates, dtype=np.float64)
    yaw_rad = np.zeros(n_candidates, dtype=np.float64)

    for step in range(steps):
        time_s = float(step) * dt
        if time_s < config.control_delay_s:
            step_steering = np.full(
                n_candidates,
                previous_steering_rad,
                dtype=np.float64,
            )
        else:
            step_steering = steering
        curvature = np.tan(step_steering) / config.wheelbase_m
        x_m = x_m + speed_mps * np.cos(yaw_rad) * dt
        y_m = y_m + speed_mps * np.sin(yaw_rad) * dt
        yaw_rad = yaw_rad + speed_mps * curvature * dt
        poses[:, step + 1, 0] = x_m
        poses[:, step + 1, 1] = y_m
        poses[:, step + 1, 2] = yaw_rad
    return poses


def _swept_rectangle_clearance(points_vehicle_m, poses, config):
    """Exact endpoint clearance to the swept oriented body rectangle."""

    candidate_count = poses.shape[0]
    if points_vehicle_m.shape[0] == 0:
        return np.full(
            candidate_count,
            config.range_roi_m,
            dtype=np.float64,
        )

    # The rollout pose is the rear-axle centre.  Match the AC-ARPS convention
    # that front and rear overhangs are equal: rear_overhang=(length-L)/2.
    # The geometric body centre is therefore L/2 ahead of the rear axle.
    body_centre_offset_m = 0.5 * config.wheelbase_m
    yaw = poses[:, :, 2]
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    centre_x = poses[:, :, 0] + body_centre_offset_m * cosine
    centre_y = poses[:, :, 1] + body_centre_offset_m * sine
    relative_x = (
        points_vehicle_m[None, None, :, 0]
        - centre_x[:, :, None]
    )
    relative_y = (
        points_vehicle_m[None, None, :, 1]
        - centre_y[:, :, None]
    )
    local_x = (
        cosine[:, :, None] * relative_x
        + sine[:, :, None] * relative_y
    )
    local_y = (
        -sine[:, :, None] * relative_x
        + cosine[:, :, None] * relative_y
    )
    outside_x = np.maximum(
        np.abs(local_x) - 0.5 * config.vehicle_length_m,
        0.0,
    )
    outside_y = np.maximum(
        np.abs(local_y) - 0.5 * config.vehicle_width_m,
        0.0,
    )
    distance = np.hypot(outside_x, outside_y)
    return np.min(distance, axis=(1, 2))


def _empty_decision(
    base_steering_rad,
    reason,
    started_at,
    scan=None,
):
    stamp = scan.source_stamp_ns if isinstance(scan, LocalScanEvidence) else 0
    receipt_stamp = (
        scan.receipt_stamp_ns if isinstance(scan, LocalScanEvidence) else 0
    )
    scan_age = (
        scan.receipt_age_s
        if isinstance(scan, LocalScanEvidence)
        else math.nan
    )
    return LocalTimeGainDecision(
        selected_candidate_id=0,
        selected_steering_rad=float(base_steering_rad),
        selected_residual_rad=0.0,
        applied=False,
        reason=str(reason),
        source_stamp_ns=int(stamp),
        receipt_stamp_ns=int(receipt_stamp),
        scan_age_s=float(scan_age),
        base_minimum_clearance_m=math.nan,
        selectable_candidate_count=0,
        compute_time_ms=(time.perf_counter() - started_at) * 1000.0,
        candidates=(),
    )


def evaluate_local_time_gain(
    prepared_scan,
    base_steering_rad,
    speed_mps,
    *,
    previous_steering_rad=None,
    negative_evidence=False,
    allowed_steering_interval_rad=None,
    config=None,
):
    """Evaluate and select ``base + [0, +/-0.035, +/-0.070]``.

    ``negative_evidence`` is the caller's explicit revocation input (dynamic
    obstacle mode, recovery, parent-candidate change, and similar conditions).
    It makes every non-base candidate unselectable in the same call; no old
    credit is reused.

    ``allowed_steering_interval_rad`` optionally binds residual candidates to
    a parent gap/candidate identity.  It is a closed ``(lower, upper)``
    interval in steering-command space.

    """

    started_at = time.perf_counter()
    cfg = config or LocalTimeGainConfig()
    try:
        base = float(base_steering_rad)
        speed = float(speed_mps)
        previous = (
            base
            if previous_steering_rad is None
            else float(previous_steering_rad)
        )
    except (TypeError, ValueError, OverflowError):
        return _empty_decision(
            0.0,
            "nonfinite_input",
            started_at,
            prepared_scan,
        )
    if any(not math.isfinite(value) for value in (base, speed, previous)):
        return _empty_decision(
            base if math.isfinite(base) else 0.0,
            "nonfinite_input",
            started_at,
            prepared_scan,
        )
    if speed < cfg.minimum_speed_mps:
        return _empty_decision(
            base,
            "speed_below_selection_floor",
            started_at,
            prepared_scan,
        )
    if abs(base) > cfg.maximum_steering_rad + 1.0e-12:
        return _empty_decision(
            base,
            "base_steering_out_of_range",
            started_at,
            prepared_scan,
        )
    if not isinstance(prepared_scan, LocalScanEvidence):
        return _empty_decision(
            base,
            "no_valid_scan",
            started_at,
            prepared_scan,
        )
    if (
        not math.isfinite(float(prepared_scan.receipt_age_s))
        or prepared_scan.receipt_age_s < 0.0
        or prepared_scan.receipt_age_s > cfg.maximum_scan_age_s
    ):
        return _empty_decision(
            base,
            "stale_scan",
            started_at,
            prepared_scan,
        )
    points = np.asarray(prepared_scan.points_vehicle_m, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or not np.all(np.isfinite(points))
    ):
        return _empty_decision(
            base,
            "invalid_scan_points",
            started_at,
            prepared_scan,
        )
    if prepared_scan.informed_beam_count < cfg.minimum_informed_beams:
        return _empty_decision(
            base,
            "insufficient_scan_evidence",
            started_at,
            prepared_scan,
        )

    gap_interval_valid = True
    gap_lower = -math.inf
    gap_upper = math.inf
    if allowed_steering_interval_rad is not None:
        try:
            gap_lower, gap_upper = (
                float(allowed_steering_interval_rad[0]),
                float(allowed_steering_interval_rad[1]),
            )
        except (TypeError, ValueError, IndexError, OverflowError):
            gap_interval_valid = False
        if (
            not math.isfinite(gap_lower)
            or not math.isfinite(gap_upper)
            or gap_lower > gap_upper
        ):
            gap_interval_valid = False

    residuals = np.asarray(cfg.residuals_rad, dtype=np.float64)
    steering = base + residuals
    trajectories = _rollout_candidates(
        steering,
        speed,
        previous,
        cfg,
    )
    clearances = _swept_rectangle_clearance(points, trajectories, cfg)
    base_clearance = float(clearances[0])
    required_clearance = max(cfg.minimum_clearance_m, base_clearance)

    previous_curvature = math.tan(previous) / cfg.wheelbase_m
    curvatures = np.tan(steering) / cfg.wheelbase_m
    continuity_cost = (
        np.abs(curvatures)
        + cfg.curvature_transition_weight
        * np.abs(curvatures - previous_curvature)
    )
    base_continuity_cost = float(continuity_cost[0])
    terminal_progress = trajectories[:, -1, 0]
    terminal_lateral = trajectories[:, -1, 1]
    terminal_yaw = trajectories[:, -1, 2]
    deltas = np.diff(trajectories[:, :, :2], axis=1)
    path_length = np.sum(np.hypot(deltas[:, :, 0], deltas[:, :, 1]), axis=1)
    progress_gain = terminal_progress - terminal_progress[0]
    curvature_gain = base_continuity_cost - continuity_cost
    time_gain_score = (
        progress_gain / max(speed, cfg.minimum_speed_mps)
        + cfg.curvature_time_weight_s_m * curvature_gain
        - cfg.residual_penalty_s_per_rad * np.abs(residuals)
    )

    evaluations = []
    for index, residual in enumerate(residuals):
        trajectory = np.array(trajectories[index], copy=True)
        trajectory.setflags(write=False)
        steering_in_range = (
            abs(float(steering[index]))
            <= cfg.maximum_steering_rad + 1.0e-12
        )
        same_gap = (
            gap_interval_valid
            and gap_lower - 1.0e-12
            <= float(steering[index])
            <= gap_upper + 1.0e-12
        )
        clearance_passed = (
            float(clearances[index])
            + cfg.clearance_comparison_tolerance_m
            >= required_clearance
        )
        hard_gate_passed = bool(
            steering_in_range and same_gap and clearance_passed
        )
        gain_gate_passed = bool(
            float(progress_gain[index])
            >= cfg.minimum_forward_progress_gain_m
            or float(curvature_gain[index])
            >= cfg.minimum_curvature_continuity_gain_inv_m
        )
        score_passed = bool(
            float(time_gain_score[index])
            >= cfg.minimum_time_gain_score_s
        )

        if index == 0:
            selectable = False
            rejection = "base_reference"
        elif bool(negative_evidence):
            selectable = False
            rejection = "negative_evidence"
        elif not gap_interval_valid:
            selectable = False
            rejection = "invalid_gap_interval"
        elif not steering_in_range:
            selectable = False
            rejection = "steering_limit"
        elif not same_gap:
            selectable = False
            rejection = "parent_gap_mismatch"
        elif not clearance_passed:
            selectable = False
            rejection = "clearance_below_base_or_fixed_gate"
        elif not gain_gate_passed:
            selectable = False
            rejection = "no_progress_or_curvature_gain"
        elif not score_passed:
            selectable = False
            rejection = "time_gain_score_below_gate"
        else:
            selectable = True
            rejection = "selectable"

        evaluations.append(
            LocalArcEvaluation(
                candidate_id=int(index),
                residual_rad=float(residual),
                steering_rad=float(steering[index]),
                minimum_clearance_m=float(clearances[index]),
                required_clearance_m=float(required_clearance),
                terminal_progress_m=float(terminal_progress[index]),
                terminal_lateral_m=float(terminal_lateral[index]),
                terminal_yaw_rad=float(terminal_yaw[index]),
                path_length_m=float(path_length[index]),
                curvature_inv_m=float(curvatures[index]),
                curvature_continuity_cost_inv_m=float(
                    continuity_cost[index]
                ),
                forward_progress_gain_m=float(progress_gain[index]),
                curvature_continuity_gain_inv_m=float(
                    curvature_gain[index]
                ),
                time_gain_score_s=float(time_gain_score[index]),
                hard_gate_passed=hard_gate_passed,
                gain_gate_passed=gain_gate_passed,
                selectable=selectable,
                rejection_reason=rejection,
                trajectory_vehicle_m=trajectory,
            )
        )

    selectable = [
        candidate for candidate in evaluations if candidate.selectable
    ]
    if selectable:
        selected = max(
            selectable,
            key=lambda candidate: (
                candidate.time_gain_score_s,
                -abs(candidate.residual_rad),
                candidate.minimum_clearance_m,
            ),
        )
        reason = "selected_local_time_gain"
    else:
        selected = evaluations[0]
        if bool(negative_evidence):
            reason = "negative_evidence_fallback"
        elif not gap_interval_valid:
            reason = "invalid_gap_interval_fallback"
        else:
            reason = "no_admissible_gain"

    return LocalTimeGainDecision(
        selected_candidate_id=selected.candidate_id,
        selected_steering_rad=selected.steering_rad,
        selected_residual_rad=selected.residual_rad,
        applied=selected.candidate_id != 0,
        reason=reason,
        source_stamp_ns=int(prepared_scan.source_stamp_ns),
        receipt_stamp_ns=int(prepared_scan.receipt_stamp_ns),
        scan_age_s=float(prepared_scan.receipt_age_s),
        base_minimum_clearance_m=base_clearance,
        selectable_candidate_count=len(selectable),
        compute_time_ms=(time.perf_counter() - started_at) * 1000.0,
        candidates=tuple(evaluations),
    )


_PHASE_BENEFIT_MODES = frozenset(("entry", "base", "apex"))
_APEX_MINIMUM_INWARD_LATERAL_GAIN_M = 0.030
_APEX_MAXIMUM_FORWARD_PROGRESS_LOSS_M = 0.085
_APEX_MAXIMUM_ABSOLUTE_YAW_INCREASE_RAD = 0.130
_APEX_MINIMUM_INWARD_PROGRESS_RATIO = 0.50
_PHASE_BENEFIT_TOLERANCE = 1.0e-12


def evaluate_phase_residual(
    prepared_scan,
    base_steering_rad,
    exact_residual_rad,
    speed_mps,
    *,
    previous_steering_rad=None,
    require_progress_benefit=True,
    benefit_mode=None,
    turn_sign=0,
    relative_clearance_credit_m=0.0,
    config=None,
):
    """Certify one exact residual used by a committed corner phase.

    The fixed vehicle-clearance floor and the relative-to-base gate are
    independent.  Entry clearance credit may relax only the latter:

    ``required = max(fixed_floor, base_clearance - credit)``.

    ``entry`` retains the original progress and heading benefit test.
    ``base`` accepts only a zero residual.  ``apex`` accepts a same-turn
    inside residual only when the rollout supplies material inward movement
    with bounded forward-progress and heading costs.

    ``benefit_mode=None`` preserves callers from the original API:
    ``require_progress_benefit=True`` selects ``entry`` for a non-zero
    residual, while ``False`` keeps the former benefit-free certification.
    New phase-aware callers should always pass an explicit mode.
    """

    started_at = time.perf_counter()
    cfg = config or LocalTimeGainConfig()
    resolved_mode = "entry"
    resolved_credit = 0.0

    def result(
        *,
        residual=0.0,
        steering=0.0,
        base_clearance=math.nan,
        clearance=math.nan,
        required=math.nan,
        base_progress=math.nan,
        progress=math.nan,
        base_lateral=math.nan,
        lateral=math.nan,
        base_yaw=math.nan,
        yaw=math.nan,
        inward_gain=math.nan,
        progress_loss=math.nan,
        yaw_increase=math.nan,
        inward_progress_ratio=math.nan,
        hard=False,
        fixed_clearance_passed=False,
        relative_clearance_passed=False,
        progress_passed=False,
        benefit_passed=False,
        admissible=False,
        reason="invalid_input",
    ):
        return PhaseResidualEvaluation(
            residual_rad=float(residual),
            steering_rad=float(steering),
            base_minimum_clearance_m=float(base_clearance),
            minimum_clearance_m=float(clearance),
            required_clearance_m=float(required),
            base_terminal_progress_m=float(base_progress),
            terminal_progress_m=float(progress),
            base_terminal_yaw_rad=float(base_yaw),
            terminal_yaw_rad=float(yaw),
            hard_gate_passed=bool(hard),
            progress_gate_passed=bool(progress_passed),
            admissible=bool(admissible),
            reason=str(reason),
            compute_time_ms=(time.perf_counter() - started_at) * 1000.0,
            fixed_clearance_gate_passed=bool(fixed_clearance_passed),
            relative_clearance_gate_passed=bool(
                relative_clearance_passed
            ),
            benefit_gate_passed=bool(benefit_passed),
            base_terminal_lateral_m=float(base_lateral),
            terminal_lateral_m=float(lateral),
            inward_lateral_gain_m=float(inward_gain),
            forward_progress_loss_m=float(progress_loss),
            absolute_yaw_increase_rad=float(yaw_increase),
            inward_progress_ratio=float(inward_progress_ratio),
            relative_clearance_credit_m=float(resolved_credit),
            benefit_mode=str(resolved_mode),
        )

    try:
        base = float(base_steering_rad)
        residual = float(exact_residual_rad)
        speed = float(speed_mps)
        previous = (
            base
            if previous_steering_rad is None
            else float(previous_steering_rad)
        )
        credit = float(relative_clearance_credit_m)
    except (TypeError, ValueError, OverflowError):
        return result()
    steering = base + residual
    if any(
        not math.isfinite(value)
        for value in (
            base,
            residual,
            speed,
            previous,
            steering,
            credit,
        )
    ):
        return result(
            residual=residual if math.isfinite(residual) else 0.0,
            steering=steering if math.isfinite(steering) else 0.0,
            reason="nonfinite_input",
        )
    if (
        isinstance(relative_clearance_credit_m, bool)
        or credit < 0.0
    ):
        return result(
            residual=residual,
            steering=steering,
            reason="invalid_relative_clearance_credit",
        )
    resolved_credit = credit
    if not isinstance(require_progress_benefit, bool):
        return result(
            residual=residual,
            steering=steering,
            reason="invalid_benefit_mode",
        )
    explicit_mode = benefit_mode is not None
    if explicit_mode:
        if (
            not isinstance(benefit_mode, str)
            or benefit_mode not in _PHASE_BENEFIT_MODES
        ):
            return result(
                residual=residual,
                steering=steering,
                reason="invalid_benefit_mode",
            )
        resolved_mode = benefit_mode
    elif abs(residual) <= _PHASE_BENEFIT_TOLERANCE:
        resolved_mode = "base"
    elif require_progress_benefit:
        resolved_mode = "entry"
    else:
        # Compatibility with the original benefit-free apex/exit call.
        resolved_mode = "legacy"

    try:
        resolved_turn_sign = int(turn_sign)
    except (TypeError, ValueError, OverflowError):
        return result(
            residual=residual,
            steering=steering,
            reason="invalid_turn_sign",
        )
    if (
        isinstance(turn_sign, bool)
        or resolved_turn_sign != turn_sign
        or resolved_turn_sign not in (-1, 0, 1)
        or (
            resolved_mode == "apex"
            and resolved_turn_sign not in (-1, 1)
        )
    ):
        return result(
            residual=residual,
            steering=steering,
            reason="invalid_turn_sign",
        )

    if speed < cfg.minimum_speed_mps:
        return result(
            residual=residual,
            steering=steering,
            reason="speed_below_selection_floor",
        )
    if not isinstance(prepared_scan, LocalScanEvidence):
        return result(
            residual=residual,
            steering=steering,
            reason="no_valid_scan",
        )
    if (
        not math.isfinite(float(prepared_scan.receipt_age_s))
        or prepared_scan.receipt_age_s < 0.0
        or prepared_scan.receipt_age_s > cfg.maximum_scan_age_s
    ):
        return result(
            residual=residual,
            steering=steering,
            reason="stale_scan",
        )
    points = np.asarray(prepared_scan.points_vehicle_m, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or not np.all(np.isfinite(points))
    ):
        return result(
            residual=residual,
            steering=steering,
            reason="invalid_scan_points",
        )
    if prepared_scan.informed_beam_count < cfg.minimum_informed_beams:
        return result(
            residual=residual,
            steering=steering,
            reason="insufficient_scan_evidence",
        )

    steering_values = np.asarray((base, steering), dtype=np.float64)
    trajectories = _rollout_candidates(
        steering_values,
        speed,
        previous,
        cfg,
    )
    clearances = _swept_rectangle_clearance(points, trajectories, cfg)
    base_clearance = float(clearances[0])
    candidate_clearance = float(clearances[1])
    required_clearance = max(
        cfg.minimum_clearance_m,
        base_clearance - resolved_credit,
    )
    base_progress = float(trajectories[0, -1, 0])
    candidate_progress = float(trajectories[1, -1, 0])
    base_lateral = float(trajectories[0, -1, 1])
    candidate_lateral = float(trajectories[1, -1, 1])
    base_yaw = float(trajectories[0, -1, 2])
    candidate_yaw = float(trajectories[1, -1, 2])
    inward_lateral_gain = float(
        resolved_turn_sign * (candidate_lateral - base_lateral)
    )
    forward_progress_loss = float(
        base_progress - candidate_progress
    )
    absolute_yaw_increase = float(
        abs(candidate_yaw) - abs(base_yaw)
    )
    inward_progress_ratio = float(
        inward_lateral_gain
        / max(forward_progress_loss, _PHASE_BENEFIT_TOLERANCE)
    )

    steering_in_range = (
        abs(base) <= cfg.maximum_steering_rad + 1.0e-12
        and abs(steering) <= cfg.maximum_steering_rad + 1.0e-12
    )
    fixed_clearance_gate_passed = bool(
        candidate_clearance + cfg.clearance_comparison_tolerance_m
        >= cfg.minimum_clearance_m
    )
    relative_clearance_gate_passed = bool(
        candidate_clearance + cfg.clearance_comparison_tolerance_m
        >= base_clearance - resolved_credit
    )
    hard_gate_passed = bool(
        steering_in_range
        and fixed_clearance_gate_passed
        and relative_clearance_gate_passed
    )
    progress_gate_passed = bool(
        candidate_progress + _PHASE_BENEFIT_TOLERANCE
        >= base_progress
        and abs(candidate_yaw)
        <= abs(base_yaw) + _PHASE_BENEFIT_TOLERANCE
    )
    if resolved_mode == "entry":
        benefit_gate_passed = progress_gate_passed
    elif resolved_mode == "base":
        benefit_gate_passed = bool(
            abs(residual) <= _PHASE_BENEFIT_TOLERANCE
        )
    elif resolved_mode == "apex":
        benefit_gate_passed = bool(
            resolved_turn_sign * residual > _PHASE_BENEFIT_TOLERANCE
            and inward_lateral_gain + _PHASE_BENEFIT_TOLERANCE
            >= _APEX_MINIMUM_INWARD_LATERAL_GAIN_M
            and forward_progress_loss
            <= _APEX_MAXIMUM_FORWARD_PROGRESS_LOSS_M
            + _PHASE_BENEFIT_TOLERANCE
            and absolute_yaw_increase
            <= _APEX_MAXIMUM_ABSOLUTE_YAW_INCREASE_RAD
            + _PHASE_BENEFIT_TOLERANCE
            and inward_progress_ratio + _PHASE_BENEFIT_TOLERANCE
            >= _APEX_MINIMUM_INWARD_PROGRESS_RATIO
        )
    else:
        benefit_gate_passed = True

    admissible = bool(hard_gate_passed and benefit_gate_passed)
    if not steering_in_range:
        reason = "steering_limit"
    elif not fixed_clearance_gate_passed:
        reason = "clearance_below_fixed_gate"
    elif not relative_clearance_gate_passed:
        reason = "clearance_below_relative_gate"
    elif not benefit_gate_passed and resolved_mode == "entry":
        reason = "no_phase_progress_benefit"
    elif not benefit_gate_passed and resolved_mode == "apex":
        reason = "no_apex_benefit"
    elif not benefit_gate_passed and resolved_mode == "base":
        reason = "base_mode_requires_zero_residual"
    else:
        reason = "admissible"
    return result(
        residual=residual,
        steering=steering,
        base_clearance=base_clearance,
        clearance=candidate_clearance,
        required=required_clearance,
        base_progress=base_progress,
        progress=candidate_progress,
        base_lateral=base_lateral,
        lateral=candidate_lateral,
        base_yaw=base_yaw,
        yaw=candidate_yaw,
        inward_gain=inward_lateral_gain,
        progress_loss=forward_progress_loss,
        yaw_increase=absolute_yaw_increase,
        inward_progress_ratio=inward_progress_ratio,
        hard=hard_gate_passed,
        fixed_clearance_passed=fixed_clearance_gate_passed,
        relative_clearance_passed=relative_clearance_gate_passed,
        progress_passed=progress_gate_passed,
        benefit_passed=benefit_gate_passed,
        admissible=admissible,
        reason=reason,
    )


__all__ = (
    "LocalArcEvaluation",
    "LocalScanEvidence",
    "LocalTimeGainConfig",
    "LocalTimeGainDecision",
    "PhaseResidualEvaluation",
    "evaluate_local_time_gain",
    "evaluate_phase_residual",
    "prepare_local_scan",
)
