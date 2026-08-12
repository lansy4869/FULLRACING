"""ROS-independent helpers and registered constants for v5-derived ablations.

The certificate path can validate one small curvature-continuity residual and
one fixed 1.4 m/s recovery uplift around frozen v5.  The separately named
``curve_fast_*`` fields register a performance-only MCO ablation: that mode
uses a 1.9 m/s recovery platform and rate-separated speed scheduling, and is
not certificate-backed.  Neither path uses map or centreline data to create a
steering target.
"""

from dataclasses import dataclass
import math

import numpy as np


RECOVERY_NORMAL = 0
RECOVERY_COMMIT_1P4 = 1
RECOVERY_LATCH_1P2 = 2


@dataclass(frozen=True)
class ContinuousSafetyConfig:
    wheelbase_m: float = 0.25
    vehicle_length_m: float = 0.55
    vehicle_width_m: float = 0.293
    laser_x_offset_m: float = 0.12
    maximum_scan_age_s: float = 0.05
    compute_budget_s: float = 0.005
    # The steering-residual experiment is retained for reproducible ablation,
    # but disabled in the formal candidate.  Even confirmed-straight residuals
    # moved the subsequent MCO corner-entry phase and reduced clearance.
    continuity_enabled: bool = False
    continuity_residual_angle_rad: float = 0.008
    continuity_straight_max_steering_rad: float = 0.060
    continuity_admission_clearance_m: float = 0.135
    continuity_hold_clearance_m: float = 0.110
    recovery_speed_mps: float = 1.40
    recovery_fallback_speed_mps: float = 1.20
    # Performance-only MCO ablation.  Keeping this distinct from the
    # certificate-backed 1.4 -> 1.2 path prevents a fast result from being
    # misreported as certified.
    curve_fast_experiment_enabled: bool = False
    curve_fast_recovery_speed_mps: float = 1.90
    # Keep current-scan steering at sensor rate while the expensive speed
    # supervisor runs every second command.
    curve_fast_speed_schedule_divider: int = 2
    recovery_admission_clearance_m: float = 0.200
    recovery_hold_clearance_m: float = 0.110
    control_delay_s: float = 0.10
    safe_deceleration_mps2: float = 5.0
    stopping_margin_m: float = 0.35
    rollout_step_m: float = 0.05
    release_confirm_scans: int = 2

    def __post_init__(self):
        if not isinstance(self.continuity_enabled, bool):
            raise ValueError("continuity_enabled must be boolean")
        if not isinstance(self.curve_fast_experiment_enabled, bool):
            raise ValueError(
                "curve_fast_experiment_enabled must be boolean"
            )
        positive = (
            self.wheelbase_m,
            self.vehicle_length_m,
            self.vehicle_width_m,
            self.maximum_scan_age_s,
            self.compute_budget_s,
            self.continuity_residual_angle_rad,
            self.continuity_straight_max_steering_rad,
            self.continuity_admission_clearance_m,
            self.continuity_hold_clearance_m,
            self.recovery_speed_mps,
            self.recovery_fallback_speed_mps,
            self.curve_fast_recovery_speed_mps,
            self.recovery_admission_clearance_m,
            self.recovery_hold_clearance_m,
            self.safe_deceleration_mps2,
            self.rollout_step_m,
        )
        if any(
            not math.isfinite(float(value)) or float(value) <= 0.0
            for value in positive
        ):
            raise ValueError("continuous safety positive limits are invalid")
        nonnegative = (
            self.laser_x_offset_m,
            self.control_delay_s,
            self.stopping_margin_m,
        )
        if any(
            not math.isfinite(float(value)) or float(value) < 0.0
            for value in nonnegative
        ):
            raise ValueError(
                "continuous safety non-negative limits are invalid"
            )
        if (
            self.continuity_hold_clearance_m
            > self.continuity_admission_clearance_m
            or self.recovery_hold_clearance_m
            > self.recovery_admission_clearance_m
        ):
            raise ValueError(
                "hold clearance cannot exceed admission clearance"
            )
        if self.recovery_fallback_speed_mps > self.recovery_speed_mps:
            raise ValueError(
                "recovery fallback speed cannot exceed recovery speed"
            )
        if (
            isinstance(self.release_confirm_scans, bool)
            or int(self.release_confirm_scans) != self.release_confirm_scans
            or int(self.release_confirm_scans) < 1
        ):
            raise ValueError(
                "release_confirm_scans must be a positive integer"
            )
        if (
            isinstance(self.curve_fast_speed_schedule_divider, bool)
            or int(self.curve_fast_speed_schedule_divider)
            != self.curve_fast_speed_schedule_divider
            or int(self.curve_fast_speed_schedule_divider) < 1
        ):
            raise ValueError(
                "curve_fast_speed_schedule_divider must be a positive integer"
            )


@dataclass(frozen=True)
class PreparedScan:
    points_vehicle_m: np.ndarray
    source_stamp_ns: int
    receipt_age_s: float
    receipt_stamp_ns: int = 0


@dataclass(frozen=True)
class ClearanceCertificate:
    valid: bool
    minimum_clearance_m: float
    tail_distance_m: float
    reason: str


@dataclass(frozen=True)
class RecoveryCommitDecision:
    state: int
    speed_mps: float
    reason: str


def prepare_scan_points(
    ranges,
    angle_min_rad,
    angle_increment_rad,
    range_max_m,
    source_stamp_ns,
    receipt_age_s,
    config=None,
    receipt_stamp_ns=0,
):
    """Convert one fresh scan to immutable vehicle-frame endpoints."""

    cfg = config or ContinuousSafetyConfig()
    values = (
        angle_min_rad,
        angle_increment_rad,
        range_max_m,
        receipt_age_s,
    )
    if any(not math.isfinite(float(value)) for value in values):
        return None
    if (
        float(angle_increment_rad) <= 0.0
        or float(range_max_m) <= 0.0
        or int(source_stamp_ns) <= 0
        or float(receipt_age_s) < 0.0
        or float(receipt_age_s) > cfg.maximum_scan_age_s
    ):
        return None
    scan = np.asarray(ranges, dtype=float).ravel()
    if scan.size < 5:
        return None
    angles = (
        float(angle_min_rad)
        + np.arange(scan.size, dtype=float) * float(angle_increment_rad)
    )
    valid = (
        np.isfinite(scan)
        & (scan > 0.05)
        & (scan <= float(range_max_m))
    )
    if np.count_nonzero(valid) < 20:
        return None
    points = np.column_stack(
        (
            cfg.laser_x_offset_m
            + scan[valid] * np.cos(angles[valid]),
            scan[valid] * np.sin(angles[valid]),
        )
    )
    if not np.all(np.isfinite(points)):
        return None
    points.setflags(write=False)
    return PreparedScan(
        points_vehicle_m=points,
        source_stamp_ns=int(source_stamp_ns),
        receipt_age_s=float(receipt_age_s),
        receipt_stamp_ns=int(receipt_stamp_ns),
    )


def continuity_steering_candidate(
    base_steering_rad,
    previous_steering_rad,
    config=None,
):
    """Return a candidate no farther than the registered v5 residual."""

    cfg = config or ContinuousSafetyConfig()
    base = float(base_steering_rad)
    previous = float(previous_steering_rad)
    if not math.isfinite(base) or not math.isfinite(previous):
        return None
    # A sign reversal is a candidate-identity change, not a smoothing event.
    if base * previous < 0.0 and min(abs(base), abs(previous)) > 0.02:
        return None
    previous_curvature = math.tan(previous) / cfg.wheelbase_m
    # Bound in steering space exactly, then perform the continuity projection
    # in curvature space.  Adding tan(residual) to tan(base) is not equivalent
    # to tan(base + residual) away from zero steering and can exceed the
    # registered angular residual.
    lower_curvature = (
        math.tan(base - cfg.continuity_residual_angle_rad)
        / cfg.wheelbase_m
    )
    upper_curvature = (
        math.tan(base + cfg.continuity_residual_angle_rad)
        / cfg.wheelbase_m
    )
    candidate_curvature = float(
        np.clip(
            previous_curvature,
            lower_curvature,
            upper_curvature,
        )
    )
    candidate = math.atan(cfg.wheelbase_m * candidate_curvature)
    if abs(candidate - base) > cfg.continuity_residual_angle_rad + 1.0e-12:
        raise RuntimeError("continuity candidate exceeded registered residual")
    return float(candidate)


def continuity_context_allowed(
    base_steering_rad,
    previous_steering_rad,
    *,
    v5_straight,
    fresh_straight_confirmed,
    parent_candidate_valid,
    recovery_cluster_active,
    obstacle_mode,
    config=None,
):
    """Admit continuity work only inside a confirmed low-curvature straight.

    The helper is intentionally cheaper than scan preparation or tail
    certification.  A false result means the inherited command is returned
    unchanged and no continuity evidence computation is needed.
    """

    cfg = config or ContinuousSafetyConfig()
    try:
        base = float(base_steering_rad)
        previous = float(previous_steering_rad)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(base) or not math.isfinite(previous):
        return False
    return bool(
        cfg.continuity_enabled
        and v5_straight
        and fresh_straight_confirmed
        and parent_candidate_valid
        and not recovery_cluster_active
        and not obstacle_mode
        and abs(base) <= cfg.continuity_straight_max_steering_rad
        and abs(previous) <= cfg.continuity_straight_max_steering_rad
    )


def _rollout_poses(steering_rad, tail_distance_m, config):
    step = config.rollout_step_m
    samples = np.arange(
        0.0,
        float(tail_distance_m) + 0.5 * step,
        step,
        dtype=float,
    )
    curvature = math.tan(float(steering_rad)) / config.wheelbase_m
    if abs(curvature) < 1.0e-9:
        x_m = samples
        y_m = np.zeros_like(samples)
        yaw_rad = np.zeros_like(samples)
    else:
        yaw_rad = curvature * samples
        x_m = np.sin(yaw_rad) / curvature
        y_m = (1.0 - np.cos(yaw_rad)) / curvature
    return x_m, y_m, yaw_rad


def _rectangle_clearance(points, x_m, y_m, yaw_rad, config):
    """Exact point-to-oriented-rectangle distance over every rollout pose."""

    cosine = np.cos(yaw_rad)[:, None]
    sine = np.sin(yaw_rad)[:, None]
    relative_x = points[None, :, 0] - x_m[:, None]
    relative_y = points[None, :, 1] - y_m[:, None]
    local_x = cosine * relative_x + sine * relative_y
    local_y = -sine * relative_x + cosine * relative_y
    outside_x = np.maximum(
        np.abs(local_x) - 0.5 * config.vehicle_length_m,
        0.0,
    )
    outside_y = np.maximum(
        np.abs(local_y) - 0.5 * config.vehicle_width_m,
        0.0,
    )
    return float(np.min(np.hypot(outside_x, outside_y)))


def certify_tail(
    prepared_scan,
    steering_rad,
    speed_mps,
    minimum_clearance_m,
    config=None,
):
    """Synchronously certify the complete delayed braking tail."""

    cfg = config or ContinuousSafetyConfig()
    if not isinstance(prepared_scan, PreparedScan):
        return ClearanceCertificate(False, 0.0, 0.0, "no_fresh_scan")
    values = (steering_rad, speed_mps, minimum_clearance_m)
    if any(not math.isfinite(float(value)) for value in values):
        return ClearanceCertificate(False, 0.0, 0.0, "nonfinite_input")
    if (
        prepared_scan.receipt_age_s < 0.0
        or prepared_scan.receipt_age_s > cfg.maximum_scan_age_s
    ):
        return ClearanceCertificate(False, 0.0, 0.0, "stale_scan")
    speed = max(float(speed_mps), 0.0)
    tail_distance = (
        speed * (cfg.control_delay_s + prepared_scan.receipt_age_s)
        + speed * speed / (2.0 * cfg.safe_deceleration_mps2)
        + cfg.stopping_margin_m
    )
    x_m, y_m, yaw_rad = _rollout_poses(
        steering_rad,
        tail_distance,
        cfg,
    )
    clearance = _rectangle_clearance(
        prepared_scan.points_vehicle_m,
        x_m,
        y_m,
        yaw_rad,
        cfg,
    )
    threshold = float(minimum_clearance_m)
    return ClearanceCertificate(
        valid=bool(clearance >= threshold),
        minimum_clearance_m=clearance,
        tail_distance_m=float(tail_distance),
        reason=(
            "certified"
            if clearance >= threshold
            else "clearance_below_gate"
        ),
    )


class RecoveryClusterCommitter:
    """One-way 1.4→1.2 commitment within each recovery cluster."""

    def __init__(self, config=None):
        self.config = config or ContinuousSafetyConfig()
        self.state = RECOVERY_NORMAL
        self.release_count = 0
        self.last_release_stamp_ns = None

    def reset(self):
        self.state = RECOVERY_NORMAL
        self.release_count = 0
        self.last_release_stamp_ns = None

    def update(
        self,
        recovery_active,
        parent_speed_mps,
        certificate_positive,
        scan_stamp_ns,
    ):
        parent_speed = float(parent_speed_mps)
        speed = (
            max(parent_speed, 0.0)
            if math.isfinite(parent_speed)
            else 0.0
        )
        stamp = int(scan_stamp_ns)
        if recovery_active:
            self.release_count = 0
            self.last_release_stamp_ns = None
            if self.state == RECOVERY_NORMAL:
                self.state = (
                    RECOVERY_COMMIT_1P4
                    if (
                        certificate_positive
                        and speed >= self.config.recovery_fallback_speed_mps
                    )
                    else RECOVERY_LATCH_1P2
                )
            elif (
                self.state == RECOVERY_COMMIT_1P4
                and (
                    not certificate_positive
                    or speed < self.config.recovery_fallback_speed_mps
                )
            ):
                self.state = RECOVERY_LATCH_1P2
            if self.state == RECOVERY_COMMIT_1P4:
                return RecoveryCommitDecision(
                    self.state,
                    self.config.recovery_speed_mps,
                    "committed_1p4",
                )
            return RecoveryCommitDecision(
                self.state,
                min(speed, self.config.recovery_fallback_speed_mps),
                "latched_1p2",
            )

        if self.state == RECOVERY_NORMAL:
            return RecoveryCommitDecision(self.state, speed, "normal")

        if not certificate_positive:
            self.release_count = 0
            if stamp > 0:
                self.last_release_stamp_ns = stamp
            if self.state == RECOVERY_COMMIT_1P4:
                self.state = RECOVERY_LATCH_1P2
        elif stamp > 0 and stamp != self.last_release_stamp_ns:
            self.release_count += 1
            self.last_release_stamp_ns = stamp
        held_speed = (
            self.config.recovery_speed_mps
            if self.state == RECOVERY_COMMIT_1P4
            else self.config.recovery_fallback_speed_mps
        )
        output = min(speed, held_speed)
        if self.release_count >= self.config.release_confirm_scans:
            self.reset()
            return RecoveryCommitDecision(
                self.state,
                speed,
                "release_confirmed",
            )
        return RecoveryCommitDecision(
            self.state,
            output,
            "release_pending",
        )


__all__ = (
    "ClearanceCertificate",
    "ContinuousSafetyConfig",
    "PreparedScan",
    "RECOVERY_COMMIT_1P4",
    "RECOVERY_LATCH_1P2",
    "RECOVERY_NORMAL",
    "RecoveryClusterCommitter",
    "RecoveryCommitDecision",
    "certify_tail",
    "continuity_context_allowed",
    "continuity_steering_candidate",
    "prepare_scan_points",
)
