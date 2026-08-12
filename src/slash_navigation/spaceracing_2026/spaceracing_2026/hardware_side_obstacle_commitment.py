"""Current-scan side-obstacle commitment for the hardware v9 adapter.

The frozen planner can alternate between gap edges when a close side object is
represented by a sparse MID-360 scan.  This module does not select a route.  It
recognizes high-priority near-body evidence and lower-priority symmetric
forward-sector evidence.  It supplies a stable steering request away from the
obstacle before the existing two-scan hardware steering stabilizer.  Sector
evidence may reduce sparse-gap oscillation, but can never immediately reverse
a still-latched near-body commitment.

All distances are expressed in the LaserScan frame.  Positive scan angles are
assumed to be vehicle-left by default; the ROS adapter exposes that convention
as an explicit, recorded parameter so a mounted sensor can be calibrated
without changing this core.
"""

from dataclasses import dataclass
import math
from typing import Hashable, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class SideObstacleCommitmentConfig:
    """Geometry and bounded hysteresis for one-sided obstacle commitment."""

    vehicle_length_m: float = 0.55
    vehicle_width_m: float = 0.293
    vehicle_height_m: float = 0.26
    wheelbase_m: float = 0.25
    laser_to_front_bumper_m: float = 0.18
    geometry_lateral_margin_m: float = 0.05
    design_speed_mps: float = 1.20
    response_time_budget_s: float = 0.30
    longitudinal_min_m: float = -0.10
    longitudinal_max_m: float = 0.80
    minimum_side_angle_rad: float = math.radians(12.0)
    maximum_side_angle_rad: float = math.radians(80.0)
    minimum_side_samples: int = 5
    robust_quantile: float = 0.10
    enter_body_clearance_m: float = 0.16
    release_body_clearance_m: float = 0.26
    dominance_margin_m: float = 0.10
    confirmation_scans: int = 2
    pending_neutral_grace_scans: int = 1
    release_scans: int = 5
    minimum_evasive_steering_rad: float = 0.14
    close_body_clearance_m: float = 0.08
    close_evasive_steering_rad: float = 0.18
    critical_body_clearance_m: float = 0.00
    critical_evasive_steering_rad: float = 0.22
    maximum_steering_rad: float = 0.22
    committed_target_step_rad: float = 0.025
    positive_scan_angle_is_vehicle_left: bool = True
    sector_commitment_enabled: bool = True
    sector_minimum_angle_rad: float = math.radians(10.0)
    sector_maximum_angle_rad: float = math.radians(85.0)
    sector_minimum_samples: int = 5
    sector_robust_quantile: float = 0.10
    sector_enter_range_m: float = 0.95
    sector_release_range_m: float = 1.15
    sector_range_dominance_m: float = 0.10
    sector_median_dominance_m: float = 0.15
    sector_minimum_steering_rad: float = 0.12
    sector_close_range_m: float = 0.85
    sector_close_steering_rad: float = 0.16
    geometry_preview_enabled: bool = True
    geometry_preview_lateral_influence_m: float = 0.30
    geometry_preview_minimum_angle_rad: float = math.radians(3.0)
    geometry_preview_maximum_angle_rad: float = math.radians(85.0)
    geometry_preview_local_window_rad: float = math.radians(5.0)
    geometry_preview_compact_support_enabled: bool = False
    geometry_preview_enter_range_m: float = 1.50
    geometry_preview_release_range_m: float = 1.70
    geometry_preview_range_dominance_m: float = 0.15
    geometry_preview_median_dominance_m: float = 0.20
    geometry_preview_minimum_steering_rad: float = 0.12
    geometry_preview_close_range_m: float = 1.25
    geometry_preview_close_steering_rad: float = 0.18
    geometry_preview_critical_range_m: float = 1.12
    geometry_preview_critical_steering_rad: float = 0.22

    @property
    def protected_half_width_m(self):
        """Vehicle half-width plus the immutable geometry safety margin."""

        return float(
            0.5 * self.vehicle_width_m + self.geometry_lateral_margin_m
        )

    @property
    def minimum_geometry_sector_enter_range_m(self):
        """Range needed to react and laterally clear one protected half-width.

        The derivation deliberately uses the smallest sector steering level,
        because that is the slowest authorized evasive arc.  The vehicle must
        first travel the circular-arc length needed to translate its centre
        by half the body width plus margin; LiDAR-to-bumper reach and the
        measured end-to-end response-time travel are then added.
        """

        radius_m = self.wheelbase_m / math.tan(
            self.geometry_preview_minimum_steering_rad
        )
        lateral_shift_m = self.protected_half_width_m
        cosine = 1.0 - lateral_shift_m / radius_m
        turn_angle_rad = math.acos(min(max(cosine, -1.0), 1.0))
        arc_length_m = radius_m * turn_angle_rad
        return float(
            self.laser_to_front_bumper_m
            + arc_length_m
            + self.design_speed_mps * self.response_time_budget_s
        )

    @property
    def geometry_preview_contract_reserve_m(self):
        """Configured forward-distance reserve above the derived minimum."""

        return float(
            self.geometry_preview_enter_range_m
            - self.minimum_geometry_sector_enter_range_m
        )

    def __post_init__(self):
        numeric = (
            self.vehicle_length_m,
            self.vehicle_width_m,
            self.vehicle_height_m,
            self.wheelbase_m,
            self.laser_to_front_bumper_m,
            self.geometry_lateral_margin_m,
            self.design_speed_mps,
            self.response_time_budget_s,
            self.longitudinal_min_m,
            self.longitudinal_max_m,
            self.minimum_side_angle_rad,
            self.maximum_side_angle_rad,
            self.robust_quantile,
            self.enter_body_clearance_m,
            self.release_body_clearance_m,
            self.dominance_margin_m,
            self.minimum_evasive_steering_rad,
            self.close_body_clearance_m,
            self.close_evasive_steering_rad,
            self.critical_body_clearance_m,
            self.critical_evasive_steering_rad,
            self.maximum_steering_rad,
            self.committed_target_step_rad,
            self.sector_minimum_angle_rad,
            self.sector_maximum_angle_rad,
            self.sector_robust_quantile,
            self.sector_enter_range_m,
            self.sector_release_range_m,
            self.sector_range_dominance_m,
            self.sector_median_dominance_m,
            self.sector_minimum_steering_rad,
            self.sector_close_range_m,
            self.sector_close_steering_rad,
            self.geometry_preview_minimum_angle_rad,
            self.geometry_preview_maximum_angle_rad,
            self.geometry_preview_local_window_rad,
            self.geometry_preview_lateral_influence_m,
            self.geometry_preview_enter_range_m,
            self.geometry_preview_release_range_m,
            self.geometry_preview_range_dominance_m,
            self.geometry_preview_median_dominance_m,
            self.geometry_preview_minimum_steering_rad,
            self.geometry_preview_close_range_m,
            self.geometry_preview_close_steering_rad,
            self.geometry_preview_critical_range_m,
            self.geometry_preview_critical_steering_rad,
        )
        if any(not math.isfinite(float(value)) for value in numeric):
            raise ValueError("side-obstacle configuration must be finite")
        if (
            self.vehicle_length_m <= 0.0
            or self.vehicle_width_m <= 0.0
            or self.vehicle_height_m <= 0.0
            or self.wheelbase_m <= 0.0
        ):
            raise ValueError("vehicle dimensions and wheelbase must be positive")
        if self.vehicle_length_m < self.wheelbase_m:
            raise ValueError("vehicle length cannot be shorter than wheelbase")
        if not 0.0 < self.laser_to_front_bumper_m < self.vehicle_length_m:
            raise ValueError("LiDAR-to-front distance must lie inside the body")
        if self.geometry_lateral_margin_m < 0.0:
            raise ValueError("geometry lateral margin cannot be negative")
        if self.design_speed_mps <= 0.0 or self.response_time_budget_s <= 0.0:
            raise ValueError("design speed and response-time budget must be positive")
        if not self.longitudinal_min_m < self.longitudinal_max_m:
            raise ValueError("longitudinal side window must be ordered")
        if not (
            0.0 < self.minimum_side_angle_rad
            < self.maximum_side_angle_rad
            < math.pi
        ):
            raise ValueError("side angles must be positive and ordered")
        if (
            isinstance(self.minimum_side_samples, bool)
            or self.minimum_side_samples < 3
        ):
            raise ValueError("minimum_side_samples must be at least three")
        if not 0.0 <= self.robust_quantile <= 0.5:
            raise ValueError("robust_quantile must lie in [0, 0.5]")
        if not (
            self.enter_body_clearance_m
            < self.release_body_clearance_m
        ):
            raise ValueError("release clearance must exceed enter clearance")
        if self.dominance_margin_m <= 0.0:
            raise ValueError("dominance_margin_m must be positive")
        if self.confirmation_scans != 2:
            raise ValueError("side commitment requires exactly two scans")
        if (
            isinstance(self.pending_neutral_grace_scans, bool)
            or self.pending_neutral_grace_scans not in (0, 1)
        ):
            raise ValueError(
                "pending_neutral_grace_scans must be zero or one"
            )
        if self.release_scans < 2:
            raise ValueError("release_scans must be at least two")
        steering_levels = (
            self.minimum_evasive_steering_rad,
            self.close_evasive_steering_rad,
            self.critical_evasive_steering_rad,
            self.maximum_steering_rad,
        )
        if not (
            0.0 < steering_levels[0]
            <= steering_levels[1]
            <= steering_levels[2]
            <= steering_levels[3]
        ):
            raise ValueError("evasive steering levels must be ordered")
        if not (
            self.critical_body_clearance_m
            < self.close_body_clearance_m
            < self.enter_body_clearance_m
        ):
            raise ValueError("clearance severity thresholds must be ordered")
        if not 0.0 < self.committed_target_step_rad < 0.06:
            raise ValueError(
                "committed_target_step_rad must stay below the material "
                "innovation threshold"
            )
        if not (
            0.0 < self.sector_minimum_angle_rad
            < self.sector_maximum_angle_rad
            < 0.5 * math.pi
        ):
            raise ValueError("sector angles must be positive and forward")
        if (
            isinstance(self.sector_minimum_samples, bool)
            or self.sector_minimum_samples < 5
        ):
            raise ValueError("sector_minimum_samples must be at least five")
        if not 0.0 <= self.sector_robust_quantile <= 0.5:
            raise ValueError("sector_robust_quantile must lie in [0, 0.5]")
        if not (
            0.0 < self.sector_close_range_m
            < self.sector_enter_range_m
            < self.sector_release_range_m
        ):
            raise ValueError("sector range thresholds must be ordered")
        if not (
            0.0 < self.sector_minimum_steering_rad
            <= self.sector_close_steering_rad
            <= self.maximum_steering_rad
        ):
            raise ValueError("sector steering levels must be ordered")
        if not (
            0.0 < self.geometry_preview_minimum_angle_rad
            < self.geometry_preview_maximum_angle_rad
            < 0.5 * math.pi
        ):
            raise ValueError("geometry-preview angles must be forward and ordered")
        if not (
            0.0 < self.geometry_preview_local_window_rad < 0.5 * math.pi
        ):
            raise ValueError("geometry-preview local window must be bounded")
        if (
            self.geometry_preview_lateral_influence_m
            + 1.0e-9
            < self.protected_half_width_m
        ):
            raise ValueError(
                "geometry-preview influence must cover the protected body corridor"
            )
        if not (
            0.0 < self.geometry_preview_critical_range_m
            < self.geometry_preview_close_range_m
            < self.geometry_preview_enter_range_m
            < self.geometry_preview_release_range_m
        ):
            raise ValueError("geometry-preview ranges must be ordered")
        if not (
            0.0 < self.geometry_preview_minimum_steering_rad
            <= self.geometry_preview_close_steering_rad
            <= self.geometry_preview_critical_steering_rad
            <= self.maximum_steering_rad
        ):
            raise ValueError("geometry-preview steering levels must be ordered")
        if (
            self.geometry_preview_enter_range_m + 1.0e-9
            < self.minimum_geometry_sector_enter_range_m
        ):
            raise ValueError(
                "geometry-preview enter range is shorter than its contract"
            )
        if (
            self.sector_range_dominance_m <= 0.0
            or self.sector_median_dominance_m
            < self.sector_range_dominance_m
        ):
            raise ValueError("sector dominance thresholds must be ordered")
        if (
            self.geometry_preview_range_dominance_m <= 0.0
            or self.geometry_preview_median_dominance_m
            < self.geometry_preview_range_dominance_m
        ):
            raise ValueError(
                "geometry-preview dominance thresholds must be ordered"
            )


@dataclass(frozen=True)
class SideObstacleObservation:
    """Robust current-frame side geometry."""

    input_valid: bool
    left_body_clearance_m: float
    right_body_clearance_m: float
    left_sample_count: int
    right_sample_count: int
    avoid_direction: int
    requested_evasive_magnitude_rad: float
    reason: str
    evidence_priority: int = 0
    left_sector_range_m: float = math.inf
    right_sector_range_m: float = math.inf
    left_sector_median_m: float = math.inf
    right_sector_median_m: float = math.inf
    left_sector_sample_count: int = 0
    right_sector_sample_count: int = 0
    left_sector_stable_range_m: float = math.inf
    right_sector_stable_range_m: float = math.inf


@dataclass(frozen=True)
class SideObstacleCommitmentDecision:
    """One shaped steering request and the evidence state behind it."""

    steering_angle_rad: float
    requested_steering_rad: float
    active: bool
    input_valid: bool
    evidence_id: Optional[Hashable]
    evidence_is_new: bool
    enforced_direction: int
    committed_direction: int
    pending_direction: int
    confirmation_count: int
    release_count: int
    target_magnitude_rad: float
    reason: str
    observation: SideObstacleObservation
    evidence_priority: int = 0
    committed_priority: int = 0
    pending_priority: int = 0
    pending_neutral_count: int = 0


def _invalid_observation(reason):
    return SideObstacleObservation(
        input_valid=False,
        left_body_clearance_m=math.inf,
        right_body_clearance_m=math.inf,
        left_sample_count=0,
        right_sample_count=0,
        avoid_direction=0,
        requested_evasive_magnitude_rad=0.0,
        reason=str(reason),
        evidence_priority=0,
    )


def _robust_clearance(values, quantile):
    if values.size == 0:
        return math.inf
    try:
        return float(np.quantile(values, float(quantile)))
    except (TypeError, ValueError, FloatingPointError):
        return math.inf


def _minimum_local_window_range(
    values,
    side_mask,
    angle_increment,
    window_rad,
    minimum_samples,
    quantile,
):
    """Nearest robust statistic in any bounded local angular window.

    A whole 10--85 degree sector quantile can hide a real, narrow obstacle
    among hundreds of farther wall returns.  Sliding a five-degree window
    keeps the evidence local while still requiring several finite beams; a
    single-bin return cannot authorize steering.
    """

    mask = np.asarray(side_mask, dtype=bool)
    if not np.any(mask):
        return math.inf
    width_bins = max(
        int(minimum_samples),
        int(math.ceil(float(window_rad) / float(angle_increment))) + 1,
    )
    masked_values = np.where(
        mask,
        np.asarray(values, dtype=np.float64),
        np.nan,
    )
    if masked_values.size < width_bins:
        finite_values = masked_values[np.isfinite(masked_values)]
        return (
            _robust_clearance(finite_values, quantile)
            if finite_values.size >= int(minimum_samples)
            else math.inf
        )
    windows = np.lib.stride_tricks.sliding_window_view(
        masked_values,
        width_bins,
    )
    eligible = np.count_nonzero(np.isfinite(windows), axis=1) >= int(
        minimum_samples
    )
    if not np.any(eligible):
        return math.inf
    estimates = np.nanquantile(
        windows[eligible],
        float(quantile),
        axis=1,
    )
    finite_estimates = estimates[np.isfinite(estimates)]
    return (
        float(np.min(finite_estimates))
        if finite_estimates.size
        else math.inf
    )


def _minimum_compact_support_range(
    values,
    corridor_mask,
    angle_increment,
    window_rad,
    minimum_samples,
    quantile,
    maximum_forward_m,
):
    """Return q10 forward range only for one compact current-frame cluster.

    A widened corridor can contain a nearby one-metre-track wall when the car
    is off-centre.  Its support spans tens of degrees, unlike the isolated
    obstacle evidence this preview is authorized to use.  Bounding the full
    support span by the existing local-window width rejects that wall in O(n)
    time without introducing scan history or a second fitted model.
    """

    forward = np.asarray(values, dtype=np.float64)
    mask = np.asarray(corridor_mask, dtype=bool)
    if forward.shape != mask.shape:
        return math.inf, False
    bounded = (
        mask
        & np.isfinite(forward)
        & (forward >= 0.0)
        & (forward <= float(maximum_forward_m))
    )
    indices = np.flatnonzero(bounded)
    if indices.size < int(minimum_samples):
        return math.inf, False
    width_bins = max(
        int(minimum_samples),
        int(math.ceil(float(window_rad) / float(angle_increment))) + 1,
    )
    support_span_bins = int(indices[-1] - indices[0] + 1)
    if support_span_bins > width_bins:
        return math.inf, True
    estimate = _robust_clearance(forward[indices], quantile)
    return (
        (float(estimate), False)
        if math.isfinite(estimate)
        else (math.inf, False)
    )


def observe_side_obstacles(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    config: Optional[SideObstacleCommitmentConfig] = None,
):
    """Return robust left/right body clearances from one LaserScan."""

    cfg = config or SideObstacleCommitmentConfig()
    try:
        scan = np.asarray(ranges, dtype=np.float64).reshape(-1)
        lower_angle = float(angle_min)
        increment = float(angle_increment)
        lower_range = max(float(range_min), 0.0)
        upper_range = float(range_max)
    except (TypeError, ValueError, OverflowError):
        return _invalid_observation("scan_metadata_invalid")
    if (
        scan.size == 0
        or not math.isfinite(lower_angle)
        or not math.isfinite(increment)
        or increment <= 0.0
        or not math.isfinite(lower_range)
        or not math.isfinite(upper_range)
        or upper_range <= lower_range
    ):
        return _invalid_observation("scan_metadata_invalid")

    angles = lower_angle + np.arange(scan.size, dtype=np.float64) * increment
    finite = (
        np.isfinite(scan)
        & (scan >= max(lower_range, 0.05))
        & (scan <= upper_range)
    )
    finite_scan = np.where(finite, scan, 0.0)
    x = finite_scan * np.cos(angles)
    y = finite_scan * np.sin(angles)
    abs_angles = np.abs(angles)
    in_window = (
        finite
        & (x >= cfg.longitudinal_min_m)
        & (x <= cfg.longitudinal_max_m)
        & (abs_angles >= cfg.minimum_side_angle_rad)
        & (abs_angles <= cfg.maximum_side_angle_rad)
    )
    positive = in_window & (angles > 0.0)
    negative = in_window & (angles < 0.0)
    if cfg.positive_scan_angle_is_vehicle_left:
        left_mask, right_mask = positive, negative
    else:
        left_mask, right_mask = negative, positive

    half_width = 0.5 * cfg.vehicle_width_m
    left_values = np.abs(y[left_mask]) - half_width
    right_values = np.abs(y[right_mask]) - half_width
    left_count = int(left_values.size)
    right_count = int(right_values.size)
    left_clearance = (
        _robust_clearance(left_values, cfg.robust_quantile)
        if left_count >= cfg.minimum_side_samples
        else math.inf
    )
    right_clearance = (
        _robust_clearance(right_values, cfg.robust_quantile)
        if right_count >= cfg.minimum_side_samples
        else math.inf
    )

    sector_angular_window = (
        (abs_angles >= cfg.sector_minimum_angle_rad)
        & (abs_angles <= cfg.sector_maximum_angle_rad)
    )
    sector_positive = finite & sector_angular_window & (angles > 0.0)
    sector_negative = finite & sector_angular_window & (angles < 0.0)
    if cfg.positive_scan_angle_is_vehicle_left:
        left_sector_mask, right_sector_mask = (
            sector_positive,
            sector_negative,
        )
    else:
        left_sector_mask, right_sector_mask = (
            sector_negative,
            sector_positive,
        )
    left_sector_values = scan[left_sector_mask]
    right_sector_values = scan[right_sector_mask]
    left_sector_count = int(left_sector_values.size)
    right_sector_count = int(right_sector_values.size)
    left_sector_range = (
        _robust_clearance(
            left_sector_values,
            cfg.sector_robust_quantile,
        )
        if left_sector_count >= cfg.sector_minimum_samples
        else math.inf
    )
    right_sector_range = (
        _robust_clearance(
            right_sector_values,
            cfg.sector_robust_quantile,
        )
        if right_sector_count >= cfg.sector_minimum_samples
        else math.inf
    )
    left_sector_median = (
        _robust_clearance(left_sector_values, 0.50)
        if left_sector_count >= cfg.sector_minimum_samples
        else math.inf
    )
    right_sector_median = (
        _robust_clearance(right_sector_values, 0.50)
        if right_sector_count >= cfg.sector_minimum_samples
        else math.inf
    )
    preview_influence_half_width = (
        cfg.geometry_preview_lateral_influence_m
    )
    preview_angular_window = (
        finite
        & (abs_angles >= cfg.geometry_preview_minimum_angle_rad)
        & (abs_angles <= cfg.geometry_preview_maximum_angle_rad)
    )
    preview_positive = preview_angular_window & (angles > 0.0)
    preview_negative = preview_angular_window & (angles < 0.0)
    if cfg.positive_scan_angle_is_vehicle_left:
        left_preview_mask, right_preview_mask = (
            preview_positive,
            preview_negative,
        )
    else:
        left_preview_mask, right_preview_mask = (
            preview_negative,
            preview_positive,
        )
    left_sector_corridor_mask = left_preview_mask & (
        np.abs(y) <= preview_influence_half_width
    )
    right_sector_corridor_mask = right_preview_mask & (
        np.abs(y) <= preview_influence_half_width
    )
    # The geometry contract is derived in forward travel, so preview evidence
    # is measured on LaserScan-frame x rather than raw slant range.  The
    # influence corridor is still applied to the original return.  This wider
    # route-influence band is deliberately distinct from the protected body
    # half-width used by the geometry response-distance contract.
    left_support_rejected = False
    right_support_rejected = False
    if cfg.geometry_preview_compact_support_enabled:
        left_sector_stable_range, left_support_rejected = (
            _minimum_compact_support_range(
                x,
                left_sector_corridor_mask,
                increment,
                cfg.geometry_preview_local_window_rad,
                cfg.sector_minimum_samples,
                cfg.sector_robust_quantile,
                cfg.geometry_preview_release_range_m,
            )
        )
        right_sector_stable_range, right_support_rejected = (
            _minimum_compact_support_range(
                x,
                right_sector_corridor_mask,
                increment,
                cfg.geometry_preview_local_window_rad,
                cfg.sector_minimum_samples,
                cfg.sector_robust_quantile,
                cfg.geometry_preview_release_range_m,
            )
        )
    else:
        left_sector_stable_range = _minimum_local_window_range(
            x,
            left_sector_corridor_mask,
            increment,
            cfg.geometry_preview_local_window_rad,
            cfg.sector_minimum_samples,
            cfg.sector_robust_quantile,
        )
        right_sector_stable_range = _minimum_local_window_range(
            x,
            right_sector_corridor_mask,
            increment,
            cfg.geometry_preview_local_window_rad,
            cfg.sector_minimum_samples,
            cfg.sector_robust_quantile,
        )

    avoid_direction = 0
    evidence_priority = 0
    near_clearance = math.inf
    reason = "no_one_sided_near_obstacle"
    right_dominant = bool(
        right_clearance <= cfg.enter_body_clearance_m
        and left_clearance - right_clearance >= cfg.dominance_margin_m
    )
    left_dominant = bool(
        left_clearance <= cfg.enter_body_clearance_m
        and right_clearance - left_clearance >= cfg.dominance_margin_m
    )
    if right_dominant and not left_dominant:
        avoid_direction = 1
        evidence_priority = 2
        near_clearance = right_clearance
        reason = "right_obstacle_request_left"
    elif left_dominant and not right_dominant:
        avoid_direction = -1
        evidence_priority = 2
        near_clearance = left_clearance
        reason = "left_obstacle_request_right"
    elif (
        left_clearance <= cfg.enter_body_clearance_m
        and right_clearance <= cfg.enter_body_clearance_m
    ):
        reason = "bilateral_obstacle_ambiguous"

    magnitude = 0.0
    if avoid_direction:
        magnitude = cfg.minimum_evasive_steering_rad
        if near_clearance <= cfg.close_body_clearance_m:
            magnitude = cfg.close_evasive_steering_rad
        if near_clearance <= cfg.critical_body_clearance_m:
            magnitude = cfg.critical_evasive_steering_rad
        magnitude = min(magnitude, cfg.maximum_steering_rad)
    elif reason == "no_one_sided_near_obstacle":
        # Preserve the legacy far-sector rule and its bilateral-evidence
        # contract for historical replay.  The formal 1 m-track hardware runner
        # disables this layer because a small lateral offset between continuous
        # walls can otherwise look like a one-sided obstacle.
        if (
            left_sector_count >= cfg.sector_minimum_samples
            and right_sector_count >= cfg.sector_minimum_samples
        ):
            right_sector_dominant = bool(
                cfg.sector_commitment_enabled
                and right_sector_range <= cfg.sector_enter_range_m
                and (
                    left_sector_range - right_sector_range
                    >= cfg.sector_range_dominance_m
                    or left_sector_median - right_sector_median
                    >= cfg.sector_median_dominance_m
                )
            )
            left_sector_dominant = bool(
                cfg.sector_commitment_enabled
                and left_sector_range <= cfg.sector_enter_range_m
                and (
                    right_sector_range - left_sector_range
                    >= cfg.sector_range_dominance_m
                    or right_sector_median - left_sector_median
                    >= cfg.sector_median_dominance_m
                )
            )
            if right_sector_dominant and not left_sector_dominant:
                avoid_direction = 1
                evidence_priority = 1
                near_clearance = right_sector_range
                reason = "right_sector_request_left"
            elif left_sector_dominant and not right_sector_dominant:
                avoid_direction = -1
                evidence_priority = 1
                near_clearance = left_sector_range
                reason = "left_sector_request_right"
            if avoid_direction:
                magnitude = cfg.sector_minimum_steering_rad
                if near_clearance <= cfg.sector_close_range_m:
                    magnitude = cfg.sector_close_steering_rad
                magnitude = min(magnitude, cfg.maximum_steering_rad)

        # Geometry preview is intentionally independent of the legacy
        # bilateral count gate.  Five coherent current-frame beams inside the
        # protected swept corridor are sufficient to recognize an isolated
        # obstacle in otherwise open space; a single sparse return is not.
        if not avoid_direction and cfg.geometry_preview_enabled:
            right_preview_dominant = bool(
                right_sector_stable_range
                <= cfg.geometry_preview_enter_range_m
                and (
                    not math.isfinite(left_sector_stable_range)
                    or left_sector_stable_range
                    - right_sector_stable_range
                    >= cfg.geometry_preview_range_dominance_m
                    or (
                        left_sector_stable_range
                        - right_sector_stable_range
                        >= 0.5 * cfg.geometry_preview_range_dominance_m
                        and left_sector_median - right_sector_median
                        >= cfg.geometry_preview_median_dominance_m
                    )
                )
            )
            left_preview_dominant = bool(
                left_sector_stable_range
                <= cfg.geometry_preview_enter_range_m
                and (
                    not math.isfinite(right_sector_stable_range)
                    or right_sector_stable_range
                    - left_sector_stable_range
                    >= cfg.geometry_preview_range_dominance_m
                    or (
                        right_sector_stable_range
                        - left_sector_stable_range
                        >= 0.5 * cfg.geometry_preview_range_dominance_m
                        and right_sector_median - left_sector_median
                        >= cfg.geometry_preview_median_dominance_m
                    )
                )
            )
            if right_preview_dominant and not left_preview_dominant:
                avoid_direction = 1
                evidence_priority = 1
                near_clearance = right_sector_stable_range
                reason = "right_geometry_preview_request_left"
            elif left_preview_dominant and not right_preview_dominant:
                avoid_direction = -1
                evidence_priority = 1
                near_clearance = left_sector_stable_range
                reason = "left_geometry_preview_request_right"
            if avoid_direction:
                magnitude = cfg.geometry_preview_minimum_steering_rad
                if near_clearance <= cfg.geometry_preview_close_range_m:
                    magnitude = cfg.geometry_preview_close_steering_rad
                if near_clearance <= cfg.geometry_preview_critical_range_m:
                    magnitude = cfg.geometry_preview_critical_steering_rad
                magnitude = min(magnitude, cfg.maximum_steering_rad)
            elif left_support_rejected or right_support_rejected:
                reason = "noncompact_preview_support_rejected"
    return SideObstacleObservation(
        input_valid=True,
        left_body_clearance_m=float(left_clearance),
        right_body_clearance_m=float(right_clearance),
        left_sample_count=left_count,
        right_sample_count=right_count,
        avoid_direction=int(avoid_direction),
        requested_evasive_magnitude_rad=float(magnitude),
        reason=reason,
        evidence_priority=int(evidence_priority),
        left_sector_range_m=float(left_sector_range),
        right_sector_range_m=float(right_sector_range),
        left_sector_median_m=float(left_sector_median),
        right_sector_median_m=float(right_sector_median),
        left_sector_sample_count=left_sector_count,
        right_sector_sample_count=right_sector_count,
        left_sector_stable_range_m=float(left_sector_stable_range),
        right_sector_stable_range_m=float(right_sector_stable_range),
    )


def _same_evidence(left, right):
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _clamp(value, lower, upper):
    return min(max(value, lower), upper)


class SideObstacleCommitter:
    """Hold a stable away-from-obstacle target across sparse scan changes."""

    def __init__(self, config=None):
        self.config = config or SideObstacleCommitmentConfig()
        self._committed_direction = 0
        self._pending_direction = 0
        self._committed_priority = 0
        self._pending_priority = 0
        self._confirmation_count = 0
        self._pending_neutral_count = 0
        self._release_count = 0
        self._target_magnitude_rad = 0.0
        self._pending_target_magnitude_rad = 0.0
        self._last_evidence_id = None
        self._has_last_evidence = False
        self._last_decision = None

    @property
    def committed_direction(self):
        return self._committed_direction

    def reset(self):
        self._committed_direction = 0
        self._pending_direction = 0
        self._committed_priority = 0
        self._pending_priority = 0
        self._confirmation_count = 0
        self._pending_neutral_count = 0
        self._release_count = 0
        self._target_magnitude_rad = 0.0
        self._pending_target_magnitude_rad = 0.0
        self._last_evidence_id = None
        self._has_last_evidence = False
        self._last_decision = None

    def _clear_pending(self):
        self._pending_direction = 0
        self._pending_priority = 0
        self._confirmation_count = 0
        self._pending_neutral_count = 0
        self._pending_target_magnitude_rad = 0.0

    def _bounded_request(self, requested):
        return _clamp(
            requested,
            -self.config.maximum_steering_rad,
            self.config.maximum_steering_rad,
        )

    def _desired_magnitude(self, requested, direction, minimum):
        requested_away = (
            abs(requested)
            if requested * float(direction) > 0.0
            else 0.0
        )
        return min(
            max(float(minimum), requested_away),
            self.config.maximum_steering_rad,
        )

    def _current_commit_still_supported(self, observation):
        if self._committed_direction == 0:
            return False
        if self._committed_priority >= 2:
            if self._committed_direction > 0:
                near = observation.right_body_clearance_m
                opposite = observation.left_body_clearance_m
            else:
                near = observation.left_body_clearance_m
                opposite = observation.right_body_clearance_m
            return bool(
                near <= self.config.release_body_clearance_m
                and opposite - near
                >= 0.5 * self.config.dominance_margin_m
            )
        if self._committed_direction > 0:
            near = observation.right_sector_range_m
            opposite = observation.left_sector_range_m
            preview_near = observation.right_sector_stable_range_m
            preview_opposite = observation.left_sector_stable_range_m
            near_median = observation.right_sector_median_m
            opposite_median = observation.left_sector_median_m
        else:
            near = observation.left_sector_range_m
            opposite = observation.right_sector_range_m
            preview_near = observation.left_sector_stable_range_m
            preview_opposite = observation.right_sector_stable_range_m
            near_median = observation.left_sector_median_m
            opposite_median = observation.right_sector_median_m
        legacy_supported = bool(
            all(
                math.isfinite(value)
                for value in (
                    near,
                    opposite,
                    near_median,
                    opposite_median,
                )
            )
            and near <= self.config.sector_release_range_m
            and (
                opposite - near
                >= 0.5 * self.config.sector_range_dominance_m
                or opposite_median - near_median
                >= 0.5 * self.config.sector_median_dominance_m
            )
        )
        preview_supported = bool(
            self.config.geometry_preview_enabled
            and math.isfinite(preview_near)
            and preview_near <= self.config.geometry_preview_release_range_m
            and (
                preview_opposite - preview_near
                >= 0.5 * self.config.geometry_preview_range_dominance_m
                or opposite_median - near_median
                >= 0.5 * self.config.geometry_preview_median_dominance_m
            )
        )
        return bool(legacy_supported or preview_supported)

    def _begin_pending(self, direction, priority, bounded, observation):
        self._pending_direction = int(direction)
        self._pending_priority = int(priority)
        self._confirmation_count = 1
        self._pending_neutral_count = 0
        self._pending_target_magnitude_rad = self._desired_magnitude(
            bounded,
            direction,
            observation.requested_evasive_magnitude_rad,
        )

    def _confirm_pending(self, priority, bounded, observation):
        self._confirmation_count += 1
        self._pending_neutral_count = 0
        self._pending_priority = max(
            self._pending_priority,
            int(priority),
        )
        desired = self._desired_magnitude(
            bounded,
            self._pending_direction,
            observation.requested_evasive_magnitude_rad,
        )
        self._pending_target_magnitude_rad = max(
            self._pending_target_magnitude_rad,
            desired,
        )
        if self._confirmation_count < self.config.confirmation_scans:
            return False
        self._committed_direction = self._pending_direction
        self._committed_priority = self._pending_priority
        self._target_magnitude_rad = self._pending_target_magnitude_rad
        self._clear_pending()
        return True

    def _advance_release(self):
        self._clear_pending()
        self._release_count += 1
        if self._release_count < self.config.release_scans:
            return False
        self._committed_direction = 0
        self._committed_priority = 0
        self._target_magnitude_rad = 0.0
        self._release_count = 0
        return True

    def update(self, observation, requested_steering_rad, evidence_id):
        """Shape one request; only distinct current scans mutate commitment."""

        try:
            requested = float(requested_steering_rad)
        except (TypeError, ValueError, OverflowError):
            requested = math.nan
        try:
            protocol_direction = int(observation.avoid_direction)
            protocol_priority = int(observation.evidence_priority)
            protocol_magnitude = float(
                observation.requested_evasive_magnitude_rad
            )
            protocol_valid = bool(
                (
                    protocol_direction == 0
                    and protocol_priority == 0
                    and math.isfinite(protocol_magnitude)
                    and protocol_magnitude == 0.0
                )
                or (
                    protocol_direction in (-1, 1)
                    and protocol_priority in (1, 2)
                    and math.isfinite(protocol_magnitude)
                    and 0.0 < protocol_magnitude
                    <= self.config.maximum_steering_rad
                )
            )
        except (AttributeError, TypeError, ValueError, OverflowError):
            protocol_valid = False
        if (
            not math.isfinite(requested)
            or not observation.input_valid
            or not protocol_valid
        ):
            self.reset()
            safe_request = 0.0 if not math.isfinite(requested) else self._bounded_request(requested)
            decision = SideObstacleCommitmentDecision(
                steering_angle_rad=safe_request,
                requested_steering_rad=(requested if math.isfinite(requested) else 0.0),
                active=False,
                input_valid=False,
                evidence_id=evidence_id,
                evidence_is_new=False,
                enforced_direction=0,
                committed_direction=0,
                pending_direction=0,
                confirmation_count=0,
                release_count=0,
                target_magnitude_rad=0.0,
                reason=(
                    "non_finite_steering_request"
                    if not math.isfinite(requested)
                    else (
                        observation.reason
                        if not observation.input_valid
                        else "side_observation_protocol_invalid"
                    )
                ),
                observation=observation,
                evidence_priority=0,
                committed_priority=0,
                pending_priority=0,
                pending_neutral_count=0,
            )
            self._last_decision = decision
            return decision

        bounded = self._bounded_request(requested)
        evidence_is_new = bool(
            not self._has_last_evidence
            or not _same_evidence(evidence_id, self._last_evidence_id)
        )
        if not evidence_is_new and self._last_decision is not None:
            previous = self._last_decision
            return SideObstacleCommitmentDecision(
                steering_angle_rad=previous.steering_angle_rad,
                requested_steering_rad=bounded,
                active=previous.active,
                input_valid=True,
                evidence_id=evidence_id,
                evidence_is_new=False,
                enforced_direction=previous.enforced_direction,
                committed_direction=previous.committed_direction,
                pending_direction=previous.pending_direction,
                confirmation_count=previous.confirmation_count,
                release_count=previous.release_count,
                target_magnitude_rad=previous.target_magnitude_rad,
                reason="repeated_scan_target_held",
                observation=previous.observation,
                evidence_priority=int(previous.evidence_priority),
                committed_priority=int(self._committed_priority),
                pending_priority=int(self._pending_priority),
                pending_neutral_count=int(self._pending_neutral_count),
            )
        self._last_evidence_id = evidence_id
        self._has_last_evidence = True

        observed_direction = int(observation.avoid_direction)
        observed_priority = int(observation.evidence_priority)
        if (
            observed_direction not in (-1, 0, 1)
            or (
                observed_direction != 0
                and observed_priority not in (1, 2)
            )
        ):
            observed_direction = 0
            observed_priority = 0
        if observed_direction == 0:
            observed_priority = 0
        supported = self._current_commit_still_supported(observation)
        reason = observation.reason
        enforced_direction = 0

        if self._committed_direction == 0:
            self._release_count = 0
            if observed_direction == 0:
                neutral_dropout = bool(
                    self._pending_direction
                    and observation.reason
                    == "no_one_sided_near_obstacle"
                    and self._pending_neutral_count
                    < self.config.pending_neutral_grace_scans
                )
                if neutral_dropout:
                    self._pending_neutral_count += 1
                    reason = "pending_side_obstacle_dropout_grace"
                else:
                    expired = bool(
                        self._pending_direction
                        and observation.reason
                        == "no_one_sided_near_obstacle"
                    )
                    self._clear_pending()
                    if expired:
                        reason = "pending_side_obstacle_dropout_expired"
            elif (
                self._pending_direction != observed_direction
                or self._pending_priority != observed_priority
            ):
                replaced_by_opposite = bool(
                    self._pending_direction == -observed_direction
                )
                self._begin_pending(
                    observed_direction,
                    observed_priority,
                    bounded,
                    observation,
                )
                reason = (
                    "pending_side_obstacle_replaced_by_opposite"
                    if replaced_by_opposite
                    else "waiting_for_second_side_obstacle_scan"
                )
            else:
                if self._confirm_pending(
                    observed_priority,
                    bounded,
                    observation,
                ):
                    reason = "side_obstacle_direction_committed"
            if self._committed_direction:
                enforced_direction = self._committed_direction
            # The first one-sided observation is diagnostic only.  It must be
            # repeated by a distinct scan before this layer changes the
            # planner request; this avoids turning sparse single-bin evidence
            # into a needless steering/speed transient.
        else:
            if observed_direction == self._committed_direction:
                self._release_count = 0
                self._clear_pending()
                self._committed_priority = max(
                    self._committed_priority,
                    observed_priority,
                )
                enforced_direction = self._committed_direction
                desired = self._desired_magnitude(
                    bounded,
                    self._committed_direction,
                    observation.requested_evasive_magnitude_rad,
                )
                step = self.config.committed_target_step_rad
                self._target_magnitude_rad += _clamp(
                    desired - self._target_magnitude_rad,
                    -step,
                    step,
                )
                reason = "committed_side_obstacle_target"
            elif observed_direction == -self._committed_direction:
                if observed_priority < self._committed_priority:
                    released = self._advance_release()
                    if released:
                        reason = "side_obstacle_commitment_released"
                    else:
                        enforced_direction = self._committed_direction
                        reason = "lower_priority_opposite_suppressed"
                else:
                    self._release_count = 0
                    if (
                        self._pending_direction != observed_direction
                        or self._pending_priority != observed_priority
                    ):
                        self._begin_pending(
                            observed_direction,
                            observed_priority,
                            bounded,
                            observation,
                        )
                        # Stop carrying the old direction toward a newly
                        # observed equal- or higher-priority obstacle.  The
                        # inherited stabilizer blocks speed until scan two.
                        enforced_direction = self._pending_direction
                        reason = "waiting_for_opposite_side_confirmation"
                    elif self._confirm_pending(
                        observed_priority,
                        bounded,
                        observation,
                    ):
                        enforced_direction = self._committed_direction
                        reason = "opposite_side_obstacle_committed"
                    else:
                        enforced_direction = self._pending_direction
            elif supported:
                self._release_count = 0
                self._clear_pending()
                enforced_direction = self._committed_direction
                minimum = (
                    self.config.minimum_evasive_steering_rad
                    if self._committed_priority >= 2
                    else min(
                        self.config.sector_minimum_steering_rad,
                        self.config.geometry_preview_minimum_steering_rad,
                    )
                )
                desired = self._desired_magnitude(
                    bounded,
                    self._committed_direction,
                    minimum,
                )
                step = self.config.committed_target_step_rad
                self._target_magnitude_rad += _clamp(
                    desired - self._target_magnitude_rad,
                    -step,
                    step,
                )
                reason = "committed_side_obstacle_target"
            else:
                if self._advance_release():
                    reason = "side_obstacle_commitment_released"
                else:
                    enforced_direction = self._committed_direction
                    reason = "side_obstacle_release_hysteresis"

        active = bool(enforced_direction != 0)
        if active:
            if (
                self._pending_direction
                and enforced_direction == self._pending_direction
            ):
                magnitude = self._pending_target_magnitude_rad
            else:
                magnitude = self._target_magnitude_rad
            shaped = float(enforced_direction) * float(magnitude)
        else:
            magnitude = (
                self._pending_target_magnitude_rad
                if self._pending_direction
                else 0.0
            )
            shaped = bounded
        decision = SideObstacleCommitmentDecision(
            steering_angle_rad=float(shaped),
            requested_steering_rad=float(bounded),
            active=active,
            input_valid=True,
            evidence_id=evidence_id,
            evidence_is_new=True,
            enforced_direction=int(enforced_direction),
            committed_direction=int(self._committed_direction),
            pending_direction=int(self._pending_direction),
            confirmation_count=int(self._confirmation_count),
            release_count=int(self._release_count),
            target_magnitude_rad=float(magnitude),
            reason=str(reason),
            observation=observation,
            evidence_priority=int(observed_priority),
            committed_priority=int(self._committed_priority),
            pending_priority=int(self._pending_priority),
            pending_neutral_count=int(self._pending_neutral_count),
        )
        self._last_decision = decision
        return decision
