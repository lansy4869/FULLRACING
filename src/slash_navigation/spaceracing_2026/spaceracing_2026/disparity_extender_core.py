"""Independent, ROS-free implementation of the Disparity Extender baseline.

The behavior follows Nathan Otterness' public 2019 algorithm description.  No
third-party source code was copied.  Choices that the article leaves open
(tie-breaking and numerical speed parameters) are frozen explicitly below so
the paper experiment is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Optional, Sequence

import numpy as np


METHOD_ID = "disparity_extender_functional"
ALGORITHM_URL = (
    "https://www.nathanotterness.com/2019/04/"
    "the-disparity-extender-algorithm-and.html"
)


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(name))
    rendered = float(value)
    if not math.isfinite(rendered):
        raise ValueError("{} must be finite".format(name))
    return rendered


def _positive(name: str, value: float) -> float:
    rendered = _finite(name, value)
    if rendered <= 0.0:
        raise ValueError("{} must be positive".format(name))
    return rendered


@dataclass(frozen=True)
class DisparityExtenderConfig:
    """Frozen simulator scan, footprint, steering, and speed contract."""

    expected_beam_count: int = 1080
    expected_field_of_view_rad: float = 4.7
    field_of_view_tolerance_rad: float = 1.0e-3
    forward_half_angle_rad: float = math.pi / 2.0
    disparity_threshold_m: float = 0.20
    vehicle_half_width_m: float = 0.145
    safety_margin_m: float = 0.10
    maximum_lidar_distance_m: float = 10.0
    rear_side_safe_distance_m: float = 0.50
    stop_distance_m: float = 0.45
    full_speed_distance_m: float = 3.00
    minimum_progress_speed_mps: float = 1.20
    maximum_speed_mps: float = 3.00
    maximum_lateral_acceleration_mps2: float = 2.20
    wheelbase_m: float = 0.25
    maximum_steering_rad: float = 0.4189

    def __post_init__(self) -> None:
        if (
            isinstance(self.expected_beam_count, bool)
            or not isinstance(self.expected_beam_count, int)
            or self.expected_beam_count < 3
        ):
            raise ValueError("expected_beam_count must be an integer >= 3")
        for name in (
            "expected_field_of_view_rad",
            "field_of_view_tolerance_rad",
            "forward_half_angle_rad",
            "disparity_threshold_m",
            "vehicle_half_width_m",
            "safety_margin_m",
            "maximum_lidar_distance_m",
            "rear_side_safe_distance_m",
            "stop_distance_m",
            "full_speed_distance_m",
            "minimum_progress_speed_mps",
            "maximum_speed_mps",
            "maximum_lateral_acceleration_mps2",
            "wheelbase_m",
            "maximum_steering_rad",
        ):
            _positive(name, getattr(self, name))
        if self.forward_half_angle_rad > self.expected_field_of_view_rad / 2.0:
            raise ValueError("forward sector exceeds the scan field of view")
        if self.stop_distance_m >= self.full_speed_distance_m:
            raise ValueError("speed distances are reversed")
        if self.minimum_progress_speed_mps > self.maximum_speed_mps:
            raise ValueError("speed limits are reversed")
        if self.maximum_steering_rad >= math.pi / 2.0:
            raise ValueError("maximum steering must be below pi/2")


@dataclass(frozen=True)
class DisparityExtenderResult:
    valid: bool
    reason: str
    steering_angle_rad: float
    speed_mps: float
    target_index: Optional[int] = None
    disparity_count: int = 0
    forward_clearance_m: Optional[float] = None


def _invalid(reason: str) -> DisparityExtenderResult:
    return DisparityExtenderResult(False, reason, 0.0, 0.0)


def evaluate_disparity_extender(
    ranges: Sequence[float],
    field_of_view_rad: float,
    config: DisparityExtenderConfig = DisparityExtenderConfig(),
) -> DisparityExtenderResult:
    """Extend footprint disparities and steer toward the farthest safe ray."""

    if not isinstance(config, DisparityExtenderConfig):
        raise ValueError("config must be DisparityExtenderConfig")
    try:
        scan = np.asarray(ranges, dtype=np.float64)
    except (TypeError, ValueError):
        return _invalid("empty_or_nondimensional_scan")
    if scan.ndim != 1 or scan.size == 0:
        return _invalid("empty_or_nondimensional_scan")
    if scan.size != config.expected_beam_count:
        return _invalid("beam_count_mismatch")
    try:
        field_of_view_rad = float(field_of_view_rad)
    except (TypeError, ValueError):
        return _invalid("nonfinite_field_of_view")
    if not math.isfinite(field_of_view_rad):
        return _invalid("nonfinite_field_of_view")
    if not math.isclose(
        field_of_view_rad,
        config.expected_field_of_view_rad,
        rel_tol=0.0,
        abs_tol=config.field_of_view_tolerance_rad,
    ):
        return _invalid("field_of_view_mismatch")
    if not np.all(np.isfinite(scan)):
        return _invalid("nonfinite_scan")
    filtered = np.clip(scan, 0.0, config.maximum_lidar_distance_m)
    increment_rad = field_of_view_rad / float(scan.size - 1)
    angles = np.linspace(
        -field_of_view_rad / 2.0,
        field_of_view_rad / 2.0,
        scan.size,
        dtype=np.float64,
    )
    forward_indices = np.flatnonzero(
        np.abs(angles) <= config.forward_half_angle_rad
    )
    if forward_indices.size == 0:
        return _invalid("empty_forward_sector")

    original = np.array(filtered, copy=True)
    disparity_indices = np.flatnonzero(
        np.abs(np.diff(original)) > config.disparity_threshold_m
    )
    footprint_radius_m = (
        config.vehicle_half_width_m + config.safety_margin_m
    )
    for left_index in disparity_indices:
        right_index = int(left_index + 1)
        left_range = float(original[left_index])
        right_range = float(original[right_index])
        near_range = min(left_range, right_range)
        if near_range <= 0.0:
            beam_count = scan.size
        else:
            angular_width = math.atan2(footprint_radius_m, near_range)
            beam_count = max(1, int(math.ceil(angular_width / increment_rad)))
        if left_range < right_range:
            stop = min(scan.size, right_index + beam_count)
            filtered[right_index:stop] = np.minimum(
                filtered[right_index:stop], near_range
            )
        elif right_range < left_range:
            start = max(0, int(left_index) - beam_count + 1)
            stop = int(left_index) + 1
            filtered[start:stop] = np.minimum(
                filtered[start:stop], near_range
            )

    forward_values = filtered[forward_indices]
    maximum = float(np.max(forward_values))
    if not math.isfinite(maximum) or maximum <= 0.0:
        return _invalid("no_positive_forward_target")
    candidate_local = np.flatnonzero(
        np.isclose(forward_values, maximum, rtol=0.0, atol=1.0e-12)
    )
    center_index = (scan.size - 1) / 2.0
    candidate_global = forward_indices[candidate_local]
    target_index = int(
        candidate_global[
            int(np.argmin(np.abs(candidate_global.astype(float) - center_index)))
        ]
    )
    target_angle_rad = float(angles[target_index])
    steering_angle_rad = max(
        -config.maximum_steering_rad,
        min(config.maximum_steering_rad, target_angle_rad),
    )
    if steering_angle_rad < 0.0:
        turning_side = original[angles < -config.forward_half_angle_rad]
    elif steering_angle_rad > 0.0:
        turning_side = original[angles > config.forward_half_angle_rad]
    else:
        turning_side = np.empty(0, dtype=np.float64)
    if (
        turning_side.size
        and float(np.min(turning_side)) < config.rear_side_safe_distance_m
    ):
        steering_angle_rad = 0.0

    center = int(round(center_index))
    forward_clearance_m = float(original[center])
    if forward_clearance_m <= config.stop_distance_m:
        speed_mps = 0.0
    else:
        distance_scale = min(
            1.0,
            (forward_clearance_m - config.stop_distance_m)
            / (config.full_speed_distance_m - config.stop_distance_m),
        )
        distance_speed_mps = config.minimum_progress_speed_mps + distance_scale * (
            config.maximum_speed_mps - config.minimum_progress_speed_mps
        )
        curvature_1pm = abs(
            math.tan(steering_angle_rad) / config.wheelbase_m
        )
        if curvature_1pm <= 1.0e-9:
            curvature_speed_mps = config.maximum_speed_mps
        else:
            curvature_speed_mps = math.sqrt(
                config.maximum_lateral_acceleration_mps2 / curvature_1pm
            )
        speed_mps = max(
            config.minimum_progress_speed_mps,
            min(
                config.maximum_speed_mps,
                distance_speed_mps,
                curvature_speed_mps,
            ),
        )
    return DisparityExtenderResult(
        valid=True,
        reason="farthest_extended_ray",
        steering_angle_rad=steering_angle_rad,
        speed_mps=speed_mps,
        target_index=target_index,
        disparity_count=int(disparity_indices.size),
        forward_clearance_m=forward_clearance_m,
    )


__all__ = (
    "ALGORITHM_URL",
    "DisparityExtenderConfig",
    "DisparityExtenderResult",
    "METHOD_ID",
    "evaluate_disparity_extender",
)
