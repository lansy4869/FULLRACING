"""ROS-independent Pure Pursuit baseline for a known closed centerline.

This module implements the geometric law described by Coulter (1992).  It is
deliberately separate from the mapless controllers: the caller must provide a
complete centerline and a pose expressed in the same frame.  In paper results
it is therefore an explicitly map-aware localization upper bound, never a
member of the fair mapless comparison group.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Sequence, Tuple

import numpy as np


METHOD_ID = "global_centerline_pure_pursuit"
_EPSILON = 1.0e-9


def _finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(name))
    rendered = float(value)
    if not math.isfinite(rendered):
        raise ValueError("{} must be finite".format(name))
    return rendered


def _positive(name: str, value: float) -> float:
    rendered = _finite_number(name, value)
    if rendered <= 0.0:
        raise ValueError("{} must be positive".format(name))
    return rendered


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


@dataclass(frozen=True)
class GlobalPurePursuitConfig:
    """Frozen SI-unit parameters for the map-aware upper bound."""

    wheelbase_m: float = 0.25
    lookahead_base_m: float = 0.75
    lookahead_speed_gain_s: float = 0.20
    minimum_lookahead_m: float = 0.70
    maximum_lookahead_m: float = 1.45
    minimum_speed_mps: float = 1.20
    maximum_speed_mps: float = 3.00
    maximum_lateral_acceleration_mps2: float = 2.20
    maximum_steering_rad: float = 0.4189

    def __post_init__(self) -> None:
        for name in (
            "wheelbase_m",
            "lookahead_base_m",
            "minimum_lookahead_m",
            "maximum_lookahead_m",
            "minimum_speed_mps",
            "maximum_speed_mps",
            "maximum_lateral_acceleration_mps2",
            "maximum_steering_rad",
        ):
            _positive(name, getattr(self, name))
        gain = _finite_number(
            "lookahead_speed_gain_s", self.lookahead_speed_gain_s
        )
        if gain < 0.0:
            raise ValueError("lookahead_speed_gain_s must be nonnegative")
        if self.minimum_lookahead_m > self.maximum_lookahead_m:
            raise ValueError("lookahead limits are reversed")
        if self.minimum_speed_mps > self.maximum_speed_mps:
            raise ValueError("speed limits are reversed")
        if self.maximum_steering_rad >= math.pi / 2.0:
            raise ValueError("maximum steering must be below pi/2")


@dataclass(frozen=True)
class GlobalPurePursuitCommand:
    """One finite command with diagnostic target information."""

    steering_rad: float
    speed_mps: float
    target_x_vehicle_m: float
    target_y_vehicle_m: float
    lookahead_m: float
    projected_station_m: float

    def __post_init__(self) -> None:
        for name in (
            "steering_rad",
            "speed_mps",
            "target_x_vehicle_m",
            "target_y_vehicle_m",
            "lookahead_m",
            "projected_station_m",
        ):
            _finite_number(name, getattr(self, name))
        if self.speed_mps <= 0.0 or self.lookahead_m <= 0.0:
            raise ValueError("command speed and lookahead must be positive")


def _validated_closed_path(centerline_xy: Sequence[Sequence[float]]) -> np.ndarray:
    points = np.asarray(centerline_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        raise ValueError("centerline must contain at least three x,y points")
    points = np.array(points[:, :2], copy=True)
    if not np.all(np.isfinite(points)):
        raise ValueError("centerline must be finite")
    if np.linalg.norm(points[-1] - points[0]) <= _EPSILON:
        points = points[:-1]
    if len(points) < 3:
        raise ValueError("centerline must contain three distinct stations")
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if np.any(lengths <= _EPSILON):
        raise ValueError("centerline contains a zero-length segment")
    return points


def centerline_in_reset_odom_frame(
    centerline_xy: Sequence[Sequence[float]], start_index: int
) -> Tuple[Tuple[float, float], ...]:
    """Apply the bridge reset-origin transform to a global centerline."""

    points = _validated_closed_path(centerline_xy)
    if isinstance(start_index, bool) or not isinstance(start_index, int):
        raise ValueError("start_index must be an integer")
    index = start_index % len(points)
    origin = points[index]
    following = points[(index + 1) % len(points)]
    yaw = math.atan2(
        float(following[1] - origin[1]),
        float(following[0] - origin[0]),
    )
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    delta = points - origin
    relative_x = cosine * delta[:, 0] + sine * delta[:, 1]
    relative_y = -sine * delta[:, 0] + cosine * delta[:, 1]
    return tuple(
        (float(x_m), float(y_m))
        for x_m, y_m in zip(relative_x, relative_y)
    )


def _path_geometry(points: np.ndarray):
    vectors = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(vectors, axis=1)
    cumulative = np.concatenate(
        (np.array([0.0], dtype=np.float64), np.cumsum(lengths[:-1]))
    )
    return vectors, lengths, cumulative, float(np.sum(lengths))


def _project_station(
    points: np.ndarray,
    vectors: np.ndarray,
    lengths: np.ndarray,
    cumulative: np.ndarray,
    x_m: float,
    y_m: float,
) -> float:
    relative = np.array([x_m, y_m], dtype=np.float64) - points
    fractions = np.sum(relative * vectors, axis=1) / (lengths * lengths)
    fractions = np.clip(fractions, 0.0, 1.0)
    projections = points + fractions[:, None] * vectors
    squared = np.sum(
        (projections - np.array([x_m, y_m], dtype=np.float64)) ** 2,
        axis=1,
    )
    index = int(np.argmin(squared))
    return float(cumulative[index] + fractions[index] * lengths[index])


def _point_at_station(
    points: np.ndarray,
    vectors: np.ndarray,
    lengths: np.ndarray,
    cumulative: np.ndarray,
    total_length_m: float,
    station_m: float,
) -> np.ndarray:
    wrapped = float(station_m) % total_length_m
    index = int(np.searchsorted(cumulative, wrapped, side="right") - 1)
    index = max(0, min(index, len(points) - 1))
    fraction = (wrapped - cumulative[index]) / lengths[index]
    return points[index] + fraction * vectors[index]


def evaluate_global_pure_pursuit(
    centerline_xy: Sequence[Sequence[float]],
    x_m: float,
    y_m: float,
    yaw_rad: float,
    measured_speed_mps: float,
    config: GlobalPurePursuitConfig = GlobalPurePursuitConfig(),
) -> GlobalPurePursuitCommand:
    """Track a complete closed centerline from a localized vehicle pose."""

    if not isinstance(config, GlobalPurePursuitConfig):
        raise ValueError("config must be GlobalPurePursuitConfig")
    x_m = _finite_number("x_m", x_m)
    y_m = _finite_number("y_m", y_m)
    yaw_rad = _finite_number("yaw_rad", yaw_rad)
    measured_speed_mps = abs(_finite_number("measured_speed_mps", measured_speed_mps))
    points = _validated_closed_path(centerline_xy)
    vectors, lengths, cumulative, total_length_m = _path_geometry(points)
    station_m = _project_station(
        points, vectors, lengths, cumulative, x_m, y_m
    )
    lookahead_m = config.lookahead_base_m + (
        config.lookahead_speed_gain_s * measured_speed_mps
    )
    lookahead_m = max(
        config.minimum_lookahead_m,
        min(config.maximum_lookahead_m, lookahead_m),
    )
    target = _point_at_station(
        points,
        vectors,
        lengths,
        cumulative,
        total_length_m,
        station_m + lookahead_m,
    )
    dx_m = float(target[0] - x_m)
    dy_m = float(target[1] - y_m)
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    target_x = cosine * dx_m + sine * dy_m
    target_y = -sine * dx_m + cosine * dy_m
    distance_squared_m2 = target_x * target_x + target_y * target_y
    if distance_squared_m2 <= _EPSILON * _EPSILON:
        raise ValueError("lookahead target collapsed onto the vehicle")
    steering_rad = math.atan2(
        2.0 * config.wheelbase_m * target_y,
        distance_squared_m2,
    )
    steering_rad = max(
        -config.maximum_steering_rad,
        min(config.maximum_steering_rad, steering_rad),
    )
    curvature_1pm = abs(math.tan(steering_rad) / config.wheelbase_m)
    if curvature_1pm <= _EPSILON:
        curvature_speed_mps = config.maximum_speed_mps
    else:
        curvature_speed_mps = math.sqrt(
            config.maximum_lateral_acceleration_mps2 / curvature_1pm
        )
    speed_mps = max(
        config.minimum_speed_mps,
        min(config.maximum_speed_mps, curvature_speed_mps),
    )
    return GlobalPurePursuitCommand(
        steering_rad=steering_rad,
        speed_mps=speed_mps,
        target_x_vehicle_m=target_x,
        target_y_vehicle_m=target_y,
        lookahead_m=lookahead_m,
        projected_station_m=station_m,
    )


__all__ = (
    "GlobalPurePursuitCommand",
    "GlobalPurePursuitConfig",
    "METHOD_ID",
    "centerline_in_reset_odom_frame",
    "evaluate_global_pure_pursuit",
)
