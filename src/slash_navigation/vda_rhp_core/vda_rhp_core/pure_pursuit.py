"""ROS-independent Pure Pursuit tracking for a current-scan local map.

The tracker deliberately consumes only geometry expressed in the vehicle frame.
It projects the vehicle origin onto the local-map centre line and measures the
lookahead along that polyline, avoiding an accidental dependency on point
sampling density or on a globally defined station coordinate.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Sequence, Tuple

from vda_rhp_core.models import Point2D, Trajectory
from vda_rhp_core.scan_geometry import CurrentScanLocalMap


_GEOMETRY_EPSILON_M = 1.0e-9


def _require_finite(description: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))


def _require_positive(description: str, value: float) -> None:
    _require_finite(description, value)
    if value <= 0.0:
        raise ValueError("{} must be positive".format(description))


@dataclass(frozen=True)
class PurePursuitConfig:
    """Configuration for local-map tracking in SI units."""

    wheelbase_m: float
    lookahead_m: float
    target_speed_mps: float
    maximum_steering_rad: float
    minimum_horizon_m: float
    minimum_lookahead_m: float = 0.55
    horizon_reserve_m: float = 0.10
    vehicle_half_width_m: float = 0.145
    minimum_footprint_clearance_m: float = 0.43

    def __post_init__(self) -> None:
        _require_positive("wheelbase", self.wheelbase_m)
        _require_positive("lookahead", self.lookahead_m)
        _require_positive("target speed", self.target_speed_mps)
        _require_positive("maximum steering", self.maximum_steering_rad)
        _require_positive("minimum horizon", self.minimum_horizon_m)
        _require_positive("minimum lookahead", self.minimum_lookahead_m)
        _require_positive("horizon reserve", self.horizon_reserve_m)
        _require_positive("vehicle half width", self.vehicle_half_width_m)
        _require_positive(
            "minimum footprint clearance",
            self.minimum_footprint_clearance_m,
        )
        if self.minimum_lookahead_m > self.lookahead_m:
            raise ValueError("minimum lookahead must not exceed nominal lookahead")
        if (
            self.minimum_horizon_m
            < self.minimum_lookahead_m + self.horizon_reserve_m
        ):
            raise ValueError(
                "minimum horizon must cover lookahead and horizon reserve"
            )


@dataclass(frozen=True)
class PurePursuitCommand:
    """A validated Ackermann command and its vehicle-frame target point."""

    speed_mps: float
    steering_rad: float
    target: Point2D

    def __post_init__(self) -> None:
        _require_positive("command speed", self.speed_mps)
        _require_finite("command steering", self.steering_rad)
        if not isinstance(self.target, Point2D):
            raise ValueError("command target must be a Point2D")


def _centre_points(local_map: CurrentScanLocalMap) -> Tuple[Point2D, ...]:
    if not isinstance(local_map, CurrentScanLocalMap):
        raise ValueError("local map must be a CurrentScanLocalMap")

    try:
        points = tuple(segment.center for segment in local_map.segments)
    except (AttributeError, TypeError):
        raise ValueError("local map must contain centre-line segments")

    if len(points) < 2:
        raise ValueError("local map must contain at least two centre points")
    if any(not isinstance(point, Point2D) for point in points):
        raise ValueError("local map centre points must be Point2D values")
    return points


def _polyline_lengths(points: Sequence[Point2D]) -> Tuple[Tuple[float, ...], float]:
    cumulative = [0.0]
    for start, end in zip(points, points[1:]):
        dx_m = end.x - start.x
        dy_m = end.y - start.y
        length_m = math.hypot(dx_m, dy_m)
        if not math.isfinite(length_m) or length_m <= _GEOMETRY_EPSILON_M:
            raise ValueError("local map centre line must have finite nonzero segments")
        cumulative.append(cumulative[-1] + length_m)
    return tuple(cumulative), cumulative[-1]


def _origin_projection_station(
    points: Sequence[Point2D], cumulative_m: Sequence[float]
) -> float:
    best_distance_squared = math.inf
    best_station_m = 0.0

    for index, (start, end) in enumerate(zip(points, points[1:])):
        dx_m = end.x - start.x
        dy_m = end.y - start.y
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        projection_fraction = -(
            start.x * dx_m + start.y * dy_m
        ) / length_squared_m2
        projection_fraction = min(1.0, max(0.0, projection_fraction))

        projected_x_m = start.x + projection_fraction * dx_m
        projected_y_m = start.y + projection_fraction * dy_m
        distance_squared_m2 = (
            projected_x_m * projected_x_m + projected_y_m * projected_y_m
        )
        candidate_station_m = cumulative_m[index] + projection_fraction * math.sqrt(
            length_squared_m2
        )

        # On an exact-distance tie, prefer the later projection.  This prevents a
        # self-touching local polyline from selecting a target behind the vehicle.
        if (
            distance_squared_m2 < best_distance_squared
            or (
                distance_squared_m2 == best_distance_squared
                and candidate_station_m > best_station_m
            )
        ):
            best_distance_squared = distance_squared_m2
            best_station_m = candidate_station_m

    return best_station_m


def _interpolate_at_station(
    points: Sequence[Point2D], cumulative_m: Sequence[float], station_m: float
) -> Point2D:
    for index in range(len(points) - 1):
        end_station_m = cumulative_m[index + 1]
        if station_m <= end_station_m:
            start_station_m = cumulative_m[index]
            span_m = end_station_m - start_station_m
            fraction = (station_m - start_station_m) / span_m
            start = points[index]
            end = points[index + 1]
            return Point2D(
                start.x + fraction * (end.x - start.x),
                start.y + fraction * (end.y - start.y),
            )

    # Floating-point accumulation can place an otherwise valid request a few ULPs
    # beyond the last station.  The caller has already checked the horizon.
    return points[-1]


def _speed_for_steering(
    config: PurePursuitConfig,
    steering_rad: float,
    both_sides_directly_observed: bool,
    target_speed_mps: float = None,
) -> float:
    if target_speed_mps is None:
        target_speed_mps = config.target_speed_mps
    _require_positive("tracking target speed", target_speed_mps)
    target_speed_mps = min(config.target_speed_mps, target_speed_mps)
    steering_utilisation = min(
        1.0, abs(steering_rad) / config.maximum_steering_rad
    )
    # Preserve useful progress while shedding up to half the straight-line speed
    # as steering demand approaches the configured actuator limit.
    turn_scale = 1.0 - 0.5 * steering_utilisation
    observation_scale = 1.0 if both_sides_directly_observed else 0.75
    return target_speed_mps * turn_scale * observation_scale


def _tracking_target(
    points: Sequence[Point2D], config: PurePursuitConfig
) -> Tuple[Tuple[float, ...], float, Point2D]:
    cumulative_m, total_length_m = _polyline_lengths(points)
    projected_station_m = _origin_projection_station(points, cumulative_m)
    remaining_horizon_m = total_length_m - projected_station_m
    required_horizon_m = config.minimum_horizon_m
    if remaining_horizon_m + _GEOMETRY_EPSILON_M < required_horizon_m:
        raise ValueError(
            "local map horizon {:.6f} m is shorter than required {:.6f} m".format(
                remaining_horizon_m, required_horizon_m
            )
        )

    adaptive_lookahead_m = min(
        config.lookahead_m,
        remaining_horizon_m - config.horizon_reserve_m,
    )
    if adaptive_lookahead_m + _GEOMETRY_EPSILON_M < config.minimum_lookahead_m:
        raise ValueError("local map cannot supply the minimum adaptive lookahead")

    target_station_m = projected_station_m + adaptive_lookahead_m
    target = _interpolate_at_station(points, cumulative_m, target_station_m)
    return cumulative_m, target_station_m, target


def _steering_for_target(
    target: Point2D, config: PurePursuitConfig
) -> float:
    target_distance_squared_m2 = target.x * target.x + target.y * target.y
    if (
        not math.isfinite(target_distance_squared_m2)
        or target_distance_squared_m2
        <= _GEOMETRY_EPSILON_M * _GEOMETRY_EPSILON_M
    ):
        raise ValueError("local map lookahead target must be separated from the origin")

    steering_rad = math.atan2(
        2.0 * config.wheelbase_m * target.y,
        target_distance_squared_m2,
    )
    return max(
        -config.maximum_steering_rad,
        min(config.maximum_steering_rad, steering_rad),
    )


def track_local_map(
    local_map: CurrentScanLocalMap, config: PurePursuitConfig
) -> PurePursuitCommand:
    """Track a current-scan centre line with an Ackermann Pure Pursuit law.

    ``local_map`` is expected in the vehicle frame with the rear-axle tracking
    point at the origin.  Geometry that cannot supply both the configured trusted
    horizon and the lookahead target fails closed with ``ValueError``.
    """

    if not isinstance(config, PurePursuitConfig):
        raise ValueError("config must be a PurePursuitConfig")

    required_center_room_m = (
        config.vehicle_half_width_m
        + config.minimum_footprint_clearance_m
    )
    for segment in local_map.segments:
        for side, boundary, declared_width_m in (
            ("left", segment.left_boundary, segment.left_width_m),
            ("right", segment.right_boundary, segment.right_width_m),
        ):
            measured_width_m = math.hypot(
                boundary.x - segment.center.x,
                boundary.y - segment.center.y,
            )
            if not math.isclose(
                measured_width_m,
                declared_width_m,
                rel_tol=1.0e-6,
                abs_tol=1.0e-7,
            ):
                raise ValueError(
                    "local map {} width disagrees with boundary".format(side)
                )
            if (
                declared_width_m + _GEOMETRY_EPSILON_M
                < required_center_room_m
            ):
                raise ValueError(
                    "local map violates minimum footprint clearance"
                )

    points = _centre_points(local_map)
    _, _, target = _tracking_target(points, config)
    steering_rad = _steering_for_target(target, config)

    both_sides_directly_observed = bool(local_map.left_directly_observed) and bool(
        local_map.right_directly_observed
    )
    speed_mps = _speed_for_steering(
        config, steering_rad, both_sides_directly_observed
    )
    return PurePursuitCommand(speed_mps, steering_rad, target)


def track_trajectory(
    trajectory: Trajectory,
    config: PurePursuitConfig,
    minimum_clearance_m: float = 0.43,
    both_sides_directly_observed: bool = True,
) -> PurePursuitCommand:
    """Track a safe speed-profiled ``base_link`` trajectory.

    The trajectory aggregate clearance is treated as evidence, not inferred by
    this tracker.  A caller must therefore provide a trajectory whose measured
    clearance reaches the frozen gate.  Speed is interpolated at the adaptive
    lookahead target and remains capped by the low-speed controller setting.
    """

    if not isinstance(trajectory, Trajectory):
        raise ValueError("trajectory must be a Trajectory")
    if not isinstance(config, PurePursuitConfig):
        raise ValueError("config must be a PurePursuitConfig")
    _require_positive("minimum trajectory clearance", minimum_clearance_m)
    if trajectory.frame_id != "base_link":
        raise ValueError("trajectory must use the base_link frame")
    if trajectory.minimum_clearance_m + _GEOMETRY_EPSILON_M < minimum_clearance_m:
        raise ValueError("trajectory does not satisfy minimum clearance")
    samples = tuple(trajectory.samples)
    if len(samples) < 2:
        raise ValueError("trajectory must contain at least two samples")
    points = tuple(Point2D(sample.x_m, sample.y_m) for sample in samples)
    cumulative_m, target_station_m, target = _tracking_target(points, config)
    stations_m = tuple(sample.s_m for sample in samples)
    if any(
        current <= previous
        for previous, current in zip(stations_m, stations_m[1:])
    ):
        raise ValueError("trajectory stations must be strictly increasing")
    for declared_m, geometric_m in zip(stations_m, cumulative_m):
        tolerance_m = max(1.0e-3, 1.0e-3 * max(declared_m, geometric_m))
        if not math.isclose(
            declared_m,
            geometric_m,
            rel_tol=0.0,
            abs_tol=tolerance_m,
        ):
            raise ValueError("trajectory station does not match geometric arc length")
    speeds_mps = tuple(sample.speed_mps for sample in samples)
    if any(
        not isinstance(speed_mps, Real)
        or isinstance(speed_mps, bool)
        or not math.isfinite(speed_mps)
        or speed_mps < 0.0
        for speed_mps in speeds_mps
    ):
        raise ValueError("trajectory speeds must be finite and non-negative")
    target_speed_mps = _interpolate_scalar_at_station(
        speeds_mps, cumulative_m, target_station_m
    )
    steering_rad = _steering_for_target(target, config)
    speed_mps = _speed_for_steering(
        config,
        steering_rad,
        bool(both_sides_directly_observed),
        target_speed_mps,
    )
    return PurePursuitCommand(speed_mps, steering_rad, target)


def _interpolate_scalar_at_station(
    values: Sequence[float], cumulative_m: Sequence[float], station_m: float
) -> float:
    for index in range(len(values) - 1):
        end_station_m = cumulative_m[index + 1]
        if station_m <= end_station_m:
            start_station_m = cumulative_m[index]
            fraction = (
                (station_m - start_station_m)
                / (end_station_m - start_station_m)
            )
            return float(
                values[index]
                + fraction * (values[index + 1] - values[index])
            )
    return float(values[-1])
