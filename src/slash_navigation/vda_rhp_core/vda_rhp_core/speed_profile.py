"""ROS-independent geometry and forward/backward speed profiling.

The input is an open reference polyline.  No closing segment is introduced:
arc length, endpoint tangents, endpoint curvature, and the optional terminal
speed gate all refer to the visible end of that polyline.

``minimum_clearance_m`` and ``cost`` default to zero intentionally.  Those
zeros mean that the caller supplied no positive safety/cost evidence; they are
not inferred measurements and this module never promotes fields found on an
input reference into aggregate trajectory evidence.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Optional, Sequence, Tuple

from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample


_GEOMETRY_EPSILON_M = 1.0e-9


def _require_finite(description: str, value: Real) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))


def _require_positive(description: str, value: Real) -> None:
    _require_finite(description, value)
    if value <= 0.0:
        raise ValueError("{} must be positive".format(description))


def _require_nonnegative(description: str, value: Real) -> None:
    _require_finite(description, value)
    if value < 0.0:
        raise ValueError("{} must be non-negative".format(description))


@dataclass(frozen=True)
class SpeedProfileLimits:
    """Physical speed-profile limits in SI units.

    Field names match the immutable vehicle contract so the planner adapter can
    construct this small ROS-free value object without unit or naming changes.
    ``curvature_epsilon_inv_m`` is only a denominator floor; the curvature
    recorded on each trajectory sample remains the geometric value, including
    exact zero on a straight reference.
    """

    maximum_speed_mps: float
    maximum_acceleration_mps2: float
    conservative_brake_deceleration_mps2: float
    maximum_lateral_acceleration_mps2: float
    curvature_epsilon_inv_m: float = 1.0e-6

    def __post_init__(self) -> None:
        for description, value in (
            ("maximum speed", self.maximum_speed_mps),
            ("maximum acceleration", self.maximum_acceleration_mps2),
            (
                "conservative brake deceleration",
                self.conservative_brake_deceleration_mps2,
            ),
            (
                "maximum lateral acceleration",
                self.maximum_lateral_acceleration_mps2,
            ),
            ("curvature epsilon", self.curvature_epsilon_inv_m),
        ):
            _require_positive(description, value)


def _reference_points(reference: object) -> Tuple[Point2D, ...]:
    """Snapshot points from a sequence or a result exposing ``.points``."""

    try:
        raw_points = getattr(reference, "points", reference)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("reference points are not accessible") from exc

    try:
        points = tuple(raw_points)
    except TypeError as exc:
        raise ValueError(
            "reference must be a point sequence or expose .points"
        ) from exc

    if len(points) < 3:
        raise ValueError("reference must contain at least three points")
    if any(not isinstance(point, Point2D) for point in points):
        raise ValueError("reference points must be Point2D values")

    seen_coordinates = set()
    for point in points:
        _require_finite("reference point x", point.x)
        _require_finite("reference point y", point.y)
        coordinates = (point.x, point.y)
        if coordinates in seen_coordinates:
            raise ValueError("reference must not contain duplicate points")
        seen_coordinates.add(coordinates)
    return points


def _open_arc_lengths(
    points: Sequence[Point2D],
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    stations_m = [0.0]
    segment_lengths_m = []
    for start, end in zip(points, points[1:]):
        length_m = math.hypot(end.x - start.x, end.y - start.y)
        if not math.isfinite(length_m):
            raise ValueError("reference segment length must be finite")
        if length_m <= _GEOMETRY_EPSILON_M:
            raise ValueError(
                "reference contains a duplicate or too-short segment"
            )
        next_station_m = stations_m[-1] + length_m
        if not math.isfinite(next_station_m):
            raise ValueError("reference arc length must be finite")
        segment_lengths_m.append(length_m)
        stations_m.append(next_station_m)
    return tuple(stations_m), tuple(segment_lengths_m)


def _unit_direction(
    start: Point2D, end: Point2D, length_m: float
) -> Tuple[float, float]:
    return ((end.x - start.x) / length_m, (end.y - start.y) / length_m)


def _tangent_yaws(
    points: Sequence[Point2D], segment_lengths_m: Sequence[float]
) -> Tuple[float, ...]:
    directions = tuple(
        _unit_direction(start, end, length_m)
        for start, end, length_m in zip(
            points, points[1:], segment_lengths_m
        )
    )
    yaws_rad = [math.atan2(directions[0][1], directions[0][0])]
    for incoming, outgoing in zip(directions, directions[1:]):
        tangent_x = incoming[0] + outgoing[0]
        tangent_y = incoming[1] + outgoing[1]
        tangent_norm = math.hypot(tangent_x, tangent_y)
        if (
            not math.isfinite(tangent_norm)
            or tangent_norm <= _GEOMETRY_EPSILON_M
        ):
            raise ValueError(
                "reference contains an undefined reversal tangent"
            )
        yaws_rad.append(math.atan2(tangent_y, tangent_x))
    yaws_rad.append(math.atan2(directions[-1][1], directions[-1][0]))
    return tuple(yaws_rad)


def _three_point_curvature(
    first: Point2D, middle: Point2D, last: Point2D
) -> float:
    first_dx = middle.x - first.x
    first_dy = middle.y - first.y
    second_dx = last.x - middle.x
    second_dy = last.y - middle.y
    first_length_m = math.hypot(first_dx, first_dy)
    second_length_m = math.hypot(second_dx, second_dy)
    chord_length_m = math.hypot(last.x - first.x, last.y - first.y)
    if (
        first_length_m <= _GEOMETRY_EPSILON_M
        or second_length_m <= _GEOMETRY_EPSILON_M
        or chord_length_m <= _GEOMETRY_EPSILON_M
    ):
        raise ValueError(
            "reference triplet is duplicate or too short for curvature"
        )

    # Normalize before taking the cross product.  The result is the sine of
    # the signed heading change and avoids multiplying two long segments.
    signed_turn_sine = (
        (first_dx / first_length_m) * (second_dy / second_length_m)
        - (first_dy / first_length_m) * (second_dx / second_length_m)
    )
    curvature_inv_m = 2.0 * signed_turn_sine / chord_length_m
    if not math.isfinite(curvature_inv_m):
        raise ValueError("reference curvature must be finite")
    return curvature_inv_m


def _curvatures(points: Sequence[Point2D]) -> Tuple[float, ...]:
    interior = tuple(
        _three_point_curvature(
            points[index - 1], points[index], points[index + 1]
        )
        for index in range(1, len(points) - 1)
    )
    return (interior[0],) + interior + (interior[-1],)


def _speed_envelope(
    curvatures_inv_m: Sequence[float], limits: SpeedProfileLimits
) -> list:
    speeds_mps = []
    for curvature_inv_m in curvatures_inv_m:
        _require_finite("reference curvature", curvature_inv_m)
        effective_curvature_inv_m = max(
            abs(curvature_inv_m), limits.curvature_epsilon_inv_m
        )
        lateral_speed_mps = math.sqrt(
            limits.maximum_lateral_acceleration_mps2
            / effective_curvature_inv_m
        )
        speed_mps = min(limits.maximum_speed_mps, lateral_speed_mps)
        if not math.isfinite(speed_mps):
            raise ValueError("speed envelope must be finite")
        speeds_mps.append(speed_mps)
    return speeds_mps


def _reachable_speed(
    speed_mps: float, acceleration_mps2: float, distance_m: float
) -> float:
    speed_squared_mps2 = speed_mps * speed_mps
    acceleration_term_mps2 = 2.0 * acceleration_mps2 * distance_m
    reachable_squared_mps2 = speed_squared_mps2 + acceleration_term_mps2
    if not math.isfinite(reachable_squared_mps2):
        raise ValueError("speed-profile reachability bound must be finite")
    return math.sqrt(reachable_squared_mps2)


def forward_backward_speed_profile(
    reference: object,
    initial_speed_mps: float,
    limits: SpeedProfileLimits,
    stamp_s: float = 0.0,
    frame_id: str = "base_link",
    minimum_clearance_m: float = 0.0,
    cost: float = 0.0,
    terminal_speed_mps: Optional[float] = None,
) -> Trajectory:
    """Build a validated trajectory from an open reference polyline.

    ``reference`` may be a sequence of :class:`Point2D` or an optimizer result
    exposing a ``.points`` sequence.  Initial and terminal speeds are upper
    gates: curvature or another physical pass may conservatively lower either
    endpoint.  With no terminal gate, the open endpoint is not forced to stop.
    """

    if not isinstance(limits, SpeedProfileLimits):
        raise ValueError("limits must be a SpeedProfileLimits")
    _require_nonnegative("initial speed", initial_speed_mps)
    if terminal_speed_mps is not None:
        _require_nonnegative("terminal speed", terminal_speed_mps)
    _require_nonnegative("trajectory stamp", stamp_s)
    _require_nonnegative("trajectory minimum clearance", minimum_clearance_m)
    _require_nonnegative("trajectory cost", cost)
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("trajectory frame must be a non-empty string")

    points = _reference_points(reference)
    stations_m, segment_lengths_m = _open_arc_lengths(points)
    yaws_rad = _tangent_yaws(points, segment_lengths_m)
    curvatures_inv_m = _curvatures(points)
    speeds_mps = _speed_envelope(curvatures_inv_m, limits)

    speeds_mps[0] = min(speeds_mps[0], initial_speed_mps)
    for index in range(1, len(speeds_mps)):
        reachable_speed_mps = _reachable_speed(
            speeds_mps[index - 1],
            limits.maximum_acceleration_mps2,
            segment_lengths_m[index - 1],
        )
        speeds_mps[index] = min(speeds_mps[index], reachable_speed_mps)

    if terminal_speed_mps is not None:
        speeds_mps[-1] = min(speeds_mps[-1], terminal_speed_mps)
    for index in range(len(speeds_mps) - 2, -1, -1):
        braking_speed_mps = _reachable_speed(
            speeds_mps[index + 1],
            limits.conservative_brake_deceleration_mps2,
            segment_lengths_m[index],
        )
        speeds_mps[index] = min(speeds_mps[index], braking_speed_mps)

    samples = tuple(
        TrajectorySample(
            s_m=station_m,
            x_m=point.x,
            y_m=point.y,
            yaw_rad=yaw_rad,
            curvature_inv_m=curvature_inv_m,
            speed_mps=speeds_mps[index],
        )
        for index, (station_m, point, yaw_rad, curvature_inv_m) in enumerate(
            zip(stations_m, points, yaws_rad, curvatures_inv_m)
        )
    )
    return Trajectory(
        samples=samples,
        minimum_clearance_m=minimum_clearance_m,
        cost=cost,
        reference_stamp_s=stamp_s,
        frame_id=frame_id,
    )
