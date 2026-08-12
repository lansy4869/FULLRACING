"""Open-track current-scan minimum-curvature reference optimization.

The implementation is ROS independent and clean-room.  It formulates the
normal offsets of a current-scan centerline directly as a convex quadratic
program and solves that program with the pinned OSQP runtime.  The curvature
surrogate contains only consecutive three-point stencils: the terminal point
is never connected back to the origin.

All geometry and solver failures are terminal for the current reference.  No
unconstrained path or last-known solver output is returned as a fallback.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Tuple

import numpy as np
import osqp
from scipy import sparse

from vda_rhp_core.models import Point2D
from vda_rhp_core.scan_geometry import CurrentScanLocalMap


REQUIRED_OSQP_VERSION = "0.6.7.post3"
_ACCEPTED_SOLVER_STATUSES = frozenset(("solved", "solved inaccurate"))
_VALID_SECTIONS = frozenset(("turning", "near_turn", "long_straight"))


class ReferenceOptimizationError(ValueError):
    """A fail-closed current-reference preparation or solve failure."""


def _require_finite(description, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))


def _require_positive(description, value):
    _require_finite(description, value)
    if value <= 0.0:
        raise ValueError("{} must be positive".format(description))


def _require_nonnegative(description, value):
    _require_finite(description, value)
    if value < 0.0:
        raise ValueError("{} must be non-negative".format(description))


def _require_fraction(description, value):
    _require_finite(description, value)
    if not 0.0 < value < 1.0:
        raise ValueError("{} must lie strictly between zero and one".format(
            description
        ))


@dataclass(frozen=True)
class ReferenceOptimizationConfig:
    """Auditable engineering values for reference preparation and OSQP."""

    vehicle_half_width_m: float = 0.145
    safety_margin_m: float = 0.05
    regularization: float = 1.0e-7
    minimum_point_spacing_m: float = 1.0e-4
    turn_direction_epsilon_rad: float = 1.0e-5
    near_turn_start_fraction: float = 0.2
    near_turn_end_fraction: float = 0.6
    long_straight_keep_fraction: float = 0.2
    solver_absolute_tolerance: float = 1.0e-6
    solver_relative_tolerance: float = 1.0e-6
    solver_maximum_iterations: int = 4000
    solver_time_limit_s: float = 0.08
    psd_tolerance: float = 1.0e-10
    solution_bound_tolerance_m: float = 2.0e-5

    def __post_init__(self):
        _require_positive("vehicle half width", self.vehicle_half_width_m)
        _require_nonnegative("safety margin", self.safety_margin_m)
        _require_positive("QP regularization", self.regularization)
        _require_positive(
            "minimum point spacing", self.minimum_point_spacing_m
        )
        _require_nonnegative(
            "turn direction epsilon", self.turn_direction_epsilon_rad
        )
        _require_fraction(
            "near-turn start fraction", self.near_turn_start_fraction
        )
        _require_fraction(
            "near-turn end fraction", self.near_turn_end_fraction
        )
        if self.near_turn_end_fraction <= self.near_turn_start_fraction:
            raise ValueError("near-turn end must follow near-turn start")
        _require_fraction(
            "long-straight keep fraction",
            self.long_straight_keep_fraction,
        )
        _require_positive(
            "solver absolute tolerance", self.solver_absolute_tolerance
        )
        _require_positive(
            "solver relative tolerance", self.solver_relative_tolerance
        )
        if (
            isinstance(self.solver_maximum_iterations, bool)
            or not isinstance(self.solver_maximum_iterations, Integral)
            or self.solver_maximum_iterations <= 0
        ):
            raise ValueError("solver maximum iterations must be positive")
        _require_positive("solver time limit", self.solver_time_limit_s)
        _require_nonnegative("PSD tolerance", self.psd_tolerance)
        _require_positive(
            "solution bound tolerance", self.solution_bound_tolerance_m
        )

    @property
    def required_clearance_m(self):
        return self.vehicle_half_width_m + self.safety_margin_m


@dataclass(frozen=True)
class ReferenceProblemSegment:
    """One scheduled centerline station before normal-offset optimization."""

    s_m: float
    center: Point2D
    normal: Point2D
    left_width_m: float
    right_width_m: float

    def __post_init__(self):
        _require_nonnegative("reference station", self.s_m)
        if not isinstance(self.center, Point2D):
            raise ValueError("reference center must be Point2D")
        if not isinstance(self.normal, Point2D):
            raise ValueError("reference normal must be Point2D")
        _require_nonnegative("scheduled left width", self.left_width_m)
        _require_nonnegative("scheduled right width", self.right_width_m)
        normal_length = math.hypot(self.normal.x, self.normal.y)
        if not math.isclose(normal_length, 1.0, rel_tol=0.0, abs_tol=1.0e-7):
            raise ValueError("reference normal must have unit length")


@dataclass(frozen=True)
class ReferenceProblem:
    """A validated, open normal-offset quadratic-program input."""

    segments: Tuple[ReferenceProblemSegment, ...]
    section: str
    turn_direction: int
    required_clearance_m: float
    initial_heading_offset_m: float
    centerline_curvature_cost: float
    stamp_s: float
    frame_id: str

    def __post_init__(self):
        try:
            segments = tuple(self.segments)
        except TypeError:
            raise ValueError("reference segments must be iterable")
        object.__setattr__(self, "segments", segments)
        if len(segments) < 3:
            raise ValueError(
                "reference problem requires at least three points"
            )
        if any(
            not isinstance(item, ReferenceProblemSegment)
            for item in segments
        ):
            raise ValueError("reference problem contains an invalid segment")
        if self.section not in _VALID_SECTIONS:
            raise ValueError("reference section is invalid")
        if self.turn_direction not in (-1, 0, 1):
            raise ValueError("turn direction must be -1, 0, or 1")
        _require_positive("required clearance", self.required_clearance_m)
        _require_finite(
            "initial heading offset", self.initial_heading_offset_m
        )
        _require_nonnegative(
            "centerline curvature cost", self.centerline_curvature_cost
        )
        _require_nonnegative("reference stamp", self.stamp_s)
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("reference frame must be non-empty")
        stations = tuple(segment.s_m for segment in segments)
        if not math.isclose(stations[0], 0.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise ValueError("reference problem must start at station zero")
        if any(
            current <= previous
            for previous, current in zip(stations, stations[1:])
        ):
            raise ValueError("reference stations must be strictly increasing")
        for lower, upper in self.offset_bounds_m:
            if lower > upper:
                raise ValueError("reference offset bounds are infeasible")

    @property
    def offset_bounds_m(self):
        clearance = self.required_clearance_m
        return tuple(
            (
                -segment.right_width_m + clearance,
                segment.left_width_m - clearance,
            )
            for segment in self.segments
        )

    @property
    def curvature_stencil_count(self):
        return len(self.segments) - 2


@dataclass(frozen=True)
class OptimizedReference:
    """An immutable open reference and its complete QP diagnostics."""

    points: Tuple[Point2D, ...]
    s_m: Tuple[float, ...]
    curvatures_inv_m: Tuple[float, ...]
    offsets_m: Tuple[float, ...]
    offset_bounds_m: Tuple[Tuple[float, float], ...]
    normals: Tuple[Point2D, ...]
    curvature_cost: float
    centerline_curvature_cost: float
    status: str
    section: str
    iterations: int
    objective: float
    regularizer: float
    workspace_reused: bool
    solver_version: str
    stamp_s: float
    frame_id: str

    def __post_init__(self):
        points = tuple(self.points)
        stations = tuple(self.s_m)
        curvatures = tuple(self.curvatures_inv_m)
        offsets = tuple(self.offsets_m)
        bounds = tuple(tuple(pair) for pair in self.offset_bounds_m)
        normals = tuple(self.normals)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "s_m", stations)
        object.__setattr__(self, "curvatures_inv_m", curvatures)
        object.__setattr__(self, "offsets_m", offsets)
        object.__setattr__(self, "offset_bounds_m", bounds)
        object.__setattr__(self, "normals", normals)
        size = len(points)
        if size < 3 or any(
            len(values) != size
            for values in (stations, curvatures, offsets, bounds, normals)
        ):
            raise ValueError(
                "optimized reference fields must have equal length"
            )
        if any(not isinstance(point, Point2D) for point in points):
            raise ValueError("optimized reference points must be Point2D")
        if any(not isinstance(normal, Point2D) for normal in normals):
            raise ValueError("optimized reference normals must be Point2D")
        flat_bounds = tuple(value for pair in bounds for value in pair)
        finite_values = (
            stations
            + curvatures
            + offsets
            + flat_bounds
            + (
                self.curvature_cost,
                self.centerline_curvature_cost,
                self.objective,
                self.regularizer,
                self.stamp_s,
            )
        )
        if not all(math.isfinite(value) for value in finite_values):
            raise ValueError("optimized reference diagnostics must be finite")
        if self.status not in _ACCEPTED_SOLVER_STATUSES:
            raise ValueError("optimized reference status is not accepted")
        if self.section not in _VALID_SECTIONS:
            raise ValueError("optimized reference section is invalid")
        if (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, Integral)
            or self.iterations < 0
        ):
            raise ValueError(
                "optimized reference iterations must be non-negative"
            )
        if not isinstance(self.workspace_reused, bool):
            raise ValueError("workspace_reused must be bool")
        if self.curvature_cost < 0.0 or self.centerline_curvature_cost < 0.0:
            raise ValueError("curvature costs must be non-negative")
        if self.regularizer <= 0.0 or self.stamp_s < 0.0:
            raise ValueError(
                "regularizer must be positive and stamp non-negative"
            )
        if self.solver_version != REQUIRED_OSQP_VERSION:
            raise ValueError(
                "optimized reference solver version is unexpected"
            )
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("optimized reference frame must be non-empty")
        if not math.isclose(stations[0], 0.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise ValueError("optimized reference must start at station zero")
        if any(
            current <= previous
            for previous, current in zip(stations, stations[1:])
        ):
            raise ValueError("optimized reference stations must increase")

    @property
    def offsets(self):
        return self.offsets_m

    @property
    def offset_bounds(self):
        return self.offset_bounds_m

    @property
    def cost(self):
        return self.curvature_cost


def classify_reference_section(point_count):
    """Resolve the paper's integer equality gaps with the frozen policy."""

    if isinstance(point_count, bool) or not isinstance(point_count, Integral):
        raise ValueError("reference point count must be an integer")
    if point_count < 3:
        raise ValueError("reference point count must be at least three")
    if point_count < 10:
        return "turning"
    if point_count < 30:
        return "near_turn"
    return "long_straight"


def _cumulative_stations(points):
    stations = [0.0]
    for previous, current in zip(points, points[1:]):
        distance = math.hypot(
            current.x - previous.x,
            current.y - previous.y,
        )
        stations.append(stations[-1] + distance)
    return tuple(stations)


def _open_normals(points, minimum_spacing_m):
    normals = []
    last_index = len(points) - 1
    for index in range(len(points)):
        if index == 0:
            start = points[0]
            end = points[1]
        elif index == last_index:
            start = points[last_index - 1]
            end = points[last_index]
        else:
            start = points[index - 1]
            end = points[index + 1]
        tangent_x = end.x - start.x
        tangent_y = end.y - start.y
        tangent_length = math.hypot(tangent_x, tangent_y)
        if (
            not math.isfinite(tangent_length)
            or tangent_length <= minimum_spacing_m
        ):
            raise ReferenceOptimizationError(
                "reference points do not define a finite tangent"
            )
        normals.append(
            Point2D(-tangent_y / tangent_length, tangent_x / tangent_length)
        )
    return tuple(normals)


def _second_derivative_matrix(stations):
    size = len(stations)
    matrix = np.zeros((size - 2, size), dtype=float)
    for row in range(size - 2):
        left_step = stations[row + 1] - stations[row]
        right_step = stations[row + 2] - stations[row + 1]
        span = left_step + right_step
        if left_step <= 0.0 or right_step <= 0.0 or span <= 0.0:
            raise ReferenceOptimizationError(
                "reference stations must be strictly increasing"
            )
        matrix[row, row] = 2.0 / (left_step * span)
        matrix[row, row + 1] = -2.0 / (left_step * right_step)
        matrix[row, row + 2] = 2.0 / (right_step * span)
    if not np.all(np.isfinite(matrix)):
        raise ReferenceOptimizationError(
            "reference curvature stencil contains non-finite values"
        )
    return matrix


def _curvature_surrogate(points, normals, stations):
    derivative = _second_derivative_matrix(stations)
    center_x = np.asarray([point.x for point in points], dtype=float)
    center_y = np.asarray([point.y for point in points], dtype=float)
    normal_x = np.asarray([normal.x for normal in normals], dtype=float)
    normal_y = np.asarray([normal.y for normal in normals], dtype=float)
    constant = np.concatenate(
        (derivative.dot(center_x), derivative.dot(center_y))
    )
    offset_matrix = np.vstack(
        (derivative * normal_x[np.newaxis, :],
         derivative * normal_y[np.newaxis, :])
    )
    if not np.all(np.isfinite(constant)) or not np.all(
        np.isfinite(offset_matrix)
    ):
        raise ReferenceOptimizationError(
            "reference curvature surrogate contains non-finite values"
        )
    return constant, offset_matrix


def _signed_turn_direction(points, epsilon_rad):
    signed_angle = 0.0
    for first, middle, last in zip(points, points[1:], points[2:]):
        incoming_x = middle.x - first.x
        incoming_y = middle.y - first.y
        outgoing_x = last.x - middle.x
        outgoing_y = last.y - middle.y
        cross = incoming_x * outgoing_y - incoming_y * outgoing_x
        dot = incoming_x * outgoing_x + incoming_y * outgoing_y
        signed_angle += math.atan2(cross, dot)
    if signed_angle > epsilon_rad:
        return 1
    if signed_angle < -epsilon_rad:
        return -1
    return 0


def _validate_raw_segment(segment, index):
    try:
        if not all(
            isinstance(point, Point2D)
            for point in (
                segment.center,
                segment.left_boundary,
                segment.right_boundary,
            )
        ):
            raise AttributeError
        values = (
            segment.s_m,
            segment.center.x,
            segment.center.y,
            segment.left_boundary.x,
            segment.left_boundary.y,
            segment.right_boundary.x,
            segment.right_boundary.y,
            segment.left_width_m,
            segment.right_width_m,
        )
    except AttributeError:
        raise ReferenceOptimizationError(
            "local map segment {} is malformed".format(index)
        )
    if not all(
        not isinstance(value, bool)
        and isinstance(value, Real)
        and math.isfinite(value)
        for value in values
    ):
        raise ReferenceOptimizationError(
            "local map segment {} contains non-finite geometry".format(index)
        )
    if segment.left_width_m <= 0.0 or segment.right_width_m <= 0.0:
        raise ReferenceOptimizationError(
            "local map segment {} has non-positive width".format(index)
        )
    measured_left = math.hypot(
        segment.left_boundary.x - segment.center.x,
        segment.left_boundary.y - segment.center.y,
    )
    measured_right = math.hypot(
        segment.right_boundary.x - segment.center.x,
        segment.right_boundary.y - segment.center.y,
    )
    if not math.isclose(
        measured_left,
        segment.left_width_m,
        rel_tol=1.0e-6,
        abs_tol=1.0e-7,
    ) or not math.isclose(
        measured_right,
        segment.right_width_m,
        rel_tol=1.0e-6,
        abs_tol=1.0e-7,
    ):
        raise ReferenceOptimizationError(
            "local map segment {} width disagrees with boundaries".format(
                index
            )
        )


def _reference_source_segments(local_map, minimum_point_spacing_m):
    """Select source cross-sections for an origin-anchored open problem.

    A regularised one-side corridor can place its first centre only a few
    centimetres from ``base_link``.  Reusing that same cross-section as both
    the inserted origin's evidence and the second optimization knot may make
    the exact zero-heading intersection lie at or behind the origin.  Such a
    knot has no forward geometric extent and must not force a false whole-scan
    failure.  Keep it once as the origin's wall evidence, but advance the
    second optimization knot until the zero-heading intersection is forward.
    """

    _require_positive(
        "minimum point spacing", minimum_point_spacing_m
    )
    nonnegative = tuple(
        segment for segment in local_map.segments if segment.center.x >= 0.0
    )
    if not nonnegative:
        raise ReferenceOptimizationError(
            "reference has insufficient non-negative-x points"
        )
    # Preserve the scan corridor's open-polyline order.  In a tight U bend a
    # late cross-section can curve back closer to base_link than the first
    # forward cross-section.  Choosing by Euclidean distance would prepend
    # that late wall evidence before the early sections (and often duplicate
    # it at the end), creating an artificial wall chord across the corridor.
    origin_source = nonnegative[0]
    retained = [
        segment
        for segment in nonnegative
        if math.hypot(segment.center.x, segment.center.y)
        > minimum_point_spacing_m
    ]
    while len(retained) >= 2:
        centers = (Point2D(0.0, 0.0),) + tuple(
            segment.center for segment in retained
        )
        normals = _open_normals(centers, minimum_point_spacing_m)
        second_normal_y = normals[1].y
        if abs(second_normal_y) > minimum_point_spacing_m:
            heading_offset_m = -centers[1].y / second_normal_y
            aligned_second_x_m = (
                centers[1].x + heading_offset_m * normals[1].x
            )
            if aligned_second_x_m > minimum_point_spacing_m:
                break
        retained.pop(0)
    raw_segments = (origin_source,) + tuple(retained)
    if len(raw_segments) < 3:
        raise ReferenceOptimizationError(
            "reference has insufficient forward heading points"
        )
    return raw_segments


def _scheduled_widths(raw_segments, section, turn_direction, config):
    scheduled = [
        [float(segment.left_width_m), float(segment.right_width_m)]
        for segment in raw_segments
    ]
    count = len(scheduled)
    if section == "near_turn" and turn_direction != 0:
        start = int(math.floor(config.near_turn_start_fraction * count))
        end = int(math.ceil(config.near_turn_end_fraction * count))
        for index in range(start, end):
            if turn_direction > 0:
                scheduled[index][0] = 0.0
            else:
                scheduled[index][1] = 0.0
    elif section == "long_straight":
        keep = int(math.floor(config.long_straight_keep_fraction * count))
        keep = max(1, keep)
        for index in range(keep, count):
            scheduled[index][0] = config.required_clearance_m
            scheduled[index][1] = config.required_clearance_m
    return tuple((left, right) for left, right in scheduled)


def prepare_reference_problem(
    local_map, config, apply_width_schedule=True
):
    """Prepare one current-scan open reference problem without history.

    ``apply_width_schedule=False`` is an internal safety-layer view of the
    same scan geometry.  It retains the measured widths so the caller can
    fall back from a paper-scheduled corridor that conflicts with immutable
    footprint clearance.  The default remains the published width schedule.
    """

    if not isinstance(local_map, CurrentScanLocalMap):
        raise ReferenceOptimizationError(
            "local map must be a CurrentScanLocalMap"
        )
    if not isinstance(config, ReferenceOptimizationConfig):
        raise ReferenceOptimizationError(
            "reference config must be ReferenceOptimizationConfig"
        )
    if not isinstance(apply_width_schedule, bool):
        raise ReferenceOptimizationError(
            "apply_width_schedule must be bool"
        )
    original_segments = tuple(local_map.segments)
    for index, segment in enumerate(original_segments):
        _validate_raw_segment(segment, index)

    raw_segments = _reference_source_segments(
        local_map, config.minimum_point_spacing_m
    )

    centers = (Point2D(0.0, 0.0),) + tuple(
        segment.center for segment in raw_segments[1:]
    )
    stations = _cumulative_stations(centers)
    if any(
        current - previous <= config.minimum_point_spacing_m
        for previous, current in zip(stations, stations[1:])
    ):
        raise ReferenceOptimizationError(
            "reference points must have finite positive spacing"
        )
    normals = _open_normals(centers, config.minimum_point_spacing_m)
    section = classify_reference_section(len(centers))
    turn_direction = _signed_turn_direction(
        centers, config.turn_direction_epsilon_rad
    )
    if apply_width_schedule:
        widths = _scheduled_widths(
            raw_segments, section, turn_direction, config
        )
    else:
        widths = tuple(
            (float(segment.left_width_m), float(segment.right_width_m))
            for segment in raw_segments
        )

    prepared_segments = tuple(
        ReferenceProblemSegment(
            s_m=station,
            center=center,
            normal=normal,
            left_width_m=width[0],
            right_width_m=width[1],
        )
        for station, center, normal, width in zip(
            stations, centers, normals, widths
        )
    )
    clearance = config.required_clearance_m
    bounds = tuple(
        (-segment.right_width_m + clearance,
         segment.left_width_m - clearance)
        for segment in prepared_segments
    )
    if any(
        not math.isfinite(lower)
        or not math.isfinite(upper)
        or lower > upper
        for lower, upper in bounds
    ):
        raise ReferenceOptimizationError(
            "scheduled corridor has infeasible vehicle clearance"
        )
    if not bounds[0][0] <= 0.0 <= bounds[0][1]:
        raise ReferenceOptimizationError(
            "origin cannot satisfy required vehicle clearance"
        )

    second_normal_y = normals[1].y
    if abs(second_normal_y) <= config.minimum_point_spacing_m:
        raise ReferenceOptimizationError(
            "reference cannot align its initial heading"
        )
    heading_offset = -centers[1].y / second_normal_y
    if not bounds[1][0] <= heading_offset <= bounds[1][1]:
        raise ReferenceOptimizationError(
            "initial heading cannot satisfy corridor clearance"
        )
    aligned_second_x = centers[1].x + heading_offset * normals[1].x
    if aligned_second_x <= config.minimum_point_spacing_m:
        raise ReferenceOptimizationError(
            "initial heading alignment is not forward"
        )

    constant, unused_offset_matrix = _curvature_surrogate(
        centers, normals, stations
    )
    del unused_offset_matrix
    centerline_cost = float(np.dot(constant, constant))
    if not math.isfinite(centerline_cost) or centerline_cost < 0.0:
        raise ReferenceOptimizationError(
            "centerline curvature cost is not finite"
        )
    return ReferenceProblem(
        segments=prepared_segments,
        section=section,
        turn_direction=turn_direction,
        required_clearance_m=clearance,
        initial_heading_offset_m=heading_offset,
        centerline_curvature_cost=centerline_cost,
        stamp_s=float(local_map.stamp_s),
        frame_id=local_map.frame_id,
    )


def _fixed_upper_curvature_band(matrix):
    size = matrix.shape[0]
    data = []
    indices = []
    indptr = [0]
    for column in range(size):
        # A three-point second-derivative stencil produces a Hessian with
        # upper bandwidth two.  Explicit zero values retain this fixed sparse
        # structure when the normals change between same-sized scans.
        for row in range(max(0, column - 2), column + 1):
            data.append(float(matrix[row, column]))
            indices.append(row)
        indptr.append(len(data))
    return sparse.csc_matrix(
        (
            np.asarray(data, dtype=float),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(size, size),
    )


def _open_polyline_curvatures(points):
    values = [0.0] * len(points)
    for index in range(1, len(points) - 1):
        first = points[index - 1]
        middle = points[index]
        last = points[index + 1]
        incoming_x = middle.x - first.x
        incoming_y = middle.y - first.y
        outgoing_x = last.x - middle.x
        outgoing_y = last.y - middle.y
        chord_x = last.x - first.x
        chord_y = last.y - first.y
        incoming_length = math.hypot(incoming_x, incoming_y)
        outgoing_length = math.hypot(outgoing_x, outgoing_y)
        chord_length = math.hypot(chord_x, chord_y)
        denominator = incoming_length * outgoing_length * chord_length
        if denominator <= 0.0 or not math.isfinite(denominator):
            raise ReferenceOptimizationError(
                "optimized reference contains a degenerate segment"
            )
        cross = incoming_x * outgoing_y - incoming_y * outgoing_x
        values[index] = 2.0 * cross / denominator
    values[0] = values[1]
    values[-1] = values[-2]
    if not all(math.isfinite(value) for value in values):
        raise ReferenceOptimizationError(
            "optimized reference curvature is non-finite"
        )
    return tuple(values)


class MinimumCurvatureOptimizer:
    """Own one persistent, same-dimension OSQP workspace."""

    def __init__(self, config):
        if not isinstance(config, ReferenceOptimizationConfig):
            raise ValueError(
                "optimizer config must be ReferenceOptimizationConfig"
            )
        if osqp.__version__ != REQUIRED_OSQP_VERSION:
            raise ReferenceOptimizationError(
                "OSQP {} is required, found {}".format(
                    REQUIRED_OSQP_VERSION, osqp.__version__
                )
            )
        self._config = config
        self._solver = None
        self._workspace_size = None
        self._workspace_generation = 0
        self._workspace_setup_count = 0
        self._last_solution = None

    @property
    def workspace_setup_count(self):
        return self._workspace_setup_count

    @property
    def workspace_identity(self):
        return self._workspace_generation

    def _discard_workspace(self):
        """Forget every solver-owned artifact after a failed solve attempt.

        OSQP may retain partially updated matrices, scaling state, and its own
        primal/dual warm-start vectors even when the Python-side last solution
        is cleared.  A failed reference must therefore invalidate the whole
        workspace, not just ``_last_solution``.
        """

        self._solver = None
        self._workspace_size = None
        self._last_solution = None

    def _build_qp(self, problem):
        points = tuple(segment.center for segment in problem.segments)
        normals = tuple(segment.normal for segment in problem.segments)
        stations = tuple(segment.s_m for segment in problem.segments)
        constant, offset_matrix = _curvature_surrogate(
            points, normals, stations
        )
        hessian = 2.0 * offset_matrix.T.dot(offset_matrix)
        hessian += 2.0 * self._config.regularization * np.eye(len(points))
        hessian = 0.5 * (hessian + hessian.T)
        gradient = 2.0 * offset_matrix.T.dot(constant)
        if not np.all(np.isfinite(hessian)) or not np.all(
            np.isfinite(gradient)
        ):
            raise ReferenceOptimizationError("QP contains non-finite values")
        try:
            minimum_eigenvalue = float(np.linalg.eigvalsh(hessian)[0])
        except np.linalg.LinAlgError as error:
            raise ReferenceOptimizationError(
                "QP PSD validation failed: {}".format(error)
            )
        if (
            not math.isfinite(minimum_eigenvalue)
            or minimum_eigenvalue < -self._config.psd_tolerance
        ):
            raise ReferenceOptimizationError(
                "QP Hessian is not positive semidefinite"
            )

        bounds = problem.offset_bounds_m
        lower = np.asarray([pair[0] for pair in bounds], dtype=float)
        upper = np.asarray([pair[1] for pair in bounds], dtype=float)
        lower[0] = 0.0
        upper[0] = 0.0
        lower[1] = problem.initial_heading_offset_m
        upper[1] = problem.initial_heading_offset_m
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ReferenceOptimizationError(
                "QP bounds contain non-finite values"
            )
        if np.any(lower > upper):
            raise ReferenceOptimizationError("QP offset bounds are infeasible")
        return (
            _fixed_upper_curvature_band(hessian),
            np.asarray(gradient, dtype=float),
            sparse.eye(len(points), format="csc", dtype=float),
            lower,
            upper,
            constant,
            offset_matrix,
        )

    def _setup_or_update(self, p_matrix, gradient, a_matrix, lower, upper):
        size = len(gradient)
        reused = self._solver is not None and self._workspace_size == size
        bound_arguments = {"l": lower, "u": upper}
        if reused:
            self._solver.update(
                Px=p_matrix.data,
                q=gradient,
                **bound_arguments
            )
            if self._last_solution is not None:
                self._solver.warm_start(x=self._last_solution)
            return True

        self._solver = osqp.OSQP()
        self._solver.setup(
            P=p_matrix,
            q=gradient,
            A=a_matrix,
            verbose=False,
            warm_start=True,
            polish=False,
            eps_abs=self._config.solver_absolute_tolerance,
            eps_rel=self._config.solver_relative_tolerance,
            max_iter=int(self._config.solver_maximum_iterations),
            time_limit=self._config.solver_time_limit_s,
            scaled_termination=True,
            **bound_arguments
        )
        self._workspace_size = size
        self._workspace_generation += 1
        self._workspace_setup_count += 1
        self._last_solution = None
        return False

    def solve(self, problem):
        """Solve once, discarding the complete workspace on every failure."""

        try:
            return self._solve_once(problem)
        except Exception:
            self._discard_workspace()
            raise

    def _solve_once(self, problem):
        """Solve one validated problem or raise without returning a path."""

        if not isinstance(problem, ReferenceProblem):
            raise ReferenceOptimizationError(
                "optimizer input must be a ReferenceProblem"
            )
        if not math.isclose(
            problem.required_clearance_m,
            self._config.required_clearance_m,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ReferenceOptimizationError(
                "optimizer and problem clearance configurations differ"
            )
        (
            p_matrix,
            gradient,
            a_matrix,
            lower,
            upper,
            constant,
            offset_matrix,
        ) = self._build_qp(problem)
        try:
            reused = self._setup_or_update(
                p_matrix, gradient, a_matrix, lower, upper
            )
        except Exception as error:
            raise ReferenceOptimizationError(
                "OSQP workspace preparation failed: {}".format(error)
            )
        try:
            solver_result = self._solver.solve()
        except Exception as error:
            raise ReferenceOptimizationError(
                "OSQP solve failed: {}".format(error)
            )
        try:
            status = str(solver_result.info.status).strip().lower()
        except AttributeError:
            raise ReferenceOptimizationError("OSQP returned no solver status")
        if status not in _ACCEPTED_SOLVER_STATUSES:
            raise ReferenceOptimizationError(
                "unaccepted solver status: {}".format(status or "missing")
            )
        try:
            raw_offsets = np.asarray(solver_result.x, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            raise ReferenceOptimizationError("solver offsets are malformed")
        size = len(problem.segments)
        if raw_offsets.shape != (size,):
            raise ReferenceOptimizationError("solver offset count is invalid")
        if not np.all(np.isfinite(raw_offsets)):
            raise ReferenceOptimizationError(
                "solver returned non-finite offsets"
            )
        tolerance = self._config.solution_bound_tolerance_m
        if np.any(raw_offsets < lower - tolerance) or np.any(
            raw_offsets > upper + tolerance
        ):
            raise ReferenceOptimizationError(
                "solver violated reference bounds"
            )
        offsets = np.minimum(np.maximum(raw_offsets, lower), upper)
        self._last_solution = offsets.copy()

        centers = tuple(segment.center for segment in problem.segments)
        normals = tuple(segment.normal for segment in problem.segments)
        points = tuple(
            Point2D(
                center.x + float(offset) * normal.x,
                center.y + float(offset) * normal.y,
            )
            for center, normal, offset in zip(centers, normals, offsets)
        )
        stations = _cumulative_stations(points)
        if any(
            current - previous <= self._config.minimum_point_spacing_m
            for previous, current in zip(stations, stations[1:])
        ):
            raise ReferenceOptimizationError(
                "optimized reference contains non-increasing arc length"
            )
        residual = constant + offset_matrix.dot(offsets)
        curvature_cost = float(np.dot(residual, residual))
        try:
            objective = float(solver_result.info.obj_val)
            iterations = int(solver_result.info.iter)
        except (AttributeError, TypeError, ValueError, OverflowError):
            raise ReferenceOptimizationError(
                "solver diagnostics are malformed"
            )
        if (
            not math.isfinite(curvature_cost)
            or curvature_cost < 0.0
            or not math.isfinite(objective)
            or iterations < 0
        ):
            raise ReferenceOptimizationError(
                "solver diagnostics contain non-finite values"
            )
        curvatures = _open_polyline_curvatures(points)
        return OptimizedReference(
            points=points,
            s_m=stations,
            curvatures_inv_m=curvatures,
            offsets_m=tuple(float(value) for value in offsets),
            offset_bounds_m=problem.offset_bounds_m,
            normals=normals,
            curvature_cost=curvature_cost,
            centerline_curvature_cost=problem.centerline_curvature_cost,
            status=status,
            section=problem.section,
            iterations=iterations,
            objective=objective,
            regularizer=self._config.regularization,
            workspace_reused=reused,
            solver_version=osqp.__version__,
            stamp_s=problem.stamp_s,
            frame_id=problem.frame_id,
        )
