"""Fixed-threshold committed-reference lifecycle from the 2025 RHP paper.

The manager owns only a trajectory and relative odometry poses.  Fresh paths
are continuously admissibility-checked, but replace a usable committed path
only at the published progress/displacement conditions.  Scan-consistency or
other adaptive handoff logic deliberately does not belong in this baseline.
"""

import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import Optional, Sequence, Tuple

from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample
from vda_rhp_core.se2 import (
    OdomPose2D,
    transform_trajectory_between_vehicle_frames,
    wrap_yaw,
)


_BASE_FRAME = "base_link"
_PROGRESS_THRESHOLD = 0.325
_DISPLACEMENT_THRESHOLD_M = 2.5
_GEOMETRY_EPSILON_M = 1.0e-9
_TIME_EPSILON_S = 1.0e-9
_INTERSECTION_EPSILON_M = 1.0e-9
_TERMINAL_SPEED_EPSILON_MPS = 1.0e-9
DEFAULT_ODOM_POSITION_TOLERANCE_M = 0.10
_DECISION_REASONS = frozenset(
    (
        "initial",
        "progress",
        "displacement",
        "adaptive",
        "visibility",
        "recovery",
        "exhausted",
        "reused",
        "fallback",
    )
)


def _is_finite_number(value: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _require_nonnegative(description: str, value: float) -> None:
    if not _is_finite_number(value):
        raise ValueError("{} must be finite".format(description))
    if value < 0.0:
        raise ValueError("{} must be non-negative".format(description))


def _require_positive(description: str, value: float) -> None:
    _require_nonnegative(description, value)
    if value <= 0.0:
        raise ValueError("{} must be positive".format(description))


def maximum_ackermann_yaw_rate_radps(
    maximum_speed_mps: float,
    maximum_steering_angle_rad: float,
    wheelbase_m: float,
) -> float:
    """Return the contract-bounded kinematic bicycle yaw-rate limit."""

    _require_positive("maximum speed", maximum_speed_mps)
    _require_positive("maximum steering angle", maximum_steering_angle_rad)
    _require_positive("wheelbase", wheelbase_m)
    if maximum_steering_angle_rad >= 0.5 * math.pi:
        raise ValueError("maximum steering angle must be less than pi/2")
    return (
        maximum_speed_mps
        * math.tan(maximum_steering_angle_rad)
        / wheelbase_m
    )


DEFAULT_MAXIMUM_ODOM_YAW_RATE_RADPS = maximum_ackermann_yaw_rate_radps(
    5.0,
    0.42,
    0.25,
)


def reference_stamp_is_admissible(
    reference_stamp_s: float,
    pose_stamp_s: float,
    maximum_age_s: float,
) -> bool:
    """Use the manager's exact time semantics at every admission boundary."""

    _require_nonnegative("maximum reference age", maximum_age_s)
    if not all(
        _is_finite_number(value)
        for value in (reference_stamp_s, pose_stamp_s)
    ):
        return False
    if reference_stamp_s < 0.0 or pose_stamp_s < 0.0:
        return False
    age_s = pose_stamp_s - reference_stamp_s
    return (
        age_s >= -_TIME_EPSILON_S
        and age_s <= maximum_age_s + _TIME_EPSILON_S
    )


def odom_transition_is_continuous(
    previous_pose: Optional[OdomPose2D],
    current_pose: OdomPose2D,
    *,
    maximum_step_distance_m: float,
    maximum_step_yaw_rad: float,
    maximum_step_time_s: float,
    maximum_speed_mps: float,
    maximum_yaw_rate_radps: float,
    position_tolerance_m: float = DEFAULT_ODOM_POSITION_TOLERANCE_M,
) -> bool:
    """Reject rollback, teleportation, and hardware-impossible odometry.

    Translation and yaw envelopes grow with source-stamp ``dt`` so dropped
    DDS samples do not look like discontinuities.  A small absolute position
    tolerance admits localization quantization, but cannot hide a short-``dt``
    jump.  The yaw-rate bound comes from the vehicle contract's Ackermann
    speed, steering-angle, and wheelbase limits.
    """

    _require_positive("maximum odometry step distance", maximum_step_distance_m)
    _require_positive("maximum odometry step yaw", maximum_step_yaw_rad)
    _require_positive("maximum odometry step time", maximum_step_time_s)
    _require_positive("maximum odometry speed", maximum_speed_mps)
    _require_positive("maximum odometry yaw rate", maximum_yaw_rate_radps)
    _require_nonnegative("odometry position tolerance", position_tolerance_m)

    def pose_is_valid(pose: object) -> bool:
        if not isinstance(pose, OdomPose2D):
            return False
        values = (pose.x_m, pose.y_m, pose.yaw_rad, pose.stamp_s)
        return (
            all(_is_finite_number(value) for value in values)
            and pose.stamp_s >= 0.0
        )

    if not pose_is_valid(current_pose):
        return False
    if previous_pose is None:
        return True
    if not pose_is_valid(previous_pose):
        return False
    if current_pose.stamp_s + _TIME_EPSILON_S < previous_pose.stamp_s:
        return False

    step_time_s = current_pose.stamp_s - previous_pose.stamp_s
    translation_m = math.hypot(
        current_pose.x_m - previous_pose.x_m,
        current_pose.y_m - previous_pose.y_m,
    )
    yaw_step_rad = abs(wrap_yaw(current_pose.yaw_rad - previous_pose.yaw_rad))
    if (
        step_time_s > maximum_step_time_s + _TIME_EPSILON_S
        or translation_m > maximum_step_distance_m + _GEOMETRY_EPSILON_M
        or yaw_step_rad > maximum_step_yaw_rad + _GEOMETRY_EPSILON_M
    ):
        return False
    if abs(step_time_s) <= _TIME_EPSILON_S:
        return (
            translation_m <= _GEOMETRY_EPSILON_M
            and yaw_step_rad <= _GEOMETRY_EPSILON_M
        )
    maximum_translation_m = (
        maximum_speed_mps * step_time_s + position_tolerance_m
    )
    maximum_yaw_step_rad = maximum_yaw_rate_radps * step_time_s
    return (
        translation_m <= maximum_translation_m + _GEOMETRY_EPSILON_M
        and yaw_step_rad <= maximum_yaw_step_rad + _GEOMETRY_EPSILON_M
    )


@dataclass(frozen=True)
class CommittedReferenceDecision:
    """One immutable handoff decision; distance-valued fields use metres."""

    trajectory: Optional[Trajectory]
    switched: bool
    reason: str
    progress: float
    displacement: float
    position_discontinuity: float

    def __post_init__(self) -> None:
        if self.trajectory is not None and not isinstance(self.trajectory, Trajectory):
            raise ValueError("decision trajectory must be a Trajectory or None")
        if not isinstance(self.switched, bool):
            raise ValueError("decision switched flag must be bool")
        if self.reason not in _DECISION_REASONS:
            raise ValueError("unsupported committed-reference decision reason")
        _require_nonnegative("decision progress", self.progress)
        _require_nonnegative("decision displacement", self.displacement)
        _require_nonnegative(
            "decision position discontinuity", self.position_discontinuity
        )
        if self.progress > 1.0 + _GEOMETRY_EPSILON_M:
            raise ValueError("decision progress must be in [0, 1]")
        if self.switched and self.trajectory is None:
            raise ValueError("a switched decision requires a trajectory")


@dataclass(frozen=True)
class _Projection:
    station_m: float
    point: Point2D


@dataclass(frozen=True)
class _ValidatedTrajectory:
    trajectory: Trajectory
    cumulative_m: Tuple[float, ...]
    total_length_m: float
    projection: _Projection


@dataclass(frozen=True)
class _CommitState:
    trajectory: Trajectory
    commit_pose_odom: OdomPose2D
    cumulative_m: Tuple[float, ...]
    total_length_m: float
    last_projection_station_m: float


def _trajectory_points(trajectory: Trajectory) -> Tuple[Point2D, ...]:
    return tuple(Point2D(sample.x_m, sample.y_m) for sample in trajectory.samples)


def _cumulative_lengths(points: Sequence[Point2D]) -> Tuple[Tuple[float, ...], float]:
    cumulative_m = [0.0]
    for start, end in zip(points, points[1:]):
        segment_length_m = math.hypot(end.x - start.x, end.y - start.y)
        if (
            not math.isfinite(segment_length_m)
            or segment_length_m <= _GEOMETRY_EPSILON_M
        ):
            raise ValueError("trajectory must have finite nonzero geometric segments")
        cumulative_m.append(cumulative_m[-1] + segment_length_m)
    return tuple(cumulative_m), cumulative_m[-1]


def _project_origin_monotonically(
    points: Sequence[Point2D],
    cumulative_m: Sequence[float],
    minimum_station_m: float,
) -> _Projection:
    best_distance_squared_m2 = math.inf
    best_station_m = minimum_station_m
    best_point = points[-1]

    for index, (start, end) in enumerate(zip(points, points[1:])):
        segment_start_m = cumulative_m[index]
        segment_end_m = cumulative_m[index + 1]
        if segment_end_m + _GEOMETRY_EPSILON_M < minimum_station_m:
            continue

        dx_m = end.x - start.x
        dy_m = end.y - start.y
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        fraction = -(start.x * dx_m + start.y * dy_m) / length_squared_m2
        fraction = min(1.0, max(0.0, fraction))

        minimum_fraction = max(
            0.0,
            (minimum_station_m - segment_start_m) / (segment_end_m - segment_start_m),
        )
        fraction = max(fraction, min(1.0, minimum_fraction))
        projected_x_m = start.x + fraction * dx_m
        projected_y_m = start.y + fraction * dy_m
        distance_squared_m2 = (
            projected_x_m * projected_x_m + projected_y_m * projected_y_m
        )
        station_m = segment_start_m + fraction * (segment_end_m - segment_start_m)

        # Appendix A leaves exact-distance ties unspecified.  The baseline uses
        # the later open-polyline station so a self-intersection cannot select a
        # branch behind the vehicle.  The minimum station enforces monotonicity.
        if (
            distance_squared_m2 < best_distance_squared_m2
            or (
                math.isclose(
                    distance_squared_m2,
                    best_distance_squared_m2,
                    rel_tol=0.0,
                    abs_tol=1.0e-15,
                )
                and station_m > best_station_m
            )
        ):
            best_distance_squared_m2 = distance_squared_m2
            best_station_m = station_m
            best_point = Point2D(projected_x_m, projected_y_m)

    return _Projection(best_station_m, best_point)


def _remaining_sample_count(
    cumulative_m: Sequence[float], projection_station_m: float
) -> int:
    return sum(
        station_m + _GEOMETRY_EPSILON_M >= projection_station_m
        for station_m in cumulative_m
    )


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> bool:
    if abs(_cross(bx - ax, by - ay, px - ax, py - ay)) > (
        _INTERSECTION_EPSILON_M
    ):
        return False
    return (
        min(ax, bx) - _INTERSECTION_EPSILON_M
        <= px
        <= max(ax, bx) + _INTERSECTION_EPSILON_M
        and min(ay, by) - _INTERSECTION_EPSILON_M
        <= py
        <= max(ay, by) + _INTERSECTION_EPSILON_M
    )


def _segments_intersect(
    first_start: Point2D,
    first_end: Point2D,
    second_start: Point2D,
    second_end: Point2D,
) -> bool:
    first_dx = first_end.x - first_start.x
    first_dy = first_end.y - first_start.y
    second_dx = second_end.x - second_start.x
    second_dy = second_end.y - second_start.y
    first_sides = (
        _cross(
            first_dx,
            first_dy,
            second_start.x - first_start.x,
            second_start.y - first_start.y,
        ),
        _cross(
            first_dx,
            first_dy,
            second_end.x - first_start.x,
            second_end.y - first_start.y,
        ),
    )
    second_sides = (
        _cross(
            second_dx,
            second_dy,
            first_start.x - second_start.x,
            first_start.y - second_start.y,
        ),
        _cross(
            second_dx,
            second_dy,
            first_end.x - second_start.x,
            first_end.y - second_start.y,
        ),
    )
    if (
        first_sides[0] * first_sides[1]
        < -_INTERSECTION_EPSILON_M**2
        and second_sides[0] * second_sides[1]
        < -_INTERSECTION_EPSILON_M**2
    ):
        return True
    return any(
        (
            abs(first_sides[0]) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                second_start.x,
                second_start.y,
                first_start.x,
                first_start.y,
                first_end.x,
                first_end.y,
            ),
            abs(first_sides[1]) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                second_end.x,
                second_end.y,
                first_start.x,
                first_start.y,
                first_end.x,
                first_end.y,
            ),
            abs(second_sides[0]) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                first_start.x,
                first_start.y,
                second_start.x,
                second_start.y,
                second_end.x,
                second_end.y,
            ),
            abs(second_sides[1]) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                first_end.x,
                first_end.y,
                second_start.x,
                second_start.y,
                second_end.x,
                second_end.y,
            ),
        )
    )


def _has_nonadjacent_intersection(points: Sequence[Point2D]) -> bool:
    for first_index in range(len(points) - 1):
        for second_index in range(first_index + 2, len(points) - 1):
            if _segments_intersect(
                points[first_index],
                points[first_index + 1],
                points[second_index],
                points[second_index + 1],
            ):
                return True
    return False


def _finite_trajectory_structure(trajectory: Trajectory) -> bool:
    aggregate_values = (
        trajectory.minimum_clearance_m,
        trajectory.cost,
        trajectory.reference_stamp_s,
    )
    if not all(_is_finite_number(value) for value in aggregate_values):
        return False
    if any(value < 0.0 for value in aggregate_values):
        return False
    if not isinstance(trajectory.frame_id, str) or not trajectory.frame_id.strip():
        return False
    if len(trajectory.samples) < 2:
        return False

    previous_station_m = None
    previous_sample = None
    for sample in trajectory.samples:
        if not isinstance(sample, TrajectorySample):
            return False
        values = (
            sample.s_m,
            sample.x_m,
            sample.y_m,
            sample.yaw_rad,
            sample.curvature_inv_m,
            sample.speed_mps,
        )
        if not all(_is_finite_number(value) for value in values):
            return False
        if sample.s_m < 0.0 or sample.speed_mps < 0.0:
            return False
        if previous_station_m is not None and sample.s_m <= previous_station_m:
            return False
        if previous_sample is not None:
            geometric_step_m = math.hypot(
                sample.x_m - previous_sample.x_m,
                sample.y_m - previous_sample.y_m,
            )
            if not math.isclose(
                sample.s_m - previous_sample.s_m,
                geometric_step_m,
                rel_tol=1.0e-3,
                abs_tol=1.0e-6,
            ):
                return False
        previous_station_m = sample.s_m
        previous_sample = sample
    return not _has_nonadjacent_intersection(
        _trajectory_points(trajectory)
    )


class CommittedReferenceManager:
    """Own and transport one fixed-threshold committed local trajectory."""

    def __init__(
        self,
        minimum_remaining_distance_m: float = 0.5,
        minimum_terminal_stop_remaining_distance_m: float = 0.15,
        maximum_candidate_age_s: float = 0.25,
        maximum_odom_step_distance_m: float = 3.0,
        maximum_odom_step_yaw_rad: float = 0.75,
        maximum_odom_step_time_s: float = 1.5,
        maximum_odom_speed_mps: float = 5.0,
        maximum_odom_yaw_rate_radps: float = (
            DEFAULT_MAXIMUM_ODOM_YAW_RATE_RADPS
        ),
        odom_position_tolerance_m: float = (
            DEFAULT_ODOM_POSITION_TOLERANCE_M
        ),
    ) -> None:
        _require_positive(
            "minimum remaining distance", minimum_remaining_distance_m
        )
        _require_positive(
            "minimum terminal-stop remaining distance",
            minimum_terminal_stop_remaining_distance_m,
        )
        if (
            minimum_terminal_stop_remaining_distance_m
            > minimum_remaining_distance_m
        ):
            raise ValueError(
                "terminal-stop remaining distance must not exceed the "
                "normal remaining distance"
            )
        _require_nonnegative("maximum candidate age", maximum_candidate_age_s)
        _require_positive(
            "maximum odometry step distance", maximum_odom_step_distance_m
        )
        _require_positive(
            "maximum odometry step yaw", maximum_odom_step_yaw_rad
        )
        _require_positive(
            "maximum odometry step time", maximum_odom_step_time_s
        )
        _require_positive("maximum odometry speed", maximum_odom_speed_mps)
        _require_positive(
            "maximum odometry yaw rate", maximum_odom_yaw_rate_radps
        )
        _require_nonnegative(
            "odometry position tolerance", odom_position_tolerance_m
        )
        self._minimum_remaining_distance_m = minimum_remaining_distance_m
        self._minimum_terminal_stop_remaining_distance_m = (
            minimum_terminal_stop_remaining_distance_m
        )
        self._maximum_candidate_age_s = maximum_candidate_age_s
        self._maximum_odom_step_distance_m = maximum_odom_step_distance_m
        self._maximum_odom_step_yaw_rad = maximum_odom_step_yaw_rad
        self._maximum_odom_step_time_s = maximum_odom_step_time_s
        self._maximum_odom_speed_mps = maximum_odom_speed_mps
        self._maximum_odom_yaw_rate_radps = maximum_odom_yaw_rate_radps
        self._odom_position_tolerance_m = odom_position_tolerance_m
        self._state = None  # type: Optional[_CommitState]
        self._last_odom_pose = None  # type: Optional[OdomPose2D]

    @property
    def has_commit(self) -> bool:
        """Whether the manager currently owns a potentially reusable commit."""

        return self._state is not None

    def invalidate(self) -> None:
        """Atomically revoke the commit and all odometry continuity state."""

        self._state = None
        self._last_odom_pose = None

    def _pose_is_valid(self, pose: OdomPose2D) -> bool:
        if not isinstance(pose, OdomPose2D):
            return False
        values = (pose.x_m, pose.y_m, pose.yaw_rad, pose.stamp_s)
        return all(_is_finite_number(value) for value in values) and pose.stamp_s >= 0.0

    def _odom_is_continuous(self, pose: OdomPose2D) -> bool:
        return odom_transition_is_continuous(
            self._last_odom_pose,
            pose,
            maximum_step_distance_m=self._maximum_odom_step_distance_m,
            maximum_step_yaw_rad=self._maximum_odom_step_yaw_rad,
            maximum_step_time_s=self._maximum_odom_step_time_s,
            maximum_speed_mps=self._maximum_odom_speed_mps,
            maximum_yaw_rate_radps=self._maximum_odom_yaw_rate_radps,
            position_tolerance_m=self._odom_position_tolerance_m,
        )

    def _validate_candidate(
        self, candidate: Optional[Trajectory], current_pose: OdomPose2D
    ) -> Optional[_ValidatedTrajectory]:
        if not isinstance(candidate, Trajectory):
            return None
        try:
            if not _finite_trajectory_structure(candidate):
                return None
            if candidate.frame_id != _BASE_FRAME:
                return None
            if not reference_stamp_is_admissible(
                candidate.reference_stamp_s,
                current_pose.stamp_s,
                self._maximum_candidate_age_s,
            ):
                return None

            points = _trajectory_points(candidate)
            cumulative_m, total_length_m = _cumulative_lengths(points)
            projection = _project_origin_monotonically(points, cumulative_m, 0.0)
            if not self._has_sufficient_remaining(
                cumulative_m,
                total_length_m,
                projection.station_m,
                candidate,
            ):
                return None
            return _ValidatedTrajectory(
                candidate, cumulative_m, total_length_m, projection
            )
        except (AttributeError, OverflowError, TypeError, ValueError):
            return None

    def _has_sufficient_remaining(
        self,
        cumulative_m: Sequence[float],
        total_length_m: float,
        projection_station_m: float,
        trajectory: Trajectory,
        *,
        allow_tracker_terminal_hold: bool = False,
    ) -> bool:
        if not isinstance(trajectory, Trajectory) or not trajectory.samples:
            return False
        if not isinstance(allow_tracker_terminal_hold, bool):
            return False
        minimum_remaining_distance_m = self._minimum_remaining_distance_m
        minimum_remaining_sample_count = 2
        if (
            allow_tracker_terminal_hold
            or trajectory.samples[-1].speed_mps
            <= _TERMINAL_SPEED_EPSILON_MPS
        ):
            # A current-scan validated terminal-stop prefix may be consumed
            # down to the tracker's own spatial floor.  The tracker separately
            # proves that the current speed can stop inside the actual
            # remaining arc before issuing every command.
            minimum_remaining_distance_m = (
                self._minimum_terminal_stop_remaining_distance_m
            )
            # Once the projection enters the final geometric segment, the
            # terminal point is the only original knot ahead.  The current
            # projection supplies the other endpoint implicitly, and the MPC
            # deliberately holds the verified terminal pose for the rest of
            # N=5.  Requiring two *original* knots here would revoke exactly
            # the terminal-stop behavior before it can brake to the endpoint.
            minimum_remaining_sample_count = 1
        remaining_distance_m = total_length_m - projection_station_m
        return (
            remaining_distance_m + _GEOMETRY_EPSILON_M
            >= minimum_remaining_distance_m
            and _remaining_sample_count(cumulative_m, projection_station_m)
            >= minimum_remaining_sample_count
        )

    def _fallback(
        self, progress: float = 0.0, displacement_m: float = 0.0
    ) -> CommittedReferenceDecision:
        return CommittedReferenceDecision(
            None,
            False,
            "fallback",
            max(0.0, min(1.0, progress)),
            max(0.0, displacement_m),
            0.0,
        )

    def _commit_initial(
        self, candidate: _ValidatedTrajectory, current_pose: OdomPose2D
    ) -> CommittedReferenceDecision:
        self._state = _CommitState(
            candidate.trajectory,
            current_pose,
            candidate.cumulative_m,
            candidate.total_length_m,
            candidate.projection.station_m,
        )
        progress = candidate.projection.station_m / candidate.total_length_m
        return CommittedReferenceDecision(
            candidate.trajectory,
            True,
            "initial",
            progress,
            0.0,
            0.0,
        )

    def commit_fresh_for_adaptive(
        self,
        current_pose_odom: OdomPose2D,
        fresh_candidate: Trajectory,
    ) -> CommittedReferenceDecision:
        """Atomically replace a usable commit after an external early gate.

        This is deliberately separate from :meth:`update`: calling it cannot
        alter the paper's fixed ``0.325``/``> 2.5 m`` decisions.  The caller
        must first run ``update`` for this exact odometry sample, then present
        a candidate which passes the same frame, age, geometry, and remaining
        support checks as a baseline commit.  Invalid requests raise without
        modifying either the stored commit or the last accepted odometry.
        """

        if not self._pose_is_valid(current_pose_odom):
            raise ValueError("adaptive commit pose is invalid")
        last_pose = self._last_odom_pose
        if last_pose is None or current_pose_odom != last_pose:
            raise ValueError(
                "adaptive commit requires the current processed odometry sample"
            )
        state = self._state
        if state is None:
            raise ValueError("adaptive commit requires a usable existing commit")

        candidate = self._validate_candidate(
            fresh_candidate, current_pose_odom
        )
        if candidate is None:
            raise ValueError("adaptive candidate is not admissible")

        displacement_m = math.hypot(
            current_pose_odom.x_m - state.commit_pose_odom.x_m,
            current_pose_odom.y_m - state.commit_pose_odom.y_m,
        )
        try:
            transformed = transform_trajectory_between_vehicle_frames(
                state.trajectory, state.commit_pose_odom, current_pose_odom
            )
            projection = _project_origin_monotonically(
                _trajectory_points(transformed),
                state.cumulative_m,
                state.last_projection_station_m,
            )
        except (AttributeError, OverflowError, TypeError, ValueError) as error:
            raise ValueError(
                "adaptive existing commit cannot be transported"
            ) from error
        if not self._has_sufficient_remaining(
            state.cumulative_m,
            state.total_length_m,
            projection.station_m,
            state.trajectory,
            allow_tracker_terminal_hold=True,
        ):
            raise ValueError("adaptive existing commit is no longer usable")

        progress = min(1.0, projection.station_m / state.total_length_m)
        discontinuity_m = math.hypot(
            candidate.projection.point.x - projection.point.x,
            candidate.projection.point.y - projection.point.y,
        )
        replacement = _CommitState(
            candidate.trajectory,
            current_pose_odom,
            candidate.cumulative_m,
            candidate.total_length_m,
            candidate.projection.station_m,
        )

        # The only mutation is intentionally last, after every validation and
        # discontinuity calculation above has succeeded.
        self._state = replacement
        return CommittedReferenceDecision(
            candidate.trajectory,
            True,
            "adaptive",
            progress,
            displacement_m,
            discontinuity_m,
        )

    def update(
        self,
        current_pose_odom: OdomPose2D,
        fresh_candidate: Optional[Trajectory],
        *,
        terminal_safety_handoff: bool = False,
    ) -> CommittedReferenceDecision:
        """Update the lifecycle and return a current-vehicle-frame reference.

        ``fresh_candidate`` must be a recent ``base_link`` trajectory generated
        in ``current_pose_odom``.  Invalid inputs never replace stored state.
        Odometry discontinuity invalidates the commit itself because its frame
        transport can no longer be trusted.
        """

        if not isinstance(terminal_safety_handoff, bool):
            raise ValueError("terminal safety handoff flag must be bool")
        if not self._pose_is_valid(current_pose_odom):
            self._state = None
            self._last_odom_pose = None
            return self._fallback()
        if not self._odom_is_continuous(current_pose_odom):
            self._state = None
            self._last_odom_pose = current_pose_odom
            return self._fallback()
        self._last_odom_pose = current_pose_odom

        candidate = self._validate_candidate(fresh_candidate, current_pose_odom)
        if self._state is None:
            if candidate is None:
                return self._fallback()
            return self._commit_initial(candidate, current_pose_odom)

        state = self._state
        displacement_m = math.hypot(
            current_pose_odom.x_m - state.commit_pose_odom.x_m,
            current_pose_odom.y_m - state.commit_pose_odom.y_m,
        )
        try:
            transformed = transform_trajectory_between_vehicle_frames(
                state.trajectory, state.commit_pose_odom, current_pose_odom
            )
            transformed_points = _trajectory_points(transformed)
            projection = _project_origin_monotonically(
                transformed_points,
                state.cumulative_m,
                state.last_projection_station_m,
            )
        except (AttributeError, OverflowError, TypeError, ValueError):
            self._state = None
            return self._fallback(displacement_m=displacement_m)

        progress = min(1.0, projection.station_m / state.total_length_m)
        commit_is_usable = self._has_sufficient_remaining(
            state.cumulative_m,
            state.total_length_m,
            projection.station_m,
            state.trajectory,
        )
        commit_is_trackable = self._has_sufficient_remaining(
            state.cumulative_m,
            state.total_length_m,
            projection.station_m,
            state.trajectory,
            allow_tracker_terminal_hold=True,
        )
        remaining_distance_m = state.total_length_m - projection.station_m
        self._state = replace(state, last_projection_station_m=projection.station_m)

        terminal_safety_ready = False
        if terminal_safety_handoff and candidate is not None:
            if (
                candidate.trajectory.samples[-1].speed_mps
                > _TERMINAL_SPEED_EPSILON_MPS
            ):
                raise ValueError(
                    "terminal safety handoff requires a zero-speed endpoint"
                )
            candidate_remaining_distance_m = (
                candidate.total_length_m - candidate.projection.station_m
            )
            # Do not let a transient short prefix replace metres of still
            # usable committed path.  Enter the mandatory handoff window only
            # when the old path is within one terminal-tracker spatial floor
            # of either its normal lifecycle floor or the fresh proved stop.
            # This retains the braking opportunity observed one control frame
            # before exhaustion without causing visibility-limited early stops
            # on an otherwise healthy reference.
            terminal_safety_window_m = max(
                self._minimum_remaining_distance_m,
                candidate_remaining_distance_m,
            ) + self._minimum_terminal_stop_remaining_distance_m
            terminal_safety_ready = (
                remaining_distance_m
                <= terminal_safety_window_m + _GEOMETRY_EPSILON_M
            )

        recovering_from_terminal_stop = bool(
            candidate is not None
            and state.trajectory.samples[-1].speed_mps
            <= _TERMINAL_SPEED_EPSILON_MPS
            and candidate.trajectory.samples[-1].speed_mps
            > _TERMINAL_SPEED_EPSILON_MPS
        )

        trigger_reason = None
        if progress >= _PROGRESS_THRESHOLD:
            trigger_reason = "progress"
        elif displacement_m > _DISPLACEMENT_THRESHOLD_M:
            trigger_reason = "displacement"
        elif recovering_from_terminal_stop:
            # A visibility-limited zero-speed prefix is a temporary safety
            # commit.  As soon as one current scan proves a normal continuation
            # through the complete contract, resume it instead of consuming the
            # short stop prefix until the paper progress threshold.
            trigger_reason = "recovery"
        elif terminal_safety_ready:
            # A full fresh path has failed the current-scan safety contract,
            # while this explicitly marked prefix has proved a complete stop
            # inside the visible safe arc.  Retaining an older non-terminal
            # reference until the fixed progress threshold can consume that
            # braking margin and strand the vehicle between commits.  This
            # mandatory safety handoff is intentionally distinct from the
            # optional scan-consistency adaptive gate.
            trigger_reason = "visibility"

        if trigger_reason is not None and candidate is not None:
            discontinuity_m = math.hypot(
                candidate.projection.point.x - projection.point.x,
                candidate.projection.point.y - projection.point.y,
            )
            self._state = _CommitState(
                candidate.trajectory,
                current_pose_odom,
                candidate.cumulative_m,
                candidate.total_length_m,
                candidate.projection.station_m,
            )
            return CommittedReferenceDecision(
                candidate.trajectory,
                True,
                trigger_reason,
                progress,
                displacement_m,
                discontinuity_m,
            )

        if not commit_is_usable and candidate is not None:
            # The paper's progress/displacement thresholds control early
            # replacement while an old reference remains usable.  They must
            # not discard a fully validated fresh trajectory after the old
            # one has fallen below the immutable remaining-distance gate.
            # This is an exhaustion recovery, not an adaptive early handoff.
            discontinuity_m = math.hypot(
                candidate.projection.point.x - projection.point.x,
                candidate.projection.point.y - projection.point.y,
            )
            self._state = _CommitState(
                candidate.trajectory,
                current_pose_odom,
                candidate.cumulative_m,
                candidate.total_length_m,
                candidate.projection.station_m,
            )
            return CommittedReferenceDecision(
                candidate.trajectory,
                True,
                "exhausted",
                progress,
                displacement_m,
                discontinuity_m,
            )

        if commit_is_trackable:
            reason = "reused" if candidate is not None else "fallback"
            return CommittedReferenceDecision(
                transformed,
                False,
                reason,
                progress,
                displacement_m,
                0.0,
            )

        self._state = None
        return self._fallback(progress, displacement_m)
