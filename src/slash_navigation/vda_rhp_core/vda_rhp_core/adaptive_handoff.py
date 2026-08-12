"""Scan-consistency evidence gate for an optional early trajectory handoff.

This ROS-free module does not own a committed trajectory and cannot replace
one.  It emits only an auditable recommendation to switch early.  The 2025
paper's mandatory ``progress >= 0.325`` or ``displacement > 2.5 m`` lifecycle
therefore remains exclusively in :mod:`vda_rhp_core.committed_reference`.

Both references and the current-scan corridor must already be expressed in
``base_link``.  At stations shared by all three inputs, the implementation
projects the committed-to-fresh displacement onto the fresh reference normal.
It normalizes that displacement by the smaller observed boundary room after
subtracting the frozen 0.145 m vehicle half-width and 0.43 m footprint
clearance.  A linear P90 is used so one terminal interpolation sample cannot
silently turn the proposal into a maximum-error trigger.
"""

import bisect
import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional, Sequence, Tuple

from vda_rhp_core.models import Trajectory, TrajectorySample
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment


BASE_FRAME = "base_link"
VEHICLE_HALF_WIDTH_M = 0.145
MINIMUM_FOOTPRINT_CLEARANCE_M = 0.43
DEFAULT_MINIMUM_FRESH_CLEARANCE_M = 0.53
PAPER_FIXED_PROGRESS_THRESHOLD = 0.325
DEFAULT_MINIMUM_COMMITTED_PROGRESS = 0.30
MINIMUM_EARLY_HANDOFF_POINT_COUNT = 10

_WIDTH_EPSILON_M = 1.0e-9
_TIME_EPSILON_S = 1.0e-9
_STATION_EPSILON_M = 1.0e-9
_ARC_LENGTH_ABSOLUTE_TOLERANCE_M = 1.0e-6
_ARC_LENGTH_RELATIVE_TOLERANCE = 1.0e-6
_PROJECTION_DISTANCE_TOLERANCE_M = 1.0e-6
_INTERSECTION_EPSILON_M = 1.0e-9
_REASONS = frozenset(
    (
        "triggered",
        "consistency_pending",
        "below_threshold",
        "minimum_hold",
        "minimum_progress",
        "fresh_infeasible",
        "insufficient_clearance",
        "frame_mismatch",
        "source_stamp_mismatch",
        "insufficient_overlap",
        "corridor_too_narrow",
        "invalid_trajectory",
        "invalid_corridor",
        "ambiguous_projection",
        "non_monotonic_projection",
        "non_finite",
        "non_monotonic_time",
    )
)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _require_positive(description: str, value: float) -> None:
    if not _is_finite_number(value) or value <= 0.0:
        raise ValueError("{} must be finite and positive".format(description))


def _require_nonnegative(description: str, value: float) -> None:
    if not _is_finite_number(value) or value < 0.0:
        raise ValueError("{} must be finite and non-negative".format(description))


@dataclass(frozen=True)
class AdaptiveHandoffConfig:
    """Evidence parameters for an optional, never-mandatory early handoff.

    The physical footprint contract remains 0.43 m.  Early replacement is a
    performance choice and therefore requires an additional tracking reserve;
    the default 0.53 m equals the 0.43 m contract plus the benchmark's frozen
    0.10 m maximum handoff-discontinuity bound.  Thus an optional early switch
    must reserve the complete allowed lateral handoff jump; mandatory baseline
    switches and the physical contract are unchanged.
    """

    eta: float = 0.35
    consecutive_scans: int = 3
    minimum_hold_time_s: float = 0.50
    sample_spacing_m: float = 0.20
    minimum_overlap_m: float = 0.80
    minimum_sample_count: int = 4
    maximum_source_stamp_skew_s: float = 1.0e-6
    minimum_fresh_clearance_m: float = DEFAULT_MINIMUM_FRESH_CLEARANCE_M
    minimum_committed_progress: float = DEFAULT_MINIMUM_COMMITTED_PROGRESS

    def __post_init__(self) -> None:
        _require_positive("eta", self.eta)
        if (
            isinstance(self.consecutive_scans, bool)
            or not isinstance(self.consecutive_scans, Integral)
            or self.consecutive_scans <= 0
        ):
            raise ValueError("consecutive scan count must be a positive integer")
        _require_nonnegative("minimum hold time", self.minimum_hold_time_s)
        _require_positive("sample spacing", self.sample_spacing_m)
        _require_positive("minimum overlap", self.minimum_overlap_m)
        if (
            isinstance(self.minimum_sample_count, bool)
            or not isinstance(self.minimum_sample_count, Integral)
            or self.minimum_sample_count < 2
        ):
            raise ValueError("minimum sample count must be an integer >= 2")
        _require_nonnegative(
            "maximum source stamp skew", self.maximum_source_stamp_skew_s
        )
        _require_nonnegative(
            "minimum fresh clearance", self.minimum_fresh_clearance_m
        )
        if self.minimum_fresh_clearance_m < (
            MINIMUM_FOOTPRINT_CLEARANCE_M
        ):
            raise ValueError(
                "minimum fresh clearance must retain the physical contract"
            )
        _require_nonnegative(
            "minimum committed progress", self.minimum_committed_progress
        )
        if self.minimum_committed_progress >= PAPER_FIXED_PROGRESS_THRESHOLD:
            raise ValueError(
                "minimum committed progress must remain below the paper's "
                "fixed progress threshold"
            )


@dataclass(frozen=True)
class AdaptiveHandoffDecision:
    """One recommendation and the evidence state used to produce it.

    ``consecutive`` is the qualifying count including this observation.  On a
    trigger it is therefore ``K`` even though the gate's internal count has
    already been reset.  ``hold_elapsed_s`` and ``hold_satisfied`` similarly
    describe the pre-trigger evidence; the next call observes the new hold.
    """

    trigger: bool
    reason: str
    e_cons: Optional[float]
    consecutive: int
    hold_elapsed_s: float
    hold_satisfied: bool

    def __post_init__(self) -> None:
        if not isinstance(self.trigger, bool):
            raise ValueError("trigger must be bool")
        if self.reason not in _REASONS:
            raise ValueError("unsupported adaptive handoff reason")
        if self.e_cons is not None:
            _require_nonnegative("consistency score", self.e_cons)
        if (
            isinstance(self.consecutive, bool)
            or not isinstance(self.consecutive, Integral)
            or self.consecutive < 0
        ):
            raise ValueError("consecutive count must be a non-negative integer")
        _require_nonnegative("hold elapsed time", self.hold_elapsed_s)
        if not isinstance(self.hold_satisfied, bool):
            raise ValueError("hold-satisfied state must be bool")
        if self.trigger and (self.reason != "triggered" or self.e_cons is None):
            raise ValueError("a trigger requires complete consistency evidence")


class _InputFailure(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _TrajectoryPoint:
    x_m: float
    y_m: float
    yaw_rad: float


@dataclass(frozen=True)
class _CorridorPoint:
    left_x_m: float
    left_y_m: float
    right_x_m: float
    right_y_m: float


@dataclass(frozen=True)
class _Projection:
    station_m: float
    remaining_m: float


@dataclass(frozen=True)
class _ConsistencyEvidence:
    e_cons: float
    committed_projection_m: float
    fresh_projection_m: float


def _all_finite(values: Sequence[float]) -> bool:
    return all(_is_finite_number(value) for value in values)


def _cross(
    first_x: float,
    first_y: float,
    second_x: float,
    second_y: float,
) -> float:
    return first_x * second_y - first_y * second_x


def _point_on_segment(
    point_x: float,
    point_y: float,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
) -> bool:
    if abs(
        _cross(
            end_x - start_x,
            end_y - start_y,
            point_x - start_x,
            point_y - start_y,
        )
    ) > _INTERSECTION_EPSILON_M:
        return False
    return (
        min(start_x, end_x) - _INTERSECTION_EPSILON_M
        <= point_x
        <= max(start_x, end_x) + _INTERSECTION_EPSILON_M
        and min(start_y, end_y) - _INTERSECTION_EPSILON_M
        <= point_y
        <= max(start_y, end_y) + _INTERSECTION_EPSILON_M
    )


def _segments_intersect(
    first_start: TrajectorySample,
    first_end: TrajectorySample,
    second_start: TrajectorySample,
    second_end: TrajectorySample,
) -> bool:
    first_dx = first_end.x_m - first_start.x_m
    first_dy = first_end.y_m - first_start.y_m
    second_dx = second_end.x_m - second_start.x_m
    second_dy = second_end.y_m - second_start.y_m
    first_side_start = _cross(
        first_dx,
        first_dy,
        second_start.x_m - first_start.x_m,
        second_start.y_m - first_start.y_m,
    )
    first_side_end = _cross(
        first_dx,
        first_dy,
        second_end.x_m - first_start.x_m,
        second_end.y_m - first_start.y_m,
    )
    second_side_start = _cross(
        second_dx,
        second_dy,
        first_start.x_m - second_start.x_m,
        first_start.y_m - second_start.y_m,
    )
    second_side_end = _cross(
        second_dx,
        second_dy,
        first_end.x_m - second_start.x_m,
        first_end.y_m - second_start.y_m,
    )
    if (
        first_side_start * first_side_end
        < -_INTERSECTION_EPSILON_M * _INTERSECTION_EPSILON_M
        and second_side_start * second_side_end
        < -_INTERSECTION_EPSILON_M * _INTERSECTION_EPSILON_M
    ):
        return True
    return any(
        (
            abs(first_side_start) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                second_start.x_m,
                second_start.y_m,
                first_start.x_m,
                first_start.y_m,
                first_end.x_m,
                first_end.y_m,
            ),
            abs(first_side_end) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                second_end.x_m,
                second_end.y_m,
                first_start.x_m,
                first_start.y_m,
                first_end.x_m,
                first_end.y_m,
            ),
            abs(second_side_start) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                first_start.x_m,
                first_start.y_m,
                second_start.x_m,
                second_start.y_m,
                second_end.x_m,
                second_end.y_m,
            ),
            abs(second_side_end) <= _INTERSECTION_EPSILON_M
            and _point_on_segment(
                first_end.x_m,
                first_end.y_m,
                second_start.x_m,
                second_start.y_m,
                second_end.x_m,
                second_end.y_m,
            ),
        )
    )


def _reject_self_intersection(samples: Sequence[TrajectorySample]) -> None:
    for first_index in range(len(samples) - 1):
        for second_index in range(first_index + 2, len(samples) - 1):
            # Adjacent segments share one expected endpoint and are excluded by
            # construction.  Every other contact makes the open-path station
            # projection non-unique or topologically uncertain.
            if _segments_intersect(
                samples[first_index],
                samples[first_index + 1],
                samples[second_index],
                samples[second_index + 1],
            ):
                raise _InputFailure("ambiguous_projection")


def _validate_trajectory(trajectory: object) -> Trajectory:
    if not isinstance(trajectory, Trajectory):
        raise _InputFailure("invalid_trajectory")
    if trajectory.frame_id != BASE_FRAME:
        raise _InputFailure("frame_mismatch")
    if len(trajectory.samples) < 2:
        raise _InputFailure("insufficient_overlap")
    if not _all_finite(
        (
            trajectory.minimum_clearance_m,
            trajectory.cost,
            trajectory.reference_stamp_s,
        )
    ):
        raise _InputFailure("non_finite")

    previous = None  # type: Optional[TrajectorySample]
    for sample in trajectory.samples:
        if not isinstance(sample, TrajectorySample):
            raise _InputFailure("invalid_trajectory")
        if not _all_finite(
            (
                sample.s_m,
                sample.x_m,
                sample.y_m,
                sample.yaw_rad,
                sample.curvature_inv_m,
                sample.speed_mps,
            )
        ):
            raise _InputFailure("non_finite")
        if sample.s_m < 0.0 or sample.speed_mps < 0.0:
            raise _InputFailure("invalid_trajectory")
        if previous is not None:
            if sample.s_m <= previous.s_m:
                raise _InputFailure("invalid_trajectory")
            geometric_length_m = math.hypot(
                sample.x_m - previous.x_m, sample.y_m - previous.y_m
            )
            if geometric_length_m <= _STATION_EPSILON_M:
                raise _InputFailure("invalid_trajectory")
            station_length_m = sample.s_m - previous.s_m
            if not math.isclose(
                station_length_m,
                geometric_length_m,
                rel_tol=_ARC_LENGTH_RELATIVE_TOLERANCE,
                abs_tol=_ARC_LENGTH_ABSOLUTE_TOLERANCE_M,
            ):
                raise _InputFailure("invalid_trajectory")
        previous = sample
    _reject_self_intersection(trajectory.samples)
    return trajectory


def _validate_corridor(corridor: object) -> CurrentScanLocalMap:
    if not isinstance(corridor, CurrentScanLocalMap):
        raise _InputFailure("invalid_corridor")
    if corridor.frame_id != BASE_FRAME:
        raise _InputFailure("frame_mismatch")
    if len(corridor.segments) < 2:
        raise _InputFailure("insufficient_overlap")
    if not _is_finite_number(corridor.stamp_s):
        raise _InputFailure("non_finite")

    previous_station_m = None  # type: Optional[float]
    for segment in corridor.segments:
        if not isinstance(segment, LocalMapSegment):
            raise _InputFailure("invalid_corridor")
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
        if not _all_finite(values):
            raise _InputFailure("non_finite")
        if segment.s_m < 0.0:
            raise _InputFailure("invalid_corridor")
        if (
            previous_station_m is not None
            and segment.s_m <= previous_station_m
        ):
            raise _InputFailure("invalid_corridor")
        previous_station_m = segment.s_m
    return corridor


def _sample_stations(
    start_m: float,
    end_m: float,
    spacing_m: float,
    minimum_count: int,
) -> Tuple[float, ...]:
    overlap_m = end_m - start_m
    interval_count = int(math.floor(overlap_m / spacing_m))
    stations = [start_m + index * spacing_m for index in range(interval_count + 1)]
    if end_m - stations[-1] > _STATION_EPSILON_M:
        stations.append(end_m)
    else:
        stations[-1] = end_m
    if len(stations) < minimum_count:
        # Meet the audit sample-count floor without extrapolating beyond the
        # common support.  This branch is deterministic for short valid spans.
        denominator = minimum_count - 1
        stations = [
            start_m + overlap_m * index / denominator
            for index in range(minimum_count)
        ]
    return tuple(stations)


def _segment_index(stations_m: Sequence[float], station_m: float) -> int:
    index = bisect.bisect_right(stations_m, station_m) - 1
    return min(max(0, index), len(stations_m) - 2)


def _interpolation_fraction(
    start_station_m: float, end_station_m: float, station_m: float
) -> float:
    fraction = (station_m - start_station_m) / (
        end_station_m - start_station_m
    )
    return min(1.0, max(0.0, fraction))


def _interpolate_angle(start_rad: float, end_rad: float, fraction: float) -> float:
    delta_rad = math.atan2(
        math.sin(end_rad - start_rad), math.cos(end_rad - start_rad)
    )
    return start_rad + fraction * delta_rad


def _interpolate_trajectory(
    trajectory: Trajectory, stations_m: Sequence[float], station_m: float
) -> _TrajectoryPoint:
    index = _segment_index(stations_m, station_m)
    start = trajectory.samples[index]
    end = trajectory.samples[index + 1]
    fraction = _interpolation_fraction(start.s_m, end.s_m, station_m)
    return _TrajectoryPoint(
        start.x_m + fraction * (end.x_m - start.x_m),
        start.y_m + fraction * (end.y_m - start.y_m),
        _interpolate_angle(start.yaw_rad, end.yaw_rad, fraction),
    )


def _interpolate_corridor(
    corridor: CurrentScanLocalMap,
    stations_m: Sequence[float],
    station_m: float,
) -> _CorridorPoint:
    index = _segment_index(stations_m, station_m)
    start = corridor.segments[index]
    end = corridor.segments[index + 1]
    fraction = _interpolation_fraction(start.s_m, end.s_m, station_m)

    def interpolate(start_value: float, end_value: float) -> float:
        return start_value + fraction * (end_value - start_value)

    return _CorridorPoint(
        interpolate(start.left_boundary.x, end.left_boundary.x),
        interpolate(start.left_boundary.y, end.left_boundary.y),
        interpolate(start.right_boundary.x, end.right_boundary.x),
        interpolate(start.right_boundary.y, end.right_boundary.y),
    )


def _project_vehicle_origin(trajectory: Trajectory) -> _Projection:
    candidates = []
    for start, end in zip(trajectory.samples, trajectory.samples[1:]):
        dx_m = end.x_m - start.x_m
        dy_m = end.y_m - start.y_m
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        fraction = -(
            start.x_m * dx_m + start.y_m * dy_m
        ) / length_squared_m2
        fraction = min(1.0, max(0.0, fraction))
        projected_x_m = start.x_m + fraction * dx_m
        projected_y_m = start.y_m + fraction * dy_m
        distance_m = math.hypot(projected_x_m, projected_y_m)
        station_m = start.s_m + fraction * (end.s_m - start.s_m)
        candidates.append((distance_m, station_m))

    minimum_distance_m = min(candidate[0] for candidate in candidates)
    equally_close_stations_m = tuple(
        station_m
        for distance_m, station_m in candidates
        if distance_m
        <= minimum_distance_m + _PROJECTION_DISTANCE_TOLERANCE_M
    )
    projection_station_m = max(equally_close_stations_m)
    if (
        projection_station_m - min(equally_close_stations_m)
        > _ARC_LENGTH_ABSOLUTE_TOLERANCE_M
    ):
        raise _InputFailure("ambiguous_projection")
    remaining_m = trajectory.samples[-1].s_m - projection_station_m
    if not _all_finite((projection_station_m, remaining_m)):
        raise _InputFailure("non_finite")
    return _Projection(projection_station_m, max(0.0, remaining_m))


def _linear_percentile_90(values: Sequence[float]) -> float:
    if not values:
        raise _InputFailure("insufficient_overlap")
    ordered = sorted(values)
    rank = 0.90 * (len(ordered) - 1)
    lower_index = int(math.floor(rank))
    upper_index = int(math.ceil(rank))
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = rank - lower_index
    return ordered[lower_index] + fraction * (
        ordered[upper_index] - ordered[lower_index]
    )


def _consistency_score(
    committed: object,
    fresh: object,
    corridor: object,
    config: AdaptiveHandoffConfig,
) -> _ConsistencyEvidence:
    committed_trajectory = _validate_trajectory(committed)
    fresh_trajectory = _validate_trajectory(fresh)
    current_corridor = _validate_corridor(corridor)

    if (
        abs(
            fresh_trajectory.reference_stamp_s - current_corridor.stamp_s
        )
        > config.maximum_source_stamp_skew_s + _TIME_EPSILON_S
    ):
        raise _InputFailure("source_stamp_mismatch")

    committed_stations_m = tuple(
        sample.s_m for sample in committed_trajectory.samples
    )
    fresh_stations_m = tuple(sample.s_m for sample in fresh_trajectory.samples)
    corridor_stations_m = tuple(
        segment.s_m for segment in current_corridor.segments
    )
    committed_projection = _project_vehicle_origin(committed_trajectory)
    fresh_projection = _project_vehicle_origin(fresh_trajectory)
    corridor_horizon_m = corridor_stations_m[-1] - corridor_stations_m[0]
    overlap_start_m = 0.0
    overlap_end_m = min(
        committed_projection.remaining_m,
        fresh_projection.remaining_m,
        corridor_horizon_m,
    )
    overlap_m = overlap_end_m - overlap_start_m
    if overlap_m + _STATION_EPSILON_M < config.minimum_overlap_m:
        raise _InputFailure("insufficient_overlap")

    sampled_stations_m = _sample_stations(
        overlap_start_m,
        overlap_end_m,
        config.sample_spacing_m,
        config.minimum_sample_count,
    )
    normalized_disagreements = []
    for local_station_m in sampled_stations_m:
        committed_point = _interpolate_trajectory(
            committed_trajectory,
            committed_stations_m,
            committed_projection.station_m + local_station_m,
        )
        fresh_point = _interpolate_trajectory(
            fresh_trajectory,
            fresh_stations_m,
            fresh_projection.station_m + local_station_m,
        )
        corridor_point = _interpolate_corridor(
            current_corridor,
            corridor_stations_m,
            corridor_stations_m[0] + local_station_m,
        )

        normal_x = -math.sin(fresh_point.yaw_rad)
        normal_y = math.cos(fresh_point.yaw_rad)
        left_room_m = (
            normal_x * (corridor_point.left_x_m - fresh_point.x_m)
            + normal_y * (corridor_point.left_y_m - fresh_point.y_m)
        )
        right_room_m = -(
            normal_x * (corridor_point.right_x_m - fresh_point.x_m)
            + normal_y * (corridor_point.right_y_m - fresh_point.y_m)
        )
        usable_half_width_m = min(left_room_m, right_room_m) - (
            VEHICLE_HALF_WIDTH_M + MINIMUM_FOOTPRINT_CLEARANCE_M
        )
        if not _is_finite_number(usable_half_width_m):
            raise _InputFailure("non_finite")
        if usable_half_width_m <= _WIDTH_EPSILON_M:
            raise _InputFailure("corridor_too_narrow")

        lateral_disagreement_m = abs(
            normal_x * (committed_point.x_m - fresh_point.x_m)
            + normal_y * (committed_point.y_m - fresh_point.y_m)
        )
        normalized = lateral_disagreement_m / max(
            usable_half_width_m, _WIDTH_EPSILON_M
        )
        if not _is_finite_number(normalized):
            raise _InputFailure("non_finite")
        normalized_disagreements.append(normalized)

    return _ConsistencyEvidence(
        _linear_percentile_90(normalized_disagreements),
        committed_projection.station_m,
        fresh_projection.station_m,
    )


class ScanConsistencyHandoff:
    """Stateful K-scan and hold-time gate that recommends an early commit."""

    def __init__(self, config: AdaptiveHandoffConfig = AdaptiveHandoffConfig()) -> None:
        if not isinstance(config, AdaptiveHandoffConfig):
            raise ValueError("adaptive handoff config must be AdaptiveHandoffConfig")
        self._config = config
        self._consecutive = 0
        self._last_handoff_time_s = None  # type: Optional[float]
        self._last_update_time_s = None  # type: Optional[float]
        self._committed_projection = None  # type: Optional[Tuple[float, float]]
        self._fresh_projection = None  # type: Optional[Tuple[float, float]]

    @property
    def consecutive(self) -> int:
        return self._consecutive

    @property
    def last_handoff_time_s(self) -> Optional[float]:
        return self._last_handoff_time_s

    def record_commit(self, now_s: float) -> None:
        """Record any actual commit, including one made by the baseline manager."""

        _require_nonnegative("commit time", now_s)
        if (
            self._last_update_time_s is not None
            and now_s + _TIME_EPSILON_S < self._last_update_time_s
        ):
            raise ValueError("commit time must be monotonic")
        self._consecutive = 0
        self._last_handoff_time_s = now_s
        self._last_update_time_s = now_s
        self._committed_projection = None
        self._fresh_projection = None

    def _accept_time(self, now_s: float) -> Optional[AdaptiveHandoffDecision]:
        if not _is_finite_number(now_s) or now_s < 0.0:
            self._consecutive = 0
            return AdaptiveHandoffDecision(
                False, "non_finite", None, 0, 0.0, False
            )
        if (
            self._last_update_time_s is not None
            and now_s + _TIME_EPSILON_S < self._last_update_time_s
        ):
            return self._reject("non_monotonic_time", now_s)
        self._last_update_time_s = now_s
        return None

    def _hold_state(self, now_s: float) -> Tuple[float, bool]:
        if self._last_handoff_time_s is None:
            return 0.0, False
        elapsed_s = max(0.0, now_s - self._last_handoff_time_s)
        satisfied = (
            elapsed_s + _TIME_EPSILON_S
            >= self._config.minimum_hold_time_s
        )
        return elapsed_s, satisfied

    def _reject(
        self,
        reason: str,
        now_s: float,
        e_cons: Optional[float] = None,
    ) -> AdaptiveHandoffDecision:
        self._consecutive = 0
        hold_elapsed_s, hold_satisfied = self._hold_state(now_s)
        return AdaptiveHandoffDecision(
            False,
            reason,
            e_cons,
            0,
            hold_elapsed_s,
            hold_satisfied,
        )

    def report_fresh_infeasible(self, now_s: float) -> AdaptiveHandoffDecision:
        """Clear pending evidence when candidate generation has no fresh path."""

        time_failure = self._accept_time(now_s)
        if time_failure is not None:
            return time_failure
        return self._reject("fresh_infeasible", now_s)

    def _validated_projection_state(
        self,
        trajectory: Trajectory,
        projection_m: float,
        committed: bool,
    ) -> Tuple[float, float]:
        previous = (
            self._committed_projection
            if committed
            else self._fresh_projection
        )
        if previous is not None:
            previous_stamp_s, previous_projection_m = previous
            same_reference = math.isclose(
                trajectory.reference_stamp_s,
                previous_stamp_s,
                rel_tol=0.0,
                abs_tol=_TIME_EPSILON_S,
            )
            if (
                same_reference
                and projection_m + _ARC_LENGTH_ABSOLUTE_TOLERANCE_M
                < previous_projection_m
            ):
                raise _InputFailure("non_monotonic_projection")
        return (trajectory.reference_stamp_s, projection_m)

    def update(
        self,
        *,
        committed: Trajectory,
        fresh: Trajectory,
        corridor: CurrentScanLocalMap,
        fresh_feasible: bool,
        fresh_safety_clearance_m: float,
        committed_progress: float,
        now_s: float,
    ) -> AdaptiveHandoffDecision:
        """Evaluate one fresh scan without mutating either trajectory manager.

        ``fresh_safety_clearance_m`` is independent current-scan safety
        evidence.  It is checked in addition to the candidate's own clearance
        metadata; neither source may fall below the configured early-handoff
        reserve.  This stricter eligibility rule never changes the 0.43 m
        physical contract or the paper's mandatory handoff decisions.

        ``committed_progress`` is the fixed manager's exact progress audit.
        Consistency evidence may accumulate earlier, but an optional switch is
        released only in the bounded interval from the configured minimum to
        the paper's fixed 0.325 handoff.  The production 0.30 default limits
        the lifecycle phase shift to 2.5% of the transported reference.
        """

        time_failure = self._accept_time(now_s)
        if time_failure is not None:
            return time_failure

        if fresh_feasible is not True:
            return self._reject("fresh_infeasible", now_s)
        if (
            not _is_finite_number(committed_progress)
            or committed_progress < 0.0
            or committed_progress > 1.0
        ):
            return self._reject("invalid_trajectory", now_s)
        if not _is_finite_number(fresh_safety_clearance_m):
            return self._reject("non_finite", now_s)
        fresh_clearance_eligible = (
            fresh_safety_clearance_m
            >= self._config.minimum_fresh_clearance_m
        )
        fresh_point_count_eligible = True
        if isinstance(fresh, Trajectory):
            if not _is_finite_number(fresh.minimum_clearance_m):
                return self._reject("non_finite", now_s)
            fresh_clearance_eligible = (
                fresh_clearance_eligible
                and fresh.minimum_clearance_m
                >= self._config.minimum_fresh_clearance_m
            )
            fresh_point_count_eligible = not (
                fresh.frame_id == BASE_FRAME
                and len(fresh.samples) < MINIMUM_EARLY_HANDOFF_POINT_COUNT
            )

        try:
            evidence = _consistency_score(
                committed, fresh, corridor, self._config
            )
            committed_projection = self._validated_projection_state(
                committed,
                evidence.committed_projection_m,
                committed=True,
            )
            fresh_projection = self._validated_projection_state(
                fresh,
                evidence.fresh_projection_m,
                committed=False,
            )
        except _InputFailure as failure:
            return self._reject(failure.reason, now_s)
        self._committed_projection = committed_projection
        self._fresh_projection = fresh_projection
        e_cons = evidence.e_cons

        # Eligibility and score validity are deliberately orthogonal audit
        # facts.  A geometrically valid score remains reported when the
        # optional switch is rejected by the stricter 0.53 m reserve or N>=10
        # policy.  This changes no trigger authorization, but prevents a
        # safety prefilter from being misreported as a failed consistency
        # computation by the offline evaluator.
        if not fresh_clearance_eligible:
            return self._reject("insufficient_clearance", now_s, e_cons)
        if not fresh_point_count_eligible:
            # The paper's N<10 branch is the short-visibility/turning regime.
            # Preserve the fixed baseline lifecycle there, while retaining
            # any independently valid scan-consistency score for audit.
            return self._reject("insufficient_overlap", now_s, e_cons)

        if self._last_handoff_time_s is None:
            # If integration did not explicitly report the initial baseline
            # commit, start a conservative hold at the first complete sample.
            self._last_handoff_time_s = now_s

        if e_cons < self._config.eta:
            return self._reject("below_threshold", now_s, e_cons)

        hold_elapsed_s, hold_satisfied = self._hold_state(now_s)
        if not hold_satisfied:
            return self._reject("minimum_hold", now_s, e_cons)

        qualifying_count = min(
            self._consecutive + 1, self._config.consecutive_scans
        )
        if committed_progress < self._config.minimum_committed_progress:
            # Retain at most K-1 qualifying scans.  The release frame must
            # itself carry complete current-scan evidence, while evidence
            # gathered before the narrow 0.30--0.325 window is not discarded.
            self._consecutive = min(
                qualifying_count,
                self._config.consecutive_scans - 1,
            )
            return AdaptiveHandoffDecision(
                False,
                "minimum_progress",
                e_cons,
                self._consecutive,
                hold_elapsed_s,
                True,
            )

        self._consecutive = qualifying_count
        if qualifying_count < self._config.consecutive_scans:
            return AdaptiveHandoffDecision(
                False,
                "consistency_pending",
                e_cons,
                qualifying_count,
                hold_elapsed_s,
                True,
            )

        decision = AdaptiveHandoffDecision(
            True,
            "triggered",
            e_cons,
            qualifying_count,
            hold_elapsed_s,
            True,
        )
        self._consecutive = 0
        self._last_handoff_time_s = now_s
        self._committed_projection = None
        self._fresh_projection = None
        return decision
