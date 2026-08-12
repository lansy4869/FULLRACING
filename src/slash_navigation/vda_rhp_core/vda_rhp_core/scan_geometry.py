"""Current-scan local corridor extraction for mapless racing.

This module is deliberately ROS independent.  It consumes the angular metadata
carried by each scan, transforms finite returns from the laser origin into the
vehicle frame, and returns only current-frame geometry.  It never stores or
accepts odometry, a map pose, boundary history, or a global reference.

The implementation is independently written.  The high-level split/resample/
pair structure was checked against the Apache-2.0 ``LocalMapGenerator`` in
``BDEvan5/f1tenth_benchmarks`` pinned at
``c9730789dd0fa85fc18dd4b600c5246e134ebe22``; no upstream solver or helper code
is imported or copied at runtime.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Iterable, Sequence, Tuple

import numpy as np

from vda_rhp_core.models import Point2D


_EPSILON_M = 1.0e-9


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


def _require_positive_integer(description: str, value: Integral) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError("{} must be a positive integer".format(description))


@dataclass(frozen=True)
class LaserScanFrame:
    """A snapshot of one planar laser scan and its real angular metadata."""

    ranges: Tuple[float, ...]
    angle_min_rad: float
    angle_increment_rad: float
    range_min_m: float
    range_max_m: float
    stamp_s: float
    frame_id: str

    def __post_init__(self) -> None:
        try:
            ranges = tuple(self.ranges)
        except TypeError:
            raise ValueError("scan ranges must be an iterable of numbers")
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in ranges):
            raise ValueError("scan ranges must contain only numbers")
        object.__setattr__(self, "ranges", ranges)

        _require_finite("scan angle_min", self.angle_min_rad)
        _require_positive("scan angle_increment", self.angle_increment_rad)
        _require_nonnegative("scan range_min", self.range_min_m)
        _require_positive("scan range_max", self.range_max_m)
        _require_nonnegative("scan stamp", self.stamp_s)
        if self.range_max_m <= self.range_min_m:
            raise ValueError("scan range_max must exceed range_min")
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("scan frame_id must be non-empty")


@dataclass(frozen=True)
class ScanGeometryConfig:
    """Conservative engineering gates for current-scan geometry extraction."""

    laser_x_offset_m: float = 0.12
    nominal_track_width_m: float = 1.8
    resample_step_m: float = 0.25
    minimum_segments: int = 3
    forward_half_angle_rad: float = 2.35
    minimum_forward_x_m: float = -0.05
    minimum_abs_lateral_m: float = 0.03
    maximum_point_gap_m: float = 1.4
    maximum_beam_gap: int = 4
    minimum_cluster_points: int = 3
    boundary_position_half_window_points: int = 2
    boundary_tangent_half_window_points: int = 3
    minimum_boundary_length_m: float = 0.75
    minimum_boundary_endpoint_lateral_m: float = 0.25
    maximum_boundary_endpoint_distance_m: float = 2.50
    # The MCO scan's near-wall sampling moves the first inferred centre over
    # roughly 0.75--0.82 m in a tight bend.  Keep that measured jitter band
    # usable; origin anchoring plus the independent exact footprint/raw-scan
    # certificate remain authoritative before any command can be published.
    maximum_initial_center_distance_m: float = 0.85
    maximum_local_horizon_m: float = 10.0
    minimum_track_width_m: float = 0.60
    maximum_track_width_m: float = 2.60

    def __post_init__(self) -> None:
        _require_nonnegative("laser_x_offset", self.laser_x_offset_m)
        for description, value in (
            ("nominal_track_width", self.nominal_track_width_m),
            ("resample_step", self.resample_step_m),
            ("forward_half_angle", self.forward_half_angle_rad),
            ("minimum_abs_lateral", self.minimum_abs_lateral_m),
            ("maximum_point_gap", self.maximum_point_gap_m),
            ("minimum_boundary_length", self.minimum_boundary_length_m),
            (
                "minimum_boundary_endpoint_lateral",
                self.minimum_boundary_endpoint_lateral_m,
            ),
            (
                "maximum_boundary_endpoint_distance",
                self.maximum_boundary_endpoint_distance_m,
            ),
            (
                "maximum_initial_center_distance",
                self.maximum_initial_center_distance_m,
            ),
            ("maximum_local_horizon", self.maximum_local_horizon_m),
            ("minimum_track_width", self.minimum_track_width_m),
            ("maximum_track_width", self.maximum_track_width_m),
        ):
            _require_positive(description, value)
        _require_finite("minimum_forward_x", self.minimum_forward_x_m)
        _require_positive_integer("minimum_segments", self.minimum_segments)
        _require_positive_integer("maximum_beam_gap", self.maximum_beam_gap)
        _require_positive_integer(
            "minimum_cluster_points", self.minimum_cluster_points
        )
        _require_positive_integer(
            "boundary_position_half_window_points",
            self.boundary_position_half_window_points,
        )
        _require_positive_integer(
            "boundary_tangent_half_window_points",
            self.boundary_tangent_half_window_points,
        )
        if self.forward_half_angle_rad > math.pi:
            raise ValueError("forward_half_angle must not exceed pi")
        if self.maximum_track_width_m <= self.minimum_track_width_m:
            raise ValueError("maximum_track_width must exceed minimum_track_width")
        if not (
            self.minimum_track_width_m
            <= self.nominal_track_width_m
            <= self.maximum_track_width_m
        ):
            raise ValueError("nominal_track_width must satisfy track-width gates")


@dataclass(frozen=True)
class LocalMapSegment:
    """One paired current-frame cross section of the visible corridor."""

    s_m: float
    center: Point2D
    left_boundary: Point2D
    right_boundary: Point2D
    left_width_m: float
    right_width_m: float

    def __post_init__(self) -> None:
        _require_nonnegative("local-map station", self.s_m)
        if not all(
            isinstance(point, Point2D)
            for point in (self.center, self.left_boundary, self.right_boundary)
        ):
            raise ValueError("local-map points must be Point2D values")
        _require_positive("left width", self.left_width_m)
        _require_positive("right width", self.right_width_m)

    @property
    def track_width_m(self) -> float:
        return self.left_width_m + self.right_width_m


@dataclass(frozen=True)
class CurrentScanLocalMap:
    """Paired local geometry and raw in-FOV endpoints from one scan."""

    segments: Tuple[LocalMapSegment, ...]
    left_directly_observed: bool
    right_directly_observed: bool
    stamp_s: float
    frame_id: str
    forward_obstacle_points: Tuple[Point2D, ...] = ()
    observed_left_boundary_points: Tuple[Point2D, ...] = ()
    observed_right_boundary_points: Tuple[Point2D, ...] = ()

    def __post_init__(self) -> None:
        try:
            segments = tuple(self.segments)
        except TypeError:
            raise ValueError("local map segments must be iterable")
        object.__setattr__(self, "segments", segments)
        if not segments:
            raise ValueError("local map must contain at least one segment")
        if any(not isinstance(segment, LocalMapSegment) for segment in segments):
            raise ValueError("local map contains an invalid segment")
        if not isinstance(self.left_directly_observed, bool) or not isinstance(
            self.right_directly_observed, bool
        ):
            raise ValueError("local map observation flags must be bool")
        if not (self.left_directly_observed or self.right_directly_observed):
            raise ValueError("local map must contain a directly observed boundary")
        _require_nonnegative("local map stamp", self.stamp_s)
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("local map frame_id must be non-empty")

        try:
            obstacle_points = tuple(self.forward_obstacle_points)
        except TypeError:
            raise ValueError(
                "local map forward obstacle points must be iterable"
            )
        if any(not isinstance(point, Point2D) for point in obstacle_points):
            raise ValueError(
                "local map contains an invalid forward obstacle point"
            )
        object.__setattr__(
            self, "forward_obstacle_points", obstacle_points
        )

        for name in (
            "observed_left_boundary_points",
            "observed_right_boundary_points",
        ):
            try:
                boundary_points = tuple(getattr(self, name))
            except TypeError:
                raise ValueError(
                    "local map observed boundary points must be iterable"
                )
            if any(
                not isinstance(point, Point2D) for point in boundary_points
            ):
                raise ValueError(
                    "local map contains an invalid observed boundary point"
                )
            if len(boundary_points) == 1:
                raise ValueError(
                    "observed boundary evidence requires at least two points"
                )
            side = "left" if "left" in name else "right"
            if boundary_points and not getattr(
                self, "{}_directly_observed".format(side)
            ):
                raise ValueError(
                    "observed boundary evidence requires a direct flag"
                )
            object.__setattr__(self, name, boundary_points)

        stations = tuple(segment.s_m for segment in segments)
        if not math.isclose(stations[0], 0.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise ValueError("local map must start at station zero")
        if any(
            current <= previous
            for previous, current in zip(stations, stations[1:])
        ):
            raise ValueError("local map stations must be strictly increasing")

    @property
    def horizon_m(self) -> float:
        return self.segments[-1].s_m


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _cumulative_lengths(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty(0, dtype=float)
    if len(points) == 1:
        return np.zeros(1, dtype=float)
    return np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    )


def _interpolate_polyline(points: np.ndarray, stations: np.ndarray) -> np.ndarray:
    cumulative = _cumulative_lengths(points)
    if len(cumulative) < 2 or cumulative[-1] <= _EPSILON_M:
        raise ValueError("scan boundary is too short to interpolate")
    return np.column_stack(
        (
            np.interp(stations, cumulative, points[:, 0]),
            np.interp(stations, cumulative, points[:, 1]),
        )
    )


def _sample_stations(total_length_m: float, step_m: float) -> np.ndarray:
    if total_length_m <= _EPSILON_M:
        return np.empty(0, dtype=float)
    stations = np.arange(0.0, total_length_m + _EPSILON_M, step_m, dtype=float)
    if len(stations) == 0:
        stations = np.array([0.0], dtype=float)
    if total_length_m - stations[-1] > 0.5 * step_m:
        stations = np.append(stations, total_length_m)
    return stations


def _resample_polyline(points: np.ndarray, step_m: float) -> np.ndarray:
    cumulative = _cumulative_lengths(points)
    if len(cumulative) < 2 or cumulative[-1] <= _EPSILON_M:
        return np.empty((0, 2), dtype=float)
    return _interpolate_polyline(points, _sample_stations(cumulative[-1], step_m))


def _longest_true_run(mask: Sequence[bool]) -> Tuple[int, int]:
    best_start = 0
    best_end = 0
    current_start = 0
    for index, valid in enumerate(tuple(bool(value) for value in mask)):
        if valid:
            if index == 0 or not bool(mask[index - 1]):
                current_start = index
            if index + 1 - current_start > best_end - best_start:
                best_start = current_start
                best_end = index + 1
    return best_start, best_end


def _side_clusters(
    beam_indices: np.ndarray,
    points: np.ndarray,
    side_sign: float,
    config: ScanGeometryConfig,
) -> Tuple[np.ndarray, ...]:
    lateral_mask = side_sign * points[:, 1] >= config.minimum_abs_lateral_m
    selected_indices = beam_indices[lateral_mask]
    selected_points = points[lateral_mask]
    if len(selected_points) == 0:
        return ()

    # A 1080-beam scan reaches this path at every control step.  Splitting it
    # one Python point at a time dominated the whole-chain deadline despite
    # doing only adjacent comparisons.  These vector operations implement the
    # exact same two discontinuity predicates, preserve beam order and retain
    # every endpoint; only the construction mechanism changes.
    if len(selected_points) == 1:
        clusters = (selected_points,)
    else:
        beam_breaks = (
            np.diff(selected_indices) > config.maximum_beam_gap
        )
        point_breaks = (
            np.linalg.norm(np.diff(selected_points, axis=0), axis=1)
            > config.maximum_point_gap_m
        )
        split_indices = np.flatnonzero(
            np.logical_or(beam_breaks, point_breaks)
        ) + 1
        clusters = tuple(np.split(selected_points, split_indices))

    plausible = []
    for cluster in clusters:
        if len(cluster) < config.minimum_cluster_points:
            continue
        if _polyline_length(cluster) < config.minimum_boundary_length_m:
            continue
        if float(np.max(cluster[:, 0])) <= config.minimum_forward_x_m:
            continue
        plausible.append(cluster)
    return tuple(plausible)


def _orient_boundary_near_to_far(boundary: np.ndarray) -> np.ndarray:
    boundary = np.array(boundary, dtype=float, copy=True)
    first_distance_m = float(np.linalg.norm(boundary[0]))
    last_distance_m = float(np.linalg.norm(boundary[-1]))
    if first_distance_m > last_distance_m:
        boundary = np.flip(boundary, axis=0)
    if len(boundary) > 1:
        distinct = np.concatenate(
            ([True], np.linalg.norm(np.diff(boundary, axis=0), axis=1) > _EPSILON_M)
        )
        boundary = boundary[distinct]
    return boundary


def _select_boundary(
    clusters: Iterable[np.ndarray], config: ScanGeometryConfig
) -> np.ndarray:
    candidates = tuple(
        _orient_boundary_near_to_far(cluster) for cluster in clusters
    )
    if not candidates:
        return np.empty((0, 2), dtype=float)

    candidates = tuple(
        cluster
        for cluster in candidates
        if (
            len(cluster) >= config.minimum_cluster_points
            and abs(float(cluster[0, 1]))
            >= config.minimum_boundary_endpoint_lateral_m
            and float(np.linalg.norm(cluster[0]))
            <= config.maximum_boundary_endpoint_distance_m
        )
    )
    if not candidates:
        return np.empty((0, 2), dtype=float)

    def score(cluster: np.ndarray) -> float:
        endpoint_distance_m = float(np.linalg.norm(cluster[0]))
        expected_distance_m = 0.5 * config.nominal_track_width_m
        forward_reach_m = max(0.0, float(np.max(cluster[:, 0])))
        return (
            -8.0 * abs(endpoint_distance_m - expected_distance_m)
            + min(forward_reach_m, config.maximum_local_horizon_m)
            + min(_polyline_length(cluster), config.maximum_local_horizon_m)
            + 0.002 * len(cluster)
        )

    return max(candidates, key=score)


def _pair_observed_boundaries(
    left: np.ndarray, right: np.ndarray, config: ScanGeometryConfig
) -> Tuple[np.ndarray, np.ndarray]:
    left_length_m = _polyline_length(left)
    right_length_m = _polyline_length(right)
    shared_length_m = min(left_length_m, right_length_m)
    stations = _sample_stations(shared_length_m, config.resample_step_m)
    if len(stations) < config.minimum_segments:
        raise ValueError("scan has insufficient paired boundary horizon")

    # Sample the shorter observed wall in metres, then pair each sample with
    # the nearest point on the other wall subject to strictly increasing
    # near-to-far station.  This establishes geometric cross sections without
    # scaling a normalized fraction by two different visible arc lengths.
    if left_length_m <= right_length_m:
        left_pairs = _interpolate_polyline(left, stations)
        right_pairs = _monotonic_nearest_polyline_points(left_pairs, right)
    else:
        right_pairs = _interpolate_polyline(right, stations)
        left_pairs = _monotonic_nearest_polyline_points(right_pairs, left)
    widths_m = np.linalg.norm(left_pairs - right_pairs, axis=1)
    valid = np.logical_and(
        widths_m >= config.minimum_track_width_m,
        widths_m <= config.maximum_track_width_m,
    )
    start, end = _longest_true_run(valid)
    if end - start < config.minimum_segments:
        raise ValueError("scan paired boundaries violate track-width gates")
    return left_pairs[start:end], right_pairs[start:end]


def _monotonic_nearest_polyline_points(
    samples: np.ndarray, boundary: np.ndarray
) -> np.ndarray:
    """Project samples to a polyline with strictly increasing arc station."""

    cumulative = _cumulative_lengths(boundary)
    if len(cumulative) < 2 or cumulative[-1] <= _EPSILON_M:
        raise ValueError("scan boundary is too short for geometric pairing")
    starts = boundary[:-1]
    vectors = boundary[1:] - starts
    lengths = np.linalg.norm(vectors, axis=1)
    valid_segments = lengths > _EPSILON_M
    if not np.any(valid_segments):
        raise ValueError("scan boundary has no non-degenerate segment")
    squared_lengths = lengths * lengths
    sample_deltas = samples[:, np.newaxis, :] - starts[np.newaxis, :, :]
    fractions = np.zeros((len(samples), len(vectors)), dtype=float)
    np.divide(
        np.sum(sample_deltas * vectors[np.newaxis, :, :], axis=2),
        squared_lengths[np.newaxis, :],
        out=fractions,
        where=valid_segments[np.newaxis, :],
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    projections = (
        starts[np.newaxis, :, :]
        + fractions[:, :, np.newaxis] * vectors[np.newaxis, :, :]
    )
    projection_stations = (
        cumulative[np.newaxis, :-1]
        + fractions * lengths[np.newaxis, :]
    )
    distances = np.linalg.norm(
        projections - samples[:, np.newaxis, :], axis=2
    )
    paired = []
    previous_station_m = -math.inf
    for sample_index in range(len(samples)):
        if sample_index:
            admissible = np.logical_and(
                valid_segments,
                projection_stations[sample_index]
                > previous_station_m + _EPSILON_M,
            )
        else:
            admissible = valid_segments
        if not np.any(admissible):
            raise ValueError(
                "scan geometric boundary pairing is not monotonic"
            )
        admissible_distances = np.where(
            admissible, distances[sample_index], math.inf
        )
        best_index = int(np.argmin(admissible_distances))
        if not math.isfinite(float(admissible_distances[best_index])):
            raise ValueError("scan geometric boundary pairing failed")
        paired.append(projections[sample_index, best_index])
        previous_station_m = float(
            projection_stations[sample_index, best_index]
        )
    return np.asarray(paired, dtype=float)


def _boundary_normals(
    boundary: np.ndarray, half_window_points: int = 3
) -> np.ndarray:
    _require_positive_integer(
        "boundary tangent half window", half_window_points
    )
    tangents = np.empty_like(boundary)
    last_index = len(boundary) - 1
    for index in range(len(boundary)):
        start_index = max(0, index - half_window_points)
        end_index = min(last_index, index + half_window_points)
        tangents[index] = boundary[end_index] - boundary[start_index]
    tangent_norms = np.linalg.norm(tangents, axis=1)
    if np.any(tangent_norms <= _EPSILON_M):
        raise ValueError("scan boundary has an undefined tangent")
    tangents /= tangent_norms[:, None]
    return np.column_stack((-tangents[:, 1], tangents[:, 0]))


def _smooth_boundary_positions(
    boundary: np.ndarray, half_window_points: int
) -> np.ndarray:
    """Return an edge-padded centred moving average of a metric polyline.

    The caller first resamples the observed wall at the configured metric
    spacing.  Consequently a five-point window has a fixed physical scale and
    cannot silently grow with raw beam spacing.  This filtered copy is used
    only to infer a missing wall; the unfiltered selected cluster remains
    independent clearance evidence in :class:`CurrentScanLocalMap`.
    """

    _require_positive_integer(
        "boundary position half window", half_window_points
    )
    values = np.asarray(boundary, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1:] != (2,)
        or len(values) == 0
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("scan boundary positions are invalid")
    window_points = 2 * half_window_points + 1
    padded = np.pad(
        values,
        ((half_window_points, half_window_points), (0, 0)),
        mode="edge",
    )
    kernel = np.full(window_points, 1.0 / float(window_points), dtype=float)
    return np.column_stack(
        tuple(
            np.convolve(padded[:, axis], kernel, mode="valid")
            for axis in range(2)
        )
    )


def _infer_missing_boundary(
    observed: np.ndarray, observed_is_left: bool, config: ScanGeometryConfig
) -> Tuple[np.ndarray, np.ndarray]:
    observed = _resample_polyline(observed, config.resample_step_m)
    if len(observed) < config.minimum_segments:
        raise ValueError("scan observed boundary is too short for inference")
    observed = _smooth_boundary_positions(
        observed, config.boundary_position_half_window_points
    )
    normals = _boundary_normals(
        observed, config.boundary_tangent_half_window_points
    )
    if observed_is_left:
        left = observed
        right = observed - config.nominal_track_width_m * normals
    else:
        right = observed
        left = observed + config.nominal_track_width_m * normals
    return left, right


def _infer_from_best_boundary(
    left: np.ndarray,
    right: np.ndarray,
    config: ScanGeometryConfig,
) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Build a conservative corridor from the best usable directly seen side.

    In a tight bend both sides can be real observations while their visible
    arc lengths differ sharply.  Normalised two-side pairing may then retain a
    locally plausible width but produce too little forward centre-line horizon.
    Treat that outcome exactly like an incompatible second cluster: keep the
    best current-scan observation and explicitly mark the other side as
    inferred.  A slightly longer cluster is not automatically stronger: it can
    be another part of the track.  Each one-side corridor must first pass the
    same origin/horizon gates as the final local map; among valid candidates,
    retain the one with the longest usable forward horizon.
    """

    candidates = []
    for observed, observed_is_left in ((left, True), (right, False)):
        if len(observed) < config.minimum_cluster_points:
            continue
        try:
            left_pairs, right_pairs = _infer_missing_boundary(
                observed, observed_is_left, config
            )
            stations, _, _, _ = _regularise_pairs(
                left_pairs, right_pairs, config
            )
        except ValueError:
            continue
        candidates.append(
            (
                float(stations[-1]),
                _polyline_length(observed),
                left_pairs,
                right_pairs,
                observed_is_left,
            )
        )
    if not candidates:
        raise ValueError("scan contains no usable one-side boundary inference")
    _, _, left_pairs, right_pairs, observed_is_left = max(
        candidates, key=lambda candidate: (candidate[0], candidate[1])
    )
    return (
        left_pairs,
        right_pairs,
        observed_is_left,
        not observed_is_left,
    )


def _regularise_pairs(
    left: np.ndarray,
    right: np.ndarray,
    config: ScanGeometryConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centres = 0.5 * (left + right)
    if len(centres) > 1:
        distinct = np.concatenate(
            ([True], np.linalg.norm(np.diff(centres, axis=0), axis=1) > _EPSILON_M)
        )
        centres = centres[distinct]
        left = left[distinct]
        right = right[distinct]

    forward = centres[:, 0] >= config.minimum_forward_x_m
    start, end = _longest_true_run(forward)
    centres = centres[start:end]
    left = left[start:end]
    right = right[start:end]
    cumulative = _cumulative_lengths(centres)
    if len(cumulative) < 2 or cumulative[-1] <= _EPSILON_M:
        raise ValueError("scan centre line has no usable forward horizon")

    initial_center_distance_m = float(np.linalg.norm(centres[0]))
    if initial_center_distance_m > config.maximum_initial_center_distance_m:
        raise ValueError(
            "scan initial centre is too far from the vehicle origin"
        )

    usable_horizon_m = min(cumulative[-1], config.maximum_local_horizon_m)
    stations = _sample_stations(usable_horizon_m, config.resample_step_m)
    if len(stations) < config.minimum_segments:
        # The default three-knot optimizer can still represent a physically
        # measured terminal sliver whose length is between one half and one
        # full nominal sample step.  The ordinary sampler quite reasonably
        # represents that sliver by its two endpoints, but rejecting it only
        # because the QP needs one interior knot can strand the vehicle in a
        # hairpin: stopping freezes the scan and the same rejection repeats
        # forever.  Insert only an interpolated midpoint on the measured
        # centre line.  No horizon or free space is extrapolated, and the
        # downstream full-footprint/current-scan certificate remains the
        # command authority.  Larger requested knot counts retain the strict
        # visibility gate.
        if (
            config.minimum_segments == 3
            and usable_horizon_m + _EPSILON_M
            >= 0.5 * config.resample_step_m
        ):
            stations = np.linspace(
                0.0, usable_horizon_m, config.minimum_segments
            )
        else:
            raise ValueError(
                "scan centre line has too few local-map segments"
            )
    regular_centres = np.column_stack(
        (
            np.interp(stations, cumulative, centres[:, 0]),
            np.interp(stations, cumulative, centres[:, 1]),
        )
    )
    regular_left = np.column_stack(
        (
            np.interp(stations, cumulative, left[:, 0]),
            np.interp(stations, cumulative, left[:, 1]),
        )
    )
    regular_right = np.column_stack(
        (
            np.interp(stations, cumulative, right[:, 0]),
            np.interp(stations, cumulative, right[:, 1]),
        )
    )
    return stations, regular_centres, regular_left, regular_right


def extract_current_scan_local_map(
    scan: LaserScanFrame, config: ScanGeometryConfig
) -> CurrentScanLocalMap:
    """Extract a paired vehicle-frame corridor from exactly one laser scan.

    A single missing side is inferred from the frozen nominal width and marked
    as such.  No usable side, insufficient horizon, or implausible paired width
    raises ``ValueError`` so the ROS adapter can brake rather than publish an
    unvalidated command.
    """

    if not isinstance(scan, LaserScanFrame):
        raise ValueError("scan must be a LaserScanFrame")
    if not isinstance(config, ScanGeometryConfig):
        raise ValueError("scan geometry config must be a ScanGeometryConfig")
    if not scan.ranges:
        raise ValueError("scan contains no ranges")

    ranges = np.asarray(scan.ranges, dtype=float)
    beam_indices = np.arange(len(ranges), dtype=int)
    angles = scan.angle_min_rad + beam_indices.astype(float) * scan.angle_increment_rad
    valid = np.logical_and.reduce(
        (
            np.isfinite(ranges),
            ranges >= max(scan.range_min_m, _EPSILON_M),
            ranges <= scan.range_max_m,
            np.abs(angles) <= config.forward_half_angle_rad,
        )
    )
    if not np.any(valid):
        raise ValueError("scan contains no finite in-range forward returns")

    valid_ranges = ranges[valid]
    valid_angles = angles[valid]
    valid_indices = beam_indices[valid]
    points = np.column_stack(
        (
            valid_ranges * np.cos(valid_angles) + config.laser_x_offset_m,
            valid_ranges * np.sin(valid_angles),
        )
    )
    # Corridor construction is forward-only, but collision evidence is not.
    # The rectangular vehicle footprint extends behind ``base_link``; dropping
    # an otherwise valid near-rear return here can therefore hide a current
    # footprint conflict.  Preserve every finite, in-range, configured-FOV
    # endpoint for the independent raw-scan clearance check, then apply the
    # forward-x gate only to the points used for boundary clustering.
    forward_obstacle_points = tuple(
        Point2D(float(point[0]), float(point[1])) for point in points
    )
    forward = points[:, 0] >= config.minimum_forward_x_m
    points = points[forward]
    valid_indices = valid_indices[forward]
    if len(points) < config.minimum_cluster_points:
        raise ValueError("scan contains too few usable forward points")

    left = _select_boundary(
        _side_clusters(valid_indices, points, 1.0, config), config
    )
    right = _select_boundary(
        _side_clusters(valid_indices, points, -1.0, config), config
    )
    left_observed = len(left) >= config.minimum_cluster_points
    right_observed = len(right) >= config.minimum_cluster_points
    if not (left_observed or right_observed):
        raise ValueError("scan contains no usable left or right boundary")

    paired_two_observed_sides = False
    if left_observed and right_observed:
        try:
            left_pairs, right_pairs = _pair_observed_boundaries(left, right, config)
            paired_two_observed_sides = True
        except ValueError:
            # A geometrically incompatible second cluster is more likely another
            # part of the track than the opposing wall.  Keep the stronger local
            # observation and mark the other side inferred instead of claiming a
            # directly observed but impossible corridor.
            (
                left_pairs,
                right_pairs,
                left_observed,
                right_observed,
            ) = _infer_from_best_boundary(left, right, config)
    elif left_observed:
        left_pairs, right_pairs = _infer_missing_boundary(left, True, config)
    else:
        left_pairs, right_pairs = _infer_missing_boundary(right, False, config)

    try:
        stations, centres, left_pairs, right_pairs = _regularise_pairs(
            left_pairs, right_pairs, config
        )
    except ValueError:
        if not paired_two_observed_sides:
            raise
        (
            left_pairs,
            right_pairs,
            left_observed,
            right_observed,
        ) = _infer_from_best_boundary(left, right, config)
        stations, centres, left_pairs, right_pairs = _regularise_pairs(
            left_pairs, right_pairs, config
        )
    segments = []
    for station_m, centre, left_point, right_point in zip(
        stations, centres, left_pairs, right_pairs
    ):
        left_width_m = float(np.linalg.norm(left_point - centre))
        right_width_m = float(np.linalg.norm(right_point - centre))
        track_width_m = left_width_m + right_width_m
        if not (
            config.minimum_track_width_m
            <= track_width_m
            <= config.maximum_track_width_m
        ):
            raise ValueError("scan regularised corridor violates track-width gates")
        segments.append(
            LocalMapSegment(
                float(station_m),
                Point2D(float(centre[0]), float(centre[1])),
                Point2D(float(left_point[0]), float(left_point[1])),
                Point2D(float(right_point[0]), float(right_point[1])),
                left_width_m,
                right_width_m,
            )
        )

    if len(segments) < config.minimum_segments:
        raise ValueError("scan produced too few local-map segments")
    return CurrentScanLocalMap(
        tuple(segments),
        left_observed,
        right_observed,
        scan.stamp_s,
        "base_link",
        forward_obstacle_points,
        tuple(
            Point2D(float(point[0]), float(point[1])) for point in left
        )
        if left_observed
        else (),
        tuple(
            Point2D(float(point[0]), float(point[1])) for point in right
        )
        if right_observed
        else (),
    )


__all__ = (
    "LaserScanFrame",
    "ScanGeometryConfig",
    "LocalMapSegment",
    "CurrentScanLocalMap",
    "extract_current_scan_local_map",
)
