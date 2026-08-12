"""ROS-free current-scan reference optimization and speed profiling.

The pipeline is intentionally local: it accepts one
:class:`~vda_rhp_core.scan_geometry.CurrentScanLocalMap`, preserves that
scan's source stamp, and emits an open ``base_link`` trajectory.  It never
accepts a map pose, history, or a relabelled coordinate frame.

The paper's point-count policy is applied after the optimizer's validated
origin preprocessing: fewer than 10 points keep the measured corridor widths,
10--29 points use the near-turn width schedule, and 30 or more points use the
long-straight schedule.  Every section still runs the minimum-curvature QP.
The scheduled bounds are intersected with conservative distances to every
directly observed boundary and raw scan endpoint, rather than with same-index
paired points whose normalized arc lengths need not describe a cross section.
An inferred side remains a planning bound but is never relabelled as physical
collision evidence.  The reported clearance is then measured again from the
complete rectangular vehicle footprint along the final trajectory; it is
never copied from the required threshold.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional, Tuple

import numpy as np

from vda_rhp_core.models import Point2D, Trajectory
from vda_rhp_core.reference_optimizer import (
    MinimumCurvatureOptimizer,
    ReferenceOptimizationConfig,
    ReferenceOptimizationError,
    ReferenceProblem,
    ReferenceProblemSegment,
    _reference_source_segments,
    prepare_reference_problem,
)
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment
from vda_rhp_core.speed_profile import (
    SpeedProfileLimits,
    forward_backward_speed_profile,
)
from vda_rhp_core.vehicle_contract import VehicleContract


_OUTPUT_FRAME = "base_link"
_CLEARANCE_GUARD_M = 1.0e-6
_FINAL_CLEARANCE_GUARD_M = 1.0e-6
_GEOMETRY_TOLERANCE_M = 1.0e-9
_OPTIMIZED_SOURCE = "MINIMUM_CURVATURE_QP"
_CERTIFIED_RECOVERY_ARC_SOURCE = "CURRENT_SCAN_CERTIFIED_RECOVERY_ARC"
_PAPER_SCHEDULED_MODE = "paper_scheduled"
_CONTRACT_ONLY_MODE = "contract_only"
_CONTRACT_TRUST_REGION_MODE = "contract_trust_region"
_CONTRACT_HEADING_RECOVERY_MODE = "contract_heading_recovery"
_CERTIFIED_RECOVERY_ARC_MODE = "certified_recovery_arc"
_CERTIFIED_RECOVERY_ARC_STATUS = "not_run_certified_recovery_arc"
_SAFE_PREFIX_LENGTH_GUARD_M = 1.0e-6
# N*T is 0.625 s.  The preferred prefix covers that complete optimization
# horizon at its own profiled speed; the stricter finite-stop and current-scan
# rollout checks independently include the following command interval.
_SAFE_PREFIX_PREFERRED_LOOKAHEAD_S = 0.625
_THREE_POINT_TERMINAL_FRACTIONS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
_SAFE_PREFIX_MAXIMUM_POINT_COUNT_ATTEMPTS = 5
_HEADING_RECOVERY_RATIOS = (0.10, 0.15, 0.20, 0.25)
# The recovery primitive is deliberately finite and deterministic.  Ratios
# stay below the immutable steering-angle limit so floating-point curvature
# reconstruction cannot accidentally cross the hardware contract.  Both turn
# directions are tested because a returning scan wall can make the safe escape
# direction differ from the centerline's first measured bend.
_RECOVERY_ARC_CURVATURE_RATIOS = (
    0.0,
    -0.25,
    0.25,
    -0.50,
    0.50,
    -0.70,
    0.70,
    -0.82,
    0.82,
    -0.90,
    0.90,
    -0.94,
    0.94,
    -0.98,
    0.98,
)
_CORRIDOR_CONTRACT_INFEASIBLE = (
    "corridor cannot satisfy vehicle-contract minimum clearance"
)
_VALID_CONSTRAINT_MODES = frozenset(
    (
        _PAPER_SCHEDULED_MODE,
        _CONTRACT_ONLY_MODE,
        _CONTRACT_TRUST_REGION_MODE,
        _CONTRACT_HEADING_RECOVERY_MODE,
        _CERTIFIED_RECOVERY_ARC_MODE,
    )
)
_TRUST_REGION_RATIOS = (0.5, 0.25, 0.0)
_SAFE_PREFIX_MODE_PRIORITY = {
    _CONTRACT_HEADING_RECOVERY_MODE: 0,
    _CONTRACT_TRUST_REGION_MODE: 1,
    _CONTRACT_ONLY_MODE: 2,
    _PAPER_SCHEDULED_MODE: 3,
}


class ReferencePipelineError(ValueError):
    """A fail-closed input, corridor, optimization, or profiling failure."""


def _require_finite(description: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ReferencePipelineError(
            "{} must be a finite number".format(description)
        )
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ReferencePipelineError("{} must be finite".format(description))
    return float(value)


def _require_nonnegative(description: str, value: Real) -> float:
    result = _require_finite(description, value)
    if result < 0.0:
        raise ReferencePipelineError(
            "{} must be non-negative".format(description)
        )
    return result


def _require_positive(description: str, value: Real) -> float:
    result = _require_finite(description, value)
    if result <= 0.0:
        raise ReferencePipelineError("{} must be positive".format(description))
    return result


@dataclass(frozen=True)
class _PreparedPointEvidence:
    """One immutable vector form shared by every candidate in a scan."""

    coordinates_m: np.ndarray
    guards_m: np.ndarray

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates_m, dtype=float)
        guards = np.asarray(self.guards_m, dtype=float)
        if (
            coordinates.ndim != 2
            or coordinates.shape[1:] != (2,)
            or guards.shape != (len(coordinates),)
            or not np.all(np.isfinite(coordinates))
            or not np.all(np.isfinite(guards))
            or np.any(guards < 0.0)
        ):
            raise ReferencePipelineError(
                "prepared point evidence is invalid"
            )
        coordinates.setflags(write=False)
        guards.setflags(write=False)
        object.__setattr__(self, "coordinates_m", coordinates)
        object.__setattr__(self, "guards_m", guards)


@dataclass(frozen=True)
class _PreparedPolylineEvidence:
    """Immutable numeric wall form shared by every gate in one scan."""

    coordinates_m: np.ndarray
    half_segment_lengths_m: np.ndarray

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates_m, dtype=float)
        half_lengths = np.asarray(
            self.half_segment_lengths_m, dtype=float
        )
        if (
            coordinates.ndim != 2
            or coordinates.shape[1:] != (2,)
            or len(coordinates) < 2
            or half_lengths.shape != (len(coordinates) - 1,)
            or not np.all(np.isfinite(coordinates))
            or not np.all(np.isfinite(half_lengths))
            or np.any(half_lengths < 0.0)
        ):
            raise ReferencePipelineError(
                "prepared polyline evidence is invalid"
            )
        coordinates.setflags(write=False)
        half_lengths.setflags(write=False)
        object.__setattr__(self, "coordinates_m", coordinates)
        object.__setattr__(self, "half_segment_lengths_m", half_lengths)


def _prepare_polyline_evidence(polyline):
    points = tuple(polyline)
    if not points:
        return None
    if len(points) < 2 or any(
        not isinstance(point, Point2D) for point in points
    ):
        raise ReferencePipelineError("observed wall polyline is invalid")
    coordinates = np.asarray(
        [(point.x, point.y) for point in points], dtype=float
    )
    return _PreparedPolylineEvidence(
        coordinates,
        0.5 * np.linalg.norm(np.diff(coordinates, axis=0), axis=1),
    )


@dataclass(frozen=True)
class ReferencePipelineConfig:
    """The policy values not already owned by the vehicle contract."""

    maximum_speed_mps: float = 1.0
    turning_speed_ratio: float = 0.55
    near_turn_speed_ratio: float = 0.80
    curvature_turning_threshold_inv_m: float = 0.75
    optimizer_safety_margin_m: float = 0.05
    minimum_safe_prefix_length_m: float = 0.35

    def __post_init__(self) -> None:
        _require_positive("pipeline maximum speed", self.maximum_speed_mps)
        _require_positive("turning speed ratio", self.turning_speed_ratio)
        _require_positive(
            "near-turn speed ratio", self.near_turn_speed_ratio
        )
        _require_positive(
            "curvature turning threshold",
            self.curvature_turning_threshold_inv_m,
        )
        if self.turning_speed_ratio > self.near_turn_speed_ratio:
            raise ReferencePipelineError(
                "turning speed ratio must not exceed near-turn ratio"
            )
        if self.near_turn_speed_ratio > 1.0:
            raise ReferencePipelineError(
                "near-turn speed ratio must not exceed one"
            )
        _require_nonnegative(
            "optimizer safety margin", self.optimizer_safety_margin_m
        )
        _require_positive(
            "minimum safe-prefix length",
            self.minimum_safe_prefix_length_m,
        )


@dataclass(frozen=True)
class ReferencePipelineDiagnostics:
    """Small, immutable evidence record for one completed local reference."""

    section: str
    point_count: int
    reference_source: str
    optimizer_status: str
    optimizer_iterations: int
    optimizer_workspace_reused: bool
    required_minimum_clearance_m: float
    measured_minimum_clearance_m: float
    constraint_mode: str = _PAPER_SCHEDULED_MODE
    schedule_applied: bool = True
    trust_region_ratio: float = 1.0
    safe_prefix_applied: bool = False

    def __post_init__(self) -> None:
        if self.section not in {"turning", "near_turn", "long_straight"}:
            raise ValueError("pipeline diagnostic section is invalid")
        if (
            isinstance(self.point_count, bool)
            or not isinstance(self.point_count, Integral)
            or self.point_count < 3
        ):
            raise ValueError("pipeline diagnostic point count is invalid")
        if self.reference_source not in {
            _OPTIMIZED_SOURCE,
            _CERTIFIED_RECOVERY_ARC_SOURCE,
        }:
            raise ValueError("pipeline diagnostic reference source is invalid")
        if not isinstance(self.optimizer_status, str) or not (
            self.optimizer_status.strip()
        ):
            raise ValueError("pipeline diagnostic optimizer status is invalid")
        if (
            isinstance(self.optimizer_iterations, bool)
            or not isinstance(self.optimizer_iterations, Integral)
            or self.optimizer_iterations < 0
        ):
            raise ValueError("pipeline optimizer iterations are invalid")
        if not isinstance(self.optimizer_workspace_reused, bool):
            raise ValueError("pipeline workspace reuse flag must be bool")
        if self.constraint_mode not in _VALID_CONSTRAINT_MODES:
            raise ValueError("pipeline constraint mode is invalid")
        if not isinstance(self.schedule_applied, bool):
            raise ValueError("pipeline schedule flag must be bool")
        if not isinstance(self.safe_prefix_applied, bool):
            raise ValueError("pipeline safe-prefix flag must be bool")
        trust_region_ratio = _require_finite(
            "diagnostic trust-region ratio", self.trust_region_ratio
        )
        if not 0.0 <= trust_region_ratio <= 1.0:
            raise ValueError("pipeline trust-region ratio is invalid")
        is_recovery_arc = (
            self.constraint_mode == _CERTIFIED_RECOVERY_ARC_MODE
        )
        if is_recovery_arc:
            if (
                self.reference_source != _CERTIFIED_RECOVERY_ARC_SOURCE
                or self.optimizer_status != _CERTIFIED_RECOVERY_ARC_STATUS
                or self.optimizer_iterations != 0
                or self.optimizer_workspace_reused
                or self.schedule_applied
                or trust_region_ratio != 0.0
                or not self.safe_prefix_applied
            ):
                raise ValueError(
                    "certified recovery-arc diagnostics are inconsistent"
                )
        elif self.reference_source != _OPTIMIZED_SOURCE:
            raise ValueError(
                "optimized pipeline diagnostics have a non-QP source"
            )
        elif self.constraint_mode == _PAPER_SCHEDULED_MODE:
            if not self.schedule_applied or trust_region_ratio != 1.0:
                raise ValueError("paper schedule diagnostics are inconsistent")
        elif self.constraint_mode == _CONTRACT_ONLY_MODE:
            if self.schedule_applied or trust_region_ratio != 1.0:
                raise ValueError("contract-only diagnostics are inconsistent")
        elif self.schedule_applied or trust_region_ratio >= 1.0:
            raise ValueError("trust-region diagnostics are inconsistent")
        required = _require_nonnegative(
            "diagnostic required clearance",
            self.required_minimum_clearance_m,
        )
        measured = _require_nonnegative(
            "diagnostic measured clearance",
            self.measured_minimum_clearance_m,
        )
        if measured < required:
            raise ValueError("pipeline diagnostic clearance is below contract")


@dataclass(frozen=True)
class ReferencePipelineResult:
    trajectory: Trajectory
    diagnostics: ReferencePipelineDiagnostics

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, Trajectory):
            raise ValueError("pipeline result trajectory is invalid")
        if not isinstance(self.diagnostics, ReferencePipelineDiagnostics):
            raise ValueError("pipeline result diagnostics are invalid")
        if not math.isclose(
            self.trajectory.minimum_clearance_m,
            self.diagnostics.measured_minimum_clearance_m,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("trajectory and diagnostic clearance disagree")


def _raw_segments_for_problem(
    local_map: CurrentScanLocalMap,
    minimum_spacing_m: float,
) -> Tuple[LocalMapSegment, ...]:
    """Mirror the public problem preparation's documented point selection."""

    try:
        return _reference_source_segments(local_map, minimum_spacing_m)
    except (AttributeError, TypeError, ValueError) as error:
        raise ReferencePipelineError(str(error)) from error


def _boundary_polylines(
    raw_segments: Tuple[LocalMapSegment, ...],
) -> Tuple[Tuple[Point2D, ...], Tuple[Point2D, ...]]:
    """Snapshot the complete scan-derived walls used by this problem."""

    if len(raw_segments) < 2:
        raise ReferencePipelineError(
            "corridor boundary polylines require at least two points"
        )
    left = tuple(segment.left_boundary for segment in raw_segments)
    right = tuple(segment.right_boundary for segment in raw_segments)
    for name, polyline in (("left", left), ("right", right)):
        if not any(
            math.hypot(end.x - start.x, end.y - start.y)
            > _GEOMETRY_TOLERANCE_M
            for start, end in zip(polyline, polyline[1:])
        ):
            raise ReferencePipelineError(
                "{} corridor boundary polyline is degenerate".format(name)
            )
    return left, right


def _densified_observed_boundary_points(
    observed_left_polyline: Tuple[Point2D, ...],
    observed_right_polyline: Tuple[Point2D, ...],
    maximum_step_m: float,
) -> Tuple[Tuple[Point2D, ...], Tuple[float, ...]]:
    """Return raw-wall samples and conservative Hausdorff guards.

    Each source segment is split uniformly so neighboring samples are no
    farther apart than ``maximum_step_m``.  Every point on that continuous
    segment is therefore within half the actual subdivision spacing of at
    least one returned sample.  Subtracting the matching half-spacing from
    point-to-footprint distance is a lower bound on the exact continuous-wall
    clearance, so this representation may reject a marginally safe path but
    can never authorize an unsafe one.
    """

    maximum_step = _require_positive(
        "observed-boundary densification step", maximum_step_m
    )
    dense_points = []
    point_guards_m = []
    for name, polyline in (
        ("left", tuple(observed_left_polyline)),
        ("right", tuple(observed_right_polyline)),
    ):
        if len(polyline) == 1:
            raise ReferencePipelineError(
                "{} observed boundary requires at least two points".format(
                    name
                )
            )
        if any(not isinstance(point, Point2D) for point in polyline):
            raise ReferencePipelineError(
                "{} observed boundary contains an invalid point".format(name)
            )
        if not polyline:
            continue

        coordinates_m = np.asarray(
            [(point.x, point.y) for point in polyline], dtype=float
        )
        segment_lengths_m = np.linalg.norm(
            np.diff(coordinates_m, axis=0), axis=1
        )
        if (
            np.all(segment_lengths_m > _GEOMETRY_TOLERANCE_M)
            and np.all(segment_lengths_m <= maximum_step)
        ):
            # Raw scan wall points normally already lie below the requested
            # spacing.  The general loop below would recreate every immutable
            # Point2D and repeatedly discover the same shared vertices.  For
            # this common case the exact guards are simply half of each source
            # segment, with an interior vertex taking the larger adjacent
            # guard.  No geometry or Hausdorff allowance changes.
            segment_guards_m = (
                0.5 * segment_lengths_m + _GEOMETRY_TOLERANCE_M
            )
            guards_m = np.empty(len(polyline), dtype=float)
            guards_m[0] = segment_guards_m[0]
            guards_m[-1] = segment_guards_m[-1]
            if len(polyline) > 2:
                guards_m[1:-1] = np.maximum(
                    segment_guards_m[:-1], segment_guards_m[1:]
                )
            dense_points.extend(polyline)
            point_guards_m.extend(float(value) for value in guards_m)
            continue

        previous_end_index = None
        for start, end in zip(polyline, polyline[1:]):
            length_m = math.hypot(end.x - start.x, end.y - start.y)
            subdivisions = max(1, int(math.ceil(length_m / maximum_step)))
            spacing_m = length_m / float(subdivisions)
            guard_m = (
                0.0
                if spacing_m == 0.0
                else 0.5 * spacing_m + _GEOMETRY_TOLERANCE_M
            )

            if previous_end_index is None:
                dense_points.append(start)
                point_guards_m.append(guard_m)
                previous_end_index = len(dense_points) - 1
            else:
                # The shared vertex covers half of both adjacent segments.
                # Keeping the larger radius preserves both coverage proofs.
                point_guards_m[previous_end_index] = max(
                    point_guards_m[previous_end_index], guard_m
                )

            for step in range(1, subdivisions + 1):
                if step == subdivisions:
                    point = end
                else:
                    fraction = float(step) / float(subdivisions)
                    point = Point2D(
                        start.x + fraction * (end.x - start.x),
                        start.y + fraction * (end.y - start.y),
                    )
                if point == dense_points[-1]:
                    point_guards_m[-1] = max(
                        point_guards_m[-1], guard_m
                    )
                    previous_end_index = len(dense_points) - 1
                    continue
                dense_points.append(point)
                point_guards_m.append(guard_m)
                previous_end_index = len(dense_points) - 1

        # A malformed all-duplicate polyline is still represented by its one
        # physical point with a zero guard and therefore remains fail-closed.
        if previous_end_index is None:
            dense_points.append(polyline[0])
            point_guards_m.append(0.0)

    return tuple(dense_points), tuple(point_guards_m)


def _dominance_reduced_point_evidence(
    obstacle_points: Tuple[Point2D, ...],
    observed_boundary_points: Tuple[Point2D, ...],
    observed_boundary_guards_m: Tuple[float, ...],
) -> Tuple[Tuple[Point2D, ...], Tuple[float, ...]]:
    """Drop only exact point evidence dominated by a larger guard.

    Directly observed boundary vertices are also retained as raw scan
    endpoints.  The densified wall representation assigns those same
    coordinates a non-negative Hausdorff guard, so evaluating the unguarded
    duplicate can never lower either the ordinary or directional clearance.
    Retaining the maximum guard at each exact coordinate therefore preserves
    the conservative minimum while avoiding a large duplicate broadcast at
    every candidate check.
    """

    if len(observed_boundary_points) != len(
        observed_boundary_guards_m
    ):
        raise ReferencePipelineError(
            "observed-boundary points and guards disagree"
        )
    if any(
        not math.isfinite(guard_m) or guard_m < 0.0
        for guard_m in observed_boundary_guards_m
    ):
        raise ReferencePipelineError(
            "observed-boundary guards must be finite and non-negative"
        )

    raw_points = tuple(obstacle_points)
    wall_points = tuple(observed_boundary_points)
    combined_points = raw_points + wall_points
    if any(not isinstance(point, Point2D) for point in combined_points):
        raise ReferencePipelineError(
            "point evidence contains an invalid point"
        )
    if not combined_points:
        return (), ()

    coordinates_m = np.asarray(
        [(point.x, point.y) for point in combined_points], dtype=float
    )
    guards_m = np.asarray(
        (0.0,) * len(raw_points) + tuple(observed_boundary_guards_m),
        dtype=float,
    )
    # ``np.unique`` performs the same exact-coordinate grouping as the former
    # Point2D dictionary, while ``maximum.at`` retains the dominating guard.
    # Reorder by first occurrence so public evidence ordering and deterministic
    # diagnostics remain unchanged (raw scan order first, new wall points
    # second).  This removes thousands of Python dataclass hash operations per
    # admitted scan without approximating a coordinate or guard.
    unused_unique, first_indices, inverse = np.unique(
        coordinates_m,
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    maximum_guards_m = np.zeros(len(first_indices), dtype=float)
    np.maximum.at(maximum_guards_m, inverse, guards_m)
    first_occurrence_order = np.argsort(first_indices)
    ordered_indices = first_indices[first_occurrence_order]
    return (
        tuple(combined_points[int(index)] for index in ordered_indices),
        tuple(
            float(value)
            for value in maximum_guards_m[first_occurrence_order]
        ),
    )


def _prepare_point_evidence(
    obstacle_points: Tuple[Point2D, ...],
    observed_boundary_points: Tuple[Point2D, ...],
    observed_boundary_guards_m: Tuple[float, ...],
) -> _PreparedPointEvidence:
    points, guards_m = _dominance_reduced_point_evidence(
        obstacle_points,
        observed_boundary_points,
        observed_boundary_guards_m,
    )
    coordinates = np.asarray(
        [(point.x, point.y) for point in points], dtype=float
    ).reshape((-1, 2))
    return _PreparedPointEvidence(
        coordinates,
        np.asarray(guards_m, dtype=float),
    )


class CurrentScanClearanceContext:
    """Prepared, identity-bound collision evidence for exactly one scan.

    Candidate selection, commit reuse, MPC prediction, and braking-backup
    checks all consume the same immutable raw endpoints and observed walls.
    Preparing those 1080-beam arrays independently at every gate wastes much
    of the 125 ms control period without adding evidence.  This context is
    built only from validated domain objects and refuses reuse with an equal
    but different scan or vehicle contract.
    """

    __slots__ = (
        "_sealed",
        "_local_map",
        "_vehicle_contract",
        "left_polyline",
        "right_polyline",
        "observed_left_polyline",
        "observed_right_polyline",
        "prepared_observed_left_polyline",
        "prepared_observed_right_polyline",
        "observed_boundary_points",
        "observed_boundary_guards_m",
        "prepared_point_evidence",
        "prepared_raw_point_evidence",
    )

    def __init__(
        self,
        local_map: CurrentScanLocalMap,
        vehicle_contract: VehicleContract,
    ) -> None:
        object.__setattr__(self, "_sealed", False)
        if not isinstance(local_map, CurrentScanLocalMap):
            raise ReferencePipelineError(
                "clearance context requires a current scan"
            )
        if not isinstance(vehicle_contract, VehicleContract):
            raise ReferencePipelineError(
                "clearance context requires a vehicle contract"
            )
        if local_map.frame_id != _OUTPUT_FRAME:
            raise ReferencePipelineError(
                "clearance context scan must use base_link"
            )
        left_polyline, right_polyline = _boundary_polylines(
            tuple(local_map.segments)
        )
        observed_left_polyline = tuple(
            local_map.observed_left_boundary_points
        )
        observed_right_polyline = tuple(
            local_map.observed_right_boundary_points
        )
        # The guarded samples are a cheap conservative lower bound on each
        # continuous observed wall.  A value above the caller's contract
        # threshold is already a proof and avoids the more expensive exact
        # rectangle-to-segment pass.  A marginal guarded value is never used
        # to reject a path: the gate recomputes raw endpoints and exact walls,
        # resolving cases such as 0.434 m exact clearance versus a 0.414 m
        # sampled lower bound without changing the 0.43 m contract.
        observed_points, observed_guards_m = (
            _densified_observed_boundary_points(
                observed_left_polyline,
                observed_right_polyline,
                0.5 * vehicle_contract.collision_check_ds_m,
            )
        )
        prepared = _prepare_point_evidence(
            local_map.forward_obstacle_points,
            observed_points,
            observed_guards_m,
        )
        raw_coordinates_m = np.asarray(
            [
                (point.x, point.y)
                for point in local_map.forward_obstacle_points
            ],
            dtype=float,
        ).reshape((-1, 2))
        prepared_raw = _PreparedPointEvidence(
            raw_coordinates_m,
            np.zeros(len(raw_coordinates_m), dtype=float),
        )
        self._local_map = local_map
        self._vehicle_contract = vehicle_contract
        self.left_polyline = left_polyline
        self.right_polyline = right_polyline
        self.observed_left_polyline = observed_left_polyline
        self.observed_right_polyline = observed_right_polyline
        self.prepared_observed_left_polyline = (
            _prepare_polyline_evidence(observed_left_polyline)
        )
        self.prepared_observed_right_polyline = (
            _prepare_polyline_evidence(observed_right_polyline)
        )
        self.observed_boundary_points = observed_points
        self.observed_boundary_guards_m = observed_guards_m
        self.prepared_point_evidence = prepared
        self.prepared_raw_point_evidence = prepared_raw
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("clearance context is immutable")
        object.__setattr__(self, name, value)

    def require_identity(
        self,
        local_map: CurrentScanLocalMap,
        vehicle_contract: VehicleContract,
    ) -> None:
        if self._local_map is not local_map:
            raise ReferencePipelineError(
                "clearance context does not belong to this current scan"
            )
        if self._vehicle_contract is not vehicle_contract:
            raise ReferencePipelineError(
                "clearance context does not belong to this vehicle contract"
            )


def _resolve_clearance_context(
    local_map: CurrentScanLocalMap,
    vehicle_contract: VehicleContract,
    clearance_context: Optional[CurrentScanClearanceContext],
) -> CurrentScanClearanceContext:
    if clearance_context is None:
        return CurrentScanClearanceContext(local_map, vehicle_contract)
    if not isinstance(clearance_context, CurrentScanClearanceContext):
        raise ReferencePipelineError(
            "current-scan clearance context is invalid"
        )
    clearance_context.require_identity(local_map, vehicle_contract)
    return clearance_context


def _safe_prefix_attempt_priority(
    candidate_mode: str, full_clearance_m: Optional[float]
) -> Tuple[int, float, int]:
    """Try unevaluated full candidates before repeatedly trimming bad ones.

    A full trajectory can be unevaluated because its tracking contract fails,
    while a shorter terminal-stop prefix of the same optimized polyline is
    valid.  Such attempts contain no evidence that their prefixes are unsafe,
    so they precede candidates whose complete geometry was already measured
    below the clearance gate.  Every prefix still passes the identical speed,
    footprint, raw-scan, and tracking-contract checks before acceptance.
    """

    mode_priority = _SAFE_PREFIX_MODE_PRIORITY[candidate_mode]
    if full_clearance_m is None:
        return 0, float(mode_priority), mode_priority
    return 1, -float(full_clearance_m), mode_priority


def _bounded_strict_prefix_point_counts(
    total_point_count: int,
) -> Tuple[int, ...]:
    """Return a real-time-bounded longest-to-shortest prefix schedule.

    Exhaustively testing every strict prefix made one infeasible 17-knot
    start-up scan run the full speed and tracking contracts 128 times.  A
    receding-horizon controller may safely decline untested fallback lengths,
    so sample the prefix scale geometrically and always retain both the
    longest strict prefix and the canonical three-knot terminal stop.  Every
    returned option still receives all ordinary authorization checks.
    """

    if (
        isinstance(total_point_count, bool)
        or not isinstance(total_point_count, Integral)
        or total_point_count < 4
    ):
        raise ReferencePipelineError(
            "strict-prefix point count must be at least four"
        )
    maximum_count = int(total_point_count) - 1
    if maximum_count == 3:
        return (3,)

    counts = [maximum_count]
    exponent = 1
    while len(counts) < (
        _SAFE_PREFIX_MAXIMUM_POINT_COUNT_ATTEMPTS - 1
    ):
        scaled = 3.0 + (maximum_count - 3.0) * (0.5 ** exponent)
        count = max(4, min(maximum_count - 1, int(round(scaled))))
        if count not in counts:
            counts.append(count)
        if count <= 4:
            break
        exponent += 1
    counts.append(3)
    return tuple(sorted(set(counts), reverse=True))


def _point_to_segment_distance(
    point: Point2D, start: Point2D, end: Point2D
) -> float:
    dx_m = end.x - start.x
    dy_m = end.y - start.y
    length_squared_m2 = dx_m * dx_m + dy_m * dy_m
    if length_squared_m2 <= _GEOMETRY_TOLERANCE_M * _GEOMETRY_TOLERANCE_M:
        return math.hypot(point.x - start.x, point.y - start.y)
    fraction = (
        (point.x - start.x) * dx_m
        + (point.y - start.y) * dy_m
    ) / length_squared_m2
    fraction = min(1.0, max(0.0, fraction))
    closest_x_m = start.x + fraction * dx_m
    closest_y_m = start.y + fraction * dy_m
    return math.hypot(point.x - closest_x_m, point.y - closest_y_m)


def _point_to_polyline_distance(
    point: Point2D, polyline: Tuple[Point2D, ...]
) -> float:
    distance_m = min(
        _point_to_segment_distance(point, start, end)
        for start, end in zip(polyline, polyline[1:])
    )
    if not math.isfinite(distance_m):
        raise ReferencePipelineError(
            "corridor polyline distance is non-finite"
        )
    return distance_m


def _orientation(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _point_on_segment(point: Point2D, start: Point2D, end: Point2D) -> bool:
    if abs(_orientation(start, end, point)) > _GEOMETRY_TOLERANCE_M:
        return False
    return (
        min(start.x, end.x) - _GEOMETRY_TOLERANCE_M
        <= point.x
        <= max(start.x, end.x) + _GEOMETRY_TOLERANCE_M
        and min(start.y, end.y) - _GEOMETRY_TOLERANCE_M
        <= point.y
        <= max(start.y, end.y) + _GEOMETRY_TOLERANCE_M
    )


def _segments_intersect(
    first_start: Point2D,
    first_end: Point2D,
    second_start: Point2D,
    second_end: Point2D,
) -> bool:
    first_a = _orientation(first_start, first_end, second_start)
    first_b = _orientation(first_start, first_end, second_end)
    second_a = _orientation(second_start, second_end, first_start)
    second_b = _orientation(second_start, second_end, first_end)
    if (
        first_a * first_b < -_GEOMETRY_TOLERANCE_M
        and second_a * second_b < -_GEOMETRY_TOLERANCE_M
    ):
        return True
    return any(
        (
            abs(value) <= _GEOMETRY_TOLERANCE_M
            and _point_on_segment(point, start, end)
        )
        for value, point, start, end in (
            (first_a, second_start, first_start, first_end),
            (first_b, second_end, first_start, first_end),
            (second_a, first_start, second_start, second_end),
            (second_b, first_end, second_start, second_end),
        )
    )


def _segment_to_segment_distance(
    first_start: Point2D,
    first_end: Point2D,
    second_start: Point2D,
    second_end: Point2D,
) -> float:
    if _segments_intersect(
        first_start, first_end, second_start, second_end
    ):
        return 0.0
    return min(
        _point_to_segment_distance(first_start, second_start, second_end),
        _point_to_segment_distance(first_end, second_start, second_end),
        _point_to_segment_distance(second_start, first_start, first_end),
        _point_to_segment_distance(second_end, first_start, first_end),
    )


def _footprint_corners(
    x_m: float,
    y_m: float,
    yaw_rad: float,
    vehicle_length_m: float,
    vehicle_width_m: float,
) -> Tuple[Point2D, ...]:
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    half_length_m = 0.5 * vehicle_length_m
    half_width_m = 0.5 * vehicle_width_m
    corners = []
    for longitudinal_m, lateral_m in (
        (-half_length_m, half_width_m),
        (-half_length_m, -half_width_m),
        (half_length_m, -half_width_m),
        (half_length_m, half_width_m),
    ):
        corners.append(
            Point2D(
                x_m + cosine * longitudinal_m - sine * lateral_m,
                y_m + sine * longitudinal_m + cosine * lateral_m,
            )
        )
    return tuple(corners)


def _footprint_to_polyline_distance(
    corners: Tuple[Point2D, ...],
    polyline: Tuple[Point2D, ...],
) -> float:
    footprint_edges = tuple(
        zip(corners, corners[1:] + corners[:1])
    )
    distance_m = math.inf
    for wall_start, wall_end in zip(polyline, polyline[1:]):
        for edge_start, edge_end in footprint_edges:
            distance_m = min(
                distance_m,
                _segment_to_segment_distance(
                    edge_start, edge_end, wall_start, wall_end
                ),
            )
            if distance_m <= _GEOMETRY_TOLERANCE_M:
                return 0.0
    if not math.isfinite(distance_m):
        raise ReferencePipelineError(
            "footprint clearance distance is non-finite"
        )
    return distance_m


def _point_to_footprint_distance(
    point: Point2D,
    x_m: float,
    y_m: float,
    yaw_rad: float,
    vehicle_length_m: float,
    vehicle_width_m: float,
) -> float:
    """Exact point-to-filled-rectangle distance in the vehicle frame."""

    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    dx_m = point.x - x_m
    dy_m = point.y - y_m
    local_x_m = cosine * dx_m + sine * dy_m
    local_y_m = -sine * dx_m + cosine * dy_m
    outside_x_m = max(0.0, abs(local_x_m) - 0.5 * vehicle_length_m)
    outside_y_m = max(0.0, abs(local_y_m) - 0.5 * vehicle_width_m)
    return math.hypot(outside_x_m, outside_y_m)


def _footprint_to_obstacle_points_distance(
    obstacle_points: Tuple[Point2D, ...],
    x_m: float,
    y_m: float,
    yaw_rad: float,
    vehicle_length_m: float,
    vehicle_width_m: float,
) -> float:
    if not obstacle_points:
        return math.inf
    distance_m = min(
        _point_to_footprint_distance(
            point,
            x_m,
            y_m,
            yaw_rad,
            vehicle_length_m,
            vehicle_width_m,
        )
        for point in obstacle_points
    )
    if not math.isfinite(distance_m):
        raise ReferencePipelineError(
            "forward obstacle-point clearance is non-finite"
        )
    return distance_m


def _cross_2d(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _point_segment_distances(
    points: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    segments = ends - starts
    squared_lengths = np.sum(segments * segments, axis=-1)
    numerators = np.sum((points - starts) * segments, axis=-1)
    fractions = np.zeros_like(numerators)
    np.divide(
        numerators,
        squared_lengths,
        out=fractions,
        where=(
            squared_lengths
            > _GEOMETRY_TOLERANCE_M * _GEOMETRY_TOLERANCE_M
        ),
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    closest = starts + fractions[..., np.newaxis] * segments
    return np.linalg.norm(points - closest, axis=-1)


def _batch_footprint_polyline_clearance(
    corners: np.ndarray,
    polyline: Tuple[Point2D, ...],
    upper_bounds_m: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized exact distance from M rectangles to one wall polyline."""

    rectangles = np.asarray(corners, dtype=float)
    prepared_polyline = (
        polyline
        if isinstance(polyline, _PreparedPolylineEvidence)
        else None
    )
    wall = (
        prepared_polyline.coordinates_m
        if prepared_polyline is not None
        else np.asarray(
            [(point.x, point.y) for point in polyline], dtype=float
        )
    )
    if (
        rectangles.ndim != 3
        or rectangles.shape[1:] != (4, 2)
        or wall.ndim != 2
        or wall.shape[1:] != (2,)
        or len(wall) < 2
        or not np.all(np.isfinite(rectangles))
        or not np.all(np.isfinite(wall))
    ):
        raise ReferencePipelineError(
            "batched footprint/polyline geometry is invalid"
        )

    # Transform the wall into each rectangle's own axis-aligned frame.  This
    # replaces three separate M x 4 x S general segment broadcasts with one
    # corner-to-segment broadcast plus M x S endpoint and slab operations.
    # The result remains the exact distance between a filled rectangle and
    # every wall segment, including crossings and a segment wholly contained
    # by the footprint.
    centers = np.mean(rectangles, axis=1)
    longitudinal_vectors = rectangles[:, 3, :] - rectangles[:, 0, :]
    lateral_vectors = rectangles[:, 0, :] - rectangles[:, 1, :]
    lengths_m = np.linalg.norm(longitudinal_vectors, axis=1)
    widths_m = np.linalg.norm(lateral_vectors, axis=1)
    if (
        np.any(lengths_m <= _GEOMETRY_TOLERANCE_M)
        or np.any(widths_m <= _GEOMETRY_TOLERANCE_M)
    ):
        raise ReferencePipelineError(
            "batched footprint contains a degenerate rectangle"
        )
    longitudinal_axes = longitudinal_vectors / lengths_m[:, np.newaxis]
    lateral_axes = lateral_vectors / widths_m[:, np.newaxis]
    relative_wall = wall[np.newaxis, :, :] - centers[:, np.newaxis, :]
    local_wall = np.empty(relative_wall.shape, dtype=float)
    local_wall[:, :, 0] = np.sum(
        relative_wall * longitudinal_axes[:, np.newaxis, :], axis=2
    )
    local_wall[:, :, 1] = np.sum(
        relative_wall * lateral_axes[:, np.newaxis, :], axis=2
    )
    all_starts = local_wall[:, :-1, :]
    all_ends = local_wall[:, 1:, :]
    half_extents = np.column_stack((0.5 * lengths_m, 0.5 * widths_m))

    # Raw scan endpoints and the regularized wall supply a finite upper bound
    # in production.  A segment midpoint minus its half-length and the
    # footprint circumradius is a rigorous lower bound on rectangle distance.
    # Discarding pairs whose lower bound exceeds that pose's existing upper
    # bound cannot change the combined minimum.  Flatten the remaining ragged
    # pose/segment pairs so exact geometry scales with nearby wall sections,
    # not with every pose times every 360-degree scan segment.
    if upper_bounds_m is None:
        relevant = np.ones(all_starts.shape[:2], dtype=bool)
    else:
        upper_bounds = np.asarray(upper_bounds_m, dtype=float)
        if (
            upper_bounds.shape != (len(rectangles),)
            or np.any(np.isnan(upper_bounds))
            or np.any(upper_bounds < 0.0)
        ):
            raise ReferencePipelineError(
                "polyline clearance upper bounds are invalid"
            )
        midpoint = 0.5 * (all_starts + all_ends)
        half_segment_lengths_m = (
            prepared_polyline.half_segment_lengths_m
            if prepared_polyline is not None
            else 0.5
            * np.linalg.norm(np.diff(wall, axis=0), axis=1)
        )
        footprint_radii_m = np.hypot(
            half_extents[:, 0], half_extents[:, 1]
        )
        lower_bounds_m = (
            np.hypot(midpoint[:, :, 0], midpoint[:, :, 1])
            - footprint_radii_m[:, np.newaxis]
            - half_segment_lengths_m[np.newaxis, :]
        )
        relevant = lower_bounds_m <= (
            upper_bounds[:, np.newaxis] + _GEOMETRY_TOLERANCE_M
        )

    pose_indices, segment_indices = np.nonzero(relevant)
    clearance = np.full(len(rectangles), math.inf, dtype=float)
    if not len(pose_indices):
        return clearance
    starts = all_starts[pose_indices, segment_indices]
    ends = all_ends[pose_indices, segment_indices]
    directions = ends - starts
    selected_extents = half_extents[pose_indices]

    def endpoint_clearance(points):
        outside = np.maximum(0.0, np.abs(points) - selected_extents)
        return np.hypot(outside[:, 0], outside[:, 1])

    endpoint_distance = np.minimum(
        endpoint_clearance(starts), endpoint_clearance(ends)
    )
    signs = np.asarray(
        ((-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0)),
        dtype=float,
    )
    local_corners = selected_extents[:, np.newaxis, :] * signs[
        np.newaxis, :, :
    ]
    corner_distance = _point_segment_distances(
        local_corners,
        starts[:, np.newaxis, :],
        ends[:, np.newaxis, :],
    )
    pair_clearance = np.minimum(
        endpoint_distance, np.min(corner_distance, axis=1)
    )

    # Liang--Barsky slab clipping gives exact segment/filled-rectangle
    # intersection using only M x S arrays.  A stationary coordinate outside
    # its slab invalidates the segment; otherwise the two axis intervals must
    # overlap the closed segment parameter range [0, 1].
    pair_count = len(starts)
    t_enter = np.zeros(pair_count, dtype=float)
    t_exit = np.ones(pair_count, dtype=float)
    intersects = np.ones(pair_count, dtype=bool)
    for axis in range(2):
        start_axis = starts[:, axis]
        direction_axis = directions[:, axis]
        lower = -selected_extents[:, axis]
        upper = selected_extents[:, axis]
        stationary = np.abs(direction_axis) <= _GEOMETRY_TOLERANCE_M
        intersects &= np.logical_or(
            np.logical_not(stationary),
            np.logical_and(
                start_axis >= lower - _GEOMETRY_TOLERANCE_M,
                start_axis <= upper + _GEOMETRY_TOLERANCE_M,
            ),
        )
        first = np.zeros(pair_count, dtype=float)
        second = np.zeros(pair_count, dtype=float)
        np.divide(
            lower - start_axis,
            direction_axis,
            out=first,
            where=np.logical_not(stationary),
        )
        np.divide(
            upper - start_axis,
            direction_axis,
            out=second,
            where=np.logical_not(stationary),
        )
        axis_enter = np.minimum(first, second)
        axis_exit = np.maximum(first, second)
        axis_enter = np.where(stationary, -math.inf, axis_enter)
        axis_exit = np.where(stationary, math.inf, axis_exit)
        t_enter = np.maximum(t_enter, axis_enter)
        t_exit = np.minimum(t_exit, axis_exit)
    intersects &= t_enter <= t_exit + _GEOMETRY_TOLERANCE_M
    pair_clearance = np.where(intersects, 0.0, pair_clearance)
    np.minimum.at(clearance, pose_indices, pair_clearance)
    return clearance


def _batch_point_evidence_clearance(
    pose_array: np.ndarray,
    cosine: np.ndarray,
    sine: np.ndarray,
    half_length_m: float,
    half_width_m: float,
    point_evidence: _PreparedPointEvidence,
    existing_clearance: np.ndarray,
) -> np.ndarray:
    """Return exact guarded-point clearance with a safe AABB prefilter."""

    if not isinstance(point_evidence, _PreparedPointEvidence):
        raise ReferencePipelineError("prepared point evidence is invalid")
    if not len(point_evidence.coordinates_m):
        return np.full(len(pose_array), math.inf, dtype=float)
    obstacles = point_evidence.coordinates_m
    point_guards = point_evidence.guards_m
    maximum_existing_clearance_m = float(np.max(existing_clearance))
    if math.isfinite(maximum_existing_clearance_m):
        minimum_xy_m = np.min(pose_array[:, :2], axis=0)
        maximum_xy_m = np.max(pose_array[:, :2], axis=0)
        aabb_dx_m = np.maximum(
            0.0,
            np.maximum(
                minimum_xy_m[0] - obstacles[:, 0],
                obstacles[:, 0] - maximum_xy_m[0],
            ),
        )
        aabb_dy_m = np.maximum(
            0.0,
            np.maximum(
                minimum_xy_m[1] - obstacles[:, 1],
                obstacles[:, 1] - maximum_xy_m[1],
            ),
        )
        footprint_radius_m = math.hypot(half_length_m, half_width_m)
        keep = (
            np.hypot(aabb_dx_m, aabb_dy_m)
            - footprint_radius_m
            - point_guards
            <= maximum_existing_clearance_m + _GEOMETRY_TOLERANCE_M
        )
        obstacles = obstacles[keep]
        point_guards = point_guards[keep]
        if not len(obstacles):
            return np.full(len(pose_array), math.inf, dtype=float)
    dx_m = obstacles[np.newaxis, :, 0] - pose_array[:, np.newaxis, 0]
    dy_m = obstacles[np.newaxis, :, 1] - pose_array[:, np.newaxis, 1]
    local_x_m = cosine[:, np.newaxis] * dx_m + sine[:, np.newaxis] * dy_m
    local_y_m = -sine[:, np.newaxis] * dx_m + cosine[:, np.newaxis] * dy_m
    outside_x_m = np.maximum(0.0, np.abs(local_x_m) - half_length_m)
    outside_y_m = np.maximum(0.0, np.abs(local_y_m) - half_width_m)
    return np.min(
        np.maximum(
            0.0,
            np.hypot(outside_x_m, outside_y_m)
            - point_guards[np.newaxis, :],
        ),
        axis=1,
    )


def _batch_footprint_clearances(
    poses: Tuple[Tuple[float, float, float], ...],
    left_polyline: Tuple[Point2D, ...],
    right_polyline: Tuple[Point2D, ...],
    obstacle_points: Tuple[Point2D, ...],
    vehicle_length_m: float,
    vehicle_width_m: float,
    observed_boundary_points: Tuple[Point2D, ...] = (),
    observed_boundary_guards_m: Tuple[float, ...] = (),
    left_polyline_authoritative: bool = True,
    right_polyline_authoritative: bool = True,
    prepared_point_evidence: Optional[_PreparedPointEvidence] = None,
    observed_left_polyline: Tuple[Point2D, ...] = (),
    observed_right_polyline: Tuple[Point2D, ...] = (),
    raw_point_evidence: Optional[_PreparedPointEvidence] = None,
    exact_wall_resolution_threshold_m: Optional[float] = None,
) -> np.ndarray:
    (
        pose_array,
        cosine,
        sine,
        half_length_m,
        half_width_m,
        corners,
    ) = _batch_footprint_geometry(
        poses, vehicle_length_m, vehicle_width_m
    )
    if not isinstance(left_polyline_authoritative, bool) or not isinstance(
        right_polyline_authoritative, bool
    ):
        raise ReferencePipelineError(
            "boundary authority flags must be bool"
        )
    left_clearance = (
        _batch_footprint_polyline_clearance(corners, left_polyline)
        if left_polyline_authoritative
        else np.full(len(pose_array), math.inf, dtype=float)
    )
    right_clearance = (
        _batch_footprint_polyline_clearance(corners, right_polyline)
        if right_polyline_authoritative
        else np.full(len(pose_array), math.inf, dtype=float)
    )
    clearance = np.minimum(
        left_clearance,
        right_clearance,
    )
    point_evidence = prepared_point_evidence
    if point_evidence is None:
        point_evidence = _prepare_point_evidence(
            obstacle_points,
            observed_boundary_points,
            observed_boundary_guards_m,
        )
    elif not isinstance(point_evidence, _PreparedPointEvidence):
        raise ReferencePipelineError(
            "prepared point evidence is invalid"
        )
    guarded_point_clearance = _batch_point_evidence_clearance(
        pose_array,
        cosine,
        sine,
        half_length_m,
        half_width_m,
        point_evidence,
        clearance,
    )
    guarded_clearance = np.minimum(clearance, guarded_point_clearance)
    resolution_threshold_m = None
    if exact_wall_resolution_threshold_m is not None:
        resolution_threshold_m = _require_nonnegative(
            "exact wall resolution threshold",
            exact_wall_resolution_threshold_m,
        )
        if not isinstance(raw_point_evidence, _PreparedPointEvidence):
            raise ReferencePipelineError(
                "raw point evidence is required for wall resolution"
            )
        if np.all(
            guarded_clearance + _GEOMETRY_TOLERANCE_M
            >= resolution_threshold_m
        ):
            if not np.all(np.isfinite(guarded_clearance)):
                raise ReferencePipelineError(
                    "batched footprint clearance is non-finite"
                )
            return guarded_clearance
        raw_clearance = _batch_point_evidence_clearance(
            pose_array,
            cosine,
            sine,
            half_length_m,
            half_width_m,
            raw_point_evidence,
            clearance,
        )
        clearance = np.minimum(clearance, raw_clearance)
    else:
        clearance = guarded_clearance
    for name, observed_polyline in (
        ("left", observed_left_polyline),
        ("right", observed_right_polyline),
    ):
        if observed_polyline is None:
            continue
        if not isinstance(observed_polyline, _PreparedPolylineEvidence):
            observed_polyline = tuple(observed_polyline)
            if not observed_polyline:
                continue
            if len(observed_polyline) < 2 or any(
                not isinstance(point, Point2D)
                for point in observed_polyline
            ):
                raise ReferencePipelineError(
                    "observed {} wall polyline is invalid".format(name)
                )
        clearance = np.minimum(
            clearance,
            _batch_footprint_polyline_clearance(
                corners, observed_polyline, clearance
            ),
        )
    if not np.all(np.isfinite(clearance)):
        raise ReferencePipelineError(
            "batched footprint clearance is non-finite"
        )
    return clearance


def _batch_footprint_geometry(
    poses: Tuple[Tuple[float, float, float], ...],
    vehicle_length_m: float,
    vehicle_width_m: float,
):
    """Return shared vectorized geometry for exact footprint checks."""

    pose_array = np.asarray(poses, dtype=float)
    if pose_array.ndim != 2 or pose_array.shape[1] != 3:
        raise ReferencePipelineError("footprint poses are malformed")
    cosine = np.cos(pose_array[:, 2])
    sine = np.sin(pose_array[:, 2])
    half_length_m = 0.5 * vehicle_length_m
    half_width_m = 0.5 * vehicle_width_m
    local_corners = np.asarray(
        (
            (-half_length_m, half_width_m),
            (-half_length_m, -half_width_m),
            (half_length_m, -half_width_m),
            (half_length_m, half_width_m),
        ),
        dtype=float,
    )
    corners = np.empty((len(pose_array), 4, 2), dtype=float)
    corners[:, :, 0] = (
        pose_array[:, np.newaxis, 0]
        + cosine[:, np.newaxis] * local_corners[np.newaxis, :, 0]
        - sine[:, np.newaxis] * local_corners[np.newaxis, :, 1]
    )
    corners[:, :, 1] = (
        pose_array[:, np.newaxis, 1]
        + sine[:, np.newaxis] * local_corners[np.newaxis, :, 0]
        + cosine[:, np.newaxis] * local_corners[np.newaxis, :, 1]
    )
    return (
        pose_array,
        cosine,
        sine,
        half_length_m,
        half_width_m,
        corners,
    )


def _batch_directional_point_clearances(
    pose_array: np.ndarray,
    cosine: np.ndarray,
    sine: np.ndarray,
    half_length_m: float,
    half_width_m: float,
    normals: Tuple[Point2D, ...],
    point_evidence: _PreparedPointEvidence,
):
    if not isinstance(point_evidence, _PreparedPointEvidence):
        raise ReferencePipelineError("prepared point evidence is invalid")
    if not len(point_evidence.coordinates_m):
        empty = np.full(len(pose_array), math.inf, dtype=float)
        return empty, empty.copy()
    obstacles = point_evidence.coordinates_m
    dx_m = obstacles[np.newaxis, :, 0] - pose_array[:, np.newaxis, 0]
    dy_m = obstacles[np.newaxis, :, 1] - pose_array[:, np.newaxis, 1]
    local_x_m = cosine[:, np.newaxis] * dx_m + sine[:, np.newaxis] * dy_m
    local_y_m = -sine[:, np.newaxis] * dx_m + cosine[:, np.newaxis] * dy_m
    outside_x_m = np.maximum(0.0, np.abs(local_x_m) - half_length_m)
    outside_y_m = np.maximum(0.0, np.abs(local_y_m) - half_width_m)
    point_guards = point_evidence.guards_m
    obstacle_clearances = np.maximum(
        0.0,
        np.hypot(outside_x_m, outside_y_m)
        - point_guards[np.newaxis, :],
    )
    normal_array = np.asarray(
        [(normal.x, normal.y) for normal in normals], dtype=float
    )
    normal_magnitudes = np.linalg.norm(normal_array, axis=1)
    if not np.all(np.isfinite(normal_magnitudes)) or np.any(
        normal_magnitudes <= _GEOMETRY_TOLERANCE_M
    ):
        raise ReferencePipelineError(
            "directional footprint normals are invalid"
        )
    signed_normal_m = (
        dx_m * normal_array[:, np.newaxis, 0]
        + dy_m * normal_array[:, np.newaxis, 1]
    )
    signed_guard_m = (
        normal_magnitudes[:, np.newaxis]
        * point_guards[np.newaxis, :]
        + _GEOMETRY_TOLERANCE_M
    )
    left_clearance = np.min(
        np.where(
            signed_normal_m >= -signed_guard_m,
            obstacle_clearances,
            math.inf,
        ),
        axis=1,
    )
    right_clearance = np.min(
        np.where(
            signed_normal_m <= signed_guard_m,
            obstacle_clearances,
            math.inf,
        ),
        axis=1,
    )
    return left_clearance, right_clearance


def _batch_directional_footprint_clearances(
    poses: Tuple[Tuple[float, float, float], ...],
    normals: Tuple[Point2D, ...],
    left_polyline: Tuple[Point2D, ...],
    right_polyline: Tuple[Point2D, ...],
    obstacle_points: Tuple[Point2D, ...],
    vehicle_length_m: float,
    vehicle_width_m: float,
    observed_boundary_points: Tuple[Point2D, ...] = (),
    observed_boundary_guards_m: Tuple[float, ...] = (),
    left_polyline_authoritative: bool = True,
    right_polyline_authoritative: bool = True,
    prepared_point_evidence: Optional[_PreparedPointEvidence] = None,
    observed_left_polyline: Tuple[Point2D, ...] = (),
    observed_right_polyline: Tuple[Point2D, ...] = (),
    raw_point_evidence: Optional[_PreparedPointEvidence] = None,
    exact_wall_resolution_threshold_m: Optional[float] = None,
):
    """Measure independent left/right room at each unshifted footprint.

    A normal offset toward one side cannot reduce clearance to evidence on
    that side by more than the offset magnitude.  Keeping the two sides
    separate avoids discarding safe motion away from the nearer wall.  The
    final dense, unsplit footprint check remains authoritative.
    """

    if len(poses) != len(normals):
        raise ReferencePipelineError(
            "footprint poses and normals disagree"
        )
    (
        pose_array,
        cosine,
        sine,
        half_length_m,
        half_width_m,
        corners,
    ) = _batch_footprint_geometry(
        poses, vehicle_length_m, vehicle_width_m
    )
    if not isinstance(left_polyline_authoritative, bool) or not isinstance(
        right_polyline_authoritative, bool
    ):
        raise ReferencePipelineError(
            "boundary authority flags must be bool"
        )
    left_clearance = (
        _batch_footprint_polyline_clearance(corners, left_polyline)
        if left_polyline_authoritative
        else np.full(len(pose_array), math.inf, dtype=float)
    )
    right_clearance = (
        _batch_footprint_polyline_clearance(corners, right_polyline)
        if right_polyline_authoritative
        else np.full(len(pose_array), math.inf, dtype=float)
    )
    point_evidence = prepared_point_evidence
    if point_evidence is None:
        point_evidence = _prepare_point_evidence(
            obstacle_points,
            observed_boundary_points,
            observed_boundary_guards_m,
        )
    elif not isinstance(point_evidence, _PreparedPointEvidence):
        raise ReferencePipelineError(
            "prepared point evidence is invalid"
        )
    guarded_left_points, guarded_right_points = (
        _batch_directional_point_clearances(
            pose_array,
            cosine,
            sine,
            half_length_m,
            half_width_m,
            normals,
            point_evidence,
        )
    )
    guarded_left = np.minimum(left_clearance, guarded_left_points)
    guarded_right = np.minimum(right_clearance, guarded_right_points)
    if exact_wall_resolution_threshold_m is not None:
        resolution_threshold_m = _require_nonnegative(
            "exact wall resolution threshold",
            exact_wall_resolution_threshold_m,
        )
        if not isinstance(raw_point_evidence, _PreparedPointEvidence):
            raise ReferencePipelineError(
                "raw point evidence is required for wall resolution"
            )
        if np.all(
            guarded_left + _GEOMETRY_TOLERANCE_M
            >= resolution_threshold_m
        ) and np.all(
            guarded_right + _GEOMETRY_TOLERANCE_M
            >= resolution_threshold_m
        ):
            if not np.all(np.isfinite(guarded_left)) or not np.all(
                np.isfinite(guarded_right)
            ):
                raise ReferencePipelineError(
                    "directional footprint clearance is non-finite"
                )
            return guarded_left, guarded_right
        raw_left_points, raw_right_points = (
            _batch_directional_point_clearances(
                pose_array,
                cosine,
                sine,
                half_length_m,
                half_width_m,
                normals,
                raw_point_evidence,
            )
        )
        left_clearance = np.minimum(left_clearance, raw_left_points)
        right_clearance = np.minimum(right_clearance, raw_right_points)
    else:
        left_clearance = guarded_left
        right_clearance = guarded_right
    for name, observed_polyline, destination in (
        ("left", observed_left_polyline, "left"),
        ("right", observed_right_polyline, "right"),
    ):
        if observed_polyline is None:
            continue
        if not isinstance(observed_polyline, _PreparedPolylineEvidence):
            observed_polyline = tuple(observed_polyline)
            if not observed_polyline:
                continue
            if len(observed_polyline) < 2 or any(
                not isinstance(point, Point2D)
                for point in observed_polyline
            ):
                raise ReferencePipelineError(
                    "observed {} wall polyline is invalid".format(name)
                )
        observed_clearance = _batch_footprint_polyline_clearance(
            corners,
            observed_polyline,
            left_clearance if destination == "left" else right_clearance,
        )
        if destination == "left":
            left_clearance = np.minimum(
                left_clearance, observed_clearance
            )
        else:
            right_clearance = np.minimum(
                right_clearance, observed_clearance
            )
    if not np.all(np.isfinite(left_clearance)) or not np.all(
        np.isfinite(right_clearance)
    ):
        raise ReferencePipelineError(
            "directional footprint clearance is non-finite"
        )
    return left_clearance, right_clearance


def _contract_constrained_problem(
    problem: ReferenceProblem,
    raw_segments: Tuple[LocalMapSegment, ...],
    contract: VehicleContract,
    obstacle_points: Tuple[Point2D, ...] = (),
    footprint_guard_m: Optional[float] = None,
    centerline_directional_clearances: Optional[
        Tuple[np.ndarray, np.ndarray]
    ] = None,
) -> ReferenceProblem:
    if len(raw_segments) != len(problem.segments):
        raise ReferencePipelineError(
            "reference preprocessing and corridor evidence disagree"
        )

    if footprint_guard_m is None:
        optimizer_guard_m = max(
            _CLEARANCE_GUARD_M,
            problem.required_clearance_m - 0.5 * contract.width_m,
        )
    else:
        optimizer_guard_m = _require_nonnegative(
            "footprint clearance guard", footprint_guard_m
        )
    required_footprint_clearance_m = (
        contract.minimum_footprint_clearance_m + optimizer_guard_m
    )
    if centerline_directional_clearances is None:
        left_polyline, right_polyline = _boundary_polylines(raw_segments)
        centerline_poses = tuple(
            (
                segment.center.x,
                segment.center.y,
                math.atan2(-segment.normal.x, segment.normal.y),
            )
            for segment in problem.segments
        )
        (
            centerline_left_clearances,
            centerline_right_clearances,
        ) = _batch_directional_footprint_clearances(
            centerline_poses,
            tuple(segment.normal for segment in problem.segments),
            left_polyline,
            right_polyline,
            obstacle_points,
            contract.length_m,
            contract.width_m,
        )
    else:
        try:
            centerline_left_clearances = np.asarray(
                centerline_directional_clearances[0], dtype=float
            )
            centerline_right_clearances = np.asarray(
                centerline_directional_clearances[1], dtype=float
            )
        except (IndexError, TypeError, ValueError) as error:
            raise ReferencePipelineError(
                "cached centerline clearance evidence is invalid"
            ) from error
        expected_shape = (len(problem.segments),)
        if (
            centerline_left_clearances.shape != expected_shape
            or centerline_right_clearances.shape != expected_shape
            or not np.all(np.isfinite(centerline_left_clearances))
            or not np.all(np.isfinite(centerline_right_clearances))
            or np.any(centerline_left_clearances < 0.0)
            or np.any(centerline_right_clearances < 0.0)
        ):
            raise ReferencePipelineError(
                "cached centerline clearance evidence is invalid"
            )
    constrained_segments = []
    constrained_bounds = []
    for (
        problem_segment,
        scheduled_bounds,
        left_clearance_m,
        right_clearance_m,
    ) in zip(
        problem.segments,
        problem.offset_bounds_m,
        centerline_left_clearances,
        centerline_right_clearances,
    ):
        # Keep left and right evidence independent.  A positive normal offset
        # consumes left clearance while a negative one consumes right
        # clearance.  The old symmetric radius used the nearer wall for both
        # directions and rejected safe motion away from that wall.
        safe_lower_m = -(
            float(right_clearance_m)
            - required_footprint_clearance_m
        )
        safe_upper_m = (
            float(left_clearance_m)
            - required_footprint_clearance_m
        )
        lower_m = max(scheduled_bounds[0], safe_lower_m)
        upper_m = min(scheduled_bounds[1], safe_upper_m)
        if lower_m > upper_m + _GEOMETRY_TOLERANCE_M:
            raise ReferencePipelineError(
                "corridor cannot satisfy vehicle-contract minimum clearance"
            )
        if lower_m > upper_m:
            midpoint_m = 0.5 * (lower_m + upper_m)
            lower_m = midpoint_m
            upper_m = midpoint_m

        # ReferenceProblem expresses bounds as widths around its own required
        # clearance.  Encoding the intersection here lets the existing solver
        # enforce both the paper schedule and the measured contract bounds.
        left_width_m = upper_m + problem.required_clearance_m
        right_width_m = problem.required_clearance_m - lower_m
        if (
            left_width_m < -_GEOMETRY_TOLERANCE_M
            or right_width_m < -_GEOMETRY_TOLERANCE_M
        ):
            raise ReferencePipelineError(
                "contract-constrained clearance corridor cannot be represented"
            )
        constrained_segments.append(
            ReferenceProblemSegment(
                s_m=problem_segment.s_m,
                center=problem_segment.center,
                normal=problem_segment.normal,
                left_width_m=max(0.0, left_width_m),
                right_width_m=max(0.0, right_width_m),
            )
        )
        constrained_bounds.append((lower_m, upper_m))

    if not (
        constrained_bounds[0][0] <= 0.0 <= constrained_bounds[0][1]
    ):
        raise ReferencePipelineError(
            "origin cannot satisfy vehicle-contract minimum clearance"
        )
    heading_lower_m, heading_upper_m = constrained_bounds[1]
    constrained_initial_heading_offset_m = min(
        heading_upper_m,
        max(heading_lower_m, problem.initial_heading_offset_m),
    )
    # Exact zero initial polyline heading is an optimizer anchor, not a safety
    # contract.  In a tight current-scan bend that desired second-point offset
    # can lie just outside the full-footprint clearance interval even though a
    # nearby heading is both clear and Ackermann-feasible.  Clamp only this
    # anchor into the already measured contract-safe interval; the optimized
    # trajectory must still pass exact footprint, steering-curvature,
    # curvature-rate, lateral-acceleration, and dense raw-scan validation
    # before it can be returned or tracked.

    return ReferenceProblem(
        segments=tuple(constrained_segments),
        section=problem.section,
        turn_direction=problem.turn_direction,
        required_clearance_m=problem.required_clearance_m,
        initial_heading_offset_m=constrained_initial_heading_offset_m,
        centerline_curvature_cost=problem.centerline_curvature_cost,
        stamp_s=problem.stamp_s,
        frame_id=problem.frame_id,
    )


def _anchor_trust_region_problem(
    contract_problem: ReferenceProblem, ratio: float
) -> ReferenceProblem:
    """Shrink contract-only bounds toward a center/heading-safe anchor."""

    ratio_value = _require_nonnegative("trust-region ratio", ratio)
    if ratio_value > 1.0:
        raise ReferencePipelineError(
            "trust-region ratio must not exceed one"
        )
    raw_bounds = contract_problem.offset_bounds_m
    anchor_offsets = (
        0.0,
        contract_problem.initial_heading_offset_m,
    ) + tuple(
        min(max(0.0, bounds[0]), bounds[1])
        for bounds in raw_bounds[2:]
    )
    constrained_segments = []
    for segment, bounds, anchor_m in zip(
        contract_problem.segments,
        raw_bounds,
        anchor_offsets,
    ):
        if not (
            bounds[0] - _GEOMETRY_TOLERANCE_M
            <= anchor_m
            <= bounds[1] + _GEOMETRY_TOLERANCE_M
        ):
            raise ReferencePipelineError(
                "center anchor cannot satisfy contract-only clearance"
            )
        lower_m = anchor_m + ratio_value * (bounds[0] - anchor_m)
        upper_m = anchor_m + ratio_value * (bounds[1] - anchor_m)
        left_width_m = (
            upper_m + contract_problem.required_clearance_m
        )
        right_width_m = (
            contract_problem.required_clearance_m - lower_m
        )
        if (
            left_width_m < -_GEOMETRY_TOLERANCE_M
            or right_width_m < -_GEOMETRY_TOLERANCE_M
        ):
            raise ReferencePipelineError(
                "trust-region bounds cannot be represented as "
                "non-negative widths"
            )
        constrained_segments.append(
            ReferenceProblemSegment(
                s_m=segment.s_m,
                center=segment.center,
                normal=segment.normal,
                left_width_m=max(0.0, left_width_m),
                right_width_m=max(0.0, right_width_m),
            )
        )
    return ReferenceProblem(
        segments=tuple(constrained_segments),
        section=contract_problem.section,
        turn_direction=contract_problem.turn_direction,
        required_clearance_m=contract_problem.required_clearance_m,
        initial_heading_offset_m=(
            contract_problem.initial_heading_offset_m
        ),
        centerline_curvature_cost=(
            contract_problem.centerline_curvature_cost
        ),
        stamp_s=contract_problem.stamp_s,
        frame_id=contract_problem.frame_id,
    )


def _heading_recovery_problem(
    contract_problem: ReferenceProblem, ratio: float
) -> ReferenceProblem:
    """Move only the second-knot anchor toward the measured turn side.

    Exact zero initial polyline heading is preferred, but on a short visible
    bend it can postpone all turning until the second segment and thereby
    require impossible curvature.  This optional recovery keeps every offset
    inside the already contract-constrained QP bounds and changes no wall
    authority.  Full footprint, raw endpoint, curvature, curvature-rate, and
    tracking prediction gates still decide whether its output is usable.
    """

    ratio_value = _require_nonnegative("heading recovery ratio", ratio)
    if ratio_value <= 0.0 or ratio_value > 1.0:
        raise ReferencePipelineError(
            "heading recovery ratio must lie in (0, 1]"
        )
    if contract_problem.turn_direction == 0:
        raise ReferencePipelineError(
            "heading recovery requires a measured turn direction"
        )
    heading_bounds = contract_problem.offset_bounds_m[1]
    turn_side_bound_m = (
        heading_bounds[1]
        if contract_problem.turn_direction > 0
        else heading_bounds[0]
    )
    heading_offset_m = contract_problem.initial_heading_offset_m + (
        ratio_value
        * (turn_side_bound_m - contract_problem.initial_heading_offset_m)
    )
    second_segment = contract_problem.segments[1]
    aligned_second_x_m = (
        second_segment.center.x
        + heading_offset_m * second_segment.normal.x
    )
    if aligned_second_x_m <= _GEOMETRY_TOLERANCE_M:
        raise ReferencePipelineError(
            "heading recovery second knot is not forward"
        )
    return ReferenceProblem(
        segments=contract_problem.segments,
        section=contract_problem.section,
        turn_direction=contract_problem.turn_direction,
        required_clearance_m=contract_problem.required_clearance_m,
        initial_heading_offset_m=heading_offset_m,
        centerline_curvature_cost=(
            contract_problem.centerline_curvature_cost
        ),
        stamp_s=contract_problem.stamp_s,
        frame_id=contract_problem.frame_id,
    )


def _measure_minimum_clearance(
    trajectory: Trajectory,
    raw_segments: Tuple[LocalMapSegment, ...],
    contract: VehicleContract,
    obstacle_points: Tuple[Point2D, ...] = (),
    observed_boundary_points: Tuple[Point2D, ...] = (),
    observed_boundary_guards_m: Tuple[float, ...] = (),
    left_polyline_authoritative: bool = True,
    right_polyline_authoritative: bool = True,
    prepared_point_evidence: Optional[_PreparedPointEvidence] = None,
    observed_left_polyline: Tuple[Point2D, ...] = (),
    observed_right_polyline: Tuple[Point2D, ...] = (),
    raw_point_evidence: Optional[_PreparedPointEvidence] = None,
    exact_wall_resolution_threshold_m: Optional[float] = None,
) -> float:
    if len(trajectory.samples) != len(raw_segments):
        raise ReferencePipelineError(
            "final reference and corridor evidence disagree"
        )
    left_polyline, right_polyline = _boundary_polylines(raw_segments)
    minimum_clearance_m = math.inf
    samples = trajectory.samples
    poses = []
    for index, (start, end) in enumerate(zip(samples, samples[1:])):
        if index == 0:
            poses.append((start.x_m, start.y_m, start.yaw_rad))
        distance_m = end.s_m - start.s_m
        subdivisions = max(
            1,
            int(math.ceil(distance_m / contract.collision_check_ds_m)),
        )
        yaw_delta_rad = math.atan2(
            math.sin(end.yaw_rad - start.yaw_rad),
            math.cos(end.yaw_rad - start.yaw_rad),
        )
        for step in range(1, subdivisions + 1):
            fraction = float(step) / float(subdivisions)
            poses.append(
                (
                    start.x_m + fraction * (end.x_m - start.x_m),
                    start.y_m + fraction * (end.y_m - start.y_m),
                    start.yaw_rad + fraction * yaw_delta_rad,
                )
            )
    footprint_clearances = _batch_footprint_clearances(
        tuple(poses),
        left_polyline,
        right_polyline,
        obstacle_points,
        contract.length_m,
        contract.width_m,
        observed_boundary_points,
        observed_boundary_guards_m,
        left_polyline_authoritative,
        right_polyline_authoritative,
        prepared_point_evidence,
        observed_left_polyline,
        observed_right_polyline,
        raw_point_evidence,
        exact_wall_resolution_threshold_m,
    )
    minimum_clearance_m = float(np.min(footprint_clearances))
    if not math.isfinite(minimum_clearance_m):
        raise ReferencePipelineError(
            "final reference has no clearance evidence"
        )
    return minimum_clearance_m


def _validate_open_trajectory(trajectory: Trajectory) -> None:
    if trajectory.frame_id != _OUTPUT_FRAME:
        raise ReferencePipelineError("trajectory frame is not base_link")
    if len(trajectory.samples) < 3:
        raise ReferencePipelineError("trajectory has too few samples")
    stations = tuple(sample.s_m for sample in trajectory.samples)
    if any(
        current <= previous
        for previous, current in zip(stations, stations[1:])
    ):
        raise ReferencePipelineError(
            "open trajectory stations are not strictly increasing"
        )
    values = tuple(
        value
        for sample in trajectory.samples
        for value in (
            sample.s_m,
            sample.x_m,
            sample.y_m,
            sample.yaw_rad,
            sample.curvature_inv_m,
            sample.speed_mps,
        )
    )
    if not all(math.isfinite(value) for value in values):
        raise ReferencePipelineError("trajectory contains non-finite values")
    points = tuple(
        Point2D(sample.x_m, sample.y_m) for sample in trajectory.samples
    )
    for first_index in range(len(points) - 1):
        for second_index in range(first_index + 2, len(points) - 1):
            if _segments_intersect(
                points[first_index],
                points[first_index + 1],
                points[second_index],
                points[second_index + 1],
            ):
                raise ReferencePipelineError(
                    "open trajectory has a non-adjacent self-intersection"
                )


def _trajectory_satisfies_tracking_contract(
    trajectory: Trajectory, vehicle_contract: VehicleContract
) -> bool:
    """Reject geometry that the committed manager or tracker cannot consume."""

    try:
        _validate_open_trajectory(trajectory)
    except (AttributeError, TypeError, ValueError):
        return False
    samples = trajectory.samples
    maximum_curvature_inv_m = vehicle_contract.maximum_curvature_inv_m
    maximum_curvature_rate_inv_m2 = (
        vehicle_contract.maximum_curvature_rate_inv_m2
    )
    if any(
        abs(sample.curvature_inv_m)
        > maximum_curvature_inv_m + _GEOMETRY_TOLERANCE_M
        or sample.speed_mps
        > vehicle_contract.hardware_speed_limit_mps
        + _GEOMETRY_TOLERANCE_M
        or sample.speed_mps
        * sample.speed_mps
        * abs(sample.curvature_inv_m)
        > vehicle_contract.maximum_lateral_acceleration_mps2
        + _GEOMETRY_TOLERANCE_M
        for sample in samples
    ):
        return False
    for previous, current in zip(samples, samples[1:]):
        station_delta_m = current.s_m - previous.s_m
        geometric_delta_m = math.hypot(
            current.x_m - previous.x_m,
            current.y_m - previous.y_m,
        )
        if not math.isclose(
            station_delta_m,
            geometric_delta_m,
            rel_tol=1.0e-3,
            abs_tol=1.0e-6,
        ):
            return False
        curvature_rate_inv_m2 = abs(
            current.curvature_inv_m - previous.curvature_inv_m
        ) / station_delta_m
        if (
            curvature_rate_inv_m2
            > maximum_curvature_rate_inv_m2 + _GEOMETRY_TOLERANCE_M
        ):
            return False
    return True


def _future_trajectory_poses(
    trajectory: Trajectory, collision_check_ds_m: float
) -> Tuple[Tuple[float, float, float], ...]:
    """Sample the current and forward portion of an open local trajectory.

    A transported commit normally retains samples behind the vehicle.  Those
    samples must not create a false current-scan conflict, while the segment
    containing the vehicle and every segment ahead must be checked at the
    contract collision spacing.  The explicit origin pose always checks the
    actual current vehicle footprint even when the transported reference is
    laterally offset from it.
    """

    _validate_open_trajectory(trajectory)
    spacing_m = _require_positive(
        "collision check spacing", collision_check_ds_m
    )
    samples = trajectory.samples
    best_distance_squared_m2 = math.inf
    best_index = 0
    best_fraction = 0.0
    best_station_m = -math.inf
    for index, (start, end) in enumerate(zip(samples, samples[1:])):
        dx_m = end.x_m - start.x_m
        dy_m = end.y_m - start.y_m
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        if length_squared_m2 <= (
            _GEOMETRY_TOLERANCE_M * _GEOMETRY_TOLERANCE_M
        ):
            raise ReferencePipelineError(
                "trajectory contains a degenerate geometric segment"
            )
        fraction = -(
            start.x_m * dx_m + start.y_m * dy_m
        ) / length_squared_m2
        fraction = min(1.0, max(0.0, fraction))
        projected_x_m = start.x_m + fraction * dx_m
        projected_y_m = start.y_m + fraction * dy_m
        distance_squared_m2 = (
            projected_x_m * projected_x_m
            + projected_y_m * projected_y_m
        )
        station_m = start.s_m + fraction * (end.s_m - start.s_m)
        if (
            distance_squared_m2
            < best_distance_squared_m2 - _GEOMETRY_TOLERANCE_M
            or (
                math.isclose(
                    distance_squared_m2,
                    best_distance_squared_m2,
                    rel_tol=0.0,
                    abs_tol=_GEOMETRY_TOLERANCE_M,
                )
                and station_m > best_station_m
            )
        ):
            best_distance_squared_m2 = distance_squared_m2
            best_index = index
            best_fraction = fraction
            best_station_m = station_m

    poses = [(0.0, 0.0, 0.0)]
    for index in range(best_index, len(samples) - 1):
        start = samples[index]
        end = samples[index + 1]
        start_fraction = best_fraction if index == best_index else 0.0
        remaining_fraction = 1.0 - start_fraction
        segment_length_m = math.hypot(
            end.x_m - start.x_m, end.y_m - start.y_m
        ) * remaining_fraction
        subdivisions = max(
            1, int(math.ceil(segment_length_m / spacing_m))
        )
        yaw_delta_rad = math.atan2(
            math.sin(end.yaw_rad - start.yaw_rad),
            math.cos(end.yaw_rad - start.yaw_rad),
        )
        for step in range(subdivisions + 1):
            if index > best_index and step == 0:
                continue
            local_fraction = float(step) / float(subdivisions)
            fraction = start_fraction + remaining_fraction * local_fraction
            pose = (
                start.x_m + fraction * (end.x_m - start.x_m),
                start.y_m + fraction * (end.y_m - start.y_m),
                start.yaw_rad + fraction * yaw_delta_rad,
            )
            if all(
                math.isclose(
                    value, previous, rel_tol=0.0, abs_tol=1.0e-12
                )
                for value, previous in zip(pose, poses[-1])
            ):
                continue
            poses.append(pose)
    return tuple(poses)


def validate_predicted_poses_against_current_scan(
    poses,
    local_map: CurrentScanLocalMap,
    vehicle_contract: VehicleContract,
    clearance_context: Optional[CurrentScanClearanceContext] = None,
) -> float:
    """Validate a tracker prediction using the same current-scan authority.

    Reference clearance alone does not prove that a finite-horizon tracking
    prediction stays inside that clearance tube.  Densify both translation and
    footprint rotation between prediction knots, then measure the complete
    rectangle against every directly observed wall and retained raw endpoint.
    """

    if not isinstance(local_map, CurrentScanLocalMap):
        raise ReferencePipelineError(
            "predicted-pose validation requires a current scan"
        )
    if not isinstance(vehicle_contract, VehicleContract):
        raise ReferencePipelineError(
            "predicted-pose validation requires a vehicle contract"
        )
    if local_map.frame_id != _OUTPUT_FRAME:
        raise ReferencePipelineError(
            "predicted poses must be expressed in base_link"
        )
    context = _resolve_clearance_context(
        local_map, vehicle_contract, clearance_context
    )
    try:
        raw_poses = tuple(
            tuple(float(value) for value in pose) for pose in poses
        )
    except (TypeError, ValueError) as error:
        raise ReferencePipelineError(
            "tracker prediction poses are malformed"
        ) from error
    if len(raw_poses) < 2 or any(
        len(pose) != 3 or not all(math.isfinite(value) for value in pose)
        for pose in raw_poses
    ):
        raise ReferencePipelineError(
            "tracker prediction poses are malformed"
        )

    footprint_radius_m = 0.5 * math.hypot(
        vehicle_contract.length_m, vehicle_contract.width_m
    )
    dense_poses = [raw_poses[0]]
    for start, end in zip(raw_poses, raw_poses[1:]):
        distance_m = math.hypot(end[0] - start[0], end[1] - start[1])
        yaw_delta_rad = math.atan2(
            math.sin(end[2] - start[2]),
            math.cos(end[2] - start[2]),
        )
        swept_distance_m = distance_m + (
            footprint_radius_m * abs(yaw_delta_rad)
        )
        subdivisions = max(
            1,
            int(
                math.ceil(
                    swept_distance_m
                    / vehicle_contract.collision_check_ds_m
                )
            ),
        )
        for step in range(1, subdivisions + 1):
            fraction = float(step) / float(subdivisions)
            dense_poses.append(
                (
                    start[0] + fraction * (end[0] - start[0]),
                    start[1] + fraction * (end[1] - start[1]),
                    start[2] + fraction * yaw_delta_rad,
                )
            )

    clearances = _batch_footprint_clearances(
        tuple(dense_poses),
        context.left_polyline,
        context.right_polyline,
        local_map.forward_obstacle_points,
        vehicle_contract.length_m,
        vehicle_contract.width_m,
        context.observed_boundary_points,
        context.observed_boundary_guards_m,
        local_map.left_directly_observed,
        local_map.right_directly_observed,
        context.prepared_point_evidence,
        context.prepared_observed_left_polyline,
        context.prepared_observed_right_polyline,
        context.prepared_raw_point_evidence,
        vehicle_contract.minimum_footprint_clearance_m,
    )
    measured_m = float(np.min(clearances))
    required_m = vehicle_contract.minimum_footprint_clearance_m
    if (
        not math.isfinite(measured_m)
        or measured_m + _GEOMETRY_TOLERANCE_M < required_m
    ):
        raise ReferencePipelineError(
            "MPC prediction conflicts with current-scan clearance"
        )
    return measured_m


def validate_committed_trajectory_against_current_scan(
    trajectory: Trajectory,
    local_map: CurrentScanLocalMap,
    vehicle_contract: VehicleContract,
    clearance_context: Optional[CurrentScanClearanceContext] = None,
) -> float:
    """Prove a transported commit safe against exactly the current scan.

    Candidate generation and commit reuse are deliberately independent in the
    RHP lifecycle.  Consequently a failed fresh QP may never authorize an old
    path through a newly observed obstacle.  This check samples the complete
    rectangular footprint from the current vehicle pose through the forward
    part of the commit and measures it against every directly observed wall
    and retained raw forward scan endpoint.  A geometrically inferred side is
    a planning bound, not physical obstacle evidence, and cannot veto a commit
    unless the current scan supplies endpoints on that side.
    """

    if not isinstance(trajectory, Trajectory):
        raise ReferencePipelineError(
            "committed reference must be a Trajectory"
        )
    if not isinstance(local_map, CurrentScanLocalMap):
        raise ReferencePipelineError(
            "current scan must be a CurrentScanLocalMap"
        )
    if not isinstance(vehicle_contract, VehicleContract):
        raise ReferencePipelineError(
            "vehicle contract must be a VehicleContract"
        )
    if trajectory.frame_id != _OUTPUT_FRAME:
        raise ReferencePipelineError(
            "committed reference must be expressed in base_link"
        )
    if local_map.frame_id != _OUTPUT_FRAME:
        raise ReferencePipelineError(
            "current scan must be expressed in base_link"
        )
    if trajectory.reference_stamp_s > (
        local_map.stamp_s + _GEOMETRY_TOLERANCE_M
    ):
        raise ReferencePipelineError(
            "committed reference source stamp is newer than current scan"
        )
    context = _resolve_clearance_context(
        local_map, vehicle_contract, clearance_context
    )

    poses = _future_trajectory_poses(
        trajectory, vehicle_contract.collision_check_ds_m
    )
    clearances = _batch_footprint_clearances(
        poses,
        context.left_polyline,
        context.right_polyline,
        local_map.forward_obstacle_points,
        vehicle_contract.length_m,
        vehicle_contract.width_m,
        context.observed_boundary_points,
        context.observed_boundary_guards_m,
        local_map.left_directly_observed,
        local_map.right_directly_observed,
        context.prepared_point_evidence,
        context.prepared_observed_left_polyline,
        context.prepared_observed_right_polyline,
        context.prepared_raw_point_evidence,
        vehicle_contract.minimum_footprint_clearance_m,
    )
    measured_m = float(np.min(clearances))
    required_m = vehicle_contract.minimum_footprint_clearance_m
    if (
        not math.isfinite(measured_m)
        or measured_m + _GEOMETRY_TOLERANCE_M < required_m
    ):
        raise ReferencePipelineError(
            "committed reference conflicts with current-scan clearance"
        )
    return measured_m


def _constant_curvature_arc_points(
    curvature_inv_m: float,
    length_m: float,
    maximum_spacing_m: float,
) -> Tuple[Point2D, ...]:
    """Discretize one forward constant-curvature primitive from the origin."""

    curvature = _require_finite("recovery-arc curvature", curvature_inv_m)
    length = _require_positive("recovery-arc length", length_m)
    spacing = _require_positive(
        "recovery-arc maximum spacing", maximum_spacing_m
    )
    segment_count = max(2, int(math.ceil(length / spacing)))
    points = []
    for index in range(segment_count + 1):
        station_m = length * float(index) / float(segment_count)
        if abs(curvature) <= _GEOMETRY_TOLERANCE_M:
            point = Point2D(station_m, 0.0)
        else:
            heading_rad = curvature * station_m
            point = Point2D(
                math.sin(heading_rad) / curvature,
                (1.0 - math.cos(heading_rad)) / curvature,
            )
        points.append(point)
    return tuple(points)


class CurrentScanReferencePipeline:
    """Own a persistent optimizer and build fail-closed trajectories."""

    def __init__(
        self,
        vehicle_contract: VehicleContract,
        config: ReferencePipelineConfig,
    ) -> None:
        if not isinstance(vehicle_contract, VehicleContract):
            raise ReferencePipelineError(
                "vehicle contract must be a VehicleContract"
            )
        if not isinstance(config, ReferencePipelineConfig):
            raise ReferencePipelineError(
                "pipeline config must be a ReferencePipelineConfig"
            )
        if (
            config.maximum_speed_mps
            > vehicle_contract.hardware_speed_limit_mps
        ):
            raise ReferencePipelineError(
                "pipeline maximum speed exceeds the vehicle contract"
            )
        self._vehicle_contract = vehicle_contract
        self._config = config
        self._optimization_config = ReferenceOptimizationConfig(
            vehicle_half_width_m=0.5 * vehicle_contract.width_m,
            safety_margin_m=config.optimizer_safety_margin_m,
        )
        try:
            self._optimizer = MinimumCurvatureOptimizer(
                self._optimization_config
            )
        except (ReferenceOptimizationError, ValueError) as error:
            raise ReferencePipelineError(
                "reference optimizer initialization failed: {}".format(error)
            ) from error

        def speed_limits(speed_ratio: float) -> SpeedProfileLimits:
            return SpeedProfileLimits(
                maximum_speed_mps=(
                    config.maximum_speed_mps * speed_ratio
                ),
                maximum_acceleration_mps2=(
                    vehicle_contract.maximum_acceleration_mps2
                ),
                conservative_brake_deceleration_mps2=(
                    vehicle_contract.conservative_brake_deceleration_mps2
                ),
                maximum_lateral_acceleration_mps2=(
                    vehicle_contract.maximum_lateral_acceleration_mps2
                ),
            )

        # Point-count sections are the paper baseline's visible-horizon
        # categories.  The immutable vehicle contract remains the physical
        # ceiling; these method ratios keep a short current-scan bend from
        # inheriting the same target as a long visible straight merely because
        # the low simulation cap lies below the physical lateral limit.
        self._speed_limits_by_section = {
            "turning": speed_limits(config.turning_speed_ratio),
            "near_turn": speed_limits(config.near_turn_speed_ratio),
            "long_straight": speed_limits(1.0),
        }
        # Preserve the original physical/method ceiling handle for focused
        # diagnostics that profile a solver output outside ``build``.
        self._speed_limits = self._speed_limits_by_section["long_straight"]

    @property
    def optimizer_workspace_setup_count(self) -> int:
        return self._optimizer.workspace_setup_count

    def _build_certified_recovery_arc(
        self,
        local_map: CurrentScanLocalMap,
        raw_problem: ReferenceProblem,
        initial_speed_mps: float,
        clearance_context: CurrentScanClearanceContext,
    ) -> ReferencePipelineResult:
        """Return a current-scan-proved terminal arc or fail closed.

        A normal-offset corridor can be empty in a tight returning-wall scan
        even though a bounded bicycle arc remains collision free.  This is an
        engineering recovery primitive, not a second optimizer and not part
        of the paper baseline.  It is available only after the immutable
        corridor contract itself reports infeasibility.  Every primitive has
        a zero-speed endpoint and must independently pass the same curvature,
        speed, full-rectangle, raw-endpoint, observed-wall, and stopping-length
        checks used by ordinary committed references.
        """

        stopping_distance_m = (
            initial_speed_mps * initial_speed_mps
            / (
                2.0
                * self._vehicle_contract.conservative_brake_deceleration_mps2
            )
        )
        minimum_length_m = max(
            self._config.minimum_safe_prefix_length_m,
            stopping_distance_m
            + self._vehicle_contract.collision_check_ds_m,
        )
        requested_length_m = (
            minimum_length_m
            + 0.5 * self._vehicle_contract.collision_check_ds_m
        )
        maximum_curvature_inv_m = (
            self._vehicle_contract.maximum_curvature_inv_m
        )
        acceptance_clearance_m = (
            self._vehicle_contract.minimum_footprint_clearance_m
            + _FINAL_CLEARANCE_GUARD_M
        )
        point_spacing_m = (
            0.25 * self._vehicle_contract.collision_check_ds_m
        )
        best = None
        for ratio in _RECOVERY_ARC_CURVATURE_RATIOS:
            curvature_inv_m = ratio * maximum_curvature_inv_m
            try:
                points = _constant_curvature_arc_points(
                    curvature_inv_m,
                    requested_length_m,
                    point_spacing_m,
                )
                profiled = forward_backward_speed_profile(
                    points,
                    initial_speed_mps=initial_speed_mps,
                    limits=self._speed_limits_by_section["turning"],
                    stamp_s=local_map.stamp_s,
                    frame_id=_OUTPUT_FRAME,
                    minimum_clearance_m=0.0,
                    cost=(
                        curvature_inv_m
                        * curvature_inv_m
                        * requested_length_m
                    ),
                    terminal_speed_mps=0.0,
                )
            except (ReferencePipelineError, ValueError):
                continue
            # A primitive may not claim that the vehicle instantaneously
            # slowed to its lateral or method speed cap at the first knot.
            if (
                profiled.samples[0].speed_mps
                + _GEOMETRY_TOLERANCE_M
                < initial_speed_mps
            ):
                continue
            if profiled.samples[-1].s_m < (
                minimum_length_m + _SAFE_PREFIX_LENGTH_GUARD_M
            ):
                continue
            if not _trajectory_satisfies_tracking_contract(
                profiled, self._vehicle_contract
            ):
                continue
            try:
                measured_clearance_m = (
                    validate_committed_trajectory_against_current_scan(
                        profiled,
                        local_map,
                        self._vehicle_contract,
                        clearance_context,
                    )
                )
            except ReferencePipelineError:
                continue
            if measured_clearance_m < acceptance_clearance_m:
                continue
            candidate = (
                measured_clearance_m,
                -abs(curvature_inv_m),
                profiled,
            )
            if best is None or candidate[:2] > best[:2]:
                best = candidate

        if best is None:
            raise ReferencePipelineError(
                "corridor is infeasible and no certified recovery arc "
                "satisfies current-scan clearance"
            )

        measured_clearance_m, unused_curvature_preference, profiled = best
        trajectory = Trajectory(
            samples=profiled.samples,
            minimum_clearance_m=measured_clearance_m,
            cost=profiled.cost,
            reference_stamp_s=local_map.stamp_s,
            frame_id=_OUTPUT_FRAME,
        )
        _validate_open_trajectory(trajectory)
        diagnostics = ReferencePipelineDiagnostics(
            section=raw_problem.section,
            point_count=len(trajectory.samples),
            reference_source=_CERTIFIED_RECOVERY_ARC_SOURCE,
            optimizer_status=_CERTIFIED_RECOVERY_ARC_STATUS,
            optimizer_iterations=0,
            optimizer_workspace_reused=False,
            required_minimum_clearance_m=(
                self._vehicle_contract.minimum_footprint_clearance_m
            ),
            measured_minimum_clearance_m=measured_clearance_m,
            constraint_mode=_CERTIFIED_RECOVERY_ARC_MODE,
            schedule_applied=False,
            trust_region_ratio=0.0,
            safe_prefix_applied=True,
        )
        return ReferencePipelineResult(trajectory, diagnostics)

    def build(
        self,
        local_map: CurrentScanLocalMap,
        initial_speed_mps: float,
        terminal_speed_mps: Optional[float] = None,
        clearance_context: Optional[CurrentScanClearanceContext] = None,
    ) -> ReferencePipelineResult:
        """Build one open trajectory or raise without returning a candidate."""

        if not isinstance(local_map, CurrentScanLocalMap):
            raise ReferencePipelineError(
                "local map must be a CurrentScanLocalMap"
            )
        if local_map.frame_id != _OUTPUT_FRAME:
            raise ReferencePipelineError(
                "local map must already be expressed in base_link"
            )
        context = _resolve_clearance_context(
            local_map, self._vehicle_contract, clearance_context
        )
        initial_speed = _require_nonnegative(
            "initial speed", initial_speed_mps
        )
        if initial_speed > self._vehicle_contract.hardware_speed_limit_mps:
            raise ReferencePipelineError(
                "initial speed exceeds the vehicle contract"
            )
        terminal_speed = None
        if terminal_speed_mps is not None:
            terminal_speed = _require_nonnegative(
                "terminal speed", terminal_speed_mps
            )
            if (
                terminal_speed
                > self._vehicle_contract.hardware_speed_limit_mps
            ):
                raise ReferencePipelineError(
                    "terminal speed exceeds the vehicle contract"
                )

        workspace_preexisting = self._optimizer.workspace_setup_count > 0
        try:
            raw_problem = prepare_reference_problem(
                local_map,
                self._optimization_config,
                apply_width_schedule=False,
            )
            raw_segments = _raw_segments_for_problem(
                local_map,
                self._optimization_config.minimum_point_spacing_m,
            )
            if len(raw_segments) != len(raw_problem.segments):
                raise ReferencePipelineError(
                    "reference preprocessing and corridor evidence disagree"
                )

            raw_left_polyline, raw_right_polyline = _boundary_polylines(
                raw_segments
            )
            observed_boundary_points = context.observed_boundary_points
            observed_boundary_guards_m = (
                context.observed_boundary_guards_m
            )
            prepared_point_evidence = context.prepared_point_evidence
            required_clearance_m = (
                self._vehicle_contract.minimum_footprint_clearance_m
            )
            acceptance_clearance_m = (
                required_clearance_m + _FINAL_CLEARANCE_GUARD_M
            )
            robust_tracking_clearance_m = (
                required_clearance_m
                + self._config.optimizer_safety_margin_m
            )
            raw_centerline_poses = tuple(
                (
                    segment.center.x,
                    segment.center.y,
                    math.atan2(-segment.normal.x, segment.normal.y),
                )
                for segment in raw_problem.segments
            )
            # The inserted origin is the current ``base_link`` pose, whose
            # heading is exactly zero.  A returning-wall centerline can point
            # almost sideways at its first visible knot; using that tangent
            # here rotates the *vehicle* at the origin even though the QP's
            # second-knot offset subsequently enforces zero initial heading.
            raw_centerline_poses = (
                (0.0, 0.0, 0.0),
            ) + raw_centerline_poses[1:]
            raw_centerline_normals = (
                Point2D(0.0, 1.0),
            ) + tuple(
                segment.normal for segment in raw_problem.segments[1:]
            )
            centerline_directional_clearances = (
                _batch_directional_footprint_clearances(
                    raw_centerline_poses,
                    raw_centerline_normals,
                    raw_left_polyline,
                    raw_right_polyline,
                    local_map.forward_obstacle_points,
                    self._vehicle_contract.length_m,
                    self._vehicle_contract.width_m,
                    observed_boundary_points,
                    observed_boundary_guards_m,
                    local_map.left_directly_observed,
                    local_map.right_directly_observed,
                    prepared_point_evidence,
                    context.prepared_observed_left_polyline,
                    context.prepared_observed_right_polyline,
                    context.prepared_raw_point_evidence,
                    robust_tracking_clearance_m,
                )
            )
            try:
                contract_problem = _contract_constrained_problem(
                    raw_problem,
                    raw_segments,
                    self._vehicle_contract,
                    local_map.forward_obstacle_points,
                    # The normal-offset problem already retains its own
                    # vehicle half-width plus optimizer margin in the raw
                    # corridor bounds.  Applying that margin again here would
                    # turn the immutable 0.43 m contract into a false
                    # feasibility gate for narrow but traversable corridors.
                    # Candidate selection below still prefers the extra
                    # tracking margin whenever measured geometry permits it.
                    footprint_guard_m=_FINAL_CLEARANCE_GUARD_M,
                    centerline_directional_clearances=(
                        centerline_directional_clearances
                    ),
                )
            except ReferencePipelineError as error:
                if str(error) != _CORRIDOR_CONTRACT_INFEASIBLE:
                    raise
                return self._build_certified_recovery_arc(
                    local_map,
                    raw_problem,
                    initial_speed,
                    context,
                )
            scheduled_problem = None
            try:
                paper_problem = prepare_reference_problem(
                    local_map,
                    self._optimization_config,
                    apply_width_schedule=True,
                )
                if len(paper_problem.segments) != len(raw_segments):
                    raise ReferencePipelineError(
                        "scheduled and raw reference geometry disagree"
                    )
                if any(
                    (
                        paper_segment.s_m != raw_segment.s_m
                        or paper_segment.center != raw_segment.center
                        or paper_segment.normal != raw_segment.normal
                    )
                    for paper_segment, raw_segment in zip(
                        paper_problem.segments, raw_problem.segments
                    )
                ):
                    raise ReferencePipelineError(
                        "scheduled and raw reference geometry disagree"
                    )
                scheduled_problem = _contract_constrained_problem(
                    paper_problem,
                    raw_segments,
                    self._vehicle_contract,
                    local_map.forward_obstacle_points,
                    centerline_directional_clearances=(
                        centerline_directional_clearances
                    ),
                )
            except (ReferenceOptimizationError, ReferencePipelineError):
                # The paper's outer-boundary/centering schedule is a
                # performance policy, never authority to override the frozen
                # vehicle footprint contract.  Fall back for the whole frame
                # so neighboring knots retain one coherent feasible set.
                scheduled_problem = None

            attempts = []
            if scheduled_problem is not None:
                attempts.append(
                    (
                        scheduled_problem,
                        _PAPER_SCHEDULED_MODE,
                        True,
                        1.0,
                    )
                )
            attempts.append(
                (
                    contract_problem,
                    _CONTRACT_ONLY_MODE,
                    False,
                    1.0,
                )
            )

            accepted = None
            contract_safe_fallback = None
            optimized_attempts = []

            def profile_and_measure(
                optimized_reference,
                point_count=None,
                terminal_speed_override=terminal_speed,
                points_override=None,
            ):
                points = optimized_reference.points
                evidence_segments = raw_segments
                if points_override is not None:
                    points = tuple(points_override)
                    evidence_segments = raw_segments[:len(points)]
                elif point_count is not None:
                    points = points[:point_count]
                    evidence_segments = raw_segments[:point_count]
                curvature_count = len(points)
                curvature_speed_section = optimized_reference.section
                if max(
                    abs(curvature_inv_m)
                    for curvature_inv_m in optimized_reference.curvatures_inv_m[
                        :curvature_count
                    ]
                ) >= self._config.curvature_turning_threshold_inv_m:
                    curvature_speed_section = "turning"
                profiled_reference = forward_backward_speed_profile(
                    points,
                    initial_speed_mps=initial_speed,
                    limits=self._speed_limits_by_section[
                        curvature_speed_section
                    ],
                    stamp_s=local_map.stamp_s,
                    frame_id=_OUTPUT_FRAME,
                    minimum_clearance_m=0.0,
                    cost=optimized_reference.curvature_cost,
                    terminal_speed_mps=terminal_speed_override,
                )
                if not _trajectory_satisfies_tracking_contract(
                    profiled_reference, self._vehicle_contract
                ):
                    return None
                measured_clearance_m = _measure_minimum_clearance(
                    profiled_reference,
                    evidence_segments,
                    self._vehicle_contract,
                    local_map.forward_obstacle_points,
                    observed_boundary_points,
                    observed_boundary_guards_m,
                    local_map.left_directly_observed,
                    local_map.right_directly_observed,
                    prepared_point_evidence,
                    context.prepared_observed_left_polyline,
                    context.prepared_observed_right_polyline,
                    context.prepared_raw_point_evidence,
                    robust_tracking_clearance_m,
                )
                return profiled_reference, measured_clearance_m

            for (
                candidate_problem,
                candidate_mode,
                candidate_schedule_applied,
                candidate_trust_ratio,
            ) in attempts:
                optimized = self._optimizer.solve(candidate_problem)
                evaluated = profile_and_measure(optimized)
                optimized_attempts.append(
                    (
                        optimized,
                        candidate_mode,
                        candidate_schedule_applied,
                        candidate_trust_ratio,
                        None if evaluated is None else evaluated[1],
                    )
                )
                if evaluated is None:
                    continue
                profiled, minimum_clearance_m = evaluated
                candidate_result = (
                    optimized,
                    profiled,
                    minimum_clearance_m,
                    candidate_mode,
                    candidate_schedule_applied,
                    candidate_trust_ratio,
                    False,
                )
                if minimum_clearance_m >= acceptance_clearance_m and (
                    contract_safe_fallback is None
                    or minimum_clearance_m
                    > contract_safe_fallback[2] + _GEOMETRY_TOLERANCE_M
                ):
                    contract_safe_fallback = candidate_result
                if minimum_clearance_m >= robust_tracking_clearance_m:
                    accepted = candidate_result
                    break

            if accepted is None:
                for trust_ratio in _TRUST_REGION_RATIOS:
                    try:
                        trust_problem = _anchor_trust_region_problem(
                            contract_problem, trust_ratio
                        )
                        optimized = self._optimizer.solve(trust_problem)
                    except (
                        ReferenceOptimizationError,
                        ReferencePipelineError,
                        ValueError,
                    ):
                        # Trust regions are optional recovery attempts.  One
                        # unrepresentable ratio cannot erase earlier QP
                        # results that may still contain a verified safe
                        # terminal prefix.
                        continue
                    try:
                        evaluated = profile_and_measure(optimized)
                    except (
                        ReferenceOptimizationError,
                        ReferencePipelineError,
                        ValueError,
                    ):
                        evaluated = None
                    optimized_attempts.append(
                        (
                            optimized,
                            _CONTRACT_TRUST_REGION_MODE,
                            False,
                            trust_ratio,
                            None if evaluated is None else evaluated[1],
                        )
                    )
                    if evaluated is None:
                        continue
                    profiled, minimum_clearance_m = evaluated
                    candidate_result = (
                        optimized,
                        profiled,
                        minimum_clearance_m,
                        _CONTRACT_TRUST_REGION_MODE,
                        False,
                        trust_ratio,
                        False,
                    )
                    if minimum_clearance_m >= acceptance_clearance_m and (
                        contract_safe_fallback is None
                        or minimum_clearance_m
                        > contract_safe_fallback[2] + _GEOMETRY_TOLERANCE_M
                    ):
                        contract_safe_fallback = candidate_result
                    if minimum_clearance_m >= robust_tracking_clearance_m:
                        accepted = candidate_result
                        break

            if accepted is None:
                for heading_ratio in _HEADING_RECOVERY_RATIOS:
                    try:
                        heading_problem = _heading_recovery_problem(
                            contract_problem, heading_ratio
                        )
                        optimized = self._optimizer.solve(heading_problem)
                    except (
                        ReferenceOptimizationError,
                        ReferencePipelineError,
                        ValueError,
                    ):
                        continue
                    try:
                        evaluated = profile_and_measure(optimized)
                    except (
                        ReferenceOptimizationError,
                        ReferencePipelineError,
                        ValueError,
                    ):
                        evaluated = None
                    optimized_attempts.append(
                        (
                            optimized,
                            _CONTRACT_HEADING_RECOVERY_MODE,
                            False,
                            heading_ratio,
                            None if evaluated is None else evaluated[1],
                        )
                    )
                    if evaluated is None:
                        continue
                    profiled, minimum_clearance_m = evaluated
                    candidate_result = (
                        optimized,
                        profiled,
                        minimum_clearance_m,
                        _CONTRACT_HEADING_RECOVERY_MODE,
                        False,
                        heading_ratio,
                        False,
                    )
                    if minimum_clearance_m >= acceptance_clearance_m and (
                        contract_safe_fallback is None
                        or minimum_clearance_m
                        > contract_safe_fallback[2]
                        + _GEOMETRY_TOLERANCE_M
                    ):
                        contract_safe_fallback = candidate_result
                    if minimum_clearance_m >= robust_tracking_clearance_m:
                        accepted = candidate_result
                        break

            safe_prefix_fallback = None
            if accepted is None and contract_safe_fallback is None:
                stopping_distance_m = (
                    initial_speed * initial_speed
                    / (
                        2.0
                        * self._vehicle_contract
                        .conservative_brake_deceleration_mps2
                    )
                )
                minimum_prefix_length_m = max(
                    self._config.minimum_safe_prefix_length_m,
                    stopping_distance_m
                    + self._vehicle_contract.collision_check_ds_m,
                )
                prefix_attempts = sorted(
                    optimized_attempts,
                    key=lambda attempt: _safe_prefix_attempt_priority(
                        attempt[1], attempt[4]
                    ),
                )
                for (
                    optimized,
                    candidate_mode,
                    candidate_schedule_applied,
                    candidate_trust_ratio,
                    unused_full_clearance_m,
                ) in prefix_attempts:
                    # A full candidate has already failed.  Re-profile each
                    # strict prefix from longest to shortest with an explicit
                    # zero terminal speed.  A three-knot QP has no legal
                    # strict prefix, so sample progressively shorter points
                    # on its final segment instead.  Those points remain on
                    # the optimized polyline and are subjected to the same
                    # footprint, curvature, curvature-rate, braking-distance,
                    # and current-scan evidence checks as every other result.
                    prefix_options = []
                    if len(optimized.points) == 3:
                        start = optimized.points[-2]
                        end = optimized.points[-1]
                        for fraction in _THREE_POINT_TERMINAL_FRACTIONS:
                            prefix_options.append(
                                (
                                    None,
                                    optimized.points[:-1]
                                    + (
                                        Point2D(
                                            start.x
                                            + fraction * (end.x - start.x),
                                            start.y
                                            + fraction * (end.y - start.y),
                                        ),
                                    ),
                                )
                            )
                    else:
                        prefix_options.extend(
                            (point_count, None)
                            for point_count in (
                                _bounded_strict_prefix_point_counts(
                                    len(optimized.points)
                                )
                            )
                        )
                    for point_count, points_override in prefix_options:
                        try:
                            evaluated = profile_and_measure(
                                optimized,
                                point_count=point_count,
                                terminal_speed_override=0.0,
                                points_override=points_override,
                            )
                        except (
                            ReferenceOptimizationError,
                            ReferencePipelineError,
                            ValueError,
                        ):
                            continue
                        if evaluated is None:
                            continue
                        profiled, minimum_clearance_m = evaluated
                        prefix_length_m = profiled.samples[-1].s_m
                        if prefix_length_m < (
                            minimum_prefix_length_m
                            + _SAFE_PREFIX_LENGTH_GUARD_M
                        ):
                            continue
                        if minimum_clearance_m < acceptance_clearance_m:
                            continue
                        candidate_result = (
                            optimized,
                            profiled,
                            minimum_clearance_m,
                            candidate_mode,
                            candidate_schedule_applied,
                            candidate_trust_ratio,
                            True,
                        )
                        if safe_prefix_fallback is None:
                            safe_prefix_fallback = candidate_result
                        else:
                            previous_length_m = (
                                safe_prefix_fallback[1].samples[-1].s_m
                            )
                            if (
                                prefix_length_m
                                > previous_length_m
                                + _GEOMETRY_TOLERANCE_M
                                or (
                                    math.isclose(
                                        prefix_length_m,
                                        previous_length_m,
                                        rel_tol=0.0,
                                        abs_tol=_GEOMETRY_TOLERANCE_M,
                                    )
                                    and minimum_clearance_m
                                    > safe_prefix_fallback[2]
                                    + _GEOMETRY_TOLERANCE_M
                                )
                            ):
                                safe_prefix_fallback = candidate_result
                        # This is the longest safe prefix of this QP result.
                        break
                    if (
                        safe_prefix_fallback is not None
                        and safe_prefix_fallback[1].samples[-1].s_m
                        + _SAFE_PREFIX_LENGTH_GUARD_M
                        >= max(
                            minimum_prefix_length_m,
                            max(
                                sample.speed_mps
                                for sample in safe_prefix_fallback[1].samples
                            )
                            * _SAFE_PREFIX_PREFERRED_LOOKAHEAD_S,
                        )
                    ):
                        # Full trajectories above still follow paper-policy
                        # order.  Once all full attempts fail, terminal-stop
                        # prefixes instead prioritize the heading-recovery
                        # and trust-region QPs designed for this degraded
                        # geometry.  A certified prefix covering the paper
                        # horizon plus one command interval at its own speed
                        # is sufficient for this receding-horizon frame.
                        # Rechecking every later
                        # QP solely for a marginally longer fallback
                        # previously consumed 300--500 ms in tight bends and
                        # made a 125 ms controller incapable of publishing an
                        # otherwise certified stop trajectory.
                        break

            if accepted is None:
                accepted = (
                    contract_safe_fallback
                    if contract_safe_fallback is not None
                    else safe_prefix_fallback
                )

            if accepted is None:
                if local_map.horizon_m + _GEOMETRY_TOLERANCE_M < (
                    self._config.minimum_safe_prefix_length_m
                ):
                    # A terminal hairpin scan can expose a real but shorter
                    # centre-line sliver than the required stopping prefix.
                    # Repeating the QP cannot manufacture that missing
                    # horizon and stopping in place freezes the same view.
                    # The independent bounded arc is allowed here only after
                    # every QP/full-prefix attempt failed; it must still prove
                    # its complete rectangle and zero-speed endpoint against
                    # this exact scan before returning a command candidate.
                    return self._build_certified_recovery_arc(
                        local_map,
                        raw_problem,
                        initial_speed,
                        context,
                    )
                raise ReferencePipelineError(
                    "final reference violates vehicle-contract minimum "
                    "clearance"
                )

            (
                optimized,
                profiled,
                minimum_clearance_m,
                constraint_mode,
                schedule_applied,
                trust_region_ratio,
                safe_prefix_applied,
            ) = accepted
            reference_source = _OPTIMIZED_SOURCE
            optimizer_status = optimized.status
            optimizer_iterations = optimized.iterations
            workspace_reused = workspace_preexisting
            cost = optimized.curvature_cost

            trajectory = Trajectory(
                samples=profiled.samples,
                minimum_clearance_m=minimum_clearance_m,
                cost=cost,
                reference_stamp_s=local_map.stamp_s,
                frame_id=_OUTPUT_FRAME,
            )
        except ReferencePipelineError:
            raise
        except (ReferenceOptimizationError, ValueError) as error:
            raise ReferencePipelineError(
                "current-scan reference pipeline failed: {}".format(error)
            ) from error

        _validate_open_trajectory(trajectory)
        diagnostics = ReferencePipelineDiagnostics(
            section=raw_problem.section,
            point_count=len(profiled.samples),
            reference_source=reference_source,
            optimizer_status=optimizer_status,
            optimizer_iterations=optimizer_iterations,
            optimizer_workspace_reused=workspace_reused,
            required_minimum_clearance_m=required_clearance_m,
            measured_minimum_clearance_m=minimum_clearance_m,
            constraint_mode=constraint_mode,
            schedule_applied=schedule_applied,
            trust_region_ratio=trust_region_ratio,
            safe_prefix_applied=safe_prefix_applied,
        )
        return ReferencePipelineResult(trajectory, diagnostics)
