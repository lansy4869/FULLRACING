"""Paper-shaped, ROS-free persistent OSQP LTV trajectory tracker.

This controller is a **functional substitution** for the nonlinear program
reported by the 2025 mapless-racing paper.  It preserves the published state
``(x, y, psi)``, control ``(v, delta)``, five-step horizon, 0.125 s sample
time, section-dependent weights, Ackermann dynamics, and first-control
receding-horizon interface.  It linearizes those dynamics around the current
reference and solves the resulting QP with a persistent OSQP workspace.

It is not an exact reproduction of the paper's nonlinear solver.  In
particular, this module performs no delay prediction and has no ROS imports.
"""

import math
import time
from dataclasses import dataclass, fields
from numbers import Integral, Real
from typing import Optional, Sequence, Tuple

import numpy as np
import osqp
from scipy import sparse

from vda_rhp_core.models import Trajectory, TrajectorySample, VehicleState
from vda_rhp_core.vehicle_contract import (
    VehicleContract,
    validate_vehicle_contract,
)


REQUIRED_OSQP_VERSION = "0.6.7.post3"
TRACKER_BACKEND_IDENTITY = (
    "TRACKER_OSQP_LTV_SUBSTITUTION_FOR_PAPER_CA"
    "SADI_IPOPT_NMPC"
)
_ACCEPTED_STATUSES = frozenset(("solved", "solved inaccurate"))
_PAPER_HORIZON_STEPS = 5
_PAPER_SAMPLE_TIME_S = 0.125
_GEOMETRY_EPSILON_M = 1.0e-9
_TIME_EPSILON_S = 1.0e-9
_BASE_FRAME = "base_link"
_STATION_GEOMETRY_RELATIVE_TOLERANCE = 1.0e-3
_STATION_GEOMETRY_ABSOLUTE_TOLERANCE_M = 1.0e-6
_LATERAL_ACCELERATION_TOLERANCE_MPS2 = 1.0e-6


class _MpcFailure(ValueError):
    """Internal fail-closed validation or solver-output failure."""


def _require_finite(description: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        number = float(value)
        finite = math.isfinite(number)
    except (OverflowError, TypeError, ValueError):
        finite = False
        number = 0.0
    if not finite:
        raise ValueError("{} must be finite".format(description))
    return number


def _require_positive(description: str, value: Real) -> float:
    number = _require_finite(description, value)
    if number <= 0.0:
        raise ValueError("{} must be positive".format(description))
    return number


def _require_nonnegative(description: str, value: Real) -> float:
    number = _require_finite(description, value)
    if number < 0.0:
        raise ValueError("{} must be non-negative".format(description))
    return number


def _require_safe_lateral_acceleration(
    description: str,
    speed_mps: float,
    steering_rad: float,
    vehicle: VehicleContract,
) -> float:
    """Return Ackermann lateral acceleration or fail above the hard limit."""

    try:
        lateral_acceleration_mps2 = (
            speed_mps**2
            * abs(math.tan(steering_rad))
            / vehicle.wheelbase_m
        )
    except (OverflowError, TypeError, ValueError, ZeroDivisionError):
        lateral_acceleration_mps2 = math.inf
    if not math.isfinite(lateral_acceleration_mps2):
        raise _MpcFailure(
            "{} lateral acceleration is non-finite".format(description)
        )
    maximum_mps2 = vehicle.maximum_lateral_acceleration_mps2
    if lateral_acceleration_mps2 > (
        maximum_mps2 + _LATERAL_ACCELERATION_TOLERANCE_MPS2
    ):
        raise _MpcFailure(
            "{} lateral acceleration {:.9g} m/s^2 exceeds maximum "
            "{:.9g} m/s^2 (tolerance {:.1e} m/s^2)".format(
                description,
                lateral_acceleration_mps2,
                maximum_mps2,
                _LATERAL_ACCELERATION_TOLERANCE_MPS2,
            )
        )
    return lateral_acceleration_mps2


@dataclass(frozen=True)
class TrackerWeights:
    """Published diagonal stage weights and their engineering section."""

    section: str
    q_diagonal: Tuple[float, float, float]
    r_diagonal: Tuple[float, float]

    def __post_init__(self) -> None:
        if self.section not in {"turning", "near_turn", "long_straight"}:
            raise ValueError("tracker section is invalid")
        if len(self.q_diagonal) != 3 or len(self.r_diagonal) != 2:
            raise ValueError("tracker weights have invalid dimensions")
        for value in self.q_diagonal + self.r_diagonal:
            _require_positive("tracker weight", value)


def select_section_weights(reference_point_count: int) -> TrackerWeights:
    """Select the paper's Q/R pair using the shared point-count ties."""

    if (
        isinstance(reference_point_count, bool)
        or not isinstance(reference_point_count, Integral)
        or reference_point_count <= 0
    ):
        raise ValueError("reference point count must be a positive integer")
    if reference_point_count < 10:
        return TrackerWeights(
            "turning", (2.75, 2.75, 0.5), (2.0, 1.5)
        )
    if reference_point_count < 30:
        return TrackerWeights(
            "near_turn", (1.0, 1.0, 0.5), (2.0, 3.5)
        )
    return TrackerWeights(
        "long_straight", (1.0, 1.0, 0.5), (3.0, 4.5)
    )


@dataclass(frozen=True)
class MpcConfig:
    """Auditable fixed-horizon LTV-QP configuration in SI units."""

    horizon_steps: int = _PAPER_HORIZON_STEPS
    sample_time_s: float = _PAPER_SAMPLE_TIME_S
    maximum_speed_mps: float = 5.0
    maximum_reference_age_s: float = 2.0
    minimum_remaining_reference_m: float = 0.15
    state_position_margin_m: float = 2.0
    state_heading_margin_rad: float = 1.5
    solver_absolute_tolerance: float = 1.0e-5
    solver_relative_tolerance: float = 1.0e-5
    solver_maximum_iterations: int = 4000
    solver_time_limit_s: float = 0.08
    solver_deadline_s: float = 0.10
    solution_constraint_tolerance: float = 2.0e-4

    def __post_init__(self) -> None:
        if (
            isinstance(self.horizon_steps, bool)
            or not isinstance(self.horizon_steps, Integral)
            or self.horizon_steps != _PAPER_HORIZON_STEPS
        ):
            raise ValueError("paper horizon must remain N=5")
        sample_time_s = _require_positive(
            "sample time", self.sample_time_s
        )
        if not math.isclose(
            sample_time_s,
            _PAPER_SAMPLE_TIME_S,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("paper sample time must remain 0.125 s")
        for description, value in (
            ("maximum speed", self.maximum_speed_mps),
            ("maximum reference age", self.maximum_reference_age_s),
            (
                "minimum remaining reference",
                self.minimum_remaining_reference_m,
            ),
            ("state position margin", self.state_position_margin_m),
            ("state heading margin", self.state_heading_margin_rad),
            ("solver absolute tolerance", self.solver_absolute_tolerance),
            ("solver relative tolerance", self.solver_relative_tolerance),
            ("solver time limit", self.solver_time_limit_s),
            ("solver deadline", self.solver_deadline_s),
            (
                "solution constraint tolerance",
                self.solution_constraint_tolerance,
            ),
        ):
            _require_positive(description, value)
        if (
            isinstance(self.solver_maximum_iterations, bool)
            or not isinstance(self.solver_maximum_iterations, Integral)
            or self.solver_maximum_iterations <= 0
        ):
            raise ValueError("solver maximum iterations must be positive")
        if self.solver_time_limit_s >= self.sample_time_s:
            raise ValueError("solver time limit must be below sample time")
        if self.solver_deadline_s >= self.sample_time_s:
            raise ValueError("solver deadline must be below sample time")


@dataclass(frozen=True)
class TrackingState:
    """Current rear-axle state; pose is in the reference vehicle frame."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    steering_rad: float

    def __post_init__(self) -> None:
        for description, value in (
            ("tracking x", self.x_m),
            ("tracking y", self.y_m),
            ("tracking yaw", self.yaw_rad),
            ("tracking steering", self.steering_rad),
        ):
            _require_finite(description, value)
        _require_nonnegative("tracking speed", self.speed_mps)


@dataclass(frozen=True)
class ValidatedTrackingReference:
    """A committed trajectory revalidated in its current vehicle frame.

    ``Trajectory.reference_stamp_s`` remains the source-planning stamp while
    a committed trajectory is transformed between vehicle frames.  Treating
    that source stamp as freshness would incorrectly expire a still-valid
    commit.  The committed-reference owner therefore supplies the timestamp
    at which it most recently revalidated and transformed the trajectory.
    Plain :class:`Trajectory` inputs remain supported and use their source
    stamp directly, so callers cannot silently bypass the stale-input gate.
    """

    trajectory: Trajectory
    validation_stamp_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, Trajectory):
            raise ValueError("validated reference requires a Trajectory")
        validation_stamp_s = _require_nonnegative(
            "reference validation stamp", self.validation_stamp_s
        )
        try:
            source_stamp_s = _require_nonnegative(
                "reference source stamp",
                self.trajectory.reference_stamp_s,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(str(error))
        if validation_stamp_s + _TIME_EPSILON_S < source_stamp_s:
            raise ValueError(
                "reference validation stamp cannot precede source stamp"
            )


@dataclass(frozen=True)
class MpcCommand:
    """First bounded Ackermann control selected by the QP."""

    speed_mps: float
    steering_rad: float

    def __post_init__(self) -> None:
        _require_nonnegative("MPC command speed", self.speed_mps)
        _require_finite("MPC command steering", self.steering_rad)


@dataclass(frozen=True)
class MpcPredictionState:
    """One finite pose from the optimized six-state prediction."""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        _require_finite("prediction x", self.x_m)
        _require_finite("prediction y", self.y_m)
        _require_finite("prediction yaw", self.yaw_rad)


@dataclass(frozen=True)
class MpcResult:
    """Fail-closed tracker result with solver and reuse diagnostics."""

    success: bool
    command: Optional[MpcCommand]
    status: str
    failure_reason: str
    solve_time_s: float
    deadline_miss: bool
    workspace_reused: bool
    section: str
    prediction: Tuple[MpcPredictionState, ...]
    backend_identity: str = TRACKER_BACKEND_IDENTITY

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool):
            raise ValueError("MPC success must be bool")
        if not isinstance(self.deadline_miss, bool):
            raise ValueError("MPC deadline_miss must be bool")
        if not isinstance(self.workspace_reused, bool):
            raise ValueError("MPC workspace_reused must be bool")
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("MPC status must be non-empty")
        if not isinstance(self.failure_reason, str):
            raise ValueError("MPC failure reason must be a string")
        _require_nonnegative("MPC solve time", self.solve_time_s)
        if self.section not in {
            "unknown",
            "turning",
            "near_turn",
            "long_straight",
        }:
            raise ValueError("MPC section is invalid")
        object.__setattr__(self, "prediction", tuple(self.prediction))
        if self.backend_identity != TRACKER_BACKEND_IDENTITY:
            raise ValueError("MPC backend identity is invalid")
        if self.success:
            if self.command is None:
                raise ValueError("successful MPC result requires a command")
            if self.failure_reason:
                raise ValueError("successful MPC result cannot have failure")
            if len(self.prediction) != _PAPER_HORIZON_STEPS + 1:
                raise ValueError("successful MPC prediction must have 6 poses")
        elif self.command is not None:
            raise ValueError("failed MPC result must not expose a command")

    @property
    def speed_mps(self) -> float:
        return 0.0 if self.command is None else self.command.speed_mps

    @property
    def steering_rad(self) -> float:
        return 0.0 if self.command is None else self.command.steering_rad


@dataclass(frozen=True)
class _ReferenceState:
    x_m: float
    y_m: float
    yaw_rad: float
    curvature_inv_m: float
    speed_mps: float


@dataclass(frozen=True)
class _ReferenceHorizon:
    states: Tuple[_ReferenceState, ...]
    controls: Tuple[Tuple[float, float], ...]
    weights: TrackerWeights
    terminal_stop: bool
    terminal_endpoint_x_m: float
    terminal_endpoint_y_m: float
    terminal_tangent_x: float
    terminal_tangent_y: float
    terminal_remaining_m: float
    terminal_first_control_speed_limit_mps: float


@dataclass(frozen=True)
class _QpData:
    p_matrix: sparse.csc_matrix
    gradient: np.ndarray
    a_matrix: sparse.csc_matrix
    lower: np.ndarray
    upper: np.ndarray


def _unwrap_near(angle_rad: float, anchor_rad: float) -> float:
    return anchor_rad + math.atan2(
        math.sin(angle_rad - anchor_rad),
        math.cos(angle_rad - anchor_rad),
    )


def _validate_sample(sample: object, index: int) -> TrajectorySample:
    if not isinstance(sample, TrajectorySample):
        raise _MpcFailure(
            "reference sample {} must be a TrajectorySample".format(index)
        )
    for name in (
        "s_m",
        "x_m",
        "y_m",
        "yaw_rad",
        "curvature_inv_m",
        "speed_mps",
    ):
        try:
            _require_finite(
                "reference sample {} {}".format(index, name),
                getattr(sample, name),
            )
        except (AttributeError, ValueError) as error:
            raise _MpcFailure(str(error))
    if sample.s_m < 0.0:
        raise _MpcFailure("reference station must be non-negative")
    if sample.speed_mps < 0.0:
        raise _MpcFailure("reference speed must be non-negative")
    return sample


def _validated_samples(reference: object) -> Tuple[TrajectorySample, ...]:
    if not isinstance(reference, Trajectory):
        raise _MpcFailure("reference must be a Trajectory")
    try:
        samples = tuple(reference.samples)
    except (AttributeError, TypeError) as error:
        raise _MpcFailure("reference samples are unavailable") from error
    if len(samples) < 3:
        raise _MpcFailure("reference must contain at least three samples")
    validated = tuple(
        _validate_sample(sample, index)
        for index, sample in enumerate(samples)
    )
    if any(
        current.s_m - previous.s_m <= _GEOMETRY_EPSILON_M
        for previous, current in zip(validated, validated[1:])
    ):
        raise _MpcFailure(
            "reference stations must be finite and strictly increasing"
        )
    for previous, current in zip(validated, validated[1:]):
        station_delta_m = current.s_m - previous.s_m
        distance_m = math.hypot(
            current.x_m - previous.x_m,
            current.y_m - previous.y_m,
        )
        if not math.isfinite(distance_m) or distance_m <= _GEOMETRY_EPSILON_M:
            raise _MpcFailure(
                "reference geometry must have finite nonzero segments"
            )
        if not math.isclose(
            station_delta_m,
            distance_m,
            rel_tol=_STATION_GEOMETRY_RELATIVE_TOLERANCE,
            abs_tol=_STATION_GEOMETRY_ABSOLUTE_TOLERANCE_M,
        ):
            raise _MpcFailure(
                "reference station delta disagrees with geometric arc length"
            )
    return validated


def _projection_station(
    samples: Sequence[TrajectorySample], x_m: float, y_m: float
) -> float:
    best_distance_squared_m2 = math.inf
    best_station_m = samples[0].s_m
    for start, end in zip(samples, samples[1:]):
        dx_m = end.x_m - start.x_m
        dy_m = end.y_m - start.y_m
        length_squared_m2 = dx_m * dx_m + dy_m * dy_m
        fraction = (
            (x_m - start.x_m) * dx_m
            + (y_m - start.y_m) * dy_m
        ) / length_squared_m2
        fraction = min(1.0, max(0.0, fraction))
        projected_x_m = start.x_m + fraction * dx_m
        projected_y_m = start.y_m + fraction * dy_m
        distance_squared_m2 = (
            (x_m - projected_x_m) ** 2
            + (y_m - projected_y_m) ** 2
        )
        station_m = start.s_m + fraction * (end.s_m - start.s_m)
        if (
            distance_squared_m2 < best_distance_squared_m2
            or (
                distance_squared_m2 == best_distance_squared_m2
                and station_m > best_station_m
            )
        ):
            best_distance_squared_m2 = distance_squared_m2
            best_station_m = station_m
    return best_station_m


def _interpolate_reference(
    samples: Sequence[TrajectorySample], station_m: float
) -> _ReferenceState:
    if station_m < samples[0].s_m - _GEOMETRY_EPSILON_M:
        raise _MpcFailure("reference interpolation precedes open trajectory")
    if station_m > samples[-1].s_m + _GEOMETRY_EPSILON_M:
        raise _MpcFailure("reference is too short for prediction horizon")
    station_m = min(samples[-1].s_m, max(samples[0].s_m, station_m))
    for start, end in zip(samples, samples[1:]):
        if station_m <= end.s_m:
            fraction = (station_m - start.s_m) / (end.s_m - start.s_m)
            end_yaw_rad = _unwrap_near(end.yaw_rad, start.yaw_rad)
            return _ReferenceState(
                x_m=start.x_m + fraction * (end.x_m - start.x_m),
                y_m=start.y_m + fraction * (end.y_m - start.y_m),
                yaw_rad=(
                    start.yaw_rad
                    + fraction * (end_yaw_rad - start.yaw_rad)
                ),
                curvature_inv_m=(
                    start.curvature_inv_m
                    + fraction
                    * (end.curvature_inv_m - start.curvature_inv_m)
                ),
                speed_mps=(
                    start.speed_mps
                    + fraction * (end.speed_mps - start.speed_mps)
                ),
            )
    last = samples[-1]
    return _ReferenceState(
        last.x_m,
        last.y_m,
        last.yaw_rad,
        last.curvature_inv_m,
        last.speed_mps,
    )


def _as_tracking_state(state: object) -> TrackingState:
    if isinstance(state, TrackingState):
        try:
            return TrackingState(
                state.x_m,
                state.y_m,
                state.yaw_rad,
                state.speed_mps,
                state.steering_rad,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise _MpcFailure(str(error))
    if isinstance(state, VehicleState):
        try:
            _require_finite("vehicle yaw rate", state.yaw_rate_radps)
            return TrackingState(
                0.0, 0.0, 0.0, state.speed_mps, state.steering_rad
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise _MpcFailure(str(error))
    raise _MpcFailure("state must be VehicleState or TrackingState")


def _trajectory_and_freshness(
    reference: object,
) -> Tuple[Trajectory, float]:
    if isinstance(reference, ValidatedTrackingReference):
        try:
            validated = ValidatedTrackingReference(
                reference.trajectory,
                reference.validation_stamp_s,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise _MpcFailure(str(error))
        return validated.trajectory, validated.validation_stamp_s
    if isinstance(reference, Trajectory):
        try:
            return reference, _require_nonnegative(
                "reference source stamp", reference.reference_stamp_s
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise _MpcFailure(str(error))
    raise _MpcFailure(
        "reference must be a Trajectory or ValidatedTrackingReference"
    )


def _explicit_upper_csc(matrix: np.ndarray) -> sparse.csc_matrix:
    size = matrix.shape[0]
    data = []
    indices = []
    indptr = [0]
    for column in range(size):
        for row in range(column + 1):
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


def _explicit_dense_csc(matrix: np.ndarray) -> sparse.csc_matrix:
    rows, columns = matrix.shape
    data = []
    indices = []
    indptr = [0]
    for column in range(columns):
        for row in range(rows):
            data.append(float(matrix[row, column]))
            indices.append(row)
        indptr.append(len(data))
    return sparse.csc_matrix(
        (
            np.asarray(data, dtype=float),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(rows, columns),
    )


class PaperLtvTracker:
    """Track an open local trajectory with one persistent OSQP workspace."""

    backend_identity = TRACKER_BACKEND_IDENTITY

    def __init__(
        self, vehicle_contract: VehicleContract, config: MpcConfig
    ) -> None:
        if not isinstance(config, MpcConfig):
            raise ValueError("tracker config must be MpcConfig")
        if osqp.__version__ != REQUIRED_OSQP_VERSION:
            raise ValueError(
                "OSQP {} is required, found {}".format(
                    REQUIRED_OSQP_VERSION, osqp.__version__
                )
            )
        try:
            self._vehicle = validate_vehicle_contract(vehicle_contract)
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("vehicle contract is invalid: {}".format(error))
        try:
            self._config = MpcConfig(
                **{
                    field.name: getattr(config, field.name)
                    for field in fields(MpcConfig)
                }
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("tracker config is invalid: {}".format(error))
        self._solver = None
        self._workspace_generation = 0
        self._workspace_setup_count = 0
        self._last_solution = None

    @property
    def horizon_steps(self) -> int:
        return self._config.horizon_steps

    @property
    def sample_time_s(self) -> float:
        return self._config.sample_time_s

    @property
    def workspace_identity(self) -> int:
        return self._workspace_generation

    @property
    def workspace_setup_count(self) -> int:
        return self._workspace_setup_count

    @property
    def _maximum_speed_mps(self) -> float:
        return min(
            self._config.maximum_speed_mps,
            self._vehicle.hardware_speed_limit_mps,
            self._vehicle.v_max,
        )

    @property
    def _minimum_steering_rad(self) -> float:
        return max(
            -self._vehicle.maximum_angle_rad,
            self._vehicle.s_min,
        )

    @property
    def _maximum_steering_rad(self) -> float:
        return min(
            self._vehicle.maximum_angle_rad,
            self._vehicle.s_max,
        )

    def _reference_horizon(
        self,
        state: TrackingState,
        reference: Trajectory,
        freshness_stamp_s: float,
        now_s: float,
    ) -> _ReferenceHorizon:
        try:
            reference_stamp_s = _require_nonnegative(
                "reference stamp", reference.reference_stamp_s
            )
            _require_nonnegative(
                "reference minimum clearance",
                reference.minimum_clearance_m,
            )
            _require_nonnegative("reference cost", reference.cost)
            frame_id = reference.frame_id
        except (AttributeError, TypeError, ValueError) as error:
            raise _MpcFailure(str(error))
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise _MpcFailure("reference frame must be non-empty")
        if frame_id != _BASE_FRAME:
            raise _MpcFailure(
                "reference frame must be {}".format(_BASE_FRAME)
            )
        if (
            reference.minimum_clearance_m
            + _GEOMETRY_EPSILON_M
            < self._vehicle.minimum_footprint_clearance_m
        ):
            raise _MpcFailure(
                "reference minimum clearance is below vehicle requirement"
            )
        if reference_stamp_s - now_s > _TIME_EPSILON_S:
            raise _MpcFailure("reference source stamp is in the future")
        age_s = now_s - freshness_stamp_s
        if age_s < -_TIME_EPSILON_S:
            raise _MpcFailure("reference validation stamp is in the future")
        if age_s > self._config.maximum_reference_age_s:
            raise _MpcFailure("reference is stale")

        samples = _validated_samples(reference)
        if any(
            sample.speed_mps > self._maximum_speed_mps + 1.0e-9
            for sample in samples
        ):
            raise _MpcFailure("reference speed exceeds vehicle bound")
        for index, sample in enumerate(samples):
            steering_rad = math.atan(
                self._vehicle.wheelbase_m * sample.curvature_inv_m
            )
            if (
                steering_rad < self._minimum_steering_rad - 1.0e-9
                or steering_rad > self._maximum_steering_rad + 1.0e-9
            ):
                raise _MpcFailure(
                    "reference sample {} curvature exceeds steering bound".format(
                        index
                    )
                )
            _require_safe_lateral_acceleration(
                "reference sample {}".format(index),
                sample.speed_mps,
                steering_rad,
                self._vehicle,
            )
        start_station_m = _projection_station(samples, state.x_m, state.y_m)
        remaining_m = samples[-1].s_m - start_station_m
        if remaining_m < self._config.minimum_remaining_reference_m:
            raise _MpcFailure("reference is too short after projection")
        stopping_distance_m = (
            state.speed_mps * state.speed_mps
            / (
                2.0
                * self._vehicle.conservative_brake_deceleration_mps2
            )
        )
        terminal_stop_is_safe = (
            stopping_distance_m
            <= remaining_m + _GEOMETRY_EPSILON_M
        )
        if not terminal_stop_is_safe:
            raise _MpcFailure(
                "finite reference cannot preserve a safe terminal stop"
            )
        terminal_start = samples[-2]
        terminal_end = samples[-1]
        terminal_dx_m = terminal_end.x_m - terminal_start.x_m
        terminal_dy_m = terminal_end.y_m - terminal_start.y_m
        terminal_segment_length_m = math.hypot(
            terminal_dx_m, terminal_dy_m
        )
        if terminal_segment_length_m <= _GEOMETRY_EPSILON_M:
            raise _MpcFailure("terminal reference segment is invalid")
        terminal_tangent_x = terminal_dx_m / terminal_segment_length_m
        terminal_tangent_y = terminal_dy_m / terminal_segment_length_m
        terminal_chord_x_m = terminal_end.x_m - state.x_m
        terminal_chord_y_m = terminal_end.y_m - state.y_m
        terminal_directional_remaining_m = (
            terminal_tangent_x * terminal_chord_x_m
            + terminal_tangent_y * terminal_chord_y_m
        )
        if terminal_directional_remaining_m <= (
            self._config.solution_constraint_tolerance
        ):
            # A strongly curved safe prefix can finish with its final segment
            # pointing back toward the current pose.  That tangent's endpoint
            # half-space would exclude even a stopped vehicle and make the QP
            # mathematically infeasible.  Use the current-to-endpoint chord as
            # a valid separating normal while retaining the finite-reference
            # braking invariant below.  A near-closed loop has no such linear
            # separator and is rejected fail-closed.
            terminal_chord_length_m = math.hypot(
                terminal_chord_x_m, terminal_chord_y_m
            )
            if terminal_chord_length_m <= (
                self._config.solution_constraint_tolerance
            ):
                raise _MpcFailure(
                    "terminal endpoint cannot define a forward stop plane"
                )
            terminal_tangent_x = (
                terminal_chord_x_m / terminal_chord_length_m
            )
            terminal_tangent_y = (
                terminal_chord_y_m / terminal_chord_length_m
            )
        brake_deceleration_mps2 = (
            self._vehicle.conservative_brake_deceleration_mps2
        )
        reaction_brake_product = (
            brake_deceleration_mps2 * self.sample_time_s
        )
        terminal_first_control_speed_limit_mps = max(
            0.0,
            math.sqrt(
                reaction_brake_product * reaction_brake_product
                + 2.0 * brake_deceleration_mps2 * remaining_m
            )
            - reaction_brake_product,
        )

        # Parameterize the open reference by travel time.  A segment uses the
        # trapezoidal mean of its endpoint speeds; unlike an explicit
        # ``s += v(s) * T`` march, this can leave a valid zero-speed first
        # sample when the forward speed profile accelerates immediately after
        # it.  A zero/zero segment has infinite traversal time and therefore
        # holds a deliberate stop reference at its start.
        knot_stations_m = [start_station_m]
        knot_states = [_interpolate_reference(samples, start_station_m)]
        for sample in samples:
            if sample.s_m <= start_station_m + _GEOMETRY_EPSILON_M:
                continue
            knot_stations_m.append(sample.s_m)
            knot_states.append(_interpolate_reference(samples, sample.s_m))
        knot_times_s = [0.0]
        for index in range(len(knot_states) - 1):
            if math.isinf(knot_times_s[-1]):
                knot_times_s.append(math.inf)
                continue
            mean_speed_mps = 0.5 * (
                knot_states[index].speed_mps
                + knot_states[index + 1].speed_mps
            )
            if mean_speed_mps <= _GEOMETRY_EPSILON_M:
                knot_times_s.append(math.inf)
                continue
            duration_s = (
                knot_stations_m[index + 1] - knot_stations_m[index]
            ) / mean_speed_mps
            next_time_s = knot_times_s[-1] + duration_s
            if not math.isfinite(next_time_s):
                raise _MpcFailure("reference time parameterization overflowed")
            knot_times_s.append(next_time_s)

        reference_states = []
        yaw_anchor_rad = state.yaw_rad
        for step in range(self.horizon_steps + 1):
            target_time_s = step * self.sample_time_s
            station_m = None
            terminal_hold = False
            for index in range(len(knot_times_s) - 1):
                end_time_s = knot_times_s[index + 1]
                if target_time_s <= end_time_s:
                    if math.isinf(end_time_s):
                        station_m = knot_stations_m[index]
                    else:
                        duration_s = end_time_s - knot_times_s[index]
                        fraction = (
                            target_time_s - knot_times_s[index]
                        ) / duration_s
                        station_m = knot_stations_m[index] + fraction * (
                            knot_stations_m[index + 1]
                            - knot_stations_m[index]
                        )
                    break
            if station_m is None:
                if math.isclose(
                    target_time_s,
                    knot_times_s[-1],
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                ):
                    station_m = knot_stations_m[-1]
                elif terminal_stop_is_safe:
                    # A finite mapless reference can end before the paper's
                    # fixed N=5 / 0.125 s time horizon.  Hold its terminal pose
                    # with a synthetic zero-speed target; never extrapolate
                    # unseen geometry.  The hold is authorized only when the
                    # current state can stop inside the measured remainder.
                    station_m = knot_stations_m[-1]
                    terminal_hold = True
                else:
                    raise _MpcFailure(
                        "reference is too short for a safe terminal stop"
                    )
            sample = _interpolate_reference(samples, station_m)
            unwrapped_yaw_rad = _unwrap_near(sample.yaw_rad, yaw_anchor_rad)
            sample = _ReferenceState(
                sample.x_m,
                sample.y_m,
                unwrapped_yaw_rad,
                sample.curvature_inv_m,
                0.0 if terminal_hold else sample.speed_mps,
            )
            reference_states.append(sample)
            yaw_anchor_rad = unwrapped_yaw_rad

        controls = []
        for step, sample in enumerate(reference_states[:-1]):
            steering_rad = math.atan(
                self._vehicle.wheelbase_m * sample.curvature_inv_m
            )
            if not math.isfinite(steering_rad):
                raise _MpcFailure("reference steering is non-finite")
            if (
                steering_rad < self._minimum_steering_rad - 1.0e-9
                or steering_rad > self._maximum_steering_rad + 1.0e-9
            ):
                raise _MpcFailure("reference curvature exceeds steering bound")
            _require_safe_lateral_acceleration(
                "reference horizon control {}".format(step),
                sample.speed_mps,
                steering_rad,
                self._vehicle,
            )
            controls.append((sample.speed_mps, steering_rad))
        return _ReferenceHorizon(
            states=tuple(reference_states),
            controls=tuple(controls),
            weights=select_section_weights(len(samples)),
            # Every mapless trajectory ends at finite, currently observed
            # geometry.  Preserve the ability to stop before that endpoint on
            # every control frame, even when the low reference speed means the
            # N=5 time parameterization has not yet entered synthetic hold.
            terminal_stop=True,
            terminal_endpoint_x_m=terminal_end.x_m,
            terminal_endpoint_y_m=terminal_end.y_m,
            terminal_tangent_x=terminal_tangent_x,
            terminal_tangent_y=terminal_tangent_y,
            terminal_remaining_m=remaining_m,
            terminal_first_control_speed_limit_mps=(
                terminal_first_control_speed_limit_mps
            ),
        )

    def _build_qp(
        self, state: TrackingState, reference: _ReferenceHorizon
    ) -> _QpData:
        horizon = self.horizon_steps
        state_count = 3 * (horizon + 1)
        control_offset = state_count
        variable_count = state_count + 2 * horizon
        constraint_count = (
            3
            + 3 * horizon
            + state_count
            + horizon
            + 2 * horizon
            + horizon
            + horizon
        )

        def state_index(step: int, component: int) -> int:
            return 3 * step + component

        def control_index(step: int, component: int) -> int:
            return control_offset + 2 * step + component

        hessian = np.zeros((variable_count, variable_count), dtype=float)
        gradient = np.zeros(variable_count, dtype=float)
        q_diagonal = reference.weights.q_diagonal
        r_diagonal = reference.weights.r_diagonal
        for step, target in enumerate(reference.states):
            target_values = (target.x_m, target.y_m, target.yaw_rad)
            for component, weight in enumerate(q_diagonal):
                index = state_index(step, component)
                hessian[index, index] = 2.0 * weight
                gradient[index] = -2.0 * weight * target_values[component]
        for step, target_control in enumerate(reference.controls):
            for component, weight in enumerate(r_diagonal):
                index = control_index(step, component)
                hessian[index, index] = 2.0 * weight
                gradient[index] = (
                    -2.0 * weight * target_control[component]
                )

        constraint = np.zeros(
            (constraint_count, variable_count), dtype=float
        )
        lower = np.zeros(constraint_count, dtype=float)
        upper = np.zeros(constraint_count, dtype=float)
        row = 0
        initial_values = (state.x_m, state.y_m, state.yaw_rad)
        for component, value in enumerate(initial_values):
            constraint[row, state_index(0, component)] = 1.0
            lower[row] = value
            upper[row] = value
            row += 1

        sample_time_s = self.sample_time_s
        wheelbase_m = self._vehicle.wheelbase_m
        for step, (target, target_control) in enumerate(
            zip(reference.states, reference.controls)
        ):
            speed_mps, steering_rad = target_control
            cosine_yaw = math.cos(target.yaw_rad)
            sine_yaw = math.sin(target.yaw_rad)
            tangent_steering = math.tan(steering_rad)
            cosine_steering = math.cos(steering_rad)
            a_matrix = np.asarray(
                (
                    (
                        1.0,
                        0.0,
                        -sample_time_s * speed_mps * sine_yaw,
                    ),
                    (
                        0.0,
                        1.0,
                        sample_time_s * speed_mps * cosine_yaw,
                    ),
                    (0.0, 0.0, 1.0),
                ),
                dtype=float,
            )
            b_matrix = np.asarray(
                (
                    (sample_time_s * cosine_yaw, 0.0),
                    (sample_time_s * sine_yaw, 0.0),
                    (
                        sample_time_s * tangent_steering / wheelbase_m,
                        sample_time_s
                        * speed_mps
                        / (wheelbase_m * cosine_steering**2),
                    ),
                ),
                dtype=float,
            )
            target_state = np.asarray(
                (target.x_m, target.y_m, target.yaw_rad), dtype=float
            )
            nonlinear_next = target_state + sample_time_s * np.asarray(
                (
                    speed_mps * cosine_yaw,
                    speed_mps * sine_yaw,
                    speed_mps * tangent_steering / wheelbase_m,
                ),
                dtype=float,
            )
            affine = (
                nonlinear_next
                - a_matrix.dot(target_state)
                - b_matrix.dot(np.asarray(target_control, dtype=float))
            )
            for component in range(3):
                constraint[
                    row, state_index(step + 1, component)
                ] = 1.0
                for source_component in range(3):
                    constraint[
                        row, state_index(step, source_component)
                    ] = -a_matrix[component, source_component]
                for control_component in range(2):
                    constraint[
                        row, control_index(step, control_component)
                    ] = -b_matrix[component, control_component]
                lower[row] = affine[component]
                upper[row] = affine[component]
                row += 1

        all_x = [state.x_m] + [item.x_m for item in reference.states]
        all_y = [state.y_m] + [item.y_m for item in reference.states]
        all_yaw = [state.yaw_rad] + [
            item.yaw_rad for item in reference.states
        ]
        state_bounds = (
            (
                min(all_x) - self._config.state_position_margin_m,
                max(all_x) + self._config.state_position_margin_m,
            ),
            (
                min(all_y) - self._config.state_position_margin_m,
                max(all_y) + self._config.state_position_margin_m,
            ),
            (
                min(all_yaw) - self._config.state_heading_margin_rad,
                max(all_yaw) + self._config.state_heading_margin_rad,
            ),
        )
        for step in range(horizon + 1):
            for component, bounds in enumerate(state_bounds):
                constraint[row, state_index(step, component)] = 1.0
                lower[row], upper[row] = bounds
                row += 1

        if reference.terminal_stop:
            terminal_projection_m = (
                reference.terminal_tangent_x
                * reference.terminal_endpoint_x_m
                + reference.terminal_tangent_y
                * reference.terminal_endpoint_y_m
            )
            projected_positions_m = tuple(
                reference.terminal_tangent_x * x_m
                + reference.terminal_tangent_y * y_m
                for x_m, y_m in zip(all_x, all_y)
            )
            terminal_lower_m = min(projected_positions_m) - (
                self._config.state_position_margin_m
            )
            terminal_upper_m = terminal_projection_m - (
                self._config.solution_constraint_tolerance
            )
        for step in range(1, horizon + 1):
            if reference.terminal_stop:
                constraint[row, state_index(step, 0)] = (
                    reference.terminal_tangent_x
                )
                constraint[row, state_index(step, 1)] = (
                    reference.terminal_tangent_y
                )
                lower[row] = terminal_lower_m
                upper[row] = terminal_upper_m
            else:
                # Preserve one fixed OSQP matrix shape and sparsity pattern
                # across normal and terminal references.  This row is a
                # redundant copy of the x state bound when no terminal
                # half-space is active.
                constraint[row, state_index(step, 0)] = 1.0
                lower[row], upper[row] = state_bounds[0]
            row += 1

        for step in range(horizon):
            speed_upper_mps = self._maximum_speed_mps
            if reference.terminal_stop and step == 0:
                speed_upper_mps = min(
                    speed_upper_mps,
                    reference.terminal_first_control_speed_limit_mps,
                )
            control_bounds = (
                (0.0, speed_upper_mps),
                (self._minimum_steering_rad, self._maximum_steering_rad),
            )
            for component, bounds in enumerate(control_bounds):
                constraint[row, control_index(step, component)] = 1.0
                lower[row], upper[row] = bounds
                row += 1

        acceleration_step_mps = (
            self._vehicle.maximum_acceleration_mps2 * self.sample_time_s
        )
        braking_step_mps = (
            self._vehicle.conservative_brake_deceleration_mps2
            * self.sample_time_s
        )
        for step in range(horizon):
            constraint[row, control_index(step, 0)] = 1.0
            if step == 0:
                lower[row] = state.speed_mps - braking_step_mps
                upper[row] = state.speed_mps + acceleration_step_mps
            else:
                constraint[row, control_index(step - 1, 0)] = -1.0
                lower[row] = -braking_step_mps
                upper[row] = acceleration_step_mps
            row += 1

        steering_step_rad = (
            self._vehicle.maximum_rate_radps * self.sample_time_s
        )
        for step in range(horizon):
            constraint[row, control_index(step, 1)] = 1.0
            if step == 0:
                lower[row] = state.steering_rad - steering_step_rad
                upper[row] = state.steering_rad + steering_step_rad
            else:
                constraint[row, control_index(step - 1, 1)] = -1.0
                lower[row] = -steering_step_rad
                upper[row] = steering_step_rad
            row += 1
        if row != constraint_count:
            raise _MpcFailure("internal QP constraint count is invalid")
        arrays = (hessian, gradient, constraint, lower, upper)
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise _MpcFailure("MPC QP contains non-finite values")
        if np.any(lower > upper):
            raise _MpcFailure("MPC QP bounds are infeasible")
        return _QpData(
            p_matrix=_explicit_upper_csc(hessian),
            gradient=gradient,
            a_matrix=_explicit_dense_csc(constraint),
            lower=lower,
            upper=upper,
        )

    def _setup_or_update(self, qp: _QpData) -> bool:
        bound_arguments = {"l": qp.lower, "u": qp.upper}
        if self._solver is not None:
            self._solver.update(
                Px=qp.p_matrix.data,
                q=qp.gradient,
                Ax=qp.a_matrix.data,
                **bound_arguments
            )
            if self._last_solution is not None:
                self._solver.warm_start(x=self._last_solution)
            return True

        solver = osqp.OSQP()
        solver.setup(
            P=qp.p_matrix,
            q=qp.gradient,
            A=qp.a_matrix,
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
        self._solver = solver
        self._workspace_generation += 1
        self._workspace_setup_count += 1
        self._last_solution = None
        return False

    def _discard_workspace(self) -> None:
        """Prevent any failed OSQP iterate from reaching a later frame."""

        self._solver = None
        self._last_solution = None

    def _failure(
        self,
        reason: str,
        status: str,
        solve_time_s: float = 0.0,
        deadline_miss: bool = False,
        workspace_reused: bool = False,
        section: str = "unknown",
    ) -> MpcResult:
        # A failed frame must never carry either an explicit warm start or an
        # OSQP-internal iterate into the next frame.  Centralizing the reset
        # here also covers validation and pre-solve deadline failures that did
        # not otherwise need to touch the existing workspace.
        self._discard_workspace()
        return MpcResult(
            success=False,
            command=None,
            status=status,
            failure_reason=reason,
            solve_time_s=solve_time_s,
            deadline_miss=deadline_miss,
            workspace_reused=workspace_reused,
            section=section,
            prediction=(),
        )

    def track(
        self, state: object, reference: object, now_s: float
    ) -> MpcResult:
        """Return only a timely, finite, fully constrained first control.

        ``solve_time_s`` covers reference validation/resampling, QP assembly,
        persistent-workspace setup/update, and solve.  The same end-to-end
        interval drives ``deadline_miss``; KKT update time is never hidden.
        """

        pipeline_started_s = time.perf_counter()
        try:
            now_s = _require_nonnegative("tracking time", now_s)
            tracking_state = _as_tracking_state(state)
            if tracking_state.speed_mps > self._maximum_speed_mps + 1.0e-9:
                raise _MpcFailure("vehicle speed exceeds MPC input bound")
            if (
                tracking_state.steering_rad
                < self._minimum_steering_rad - 1.0e-9
                or tracking_state.steering_rad
                > self._maximum_steering_rad + 1.0e-9
            ):
                raise _MpcFailure("vehicle steering exceeds MPC input bound")
            _require_safe_lateral_acceleration(
                "current state",
                tracking_state.speed_mps,
                tracking_state.steering_rad,
                self._vehicle,
            )
            trajectory, freshness_stamp_s = _trajectory_and_freshness(
                reference
            )
            reference_horizon = self._reference_horizon(
                tracking_state,
                trajectory,
                freshness_stamp_s,
                now_s,
            )
            qp = self._build_qp(tracking_state, reference_horizon)
        except (AttributeError, TypeError, ValueError, _MpcFailure) as error:
            pipeline_time_s = max(
                0.0, time.perf_counter() - pipeline_started_s
            )
            return self._failure(
                str(error),
                "validation_error",
                solve_time_s=pipeline_time_s,
                deadline_miss=(
                    pipeline_time_s > self._config.solver_deadline_s
                ),
            )

        pipeline_time_s = max(
            0.0, time.perf_counter() - pipeline_started_s
        )
        if pipeline_time_s > self._config.solver_deadline_s:
            return self._failure(
                "MPC pipeline deadline missed during QP construction",
                "deadline_miss",
                pipeline_time_s,
                True,
                section=reference_horizon.weights.section,
            )

        workspace_reused = self._solver is not None
        try:
            workspace_reused = self._setup_or_update(qp)
        except Exception as error:
            self._discard_workspace()
            pipeline_time_s = max(
                0.0, time.perf_counter() - pipeline_started_s
            )
            return self._failure(
                "OSQP workspace preparation failed: {}".format(error),
                "workspace_error",
                solve_time_s=pipeline_time_s,
                deadline_miss=(
                    pipeline_time_s > self._config.solver_deadline_s
                ),
                workspace_reused=workspace_reused,
                section=reference_horizon.weights.section,
            )

        pipeline_time_s = max(
            0.0, time.perf_counter() - pipeline_started_s
        )
        if pipeline_time_s > self._config.solver_deadline_s:
            self._discard_workspace()
            return self._failure(
                "MPC pipeline deadline missed during workspace update",
                "deadline_miss",
                pipeline_time_s,
                True,
                workspace_reused,
                reference_horizon.weights.section,
            )
        try:
            solver_result = self._solver.solve()
        except Exception as error:
            pipeline_time_s = max(
                0.0, time.perf_counter() - pipeline_started_s
            )
            self._discard_workspace()
            return self._failure(
                "OSQP solve failed: {}".format(error),
                "solver_error",
                solve_time_s=pipeline_time_s,
                deadline_miss=(
                    pipeline_time_s > self._config.solver_deadline_s
                ),
                workspace_reused=workspace_reused,
                section=reference_horizon.weights.section,
            )
        solve_time_s = max(0.0, time.perf_counter() - pipeline_started_s)
        deadline_miss = solve_time_s > self._config.solver_deadline_s
        try:
            status = str(solver_result.info.status).strip().lower()
        except Exception:
            status = "missing"
        if deadline_miss:
            self._discard_workspace()
            return self._failure(
                "MPC solver deadline missed",
                status,
                solve_time_s,
                True,
                workspace_reused,
                reference_horizon.weights.section,
            )
        if status not in _ACCEPTED_STATUSES:
            self._discard_workspace()
            return self._failure(
                "unaccepted solver status: {}".format(status),
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )

        try:
            solution = np.asarray(solver_result.x, dtype=float).reshape(-1)
        except Exception:
            self._discard_workspace()
            return self._failure(
                "solver solution is malformed",
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        expected_size = 3 * (self.horizon_steps + 1) + 2 * self.horizon_steps
        if solution.shape != (expected_size,):
            self._discard_workspace()
            return self._failure(
                "solver solution size is invalid",
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        if not np.all(np.isfinite(solution)):
            self._discard_workspace()
            return self._failure(
                "solver solution must be finite",
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        activity = qp.a_matrix.dot(solution)
        tolerance = self._config.solution_constraint_tolerance
        if np.any(activity < qp.lower - tolerance) or np.any(
            activity > qp.upper + tolerance
        ):
            self._discard_workspace()
            return self._failure(
                "solver solution violates a finite constraint",
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )

        control_offset = 3 * (self.horizon_steps + 1)
        try:
            for step in range(self.horizon_steps):
                _require_safe_lateral_acceleration(
                    "optimized control {}".format(step),
                    float(solution[control_offset + 2 * step]),
                    float(solution[control_offset + 2 * step + 1]),
                    self._vehicle,
                )
        except _MpcFailure as error:
            self._discard_workspace()
            return self._failure(
                str(error),
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        speed_mps = float(solution[control_offset])
        steering_rad = float(solution[control_offset + 1])
        speed_mps = min(self._maximum_speed_mps, max(0.0, speed_mps))
        acceleration_step_mps = (
            self._vehicle.maximum_acceleration_mps2 * self.sample_time_s
        )
        braking_step_mps = (
            self._vehicle.conservative_brake_deceleration_mps2
            * self.sample_time_s
        )
        speed_mps = min(
            tracking_state.speed_mps + acceleration_step_mps,
            max(tracking_state.speed_mps - braking_step_mps, speed_mps),
        )
        if reference_horizon.terminal_stop:
            speed_mps = min(
                speed_mps,
                reference_horizon.terminal_first_control_speed_limit_mps,
            )
        steering_rad = min(
            self._maximum_steering_rad,
            max(self._minimum_steering_rad, steering_rad),
        )
        steering_step_rad = (
            self._vehicle.maximum_rate_radps * self.sample_time_s
        )
        steering_rad = min(
            tracking_state.steering_rad + steering_step_rad,
            max(
                tracking_state.steering_rad - steering_step_rad,
                steering_rad,
            ),
        )
        if abs(steering_rad - tracking_state.steering_rad) > (
            steering_step_rad + tolerance
        ):
            self._discard_workspace()
            return self._failure(
                "first control violates steering-rate bound",
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        if (
            speed_mps - tracking_state.speed_mps
            > acceleration_step_mps + tolerance
            or tracking_state.speed_mps - speed_mps
            > braking_step_mps + tolerance
        ):
            self._discard_workspace()
            return self._failure(
                "first control violates longitudinal-rate bound",
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        if reference_horizon.terminal_stop:
            required_stop_arc_m = (
                speed_mps * self.sample_time_s
                + speed_mps
                * speed_mps
                / (
                    2.0
                    * self._vehicle.conservative_brake_deceleration_mps2
                )
            )
            if required_stop_arc_m > (
                reference_horizon.terminal_remaining_m
                + _GEOMETRY_EPSILON_M
            ):
                self._discard_workspace()
                return self._failure(
                    "first control violates terminal-stop viability invariant",
                    status,
                    solve_time_s,
                    False,
                    workspace_reused,
                    reference_horizon.weights.section,
                )
        try:
            _require_safe_lateral_acceleration(
                "first control",
                speed_mps,
                steering_rad,
                self._vehicle,
            )
        except _MpcFailure as error:
            self._discard_workspace()
            return self._failure(
                str(error),
                status,
                solve_time_s,
                False,
                workspace_reused,
                reference_horizon.weights.section,
            )
        prediction = tuple(
            MpcPredictionState(
                float(solution[3 * step]),
                float(solution[3 * step + 1]),
                float(solution[3 * step + 2]),
            )
            for step in range(self.horizon_steps + 1)
        )
        if reference_horizon.terminal_stop:
            terminal_projection_m = (
                reference_horizon.terminal_tangent_x
                * reference_horizon.terminal_endpoint_x_m
                + reference_horizon.terminal_tangent_y
                * reference_horizon.terminal_endpoint_y_m
            )
            if any(
                reference_horizon.terminal_tangent_x * predicted.x_m
                + reference_horizon.terminal_tangent_y * predicted.y_m
                > terminal_projection_m + _GEOMETRY_EPSILON_M
                for predicted in prediction[1:]
            ):
                self._discard_workspace()
                return self._failure(
                    "prediction crosses explicit terminal-stop endpoint",
                    status,
                    solve_time_s,
                    False,
                    workspace_reused,
                    reference_horizon.weights.section,
                )
        self._last_solution = solution.copy()
        return MpcResult(
            success=True,
            command=MpcCommand(speed_mps, steering_rad),
            status=status,
            failure_reason="",
            solve_time_s=solve_time_s,
            deadline_miss=False,
            workspace_reused=workspace_reused,
            section=reference_horizon.weights.section,
            prediction=prediction,
        )


__all__ = (
    "MpcCommand",
    "MpcConfig",
    "MpcPredictionState",
    "MpcResult",
    "PaperLtvTracker",
    "REQUIRED_OSQP_VERSION",
    "TRACKER_BACKEND_IDENTITY",
    "TrackerWeights",
    "TrackingState",
    "ValidatedTrackingReference",
    "select_section_weights",
)
