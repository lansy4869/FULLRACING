import math
from dataclasses import dataclass
from numbers import Integral
from typing import Optional, Tuple


def _require_finite(description, values):
    # Runtime scan geometry constructs thousands of already-normalized Python
    # floats per admitted frame.  Asking the ``numbers.Integral`` ABC about
    # every float is semantically redundant and measurably consumes the
    # 125 ms control budget.  Keep the former arbitrary-size integer behavior
    # while making the built-in float/int path direct.
    for value in values:
        value_type = type(value)
        if value_type is int or value_type is bool:
            continue
        try:
            if math.isfinite(value):
                continue
        except OverflowError:
            # ``math.isfinite`` converts to float.  A custom Integral can be
            # finite even when that conversion overflows, matching the old
            # Integral-first contract.
            if isinstance(value, Integral):
                continue
        except (TypeError, ValueError):
            pass
        raise ValueError("{} must be finite".format(description))


def _require_integral(description, values):
    if not all(
        isinstance(value, Integral) and not isinstance(value, bool)
        for value in values
    ):
        raise ValueError("{} must be integers".format(description))


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float

    def __post_init__(self):
        _require_finite("point values", (self.x, self.y))


@dataclass(frozen=True)
class PoseDelta2D:
    dx_m: float
    dy_m: float
    dyaw_rad: float
    dt_s: float
    accumulated_distance_m: float

    def __post_init__(self):
        _require_finite(
            "pose delta values",
            (
                self.dx_m,
                self.dy_m,
                self.dyaw_rad,
                self.dt_s,
                self.accumulated_distance_m,
            ),
        )
        if self.dt_s < 0.0 or self.accumulated_distance_m < 0.0:
            raise ValueError("pose delta duration and distance must be non-negative")


@dataclass(frozen=True)
class BoundarySample:
    s_m: float
    point: Point2D
    source: str
    age_s: float
    odom_distance_m: float
    support_count: int
    confidence: float

    def __post_init__(self):
        _require_finite(
            "boundary values",
            (
                self.s_m,
                self.point.x,
                self.point.y,
                self.age_s,
                self.odom_distance_m,
                self.support_count,
                self.confidence,
            ),
        )
        _require_integral("boundary support count", (self.support_count,))
        if self.age_s < 0.0 or self.odom_distance_m < 0.0 or self.support_count < 0:
            raise ValueError("boundary metadata must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")


@dataclass(frozen=True)
class TemporalCorridor:
    left: Tuple[BoundarySample, ...]
    right: Tuple[BoundarySample, ...]
    trusted_horizon_m: float
    minimum_confidence: float
    current_observation: str
    continuous: bool
    odom_degraded: bool
    history_segment_count: int
    left_directly_observed: bool
    right_directly_observed: bool

    def __post_init__(self):
        object.__setattr__(self, "left", tuple(self.left))
        object.__setattr__(self, "right", tuple(self.right))
        _require_finite(
            "corridor values",
            (
                self.trusted_horizon_m,
                self.minimum_confidence,
                self.history_segment_count,
            ),
        )
        _require_integral(
            "corridor history segment count", (self.history_segment_count,)
        )
        if self.trusted_horizon_m < 0.0:
            raise ValueError("trusted horizon must be non-negative")
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("minimum confidence must be in [0, 1]")
        if self.history_segment_count < 0:
            raise ValueError("history segment count must be non-negative")
        if len(self.left) != len(self.right):
            raise ValueError("corridor requires paired stations")

        paired_stations = tuple(
            (left_sample.s_m, right_sample.s_m)
            for left_sample, right_sample in zip(self.left, self.right)
        )
        if any(left_s != right_s for left_s, right_s in paired_stations):
            raise ValueError("corridor requires paired stations with matching values")

        stations = tuple(left_s for left_s, _ in paired_stations)
        if any(current <= previous for previous, current in zip(stations, stations[1:])):
            raise ValueError("corridor stations must be strictly increasing")


@dataclass(frozen=True)
class TrajectorySample:
    s_m: float
    x_m: float
    y_m: float
    yaw_rad: float
    curvature_inv_m: float
    speed_mps: float

    def __post_init__(self):
        _require_finite(
            "trajectory values",
            (
                self.s_m,
                self.x_m,
                self.y_m,
                self.yaw_rad,
                self.curvature_inv_m,
                self.speed_mps,
            ),
        )
        if self.speed_mps < 0.0:
            raise ValueError("trajectory speed must be non-negative")


@dataclass(frozen=True)
class Trajectory:
    samples: Tuple[TrajectorySample, ...]
    minimum_clearance_m: float
    cost: float
    reference_stamp_s: float
    frame_id: str

    def __post_init__(self):
        object.__setattr__(self, "samples", tuple(self.samples))
        _require_finite(
            "trajectory aggregate values",
            (self.minimum_clearance_m, self.cost, self.reference_stamp_s),
        )
        if (
            self.minimum_clearance_m < 0.0
            or self.cost < 0.0
            or self.reference_stamp_s < 0.0
        ):
            raise ValueError("trajectory aggregate values must be non-negative")
        if not self.frame_id.strip():
            raise ValueError("trajectory frame must be non-empty")


@dataclass(frozen=True)
class VehicleState:
    speed_mps: float
    steering_rad: float
    yaw_rate_radps: float

    def __post_init__(self):
        _require_finite(
            "vehicle state values",
            (self.speed_mps, self.steering_rad, self.yaw_rate_radps),
        )
        if self.speed_mps < 0.0:
            raise ValueError("vehicle speed must be non-negative")


@dataclass(frozen=True)
class PlannerResult:
    trajectory: Optional[Trajectory]
    mode: str
    failure_reason: str
    candidate_total: int
    candidate_feasible: int
    highest_completed_tier: int

    def __post_init__(self):
        _require_finite(
            "planner counts and tier",
            (
                self.candidate_total,
                self.candidate_feasible,
                self.highest_completed_tier,
            ),
        )
        _require_integral(
            "planner counts and tier",
            (
                self.candidate_total,
                self.candidate_feasible,
                self.highest_completed_tier,
            ),
        )
        if (
            self.candidate_total < 0
            or self.candidate_feasible < 0
            or self.highest_completed_tier < 0
        ):
            raise ValueError("planner counts and tier must be non-negative")
        if self.candidate_feasible > self.candidate_total:
            raise ValueError("candidate_feasible cannot exceed candidate_total")
