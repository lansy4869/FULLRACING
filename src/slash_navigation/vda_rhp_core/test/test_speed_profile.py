import math
from dataclasses import dataclass, replace

import pytest

from vda_rhp_core.models import Point2D, Trajectory
from vda_rhp_core.speed_profile import (
    SpeedProfileLimits,
    forward_backward_speed_profile,
)


def _limits(**overrides):
    limits = SpeedProfileLimits(
        maximum_speed_mps=10.0,
        maximum_acceleration_mps2=2.0,
        conservative_brake_deceleration_mps2=3.0,
        maximum_lateral_acceleration_mps2=4.0,
    )
    return replace(limits, **overrides)


def _straight(count=5, spacing_m=1.0):
    return tuple(Point2D(index * spacing_m, 0.0) for index in range(count))


def _circle_arc(radius_m=2.0, count=7, step_rad=0.1):
    return tuple(
        Point2D(
            radius_m * math.sin(index * step_rad),
            radius_m * (1.0 - math.cos(index * step_rad)),
        )
        for index in range(count)
    )


def test_straight_open_polyline_produces_arc_length_yaw_and_zero_curvature():
    trajectory = forward_backward_speed_profile(
        _straight(),
        initial_speed_mps=10.0,
        limits=_limits(maximum_speed_mps=4.0),
        stamp_s=12.5,
        frame_id="base_link",
    )

    assert isinstance(trajectory, Trajectory)
    assert tuple(sample.s_m for sample in trajectory.samples) == pytest.approx(
        (0.0, 1.0, 2.0, 3.0, 4.0)
    )
    assert tuple(
        sample.yaw_rad for sample in trajectory.samples
    ) == pytest.approx((0.0,) * 5)
    assert tuple(
        sample.curvature_inv_m for sample in trajectory.samples
    ) == pytest.approx((0.0,) * 5, abs=1.0e-12)
    assert tuple(
        sample.speed_mps for sample in trajectory.samples
    ) == pytest.approx((4.0,) * 5)
    assert trajectory.reference_stamp_s == 12.5
    assert trajectory.frame_id == "base_link"
    assert trajectory.minimum_clearance_m == 0.0
    assert trajectory.cost == 0.0


def test_circle_arc_has_stable_curvature_and_lateral_limit():
    radius_m = 2.0
    lateral_acceleration_mps2 = 2.0
    trajectory = forward_backward_speed_profile(
        _circle_arc(radius_m=radius_m),
        initial_speed_mps=10.0,
        limits=_limits(
            maximum_lateral_acceleration_mps2=lateral_acceleration_mps2,
            maximum_acceleration_mps2=1000.0,
            conservative_brake_deceleration_mps2=1000.0,
        ),
    )

    expected_curvature_inv_m = 1.0 / radius_m
    expected_speed_mps = math.sqrt(
        lateral_acceleration_mps2 / expected_curvature_inv_m
    )
    assert tuple(
        sample.curvature_inv_m for sample in trajectory.samples
    ) == pytest.approx(
        (expected_curvature_inv_m,) * len(trajectory.samples),
        rel=1.0e-10,
        abs=1.0e-10,
    )
    assert tuple(
        sample.speed_mps for sample in trajectory.samples
    ) == pytest.approx(
        (expected_speed_mps,) * len(trajectory.samples), rel=1.0e-10
    )
    assert trajectory.samples[3].yaw_rad == pytest.approx(0.3, abs=1.0e-12)


def test_clockwise_circle_arc_preserves_negative_curvature_sign():
    points = tuple(Point2D(point.x, -point.y) for point in _circle_arc())
    trajectory = forward_backward_speed_profile(points, 10.0, _limits())

    assert all(sample.curvature_inv_m < 0.0 for sample in trajectory.samples)
    assert tuple(
        abs(sample.curvature_inv_m) for sample in trajectory.samples
    ) == pytest.approx((0.5,) * len(points), rel=1.0e-10)


def test_forward_pass_respects_initial_speed_and_longitudinal_acceleration():
    trajectory = forward_backward_speed_profile(
        _straight(count=6),
        initial_speed_mps=1.0,
        limits=_limits(
            maximum_acceleration_mps2=1.0,
            conservative_brake_deceleration_mps2=1000.0,
        ),
    )
    speeds = tuple(sample.speed_mps for sample in trajectory.samples)

    assert speeds == pytest.approx(
        tuple(math.sqrt(1.0 + 2.0 * i) for i in range(6))
    )
    assert speeds[0] <= 1.0
    for previous, current in zip(trajectory.samples, trajectory.samples[1:]):
        ds_m = current.s_m - previous.s_m
        assert current.speed_mps**2 <= (
            previous.speed_mps**2 + 2.0 * ds_m + 1.0e-12
        )


def test_backward_pass_respects_terminal_speed_and_braking_deceleration():
    trajectory = forward_backward_speed_profile(
        _straight(count=5),
        initial_speed_mps=10.0,
        limits=_limits(
            maximum_acceleration_mps2=1000.0,
            conservative_brake_deceleration_mps2=2.0,
        ),
        terminal_speed_mps=0.0,
    )
    speeds = tuple(sample.speed_mps for sample in trajectory.samples)

    assert speeds == pytest.approx(
        (4.0, math.sqrt(12.0), math.sqrt(8.0), 2.0, 0.0)
    )
    for current, following in zip(trajectory.samples, trajectory.samples[1:]):
        ds_m = following.s_m - current.s_m
        assert current.speed_mps**2 <= (
            following.speed_mps**2 + 4.0 * ds_m + 1.0e-12
        )


def test_open_endpoint_stays_nonzero_without_terminal_gate_or_loop_closure():
    points = (Point2D(0.0, 0.0), Point2D(1.0, 0.0), Point2D(2.0, 1.0))
    trajectory = forward_backward_speed_profile(
        points,
        initial_speed_mps=3.0,
        limits=_limits(
            maximum_speed_mps=3.0,
            maximum_acceleration_mps2=1000.0,
            conservative_brake_deceleration_mps2=1000.0,
            maximum_lateral_acceleration_mps2=1000.0,
        ),
    )

    assert trajectory.samples[-1].s_m == pytest.approx(1.0 + math.sqrt(2.0))
    assert trajectory.samples[-1].yaw_rad == pytest.approx(math.pi / 4.0)
    assert trajectory.samples[-1].speed_mps == pytest.approx(3.0)


@dataclass(frozen=True)
class _OptimizedReferenceStub:
    points: tuple
    minimum_clearance_m: float = 9.0
    cost: float = 8.0


def test_optimizer_points_do_not_supply_inferred_safety_evidence():
    reference = _OptimizedReferenceStub(_straight())

    defaulted = forward_backward_speed_profile(reference, 2.0, _limits())
    explicit = forward_backward_speed_profile(
        reference,
        2.0,
        _limits(),
        minimum_clearance_m=0.7,
        cost=1.5,
    )

    assert defaulted.minimum_clearance_m == 0.0
    assert defaulted.cost == 0.0
    assert explicit.minimum_clearance_m == 0.7
    assert explicit.cost == 1.5


@pytest.mark.parametrize(
    "points, error",
    (
        ((), "at least three"),
        ((_straight(count=1)), "at least three"),
        ((_straight(count=2)), "at least three"),
        (
            (Point2D(0.0, 0.0), Point2D(1.0, 0.0), Point2D(1.0, 0.0)),
            "duplicate",
        ),
        (
            (Point2D(0.0, 0.0), Point2D(1.0, 0.0), Point2D(0.0, 0.0)),
            "duplicate",
        ),
    ),
)
def test_short_or_duplicate_reference_fails_closed(points, error):
    with pytest.raises(ValueError, match=error):
        forward_backward_speed_profile(points, 1.0, _limits())


def test_nonfinite_point_fails_closed_even_if_model_validation_was_bypassed():
    invalid = object.__new__(Point2D)
    object.__setattr__(invalid, "x", math.nan)
    object.__setattr__(invalid, "y", 0.0)

    with pytest.raises(ValueError, match="finite"):
        forward_backward_speed_profile(
            (Point2D(0.0, 0.0), Point2D(1.0, 0.0), invalid),
            1.0,
            _limits(),
        )


@pytest.mark.parametrize(
    "field_name, value",
    (
        ("maximum_speed_mps", 0.0),
        ("maximum_speed_mps", math.nan),
        ("maximum_acceleration_mps2", -1.0),
        ("conservative_brake_deceleration_mps2", math.inf),
        ("maximum_lateral_acceleration_mps2", True),
        ("curvature_epsilon_inv_m", 0.0),
    ),
)
def test_limits_reject_invalid_values(field_name, value):
    with pytest.raises(ValueError):
        replace(_limits(), **{field_name: value})


@pytest.mark.parametrize(
    "overrides, error",
    (
        ({"initial_speed_mps": -0.1}, "initial speed"),
        ({"initial_speed_mps": math.nan}, "initial speed"),
        ({"terminal_speed_mps": -0.1}, "terminal speed"),
        ({"terminal_speed_mps": math.inf}, "terminal speed"),
        ({"stamp_s": -1.0}, "stamp"),
        ({"minimum_clearance_m": math.nan}, "clearance"),
        ({"cost": -1.0}, "cost"),
        ({"frame_id": "   "}, "frame"),
    ),
)
def test_invalid_gates_or_trajectory_metadata_fail_closed(overrides, error):
    arguments = {
        "reference": _straight(),
        "initial_speed_mps": 1.0,
        "limits": _limits(),
    }
    arguments.update(overrides)

    with pytest.raises(ValueError, match=error):
        forward_backward_speed_profile(**arguments)
