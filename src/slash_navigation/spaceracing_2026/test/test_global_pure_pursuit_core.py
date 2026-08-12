"""Pure-function tests for the map-aware Pure Pursuit upper bound."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.global_pure_pursuit_core import (  # noqa: E402
    GlobalPurePursuitConfig,
    METHOD_ID,
    centerline_in_reset_odom_frame,
    evaluate_global_pure_pursuit,
)


def fixed_config(**overrides):
    values = {
        "lookahead_base_m": 1.0,
        "lookahead_speed_gain_s": 0.0,
        "minimum_lookahead_m": 1.0,
        "maximum_lookahead_m": 1.0,
    }
    values.update(overrides)
    return GlobalPurePursuitConfig(**values)


def test_method_identity_and_frozen_defaults_are_explicit():
    assert METHOD_ID == "global_centerline_pure_pursuit"
    assert GlobalPurePursuitConfig() == GlobalPurePursuitConfig(
        wheelbase_m=0.25,
        lookahead_base_m=0.75,
        lookahead_speed_gain_s=0.20,
        minimum_lookahead_m=0.70,
        maximum_lookahead_m=1.45,
        minimum_speed_mps=1.20,
        maximum_speed_mps=3.00,
        maximum_lateral_acceleration_mps2=2.20,
        maximum_steering_rad=0.4189,
    )


def test_reset_transform_matches_bridge_origin_convention():
    global_path = ((10.0, 10.0), (11.0, 10.0), (11.0, 11.0), (10.0, 11.0))

    transformed = np.asarray(
        centerline_in_reset_odom_frame(global_path, start_index=1)
    )

    assert transformed[1] == pytest.approx((0.0, 0.0))
    assert transformed[2] == pytest.approx((1.0, 0.0))
    assert transformed[0] == pytest.approx((0.0, 1.0))


def test_straight_centerline_produces_zero_steering_and_maximum_speed():
    path = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))

    command = evaluate_global_pure_pursuit(
        path, 0.0, 0.0, 0.0, 0.0, fixed_config()
    )

    assert command.target_x_vehicle_m == pytest.approx(1.0)
    assert command.target_y_vehicle_m == pytest.approx(0.0)
    assert command.steering_rad == pytest.approx(0.0)
    assert command.speed_mps == 3.0


def test_left_corner_has_positive_steering_and_curvature_speed_reduction():
    path = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

    command = evaluate_global_pure_pursuit(
        path,
        0.8,
        0.0,
        0.0,
        2.0,
        fixed_config(
            lookahead_base_m=0.6,
            minimum_lookahead_m=0.6,
            maximum_lookahead_m=0.6,
        ),
    )

    assert command.target_x_vehicle_m == pytest.approx(0.2)
    assert command.target_y_vehicle_m == pytest.approx(0.4)
    assert 0.0 < command.steering_rad <= 0.4189
    assert 1.2 <= command.speed_mps < 3.0


def test_station_and_target_wrap_around_closed_seam():
    path = ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))

    command = evaluate_global_pure_pursuit(
        path, 0.0, 0.3, -math.pi / 2.0, 1.0, fixed_config()
    )

    assert command.projected_station_m == pytest.approx(7.7)
    assert command.target_x_vehicle_m > 0.0
    assert command.target_y_vehicle_m > 0.0


@pytest.mark.parametrize(
    "path",
    (
        (),
        ((0.0, 0.0), (1.0, 0.0)),
        ((0.0, 0.0), (1.0, 0.0), (1.0, 0.0)),
        ((0.0, 0.0), (1.0, math.nan), (1.0, 1.0)),
    ),
)
def test_invalid_centerlines_fail_closed(path):
    with pytest.raises(ValueError):
        evaluate_global_pure_pursuit(path, 0.0, 0.0, 0.0, 0.0)


def test_configuration_rejects_reversed_or_nonfinite_limits():
    with pytest.raises(ValueError, match="lookahead limits"):
        GlobalPurePursuitConfig(
            minimum_lookahead_m=2.0,
            maximum_lookahead_m=1.0,
        )
    with pytest.raises(ValueError, match="maximum_speed_mps"):
        GlobalPurePursuitConfig(maximum_speed_mps=math.nan)
