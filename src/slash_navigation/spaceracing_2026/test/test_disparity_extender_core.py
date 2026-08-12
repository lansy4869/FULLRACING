"""Behavior tests for the independent Disparity Extender core."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.disparity_extender_core import (  # noqa: E402
    ALGORITHM_URL,
    DisparityExtenderConfig,
    METHOD_ID,
    evaluate_disparity_extender,
)


def scan(value=10.0):
    return np.full(1080, value, dtype=np.float64)


def test_identity_source_and_frozen_defaults_are_explicit():
    assert METHOD_ID == "disparity_extender_functional"
    assert ALGORITHM_URL.startswith("https://www.nathanotterness.com/2019/04/")
    assert DisparityExtenderConfig() == DisparityExtenderConfig(
        expected_beam_count=1080,
        expected_field_of_view_rad=4.7,
        field_of_view_tolerance_rad=1.0e-3,
        forward_half_angle_rad=math.pi / 2.0,
        disparity_threshold_m=0.20,
        vehicle_half_width_m=0.145,
        safety_margin_m=0.10,
        maximum_lidar_distance_m=10.0,
        rear_side_safe_distance_m=0.50,
        stop_distance_m=0.45,
        full_speed_distance_m=3.00,
        minimum_progress_speed_mps=1.20,
        maximum_speed_mps=3.00,
        maximum_lateral_acceleration_mps2=2.20,
        wheelbase_m=0.25,
        maximum_steering_rad=0.4189,
    )


@pytest.mark.parametrize(
    "ranges,fov,reason",
    (
        ([], 4.7, "empty_or_nondimensional_scan"),
        ([1.0] * 1079, 4.7, "beam_count_mismatch"),
        ([1.0] * 1080, math.nan, "nonfinite_field_of_view"),
        ([1.0] * 1080, 4.6, "field_of_view_mismatch"),
        (None, 4.7, "empty_or_nondimensional_scan"),
    ),
)
def test_malformed_scan_contract_fails_to_finite_zero(ranges, fov, reason):
    result = evaluate_disparity_extender(ranges, fov)
    assert result.valid is False
    assert result.reason == reason
    assert (result.steering_angle_rad, result.speed_mps) == (0.0, 0.0)


def test_nonfinite_beam_fails_closed_without_imputation():
    ranges = scan()
    ranges[500] = math.inf
    result = evaluate_disparity_extender(ranges, 4.7)
    assert result.valid is False
    assert result.reason == "nonfinite_scan"


def test_uniform_open_scan_uses_center_tie_break_and_full_speed():
    result = evaluate_disparity_extender(scan(), 4.7)
    assert result.valid is True
    assert result.reason == "farthest_extended_ray"
    assert result.target_index in (539, 540)
    assert abs(result.steering_angle_rad) < 0.003
    assert result.speed_mps == 3.0
    assert result.disparity_count == 0


def test_near_left_disparity_extends_into_far_right_region():
    ranges = scan(5.0)
    ranges[:540] = 1.0

    result = evaluate_disparity_extender(ranges, 4.7)

    assert result.valid is True
    assert result.disparity_count == 1
    assert result.target_index > 540
    assert result.steering_angle_rad > 0.0


def test_front_obstacle_stops_even_when_a_side_target_is_open():
    ranges = scan(5.0)
    ranges[540] = 0.3

    result = evaluate_disparity_extender(ranges, 4.7)

    assert result.valid is True
    assert result.forward_clearance_m == 0.3
    assert result.speed_mps == 0.0


def test_close_rear_side_obstacle_cancels_turn_on_that_side():
    ranges = np.full(1080, 1.0, dtype=np.float64)
    ranges[700:900] = 10.0
    ranges[950] = 0.3

    result = evaluate_disparity_extender(ranges, 4.7)

    assert result.valid is True
    assert result.target_index > 540
    assert result.steering_angle_rad == 0.0


def test_large_target_angle_is_clamped_and_lateral_speed_limited():
    ranges = np.full(1080, 1.0, dtype=np.float64)
    ranges[700:900] = 10.0

    result = evaluate_disparity_extender(ranges, 4.7)

    assert result.valid is True
    assert result.steering_angle_rad == 0.4189
    assert 1.2 <= result.speed_mps < 3.0


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="speed distances"):
        DisparityExtenderConfig(
            stop_distance_m=3.0,
            full_speed_distance_m=2.0,
        )
    with pytest.raises(ValueError, match="expected_beam_count"):
        DisparityExtenderConfig(expected_beam_count=1)
