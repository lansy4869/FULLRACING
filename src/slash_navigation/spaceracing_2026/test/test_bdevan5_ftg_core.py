"""Focused behavior and fail-closed tests for the pinned FTG pure core."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.bdevan5_ftg_core import (  # noqa: E402
    Bdevan5FtgConfig,
    METHOD_ID,
    UPSTREAM_COMMIT,
    UPSTREAM_PARAMS_SHA256,
    UPSTREAM_SOURCE_SHA256,
    evaluate_bdevan5_ftg,
)


def _scan_with_zero_obstacle(processed_index):
    scan = np.full(1080, 10.0, dtype=np.float64)
    raw = 135 + int(processed_index)
    scan[raw - 1:raw + 2] = 0.0
    return scan


def test_identity_and_reviewed_upstream_hashes_are_explicit():
    assert METHOD_ID == "bdevan5_ftg_functional"
    assert UPSTREAM_COMMIT == "c9730789dd0fa85fc18dd4b600c5246e134ebe22"
    assert UPSTREAM_SOURCE_SHA256 == (
        "ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd"
    )
    assert UPSTREAM_PARAMS_SHA256 == (
        "c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4"
    )


def test_defaults_freeze_reviewed_source_parameters_and_scan_contract():
    config = Bdevan5FtgConfig()

    assert config == Bdevan5FtgConfig(
        expected_beam_count=1080,
        expected_field_of_view_rad=4.7,
        field_of_view_tolerance_rad=1.0e-3,
        crop_beams_each_side=135,
        preprocess_conv_size=3,
        best_point_conv_size=80,
        max_lidar_dist_m=10.0,
        bubble_radius_beams=160,
        safe_threshold_beams=5,
        fast_speed_mps=5.0,
        straights_speed_mps=5.0,
        corners_speed_mps=3.0,
        straights_steering_angle_rad=0.174,
        fast_steering_angle_rad=0.0785,
        maximum_steering_angle_rad=0.4,
    )


@pytest.mark.parametrize(
    "ranges,fov,reason",
    (
        ([], 4.7, "empty_or_nondimensional_scan"),
        ([1.0] * 1079, 4.7, "beam_count_mismatch"),
        ([1.0] * 1081, 4.7, "beam_count_mismatch"),
        ([1.0] * 1080, math.nan, "nonfinite_field_of_view"),
        ([1.0] * 1080, 4.6, "field_of_view_mismatch"),
        (None, 4.7, "empty_or_nondimensional_scan"),
    ),
)
def test_malformed_contract_evidence_fails_to_finite_zero(ranges, fov, reason):
    result = evaluate_bdevan5_ftg(ranges, fov)

    assert result.valid is False
    assert result.reason == reason
    assert result.steering_angle_rad == 0.0
    assert result.speed_mps == 0.0


@pytest.mark.parametrize("bad", (math.nan, math.inf, -math.inf))
def test_any_nonfinite_beam_fails_closed_without_imputation(bad):
    scan = np.full(1080, 5.0, dtype=np.float64)
    scan[500] = bad

    result = evaluate_bdevan5_ftg(scan, 4.7)

    assert result.valid is False
    assert result.reason == "nonfinite_scan"
    assert (result.steering_angle_rad, result.speed_mps) == (0.0, 0.0)


def test_no_qualifying_gap_fails_closed():
    result = evaluate_bdevan5_ftg(np.zeros(1080), 4.7)

    assert result.valid is False
    assert result.reason == "no_qualifying_gap"
    assert result.steering_angle_rad == 0.0
    assert result.speed_mps == 0.0


def test_selector_preserves_rightmost_first_not_longest_gap_behavior():
    # The obstacle/bubble leaves a 390-beam left gap and a 100-beam right gap.
    # The pinned upstream loop reverses the slice list and chooses the right
    # gap anyway; a true maximum-gap implementation would choose the left one.
    result = evaluate_bdevan5_ftg(_scan_with_zero_obstacle(550), 4.7)

    assert result.valid is True
    assert result.reason == "selected_rightmost_qualifying_gap"
    assert (result.bubble_start_index, result.bubble_stop_index) == (390, 710)
    assert (result.gap_start_index, result.gap_stop_index) == (710, 810)
    assert result.target_processed_index == 750
    assert result.steering_angle_rad == 0.4
    assert result.speed_mps == 3.0


def test_preprocessing_target_angle_and_fast_speed_match_pinned_semantics():
    result = evaluate_bdevan5_ftg(_scan_with_zero_obstacle(205), 4.7)

    assert result.valid is True
    assert result.closest_processed_index == 205
    assert result.target_processed_index == 405
    assert result.steering_angle_rad == pytest.approx(0.0, abs=1.0e-15)
    assert result.speed_mps == 5.0


def test_speed_threshold_is_strict_and_native_corner_tier_is_preserved():
    discrete_steering = math.pi / 18.0
    config = Bdevan5FtgConfig(
        straights_steering_angle_rad=discrete_steering,
        fast_steering_angle_rad=0.05,
        fast_speed_mps=9.0,
        straights_speed_mps=7.0,
        corners_speed_mps=3.0,
    )

    equal = evaluate_bdevan5_ftg(
        _scan_with_zero_obstacle(265), 4.7, config
    )
    above = evaluate_bdevan5_ftg(
        _scan_with_zero_obstacle(266), 4.7, config
    )

    assert equal.valid is True
    assert equal.steering_angle_rad == discrete_steering
    assert equal.speed_mps == 7.0
    assert above.valid is True
    assert above.steering_angle_rad > discrete_steering
    assert above.speed_mps == 3.0


def test_bubble_exclusive_stop_off_by_one_is_not_silently_corrected():
    result = evaluate_bdevan5_ftg(_scan_with_zero_obstacle(700), 4.7)

    assert result.valid is True
    assert result.closest_processed_index == 700
    assert result.bubble_stop_index == 809
    assert (result.gap_start_index, result.gap_stop_index) == (0, 540)


def test_invalid_configuration_construction_raises():
    with pytest.raises(ValueError, match="crop removes"):
        Bdevan5FtgConfig(expected_beam_count=270)
    with pytest.raises(ValueError, match="positive integer"):
        Bdevan5FtgConfig(preprocess_conv_size=0)
    with pytest.raises(ValueError, match="strictly ordered"):
        Bdevan5FtgConfig(fast_steering_angle_rad=0.2)
