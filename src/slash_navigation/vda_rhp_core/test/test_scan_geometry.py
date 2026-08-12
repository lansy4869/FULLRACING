import math
from dataclasses import replace

import numpy as np
import pytest

from vda_rhp_core.scan_geometry import (
    LaserScanFrame,
    ScanGeometryConfig,
    _boundary_normals,
    _infer_from_best_boundary,
    _pair_observed_boundaries,
    _regularise_pairs,
    _side_clusters,
    _smooth_boundary_positions,
    extract_current_scan_local_map,
)


LASER_OFFSET_M = 0.12


def _scan_from_boundaries(
    beam_count=721,
    left=True,
    right=True,
    bend=0.0,
    horizon_m=8.0,
    half_width_m=0.9,
):
    angle_min = -0.5 * math.pi
    angle_max = 0.5 * math.pi
    angle_increment = (angle_max - angle_min) / float(beam_count - 1)
    ranges = np.full(beam_count, math.inf, dtype=float)

    for x_m in np.linspace(0.0, horizon_m, 8000):
        centre_y_m = bend * x_m * x_m
        for enabled, y_m in (
            (left, centre_y_m + half_width_m),
            (right, centre_y_m - half_width_m),
        ):
            if not enabled:
                continue
            laser_x_m = x_m - LASER_OFFSET_M
            angle = math.atan2(y_m, laser_x_m)
            if angle < angle_min or angle > angle_max:
                continue
            beam = int(round((angle - angle_min) / angle_increment))
            beam = min(max(beam, 0), beam_count - 1)
            distance = math.hypot(laser_x_m, y_m)
            ranges[beam] = min(ranges[beam], distance)

    return LaserScanFrame(
        ranges=tuple(ranges),
        angle_min_rad=angle_min,
        angle_increment_rad=angle_increment,
        range_min_m=0.05,
        range_max_m=30.0,
        stamp_s=1.0,
        frame_id="laser",
    )


def _config():
    return ScanGeometryConfig(
        laser_x_offset_m=LASER_OFFSET_M,
        nominal_track_width_m=1.8,
        resample_step_m=0.25,
        minimum_segments=5,
    )


@pytest.mark.parametrize("beam_count", [181, 721, 1080])
def test_current_scan_map_supports_actual_beam_metadata(beam_count):
    local_map = extract_current_scan_local_map(
        _scan_from_boundaries(beam_count=beam_count), _config()
    )

    assert len(local_map.segments) >= 12
    assert all(segment.center.x >= -0.05 for segment in local_map.segments)
    assert local_map.left_directly_observed
    assert local_map.right_directly_observed
    assert local_map.frame_id == "base_link"


def test_vectorized_side_clustering_preserves_beam_and_metric_breaks():
    beam_indices = np.asarray((0, 1, 2, 7, 8, 9, 10), dtype=int)
    points = np.asarray(
        (
            (0.0, 0.9),
            (0.2, 0.9),
            (0.4, 0.9),
            (1.0, 0.9),
            (1.2, 0.9),
            (3.0, 0.9),
            (3.2, 0.9),
        ),
        dtype=float,
    )
    config = replace(
        _config(),
        maximum_beam_gap=2,
        maximum_point_gap_m=0.5,
        minimum_cluster_points=2,
        minimum_boundary_length_m=0.1,
    )

    clusters = _side_clusters(beam_indices, points, 1.0, config)

    assert tuple(len(cluster) for cluster in clusters) == (3, 2, 2)
    assert np.array_equal(clusters[0], points[:3])
    assert np.array_equal(clusters[1], points[3:5])
    assert np.array_equal(clusters[2], points[5:])


@pytest.mark.parametrize("bend", [-0.018, 0.0, 0.018])
def test_current_scan_map_recovers_straights_and_bends(bend):
    local_map = extract_current_scan_local_map(
        _scan_from_boundaries(bend=bend), _config()
    )

    centres = np.array(
        [(segment.center.x, segment.center.y) for segment in local_map.segments]
    )
    assert np.all(np.diff([segment.s_m for segment in local_map.segments]) > 0.0)
    assert centres[-1, 0] > 3.0
    if bend == 0.0:
        assert abs(centres[-1, 1]) < 1.0e-4
    else:
        assert math.copysign(1.0, centres[-1, 1]) == math.copysign(
            1.0, bend
        )
    assert all(1.4 <= segment.track_width_m <= 2.2 for segment in local_map.segments)


@pytest.mark.parametrize(
    "observed_side,expected_flags",
    [("left", (True, False)), ("right", (False, True))],
)
def test_missing_boundary_is_inferred_and_marked(observed_side, expected_flags):
    local_map = extract_current_scan_local_map(
        _scan_from_boundaries(
            left=observed_side == "left", right=observed_side == "right"
        ),
        _config(),
    )

    assert (
        local_map.left_directly_observed,
        local_map.right_directly_observed,
    ) == expected_flags
    assert len(local_map.segments) >= 12
    assert all(
        math.isclose(segment.track_width_m, 1.8, abs_tol=0.08)
        for segment in local_map.segments
    )
    observed_evidence = (
        local_map.observed_left_boundary_points
        if observed_side == "left"
        else local_map.observed_right_boundary_points
    )
    inferred_evidence = (
        local_map.observed_right_boundary_points
        if observed_side == "left"
        else local_map.observed_left_boundary_points
    )
    assert len(observed_evidence) >= _config().minimum_cluster_points
    assert inferred_evidence == ()


def test_default_three_point_horizon_keeps_a_short_visible_turn_usable():
    scan = _scan_from_boundaries(
        left=True,
        right=False,
        horizon_m=0.9,
    )

    local_map = extract_current_scan_local_map(scan, ScanGeometryConfig())

    assert local_map.left_directly_observed
    assert not local_map.right_directly_observed
    assert len(local_map.segments) == 3
    assert local_map.horizon_m >= 0.44
    with pytest.raises(ValueError, match="too few local-map segments"):
        extract_current_scan_local_map(
            scan,
            ScanGeometryConfig(minimum_segments=4),
        )


def test_three_knot_terminal_sliver_is_interpolated_without_extrapolation():
    centres = np.asarray(
        ((0.0, 0.0), (0.08, 0.01), (0.156, 0.02)), dtype=float
    )
    left = centres + np.asarray((0.0, 0.9))
    right = centres - np.asarray((0.0, 0.9))

    stations, regular_centres, unused_left, unused_right = (
        _regularise_pairs(left, right, ScanGeometryConfig())
    )

    assert len(stations) == 3
    assert stations == pytest.approx((0.0, stations[-1] / 2.0, stations[-1]))
    assert stations[-1] == pytest.approx(
        np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()
    )
    assert regular_centres[0] == pytest.approx(centres[0])
    assert regular_centres[-1] == pytest.approx(centres[-1])
    with pytest.raises(ValueError, match="too few local-map segments"):
        _regularise_pairs(
            left,
            right,
            ScanGeometryConfig(minimum_segments=4),
        )


def test_metric_position_smoothing_is_edge_padded_and_non_mutating():
    boundary = np.asarray(
        ((0.0, 0.9), (0.25, 0.9), (0.50, 0.3), (0.75, 0.9), (1.0, 0.9)),
        dtype=float,
    )
    original = boundary.copy()

    smoothed = _smooth_boundary_positions(boundary, 2)

    assert np.array_equal(boundary, original)
    assert smoothed.shape == boundary.shape
    assert smoothed[2, 1] == pytest.approx(0.78)
    assert smoothed[0, 0] == pytest.approx(0.15)


def test_observed_wall_evidence_requires_matching_direct_observation_flag():
    local_map = extract_current_scan_local_map(
        _scan_from_boundaries(left=True, right=False), _config()
    )

    with pytest.raises(ValueError, match="direct flag"):
        replace(
            local_map,
            left_directly_observed=False,
            right_directly_observed=True,
        )


def test_wide_tangent_chord_prevents_noisy_wall_offset_backtracking():
    observed_wall = np.column_stack(
        (
            np.arange(17, dtype=float) * 0.25,
            np.asarray(
                (
                    -0.777,
                    -0.872,
                    -0.831,
                    -0.743,
                    -0.769,
                    -0.968,
                    -0.833,
                    -0.911,
                    -0.907,
                    -0.871,
                    -0.890,
                    -0.798,
                    -0.847,
                    -0.891,
                    -0.869,
                    -0.877,
                    -0.795,
                )
            ),
        )
    )

    immediate_centres = observed_wall + 0.9 * _boundary_normals(
        observed_wall, half_window_points=1
    )
    normals = _boundary_normals(observed_wall, half_window_points=3)
    inferred_centres = observed_wall + 0.9 * normals

    assert np.min(np.diff(immediate_centres[:, 0])) < 0.0
    assert np.all(np.diff(inferred_centres[:, 0]) > 0.05)
    assert np.max(
        np.linalg.norm(np.diff(inferred_centres, axis=0), axis=1)
    ) < 0.45


def test_local_map_contains_no_history_or_odometry_state():
    local_map = extract_current_scan_local_map(_scan_from_boundaries(), _config())

    assert not hasattr(local_map, "history")
    assert not hasattr(local_map, "odom_delta")
    assert all(not hasattr(segment, "confidence") for segment in local_map.segments)
    assert local_map.forward_obstacle_points
    assert isinstance(local_map.forward_obstacle_points, tuple)


def test_one_side_inference_starts_near_vehicle_and_caps_local_horizon():
    config = replace(_config(), maximum_local_horizon_m=3.0)
    local_map = extract_current_scan_local_map(
        _scan_from_boundaries(left=False, right=True, horizon_m=18.0),
        config,
    )

    first = local_map.segments[0].center
    assert math.hypot(first.x, first.y) <= config.maximum_initial_center_distance_m
    assert local_map.horizon_m <= 3.0 + 1.0e-9


def test_default_initial_center_gate_accepts_measured_tight_bend_jitter_band():
    local_map = extract_current_scan_local_map(
        _scan_from_boundaries(
            left=False,
            right=True,
            half_width_m=1.70,
        ),
        _config(),
    )

    first = local_map.segments[0].center
    assert 0.75 < math.hypot(first.x, first.y) <= 0.85


def test_one_side_wall_that_implies_vehicle_outside_corridor_fails_closed():
    with pytest.raises(ValueError, match="initial centre"):
        extract_current_scan_local_map(
            _scan_from_boundaries(
                left=False,
                right=True,
                half_width_m=1.95,
            ),
            _config(),
        )


def test_short_two_side_pair_falls_back_to_best_current_scan_boundary(
    monkeypatch,
):
    import vda_rhp_core.scan_geometry as scan_geometry

    original_regularise = scan_geometry._regularise_pairs
    calls = []

    def reject_only_short_paired_horizon(left, right, config):
        calls.append((left.copy(), right.copy()))
        if len(calls) == 1:
            raise ValueError("scan centre line has too few local-map segments")
        return original_regularise(left, right, config)

    monkeypatch.setattr(
        scan_geometry,
        "_regularise_pairs",
        reject_only_short_paired_horizon,
    )
    local_map = extract_current_scan_local_map(_scan_from_boundaries(), _config())

    assert len(calls) == 4
    assert local_map.horizon_m >= 3.0
    assert (
        local_map.left_directly_observed,
        local_map.right_directly_observed,
    ) in ((True, False), (False, True))
    assert all(
        math.isclose(segment.track_width_m, 1.8, abs_tol=0.08)
        for segment in local_map.segments
    )


def test_longer_far_cluster_loses_to_locally_usable_boundary_inference():
    left = np.column_stack(
        (np.linspace(0.0, 4.0, 41), np.full(41, 0.9))
    )
    wrong_far_right = np.column_stack(
        (np.linspace(0.0, 8.0, 81), np.full(81, -2.1))
    )

    left_pairs, right_pairs, left_observed, right_observed = (
        _infer_from_best_boundary(left, wrong_far_right, _config())
    )
    stations, centres, _, _ = _regularise_pairs(
        left_pairs, right_pairs, _config()
    )

    assert left_observed
    assert not right_observed
    assert stations[-1] >= 3.0
    assert math.hypot(centres[0, 0], centres[0, 1]) <= 0.75


def test_unequal_visible_lengths_cannot_manufacture_a_remote_common_horizon():
    left = np.column_stack(
        (np.linspace(0.0, 4.0, 41), np.full(41, 0.9))
    )
    right = np.column_stack(
        (np.linspace(0.0, 10.0, 101), np.full(101, -0.9))
    )

    left_pairs, right_pairs = _pair_observed_boundaries(
        left, right, _config()
    )

    assert left_pairs[-1, 0] == pytest.approx(4.0)
    assert right_pairs[-1, 0] == pytest.approx(4.0)
    assert np.allclose(left_pairs[:, 0], right_pairs[:, 0])
    assert np.allclose(
        np.linalg.norm(left_pairs - right_pairs, axis=1), 1.8
    )


def test_bend_pairing_projects_short_wall_to_monotonic_nearest_cross_sections():
    center_radius_m = 3.0
    left_angles = np.linspace(0.0, 1.0, 81)
    right_angles = np.linspace(0.0, 1.6, 161)
    left = np.column_stack(
        (
            (center_radius_m - 0.9) * np.sin(left_angles),
            center_radius_m
            - (center_radius_m - 0.9) * np.cos(left_angles),
        )
    )
    right = np.column_stack(
        (
            (center_radius_m + 0.9) * np.sin(right_angles),
            center_radius_m
            - (center_radius_m + 0.9) * np.cos(right_angles),
        )
    )

    left_pairs, right_pairs = _pair_observed_boundaries(
        left, right, _config()
    )
    paired_widths = np.linalg.norm(left_pairs - right_pairs, axis=1)
    right_endpoint_angle = math.atan2(
        right_pairs[-1, 0], center_radius_m - right_pairs[-1, 1]
    )
    left_endpoint_angle = math.atan2(
        left_pairs[-1, 0], center_radius_m - left_pairs[-1, 1]
    )

    assert np.allclose(paired_widths, 1.8, atol=0.02)
    assert right_endpoint_angle == pytest.approx(
        left_endpoint_angle, abs=0.02
    )
    assert right_endpoint_angle < right_angles[-1] - 0.5


@pytest.mark.parametrize(
    "ranges",
    [(), (math.nan,) * 181, (math.inf,) * 181, (0.0,) * 181],
)
def test_empty_or_invalid_scan_fails_closed(ranges):
    scan = LaserScanFrame(
        ranges=ranges,
        angle_min_rad=-1.0,
        angle_increment_rad=0.01,
        range_min_m=0.05,
        range_max_m=30.0,
        stamp_s=1.0,
        frame_id="laser",
    )

    with pytest.raises(ValueError, match="scan"):
        extract_current_scan_local_map(scan, _config())


def test_scan_frame_snapshots_ranges_and_rejects_bad_metadata():
    mutable_ranges = [1.0, 2.0, 3.0]
    scan = LaserScanFrame(
        ranges=mutable_ranges,
        angle_min_rad=-0.1,
        angle_increment_rad=0.1,
        range_min_m=0.05,
        range_max_m=30.0,
        stamp_s=1.0,
        frame_id="laser",
    )
    mutable_ranges[0] = 99.0
    assert scan.ranges == (1.0, 2.0, 3.0)

    with pytest.raises(ValueError, match="angle_increment"):
        LaserScanFrame((1.0,), 0.0, 0.0, 0.05, 30.0, 1.0, "laser")
