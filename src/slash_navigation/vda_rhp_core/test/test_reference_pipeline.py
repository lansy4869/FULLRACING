import ast
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

import vda_rhp_core.reference_pipeline as reference_pipeline_module
from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample
from vda_rhp_core.reference_optimizer import (
    MinimumCurvatureOptimizer,
    ReferenceProblem,
    ReferenceProblemSegment,
    prepare_reference_problem,
)
from vda_rhp_core.reference_pipeline import (
    CurrentScanClearanceContext,
    CurrentScanReferencePipeline,
    ReferencePipelineConfig,
    ReferencePipelineError,
    _anchor_trust_region_problem,
    _batch_directional_footprint_clearances,
    _batch_footprint_clearances,
    _batch_footprint_polyline_clearance,
    _bounded_strict_prefix_point_counts,
    _boundary_polylines,
    _contract_constrained_problem,
    _densified_observed_boundary_points,
    _dominance_reduced_point_evidence,
    _footprint_corners,
    _footprint_to_polyline_distance,
    _heading_recovery_problem,
    _measure_minimum_clearance,
    _point_to_footprint_distance,
    _raw_segments_for_problem,
    _safe_prefix_attempt_priority,
    _trajectory_satisfies_tracking_contract,
    validate_committed_trajectory_against_current_scan,
    validate_predicted_poses_against_current_scan,
)
from vda_rhp_core.scan_geometry import (
    CurrentScanLocalMap,
    LaserScanFrame,
    LocalMapSegment,
    ScanGeometryConfig,
    extract_current_scan_local_map,
)
from vda_rhp_core.speed_profile import forward_backward_speed_profile
from vda_rhp_core.vehicle_contract import make_vehicle_contract


def _contract():
    return make_vehicle_contract(
        length_m=0.50,
        width_m=0.29,
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        lidar_dist_m=0.12,
    )


def _pipeline(maximum_speed_mps=2.0):
    return CurrentScanReferencePipeline(
        _contract(),
        ReferencePipelineConfig(maximum_speed_mps=maximum_speed_mps),
    )


def _trust_region_boundary_problem(initial_heading_offset_m):
    required_clearance_m = 0.195
    return ReferenceProblem(
        segments=(
            ReferenceProblemSegment(
                0.0,
                Point2D(0.0, 0.0),
                Point2D(0.0, 1.0),
                required_clearance_m,
                required_clearance_m,
            ),
            ReferenceProblemSegment(
                0.25,
                Point2D(0.25, 0.0),
                Point2D(0.0, 1.0),
                1.0,
                0.0,
            ),
            ReferenceProblemSegment(
                0.50,
                Point2D(0.50, 0.0),
                Point2D(0.0, 1.0),
                required_clearance_m,
                required_clearance_m,
            ),
        ),
        section="turning",
        turn_direction=0,
        required_clearance_m=required_clearance_m,
        initial_heading_offset_m=initial_heading_offset_m,
        centerline_curvature_cost=0.0,
        stamp_s=1.0,
        frame_id="base_link",
    )


def test_trust_region_clamps_one_ulp_negative_width_at_heading_anchor():
    required_clearance_m = 0.195
    problem = _trust_region_boundary_problem(
        float(np.nextafter(required_clearance_m, math.inf))
    )

    constrained = _anchor_trust_region_problem(problem, 0.0)

    assert constrained.segments[1].right_width_m == 0.0
    assert constrained.segments[1].left_width_m > 0.0


def test_trust_region_rejects_negative_width_beyond_geometry_tolerance():
    problem = _trust_region_boundary_problem(0.195 + 2.0e-9)

    with pytest.raises(
        ReferencePipelineError,
        match="trust-region bounds cannot be represented",
    ):
        _anchor_trust_region_problem(problem, 0.0)


def _local_map(
    count=30,
    curve_sign=0.0,
    left_width_m=0.9,
    right_width_m=0.9,
    frame_id="base_link",
    stamp_s=7.25,
):
    segments = []
    for index in range(count):
        x_m = 0.25 * index
        y_m = float(curve_sign) * 0.02 * x_m * x_m
        left_width = (
            float(left_width_m(index))
            if callable(left_width_m)
            else float(left_width_m)
        )
        right_width = (
            float(right_width_m(index))
            if callable(right_width_m)
            else float(right_width_m)
        )
        segments.append(
            LocalMapSegment(
                s_m=0.25 * index,
                center=Point2D(x_m, y_m),
                left_boundary=Point2D(x_m, y_m + left_width),
                right_boundary=Point2D(x_m, y_m - right_width),
                left_width_m=left_width,
                right_width_m=right_width,
            )
        )
    return CurrentScanLocalMap(
        segments=tuple(segments),
        left_directly_observed=True,
        right_directly_observed=True,
        stamp_s=stamp_s,
        frame_id=frame_id,
    )


def _final_yaw_clearance_regression_map():
    """A deterministic bend whose paper-forced yaw clips the safety gate."""

    count = 12
    step_m = 0.2539054295741786
    amplitude_m = 0.2314574717176837
    frequency_inv_m = 0.7271119023885755
    quadratic_inv_m = -0.012653237480254764
    left_width_m = 0.8678908678836406 - 0.03343743952028827
    right_width_m = 0.8678908678836406 + 0.03343743952028827
    centers = tuple(
        Point2D(
            index * step_m,
            amplitude_m * math.sin(frequency_inv_m * index * step_m)
            + quadratic_inv_m * (index * step_m) ** 2,
        )
        for index in range(count)
    )
    segments = []
    for index, center in enumerate(centers):
        start = centers[max(0, index - 1)]
        end = centers[min(count - 1, index + 1)]
        tangent_x_m = end.x - start.x
        tangent_y_m = end.y - start.y
        tangent_length_m = math.hypot(tangent_x_m, tangent_y_m)
        normal_x = -tangent_y_m / tangent_length_m
        normal_y = tangent_x_m / tangent_length_m
        segments.append(
            LocalMapSegment(
                s_m=index * step_m,
                center=center,
                left_boundary=Point2D(
                    center.x + left_width_m * normal_x,
                    center.y + left_width_m * normal_y,
                ),
                right_boundary=Point2D(
                    center.x - right_width_m * normal_x,
                    center.y - right_width_m * normal_y,
                ),
                left_width_m=left_width_m,
                right_width_m=right_width_m,
            )
        )
    return CurrentScanLocalMap(
        tuple(segments), True, True, 7.25, "base_link"
    )


def _returning_wall_recovery_regression_map():
    """Compact evidence from the MCO hairpin that defeats normal offsets."""

    raw = (
        (
            0.0,
            0.007003314375635464,
            0.002631739269710165,
            -0.007017108712798346,
            0.9025225258301801,
            0.021023737464069273,
            -0.8972590472907598,
            0.9,
            0.9,
        ),
        (
            0.25,
            0.25649314181761695,
            0.00902860385420386,
            0.2030769176564765,
            0.9074206119071141,
            0.3099093659787573,
            -0.8893634041987064,
            0.8999786070440638,
            0.899978607044064,
        ),
        (
            0.5,
            0.5054937005626372,
            0.026185387728158257,
            0.5227184139864569,
            0.925695304296426,
            0.4882689871388176,
            -0.8733245288401095,
            0.8996748194526646,
            0.8996748194526646,
        ),
        (
            0.75,
            0.3287964035989402,
            0.1410587585217484,
            0.8364528500749118,
            0.8771675927731177,
            -0.1788600428770314,
            -0.595050075729621,
            0.894187499080322,
            0.8941874990803221,
        ),
        (
            1.0,
            0.14978228822928727,
            0.31346926298810773,
            0.9375739463931954,
            0.7454939733632502,
            -0.6380093699346208,
            -0.11855544738703463,
            0.8984770709636197,
            0.8984770709636197,
        ),
        (
            1.25,
            0.18850114108440696,
            0.11028507909940485,
            1.0521407774031644,
            0.3635169413094873,
            -0.6751384952343503,
            -0.1429467831106776,
            0.8999998874773162,
            0.8999998874773161,
        ),
        (
            1.4660400856755982,
            0.23967762721782504,
            -0.09846212023947759,
            1.1241037280873736,
            0.06824262504597384,
            -0.6447484736517235,
            -0.265166865524929,
            0.9,
            0.9,
        ),
    )
    segments = tuple(
        LocalMapSegment(
            station_m,
            Point2D(center_x_m, center_y_m),
            Point2D(left_x_m, left_y_m),
            Point2D(right_x_m, right_y_m),
            left_width_m,
            right_width_m,
        )
        for (
            station_m,
            center_x_m,
            center_y_m,
            left_x_m,
            left_y_m,
            right_x_m,
            right_y_m,
            left_width_m,
            right_width_m,
        ) in raw
    )
    return CurrentScanLocalMap(
        segments,
        True,
        False,
        7.25,
        "base_link",
        forward_obstacle_points=(
            Point2D(1.1625259405752142, -0.09334114394088493),
            Point2D(-0.2989529155287351, 0.9117414584148563),
        ),
    )


def _straight_scan_with_near_rear_return():
    """Return two straight walls plus valid in/out-of-FOV rear evidence."""

    beam_count = 1441
    angle_min_rad = -math.pi
    angle_increment_rad = 2.0 * math.pi / float(beam_count - 1)
    ranges = [math.inf] * beam_count
    laser_x_offset_m = 0.12

    for beam in range(beam_count):
        angle_rad = angle_min_rad + beam * angle_increment_rad
        sine = math.sin(angle_rad)
        if abs(sine) <= 1.0e-12:
            continue
        wall_y_m = 0.9 if sine > 0.0 else -0.9
        range_m = wall_y_m / sine
        vehicle_x_m = laser_x_offset_m + range_m * math.cos(angle_rad)
        if range_m >= 0.05 and 0.0 <= vehicle_x_m <= 8.0:
            ranges[beam] = range_m

    def insert_return(vehicle_x_m, vehicle_y_m):
        laser_x_m = vehicle_x_m - laser_x_offset_m
        angle_rad = math.atan2(vehicle_y_m, laser_x_m)
        range_m = math.hypot(laser_x_m, vehicle_y_m)
        beam = int(round((angle_rad - angle_min_rad) / angle_increment_rad))
        ranges[beam] = min(ranges[beam], range_m)
        return Point2D(vehicle_x_m, vehicle_y_m)

    near_rear = insert_return(-0.10, 0.30)
    outside_fov = insert_return(-1.00, 0.0)
    scan = LaserScanFrame(
        ranges=tuple(ranges),
        angle_min_rad=angle_min_rad,
        angle_increment_rad=angle_increment_rad,
        range_min_m=0.05,
        range_max_m=30.0,
        stamp_s=7.25,
        frame_id="laser",
    )
    return scan, near_rear, outside_fov


def _xy(trajectory):
    return tuple((sample.x_m, sample.y_m) for sample in trajectory.samples)


def test_predicted_pose_footprint_accepts_safe_straight_sweep():
    contract = _contract()
    local_map = _local_map(
        count=8,
        left_width_m=0.575002,
        right_width_m=0.575002,
    )

    measured_m = validate_predicted_poses_against_current_scan(
        ((0.0, 0.0, 0.0), (0.50, 0.0, 0.0)),
        local_map,
        contract,
    )

    assert measured_m == pytest.approx(0.430002)
    assert measured_m >= contract.minimum_footprint_clearance_m


def test_predicted_pose_rotation_rejects_corner_clearance_violation():
    local_map = _local_map(
        count=8,
        left_width_m=0.575002,
        right_width_m=0.575002,
    )

    with pytest.raises(
        ReferencePipelineError,
        match="MPC prediction conflicts with current-scan clearance",
    ):
        validate_predicted_poses_against_current_scan(
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.20)),
            local_map,
            _contract(),
        )


def test_long_straight_builds_finite_open_base_link_trajectory():
    result = _pipeline().build(_local_map(count=30), initial_speed_mps=0.4)
    trajectory = result.trajectory

    assert result.diagnostics.section == "long_straight"
    assert result.diagnostics.point_count == 30
    assert result.diagnostics.reference_source == "MINIMUM_CURVATURE_QP"
    assert result.diagnostics.optimizer_status in {
        "solved",
        "solved inaccurate",
    }
    assert trajectory.frame_id == "base_link"
    assert trajectory.reference_stamp_s == 7.25
    assert trajectory.minimum_clearance_m == pytest.approx(0.9 - 0.145)
    assert all(abs(sample.y_m) < 1.0e-6 for sample in trajectory.samples)
    assert all(
        abs(sample.curvature_inv_m) < 1.0e-6
        for sample in trajectory.samples
    )
    assert all(
        current.s_m > previous.s_m
        for previous, current in zip(
            trajectory.samples, trajectory.samples[1:]
        )
    )
    assert all(
        math.isfinite(value)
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


def test_turning_section_below_ten_points_keeps_widths_but_still_optimizes():
    local_map = _local_map(count=9, curve_sign=1.0)
    pipeline = _pipeline()
    result = pipeline.build(local_map, initial_speed_mps=0.3)
    assert result.diagnostics.section == "turning"
    assert result.diagnostics.reference_source == "MINIMUM_CURVATURE_QP"
    assert result.diagnostics.optimizer_status in {
        "solved",
        "solved inaccurate",
    }
    assert result.diagnostics.optimizer_iterations > 0
    assert not result.diagnostics.optimizer_workspace_reused
    assert pipeline.optimizer_workspace_setup_count == 1


@pytest.mark.parametrize(
    "point_count,expected_section,expected_speed_ratio",
    (
        (9, "turning", 0.55),
        (20, "near_turn", 0.80),
        (30, "long_straight", 1.0),
    ),
)
def test_visible_horizon_section_applies_reproducible_speed_ratio(
    point_count, expected_section, expected_speed_ratio
):
    result = _pipeline(maximum_speed_mps=1.0).build(
        _local_map(count=point_count), initial_speed_mps=1.0
    )

    assert result.diagnostics.section == expected_section
    assert max(
        sample.speed_mps for sample in result.trajectory.samples
    ) == pytest.approx(expected_speed_ratio)


@pytest.mark.parametrize(
    "kwargs,reason",
    (
        ({"turning_speed_ratio": 0.0}, "turning speed ratio"),
        (
            {
                "turning_speed_ratio": 0.9,
                "near_turn_speed_ratio": 0.8,
            },
            "must not exceed",
        ),
        ({"near_turn_speed_ratio": 1.01}, "must not exceed one"),
        (
            {"curvature_turning_threshold_inv_m": 0.0},
            "curvature turning threshold",
        ),
    ),
)
def test_visible_horizon_speed_ratios_fail_closed(kwargs, reason):
    with pytest.raises(ReferencePipelineError, match=reason):
        ReferencePipelineConfig(**kwargs)


def test_high_curvature_long_reference_uses_turning_speed_cap(monkeypatch):
    original_solve = MinimumCurvatureOptimizer.solve

    def force_high_curvature(optimizer, problem):
        optimized = original_solve(optimizer, problem)
        object.__setattr__(
            optimized,
            "curvatures_inv_m",
            (0.80,) * len(optimized.curvatures_inv_m),
        )
        return optimized

    monkeypatch.setattr(MinimumCurvatureOptimizer, "solve", force_high_curvature)
    result = _pipeline(maximum_speed_mps=1.0).build(
        _local_map(count=30), initial_speed_mps=0.55
    )

    assert result.diagnostics.section == "long_straight"
    assert max(
        sample.speed_mps for sample in result.trajectory.samples
    ) == pytest.approx(0.55)


@pytest.mark.parametrize(
    "curve_sign,comparison",
    [
        (1.0, lambda optimized_y, center_y: optimized_y < center_y),
        (-1.0, lambda optimized_y, center_y: optimized_y > center_y),
    ],
)
def test_left_and_right_near_turns_optimize_outward_without_losing_clearance(
    curve_sign, comparison
):
    local_map = _local_map(count=20, curve_sign=curve_sign)
    result = _pipeline().build(local_map, initial_speed_mps=0.5)
    scheduled_index = 8

    assert result.diagnostics.section == "near_turn"
    assert result.diagnostics.reference_source == "MINIMUM_CURVATURE_QP"
    assert comparison(
        result.trajectory.samples[scheduled_index].y_m,
        local_map.segments[scheduled_index].center.y,
    )
    assert result.trajectory.minimum_clearance_m >= 0.43
    assert result.diagnostics.measured_minimum_clearance_m == pytest.approx(
        result.trajectory.minimum_clearance_m
    )


@pytest.mark.parametrize("curve_sign", (-1.0, 1.0))
def test_schedule_conflict_falls_back_for_whole_frame_without_losing_safety(
    curve_sign,
):
    local_map = _local_map(
        count=20,
        curve_sign=curve_sign,
        left_width_m=0.64,
        right_width_m=0.64,
    )

    result = _pipeline().build(local_map, initial_speed_mps=0.2)

    assert result.diagnostics.section == "near_turn"
    assert result.diagnostics.constraint_mode == "contract_trust_region"
    assert not result.diagnostics.schedule_applied
    assert result.diagnostics.trust_region_ratio < 1.0
    assert result.trajectory.minimum_clearance_m >= 0.480001


def test_contract_only_does_not_double_count_optimizer_footprint_margin():
    # Each wall leaves 0.435 m from the rectangular footprint.  This clears
    # the immutable 0.43 m contract but not the paper-QP's optional extra
    # 0.05 m optimizer margin.  The safety fallback must retain the real
    # contract rather than inventing a stricter 0.48 m acceptance gate.
    result = _pipeline().build(
        _local_map(count=9, left_width_m=0.58, right_width_m=0.58),
        initial_speed_mps=0.2,
    )

    assert result.diagnostics.constraint_mode == "contract_only"
    assert not result.diagnostics.schedule_applied
    assert result.trajectory.minimum_clearance_m == pytest.approx(0.435)
    assert result.trajectory.minimum_clearance_m >= 0.430001


def test_contract_bounds_keep_independent_left_and_right_clearance():
    pipeline = _pipeline()
    local_map = _local_map(
        count=9,
        left_width_m=0.635,
        right_width_m=0.895,
    )
    raw_problem = prepare_reference_problem(
        local_map,
        pipeline._optimization_config,
        apply_width_schedule=False,
    )
    raw_segments = _raw_segments_for_problem(
        local_map, pipeline._optimization_config.minimum_point_spacing_m
    )

    constrained = _contract_constrained_problem(
        raw_problem, raw_segments, _contract()
    )

    # Center footprint clearance is 0.49 m on the left and 0.75 m on the
    # right.  With the 0.48 m guarded requirement the usable interval is
    # [-0.27, 0.01], not the old symmetric [-0.01, 0.01].
    assert constrained.offset_bounds_m[4] == pytest.approx((-0.27, 0.01))


def test_contract_bounds_clamp_heading_anchor_instead_of_rejecting_safe_turn():
    problem = _trust_region_boundary_problem(0.30)
    raw_segments = tuple(_local_map(count=3).segments)
    constrained = _contract_constrained_problem(
        problem,
        raw_segments,
        _contract(),
        centerline_directional_clearances=(
            np.asarray((1.0, 0.68, 1.0)),
            np.asarray((1.0, 1.0, 1.0)),
        ),
    )

    assert problem.initial_heading_offset_m == pytest.approx(0.30)
    assert constrained.offset_bounds_m[1] == pytest.approx((0.195, 0.20))
    assert constrained.initial_heading_offset_m == pytest.approx(0.20)
    assert (
        constrained.offset_bounds_m[1][0]
        <= constrained.initial_heading_offset_m
        <= constrained.offset_bounds_m[1][1]
    )


def test_turn_side_heading_recovery_distributes_short_bend_curvature():
    centers = (
        Point2D(-0.028, 0.131),
        Point2D(0.193, 0.057),
        Point2D(0.368, -0.080),
        Point2D(0.427, -0.234),
    )
    stations = (0.0, 0.25, 0.50, 0.6725)
    segments = tuple(
        LocalMapSegment(
            station,
            center,
            Point2D(center.x, center.y + 1.0),
            Point2D(center.x, center.y - 1.0),
            1.0,
            1.0,
        )
        for station, center in zip(stations, centers)
    )
    local_map = CurrentScanLocalMap(
        segments, True, True, 7.25, "base_link"
    )
    pipeline = _pipeline(maximum_speed_mps=1.0)
    exact_heading_problem = prepare_reference_problem(
        local_map,
        pipeline._optimization_config,
        apply_width_schedule=False,
    )
    recovered_problem = _heading_recovery_problem(
        exact_heading_problem, 0.10
    )

    exact_heading = MinimumCurvatureOptimizer(
        pipeline._optimization_config
    ).solve(exact_heading_problem)
    recovered = MinimumCurvatureOptimizer(
        pipeline._optimization_config
    ).solve(recovered_problem)
    exact_profile = forward_backward_speed_profile(
        exact_heading.points,
        initial_speed_mps=0.2,
        limits=pipeline._speed_limits,
    )
    recovered_profile = forward_backward_speed_profile(
        recovered.points,
        initial_speed_mps=0.2,
        limits=pipeline._speed_limits,
    )

    assert exact_heading_problem.turn_direction == -1
    assert not _trajectory_satisfies_tracking_contract(
        exact_profile, _contract()
    )
    assert _trajectory_satisfies_tracking_contract(
        recovered_profile, _contract()
    )
    assert recovered_problem.initial_heading_offset_m < (
        exact_heading_problem.initial_heading_offset_m
    )
    assert (
        recovered_problem.offset_bounds_m[1][0]
        <= recovered_problem.initial_heading_offset_m
        <= recovered_problem.offset_bounds_m[1][1]
    )
    assert recovered.points[1].x > 0.0


def test_nonforward_near_origin_knot_remains_origin_wall_evidence():
    centers = (
        Point2D(0.01058, 0.03225),
        Point2D(0.10287, -0.03345),
        Point2D(0.25052, -0.23367),
        Point2D(0.33989, -0.38546),
    )
    stations = (0.0, 0.25, 0.50, 0.676)
    segments = tuple(
        LocalMapSegment(
            station,
            center,
            Point2D(center.x, center.y + 0.9),
            Point2D(center.x, center.y - 0.9),
            0.9,
            0.9,
        )
        for station, center in zip(stations, centers)
    )
    local_map = CurrentScanLocalMap(
        segments, True, True, 7.25, "base_link"
    )
    pipeline = _pipeline()

    problem = prepare_reference_problem(
        local_map,
        pipeline._optimization_config,
        apply_width_schedule=False,
    )
    raw_segments = _raw_segments_for_problem(
        local_map, pipeline._optimization_config.minimum_point_spacing_m
    )
    left_wall, right_wall = _boundary_polylines(raw_segments)

    assert len(problem.segments) == len(raw_segments) == 4
    assert problem.segments[0].center == Point2D(0.0, 0.0)
    assert problem.segments[1].center == centers[1]
    assert raw_segments[0] is segments[0]
    assert raw_segments[1] is segments[1]
    assert left_wall[0] == segments[0].left_boundary
    assert right_wall[0] == segments[0].right_boundary


@pytest.mark.parametrize(
    "obstacle_y_m,bound_index,expected_bound_m",
    ((0.65, 1, 0.025), (-0.65, 0, -0.025)),
)
def test_raw_points_tighten_only_their_normal_side_contract_bound(
    obstacle_y_m, bound_index, expected_bound_m
):
    pipeline = _pipeline()
    wide = _local_map(count=9, left_width_m=1.2, right_width_m=1.2)
    local_map = CurrentScanLocalMap(
        wide.segments,
        True,
        True,
        wide.stamp_s,
        wide.frame_id,
        forward_obstacle_points=(Point2D(1.0, obstacle_y_m),),
    )
    raw_problem = prepare_reference_problem(
        local_map,
        pipeline._optimization_config,
        apply_width_schedule=False,
    )
    raw_segments = _raw_segments_for_problem(
        local_map, pipeline._optimization_config.minimum_point_spacing_m
    )

    constrained = _contract_constrained_problem(
        raw_problem,
        raw_segments,
        _contract(),
        local_map.forward_obstacle_points,
    )

    assert constrained.offset_bounds_m[4][bound_index] == pytest.approx(
        expected_bound_m
    )
    opposite_index = 1 - bound_index
    assert abs(constrained.offset_bounds_m[4][opposite_index]) > 0.5


def test_final_yaw_failure_retries_contract_only_qp_and_reports_mode():
    local_map = _final_yaw_clearance_regression_map()
    pipeline = _pipeline()
    paper_problem = prepare_reference_problem(
        local_map, pipeline._optimization_config
    )
    raw_segments = _raw_segments_for_problem(
        local_map, pipeline._optimization_config.minimum_point_spacing_m
    )
    paper_constrained = _contract_constrained_problem(
        paper_problem, raw_segments, _contract()
    )
    paper_optimized = MinimumCurvatureOptimizer(
        pipeline._optimization_config
    ).solve(paper_constrained)
    paper_profiled = forward_backward_speed_profile(
        paper_optimized.points,
        initial_speed_mps=0.2,
        limits=pipeline._speed_limits,
        stamp_s=local_map.stamp_s,
        frame_id="base_link",
    )

    paper_clearance_m = _measure_minimum_clearance(
        paper_profiled, raw_segments, _contract()
    )
    result = pipeline.build(local_map, initial_speed_mps=0.2)

    assert paper_clearance_m < 0.43
    assert result.diagnostics.constraint_mode == "contract_only"
    assert not result.diagnostics.schedule_applied
    assert result.trajectory.minimum_clearance_m >= 0.430001


def test_exact_gate_can_restore_with_center_anchor_trust_region(monkeypatch):
    measured_clearances = iter((0.42, 0.42, 0.44, 0.44, 0.44))
    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda *unused_arguments: next(measured_clearances),
    )

    result = _pipeline().build(
        _local_map(count=30), initial_speed_mps=0.2
    )

    assert result.diagnostics.constraint_mode == "contract_trust_region"
    assert not result.diagnostics.schedule_applied
    assert result.diagnostics.trust_region_ratio == 0.5
    assert result.trajectory.minimum_clearance_m == 0.44


def test_robust_gate_does_not_add_the_exact_contract_guard_twice(monkeypatch):
    measured_clearances = []

    def exact_robust_clearance(*unused_arguments):
        measured_clearances.append(0.48)
        return 0.48

    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        exact_robust_clearance,
    )

    result = _pipeline().build(
        _local_map(count=30), initial_speed_mps=0.2
    )

    assert result.diagnostics.constraint_mode == "paper_scheduled"
    assert result.trajectory.minimum_clearance_m == 0.48
    assert measured_clearances == [0.48]


def test_scheduled_and_contract_attempts_share_centerline_clearance_evidence(
    monkeypatch,
):
    original = (
        reference_pipeline_module._batch_directional_footprint_clearances
    )
    calls = []

    def counted(*arguments, **keywords):
        calls.append(True)
        return original(*arguments, **keywords)

    monkeypatch.setattr(
        reference_pipeline_module,
        "_batch_directional_footprint_clearances",
        counted,
    )

    _pipeline().build(_local_map(count=30), initial_speed_mps=0.2)

    assert calls == [True]


def test_centerline_clearance_uses_physical_base_link_pose_at_origin(
    monkeypatch,
):
    centers = tuple(
        Point2D(x_m, y_m)
        for x_m, y_m in (
            (0.05, -0.30),
            (0.30, -0.40),
            (0.55, -0.49),
            (0.80, -0.56),
            (1.05, -0.61),
            (1.30, -0.64),
        )
    )
    segments = tuple(
        LocalMapSegment(
            0.25 * index,
            center,
            Point2D(center.x, center.y + 0.9),
            Point2D(center.x, center.y - 0.9),
            0.9,
            0.9,
        )
        for index, center in enumerate(centers)
    )
    local_map = CurrentScanLocalMap(
        segments, True, True, 7.25, "base_link"
    )
    captured = {}

    def capture_and_stop(poses, normals, *unused_arguments, **unused_keywords):
        captured["pose"] = poses[0]
        captured["normal"] = normals[0]
        raise RuntimeError("captured physical origin")

    monkeypatch.setattr(
        reference_pipeline_module,
        "_batch_directional_footprint_clearances",
        capture_and_stop,
    )

    with pytest.raises(RuntimeError, match="captured physical origin"):
        _pipeline(maximum_speed_mps=1.0).build(
            local_map, initial_speed_mps=0.0
        )

    assert captured["pose"] == (0.0, 0.0, 0.0)
    assert captured["normal"] == Point2D(0.0, 1.0)


def test_pipeline_dominance_reduces_point_evidence_only_once(monkeypatch):
    original = (
        reference_pipeline_module._dominance_reduced_point_evidence
    )
    calls = []

    def counted(*arguments, **keywords):
        calls.append(True)
        return original(*arguments, **keywords)

    monkeypatch.setattr(
        reference_pipeline_module,
        "_dominance_reduced_point_evidence",
        counted,
    )

    _pipeline().build(_local_map(count=30), initial_speed_mps=0.2)

    assert calls == [True]


def test_clearance_context_shares_one_preparation_across_all_scan_gates(
    monkeypatch,
):
    original = (
        reference_pipeline_module._dominance_reduced_point_evidence
    )
    calls = []

    def counted(*arguments, **keywords):
        calls.append(True)
        return original(*arguments, **keywords)

    monkeypatch.setattr(
        reference_pipeline_module,
        "_dominance_reduced_point_evidence",
        counted,
    )
    local_map = _local_map(count=30)
    contract = _contract()
    context = CurrentScanClearanceContext(local_map, contract)
    pipeline = CurrentScanReferencePipeline(
        contract, ReferencePipelineConfig(maximum_speed_mps=1.0)
    )
    trajectory = pipeline.build(
        local_map,
        initial_speed_mps=0.2,
        clearance_context=context,
    ).trajectory

    validate_committed_trajectory_against_current_scan(
        trajectory, local_map, contract, context
    )
    validate_predicted_poses_against_current_scan(
        ((0.0, 0.0, 0.0), (0.05, 0.0, 0.0)),
        local_map,
        contract,
        context,
    )

    assert calls == [True]


def test_clearance_context_rejects_cross_scan_reuse_and_is_immutable():
    local_map = _local_map(count=30)
    contract = _contract()
    context = CurrentScanClearanceContext(local_map, contract)
    other_scan = replace(local_map, stamp_s=local_map.stamp_s + 0.1)

    with pytest.raises(ReferencePipelineError, match="does not belong"):
        validate_predicted_poses_against_current_scan(
            ((0.0, 0.0, 0.0), (0.05, 0.0, 0.0)),
            other_scan,
            contract,
            context,
        )
    with pytest.raises(AttributeError, match="immutable"):
        context.left_polyline = ()


def test_current_scan_context_uses_exact_observed_wall_segments_at_gate(
    monkeypatch,
):
    """Do not turn a contract-safe wall into a false collision by radius loss."""

    original = reference_pipeline_module._batch_footprint_polyline_clearance
    exact_observed_calls = []

    def counted(corners, polyline, *arguments, **keywords):
        if isinstance(
            polyline,
            reference_pipeline_module._PreparedPolylineEvidence,
        ):
            exact_observed_calls.append(True)
        return original(corners, polyline, *arguments, **keywords)

    monkeypatch.setattr(
        reference_pipeline_module,
        "_batch_footprint_polyline_clearance",
        counted,
    )

    regular = _local_map(
        count=8,
        left_width_m=0.9,
        right_width_m=0.9,
    )
    observed_left = tuple(
        Point2D(-0.20 + 0.04 * index, 0.58)
        for index in range(19)
    )
    scan = CurrentScanLocalMap(
        segments=regular.segments,
        left_directly_observed=True,
        right_directly_observed=False,
        stamp_s=regular.stamp_s,
        frame_id=regular.frame_id,
        forward_obstacle_points=observed_left,
        observed_left_boundary_points=observed_left,
    )

    measured_m = validate_predicted_poses_against_current_scan(
        ((0.0, 0.0, 0.0), (0.001, 0.0, 0.0)),
        scan,
        _contract(),
    )

    # The exact wall is 0.58 - half_width(0.145) = 0.435 m away.  The old
    # sampled-ball lower bound subtracted another 0.02 m and falsely rejected
    # this unchanged 0.43 m contract.
    assert measured_m == pytest.approx(0.435, abs=1.0e-12)
    assert exact_observed_calls


def test_current_scan_context_skips_exact_wall_when_guard_proves_gate(
    monkeypatch,
):
    regular = _local_map(
        count=8,
        left_width_m=1.2,
        right_width_m=1.2,
    )
    observed_left = tuple(
        Point2D(-0.20 + 0.04 * index, 1.0)
        for index in range(19)
    )
    scan = CurrentScanLocalMap(
        segments=regular.segments,
        left_directly_observed=True,
        right_directly_observed=False,
        stamp_s=regular.stamp_s,
        frame_id=regular.frame_id,
        forward_obstacle_points=observed_left,
        observed_left_boundary_points=observed_left,
    )
    original = reference_pipeline_module._batch_footprint_polyline_clearance
    exact_observed_calls = []

    def counted(corners, polyline, *arguments, **keywords):
        if isinstance(
            polyline,
            reference_pipeline_module._PreparedPolylineEvidence,
        ):
            exact_observed_calls.append(True)
        return original(corners, polyline, *arguments, **keywords)

    monkeypatch.setattr(
        reference_pipeline_module,
        "_batch_footprint_polyline_clearance",
        counted,
    )

    measured_m = validate_predicted_poses_against_current_scan(
        ((0.0, 0.0, 0.0), (0.001, 0.0, 0.0)),
        scan,
        _contract(),
    )

    assert measured_m >= 0.43
    assert exact_observed_calls == []


def test_exact_gate_fallback_retains_maximum_measured_clearance(monkeypatch):
    measured_clearances = iter((0.44, 0.47, 0.46, 0.45, 0.44))
    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda *unused_arguments: next(measured_clearances),
    )

    result = _pipeline().build(
        _local_map(count=30), initial_speed_mps=0.2
    )

    assert result.diagnostics.constraint_mode == "contract_only"
    assert not result.diagnostics.schedule_applied
    assert result.trajectory.minimum_clearance_m == 0.47


def test_full_failure_uses_longest_contract_safe_terminal_stop_prefix(
    monkeypatch,
):
    measured_point_counts = []

    def suffix_conflict(trajectory, *unused_arguments):
        measured_point_counts.append(len(trajectory.samples))
        return 0.42 if len(trajectory.samples) == 5 else 0.50

    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        suffix_conflict,
    )

    result = _pipeline(maximum_speed_mps=0.5).build(
        _local_map(count=5), initial_speed_mps=0.2
    )

    assert measured_point_counts == [5, 5, 5, 5, 5, 4]
    assert result.diagnostics.safe_prefix_applied
    assert result.diagnostics.point_count == 4
    assert len(result.trajectory.samples) == 4
    assert result.trajectory.samples[-1].s_m > 0.35
    assert result.trajectory.samples[-1].speed_mps == 0.0
    assert result.trajectory.minimum_clearance_m == pytest.approx(0.50)
    assert _trajectory_satisfies_tracking_contract(
        result.trajectory, _contract()
    )


def test_returning_wall_uses_current_scan_certified_terminal_recovery_arc():
    local_map = _returning_wall_recovery_regression_map()
    result = _pipeline(maximum_speed_mps=1.0).build(
        local_map, initial_speed_mps=0.432
    )

    assert result.diagnostics.reference_source == (
        "CURRENT_SCAN_CERTIFIED_RECOVERY_ARC"
    )
    assert result.diagnostics.constraint_mode == "certified_recovery_arc"
    assert result.diagnostics.optimizer_status == (
        "not_run_certified_recovery_arc"
    )
    assert result.diagnostics.optimizer_iterations == 0
    assert not result.diagnostics.optimizer_workspace_reused
    assert not result.diagnostics.schedule_applied
    assert result.diagnostics.trust_region_ratio == 0.0
    assert result.diagnostics.safe_prefix_applied
    assert result.trajectory.samples[-1].s_m > 0.35
    assert result.trajectory.samples[-1].speed_mps == 0.0
    assert max(
        sample.curvature_inv_m for sample in result.trajectory.samples
    ) < 0.0
    assert result.trajectory.minimum_clearance_m >= 0.430001
    assert _trajectory_satisfies_tracking_contract(
        result.trajectory, _contract()
    )
    assert validate_committed_trajectory_against_current_scan(
        result.trajectory, local_map, _contract()
    ) == pytest.approx(result.trajectory.minimum_clearance_m)


def test_short_measured_horizon_uses_scan_certified_recovery_after_qp_failure(
    monkeypatch,
):
    stations_m = (0.0, 0.078, 0.156)
    segments = tuple(
        LocalMapSegment(
            station_m,
            Point2D(station_m, 0.0),
            Point2D(station_m, 0.9),
            Point2D(station_m, -0.9),
            0.9,
            0.9,
        )
        for station_m in stations_m
    )
    local_map = CurrentScanLocalMap(
        segments,
        True,
        True,
        1.0,
        "base_link",
    )
    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda *unused_arguments: 0.42,
    )

    result = _pipeline(maximum_speed_mps=1.0).build(
        local_map, initial_speed_mps=0.075
    )

    assert result.diagnostics.reference_source == (
        "CURRENT_SCAN_CERTIFIED_RECOVERY_ARC"
    )
    assert result.trajectory.samples[-1].s_m > 0.35
    assert result.trajectory.samples[-1].speed_mps == 0.0
    assert result.trajectory.minimum_clearance_m >= 0.430001


def test_safe_prefix_first_tries_full_candidate_closest_to_clearance_gate(
    monkeypatch,
):
    full_clearances = iter((0.429, 0.41, 0.40, 0.39, 0.38))
    measured_point_counts = []

    def ranked_clearance(trajectory, *unused_arguments):
        measured_point_counts.append(len(trajectory.samples))
        if len(trajectory.samples) == 5:
            return next(full_clearances)
        return 0.50

    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        ranked_clearance,
    )

    result = _pipeline(maximum_speed_mps=0.5).build(
        _local_map(count=5), initial_speed_mps=0.2
    )

    assert measured_point_counts == [5, 5, 5, 5, 5, 4]
    assert result.diagnostics.constraint_mode == "paper_scheduled"
    assert result.diagnostics.safe_prefix_applied
    assert len(result.trajectory.samples) == 4


def test_safe_prefix_priority_tries_unmeasured_candidate_before_bad_full_path():
    attempts = (
        ("paper_scheduled", 0.429),
        ("contract_only", 0.420),
        ("contract_trust_region", None),
        ("contract_heading_recovery", None),
    )

    ordered = sorted(
        attempts,
        key=lambda attempt: _safe_prefix_attempt_priority(*attempt),
    )

    assert ordered == [
        ("contract_heading_recovery", None),
        ("contract_trust_region", None),
        ("paper_scheduled", 0.429),
        ("contract_only", 0.420),
    ]


@pytest.mark.parametrize(
    "total_point_count,expected",
    [
        (4, (3,)),
        (5, (4, 3)),
        (17, (16, 10, 6, 5, 3)),
        (30, (29, 16, 10, 6, 3)),
    ],
)
def test_safe_prefix_point_count_schedule_is_bounded_and_keeps_endpoints(
    total_point_count, expected
):
    counts = _bounded_strict_prefix_point_counts(total_point_count)

    assert counts == expected
    assert len(counts) <= 5
    assert counts[0] == total_point_count - 1
    assert counts[-1] == 3


def test_safe_prefix_cannot_bypass_minimum_length_or_clearance(monkeypatch):
    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda trajectory, *unused_arguments: (
            0.42 if len(trajectory.samples) == 5 else 0.50
        ),
    )
    pipeline = CurrentScanReferencePipeline(
        _contract(),
        ReferencePipelineConfig(
            maximum_speed_mps=2.0,
            minimum_safe_prefix_length_m=0.80,
        ),
    )

    with pytest.raises(ReferencePipelineError, match="final reference"):
        pipeline.build(_local_map(count=5), initial_speed_mps=0.2)

    with pytest.raises(
        ReferencePipelineError, match="minimum safe-prefix length"
    ):
        ReferencePipelineConfig(minimum_safe_prefix_length_m=0.0)


def test_three_point_failure_truncates_terminal_segment_without_dropping_knot(
    monkeypatch,
):
    full_length_m = _local_map(count=3).segments[-1].s_m

    def unsafe_full_terminal(trajectory, *unused_arguments):
        return (
            0.42
            if trajectory.samples[-1].s_m
            >= full_length_m - 1.0e-9
            else 0.50
        )

    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        unsafe_full_terminal,
    )

    result = _pipeline().build(
        _local_map(count=3), initial_speed_mps=0.2
    )

    assert result.diagnostics.safe_prefix_applied
    assert result.diagnostics.point_count == 3
    assert len(result.trajectory.samples) == 3
    assert 0.35 < result.trajectory.samples[-1].s_m < full_length_m
    assert result.trajectory.samples[-1].speed_mps == 0.0
    assert result.trajectory.minimum_clearance_m == pytest.approx(0.50)
    assert _trajectory_satisfies_tracking_contract(
        result.trajectory, _contract()
    )


def test_invalid_optional_trust_regions_cannot_erase_safe_prefix(
    monkeypatch,
):
    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda trajectory, *unused_arguments: (
            0.42 if len(trajectory.samples) == 5 else 0.50
        ),
    )
    monkeypatch.setattr(
        reference_pipeline_module,
        "_anchor_trust_region_problem",
        lambda *unused_arguments: (_ for _ in ()).throw(
            ReferencePipelineError("optional trust region is invalid")
        ),
    )

    result = _pipeline().build(
        _local_map(count=5), initial_speed_mps=0.2
    )

    assert result.diagnostics.safe_prefix_applied
    assert len(result.trajectory.samples) == 4
    assert result.trajectory.minimum_clearance_m == pytest.approx(0.50)


def _trajectory_from_xy_curvature(points, curvature_inv_m=0.0):
    samples = []
    station_m = 0.0
    for index, (x_m, y_m) in enumerate(points):
        if index:
            previous_x_m, previous_y_m = points[index - 1]
            station_m += math.hypot(
                x_m - previous_x_m, y_m - previous_y_m
            )
        samples.append(
            TrajectorySample(
                station_m,
                x_m,
                y_m,
                0.0,
                (
                    curvature_inv_m[index]
                    if isinstance(curvature_inv_m, tuple)
                    else curvature_inv_m
                ),
                0.2,
            )
        )
    return Trajectory(tuple(samples), 0.5, 0.0, 7.25, "base_link")


def test_tracking_contract_rejects_self_intersection_and_excess_curvature():
    self_intersecting = _trajectory_from_xy_curvature(
        ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0))
    )
    over_curved = _trajectory_from_xy_curvature(
        ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)),
        curvature_inv_m=_contract().maximum_curvature_inv_m + 0.01,
    )
    excessive_curvature_rate = _trajectory_from_xy_curvature(
        ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)),
        curvature_inv_m=(0.0, 1.6, 1.6),
    )
    trackable = _trajectory_from_xy_curvature(
        ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0))
    )
    inconsistent_station = Trajectory(
        (
            trackable.samples[0],
            TrajectorySample(0.6, 0.5, 0.0, 0.0, 0.0, 0.2),
            TrajectorySample(1.2, 1.0, 0.0, 0.0, 0.0, 0.2),
        ),
        0.5,
        0.0,
        7.25,
        "base_link",
    )

    assert not _trajectory_satisfies_tracking_contract(
        self_intersecting, _contract()
    )
    assert not _trajectory_satisfies_tracking_contract(
        over_curved, _contract()
    )
    assert not _trajectory_satisfies_tracking_contract(
        excessive_curvature_rate, _contract()
    )
    assert not _trajectory_satisfies_tracking_contract(
        inconsistent_station, _contract()
    )
    assert _trajectory_satisfies_tracking_contract(trackable, _contract())


def test_all_exact_clearance_retries_unsafe_still_fail_closed(monkeypatch):
    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda *unused_arguments: 0.42,
    )

    with pytest.raises(ReferencePipelineError, match="final reference"):
        _pipeline().build(_local_map(count=30), initial_speed_mps=0.2)


@pytest.mark.parametrize(
    "count,expected_section",
    [
        (9, "turning"),
        (10, "near_turn"),
        (29, "near_turn"),
        (30, "long_straight"),
    ],
)
def test_point_count_ties_follow_the_frozen_paper_policy(
    count, expected_section
):
    result = _pipeline().build(
        _local_map(count=count, curve_sign=0.35),
        initial_speed_mps=0.2,
    )

    assert result.diagnostics.point_count == count
    assert result.diagnostics.section == expected_section
    assert result.diagnostics.reference_source == "MINIMUM_CURVATURE_QP"


def _phase_shifted_arc_local_map():
    radius_m = 3.0
    step_m = 0.25
    angle_step_rad = step_m / radius_m
    phase_steps = 4
    segments = []
    for index in range(20):
        angle = index * angle_step_rad
        center = Point2D(
            radius_m * math.sin(angle),
            radius_m * (1.0 - math.cos(angle)),
        )
        left_angle = angle + phase_steps * angle_step_rad
        right_angle = angle - phase_steps * angle_step_rad
        left = Point2D(
            (radius_m - 0.9) * math.sin(left_angle),
            radius_m - (radius_m - 0.9) * math.cos(left_angle),
        )
        right = Point2D(
            (radius_m + 0.9) * math.sin(right_angle),
            radius_m - (radius_m + 0.9) * math.cos(right_angle),
        )
        segments.append(
            LocalMapSegment(
                s_m=index * step_m,
                center=center,
                left_boundary=left,
                right_boundary=right,
                left_width_m=math.hypot(
                    left.x - center.x, left.y - center.y
                ),
                right_width_m=math.hypot(
                    right.x - center.x, right.y - center.y
                ),
            )
        )
    return CurrentScanLocalMap(
        tuple(segments), True, True, 7.25, "base_link"
    )


def test_phase_shifted_bend_uses_complete_wall_polylines():
    result = _pipeline().build(
        _phase_shifted_arc_local_map(), initial_speed_mps=0.2
    )

    assert result.diagnostics.section == "near_turn"
    assert result.diagnostics.reference_source == "MINIMUM_CURVATURE_QP"
    assert result.trajectory.minimum_clearance_m >= 0.43


def test_rectangular_front_corner_cannot_hide_behind_half_width_clearance():
    inverse_sqrt_two = 1.0 / math.sqrt(2.0)
    normal = Point2D(inverse_sqrt_two, inverse_sqrt_two)
    tangent = Point2D(-inverse_sqrt_two, inverse_sqrt_two)
    wall_center = Point2D(0.68 * normal.x, 0.68 * normal.y)
    wall = (
        Point2D(wall_center.x - tangent.x, wall_center.y - tangent.y),
        Point2D(wall_center.x + tangent.x, wall_center.y + tangent.y),
    )
    center_distance_m = 0.68
    old_half_width_clearance_m = center_distance_m - 0.5 * _contract().width_m
    corners = _footprint_corners(
        0.0, 0.0, 0.0, _contract().length_m, _contract().width_m
    )
    footprint_clearance_m = _footprint_to_polyline_distance(corners, wall)

    assert old_half_width_clearance_m > 0.43
    assert footprint_clearance_m < 0.43


@pytest.mark.parametrize(
    "wall",
    (
        (Point2D(-1.0, 0.7), Point2D(2.0, 0.7)),
        (Point2D(0.0, -1.0), Point2D(0.0, 1.0)),
        (
            Point2D(-0.1, -0.1),
            Point2D(0.1, -0.1),
            Point2D(0.1, 0.1),
        ),
        (Point2D(-1.0, -1.0), Point2D(2.0, 1.5)),
    ),
)
def test_batched_polyline_clearance_matches_scalar_exact_geometry(wall):
    poses = ((0.0, 0.0, 0.0), (0.8, -0.2, 0.4), (1.4, 0.5, -0.7))
    corners = tuple(
        _footprint_corners(
            x_m,
            y_m,
            yaw_rad,
            _contract().length_m,
            _contract().width_m,
        )
        for x_m, y_m, yaw_rad in poses
    )

    measured = _batch_footprint_polyline_clearance(
        np.asarray(
            tuple(
                tuple((point.x, point.y) for point in footprint)
                for footprint in corners
            ),
            dtype=float,
        ),
        wall,
    )
    expected = tuple(
        min(
            _footprint_to_polyline_distance(footprint, wall),
            min(
                _point_to_footprint_distance(
                    point,
                    x_m,
                    y_m,
                    yaw_rad,
                    _contract().length_m,
                    _contract().width_m,
                )
                for point in wall
            ),
        )
        for footprint, (x_m, y_m, yaw_rad) in zip(corners, poses)
    )

    assert measured == pytest.approx(expected, abs=1.0e-12)


def test_batched_polyline_relevance_pruning_preserves_combined_minimum():
    poses = ((0.0, 0.0, 0.0), (1.2, -0.3, 0.4))
    corners = np.asarray(
        tuple(
            tuple(
                (point.x, point.y)
                for point in _footprint_corners(
                    x_m,
                    y_m,
                    yaw_rad,
                    _contract().length_m,
                    _contract().width_m,
                )
            )
            for x_m, y_m, yaw_rad in poses
        ),
        dtype=float,
    )
    wall = tuple(
        Point2D(-8.0 + 0.04 * index, 0.75 + 0.03 * math.sin(index))
        for index in range(401)
    )
    exact = _batch_footprint_polyline_clearance(corners, wall)
    existing_upper = exact + np.asarray((0.05, 0.08))
    pruned = _batch_footprint_polyline_clearance(
        corners, wall, existing_upper
    )

    assert np.minimum(existing_upper, pruned) == pytest.approx(
        exact, abs=1.0e-12
    )


def test_batched_point_prefilter_preserves_exact_guarded_clearance():
    poses = ((0.0, 0.0, 0.0), (0.8, -0.2, 0.4))
    left_wall = (Point2D(-1.0, 2.0), Point2D(3.0, 2.0))
    right_wall = (Point2D(-1.0, -2.0), Point2D(3.0, -2.0))
    raw_points = (
        Point2D(0.55, 0.50),
        Point2D(100.0, 100.0),
    )
    guarded_points = (Point2D(1.0, -0.75),)
    guarded_radii_m = (0.03,)

    measured = _batch_footprint_clearances(
        poses,
        left_wall,
        right_wall,
        raw_points,
        _contract().length_m,
        _contract().width_m,
        guarded_points,
        guarded_radii_m,
    )
    expected = []
    for x_m, y_m, yaw_rad in poses:
        footprint = _footprint_corners(
            x_m,
            y_m,
            yaw_rad,
            _contract().length_m,
            _contract().width_m,
        )
        expected.append(
            min(
                _footprint_to_polyline_distance(footprint, left_wall),
                _footprint_to_polyline_distance(footprint, right_wall),
                *(
                    _point_to_footprint_distance(
                        point,
                        x_m,
                        y_m,
                        yaw_rad,
                        _contract().length_m,
                        _contract().width_m,
                    )
                    for point in raw_points
                ),
                _point_to_footprint_distance(
                    guarded_points[0],
                    x_m,
                    y_m,
                    yaw_rad,
                    _contract().length_m,
                    _contract().width_m,
                )
                - guarded_radii_m[0],
            )
        )

    assert measured == pytest.approx(expected, abs=1.0e-12)


def test_unselected_current_scan_endpoint_blocks_an_otherwise_wide_corridor():
    wide = _local_map(count=20, left_width_m=1.2, right_width_m=1.2)
    obstructed = CurrentScanLocalMap(
        wide.segments,
        wide.left_directly_observed,
        wide.right_directly_observed,
        wide.stamp_s,
        wide.frame_id,
        forward_obstacle_points=(Point2D(0.30, 0.0),),
    )

    with pytest.raises(ReferencePipelineError, match="clearance"):
        _pipeline().build(obstructed, initial_speed_mps=0.0)


def test_near_rear_in_fov_return_blocks_pipeline_but_not_corridor_extraction():
    scan, near_rear, outside_fov = _straight_scan_with_near_rear_return()
    geometry_config = ScanGeometryConfig()

    local_map = extract_current_scan_local_map(scan, geometry_config)

    assert all(
        segment.center.x >= geometry_config.minimum_forward_x_m
        for segment in local_map.segments
    )
    assert any(
        math.hypot(point.x - near_rear.x, point.y - near_rear.y) < 0.01
        for point in local_map.forward_obstacle_points
    )
    assert not any(
        math.hypot(point.x - outside_fov.x, point.y - outside_fov.y) < 0.01
        for point in local_map.forward_obstacle_points
    )
    with pytest.raises(ReferencePipelineError, match="clearance"):
        _pipeline().build(local_map, initial_speed_mps=0.2)


def test_transported_commit_is_rechecked_against_new_raw_scan_endpoint():
    wide = _local_map(count=20, left_width_m=1.2, right_width_m=1.2)
    committed = _pipeline().build(
        wide, initial_speed_mps=0.5
    ).trajectory
    next_scan = CurrentScanLocalMap(
        wide.segments,
        wide.left_directly_observed,
        wide.right_directly_observed,
        wide.stamp_s + 0.1,
        wide.frame_id,
        forward_obstacle_points=(Point2D(1.0, 0.0),),
    )

    with pytest.raises(
        ReferencePipelineError, match="current-scan clearance"
    ):
        validate_committed_trajectory_against_current_scan(
            committed, next_scan, _contract()
        )


def test_observed_wall_segment_remains_authoritative_after_smoothing():
    wide = _local_map(count=20, left_width_m=1.2, right_width_m=1.2)
    committed = _pipeline().build(
        wide, initial_speed_mps=0.5
    ).trajectory
    endpoints = (Point2D(1.0, -0.8), Point2D(1.0, 0.8))
    endpoint_only = CurrentScanLocalMap(
        wide.segments,
        True,
        False,
        wide.stamp_s + 0.1,
        wide.frame_id,
        forward_obstacle_points=endpoints,
    )
    observed_segment = CurrentScanLocalMap(
        wide.segments,
        True,
        False,
        wide.stamp_s + 0.1,
        wide.frame_id,
        forward_obstacle_points=endpoints,
        observed_left_boundary_points=endpoints,
    )

    # The two endpoints are individually far from the vehicle path, while
    # the directly observed wall segment between them crosses it.  Keeping
    # the unfiltered polyline as authority must therefore be strictly more
    # conservative than raw endpoints alone.
    assert validate_committed_trajectory_against_current_scan(
        committed, endpoint_only, _contract()
    ) >= _contract().minimum_footprint_clearance_m
    with pytest.raises(
        ReferencePipelineError, match="current-scan clearance"
    ):
        validate_committed_trajectory_against_current_scan(
            committed, observed_segment, _contract()
        )
    with pytest.raises(ReferencePipelineError, match="clearance"):
        _pipeline().build(observed_segment, initial_speed_mps=0.5)


def test_inferred_wall_is_a_planning_bound_not_collision_evidence():
    wide = _local_map(count=20, left_width_m=1.2, right_width_m=1.2)
    committed = _pipeline().build(
        wide, initial_speed_mps=0.5
    ).trajectory
    virtual_wall_segments = tuple(
        LocalMapSegment(
            segment.s_m,
            segment.center,
            segment.left_boundary,
            Point2D(segment.center.x, 0.01),
            segment.left_width_m,
            0.01,
        )
        for segment in wide.segments
    )
    inferred = CurrentScanLocalMap(
        virtual_wall_segments,
        True,
        False,
        wide.stamp_s + 0.1,
        wide.frame_id,
    )
    directly_observed = CurrentScanLocalMap(
        virtual_wall_segments,
        True,
        True,
        wide.stamp_s + 0.1,
        wide.frame_id,
    )

    assert validate_committed_trajectory_against_current_scan(
        committed, inferred, _contract()
    ) >= _contract().minimum_footprint_clearance_m
    with pytest.raises(
        ReferencePipelineError, match="current-scan clearance"
    ):
        validate_committed_trajectory_against_current_scan(
            committed, directly_observed, _contract()
        )


def test_observed_wall_densification_covers_segments_without_joining_sides():
    left = (
        Point2D(0.0, 1.0),
        Point2D(0.12, 1.0),
        Point2D(0.12, 1.08),
    )
    right = (Point2D(10.0, -1.0), Point2D(10.06, -1.0))

    points, guards_m = _densified_observed_boundary_points(
        left, right, 0.05
    )

    assert len(points) == len(guards_m)
    assert max(guards_m) <= 0.025000002
    assert not any(0.12 < point.x < 10.0 for point in points)
    for polyline in (left, right):
        for start, end in zip(polyline, polyline[1:]):
            for step in range(101):
                fraction = step / 100.0
                wall_point = Point2D(
                    start.x + fraction * (end.x - start.x),
                    start.y + fraction * (end.y - start.y),
                )
                assert any(
                    math.hypot(
                        wall_point.x - sample.x,
                        wall_point.y - sample.y,
                    )
                    <= guard_m + 1.0e-12
                    for sample, guard_m in zip(points, guards_m)
                )


def test_guarded_wall_points_lower_bound_continuous_polyline_clearance():
    observed = (
        Point2D(0.4, -0.9),
        Point2D(0.8, 0.0),
        Point2D(1.2, 0.9),
    )
    points, guards_m = _densified_observed_boundary_points(
        observed, (), 0.05
    )
    poses = (
        (0.0, 0.0, 0.0),
        (0.25, 0.1, 0.2),
        (0.5, -0.1, -0.3),
    )
    far_left = (Point2D(-10.0, 10.0), Point2D(10.0, 10.0))
    far_right = (Point2D(-10.0, -10.0), Point2D(10.0, -10.0))

    guarded = _batch_footprint_clearances(
        poses,
        far_left,
        far_right,
        (),
        _contract().length_m,
        _contract().width_m,
        points,
        guards_m,
    )
    exact = tuple(
        _footprint_to_polyline_distance(
            _footprint_corners(
                x_m,
                y_m,
                yaw_rad,
                _contract().length_m,
                _contract().width_m,
            ),
            observed,
        )
        for x_m, y_m, yaw_rad in poses
    )

    assert np.all(guarded <= np.asarray(exact) + 1.0e-12)


def test_duplicate_point_evidence_retains_only_the_dominating_guard():
    duplicate = Point2D(0.6, 0.3)
    other = Point2D(1.2, -0.4)

    points, guards_m = _dominance_reduced_point_evidence(
        (duplicate, other),
        (duplicate, duplicate),
        (0.01, 0.04),
    )

    assert points == (duplicate, other)
    assert guards_m == pytest.approx((0.04, 0.0))


def test_dominance_reduction_cannot_increase_footprint_clearance():
    duplicate = Point2D(0.4, 0.3)
    far_left = (Point2D(-10.0, 10.0), Point2D(10.0, 10.0))
    far_right = (Point2D(-10.0, -10.0), Point2D(10.0, -10.0))
    poses = ((0.0, 0.0, 0.0),)

    raw_only = _batch_footprint_clearances(
        poses,
        far_left,
        far_right,
        (duplicate,),
        _contract().length_m,
        _contract().width_m,
    )
    raw_and_guarded = _batch_footprint_clearances(
        poses,
        far_left,
        far_right,
        (duplicate,),
        _contract().length_m,
        _contract().width_m,
        (duplicate,),
        (0.03,),
    )
    guarded_only = _batch_footprint_clearances(
        poses,
        far_left,
        far_right,
        (),
        _contract().length_m,
        _contract().width_m,
        (duplicate,),
        (0.03,),
    )

    assert raw_and_guarded == pytest.approx(guarded_only)
    assert np.all(raw_and_guarded <= raw_only)


def test_guard_radius_keeps_cross_normal_evidence_on_both_sides():
    far_left = (Point2D(-10.0, 10.0), Point2D(10.0, 10.0))
    far_right = (Point2D(-10.0, -10.0), Point2D(10.0, -10.0))

    left_clearance, right_clearance = (
        _batch_directional_footprint_clearances(
            ((0.0, 0.0, 0.0),),
            (Point2D(0.0, 1.0),),
            far_left,
            far_right,
            (),
            _contract().length_m,
            _contract().width_m,
            (Point2D(1.0, -0.01),),
            (0.02,),
        )
    )

    assert left_clearance[0] < 1.0
    assert right_clearance[0] < 1.0


def test_current_scan_recheck_ignores_commit_samples_behind_vehicle():
    wide = _local_map(count=20, left_width_m=1.2, right_width_m=1.2)
    committed = _pipeline().build(
        wide, initial_speed_mps=0.5
    ).trajectory
    # The raw point is behind the current vehicle and near only an old sample;
    # the current and forward footprint remain clear.
    next_scan = CurrentScanLocalMap(
        wide.segments,
        wide.left_directly_observed,
        wide.right_directly_observed,
        wide.stamp_s + 0.1,
        wide.frame_id,
        forward_obstacle_points=(Point2D(-1.0, 0.0),),
    )

    assert validate_committed_trajectory_against_current_scan(
        committed, next_scan, _contract()
    ) >= _contract().minimum_footprint_clearance_m


@pytest.mark.parametrize("count", (9, 20, 30))
def test_narrow_corridor_is_rejected_instead_of_claiming_contract_clearance(
    count
):
    with pytest.raises(ReferencePipelineError, match="clearance"):
        _pipeline().build(
            _local_map(
                count=count,
                curve_sign=0.2,
                left_width_m=0.50,
                right_width_m=0.50,
            ),
            initial_speed_mps=0.2,
        )


def test_reported_clearance_uses_asymmetric_corridor_not_threshold():
    result = _pipeline().build(
        _local_map(
            count=9,
            left_width_m=0.82,
            right_width_m=0.74,
        ),
        initial_speed_mps=0.2,
    )
    measured = 0.74 - 0.5 * _contract().width_m

    assert measured > _contract().minimum_footprint_clearance_m
    assert result.trajectory.minimum_clearance_m == pytest.approx(measured)
    assert result.trajectory.minimum_clearance_m != pytest.approx(0.43)


def test_speed_profile_obeys_speed_lateral_and_longitudinal_limits():
    contract = _contract()
    maximum_speed_mps = 1.7
    result = _pipeline(maximum_speed_mps).build(
        _local_map(count=30, curve_sign=1.0),
        initial_speed_mps=0.0,
        terminal_speed_mps=0.35,
    )
    samples = result.trajectory.samples

    assert samples[0].speed_mps == pytest.approx(0.0)
    assert samples[-1].speed_mps <= 0.35 + 1.0e-12
    assert all(
        0.0 <= sample.speed_mps <= maximum_speed_mps + 1.0e-12
        for sample in samples
    )
    assert all(
        sample.speed_mps * sample.speed_mps
        * abs(sample.curvature_inv_m)
        <= contract.maximum_lateral_acceleration_mps2 + 1.0e-9
        for sample in samples
    )
    for previous, current in zip(samples, samples[1:]):
        distance_m = current.s_m - previous.s_m
        assert (
            current.speed_mps * current.speed_mps
            - previous.speed_mps * previous.speed_mps
            <= 2.0
            * contract.maximum_acceleration_mps2
            * distance_m
            + 1.0e-9
        )
        assert (
            previous.speed_mps * previous.speed_mps
            - current.speed_mps * current.speed_mps
            <= 2.0
            * contract.conservative_brake_deceleration_mps2
            * distance_m
            + 1.0e-9
        )


def test_same_sized_optimized_frames_reuse_the_persistent_workspace():
    pipeline = _pipeline()
    first = pipeline.build(
        _local_map(count=20, curve_sign=1.0), initial_speed_mps=0.2
    )
    second = pipeline.build(
        _local_map(count=20, curve_sign=-1.0), initial_speed_mps=0.2
    )

    assert not first.diagnostics.optimizer_workspace_reused
    assert second.diagnostics.optimizer_workspace_reused
    assert pipeline.optimizer_workspace_setup_count == 1


@pytest.mark.parametrize("bad_speed", (-0.1, math.nan, math.inf, True))
def test_invalid_initial_speed_fails_closed(bad_speed):
    with pytest.raises(ReferencePipelineError):
        _pipeline().build(_local_map(), initial_speed_mps=bad_speed)


def test_wrong_frame_and_non_contract_speed_configuration_fail_closed():
    with pytest.raises(ReferencePipelineError, match="base_link"):
        _pipeline().build(
            _local_map(frame_id="laser"), initial_speed_mps=0.2
        )

    with pytest.raises(ReferencePipelineError, match="vehicle contract"):
        CurrentScanReferencePipeline(
            _contract(), ReferencePipelineConfig(maximum_speed_mps=5.1)
        )


def test_source_is_ros_free_python38_and_has_no_oracle_import():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "vda_rhp_core"
        / "reference_pipeline.py"
    )
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path), feature_version=8)
    forbidden_ros_roots = {
        "ackermann_msgs",
        "geometry_msgs",
        "nav_msgs",
        "rclpy",
        "sensor_msgs",
        "tf2_ros",
        "vda_rhp_msgs",
    }
    forbidden_oracle_roots = {
        "trajectory_planning_helpers",
        "quadprog",
        "hpipm",
        "casadi",
        "cvxpy",
    }
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(
                alias.name.split(".", 1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    assert not (imported_roots & forbidden_ros_roots)
    assert not (imported_roots & forbidden_oracle_roots)
