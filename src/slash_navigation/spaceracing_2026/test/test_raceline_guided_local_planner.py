import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.raceline_guided_local_planner import (  # noqa: E402
    ClosedRaceline,
    CommitManager,
    LocalTrajectoryCandidate,
    MapDistanceField,
    PlannerConfig,
    RacelineGuidedLocalPlanner,
    RejectionReason,
    track_candidate,
)


def circle_raceline(radius=8.0, count=160):
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    ds = 2.0 * math.pi * radius / count
    return ClosedRaceline.from_dict(
        {
            "s": np.arange(count, dtype=float) * ds,
            "x": x,
            "y": y,
            "yaw": theta + math.pi / 2.0,
            "curvature": np.full(count, 1.0 / radius),
            "left_clearance": np.full(count, 2.0),
            "right_clearance": np.full(count, 2.0),
            "length": 2.0 * math.pi * radius,
        }
    )


def straight_raceline(length=20.0, count=201):
    x = np.linspace(0.0, length, count)
    return ClosedRaceline.from_dict(
        {
            "s": x.copy(),
            "x": x,
            "y": np.zeros_like(x),
            "yaw": np.zeros_like(x),
            "curvature": np.zeros_like(x),
            "left_clearance": np.full_like(x, 2.0),
            "right_clearance": np.full_like(x, 2.0),
            "length": length + (x[1] - x[0]),
        }
    )


def free_field(value=10.0, size=400, resolution=0.1):
    return MapDistanceField(
        distance=np.full((size, size), value, dtype=float),
        resolution=resolution,
        origin_x=-10.0,
        origin_y=-10.0,
    )


def test_map_distance_field_bilinearly_interpolates_cell_centers():
    field = MapDistanceField(
        distance=np.asarray([[0.0, 1.0], [2.0, 3.0]]),
        resolution=1.0,
        origin_x=0.0,
        origin_y=0.0,
    )

    values, inside = field.sample(np.asarray([[1.0, 1.0]]))

    assert inside.tolist() == [True]
    assert math.isclose(values[0], 1.5, abs_tol=1e-9)


def enabled_config(**overrides):
    config = PlannerConfig(enabled=True)
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def straight_planner(**overrides):
    return RacelineGuidedLocalPlanner(straight_raceline(), enabled_config(**overrides))


def generate(planner, pose=(1.0, 0.0, 0.0), speed=2.0, steering=0.0, field=None, scan=None):
    projection = planner.project_pose(*pose)
    return planner.generate_candidates(
        projection=projection,
        pose=pose,
        speed=speed,
        current_steering=steering,
        map_field=field or free_field(),
        scan_points_vehicle=np.empty((0, 2)) if scan is None else np.asarray(scan, dtype=float),
    )


def first_feasible(planner=None):
    planner = planner or straight_planner()
    return next(candidate for candidate in generate(planner) if candidate.feasible)


def test_closed_raceline_nearest_projection_is_correct():
    planner = RacelineGuidedLocalPlanner(circle_raceline(), enabled_config())

    projection = planner.project_pose(8.1, 0.05, math.pi / 2.0)

    assert projection.valid
    assert projection.nearest_index in {0, 1, 159}
    assert abs(projection.cross_track_error) < 0.2


def test_raceline_heading_rotated_from_xy_tangent_is_reconstructed():
    x = np.linspace(0.0, 10.0, 101)
    raceline = ClosedRaceline.from_dict(
        {
            "s": x,
            "x": x,
            "y": np.zeros_like(x),
            "yaw": np.full_like(x, math.pi / 2.0),
            "curvature": np.zeros_like(x),
            "length": 10.1,
        }
    )

    assert abs(float(np.median(raceline.yaw))) < 1e-6


def test_closed_loop_progress_is_continuous_across_finish_line():
    planner = RacelineGuidedLocalPlanner(circle_raceline(), enabled_config())
    first = planner.project_pose(7.99, -0.30, math.pi / 2.0 - 0.04)
    second = planner.project_pose(8.00, 0.10, math.pi / 2.0 + 0.02)

    assert first.valid and second.valid
    assert second.progress_unwrapped_m > first.progress_unwrapped_m
    assert second.progress_unwrapped_m - first.progress_unwrapped_m < 1.0


def test_left_and_right_offsets_follow_raceline_normal():
    planner = straight_planner()
    projection = planner.project_pose(1.0, 0.0, 0.0)

    left = planner.target_state(projection, 3.5, 0.16)
    right = planner.target_state(projection, 3.5, -0.16)

    assert math.isclose(left.y, 0.16, abs_tol=1e-6)
    assert math.isclose(right.y, -0.16, abs_tol=1e-6)


def test_multiple_lookaheads_and_offsets_generate_expected_candidate_count():
    candidates = generate(straight_planner())

    assert len(candidates) == 4 * 5
    assert {candidate.lookahead_m for candidate in candidates} == {2.0, 3.5, 5.0, 7.0}
    assert {candidate.lateral_offset_m for candidate in candidates} == {-0.16, -0.08, 0.0, 0.08, 0.16}


def test_generated_trajectory_starts_continuously_at_vehicle_pose():
    candidate = first_feasible()
    start = candidate.points[0]

    assert math.isclose(start.x_vehicle, 0.0, abs_tol=1e-9)
    assert math.isclose(start.y_vehicle, 0.0, abs_tol=1e-9)
    assert math.isclose(start.yaw_vehicle, 0.0, abs_tol=1e-9)


def test_generated_trajectory_terminal_heading_matches_reference():
    candidate = first_feasible()

    assert abs(candidate.terminal_heading_error) < 0.08


def test_unreachable_lateral_target_is_rejected():
    planner = straight_planner(max_lateral_accel=0.15, lookaheads=(2.0,), offsets=(0.16,))
    candidate = generate(planner, speed=5.0)[0]

    assert not candidate.feasible
    assert candidate.rejection_reason == RejectionReason.TERMINAL_LATERAL_UNREACHABLE.value


def test_curvature_limit_rejects_candidate():
    planner = straight_planner(max_steering_angle=0.01, lookaheads=(2.0,), offsets=(0.16,))
    candidate = generate(planner, speed=1.0)[0]

    assert not candidate.feasible
    assert candidate.rejection_reason == RejectionReason.CURVATURE_LIMIT.value


def test_curvature_rate_limit_rejects_candidate():
    planner = straight_planner(max_curvature_rate=1e-4, lookaheads=(3.5,), offsets=(0.08,))
    candidate = generate(planner, speed=1.0)[0]

    assert not candidate.feasible
    assert candidate.rejection_reason == RejectionReason.CURVATURE_RATE_LIMIT.value


def test_footprint_outside_map_is_rejected():
    field = MapDistanceField(np.full((20, 20), 10.0), 0.1, 0.0, 0.0)
    planner = straight_planner(lookaheads=(2.0,), offsets=(0.0,))
    candidate = generate(planner, pose=(1.8, 0.05, 0.0), field=field)[0]

    assert not candidate.feasible
    assert candidate.rejection_reason == RejectionReason.MAP_BOUNDARY.value


def test_map_clearance_below_hard_0p43_is_rejected():
    planner = straight_planner(lookaheads=(2.0,), offsets=(0.0,))
    candidate = generate(planner, field=free_field(value=0.42))[0]

    assert not candidate.feasible
    assert candidate.rejection_reason == RejectionReason.MAP_CLEARANCE.value
    assert candidate.min_clearance_m < 0.43


def test_scan_obstacle_entering_swept_footprint_rejects_candidate():
    planner = straight_planner(lookaheads=(2.0,), offsets=(0.0,))
    candidate = generate(planner, scan=[[1.0, 0.0]])[0]

    assert not candidate.feasible
    assert candidate.rejection_reason == RejectionReason.SCAN_COLLISION.value
    assert candidate.closest_obstacle_point is not None


def test_empty_scan_does_not_reject_all_candidates():
    candidates = generate(straight_planner())

    assert any(candidate.feasible for candidate in candidates)


def test_unsafe_reference_target_is_minimally_projected_to_map_safe_normal_offset():
    distance = np.zeros((240, 240), dtype=float)
    origin = -6.0
    resolution = 0.05
    row_y = origin + np.arange(distance.shape[0]) * resolution
    distance[row_y > 0.80, :] = 2.0
    field = MapDistanceField(distance, resolution, origin, origin)
    planner = straight_planner(
        lookaheads=(2.0,),
        offsets=(0.0,),
        max_lateral_accel=20.0,
    )

    candidate = generate(
        planner,
        pose=(1.0, 1.0, 0.0),
        speed=1.0,
        field=field,
    )[0]

    assert candidate.lateral_offset_m > 0.9
    assert candidate.rejection_reason != RejectionReason.MAP_CLEARANCE.value


def test_constrained_corridor_smoothing_stays_inside_bounds_and_reduces_roughness():
    planner = straight_planner()
    lower = np.asarray([0.00, 0.18, 0.28, 0.22, 0.05, -0.18, -0.30])
    upper = np.asarray([0.55, 0.60, 0.62, 0.58, 0.45, 0.30, 0.20])
    pointwise = np.clip(np.zeros(lower.size), lower, upper)

    smoothed = planner._smooth_offset_in_corridor(
        lower,
        upper,
        current_offset=0.0,
        requested_offset=0.0,
    )

    assert np.all(smoothed >= lower - 1e-9)
    assert np.all(smoothed <= upper + 1e-9)
    assert math.isclose(smoothed[0], 0.0, abs_tol=1e-9)
    assert np.linalg.norm(np.diff(smoothed, n=2)) < np.linalg.norm(np.diff(pointwise, n=2))


def test_constrained_corridor_smoothing_has_zero_endpoint_lateral_slope():
    planner = straight_planner()
    lower = np.full(21, -0.50)
    upper = np.full(21, 0.50)

    smoothed = planner._smooth_offset_in_corridor(
        lower,
        upper,
        current_offset=0.0,
        requested_offset=0.16,
    )

    assert math.isclose(smoothed[1], smoothed[0], abs_tol=1e-9)
    assert math.isclose(smoothed[-2], smoothed[-1], abs_tol=1e-9)


def test_constrained_corridor_smoothing_matches_initial_heading_slope():
    planner = straight_planner()
    lower = np.full(21, -0.50)
    upper = np.full(21, 0.50)
    heading_error = 0.20
    sample_spacing = 0.10

    smoothed = planner._smooth_offset_in_corridor(
        lower,
        upper,
        current_offset=0.0,
        requested_offset=0.16,
        initial_heading_error=heading_error,
        sample_spacing=sample_spacing,
    )

    expected_step = math.tan(heading_error) * sample_spacing
    assert math.isclose(smoothed[1] - smoothed[0], expected_step, abs_tol=1e-9)


def test_constrained_corridor_smoothing_enforces_reachability_differences():
    planner = straight_planner()
    lower = np.asarray([
        -0.715, -0.675, -0.615, -0.575, -0.515, -0.475, -0.415,
        -0.355, -0.315, -0.255, -0.195, -0.115, -0.055, 0.005,
        0.085, 0.165, 0.225, 0.305, 0.365, 0.405, 0.465,
    ])
    upper = np.asarray([
        -0.025, 0.015, 0.075, 0.115, 0.155, 0.215, 0.255,
        0.315, 0.375, 0.415, 0.495, 0.555, 0.635, 0.715,
        0.775, 0.855, 0.915, 0.995, 0.995, 0.995, 0.995,
    ])
    spacing = 0.10

    smoothed = planner._smooth_offset_in_corridor(
        lower,
        upper,
        current_offset=-0.25,
        requested_offset=0.0,
        initial_heading_error=0.2766,
        sample_spacing=spacing,
    )

    curvature_step_limit = (
        math.tan(planner.config.max_steering_angle)
        / planner.config.wheelbase
        * spacing ** 2
    )
    curvature_rate_step_limit = planner.config.max_curvature_rate * spacing ** 3
    assert np.max(np.abs(np.diff(smoothed, n=2))) <= curvature_step_limit + 1e-8
    assert np.max(np.abs(np.diff(smoothed, n=3))) <= curvature_rate_step_limit + 1e-8


def test_single_better_frame_does_not_switch_committed_trajectory():
    current = replace(first_feasible(), candidate_id=1, cost=1.0)
    better = replace(first_feasible(), candidate_id=2, cost=0.5)
    manager = CommitManager(enabled_config(switch_confirm_frames=4, commit_time_s=0.0))
    manager.update([current], now_s=0.0)

    result = manager.update([current, better], now_s=1.0)

    assert result.candidate.candidate_id == 1
    assert not result.switched


def test_committed_candidate_holds_global_geometry_not_only_candidate_id():
    original = replace(first_feasible(), candidate_id=1, cost=1.0)
    regenerated = replace(
        original,
        points=tuple(
            replace(point, x_map=point.x_map + 1.0)
            for point in original.points
        ),
    )
    manager = CommitManager(enabled_config(commit_time_s=0.4))
    manager.update([original], now_s=0.0)

    held = manager.update([regenerated], now_s=0.1)

    assert not held.switched
    assert held.candidate.points[-1].x_map == original.points[-1].x_map


def test_consistently_better_candidate_switches_after_confirm_frames():
    current = replace(first_feasible(), candidate_id=1, cost=1.0)
    better = replace(first_feasible(), candidate_id=2, cost=0.5)
    manager = CommitManager(enabled_config(switch_confirm_frames=4, commit_time_s=0.0))
    manager.update([current], now_s=0.0)

    results = [manager.update([current, better], now_s=1.0 + index * 0.1) for index in range(4)]

    assert results[-1].candidate.candidate_id == 2
    assert results[-1].switched


def test_invalid_committed_trajectory_triggers_immediate_replan():
    current = replace(first_feasible(), candidate_id=1, cost=1.0)
    replacement = replace(first_feasible(), candidate_id=2, cost=0.8)
    manager = CommitManager(enabled_config(commit_time_s=10.0))
    manager.update([current], now_s=0.0)
    unsafe = replace(current, feasible=False, rejection_reason=RejectionReason.SCAN_COLLISION.value)

    result = manager.update([unsafe, replacement], now_s=0.1)

    assert result.candidate.candidate_id == 2
    assert result.switched
    assert result.reason == "CURRENT_UNSAFE"


def test_stale_global_reference_falls_back():
    planner = straight_planner()

    result = planner.plan(
        pose=(1.0, 0.0, 0.0),
        speed=2.0,
        current_steering=0.0,
        previous_steering=0.0,
        previous_steering_rate=0.0,
        dt=0.01,
        now_s=1.0,
        odom_age_s=0.01,
        reference_age_s=1.0,
        map_field=free_field(),
        scan_points_vehicle=np.empty((0, 2)),
    )

    assert result.fallback_active
    assert result.fallback_reason == "RACELINE_TIMEOUT"


def test_no_feasible_candidate_falls_back():
    planner = straight_planner(lookaheads=(2.0,), offsets=(0.0,))

    result = planner.plan(
        pose=(1.0, 0.0, 0.0),
        speed=2.0,
        current_steering=0.0,
        previous_steering=0.0,
        previous_steering_rate=0.0,
        dt=0.01,
        now_s=1.0,
        odom_age_s=0.01,
        reference_age_s=0.01,
        map_field=free_field(value=0.1),
        scan_points_vehicle=np.empty((0, 2)),
    )

    assert result.fallback_active
    assert result.fallback_reason == "NO_FEASIBLE_TRAJECTORY"


def test_pure_pursuit_returns_finite_bounded_steering():
    candidate = first_feasible(straight_planner(offsets=(0.08,)))

    command = track_candidate(candidate, speed=3.0, previous_steering=0.0, previous_rate=0.0, dt=0.02, config=enabled_config())

    assert math.isfinite(command.final_steering)
    assert abs(command.final_steering) <= enabled_config().max_steering_angle


def test_tracking_steering_rate_limit_is_enforced():
    candidate = first_feasible(straight_planner(offsets=(0.16,)))
    config = enabled_config(steering_rate_limit=0.5, steering_jerk_limit=1000.0)

    command = track_candidate(candidate, 3.0, 0.0, 0.0, 0.1, config)

    assert abs(command.final_steering) <= 0.05 + 1e-9
    assert abs(command.steering_rate) <= 0.5 + 1e-9


def test_tracking_steering_jerk_limit_is_enforced():
    candidate = first_feasible(straight_planner(offsets=(0.16,)))
    config = enabled_config(steering_rate_limit=10.0, steering_jerk_limit=1.0)

    command = track_candidate(candidate, 3.0, 0.0, 0.0, 0.1, config)

    assert abs(command.steering_rate) <= 0.1 + 1e-9
    assert abs(command.steering_jerk) <= 1.0 + 1e-9


def test_finish_line_projection_rejects_opposite_direction():
    planner = RacelineGuidedLocalPlanner(circle_raceline(), enabled_config())

    projection = planner.project_pose(8.0, 0.0, -math.pi / 2.0)

    assert not projection.valid
    assert projection.failure_reason == "DIRECTION_REVERSED"


def test_disabled_planner_never_requests_control_override():
    planner = RacelineGuidedLocalPlanner(straight_raceline(), PlannerConfig())

    result = planner.plan(
        pose=(1.0, 0.0, 0.0), speed=2.0, current_steering=0.0,
        previous_steering=0.0, previous_steering_rate=0.0, dt=0.01,
        now_s=1.0, odom_age_s=0.0, reference_age_s=0.0,
        map_field=free_field(), scan_points_vehicle=np.empty((0, 2)),
    )

    assert not result.control_override
    assert result.fallback_reason == "DISABLED"


def test_fixed_inputs_generate_deterministic_candidates():
    planner_a = straight_planner()
    planner_b = straight_planner()

    candidates_a = generate(planner_a)
    candidates_b = generate(planner_b)

    signature_a = [(item.candidate_id, item.feasible, item.rejection_reason, item.cost) for item in candidates_a]
    signature_b = [(item.candidate_id, item.feasible, item.rejection_reason, item.cost) for item in candidates_b]
    assert signature_a == signature_b
