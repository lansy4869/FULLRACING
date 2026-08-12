import math
import sys
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.adaptive_speed_scheduler import (
    AdaptiveSpeedConfig,
    AdaptiveSpeedScheduler,
    CandidateTrajectory,
    DirectionClearanceEnvelope,
    StabilityMetrics,
    committed_trajectory_distance,
    dynamic_direction_half_angle,
    rollout_candidate_trajectory,
)


def trajectory(candidate_type="base", curvature=0.0, clearance=1.0, front=20.0):
    return CandidateTrajectory(
        candidate_type=candidate_type,
        distances=np.linspace(0.0, 12.0, 49),
        curvatures=np.full(49, curvature, dtype=float),
        clearances=np.full(49, clearance, dtype=float),
        front_clearance=front,
    )


def scheduler(**overrides):
    config = AdaptiveSpeedConfig(enabled=True, hard_speed_limit=7.0, nominal_straight_speed=7.0)
    for key, value in overrides.items():
        setattr(config, key, value)
    return AdaptiveSpeedScheduler(config)


def compute(core, path, current=5.0, previous=5.0, dt=1.0, stability=None):
    return core.compute(
        trajectory=path,
        current_speed=current,
        previous_command_speed=previous,
        dt=dt,
        stability=stability or StabilityMetrics(),
        passthrough_speed=previous,
    )


def test_disabled_scheduler_preserves_original_speed_exactly():
    core = AdaptiveSpeedScheduler(AdaptiveSpeedConfig(enabled=False, hard_speed_limit=7.0))

    result = compute(core, trajectory(curvature=1.5, clearance=0.2, front=0.1), previous=5.0)

    assert result.final_speed == 5.0
    assert result.reason == "disabled"


def test_straight_with_free_clearance_reaches_hard_limit():
    result = compute(scheduler(), trajectory(), current=7.0, previous=7.0)

    assert result.candidate_valid
    assert math.isclose(result.final_speed, 7.0)
    assert result.final_speed <= result.hard_speed_limit


def test_passthrough_ceiling_is_a_filter_and_does_not_reshape_safe_primary_speed():
    core = scheduler(passthrough_ceiling_enabled=True)
    result = core.compute(
        trajectory=trajectory(),
        current_speed=0.0,
        previous_command_speed=0.0,
        dt=0.02,
        stability=StabilityMetrics(),
        passthrough_speed=2.3,
    )

    assert result.candidate_valid
    assert result.reason == "primary_passthrough"
    assert result.raw_target_speed == 2.3
    assert result.rate_limited_speed == 2.3
    assert result.final_speed == 2.3


def test_passthrough_ceiling_still_applies_a_lower_safety_limit():
    core = scheduler(
        passthrough_ceiling_enabled=True,
        max_deceleration=100.0,
    )
    result = core.compute(
        trajectory=trajectory(curvature=0.5),
        current_speed=5.0,
        previous_command_speed=5.0,
        dt=1.0,
        stability=StabilityMetrics(),
        passthrough_speed=5.0,
    )

    assert result.reason == "curvature"
    assert result.final_speed < 5.0


def test_curvature_increase_monotonically_reduces_speed():
    core = scheduler(max_acceleration=100.0, max_deceleration=100.0)
    speeds = [
        compute(core, trajectory(curvature=kappa), current=7.0, previous=7.0).final_speed
        for kappa in (0.02, 0.10, 0.30)
    ]

    assert speeds[0] >= speeds[1] >= speeds[2]
    assert math.isclose(speeds[2], math.sqrt(6.0 / 0.30), rel_tol=1e-6)


def test_curvature_uses_smoothed_p90_not_single_point_spike():
    path = trajectory(curvature=0.05)
    path.curvatures[10] = 2.0

    result = compute(
        scheduler(max_acceleration=100.0, max_deceleration=100.0),
        path,
        current=7.0,
        previous=7.0,
    )

    assert result.preview_curvature < 0.20
    assert result.final_speed > 5.0


def test_clearance_decrease_monotonically_reduces_speed():
    core = scheduler(max_acceleration=100.0, max_deceleration=100.0)
    speeds = [
        compute(core, trajectory(clearance=value), current=7.0, previous=7.0).final_speed
        for value in (0.80, 0.60, 0.45)
    ]

    assert speeds[0] > speeds[1] > speeds[2]


def test_clearance_below_hard_threshold_invalidates_candidate():
    result = compute(scheduler(), trajectory(clearance=0.429), current=5.0, previous=5.0)

    assert not result.candidate_valid
    assert result.reason == "invalid_clearance"


def test_candidate_validity_uses_committed_prediction_length_not_far_extrapolation():
    path = trajectory(clearance=0.80)
    path.validity_distance = 2.5
    path.clearances[path.distances > 3.0] = 0.05

    result = compute(scheduler(), path, current=5.0, previous=5.0)

    assert result.candidate_valid
    assert result.minimum_predicted_clearance == 0.80


def test_candidate_is_invalid_when_clearance_fails_inside_committed_prediction():
    path = trajectory(clearance=0.80)
    path.validity_distance = 2.5
    path.clearances[np.argmin(np.abs(path.distances - 2.0))] = 0.20

    result = compute(scheduler(), path, current=5.0, previous=5.0)

    assert not result.candidate_valid


def test_committed_distance_covers_control_delay_and_full_vehicle_length():
    config = AdaptiveSpeedConfig(control_delay=0.10, vehicle_length=0.50)

    distance = committed_trajectory_distance(
        candidate_distance=2.5,
        current_speed=6.0,
        config=config,
    )

    assert math.isclose(distance, 1.10)
    assert committed_trajectory_distance(0.8, 6.0, config) == 0.8


def test_front_distance_enforces_stopping_speed_and_reports_margin():
    core = scheduler(max_acceleration=100.0, max_deceleration=100.0)
    result = compute(
        core,
        trajectory(front=3.0),
        current=7.0,
        previous=7.0,
    )

    stopping_room = 3.0 - 0.8
    expected = -5.0 * 0.10 + math.sqrt((5.0 * 0.10) ** 2 + 2.0 * 5.0 * stopping_room)
    assert math.isclose(result.stopping_speed_limit, expected, rel_tol=1e-6)
    assert result.final_speed <= expected + 1e-9
    assert result.required_stopping_distance > 0.0
    assert core.required_stopping_distance(result.stopping_speed_limit, core.config) <= 3.0 + 1e-9


def test_acceleration_rate_limit_is_enforced():
    result = compute(scheduler(), trajectory(), current=3.0, previous=3.0, dt=0.1)

    assert math.isclose(result.final_speed, 3.3, abs_tol=1e-9)


def test_normal_deceleration_rate_limit_is_enforced():
    result = compute(
        scheduler(),
        trajectory(curvature=0.15),
        current=7.0,
        previous=7.0,
        dt=0.1,
    )

    assert math.isclose(result.final_speed, 6.5, abs_tol=1e-9)


def test_emergency_deceleration_has_independent_limit():
    result = compute(
        scheduler(),
        trajectory(front=1.0),
        current=7.0,
        previous=7.0,
        dt=0.1,
    )

    assert result.emergency
    assert math.isclose(result.final_speed, 6.3, abs_tol=1e-9)


def test_minimum_speed_applies_except_emergency_stopping():
    core = scheduler(max_deceleration=100.0, emergency_deceleration=100.0)
    normal = compute(core, trajectory(curvature=5.0), current=1.0, previous=5.0)
    emergency = compute(core, trajectory(front=0.7), current=5.0, previous=5.0)

    assert normal.final_speed == core.config.minimum_speed
    assert emergency.final_speed == 0.0


def test_stability_penalty_is_continuous_and_reversible():
    core = scheduler(max_acceleration=100.0, max_deceleration=100.0)
    calm = compute(core, trajectory(), current=7.0, previous=7.0)
    moderate = compute(
        core,
        trajectory(),
        current=7.0,
        previous=7.0,
        stability=StabilityMetrics(steering_rate=0.8, steering_jerk=30.0, direction_change_rate=0.5),
    )
    severe = compute(
        core,
        trajectory(),
        current=7.0,
        previous=7.0,
        stability=StabilityMetrics(
            steering_rate=2.0,
            steering_jerk=100.0,
            direction_change_rate=3.0,
            candidate_switch_rate=3.0,
        ),
    )

    assert calm.stability_speed_limit > moderate.stability_speed_limit > severe.stability_speed_limit
    assert compute(core, trajectory(), current=7.0, previous=7.0).stability_speed_limit == calm.stability_speed_limit


def test_same_inputs_produce_identical_output():
    core = scheduler()
    kwargs = dict(
        trajectory=trajectory(curvature=0.1, clearance=0.62, front=8.0),
        current_speed=5.5,
        previous_command_speed=5.4,
        dt=0.02,
        stability=StabilityMetrics(steering_rate=0.3, steering_jerk=5.0),
        passthrough_speed=5.0,
    )

    assert core.compute(**kwargs) == core.compute(**kwargs)


def test_dynamic_direction_cone_uses_base_angle_for_stable_target():
    config = AdaptiveSpeedConfig(
        dynamic_front_clearance_cone_enabled=True,
        dynamic_front_clearance_base_half_angle_deg=6.0,
        dynamic_front_clearance_min_half_angle_deg=6.0,
        dynamic_front_clearance_max_half_angle_deg=14.0,
    )

    half_angle = dynamic_direction_half_angle(0.2, 0.2, 0.0, config)

    assert half_angle == 6.0


def test_dynamic_direction_cone_grows_monotonically_with_angle_change_and_rate():
    config = AdaptiveSpeedConfig(
        dynamic_front_clearance_cone_enabled=True,
        dynamic_front_clearance_k_delta_deg_per_rad=100.0,
        dynamic_front_clearance_k_rate_deg_per_radps=2.0,
    )

    stable = dynamic_direction_half_angle(0.0, 0.0, 0.0, config)
    delta_only = dynamic_direction_half_angle(0.02, 0.0, 0.0, config)
    delta_and_rate = dynamic_direction_half_angle(0.02, 0.0, 0.5, config)

    assert stable < delta_only < delta_and_rate


def test_dynamic_direction_cone_is_clipped_to_configured_bounds():
    config = AdaptiveSpeedConfig(
        dynamic_front_clearance_cone_enabled=True,
        dynamic_front_clearance_base_half_angle_deg=2.0,
        dynamic_front_clearance_min_half_angle_deg=6.0,
        dynamic_front_clearance_max_half_angle_deg=14.0,
        dynamic_front_clearance_k_delta_deg_per_rad=1000.0,
        dynamic_front_clearance_k_rate_deg_per_radps=100.0,
    )

    assert dynamic_direction_half_angle(0.0, 0.0, 0.0, config) == 6.0
    assert dynamic_direction_half_angle(1.0, 0.0, 10.0, config) == 14.0


def test_disabled_dynamic_direction_cone_preserves_fixed_observation_angle():
    config = AdaptiveSpeedConfig(
        front_clearance_half_angle_deg=10.0,
        dynamic_front_clearance_cone_enabled=False,
        dynamic_front_clearance_base_half_angle_deg=6.0,
    )

    first = dynamic_direction_half_angle(0.5, 0.0, 20.0, config)
    second = dynamic_direction_half_angle(0.5, 0.0, 20.0, config)

    assert first == 10.0
    assert second == first


def test_rollout_direction_clearance_accepts_per_frame_cone_override():
    ranges = np.full(181, 8.0, dtype=float)
    ranges[98] = 1.0
    config = AdaptiveSpeedConfig(front_clearance_half_angle_deg=6.0)

    fixed = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )
    dynamic = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
        front_clearance_half_angle_deg=10.0,
    )

    assert fixed.front_clearance > 7.0
    assert dynamic.front_clearance < 1.0


def test_direction_clearance_corridor_gate_rejects_sidewall_outside_swept_width():
    ranges = np.full(181, 8.0, dtype=float)
    ranges[103] = 4.0
    config = AdaptiveSpeedConfig(
        front_clearance_half_angle_deg=14.0,
        direction_clearance_corridor_gate_enabled=True,
        vehicle_width=0.29,
        clearance_hard=0.43,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert 4.0 * math.sin(math.radians(13.0)) > 0.5 * config.vehicle_width + config.clearance_hard
    assert path.front_clearance > 7.0


def test_direction_clearance_corridor_gate_keeps_obstacle_inside_swept_width():
    ranges = np.full(181, 8.0, dtype=float)
    ranges[100] = 3.0
    config = AdaptiveSpeedConfig(
        front_clearance_half_angle_deg=14.0,
        direction_clearance_corridor_gate_enabled=True,
        vehicle_width=0.29,
        clearance_hard=0.43,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert 3.0 * math.sin(math.radians(10.0)) < 0.5 * config.vehicle_width + config.clearance_hard
    assert path.front_clearance < 3.0


def test_disabled_direction_clearance_corridor_gate_preserves_cone_measurement():
    ranges = np.full(181, 8.0, dtype=float)
    ranges[103] = 4.0
    config = AdaptiveSpeedConfig(
        front_clearance_half_angle_deg=14.0,
        direction_clearance_corridor_gate_enabled=False,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert path.front_clearance < 4.0


def test_swept_path_gate_rejects_obstacle_outside_curved_candidate_corridor():
    ranges = np.full(181, math.inf, dtype=float)
    ranges[100] = 3.0
    config = AdaptiveSpeedConfig(
        front_clearance_half_angle_deg=14.0,
        direction_clearance_corridor_gate_enabled=True,
        direction_clearance_swept_path_gate_enabled=True,
        vehicle_width=0.29,
        clearance_hard=0.43,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_curvature=0.30,
        path_heading=math.radians(10.0),
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert path.front_clearance > 7.0


def test_swept_path_gate_reports_preview_free_when_finite_returns_miss_corridor():
    ranges = np.full(181, 30.0, dtype=float)
    config = AdaptiveSpeedConfig(
        preview_base_distance=5.0,
        preview_time=0.0,
        preview_min_distance=5.0,
        preview_max_distance=5.0,
        front_clearance_half_angle_deg=6.0,
        direction_clearance_swept_path_gate_enabled=True,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_curvature=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=0.0,
        config=config,
    )

    assert math.isclose(path.front_clearance, 4.75)


def test_swept_path_gate_keeps_obstacle_on_curved_candidate_corridor():
    ranges = np.full(361, math.inf, dtype=float)
    curvature = 0.30
    path_distance = 3.0
    obstacle_x = math.sin(curvature * path_distance) / curvature
    obstacle_y = (1.0 - math.cos(curvature * path_distance)) / curvature
    laser_x = obstacle_x - 0.12
    obstacle_range = math.hypot(laser_x, obstacle_y)
    obstacle_angle = math.atan2(obstacle_y, laser_x)
    angle_min = -math.pi / 2.0
    angle_increment = math.pi / 360.0
    index = int(round((obstacle_angle - angle_min) / angle_increment))
    ranges[index] = obstacle_range
    config = AdaptiveSpeedConfig(
        front_clearance_half_angle_deg=14.0,
        direction_clearance_corridor_gate_enabled=True,
        direction_clearance_swept_path_gate_enabled=True,
        vehicle_width=0.29,
        clearance_hard=0.43,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_curvature=curvature,
        path_heading=obstacle_angle,
        scan_ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        current_speed=5.0,
        config=config,
    )

    assert 2.5 < path.front_clearance < 3.1


def test_full_scan_swept_path_gate_keeps_path_obstacle_outside_heading_cone():
    ranges = np.full(361, 30.0, dtype=float)
    curvature = 0.30
    path_distance = 3.0
    obstacle_x = math.sin(curvature * path_distance) / curvature
    obstacle_y = (1.0 - math.cos(curvature * path_distance)) / curvature
    laser_x = obstacle_x - 0.12
    obstacle_range = math.hypot(laser_x, obstacle_y)
    obstacle_angle = math.atan2(obstacle_y, laser_x)
    angle_min = -math.pi / 2.0
    angle_increment = math.pi / 360.0
    index = int(round((obstacle_angle - angle_min) / angle_increment))
    ranges[index] = obstacle_range
    config = AdaptiveSpeedConfig(
        preview_base_distance=5.0,
        preview_time=0.0,
        preview_min_distance=5.0,
        preview_max_distance=5.0,
        front_clearance_half_angle_deg=6.0,
        direction_clearance_swept_path_gate_enabled=True,
        direction_clearance_swept_path_full_scan_enabled=True,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_curvature=curvature,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        current_speed=5.0,
        config=config,
    )

    assert math.degrees(obstacle_angle) > config.front_clearance_half_angle_deg
    assert 2.5 < path.front_clearance < 3.1


def test_disabled_full_scan_swept_path_gate_preserves_heading_cone():
    ranges = np.full(361, 30.0, dtype=float)
    curvature = 0.30
    path_distance = 3.0
    obstacle_x = math.sin(curvature * path_distance) / curvature
    obstacle_y = (1.0 - math.cos(curvature * path_distance)) / curvature
    laser_x = obstacle_x - 0.12
    obstacle_range = math.hypot(laser_x, obstacle_y)
    obstacle_angle = math.atan2(obstacle_y, laser_x)
    angle_min = -math.pi / 2.0
    angle_increment = math.pi / 360.0
    ranges[int(round((obstacle_angle - angle_min) / angle_increment))] = obstacle_range
    config = AdaptiveSpeedConfig(
        preview_base_distance=5.0,
        preview_time=0.0,
        preview_min_distance=5.0,
        preview_max_distance=5.0,
        front_clearance_half_angle_deg=6.0,
        direction_clearance_swept_path_gate_enabled=True,
        direction_clearance_swept_path_full_scan_enabled=False,
    )

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_curvature=curvature,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        current_speed=5.0,
        config=config,
    )

    assert math.isclose(path.front_clearance, 4.75)


def test_direction_clearance_envelope_drops_immediately_and_holds_recent_minimum():
    envelope = DirectionClearanceEnvelope(enabled=True, window_seconds=0.20)

    assert envelope.update(0.00, 8.0) == 8.0
    assert envelope.update(0.02, 2.0) == 2.0
    assert envelope.update(0.10, 8.0) == 2.0
    assert envelope.update(0.21, 8.0) == 2.0


def test_direction_clearance_envelope_releases_gradually_and_does_not_stick():
    envelope = DirectionClearanceEnvelope(enabled=True, window_seconds=0.20)
    envelope.update(0.00, 8.0)
    envelope.update(0.02, 2.0)
    held = envelope.update(0.21, 8.0)
    first_release = envelope.update(0.23, 8.0)
    second_release = envelope.update(0.25, 8.0)
    recovered = second_release
    for timestamp in np.arange(0.27, 2.01, 0.02):
        recovered = envelope.update(float(timestamp), 8.0)

    assert held == 2.0
    assert 2.0 < first_release < 8.0
    assert first_release < second_release < 8.0
    assert recovered > 7.99


def test_disabled_direction_clearance_envelope_preserves_each_measurement():
    envelope = DirectionClearanceEnvelope(enabled=False, window_seconds=0.20)

    assert envelope.update(0.00, 8.0) == 8.0
    assert envelope.update(0.02, 2.0) == 2.0
    assert envelope.update(0.04, 8.0) == 8.0


def test_selected_guided_and_base_use_their_own_trajectory():
    core = scheduler(max_acceleration=100.0, max_deceleration=100.0)
    base = compute(core, trajectory(candidate_type="base", curvature=0.05), current=7.0, previous=7.0)
    guided = compute(core, trajectory(candidate_type="guided", curvature=0.30), current=7.0, previous=7.0)

    assert base.selected_candidate_type == "base"
    assert guided.selected_candidate_type == "guided"
    assert guided.curvature_speed_limit < base.curvature_speed_limit


def test_rollout_builds_candidate_bound_curvature_and_footprint_clearance():
    ranges = np.full(181, 8.0, dtype=float)
    config = AdaptiveSpeedConfig(enabled=True, hard_speed_limit=7.0)

    path = rollout_candidate_trajectory(
        candidate_type="guided",
        steering_angle=0.10,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert path.candidate_type == "guided"
    assert path.distances.size > 10
    assert np.allclose(path.curvatures, math.tan(0.10) / config.wheelbase)
    assert float(np.min(path.clearances)) > config.clearance_hard
    assert path.front_clearance > 7.0


def test_rollout_uses_selected_candidate_path_curvature_when_provided():
    ranges = np.full(181, 8.0, dtype=float)
    config = AdaptiveSpeedConfig(enabled=True, hard_speed_limit=7.0)

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.40,
        path_curvature=0.08,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
        validity_distance=2.5,
    )

    assert np.allclose(path.curvatures, 0.08)
    assert path.validity_distance == 2.5


def test_front_clearance_follows_selected_candidate_heading():
    ranges = np.full(181, math.inf, dtype=float)
    ranges[90] = 2.0
    config = AdaptiveSpeedConfig(enabled=True, hard_speed_limit=6.0)

    straight = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )
    turning = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=math.radians(15.0),
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert straight.front_clearance < 2.0
    assert turning.front_clearance >= turning.distances[-1] - config.vehicle_length


def test_front_clearance_cone_includes_six_degree_heading_uncertainty():
    ranges = np.full(181, math.inf, dtype=float)
    ranges[95] = 2.0
    config = AdaptiveSpeedConfig(enabled=True, hard_speed_limit=6.0)

    path = rollout_candidate_trajectory(
        candidate_type="base",
        steering_angle=0.0,
        path_heading=0.0,
        scan_ranges=ranges,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        current_speed=5.0,
        config=config,
    )

    assert path.front_clearance < 2.0
