import math
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.hardware_side_obstacle_commitment import (
    SideObstacleCommitmentConfig,
    SideObstacleCommitter,
    _minimum_compact_support_range,
    observe_side_obstacles,
)


ANGLE_MIN = -math.pi
ANGLE_INCREMENT = math.radians(0.25)
SCAN_SIZE = int(round(2.0 * math.pi / ANGLE_INCREMENT)) + 1


def scan_with_clusters(*clusters):
    ranges = np.full(SCAN_SIZE, math.inf, dtype=np.float64)
    for angle_deg, distance_m, half_bins in clusters:
        centre = int(
            round((math.radians(angle_deg) - ANGLE_MIN) / ANGLE_INCREMENT)
        )
        ranges[centre - half_bins : centre + half_bins + 1] = distance_m
    return ranges


def scan_with_parallel_walls(left_distance_m, right_distance_m):
    """Ideal infinite parallel walls in the LaserScan frame."""

    angles = ANGLE_MIN + np.arange(SCAN_SIZE) * ANGLE_INCREMENT
    sines = np.sin(angles)
    ranges = np.full(SCAN_SIZE, math.inf, dtype=np.float64)
    left = sines > 1.0e-6
    right = sines < -1.0e-6
    ranges[left] = float(left_distance_m) / sines[left]
    ranges[right] = float(right_distance_m) / -sines[right]
    ranges[(ranges < 0.05) | (ranges > 10.0)] = math.inf
    return ranges


def observe(ranges, config=None):
    return observe_side_obstacles(
        ranges=ranges,
        angle_min=ANGLE_MIN,
        angle_increment=ANGLE_INCREMENT,
        range_min=0.05,
        range_max=10.0,
        config=config,
    )


def right_obstacle(distance=0.40):
    return observe(scan_with_clusters((-30.0, distance, 4)))


def left_obstacle(distance=0.40):
    return observe(scan_with_clusters((30.0, distance, 4)))


def clear_scan():
    return observe(scan_with_clusters((-60.0, 1.5, 4), (60.0, 1.5, 4)))


def far_right_sector(distance=1.35, opposite_distance=1.70):
    return observe(
        scan_with_clusters(
            (-45.0, opposite_distance, 5),
            (45.0, opposite_distance, 5),
            (-6.0, distance, 5),
            (6.0, opposite_distance, 5),
        )
    )


def far_left_sector(distance=1.35, opposite_distance=1.70):
    return observe(
        scan_with_clusters(
            (-45.0, opposite_distance, 5),
            (45.0, opposite_distance, 5),
            (-6.0, opposite_distance, 5),
            (6.0, distance, 5),
        )
    )


def narrow_right_cluster_in_broad_corridor(
    obstacle_distance=1.20,
    corridor_distance=1.80,
):
    """Five-bin obstacle that a whole-sector q10 intentionally misses."""

    return observe(
        scan_with_clusters(
            (-45.0, corridor_distance, 50),
            (45.0, corridor_distance, 50),
            (-6.0, obstacle_distance, 2),
        )
    )


@pytest.mark.parametrize(
    "change",
    [
        {"vehicle_width_m": 0.0},
        {"minimum_side_samples": 2},
        {"robust_quantile": 0.6},
        {"release_body_clearance_m": 0.10},
        {"confirmation_scans": 3},
        {"pending_neutral_grace_scans": 2},
        {"release_scans": 1},
        {"committed_target_step_rad": 0.06},
        {"sector_minimum_angle_rad": 0.0},
        {"sector_maximum_angle_rad": math.pi / 2.0},
        {"sector_minimum_samples": 4},
        {"sector_robust_quantile": 0.6},
        {"geometry_preview_local_window_rad": 0.0},
        {"geometry_preview_lateral_influence_m": 0.18},
        {"sector_enter_range_m": 0.80},
        {"sector_range_dominance_m": 0.0},
        {"sector_median_dominance_m": 0.05},
        {"sector_minimum_steering_rad": 0.0},
        {"sector_close_steering_rad": 0.23},
    ],
)
def test_invalid_configuration_is_rejected(change):
    with pytest.raises(ValueError):
        SideObstacleCommitmentConfig(**change)


def test_standard_scan_sign_maps_right_obstacle_to_left_steering():
    result = right_obstacle()

    assert result.input_valid
    assert result.avoid_direction == 1
    assert result.right_sample_count >= 5
    assert result.right_body_clearance_m == pytest.approx(0.049, abs=0.004)
    assert math.isinf(result.left_body_clearance_m)
    assert result.requested_evasive_magnitude_rad == pytest.approx(0.18)


def test_close_and_critical_obstacles_raise_bounded_magnitude():
    close = right_obstacle(distance=0.34)
    critical = right_obstacle(distance=0.28)

    assert close.requested_evasive_magnitude_rad == pytest.approx(0.18)
    assert critical.requested_evasive_magnitude_rad == pytest.approx(0.22)
    assert critical.requested_evasive_magnitude_rad <= 0.22


def test_left_obstacle_is_mirrored():
    result = left_obstacle()

    assert result.avoid_direction == -1
    assert result.left_body_clearance_m == pytest.approx(0.049, abs=0.004)


def test_mounted_scan_sign_is_explicitly_configurable():
    config = SideObstacleCommitmentConfig(
        positive_scan_angle_is_vehicle_left=False
    )
    result = observe(scan_with_clusters((30.0, 0.40, 4)), config)

    assert result.avoid_direction == 1
    assert result.reason == "right_obstacle_request_left"


def test_sparse_single_return_does_not_authorize_commitment():
    result = observe(scan_with_clusters((-30.0, 0.30, 0)))

    assert result.input_valid
    assert result.avoid_direction == 0
    assert result.evidence_priority == 0
    assert math.isinf(result.right_body_clearance_m)


def test_far_sector_requests_two_bounded_steering_levels():
    nominal = far_right_sector(1.35, 1.70)
    close = far_right_sector(1.20, 1.70)
    critical = far_right_sector(1.10, 1.70)

    assert nominal.avoid_direction == 1
    assert nominal.evidence_priority == 1
    assert nominal.reason == "right_geometry_preview_request_left"
    assert nominal.requested_evasive_magnitude_rad == pytest.approx(0.12)
    assert close.avoid_direction == 1
    assert close.evidence_priority == 1
    assert close.requested_evasive_magnitude_rad == pytest.approx(0.18)
    assert critical.requested_evasive_magnitude_rad == pytest.approx(0.22)


def test_geometry_contract_derives_early_sector_entry_range():
    config = SideObstacleCommitmentConfig()

    assert config.vehicle_length_m == pytest.approx(0.55)
    assert config.vehicle_width_m == pytest.approx(0.293)
    assert config.vehicle_height_m == pytest.approx(0.26)
    assert config.laser_to_front_bumper_m == pytest.approx(0.18)
    assert config.design_speed_mps == pytest.approx(1.20)
    assert config.response_time_budget_s == pytest.approx(0.30)
    assert config.protected_half_width_m == pytest.approx(0.1965)
    assert config.geometry_preview_lateral_influence_m == pytest.approx(0.30)
    assert config.pending_neutral_grace_scans == 1
    assert config.minimum_geometry_sector_enter_range_m == pytest.approx(
        1.44995742527
    )
    assert config.geometry_preview_enter_range_m == pytest.approx(1.50)
    assert config.geometry_preview_contract_reserve_m == pytest.approx(
        0.0500425747316742
    )
    assert (
        config.geometry_preview_enter_range_m
        >= config.minimum_geometry_sector_enter_range_m
    )


def test_nearest_stable_cluster_is_not_hidden_by_whole_sector_q10():
    result = narrow_right_cluster_in_broad_corridor()

    assert result.right_sector_range_m == pytest.approx(1.80)
    assert result.right_sector_stable_range_m == pytest.approx(
        1.20 * math.cos(math.radians(6.0)),
        abs=0.002,
    )
    assert math.isinf(result.left_sector_stable_range_m)
    assert result.avoid_direction == 1
    assert result.evidence_priority == 1
    assert result.reason == "right_geometry_preview_request_left"


def test_sector_requires_minimum_samples_on_both_sides():
    config = SideObstacleCommitmentConfig(geometry_preview_enabled=False)
    result = observe(
        scan_with_clusters((-45.0, 0.80, 5), (-6.0, 0.80, 5)),
        config,
    )

    assert result.right_sector_sample_count >= 5
    assert result.left_sector_sample_count == 0
    assert result.avoid_direction == 0
    assert result.evidence_priority == 0


def test_geometry_preview_recognizes_isolated_forward_obstacle():
    result = observe(scan_with_clusters((-6.0, 1.35, 5)))

    assert result.left_sector_sample_count == 0
    assert result.right_sector_sample_count == 0
    assert result.avoid_direction == 1
    assert result.evidence_priority == 1
    assert result.reason == "right_geometry_preview_request_left"
    assert result.right_sector_stable_range_m == pytest.approx(
        1.35 * math.cos(math.radians(6.0)),
        abs=0.004,
    )


def test_preview_influence_band_sees_obstacle_before_body_corridor_entry():
    # x ~= 1.27 m and |y| ~= 0.27 m: outside the 0.1965 m protected body
    # corridor, but inside the separately bounded 0.30 m route-influence band.
    ranges = scan_with_clusters((-12.0, 1.30, 5))

    early = observe(ranges)
    protected_only = observe(
        ranges,
        SideObstacleCommitmentConfig(
            geometry_preview_lateral_influence_m=0.20,
        ),
    )

    assert early.avoid_direction == 1
    assert early.evidence_priority == 1
    assert early.reason == "right_geometry_preview_request_left"
    assert (
        1.30 * math.cos(math.radians(13.25))
        <= early.right_sector_stable_range_m
        <= 1.30 * math.cos(math.radians(10.75))
    )
    assert protected_only.avoid_direction == 0
    assert math.isinf(protected_only.right_sector_stable_range_m)


def test_preview_influence_band_does_not_include_obstacle_beyond_0p30_m():
    # The closest beam remains beyond |y|=0.30 m, so this cluster is outside
    # the route-influence envelope even though its forward range is short.
    result = observe(scan_with_clusters((-16.0, 1.20, 5)))

    assert result.avoid_direction == 0
    assert result.evidence_priority == 0
    assert math.isinf(result.right_sector_stable_range_m)


def test_hardware_far_trigger_profile_doubles_forward_and_body_clearance_gate():
    obstacle_x_m = 1.70
    obstacle_y_m = 0.38
    obstacle_angle_rad = math.atan2(obstacle_y_m, obstacle_x_m)
    obstacle_range_m = math.hypot(obstacle_x_m, obstacle_y_m)
    ranges = scan_with_clusters(
        (-math.degrees(obstacle_angle_rad), obstacle_range_m, 5)
    )
    v3 = SideObstacleCommitmentConfig(
        geometry_preview_lateral_influence_m=0.30,
        geometry_preview_enter_range_m=1.50,
        geometry_preview_release_range_m=1.70,
    )
    far_trigger = SideObstacleCommitmentConfig(
        geometry_preview_lateral_influence_m=0.455,
        geometry_preview_compact_support_enabled=True,
        geometry_preview_enter_range_m=3.00,
        geometry_preview_release_range_m=3.20,
    )

    old_observation = observe(ranges, v3)
    early_observation = observe(ranges, far_trigger)
    vehicle_half_width_m = 0.5 * far_trigger.vehicle_width_m

    assert old_observation.avoid_direction == 0
    assert early_observation.avoid_direction == 1
    assert early_observation.reason == "right_geometry_preview_request_left"
    assert (
        far_trigger.geometry_preview_enter_range_m
        / v3.geometry_preview_enter_range_m
    ) == pytest.approx(2.0)
    assert (
        (far_trigger.geometry_preview_lateral_influence_m - vehicle_half_width_m)
        / (v3.geometry_preview_lateral_influence_m - vehicle_half_width_m)
    ) > 2.0


def test_hardware_far_trigger_profile_does_not_reinterpret_rear_flank_as_forward():
    far_trigger = SideObstacleCommitmentConfig(
        geometry_preview_lateral_influence_m=0.455,
        geometry_preview_compact_support_enabled=True,
        geometry_preview_enter_range_m=3.00,
        geometry_preview_release_range_m=3.20,
    )
    rear_flank = scan_with_clusters((135.0, 0.537, 8))

    observation = observe(rear_flank, far_trigger)

    assert observation.avoid_direction == 0
    assert observation.evidence_priority == 0
    assert math.isinf(observation.left_sector_stable_range_m)
    assert math.isinf(observation.right_sector_stable_range_m)


@pytest.mark.parametrize(
    "left_distance_m,right_distance_m",
    [
        (0.50, 0.50),
        (0.55, 0.45),
        (0.45, 0.55),
        (0.65, 0.35),
        (0.35, 0.65),
    ],
)
def test_far_trigger_wall_residual_rejects_offset_one_metre_track_walls(
    left_distance_m,
    right_distance_m,
):
    config = SideObstacleCommitmentConfig(
        sector_commitment_enabled=False,
        geometry_preview_lateral_influence_m=0.455,
        geometry_preview_compact_support_enabled=True,
        geometry_preview_enter_range_m=3.00,
        geometry_preview_release_range_m=3.20,
    )

    result = observe(
        scan_with_parallel_walls(left_distance_m, right_distance_m),
        config,
    )

    assert result.avoid_direction == 0
    assert result.evidence_priority == 0
    if min(left_distance_m, right_distance_m) <= 0.455:
        assert result.reason == "noncompact_preview_support_rejected"


def test_far_trigger_compact_support_rejects_obstacle_mixed_with_near_wall():
    config = SideObstacleCommitmentConfig(
        sector_commitment_enabled=False,
        geometry_preview_lateral_influence_m=0.455,
        geometry_preview_compact_support_enabled=True,
        geometry_preview_enter_range_m=3.00,
        geometry_preview_release_range_m=3.20,
    )
    ranges = scan_with_parallel_walls(0.50, 0.45)
    obstacle_x_m = 1.70
    obstacle_y_m = 0.38
    obstacle_angle_rad = -math.atan2(obstacle_y_m, obstacle_x_m)
    obstacle_range_m = math.hypot(obstacle_x_m, obstacle_y_m)
    centre = int(round((obstacle_angle_rad - ANGLE_MIN) / ANGLE_INCREMENT))
    ranges[centre - 5 : centre + 6] = obstacle_range_m

    result = observe(ranges, config)

    assert result.avoid_direction == 0
    assert result.evidence_priority == 0
    assert result.reason == "noncompact_preview_support_rejected"
    assert math.isinf(result.right_sector_stable_range_m)


def compact_support(values, indices, maximum_forward_m=3.20):
    forward = np.full(64, math.inf, dtype=np.float64)
    mask = np.zeros(64, dtype=bool)
    for index, value in zip(indices, values):
        forward[index] = value
        mask[index] = True
    return _minimum_compact_support_range(
        forward,
        mask,
        ANGLE_INCREMENT,
        math.radians(5.0),
        5,
        0.10,
        maximum_forward_m,
    )


def test_compact_support_requires_five_beams_inside_one_five_degree_span():
    four, four_rejected = compact_support(
        [1.70] * 4,
        [10, 11, 12, 13],
    )
    five, five_rejected = compact_support(
        [1.70] * 5,
        [10, 11, 12, 13, 14],
    )
    separated, separated_rejected = compact_support(
        [1.70] * 5,
        [10, 11, 12, 13, 31],
    )

    assert math.isinf(four)
    assert not four_rejected
    assert five == pytest.approx(1.70)
    assert not five_rejected
    assert math.isinf(separated)
    assert separated_rejected


def test_compact_support_uses_release_range_for_hysteresis_evidence():
    release_band, release_rejected = compact_support(
        [3.10] * 5,
        [10, 11, 12, 13, 14],
    )
    beyond_release, beyond_rejected = compact_support(
        [3.21] * 5,
        [10, 11, 12, 13, 14],
    )

    assert release_band == pytest.approx(3.10)
    assert not release_rejected
    assert math.isinf(beyond_release)
    assert not beyond_rejected


def test_geometry_preview_compares_forward_projection_not_slant_range():
    angle_rad = math.radians(7.5)
    forward_m = 1.49
    slant_m = forward_m / math.cos(angle_rad)
    result = observe(
        scan_with_clusters((-math.degrees(angle_rad), slant_m, 5))
    )

    assert slant_m > 1.50
    assert (
        slant_m * math.cos(math.radians(8.75))
        <= result.right_sector_stable_range_m
        <= forward_m
    )
    assert result.avoid_direction == 1
    assert result.reason == "right_geometry_preview_request_left"


def test_far_sector_requires_two_distinct_scans_to_commit():
    committer = SideObstacleCommitter()

    first = committer.update(far_right_sector(), -0.05, 1)
    second = committer.update(far_right_sector(), -0.05, 2)

    assert not first.active
    assert first.evidence_priority == 1
    assert first.pending_priority == 1
    assert second.active
    assert second.committed_direction == 1
    assert second.committed_priority == 1
    assert second.steering_angle_rad == pytest.approx(0.12)


def test_bilateral_near_obstacles_are_ambiguous():
    result = observe(
        scan_with_clusters((-30.0, 0.40, 4), (30.0, 0.40, 4))
    )

    assert result.avoid_direction == 0
    assert result.reason == "bilateral_obstacle_ambiguous"


def test_one_metre_track_side_walls_do_not_trigger_commitment():
    wall_range = math.sqrt(0.5 ** 2 + 0.5 ** 2)
    result = observe(
        scan_with_clusters(
            (-45.0, wall_range, 5),
            (45.0, wall_range, 5),
        )
    )

    assert result.input_valid
    assert result.left_body_clearance_m > 0.30
    assert result.right_body_clearance_m > 0.30
    assert result.avoid_direction == 0
    assert result.evidence_priority == 0
    assert result.left_sector_range_m == pytest.approx(wall_range)
    assert result.right_sector_range_m == pytest.approx(wall_range)
    assert math.isinf(result.left_sector_stable_range_m)
    assert math.isinf(result.right_sector_stable_range_m)


@pytest.mark.parametrize(
    "left_distance_m,right_distance_m",
    [
        (0.50, 0.50),
        (0.55, 0.45),
        (0.45, 0.55),
        (0.65, 0.35),
        (0.35, 0.65),
    ],
)
def test_formal_preview_does_not_chase_continuous_one_metre_track_walls(
    left_distance_m,
    right_distance_m,
):
    config = SideObstacleCommitmentConfig(sector_commitment_enabled=False)
    result = observe(
        scan_with_parallel_walls(left_distance_m, right_distance_m),
        config,
    )

    assert result.input_valid
    assert result.avoid_direction == 0
    assert result.evidence_priority == 0
    assert math.isinf(result.left_sector_stable_range_m)
    assert math.isinf(result.right_sector_stable_range_m)


def test_first_scan_is_diagnostic_and_second_commits_stable_target():
    committer = SideObstacleCommitter()

    first = committer.update(right_obstacle(0.34), -0.18, "scan-1")
    second = committer.update(right_obstacle(0.40), -0.05, "scan-2")

    assert not first.active
    assert first.pending_direction == 1
    assert first.committed_direction == 0
    assert first.reason == "waiting_for_second_side_obstacle_scan"
    assert first.steering_angle_rad == pytest.approx(-0.18)
    assert first.target_magnitude_rad == pytest.approx(0.18)
    assert second.active
    assert second.committed_direction == 1
    assert second.committed_priority == 2
    assert second.pending_direction == 0
    assert second.reason == "side_obstacle_direction_committed"
    assert second.steering_angle_rad == pytest.approx(0.18)


def test_repeated_evidence_cannot_confirm_a_pending_side():
    committer = SideObstacleCommitter()
    observation = right_obstacle(0.34)

    first = committer.update(observation, -0.10, 100)
    repeated = committer.update(observation, 0.22, 100)

    assert first.confirmation_count == 1
    assert not repeated.evidence_is_new
    assert repeated.committed_direction == 0
    assert repeated.confirmation_count == 1
    assert repeated.steering_angle_rad == pytest.approx(-0.10)
    assert repeated.pending_priority == 2


def test_repeated_evidence_keeps_the_observation_that_was_actually_applied():
    committer = SideObstacleCommitter()
    original = right_obstacle(0.34)
    contradictory = left_obstacle(0.34)

    first = committer.update(original, 0.0, 100)
    repeated = committer.update(contradictory, 0.0, 100)

    assert repeated.reason == "repeated_scan_target_held"
    assert repeated.observation is first.observation
    assert repeated.observation.avoid_direction == 1
    assert repeated.evidence_priority == first.evidence_priority == 2


def test_two_supporting_scans_may_span_one_neutral_dropout():
    committer = SideObstacleCommitter()

    first = committer.update(far_right_sector(), 0.02, 1)
    dropout = committer.update(clear_scan(), -0.03, 2)
    committed = committer.update(far_right_sector(), 0.01, 3)

    assert first.confirmation_count == 1
    assert not dropout.active
    assert dropout.reason == "pending_side_obstacle_dropout_grace"
    assert dropout.pending_direction == 1
    assert dropout.confirmation_count == 1
    assert dropout.pending_neutral_count == 1
    assert dropout.steering_angle_rad == pytest.approx(-0.03)
    assert committed.active
    assert committed.committed_direction == 1
    assert committed.pending_neutral_count == 0
    assert committed.reason == "side_obstacle_direction_committed"


def test_second_neutral_scan_clears_pending_confirmation_credit():
    committer = SideObstacleCommitter()

    committer.update(far_right_sector(), 0.0, 1)
    first_dropout = committer.update(clear_scan(), 0.0, 2)
    second_dropout = committer.update(clear_scan(), 0.0, 3)
    restarted = committer.update(far_right_sector(), 0.0, 4)

    assert first_dropout.pending_neutral_count == 1
    assert second_dropout.pending_direction == 0
    assert second_dropout.confirmation_count == 0
    assert second_dropout.pending_neutral_count == 0
    assert second_dropout.reason == "pending_side_obstacle_dropout_expired"
    assert not restarted.active
    assert restarted.confirmation_count == 1


def test_repeated_neutral_scan_does_not_consume_dropout_grace_twice():
    committer = SideObstacleCommitter()

    committer.update(far_right_sector(), 0.0, 1)
    dropout = committer.update(clear_scan(), 0.0, 2)
    repeated = committer.update(clear_scan(), 0.10, 2)
    committed = committer.update(far_right_sector(), 0.0, 3)

    assert dropout.pending_neutral_count == 1
    assert not repeated.evidence_is_new
    assert repeated.pending_neutral_count == 1
    assert repeated.reason == "repeated_scan_target_held"
    assert committed.active


def test_bilateral_evidence_immediately_clears_pending_credit():
    committer = SideObstacleCommitter()
    bilateral = observe(
        scan_with_clusters((-30.0, 0.40, 4), (30.0, 0.40, 4))
    )

    committer.update(far_right_sector(), 0.0, 1)
    decision = committer.update(bilateral, 0.0, 2)

    assert bilateral.reason == "bilateral_obstacle_ambiguous"
    assert decision.pending_direction == 0
    assert decision.confirmation_count == 0
    assert decision.pending_neutral_count == 0


def test_opposite_evidence_after_dropout_restarts_credit_immediately():
    committer = SideObstacleCommitter()

    committer.update(far_right_sector(), 0.0, 1)
    committer.update(clear_scan(), 0.0, 2)
    replaced = committer.update(far_left_sector(), 0.0, 3)
    committed = committer.update(far_left_sector(), 0.0, 4)

    assert not replaced.active
    assert replaced.pending_direction == -1
    assert replaced.confirmation_count == 1
    assert replaced.pending_neutral_count == 0
    assert replaced.reason == "pending_side_obstacle_replaced_by_opposite"
    assert committed.active
    assert committed.committed_direction == -1


def test_zero_dropout_grace_preserves_consecutive_scan_requirement():
    committer = SideObstacleCommitter(
        SideObstacleCommitmentConfig(pending_neutral_grace_scans=0)
    )

    committer.update(far_right_sector(), 0.0, 1)
    dropout = committer.update(clear_scan(), 0.0, 2)
    restarted = committer.update(far_right_sector(), 0.0, 3)

    assert dropout.pending_direction == 0
    assert not restarted.active
    assert restarted.confirmation_count == 1


def test_pending_priority_change_restarts_two_scan_confirmation():
    committer = SideObstacleCommitter()

    far = committer.update(far_right_sector(), 0.0, 1)
    near = committer.update(right_obstacle(), 0.0, 2)
    confirmed = committer.update(right_obstacle(), 0.0, 3)

    assert far.confirmation_count == 1
    assert far.pending_priority == 1
    assert near.confirmation_count == 1
    assert near.pending_priority == 2
    assert near.committed_direction == 0
    assert confirmed.committed_direction == 1
    assert confirmed.committed_priority == 2


def test_committed_target_changes_below_material_innovation_threshold():
    committer = SideObstacleCommitter()
    baseline = right_obstacle(0.52)
    committer.update(baseline, -0.10, 1)
    committed = committer.update(baseline, -0.10, 2)
    stronger = committer.update(right_obstacle(0.34), 0.22, 3)

    assert committed.steering_angle_rad == pytest.approx(0.14)
    assert stronger.steering_angle_rad - committed.steering_angle_rad == pytest.approx(
        0.025
    )
    assert stronger.steering_angle_rad > 0.0


def test_right_commitment_removes_alternating_small_and_wrong_requests():
    committer = SideObstacleCommitter()
    observation = right_obstacle(0.40)
    committer.update(observation, -0.12, 1)
    committed = committer.update(observation, 0.02, 2)

    decisions = [committed]
    for evidence_id, request in enumerate(
        (-0.14, 0.04, -0.12, 0.02),
        start=3,
    ):
        decisions.append(
            committer.update(observation, request, evidence_id)
        )

    assert all(decision.active for decision in decisions)
    assert all(
        math.isfinite(decision.steering_angle_rad)
        and 0.14 <= decision.steering_angle_rad <= 0.22
        for decision in decisions
    )


def test_release_needs_five_distinct_clear_scans():
    committer = SideObstacleCommitter()
    committer.update(right_obstacle(), -0.10, 1)
    committer.update(right_obstacle(), -0.10, 2)

    first = committer.update(clear_scan(), -0.08, 3)
    second = committer.update(clear_scan(), -0.08, 4)
    third = committer.update(clear_scan(), -0.08, 5)
    fourth = committer.update(clear_scan(), -0.08, 6)
    released = committer.update(clear_scan(), -0.08, 7)

    assert first.active and second.active and third.active and fourth.active
    assert first.steering_angle_rad > 0.0
    assert second.steering_angle_rad > 0.0
    assert third.steering_angle_rad > 0.0
    assert fourth.steering_angle_rad > 0.0
    assert not released.active
    assert released.reason == "side_obstacle_commitment_released"
    assert released.steering_angle_rad == pytest.approx(-0.08)


def test_opposite_side_requires_two_scans_before_commit_switch():
    committer = SideObstacleCommitter()
    committer.update(right_obstacle(), 0.0, 1)
    committer.update(right_obstacle(), 0.0, 2)

    first_left = committer.update(left_obstacle(), 0.0, 3)
    second_left = committer.update(left_obstacle(), 0.0, 4)

    assert first_left.enforced_direction == -1
    assert first_left.pending_direction == -1
    assert first_left.steering_angle_rad < 0.0
    assert second_left.committed_direction == -1
    assert second_left.steering_angle_rad < 0.0


def test_near_commit_cannot_be_reversed_by_lower_priority_sector():
    committer = SideObstacleCommitter()
    committer.update(right_obstacle(), 0.0, 1)
    committed = committer.update(right_obstacle(), 0.0, 2)

    held = [
        committer.update(far_left_sector(), 0.0, evidence_id)
        for evidence_id in range(3, 7)
    ]
    released = committer.update(far_left_sector(), 0.0, 7)
    pending = committer.update(far_left_sector(), 0.0, 8)
    switched = committer.update(far_left_sector(), 0.0, 9)

    assert committed.committed_priority == 2
    assert all(decision.active for decision in held)
    assert all(decision.enforced_direction == 1 for decision in held)
    assert all(
        decision.reason == "lower_priority_opposite_suppressed"
        for decision in held
    )
    assert not released.active
    assert released.committed_direction == 0
    assert released.reason == "side_obstacle_commitment_released"
    assert not pending.active
    assert pending.pending_direction == -1
    assert pending.pending_priority == 1
    assert switched.active
    assert switched.committed_direction == -1
    assert switched.committed_priority == 1


def test_near_priority_can_take_over_opposite_far_commitment():
    committer = SideObstacleCommitter()
    committer.update(far_right_sector(), 0.0, 1)
    far_commit = committer.update(far_right_sector(), 0.0, 2)

    pending = committer.update(left_obstacle(), 0.0, 3)
    near_commit = committer.update(left_obstacle(), 0.0, 4)

    assert far_commit.committed_priority == 1
    assert pending.enforced_direction == -1
    assert pending.pending_priority == 2
    assert near_commit.committed_direction == -1
    assert near_commit.committed_priority == 2


def test_same_direction_near_evidence_upgrades_far_commitment():
    committer = SideObstacleCommitter()
    committer.update(far_right_sector(), 0.0, 1)
    far_commit = committer.update(far_right_sector(), 0.0, 2)
    upgraded = committer.update(right_obstacle(), 0.0, 3)

    assert far_commit.committed_priority == 1
    assert upgraded.committed_direction == 1
    assert upgraded.committed_priority == 2


def test_repeated_lower_priority_opposite_cannot_advance_release():
    committer = SideObstacleCommitter()
    committer.update(right_obstacle(), 0.0, 1)
    committer.update(right_obstacle(), 0.0, 2)

    first = committer.update(far_left_sector(), 0.0, 3)
    repeated = committer.update(far_left_sector(), 0.0, 3)

    assert first.release_count == 1
    assert repeated.release_count == 1
    assert repeated.reason == "repeated_scan_target_held"


def test_invalid_observation_protocol_clears_commitment():
    committer = SideObstacleCommitter()
    committer.update(right_obstacle(), 0.0, 1)
    committer.update(right_obstacle(), 0.0, 2)
    malformed = replace(right_obstacle(), evidence_priority=0)

    decision = committer.update(malformed, 0.05, 3)

    assert not decision.input_valid
    assert not decision.active
    assert decision.reason == "side_observation_protocol_invalid"
    assert committer.committed_direction == 0


def test_invalid_scan_or_nonfinite_request_clears_old_commitment():
    committer = SideObstacleCommitter()
    committer.update(right_obstacle(), 0.0, 1)
    committer.update(right_obstacle(), 0.0, 2)
    invalid = observe_side_obstacles([], 0.0, 0.1, 0.05, 10.0)

    decision = committer.update(invalid, 0.05, 3)

    assert not decision.input_valid
    assert not decision.active
    assert committer.committed_direction == 0
    assert decision.steering_angle_rad == pytest.approx(0.05)


def test_invalid_scan_clears_pending_dropout_credit():
    committer = SideObstacleCommitter()
    committer.update(far_right_sector(), 0.0, 1)
    committer.update(clear_scan(), 0.0, 2)
    invalid = observe_side_obstacles([], 0.0, 0.1, 0.05, 10.0)

    cleared = committer.update(invalid, 0.0, 3)
    restarted = committer.update(far_right_sector(), 0.0, 4)

    assert not cleared.input_valid
    assert cleared.pending_neutral_count == 0
    assert restarted.confirmation_count == 1
    assert not restarted.active
