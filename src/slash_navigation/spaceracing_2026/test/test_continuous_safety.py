import math
import sys
from pathlib import Path

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.continuous_safety import (  # noqa: E402
    ContinuousSafetyConfig,
    PreparedScan,
    RECOVERY_COMMIT_1P4,
    RECOVERY_LATCH_1P2,
    RECOVERY_NORMAL,
    RecoveryClusterCommitter,
    certify_tail,
    continuity_context_allowed,
    continuity_steering_candidate,
    prepare_scan_points,
)


def _prepared_point(point, *, receipt_age_s=0.0):
    points = np.asarray([point], dtype=float)
    points.setflags(write=False)
    return PreparedScan(
        points_vehicle_m=points,
        source_stamp_ns=1,
        receipt_age_s=receipt_age_s,
    )


@pytest.mark.parametrize(
    "overrides",
    (
        {"wheelbase_m": 0.0},
        {"vehicle_width_m": math.nan},
        {"maximum_scan_age_s": -0.01},
        {"laser_x_offset_m": -0.01},
        {"control_delay_s": math.inf},
        {
            "continuity_admission_clearance_m": 0.10,
            "continuity_hold_clearance_m": 0.11,
        },
        {
            "recovery_admission_clearance_m": 0.10,
            "recovery_hold_clearance_m": 0.11,
        },
        {
            "recovery_speed_mps": 1.20,
            "recovery_fallback_speed_mps": 1.40,
        },
        {"release_confirm_scans": 0},
        {"release_confirm_scans": 1.5},
        {"release_confirm_scans": True},
        {"continuity_enabled": 1},
        {"curve_fast_experiment_enabled": 1},
        {"curve_fast_speed_schedule_divider": 0},
        {"curve_fast_speed_schedule_divider": 1.5},
        {"curve_fast_speed_schedule_divider": True},
    ),
)
def test_configuration_rejects_invalid_safety_limits(overrides):
    with pytest.raises(ValueError):
        ContinuousSafetyConfig(**overrides)


def test_registered_recovery_admission_rejects_marginal_failed_lap_entries():
    config = ContinuousSafetyConfig()

    assert not config.continuity_enabled
    assert config.recovery_admission_clearance_m == pytest.approx(0.200)
    assert 0.136 < config.recovery_admission_clearance_m
    assert 0.1896 < config.recovery_admission_clearance_m
    assert 0.2170 > config.recovery_admission_clearance_m
    assert config.recovery_hold_clearance_m == pytest.approx(0.110)
    assert config.vehicle_length_m == pytest.approx(0.55)
    assert config.vehicle_width_m == pytest.approx(0.293)
    assert not config.curve_fast_experiment_enabled
    assert config.curve_fast_recovery_speed_mps == pytest.approx(1.90)
    assert config.curve_fast_speed_schedule_divider == 2


def test_continuity_context_requires_a_confirmed_low_curvature_straight():
    arguments = dict(
        base_steering_rad=0.04,
        previous_steering_rad=0.05,
        v5_straight=True,
        fresh_straight_confirmed=True,
        parent_candidate_valid=True,
        recovery_cluster_active=False,
        obstacle_mode=False,
    )

    enabled = ContinuousSafetyConfig(continuity_enabled=True)

    assert not continuity_context_allowed(**arguments)
    assert continuity_context_allowed(**arguments, config=enabled)
    for override in (
        {"base_steering_rad": 0.061},
        {"previous_steering_rad": -0.061},
        {"v5_straight": False},
        {"fresh_straight_confirmed": False},
        {"parent_candidate_valid": False},
        {"recovery_cluster_active": True},
        {"obstacle_mode": True},
        {"base_steering_rad": math.nan},
    ):
        assert not continuity_context_allowed(
            **{**arguments, **override},
            config=enabled,
        )


def test_scan_preparation_rejects_stale_or_nonfinite_evidence():
    ranges = np.full(181, 3.0)
    arguments = dict(
        ranges=ranges,
        angle_min_rad=-math.pi / 2.0,
        angle_increment_rad=math.pi / 180.0,
        range_max_m=30.0,
        source_stamp_ns=1,
        receipt_age_s=0.01,
    )

    assert prepare_scan_points(**arguments) is not None
    assert prepare_scan_points(
        **{**arguments, "receipt_age_s": 0.051}
    ) is None
    assert prepare_scan_points(
        **{**arguments, "angle_increment_rad": math.nan}
    ) is None
    assert prepare_scan_points(
        **{**arguments, "range_max_m": math.inf}
    ) is None
    assert prepare_scan_points(
        **{**arguments, "ranges": np.full(181, math.nan)}
    ) is None


def test_scan_preparation_filters_no_return_samples_and_is_immutable():
    ranges = np.full(181, 3.0)
    ranges[::10] = math.inf

    prepared = prepare_scan_points(
        ranges,
        -math.pi / 2.0,
        math.pi / 180.0,
        30.0,
        123,
        0.01,
    )

    assert prepared is not None
    assert prepared.source_stamp_ns == 123
    assert prepared.points_vehicle_m.shape == (162, 2)
    assert not prepared.points_vehicle_m.flags.writeable


def test_continuity_candidate_is_bounded_around_v5_command():
    config = ContinuousSafetyConfig(
        continuity_residual_angle_rad=0.008,
    )

    candidate = continuity_steering_candidate(0.30, 0.10, config)

    assert candidate is not None
    assert abs(candidate - 0.30) <= 0.008 + 1.0e-12
    assert abs(candidate - 0.10) < abs(0.30 - 0.10)
    assert continuity_steering_candidate(0.30, math.nan, config) is None


@pytest.mark.parametrize(
    "base",
    np.linspace(-0.4189, 0.4189, 33),
)
def test_continuity_residual_is_exactly_bounded_across_steering_range(base):
    config = ContinuousSafetyConfig(
        continuity_residual_angle_rad=0.008,
    )
    previous = base - math.copysign(0.25, base if base else 1.0)

    candidate = continuity_steering_candidate(base, previous, config)

    if base * previous < 0.0 and min(abs(base), abs(previous)) > 0.02:
        assert candidate is None
    else:
        assert candidate is not None
        assert abs(candidate - base) <= 0.008 + 1.0e-12


def test_continuity_candidate_rejects_a_strong_sign_reversal():
    assert continuity_steering_candidate(0.12, -0.10) is None

    small_candidate = continuity_steering_candidate(0.01, -0.01)
    assert small_candidate is not None
    assert abs(small_candidate - 0.01) <= 0.008 + 1.0e-12


def test_braking_tail_grows_and_clearance_falls_with_speed_and_scan_age():
    config = ContinuousSafetyConfig(
        maximum_scan_age_s=0.50,
        control_delay_s=0.0,
        stopping_margin_m=0.0,
        safe_deceleration_mps2=5.0,
        rollout_step_m=0.01,
    )
    obstacle = (0.80, 0.30)
    fresh = _prepared_point(obstacle, receipt_age_s=0.0)
    older = _prepared_point(obstacle, receipt_age_s=0.30)

    slow = certify_tail(fresh, 0.0, 1.0, 0.30, config)
    fast = certify_tail(fresh, 0.0, 2.0, 0.30, config)
    aged = certify_tail(older, 0.0, 1.0, 0.30, config)

    assert slow.tail_distance_m == pytest.approx(0.10)
    assert fast.tail_distance_m == pytest.approx(0.40)
    assert aged.tail_distance_m == pytest.approx(0.40)
    assert slow.minimum_clearance_m > fast.minimum_clearance_m
    assert aged.minimum_clearance_m == pytest.approx(
        fast.minimum_clearance_m
    )
    assert slow.valid
    assert not fast.valid
    assert not aged.valid


def test_tail_certificate_fails_closed_without_fresh_finite_evidence():
    config = ContinuousSafetyConfig(maximum_scan_age_s=0.05)
    stale = _prepared_point((1.0, 1.0), receipt_age_s=0.051)

    assert certify_tail(None, 0.0, 1.0, 0.1, config).reason == "no_fresh_scan"
    assert certify_tail(
        stale,
        0.0,
        1.0,
        0.1,
        config,
    ).reason == "stale_scan"
    assert certify_tail(
        _prepared_point((1.0, 1.0)),
        math.nan,
        1.0,
        0.1,
        config,
    ).reason == "nonfinite_input"


def test_recovery_commitment_can_only_move_from_1p4_to_1p2_in_cluster():
    committer = RecoveryClusterCommitter()

    entry = committer.update(True, 1.20, True, 100)
    assert entry.state == RECOVERY_COMMIT_1P4
    assert entry.speed_mps == pytest.approx(1.40)

    continuing = committer.update(True, 1.20, True, 200)
    assert continuing.state == RECOVERY_COMMIT_1P4
    assert continuing.speed_mps == pytest.approx(1.40)

    revoked = committer.update(True, 1.20, False, 300)
    assert revoked.state == RECOVERY_LATCH_1P2
    assert revoked.speed_mps == pytest.approx(1.20)

    no_late_uplift = committer.update(True, 1.20, True, 400)
    assert no_late_uplift.state == RECOVERY_LATCH_1P2
    assert no_late_uplift.speed_mps == pytest.approx(1.20)


def test_negative_entry_cannot_gain_a_late_uplift():
    committer = RecoveryClusterCommitter()

    entry = committer.update(True, 1.20, False, 100)
    later_positive = committer.update(True, 1.20, True, 200)

    assert entry.state == RECOVERY_LATCH_1P2
    assert entry.speed_mps == pytest.approx(1.20)
    assert later_positive.state == RECOVERY_LATCH_1P2
    assert later_positive.speed_mps == pytest.approx(1.20)


def test_release_needs_distinct_scans_and_holds_the_latched_speed():
    committer = RecoveryClusterCommitter()
    committer.update(True, 1.20, False, 100)

    first = committer.update(False, 2.50, True, 200)
    repeated = committer.update(False, 2.50, True, 200)
    negative = committer.update(False, 2.50, False, 300)
    same_stamp = committer.update(False, 2.50, True, 300)
    next_positive = committer.update(False, 2.50, True, 400)
    released = committer.update(False, 2.50, True, 500)

    assert first.state == RECOVERY_LATCH_1P2
    assert first.speed_mps == pytest.approx(1.20)
    assert first.reason == "release_pending"
    assert repeated.state == RECOVERY_LATCH_1P2
    assert repeated.speed_mps == pytest.approx(1.20)
    assert negative.state == RECOVERY_LATCH_1P2
    assert negative.speed_mps == pytest.approx(1.20)
    assert same_stamp.state == RECOVERY_LATCH_1P2
    assert same_stamp.speed_mps == pytest.approx(1.20)
    assert next_positive.state == RECOVERY_LATCH_1P2
    assert next_positive.speed_mps == pytest.approx(1.20)
    assert released.state == RECOVERY_NORMAL
    assert released.speed_mps == pytest.approx(2.50)
    assert released.reason == "release_confirmed"


def test_negative_exit_evidence_revokes_an_old_1p4_commitment():
    committer = RecoveryClusterCommitter()
    committer.update(True, 1.20, True, 100)

    decision = committer.update(False, 2.50, False, 200)

    assert decision.state == RECOVERY_LATCH_1P2
    assert decision.speed_mps == pytest.approx(1.20)
    assert decision.reason == "release_pending"


def test_lower_or_nonfinite_parent_speed_is_never_raised_by_commitment():
    low_parent = RecoveryClusterCommitter().update(True, 0.0, True, 100)
    nonfinite_parent = RecoveryClusterCommitter().update(
        True,
        math.nan,
        True,
        100,
    )

    assert low_parent.state == RECOVERY_LATCH_1P2
    assert low_parent.speed_mps == 0.0
    assert nonfinite_parent.state == RECOVERY_LATCH_1P2
    assert nonfinite_parent.speed_mps == 0.0
