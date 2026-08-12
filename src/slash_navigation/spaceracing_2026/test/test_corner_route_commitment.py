"""Tests for phased, ROS-independent local route commitment."""

import math
from pathlib import Path
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.corner_route_commitment import (  # noqa: E402
    CornerRouteCommitment,
    CornerRouteCommitmentConfig,
    PHASE_APEX,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_IDLE,
    SameTurnRecoveryReentryLockout,
)


def _observe_and_commit(
    commitment,
    frame,
    steering,
    certified=True,
    clearance_gain=0.0,
    apex_continuation_certified=False,
    **observe_kwargs
):
    observation = commitment.observe(
        frame,
        steering,
        **observe_kwargs
    )
    decision = commitment.commit(
        observation,
        certified,
        candidate_clearance_gain_m=clearance_gain,
        apex_continuation_certified=apex_continuation_certified,
    )
    return observation, decision


@pytest.mark.parametrize(
    "overrides",
    (
        {"turn_confirmation_frames": 1},
        {"turn_confirmation_frames": 3},
        {"minimum_entry_frames": 0},
        {"minimum_apex_frames": 2},
        {"minimum_apex_frames": 1.5},
        {"maximum_apex_frames": 0},
        {"maximum_apex_frames": True},
        {"apex_continuation_start_frame": 0},
        {"apex_continuation_start_frame": True},
        {"apex_continuation_start_frame": 3},
        {"apex_continuation_start_frame": 8},
        {
            "minimum_apex_frames": 4,
            "maximum_apex_frames": 3,
        },
        {"minimum_exit_frames": True},
        {"clearance_credit_confirmation_frames": 1},
        {"clearance_credit_confirmation_frames": 1.5},
        {"release_threshold_rad": 0.061},
        {"exit_threshold_rad": 0.15},
        {"apex_threshold_rad": math.nan},
        {"residual_target_rad": 0.0},
        {"apex_residual_target_rad": 0.0},
        {"apex_residual_target_rad": 0.04},
        {"exit_residual_target_rad": -0.001},
        {"exit_residual_target_rad": math.nan},
        {"exit_residual_target_rad": 0.04},
        {
            "residual_target_rad": 0.01,
            "residual_slew_per_frame_rad": 0.02,
        },
        {"clearance_credit_cap_m": -0.1},
    ),
)
def test_configuration_rejects_invalid_limits(overrides):
    with pytest.raises(ValueError):
        CornerRouteCommitmentConfig(**overrides)


def test_registered_thresholds_targets_and_holds():
    config = CornerRouteCommitmentConfig()

    assert config.turn_confirmation_frames == 2
    assert config.entry_threshold_rad == pytest.approx(0.060)
    assert config.apex_threshold_rad == pytest.approx(0.140)
    assert config.exit_threshold_rad == pytest.approx(0.100)
    assert config.release_threshold_rad == pytest.approx(0.045)
    assert config.minimum_entry_frames == 2
    assert config.minimum_apex_frames == 3
    assert config.maximum_apex_frames == 7
    assert config.apex_continuation_start_frame == 5
    assert config.minimum_exit_frames == 2
    assert config.residual_target_rad == pytest.approx(0.035)
    assert config.apex_residual_target_rad == pytest.approx(0.0175)
    assert config.exit_residual_target_rad == 0.0
    assert config.residual_slew_per_frame_rad == pytest.approx(0.0175)
    assert config.clearance_credit_cap_m == pytest.approx(0.035)
    assert config.clearance_credit_confirmation_frames == 2


def test_turn_sign_requires_two_distinct_frames():
    commitment = CornerRouteCommitment()

    first = commitment.observe(10, 0.08)
    repeated = commitment.observe(10, 0.08)
    second = commitment.observe(11, 0.08)

    assert first.phase == PHASE_IDLE
    assert first.turn_confirmation_count == 1
    assert first.target_residual_rad == 0.0
    assert repeated is first
    assert repeated.turn_confirmation_count == 1
    assert second.phase == PHASE_ENTRY
    assert second.turn_sign == 1
    assert second.phase_frame_count == 1
    assert second.target_residual_rad == pytest.approx(-0.035)


def test_external_trend_signals_gate_entry_and_release_at_apex():
    commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(minimum_entry_frames=2)
    )

    denied = commitment.observe(1, 0.10, entry_allowed=False)
    armed = commitment.observe(2, 0.10, entry_allowed=True)
    entry = commitment.observe(3, 0.10, entry_allowed=True)
    commitment.commit(entry, True)
    held = commitment.observe(4, 0.12, apex_detected=False)
    commitment.commit(held, True)
    apex = commitment.observe(5, 0.12, apex_detected=True)

    assert denied.phase == PHASE_IDLE
    assert denied.reason == "entry_not_allowed"
    assert armed.phase == PHASE_IDLE
    assert entry.phase == PHASE_ENTRY
    assert held.phase == PHASE_ENTRY
    assert apex.phase == PHASE_APEX
    assert apex.target_residual_rad == pytest.approx(0.0175)


def test_left_turn_runs_monotonic_entry_apex_exit_sequence():
    commitment = CornerRouteCommitment()

    _observe_and_commit(commitment, 1, 0.08, certified=False)
    entry1, entry_decision1 = _observe_and_commit(
        commitment,
        2,
        0.08,
        clearance_gain=0.02,
    )
    entry2, entry_decision2 = _observe_and_commit(
        commitment,
        3,
        0.16,
        clearance_gain=0.03,
    )
    apex1, apex_decision1 = _observe_and_commit(
        commitment,
        4,
        0.16,
        clearance_gain=0.10,
    )
    apex2, apex_decision2 = _observe_and_commit(
        commitment,
        5,
        0.09,
    )
    apex3, apex_decision3 = _observe_and_commit(
        commitment,
        6,
        0.09,
    )
    exit1, exit_decision1 = _observe_and_commit(
        commitment,
        7,
        0.09,
    )
    exit2, exit_decision2 = _observe_and_commit(
        commitment,
        8,
        0.04,
    )
    released, released_decision = _observe_and_commit(
        commitment,
        9,
        0.04,
        certified=False,
    )

    assert (entry1.phase, entry2.phase) == (
        PHASE_ENTRY,
        PHASE_ENTRY,
    )
    assert entry1.target_residual_rad == pytest.approx(-0.035)
    assert entry_decision1.applied_residual_rad == pytest.approx(-0.0175)
    assert entry_decision2.applied_residual_rad == pytest.approx(-0.035)
    assert entry_decision1.clearance_credit_m == 0.0
    assert entry_decision1.clearance_credit_confirmation_count == 1
    assert not entry_decision1.clearance_credit_valid
    assert entry_decision1.clearance_credit_source_frame == 2
    assert entry2.clearance_credit_m == 0.0
    assert entry2.clearance_credit_confirmation_count == 1
    assert not entry2.clearance_credit_valid
    assert entry2.clearance_credit_source_frame == 2
    assert entry_decision2.clearance_credit_m == pytest.approx(0.03)
    assert entry_decision2.clearance_credit_confirmation_count == 2
    assert entry_decision2.clearance_credit_valid
    assert entry_decision2.clearance_credit_source_frame == 3

    assert [item.phase for item in (apex1, apex2, apex3)] == [
        PHASE_APEX,
        PHASE_APEX,
        PHASE_APEX,
    ]
    assert all(
        item.target_residual_rad == pytest.approx(0.0175)
        for item in (apex1, apex2, apex3)
    )
    assert [
        item.applied_residual_rad
        for item in (
            apex_decision1,
            apex_decision2,
            apex_decision3,
        )
    ] == pytest.approx([-0.0175, 0.0, 0.0175])
    assert apex_decision3.clearance_credit_m == pytest.approx(0.03)
    assert apex_decision3.clearance_credit_confirmation_count == 2
    assert apex_decision3.clearance_credit_valid
    assert apex_decision3.clearance_credit_source_frame == 3

    assert [item.phase for item in (exit1, exit2)] == [
        PHASE_EXIT,
        PHASE_EXIT,
    ]
    assert all(
        item.target_residual_rad == 0.0
        for item in (exit1, exit2)
    )
    assert [
        item.applied_residual_rad
        for item in (
            exit_decision1,
            exit_decision2,
        )
    ] == pytest.approx([0.0, 0.0])
    assert all(
        item.clearance_credit_m == 0.0
        for item in (
            exit_decision1,
            exit_decision2,
        )
    )
    assert released.phase == PHASE_IDLE
    assert released_decision.applied_residual_rad == 0.0
    assert released_decision.clearance_credit_m == 0.0


def test_right_turn_uses_mirrored_phase_targets():
    commitment = CornerRouteCommitment()

    commitment.observe(1, -0.08)
    entry = commitment.observe(2, -0.08)
    commitment.commit(entry, True)
    commitment.commit(commitment.observe(3, -0.16), True)
    apex = commitment.observe(4, -0.16)

    assert entry.turn_sign == -1
    assert entry.target_residual_rad == pytest.approx(0.035)
    assert apex.phase == PHASE_APEX
    assert apex.target_residual_rad == pytest.approx(-0.0175)


@pytest.mark.parametrize(
    "turn_sign",
    (1, -1),
)
def test_configured_exit_residual_opens_steering_with_mirrored_target(
    turn_sign,
):
    commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            exit_residual_target_rad=0.0175,
        )
    )
    steering = 0.08 * turn_sign
    apex_steering = 0.16 * turn_sign
    exit_steering = 0.09 * turn_sign

    _observe_and_commit(commitment, 1, steering, certified=False)
    _observe_and_commit(commitment, 2, steering)
    _observe_and_commit(commitment, 3, apex_steering)
    _observe_and_commit(commitment, 4, apex_steering)
    _observe_and_commit(commitment, 5, exit_steering)
    _observe_and_commit(commitment, 6, exit_steering)
    exit_observation, exit_decision = _observe_and_commit(
        commitment,
        7,
        exit_steering,
    )
    held_observation, held_decision = _observe_and_commit(
        commitment,
        8,
        exit_steering,
    )

    expected_target = -turn_sign * 0.0175
    assert exit_observation.phase == PHASE_EXIT
    assert exit_observation.target_residual_rad == pytest.approx(
        expected_target
    )
    assert exit_decision.applied_residual_rad == pytest.approx(0.0)
    assert held_observation.phase == PHASE_EXIT
    assert held_observation.target_residual_rad == pytest.approx(
        expected_target
    )
    assert held_decision.applied_residual_rad == pytest.approx(
        expected_target
    )


def test_phases_never_reverse_when_steering_grows_again():
    commitment = CornerRouteCommitment()

    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(commitment, 2, 0.08)
    _observe_and_commit(commitment, 3, 0.16)
    apex, _ = _observe_and_commit(commitment, 4, 0.16)
    _observe_and_commit(commitment, 5, 0.09)
    _observe_and_commit(commitment, 6, 0.09)
    exit_observation, _ = _observe_and_commit(commitment, 7, 0.09)
    still_exit, _ = _observe_and_commit(commitment, 8, 0.20)

    assert apex.phase == PHASE_APEX
    assert exit_observation.phase == PHASE_EXIT
    assert still_exit.phase == PHASE_EXIT


def test_apex_frame_limit_allows_seven_observations_then_forces_exit():
    commitment = CornerRouteCommitment()

    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(
        commitment,
        2,
        0.08,
        clearance_gain=0.02,
    )
    _observe_and_commit(
        commitment,
        3,
        0.16,
        clearance_gain=0.03,
    )
    apex = [
        _observe_and_commit(
            commitment,
            frame,
            0.16,
            apex_continuation_certified=frame >= 8,
        )
        for frame in range(4, 11)
    ]
    forced_observation = commitment.observe(11, 0.16)
    repeated = commitment.observe(11, 0.16)
    forced_decision = commitment.commit(forced_observation, True)

    assert [item[0].phase for item in apex] == [PHASE_APEX] * 7
    assert [
        item[1].applied_residual_rad for item in apex
    ] == pytest.approx(
        [-0.0175, 0.0, 0.0175, 0.0175, 0.0175, 0.0175, 0.0175]
    )
    assert forced_observation.phase == PHASE_EXIT
    assert forced_observation.reason == "apex_frame_limit_exit"
    assert forced_observation.phase_frame_count == 1
    assert forced_observation.target_residual_rad == 0.0
    assert forced_observation.clearance_credit_m == 0.0
    assert forced_observation.clearance_credit_confirmation_count == 0
    assert not forced_observation.clearance_credit_valid
    assert forced_observation.clearance_credit_source_frame == -1
    assert repeated is forced_observation
    assert forced_decision.applied_residual_rad == 0.0


def test_apex_frame_limit_stays_in_exit_until_release_and_reconfirmation():
    commitment = CornerRouteCommitment()

    commitment.observe(1, 0.08)
    commitment.observe(2, 0.08)
    commitment.observe(3, 0.16)
    for frame in range(4, 12):
        forced = commitment.observe(frame, 0.16)
    still_exit = commitment.observe(12, 0.16)
    released = commitment.observe(13, 0.04)
    still_idle = commitment.observe(14, 0.04)
    awaiting = commitment.observe(15, 0.08)
    reentered = commitment.observe(16, 0.08)

    assert forced.phase == PHASE_EXIT
    assert forced.reason == "apex_frame_limit_exit"
    assert still_exit.phase == PHASE_EXIT
    assert released.phase == PHASE_IDLE
    assert still_idle.phase == PHASE_IDLE
    assert awaiting.phase == PHASE_IDLE
    assert awaiting.reason == "awaiting_turn_confirmation"
    assert reentered.phase == PHASE_ENTRY


@pytest.mark.parametrize(
    "reset_kwargs, expected_reason",
    (
        ({"negative_evidence": True}, "negative_evidence_reset"),
        ({"recovery_active": True}, "recovery_reset"),
    ),
)
def test_negative_or_recovery_evidence_preempts_apex_frame_limit(
    reset_kwargs,
    expected_reason,
):
    commitment = CornerRouteCommitment()

    commitment.observe(1, 0.08)
    commitment.observe(2, 0.08)
    commitment.observe(3, 0.16)
    for frame in range(4, 11):
        commitment.observe(frame, 0.16)
    reset = commitment.observe(11, 0.16, **reset_kwargs)

    assert reset.phase == PHASE_IDLE
    assert reset.reason == expected_reason
    assert reset.reset_occurred
    assert reset.target_residual_rad == 0.0


def _advance_to_apex_continuation(commitment):
    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(
        commitment,
        2,
        0.08,
        clearance_gain=0.02,
    )
    _observe_and_commit(
        commitment,
        3,
        0.16,
        clearance_gain=0.03,
    )
    for frame in range(4, 8):
        _observe_and_commit(commitment, frame, 0.16)
    return commitment.observe(8, 0.16)


def test_certified_apex_continuation_remains_in_apex():
    commitment = CornerRouteCommitment()
    continuation = _advance_to_apex_continuation(commitment)

    decision = commitment.commit(
        continuation,
        True,
        apex_continuation_certified=True,
    )

    assert continuation.phase == PHASE_APEX
    assert continuation.phase_frame_count == 5
    assert decision.phase == PHASE_APEX
    assert decision.applied_residual_rad == pytest.approx(0.0175)
    assert decision.committed


def test_rejected_apex_continuation_clears_residual_and_enters_exit():
    commitment = CornerRouteCommitment()
    continuation = _advance_to_apex_continuation(commitment)

    decision = commitment.commit(
        continuation,
        True,
        apex_continuation_certified=False,
    )

    assert decision.phase == PHASE_EXIT
    assert decision.phase_frame_count == 1
    assert decision.reason == "apex_continuation_rejected"
    assert decision.applied_residual_rad == 0.0
    assert not decision.committed
    assert not decision.phase_retained
    assert decision.clearance_credit_m == 0.0
    assert not decision.clearance_credit_valid


def test_repeated_rejected_apex_continuation_is_idempotent():
    commitment = CornerRouteCommitment()
    continuation = _advance_to_apex_continuation(commitment)

    first = commitment.commit(
        continuation,
        True,
        apex_continuation_certified=False,
    )
    repeated = commitment.commit(
        continuation,
        True,
        apex_continuation_certified=False,
    )

    assert repeated is first
    assert repeated.phase == PHASE_EXIT
    assert repeated.reason == "apex_continuation_rejected"


def test_apex_continuation_flag_on_apex_frame_four_fails_closed():
    commitment = CornerRouteCommitment()
    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(commitment, 2, 0.08)
    _observe_and_commit(commitment, 3, 0.16)
    _observe_and_commit(commitment, 4, 0.16)
    _observe_and_commit(commitment, 5, 0.16)
    _observe_and_commit(commitment, 6, 0.16)
    observation = commitment.observe(7, 0.16)

    decision = commitment.commit(
        observation,
        True,
        apex_continuation_certified=True,
    )

    assert observation.phase == PHASE_APEX
    assert observation.phase_frame_count == 4
    assert decision.phase == PHASE_IDLE
    assert decision.reason == "invalid_apex_continuation_reset"
    assert decision.reset_occurred


def test_repeated_commit_cannot_change_apex_continuation_identity():
    commitment = CornerRouteCommitment()
    continuation = _advance_to_apex_continuation(commitment)
    commitment.commit(
        continuation,
        True,
        apex_continuation_certified=True,
    )

    inconsistent = commitment.commit(
        continuation,
        True,
        apex_continuation_certified=False,
    )

    assert inconsistent.phase == PHASE_IDLE
    assert inconsistent.reason == "inconsistent_repeated_commit_reset"
    assert inconsistent.reset_occurred


def test_shallow_corner_moves_entry_to_exit_without_apex():
    commitment = CornerRouteCommitment()

    commitment.observe(1, 0.08)
    commitment.observe(2, 0.08)
    held = commitment.observe(3, 0.04)
    exiting = commitment.observe(4, 0.04)

    assert held.phase == PHASE_ENTRY
    assert exiting.phase == PHASE_EXIT


def test_uncertified_candidate_clears_residual_but_retains_phase():
    commitment = CornerRouteCommitment()

    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(
        commitment,
        2,
        0.08,
        clearance_gain=0.02,
    )
    _, active = _observe_and_commit(
        commitment,
        3,
        0.08,
        clearance_gain=0.03,
    )
    observation = commitment.observe(4, 0.08)
    rejected = commitment.commit(observation, False)
    repeated = commitment.commit(observation, False)
    _, resumed = _observe_and_commit(
        commitment,
        5,
        0.08,
        clearance_gain=0.025,
    )

    assert active.applied_residual_rad == pytest.approx(-0.035)
    assert active.clearance_credit_m == pytest.approx(0.03)
    assert active.clearance_credit_valid
    assert rejected.phase == PHASE_ENTRY
    assert rejected.phase_retained
    assert not rejected.committed
    assert rejected.applied_residual_rad == 0.0
    assert rejected.clearance_credit_m == 0.0
    assert rejected.clearance_credit_confirmation_count == 0
    assert not rejected.clearance_credit_valid
    assert rejected.clearance_credit_source_frame == -1
    assert repeated is rejected
    assert resumed.phase == PHASE_ENTRY
    assert resumed.applied_residual_rad == pytest.approx(-0.0175)
    assert resumed.clearance_credit_m == 0.0
    assert resumed.clearance_credit_confirmation_count == 1
    assert not resumed.clearance_credit_valid
    assert resumed.clearance_credit_source_frame == 5


def test_exact_repeated_commit_is_idempotent():
    commitment = CornerRouteCommitment()
    commitment.observe(1, 0.08)
    observation = commitment.observe(2, 0.08)

    first = commitment.commit(
        observation,
        True,
        candidate_clearance_gain_m=0.02,
    )
    repeated = commitment.commit(
        observation,
        True,
        candidate_clearance_gain_m=0.02,
    )

    assert repeated is first
    assert repeated.phase == PHASE_ENTRY
    assert repeated.applied_residual_rad == pytest.approx(-0.0175)
    assert repeated.clearance_credit_confirmation_count == 1
    assert not repeated.clearance_credit_valid


@pytest.mark.parametrize(
    (
        "first_certified",
        "first_clearance_gain",
        "repeated_certified",
        "repeated_clearance_gain",
    ),
    (
        (True, 0.02, False, 0.02),
        (True, 0.02, True, 0.020000000000000004),
        (False, 0.02, True, 0.02),
        (False, 0.02, False, 0.03),
    ),
)
def test_inconsistent_repeated_commit_fails_closed(
    first_certified,
    first_clearance_gain,
    repeated_certified,
    repeated_clearance_gain,
):
    commitment = CornerRouteCommitment()
    commitment.observe(1, 0.08)
    observation = commitment.observe(2, 0.08)
    commitment.commit(
        observation,
        first_certified,
        candidate_clearance_gain_m=first_clearance_gain,
    )

    rejected = commitment.commit(
        observation,
        repeated_certified,
        candidate_clearance_gain_m=repeated_clearance_gain,
    )

    assert rejected.phase == PHASE_IDLE
    assert rejected.applied_residual_rad == 0.0
    assert not rejected.committed
    assert rejected.reset_occurred
    assert rejected.reason == "inconsistent_repeated_commit_reset"
    assert rejected.clearance_credit_m == 0.0
    assert rejected.clearance_credit_confirmation_count == 0
    assert not rejected.clearance_credit_valid
    assert rejected.clearance_credit_source_frame == -1
    assert commitment.phase == PHASE_IDLE


@pytest.mark.parametrize(
    "kwargs, expected_reason",
    (
        ({"negative_evidence": True}, "negative_evidence_reset"),
        ({"recovery_active": True}, "recovery_reset"),
        ({"evidence_valid": False}, "invalid_evidence_reset"),
    ),
)
def test_explicit_negative_evidence_resets_in_same_frame(
    kwargs,
    expected_reason,
):
    commitment = CornerRouteCommitment()
    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(
        commitment,
        2,
        0.08,
        clearance_gain=0.08,
    )

    observation = commitment.observe(3, 0.08, **kwargs)
    decision = commitment.commit(observation, False)

    assert observation.phase == PHASE_IDLE
    assert observation.reset_occurred
    assert observation.reason == expected_reason
    assert decision.applied_residual_rad == 0.0
    assert decision.clearance_credit_m == 0.0
    assert decision.clearance_credit_confirmation_count == 0
    assert not decision.clearance_credit_valid
    assert decision.clearance_credit_source_frame == -1
    assert commitment.turn_sign == 0


def test_nonfinite_steering_resets_as_invalid_evidence():
    commitment = CornerRouteCommitment()
    commitment.observe(1, 0.08)
    commitment.observe(2, 0.08)

    observation = commitment.observe(3, math.nan)

    assert observation.phase == PHASE_IDLE
    assert observation.reason == "invalid_evidence_reset"
    assert observation.reset_occurred
    assert commitment.applied_residual_rad == 0.0


def test_cross_sign_revokes_then_requires_two_new_frames():
    commitment = CornerRouteCommitment()
    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _observe_and_commit(commitment, 2, 0.08)

    changed = commitment.observe(3, -0.08)
    changed_decision = commitment.commit(changed, False)
    reconfirmed = commitment.observe(4, -0.08)

    assert changed.phase == PHASE_IDLE
    assert changed.reset_occurred
    assert changed.reason == "turn_sign_change_reset"
    assert changed.turn_confirmation_count == 1
    assert changed_decision.applied_residual_rad == 0.0
    assert reconfirmed.phase == PHASE_ENTRY
    assert reconfirmed.turn_sign == -1
    assert reconfirmed.target_residual_rad == pytest.approx(0.035)


def test_entry_credit_is_single_frame_max_capped_and_confirmed():
    commitment = CornerRouteCommitment()

    _observe_and_commit(commitment, 1, 0.08, certified=False)
    _, first = _observe_and_commit(
        commitment,
        2,
        0.08,
        clearance_gain=0.02,
    )
    second_observation, second = _observe_and_commit(
        commitment,
        3,
        0.08,
        clearance_gain=0.03,
    )
    _, capped = _observe_and_commit(
        commitment,
        4,
        0.08,
        clearance_gain=0.08,
    )
    _, apex = _observe_and_commit(
        commitment,
        5,
        0.16,
        clearance_gain=0.50,
    )

    assert first.clearance_credit_m == 0.0
    assert first.clearance_credit_confirmation_count == 1
    assert not first.clearance_credit_valid
    assert first.clearance_credit_source_frame == 2
    assert second_observation.clearance_credit_m == 0.0
    assert second_observation.clearance_credit_confirmation_count == 1
    assert not second_observation.clearance_credit_valid
    assert second_observation.clearance_credit_source_frame == 2
    assert second.clearance_credit_m == pytest.approx(0.03)
    assert second.clearance_credit_confirmation_count == 2
    assert second.clearance_credit_valid
    assert second.clearance_credit_source_frame == 3
    assert capped.clearance_credit_m == pytest.approx(0.035)
    assert capped.clearance_credit_confirmation_count == 3
    assert capped.clearance_credit_valid
    assert capped.clearance_credit_source_frame == 4
    assert apex.phase == PHASE_APEX
    assert apex.clearance_credit_m == pytest.approx(0.035)
    assert apex.clearance_credit_confirmation_count == 3
    assert apex.clearance_credit_valid
    assert apex.clearance_credit_source_frame == 4


def test_invalid_candidate_evidence_clears_and_resets_phase():
    commitment = CornerRouteCommitment()
    commitment.observe(1, 0.08)
    observation = commitment.observe(2, 0.08)

    decision = commitment.commit(
        observation,
        True,
        candidate_clearance_gain_m=math.nan,
    )

    assert decision.phase == PHASE_IDLE
    assert decision.reset_occurred
    assert decision.reason == "invalid_candidate_evidence_reset"
    assert decision.applied_residual_rad == 0.0
    assert commitment.phase == PHASE_IDLE


@pytest.mark.parametrize(
    "kwargs, expected_reason",
    (
        ({"negative_evidence": True}, "negative_evidence_reset"),
        ({"recovery_active": True}, "recovery_reset"),
        ({"evidence_valid": False}, "invalid_evidence_reset"),
    ),
)
def test_late_same_frame_negative_evidence_revokes_prior_commit(
    kwargs,
    expected_reason,
):
    commitment = CornerRouteCommitment()
    commitment.observe(1, 0.08)
    observation = commitment.observe(2, 0.08)
    applied = commitment.commit(observation, True)

    revoked = commitment.commit(observation, True, **kwargs)

    assert applied.applied_residual_rad == pytest.approx(-0.0175)
    assert revoked.phase == PHASE_IDLE
    assert revoked.applied_residual_rad == 0.0
    assert revoked.reset_occurred
    assert revoked.reason == expected_reason


def test_stale_observation_cannot_reuse_old_certification():
    commitment = CornerRouteCommitment()
    first = commitment.observe(1, 0.08)
    current = commitment.observe(2, 0.08)
    assert current.phase == PHASE_ENTRY

    decision = commitment.commit(first, True)

    assert decision.phase == PHASE_IDLE
    assert decision.reason == "stale_observation_reset"
    assert decision.reset_occurred
    assert commitment.applied_residual_rad == 0.0


def test_out_of_order_frame_resets_commitment():
    commitment = CornerRouteCommitment()
    commitment.observe(10, 0.08)
    commitment.observe(11, 0.08)

    observation = commitment.observe(9, 0.08)

    assert observation.phase == PHASE_IDLE
    assert observation.reason == "out_of_order_frame_reset"
    assert observation.reset_occurred


@pytest.mark.parametrize(
    "kwargs",
    (
        {"release_threshold_rad": 0.0},
        {"release_threshold_rad": -0.055},
        {"release_threshold_rad": math.nan},
        {"release_threshold_rad": math.inf},
        {"release_threshold_rad": True},
        {"release_confirmation_frames": 0},
        {"release_confirmation_frames": -1},
        {"release_confirmation_frames": 1.5},
        {"release_confirmation_frames": True},
    ),
)
def test_reentry_lockout_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        SameTurnRecoveryReentryLockout(**kwargs)


def test_reentry_lockout_defaults_are_unblocked():
    lockout = SameTurnRecoveryReentryLockout()

    assert lockout.release_threshold_rad == pytest.approx(0.055)
    assert lockout.release_confirmation_frames == 3
    assert not lockout.blocked
    assert lockout.blocked_turn_sign == 0
    assert lockout.release_confirmation_count == 0
    assert lockout.observe(math.nan) is False


@pytest.mark.parametrize(
    "turn_sign",
    (0, 2, -2, 0.5, True, False, math.nan, math.inf, None, "left"),
)
def test_reentry_lockout_engage_accepts_only_unit_turn_signs(turn_sign):
    lockout = SameTurnRecoveryReentryLockout()

    with pytest.raises(ValueError):
        lockout.engage(turn_sign)

    assert not lockout.blocked
    assert lockout.blocked_turn_sign == 0


@pytest.mark.parametrize("turn_sign", (-1, 1, -1.0, 1.0))
def test_reentry_lockout_engages_either_turn_sign(turn_sign):
    lockout = SameTurnRecoveryReentryLockout()

    lockout.engage(turn_sign)

    assert lockout.blocked
    assert lockout.blocked_turn_sign == int(turn_sign)
    assert lockout.release_confirmation_count == 0


@pytest.mark.parametrize("turn_sign", (-1, 1))
def test_reentry_lockout_holds_same_sign_above_release_threshold(turn_sign):
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(turn_sign)

    assert lockout.observe(turn_sign * 0.20)
    assert lockout.observe(turn_sign * 0.055001)
    assert lockout.blocked_turn_sign == turn_sign
    assert lockout.release_confirmation_count == 0


def test_reentry_lockout_requires_consecutive_low_magnitude_frames():
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(-1)

    assert lockout.observe(-0.055)
    assert lockout.release_confirmation_count == 1
    assert lockout.observe(0.0)
    assert lockout.release_confirmation_count == 2
    assert lockout.observe(-0.080)
    assert lockout.release_confirmation_count == 0
    assert lockout.observe(0.030)
    assert lockout.observe(-0.020)
    assert lockout.observe(0.055) is False

    assert not lockout.blocked
    assert lockout.blocked_turn_sign == 0
    assert lockout.release_confirmation_count == 0


@pytest.mark.parametrize("turn_sign", (-1, 1))
def test_reentry_lockout_releases_immediately_on_strong_opposite_sign(
    turn_sign,
):
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(turn_sign)
    assert lockout.observe(0.0)

    blocked = lockout.observe(-turn_sign * 0.055001)

    assert blocked is False
    assert not lockout.blocked
    assert lockout.blocked_turn_sign == 0
    assert lockout.release_confirmation_count == 0


def test_reentry_lockout_weak_opposite_sign_requires_confirmation():
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(1)

    assert lockout.observe(-0.055)
    assert lockout.release_confirmation_count == 1
    assert lockout.observe(-0.050)
    assert lockout.release_confirmation_count == 2
    assert lockout.observe(-0.054) is False


@pytest.mark.parametrize(
    "invalid_steering",
    (math.nan, math.inf, -math.inf, None, "invalid"),
)
def test_reentry_lockout_invalid_evidence_is_fail_closed(
    invalid_steering,
):
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(-1)
    assert lockout.observe(-0.020)
    assert lockout.release_confirmation_count == 1

    assert lockout.observe(invalid_steering)
    assert lockout.blocked
    assert lockout.blocked_turn_sign == -1
    assert lockout.release_confirmation_count == 0


def test_reentry_lockout_reengage_replaces_sign_and_partial_release():
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(-1)
    assert lockout.observe(-0.020)

    lockout.engage(1)

    assert lockout.blocked
    assert lockout.blocked_turn_sign == 1
    assert lockout.release_confirmation_count == 0
    assert lockout.observe(-0.20) is False


def test_reentry_lockout_survives_route_phase_reset():
    commitment = CornerRouteCommitment()
    lockout = SameTurnRecoveryReentryLockout()
    commitment.observe(1, -0.08)
    commitment.observe(2, -0.08)
    assert commitment.phase == PHASE_ENTRY
    lockout.engage(commitment.turn_sign)

    commitment.reset()

    assert commitment.phase == PHASE_IDLE
    assert lockout.observe(-0.08)
    assert lockout.blocked_turn_sign == -1


def test_reentry_lockout_explicit_reset_clears_unconditionally():
    lockout = SameTurnRecoveryReentryLockout()
    lockout.engage(1)
    assert lockout.observe(0.010)

    lockout.reset()

    assert not lockout.blocked
    assert lockout.blocked_turn_sign == 0
    assert lockout.release_confirmation_count == 0
    assert lockout.observe(0.20) is False
