"""Tests for the ROS-independent hardware steering continuity guard."""

import math
from pathlib import Path
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.hardware_steering_stability import (  # noqa: E402
    HardwareSteeringStabilityConfig,
    HardwareSteeringStabilizer,
    MODE_FAIL_CLOSED,
    MODE_REVERSAL_PENDING,
    MODE_REVERSAL_SETTLED,
    MODE_REVERSAL_SETTLING,
    MODE_TRACKING,
)


@pytest.mark.parametrize(
    "overrides",
    (
        {"max_steering_rad": 0.0},
        {"max_steering_rad": math.nan},
        {"reversal_threshold_rad": 0.0},
        {"reversal_threshold_rad": 0.23},
        {"max_slew_rate_rad_s": 0.0},
        {"settled_tolerance_rad": -0.01},
        {"settled_tolerance_rad": 0.04},
        {"zero_deadband_enter_rad": -0.001},
        {"zero_deadband_enter_rad": 0.045},
        {"zero_deadband_exit_rad": 0.06},
        {"innovation_threshold_rad": 0.23},
        {"innovation_consistency_rad": 0.0},
        {"innovation_consistency_rad": 0.06},
        {"reversal_confirmation_count": 1},
        {"reversal_confirmation_count": 3},
        {"reversal_confirmation_count": True},
    ),
)
def test_configuration_rejects_contract_violations(overrides):
    with pytest.raises(ValueError):
        HardwareSteeringStabilityConfig(**overrides)


def test_default_contract_is_registered():
    config = HardwareSteeringStabilityConfig()

    assert config.max_steering_rad == pytest.approx(0.22)
    assert config.reversal_threshold_rad == pytest.approx(0.04)
    assert config.max_slew_rate_rad_s == pytest.approx(1.4)
    assert config.settled_tolerance_rad == pytest.approx(0.03)
    assert config.reversal_confirmation_count == 2
    assert config.zero_deadband_enter_rad == pytest.approx(0.025)
    assert config.zero_deadband_exit_rad == pytest.approx(0.045)
    assert config.innovation_threshold_rad == pytest.approx(0.06)
    assert config.innovation_consistency_rad == pytest.approx(0.03)


def test_hard_limit_and_same_sign_requests_obey_slew_rate():
    stabilizer = HardwareSteeringStabilizer()

    first = stabilizer.update(10.0, 0.8, "scan-1")
    second = stabilizer.update(10.05, 0.8, "scan-2")
    third = stabilizer.update(10.10, 0.8, "scan-3")

    assert first.mode == MODE_REVERSAL_PENDING
    assert first.reason == "waiting_for_second_distinct_innovation_evidence"
    assert first.steering_angle_rad == 0.0
    assert first.bounded_request_rad == pytest.approx(0.22)
    assert first.input_was_clamped
    assert second.steering_angle_rad == pytest.approx(0.07)
    assert third.steering_angle_rad == pytest.approx(0.14)
    assert not first.speed_permitted
    assert not second.speed_permitted
    assert second.slew_limited
    delta = third.steering_angle_rad - second.steering_angle_rad
    assert delta <= 0.07 + 1.0e-12


def test_first_opposite_evidence_slews_to_zero_and_inhibits_speed():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.14)

    stabilizer.update(1.0, 0.14, 10)
    decision = stabilizer.update(1.05, -0.18, 11)

    assert decision.mode == MODE_REVERSAL_PENDING
    assert decision.reason == "waiting_for_second_distinct_reversal_evidence"
    assert decision.reversal_confirmation_count == 1
    assert decision.pending_direction == -1
    assert decision.active_direction == 1
    assert decision.applied_target_rad == 0.0
    assert decision.steering_angle_rad == pytest.approx(0.07)
    assert not decision.speed_permitted


def test_repeated_evidence_neither_confirms_nor_replaces_pending_target():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.14)

    stabilizer.update(1.0, 0.14, "base")
    first = stabilizer.update(1.05, -0.18, "opposite")
    repeated = stabilizer.update(1.10, 0.20, "opposite")

    assert first.reversal_confirmation_count == 1
    assert repeated.mode == MODE_REVERSAL_PENDING
    assert repeated.reason == "repeated_evidence_does_not_confirm_innovation"
    assert repeated.reversal_confirmation_count == 1
    assert repeated.pending_direction == -1
    assert repeated.applied_target_rad == 0.0
    assert repeated.steering_angle_rad == pytest.approx(0.0)
    assert not repeated.evidence_is_new
    assert not repeated.speed_permitted


def test_two_distinct_opposite_evidence_ids_confirm_then_settle():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.14)

    stabilizer.update(1.0, 0.14, 1)
    first = stabilizer.update(1.05, -0.18, 2)
    confirmed = stabilizer.update(1.10, -0.18, 3)
    crossing = stabilizer.update(1.20, -0.18, 4)
    settled = stabilizer.update(1.25, -0.18, 5)

    assert first.mode == MODE_REVERSAL_PENDING
    assert confirmed.mode == MODE_REVERSAL_SETTLING
    assert confirmed.active_direction == -1
    assert confirmed.pending_direction == 0
    assert confirmed.reversal_confirmation_count == 0
    assert confirmed.steering_angle_rad == pytest.approx(0.0, abs=1.0e-12)
    assert not confirmed.speed_permitted
    assert crossing.mode == MODE_REVERSAL_SETTLING
    assert crossing.steering_angle_rad == pytest.approx(-0.14)
    assert not crossing.speed_permitted
    assert settled.mode == MODE_REVERSAL_SETTLED
    assert settled.steering_angle_rad == pytest.approx(-0.18)
    assert settled.target_error_rad == pytest.approx(0.0)
    assert settled.speed_permitted


def test_intervening_new_evidence_breaks_reversal_confirmation_sequence():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.10)

    stabilizer.update(0.0, 0.10, 1)
    first_reverse = stabilizer.update(0.05, -0.10, 2)
    returned = stabilizer.update(0.10, 0.10, 3)
    second_reverse = stabilizer.update(0.15, -0.10, 4)

    assert first_reverse.reversal_confirmation_count == 1
    assert returned.mode == MODE_TRACKING
    assert returned.pending_direction == 0
    assert returned.speed_permitted
    assert second_reverse.mode == MODE_REVERSAL_PENDING
    assert second_reverse.reversal_confirmation_count == 1
    assert not second_reverse.speed_permitted


def test_strong_to_neutral_material_change_requires_confirmation():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.10)

    stabilizer.update(0.0, 0.10, "positive")
    decision = stabilizer.update(0.10, -0.039, "near-zero")

    assert decision.mode == MODE_REVERSAL_PENDING
    assert decision.requested_direction == 0
    assert decision.pending_direction == 0
    assert decision.innovation_pending
    assert decision.pending_target_rad == pytest.approx(-0.039)
    assert decision.steering_angle_rad == pytest.approx(0.10)
    assert not decision.speed_permitted


def test_near_zero_schmitt_deadband_removes_scan_to_scan_center_chatter():
    stabilizer = HardwareSteeringStabilizer()

    decisions = [
        stabilizer.update(index * 0.1, request, index)
        for index, request in enumerate(
            (0.021, -0.019, 0.039, -0.024, 0.031),
            start=1,
        )
    ]

    assert all(item.filtered_request_rad == 0.0 for item in decisions)
    assert all(item.steering_angle_rad == 0.0 for item in decisions)
    assert all(item.zero_deadband_latched for item in decisions)
    assert all(item.speed_permitted for item in decisions)


def test_single_frame_large_same_direction_spike_is_rejected():
    stabilizer = HardwareSteeringStabilizer()

    baseline = stabilizer.update(0.0, 0.02, "scan-1")
    spike = stabilizer.update(0.1, -0.12, "scan-2")
    returned = stabilizer.update(0.2, 0.02, "scan-3")

    assert baseline.steering_angle_rad == 0.0
    assert spike.mode == MODE_REVERSAL_PENDING
    assert spike.reason == "waiting_for_second_distinct_innovation_evidence"
    assert spike.pending_target_rad == pytest.approx(-0.12)
    assert spike.steering_angle_rad == 0.0
    assert not spike.speed_permitted
    assert returned.reason == "innovation_cancelled_by_return_to_accepted_target"
    assert returned.steering_angle_rad == 0.0
    assert not returned.innovation_pending
    assert returned.speed_permitted


def test_two_distinct_consistent_frames_authorize_real_turn_onset():
    stabilizer = HardwareSteeringStabilizer()

    stabilizer.update(0.0, 0.01, "scan-1")
    first = stabilizer.update(0.1, -0.12, "scan-2")
    confirmed = stabilizer.update(0.2, -0.11, "scan-3")

    assert first.mode == MODE_REVERSAL_PENDING
    assert confirmed.reason == "confirmed_innovation_target_settled"
    assert confirmed.steering_angle_rad == pytest.approx(-0.11)
    assert confirmed.active_direction == -1
    assert not confirmed.innovation_pending
    assert confirmed.speed_permitted


def test_neutral_return_pulse_does_not_move_committed_strong_target():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=-0.12)

    stabilizer.update(0.0, -0.12, "scan-1")
    neutral_pulse = stabilizer.update(0.1, 0.02, "scan-2")
    returned = stabilizer.update(0.2, -0.12, "scan-3")

    assert neutral_pulse.mode == MODE_REVERSAL_PENDING
    assert neutral_pulse.steering_angle_rad == pytest.approx(-0.12)
    assert not neutral_pulse.speed_permitted
    assert returned.steering_angle_rad == pytest.approx(-0.12)
    assert not returned.innovation_pending
    assert returned.speed_permitted


@pytest.mark.parametrize("bad_request", (math.nan, math.inf, -math.inf, "bad"))
def test_non_finite_request_fails_closed_with_finite_output(bad_request):
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.1)
    stabilizer.update(1.0, 0.1, 1)

    decision = stabilizer.update(1.1, bad_request, 2)

    assert decision.mode == MODE_FAIL_CLOSED
    assert decision.reason == "non_finite_steering_request"
    assert not decision.input_valid
    assert not decision.speed_permitted
    assert math.isfinite(decision.steering_angle_rad)
    assert math.isfinite(decision.applied_target_rad)
    assert math.isfinite(decision.target_error_rad)


@pytest.mark.parametrize("bad_time", (math.nan, math.inf, -math.inf, "bad"))
def test_non_finite_time_fails_closed_with_finite_output(bad_time):
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=-0.1)

    decision = stabilizer.update(bad_time, -0.1, 1)

    assert decision.mode == MODE_FAIL_CLOSED
    assert decision.reason == "non_finite_time"
    assert not decision.speed_permitted
    assert math.isfinite(decision.steering_angle_rad)
    assert decision.dt_s == 0.0


def test_time_reversal_fails_closed_and_revokes_pending_confirmation():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.1)

    stabilizer.update(2.0, 0.1, 1)
    pending = stabilizer.update(2.1, -0.1, 2)
    fault = stabilizer.update(2.05, -0.1, 3)
    restarted = stabilizer.update(2.2, -0.1, 4)

    assert pending.reversal_confirmation_count == 1
    assert fault.mode == MODE_FAIL_CLOSED
    assert fault.reason == "time_moved_backwards"
    assert not fault.speed_permitted
    assert restarted.mode == MODE_REVERSAL_PENDING
    assert restarted.reversal_confirmation_count == 1
    assert not restarted.speed_permitted


def test_reversal_slew_never_exceeds_registered_rate():
    stabilizer = HardwareSteeringStabilizer(initial_steering_rad=0.22)

    history = [stabilizer.update(0.0, 0.22, 1)]
    history.append(stabilizer.update(0.03, -0.22, 2))
    history.append(stabilizer.update(0.06, -0.22, 3))
    history.append(stabilizer.update(0.09, -0.22, 4))
    history.append(stabilizer.update(0.12, -0.22, 5))

    for previous, current in zip(history, history[1:]):
        delta = abs(current.steering_angle_rad - previous.steering_angle_rad)
        assert delta <= 1.4 * current.dt_s + 1.0e-12
        assert abs(current.steering_angle_rad) <= 0.22
