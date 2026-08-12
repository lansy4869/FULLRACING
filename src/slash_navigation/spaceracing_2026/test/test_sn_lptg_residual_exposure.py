"""Deterministic tests for the cross-frame SN-LPTG yaw-exposure budget."""

import math
from pathlib import Path
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.sn_lptg_residual_exposure import (  # noqa: E402
    LeakyResidualYawExposureGate,
)


def _gate():
    return LeakyResidualYawExposureGate(
        wheelbase_m=0.25,
        decay_tau_s=0.65,
        exposure_limit_rad=0.035,
        exposure_release_rad=0.021,
        maximum_dt_s=0.10,
    )


def _update(gate, timestamp_ns, requested, base=0.10, candidate=0.12, speed=2.0):
    return gate.update(
        timestamp_ns=timestamp_ns,
        candidate_requested=requested,
        base_steering_rad=base,
        candidate_steering_rad=candidate,
        speed_mps=speed,
    )


def test_first_frame_establishes_time_without_granting_authority():
    gate = _gate()

    result = _update(gate, 1_000_000_000, True)

    assert not result.state_valid
    assert not result.evaluated
    assert not result.gate_passed
    assert result.reason == "invalid_time"
    assert result.dt_s == -1.0
    assert result.exposure_post_rad == 0.0


def test_valid_candidate_commits_exact_leaky_yaw_exposure_identity():
    gate = _gate()
    _update(gate, 1_000_000_000, False)

    result = _update(gate, 1_020_000_000, True)
    expected_rate = 2.0 / 0.25 * (math.tan(0.12) - math.tan(0.10))

    assert result.state_valid
    assert result.evaluated
    assert result.gate_passed
    assert result.reason == "pass"
    assert result.dt_s == pytest.approx(0.02)
    assert result.yaw_rate_delta_radps == pytest.approx(expected_rate)
    assert result.exposure_increment_rad == pytest.approx(expected_rate * 0.02)
    assert result.exposure_trial_rad == pytest.approx(
        result.exposure_pre_rad + result.exposure_increment_rad
    )
    assert result.exposure_post_rad == result.exposure_trial_rad


def test_absolute_limit_rejects_without_committing_and_sets_latch():
    gate = _gate()
    _update(gate, 1_000_000_000, False)
    gate.exposure_post_rad = 0.034

    result = _update(gate, 1_020_000_000, True, candidate=0.135, speed=3.0)

    assert result.evaluated
    assert not result.gate_passed
    assert result.reason == "absolute_limit"
    assert result.exposure_trial_rad > result.exposure_limit_rad
    assert result.exposure_post_rad == result.exposure_pre_rad
    assert result.latch_before == 0
    assert result.latch_after == 1


def test_same_sign_latch_blocks_until_decay_reaches_release():
    gate = _gate()
    _update(gate, 1_000_000_000, False)
    gate.exposure_post_rad = 0.034
    gate.latch_sign = 1

    blocked = _update(gate, 1_020_000_000, True)
    assert blocked.reason == "latched_same_sign"
    assert not blocked.gate_passed
    assert blocked.exposure_post_rad == blocked.exposure_pre_rad
    assert blocked.latch_after == 1

    # Several valid parent-only frames decay, but do not add or reset dose.
    timestamp = 1_020_000_000
    while gate.exposure_post_rad > gate.exposure_release_rad:
        timestamp += 100_000_000
        inactive = _update(gate, timestamp, False)
        assert inactive.exposure_increment_rad == 0.0
        assert inactive.exposure_post_rad == inactive.exposure_pre_rad

    released = _update(gate, timestamp + 20_000_000, True)
    assert released.latch_before == 0
    assert released.gate_passed
    assert released.reason == "pass"


def test_opposite_sign_candidate_can_discharge_a_latched_exposure():
    gate = _gate()
    _update(gate, 1_000_000_000, False)
    gate.exposure_post_rad = 0.030
    gate.latch_sign = 1

    result = _update(
        gate,
        1_050_000_000,
        True,
        base=0.10,
        candidate=0.05,
        speed=3.0,
    )

    assert result.exposure_increment_rad < 0.0
    assert result.gate_passed
    assert result.exposure_post_rad < result.exposure_pre_rad
    assert result.latch_after == 0


@pytest.mark.parametrize("timestamp_ns", (1_000_000_000, 1_200_000_000, 900_000_000))
def test_duplicate_large_or_backward_time_never_decays_or_authorizes(timestamp_ns):
    gate = _gate()
    _update(gate, 1_000_000_000, False)
    gate.exposure_post_rad = 0.025
    gate.latch_sign = 1

    result = _update(gate, timestamp_ns, True)

    assert not result.state_valid
    assert not result.evaluated
    assert not result.gate_passed
    assert result.reason == "invalid_time"
    assert result.exposure_pre_rad == pytest.approx(0.025)
    assert result.exposure_post_rad == pytest.approx(0.025)
    assert result.latch_after == 1


def test_nonfinite_command_state_fails_closed_without_erasing_history():
    gate = _gate()
    _update(gate, 1_000_000_000, False)
    gate.exposure_post_rad = -0.024
    gate.latch_sign = -1

    result = _update(gate, 1_020_000_000, True, speed=math.nan)

    assert not result.state_valid
    assert not result.evaluated
    assert not result.gate_passed
    assert result.reason == "invalid_state"
    assert result.exposure_pre_rad == pytest.approx(-0.024)
    assert result.exposure_post_rad == pytest.approx(-0.024)
    assert result.latch_after == -1
    assert result.speed_mps == -1.0
