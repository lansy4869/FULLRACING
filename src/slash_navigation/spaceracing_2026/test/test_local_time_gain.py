"""Tests for the ROS-independent bounded local time-gain selector."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.local_time_gain import (  # noqa: E402
    LocalScanEvidence,
    LocalTimeGainConfig,
    PhaseResidualEvaluation,
    evaluate_local_time_gain,
    evaluate_phase_residual,
    prepare_local_scan,
)
from spaceracing_2026 import (  # noqa: E402
    local_time_gain as local_time_gain_module,
)


ANGLE_MIN = -math.pi / 2.0
ANGLE_INCREMENT = math.radians(1.0)
BEAM_COUNT = 181
RANGE_MIN = 0.05
RANGE_MAX = 12.0


def _scan(ranges=None, *, age=0.01, config=None):
    if ranges is None:
        ranges = np.full(BEAM_COUNT, math.inf, dtype=float)
    return prepare_local_scan(
        ranges=ranges,
        angle_min_rad=ANGLE_MIN,
        angle_increment_rad=ANGLE_INCREMENT,
        range_min_m=RANGE_MIN,
        range_max_m=RANGE_MAX,
        source_stamp_ns=123,
        receipt_age_s=age,
        receipt_stamp_ns=456,
        config=config,
    )


def _evidence_from_points(points, *, age=0.01):
    values = np.asarray(points, dtype=float).reshape((-1, 2))
    values.setflags(write=False)
    return LocalScanEvidence(
        points_vehicle_m=values,
        source_stamp_ns=123,
        receipt_age_s=age,
        informed_beam_count=BEAM_COUNT,
        receipt_stamp_ns=456,
    )


def _patch_phase_rollout(
    monkeypatch,
    *,
    base_terminal=(1.0, 0.0, 0.50),
    candidate_terminal=(0.94, 0.03, 0.63),
    clearances=(0.20, 0.20),
):
    trajectories = np.zeros((2, 19, 3), dtype=float)
    trajectories[0, -1, :] = np.asarray(base_terminal, dtype=float)
    trajectories[1, -1, :] = np.asarray(
        candidate_terminal,
        dtype=float,
    )
    monkeypatch.setattr(
        local_time_gain_module,
        "_rollout_candidates",
        lambda *_args, **_kwargs: trajectories,
    )
    monkeypatch.setattr(
        local_time_gain_module,
        "_swept_rectangle_clearance",
        lambda *_args, **_kwargs: np.asarray(clearances, dtype=float),
    )


@pytest.mark.parametrize(
    "overrides",
    (
        {"wheelbase_m": 0.0},
        {"vehicle_width_m": math.nan},
        {"control_delay_s": -0.01},
        {"minimum_clearance_m": -0.01},
        {"minimum_informed_beams": 0},
        {"minimum_informed_beams": 1.5},
        {"maximum_scan_points": True},
        {"residuals_rad": (0.0, 0.035, -0.035)},
    ),
)
def test_configuration_rejects_invalid_limits(overrides):
    with pytest.raises(ValueError):
        LocalTimeGainConfig(**overrides)


def test_registered_candidate_set_and_real_vehicle_geometry_are_fixed():
    config = LocalTimeGainConfig()

    assert config.residuals_rad == (
        0.0,
        0.035,
        -0.035,
        0.070,
        -0.070,
    )
    assert config.wheelbase_m == pytest.approx(0.25)
    assert config.vehicle_length_m == pytest.approx(0.55)
    assert config.vehicle_width_m == pytest.approx(0.293)
    assert config.laser_x_offset_m == pytest.approx(0.12)
    assert config.maximum_scan_points == 360


def test_scan_preparation_preserves_free_space_and_laser_offset():
    ranges = np.full(BEAM_COUNT, math.inf, dtype=float)
    ranges[90] = 1.0
    ranges[0] = math.nan

    prepared = _scan(ranges)

    assert prepared is not None
    assert prepared.informed_beam_count == BEAM_COUNT - 1
    assert prepared.points_vehicle_m.shape == (1, 2)
    assert prepared.points_vehicle_m[0, 0] == pytest.approx(1.12)
    assert prepared.points_vehicle_m[0, 1] == pytest.approx(0.0)
    assert not prepared.points_vehicle_m.flags.writeable


def test_zero_source_stamp_is_valid_when_receipt_age_is_explicit():
    prepared = prepare_local_scan(
        np.full(BEAM_COUNT, math.inf),
        ANGLE_MIN,
        ANGLE_INCREMENT,
        RANGE_MIN,
        RANGE_MAX,
        0,
        0.01,
        receipt_stamp_ns=900,
    )

    assert prepared is not None
    assert prepared.source_stamp_ns == 0
    assert prepared.receipt_stamp_ns == 900


def test_open_corner_selects_bounded_lower_curvature_arc():
    decision = evaluate_local_time_gain(
        _scan(),
        base_steering_rad=0.18,
        speed_mps=2.0,
        previous_steering_rad=0.18,
    )

    assert len(decision.candidates) == 5
    assert decision.candidates[0].residual_rad == 0.0
    assert decision.applied
    assert decision.reason == "selected_local_time_gain"
    assert decision.selected_residual_rad == pytest.approx(-0.070)
    assert decision.selected_steering_rad == pytest.approx(0.110)
    selected = decision.candidates[decision.selected_candidate_id]
    base = decision.candidates[0]
    assert selected.terminal_progress_m > base.terminal_progress_m
    assert selected.curvature_continuity_gain_inv_m > 0.0
    assert selected.minimum_clearance_m >= base.minimum_clearance_m
    assert abs(selected.residual_rad) <= 0.070


def test_true_swept_rectangle_rejects_arc_with_lower_clearance_than_base():
    config = LocalTimeGainConfig(minimum_clearance_m=0.0)
    open_decision = evaluate_local_time_gain(
        _scan(config=config),
        base_steering_rad=0.18,
        speed_mps=2.0,
        previous_steering_rad=0.18,
        config=config,
    )
    straightest = open_decision.candidates[4]
    # Put an obstacle at the geometric body centre of the otherwise preferred
    # candidate near its rollout end.  The base arc remains farther left.
    pose = straightest.trajectory_vehicle_m[-3]
    body_centre = np.array(
        [
            pose[0] + 0.5 * config.wheelbase_m * math.cos(pose[2]),
            pose[1] + 0.5 * config.wheelbase_m * math.sin(pose[2]),
        ]
    )
    evidence = _evidence_from_points([body_centre])

    blocked = evaluate_local_time_gain(
        evidence,
        base_steering_rad=0.18,
        speed_mps=2.0,
        previous_steering_rad=0.18,
        config=config,
    )

    blocked_candidate = blocked.candidates[4]
    assert blocked_candidate.minimum_clearance_m == pytest.approx(0.0)
    assert (
        blocked_candidate.minimum_clearance_m
        < blocked.base_minimum_clearance_m
    )
    assert not blocked_candidate.hard_gate_passed
    assert not blocked_candidate.selectable
    assert (
        blocked_candidate.rejection_reason
        == "clearance_below_base_or_fixed_gate"
    )


def test_fixed_clearance_gate_is_independent_of_relative_base_gate():
    config = LocalTimeGainConfig(minimum_clearance_m=0.10)
    evidence = _evidence_from_points([(0.70, 0.20)])

    decision = evaluate_local_time_gain(
        evidence,
        base_steering_rad=0.0,
        speed_mps=1.0,
        config=config,
    )

    for candidate in decision.candidates[1:]:
        if candidate.minimum_clearance_m < 0.10:
            assert not candidate.hard_gate_passed
            assert not candidate.selectable


def test_negative_evidence_revokes_every_residual_in_same_call():
    decision = evaluate_local_time_gain(
        _scan(),
        base_steering_rad=0.18,
        speed_mps=2.0,
        previous_steering_rad=0.18,
        negative_evidence=True,
    )

    assert not decision.applied
    assert decision.selected_candidate_id == 0
    assert decision.selected_steering_rad == pytest.approx(0.18)
    assert decision.reason == "negative_evidence_fallback"
    assert all(
        candidate.rejection_reason == "negative_evidence"
        for candidate in decision.candidates[1:]
    )


def test_parent_gap_interval_rejects_candidate_identity_change():
    decision = evaluate_local_time_gain(
        _scan(),
        base_steering_rad=0.18,
        speed_mps=2.0,
        previous_steering_rad=0.18,
        allowed_steering_interval_rad=(0.14, 0.22),
    )

    minus_small = decision.candidates[2]
    minus_large = decision.candidates[4]
    assert minus_small.steering_rad == pytest.approx(0.145)
    assert minus_small.hard_gate_passed
    assert minus_small.selectable
    assert minus_large.steering_rad == pytest.approx(0.110)
    assert not minus_large.hard_gate_passed
    assert minus_large.rejection_reason == "parent_gap_mismatch"
    assert decision.selected_residual_rad == pytest.approx(-0.035)


@pytest.mark.parametrize(
    "scan, expected_reason",
    (
        (None, "no_valid_scan"),
        (_scan(age=0.051), "stale_scan"),
        (
            LocalScanEvidence(
                points_vehicle_m=np.empty((0, 2)),
                source_stamp_ns=1,
                receipt_age_s=0.01,
                informed_beam_count=3,
            ),
            "insufficient_scan_evidence",
        ),
    ),
)
def test_invalid_or_stale_evidence_falls_back_to_exact_base(
    scan,
    expected_reason,
):
    decision = evaluate_local_time_gain(
        scan,
        base_steering_rad=0.17,
        speed_mps=2.0,
    )

    assert not decision.applied
    assert decision.selected_steering_rad == pytest.approx(0.17)
    assert decision.selected_residual_rad == 0.0
    assert decision.reason == expected_reason
    assert decision.candidates == ()


def test_low_speed_and_nonfinite_command_fail_closed_to_base():
    scan = _scan()

    stopped = evaluate_local_time_gain(scan, 0.12, 0.0)
    nonfinite = evaluate_local_time_gain(scan, 0.12, math.nan)

    assert stopped.reason == "speed_below_selection_floor"
    assert stopped.selected_steering_rad == pytest.approx(0.12)
    assert nonfinite.reason == "nonfinite_input"
    assert nonfinite.selected_steering_rad == pytest.approx(0.12)


def test_trajectory_diagnostics_are_finite_and_immutable():
    decision = evaluate_local_time_gain(
        _scan(),
        base_steering_rad=-0.16,
        speed_mps=1.9,
        previous_steering_rad=-0.15,
    )

    assert math.isfinite(decision.compute_time_ms)
    assert decision.compute_time_ms >= 0.0
    for candidate in decision.candidates:
        assert candidate.trajectory_vehicle_m.shape == (19, 3)
        assert np.all(np.isfinite(candidate.trajectory_vehicle_m))
        assert not candidate.trajectory_vehicle_m.flags.writeable
        assert math.isfinite(candidate.minimum_clearance_m)
        assert math.isfinite(candidate.time_gain_score_s)


def test_exact_phase_residual_certifies_arbitrary_slewed_value():
    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.18,
        exact_residual_rad=-0.013,
        speed_mps=2.0,
        previous_steering_rad=0.18,
    )

    assert evaluation.residual_rad == pytest.approx(-0.013)
    assert evaluation.steering_rad == pytest.approx(0.167)
    assert evaluation.hard_gate_passed
    assert evaluation.fixed_clearance_gate_passed
    assert evaluation.relative_clearance_gate_passed
    assert evaluation.progress_gate_passed
    assert evaluation.benefit_gate_passed
    assert evaluation.admissible
    assert evaluation.reason == "admissible"
    assert evaluation.benefit_mode == "entry"
    assert evaluation.relative_clearance_credit_m == 0.0
    assert (
        evaluation.minimum_clearance_m
        >= evaluation.required_clearance_m
    )


def test_exact_phase_residual_rejects_local_tightening_but_allows_base():
    scan = _scan()
    tightening = evaluate_phase_residual(
        scan,
        base_steering_rad=0.18,
        exact_residual_rad=0.0175,
        speed_mps=2.0,
        previous_steering_rad=0.18,
    )
    base = evaluate_phase_residual(
        scan,
        base_steering_rad=0.18,
        exact_residual_rad=0.0,
        speed_mps=2.0,
        previous_steering_rad=0.18,
    )

    assert tightening.hard_gate_passed
    assert not tightening.progress_gate_passed
    assert not tightening.admissible
    assert tightening.reason == "no_phase_progress_benefit"
    assert base.admissible
    assert base.steering_rad == pytest.approx(0.18)
    assert base.benefit_mode == "base"


def test_phase_evaluation_tail_defaults_preserve_existing_construction():
    evaluation = PhaseResidualEvaluation(
        residual_rad=0.0,
        steering_rad=0.1,
        base_minimum_clearance_m=0.2,
        minimum_clearance_m=0.2,
        required_clearance_m=0.2,
        base_terminal_progress_m=1.0,
        terminal_progress_m=1.0,
        base_terminal_yaw_rad=0.1,
        terminal_yaw_rad=0.1,
        hard_gate_passed=True,
        progress_gate_passed=True,
        admissible=True,
        reason="admissible",
        compute_time_ms=0.5,
    )

    assert not evaluation.fixed_clearance_gate_passed
    assert not evaluation.relative_clearance_gate_passed
    assert not evaluation.benefit_gate_passed
    assert math.isnan(evaluation.base_terminal_lateral_m)
    assert math.isnan(evaluation.terminal_lateral_m)
    assert evaluation.relative_clearance_credit_m == 0.0
    assert evaluation.benefit_mode == "entry"


def test_phase_clearance_credit_relaxes_only_relative_gate(monkeypatch):
    _patch_phase_rollout(
        monkeypatch,
        base_terminal=(1.0, 0.0, 0.20),
        candidate_terminal=(1.01, -0.01, 0.19),
        clearances=(0.20, 0.17),
    )

    without_credit = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=-0.0175,
        speed_mps=2.0,
        benefit_mode="entry",
    )
    with_credit = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=-0.0175,
        speed_mps=2.0,
        benefit_mode="entry",
        relative_clearance_credit_m=0.03,
    )

    assert without_credit.fixed_clearance_gate_passed
    assert not without_credit.relative_clearance_gate_passed
    assert not without_credit.hard_gate_passed
    assert without_credit.reason == "clearance_below_relative_gate"
    assert with_credit.fixed_clearance_gate_passed
    assert with_credit.relative_clearance_gate_passed
    assert with_credit.hard_gate_passed
    assert with_credit.benefit_gate_passed
    assert with_credit.admissible
    assert with_credit.required_clearance_m == pytest.approx(0.17)


def test_phase_fixed_clearance_floor_cannot_be_spent_as_credit(monkeypatch):
    _patch_phase_rollout(
        monkeypatch,
        base_terminal=(1.0, 0.0, 0.20),
        candidate_terminal=(1.01, -0.01, 0.19),
        clearances=(0.20, 0.04),
    )

    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=-0.0175,
        speed_mps=2.0,
        benefit_mode="entry",
        relative_clearance_credit_m=0.20,
    )

    assert not evaluation.fixed_clearance_gate_passed
    assert evaluation.relative_clearance_gate_passed
    assert not evaluation.hard_gate_passed
    assert not evaluation.admissible
    assert evaluation.required_clearance_m == pytest.approx(0.05)
    assert evaluation.reason == "clearance_below_fixed_gate"


def test_apex_benefit_accepts_inclusive_replay_boundaries(monkeypatch):
    _patch_phase_rollout(
        monkeypatch,
        base_terminal=(1.0, 0.0, 0.50),
        candidate_terminal=(0.94, 0.03, 0.63),
    )

    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=0.0175,
        speed_mps=2.0,
        benefit_mode="apex",
        turn_sign=1,
    )

    assert evaluation.fixed_clearance_gate_passed
    assert evaluation.relative_clearance_gate_passed
    assert evaluation.inward_lateral_gain_m == pytest.approx(0.030)
    assert evaluation.forward_progress_loss_m == pytest.approx(0.060)
    assert evaluation.absolute_yaw_increase_rad == pytest.approx(0.130)
    assert evaluation.inward_progress_ratio == pytest.approx(0.50)
    assert evaluation.benefit_gate_passed
    assert evaluation.admissible
    # The old entry test is intentionally false for an inside-apex cut.
    assert not evaluation.progress_gate_passed


@pytest.mark.parametrize(
    "residual, candidate_terminal",
    (
        (-0.0175, (0.94, 0.030, 0.63)),
        (0.0175, (0.94, 0.029, 0.63)),
        (0.0175, (0.914, 0.050, 0.63)),
        (0.0175, (0.94, 0.030, 0.631)),
        (0.0175, (0.939, 0.030, 0.63)),
    ),
)
def test_apex_benefit_fails_closed_at_each_boundary(
    monkeypatch,
    residual,
    candidate_terminal,
):
    _patch_phase_rollout(
        monkeypatch,
        base_terminal=(1.0, 0.0, 0.50),
        candidate_terminal=candidate_terminal,
    )

    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=residual,
        speed_mps=2.0,
        benefit_mode="apex",
        turn_sign=1,
    )

    assert evaluation.hard_gate_passed
    assert not evaluation.benefit_gate_passed
    assert not evaluation.admissible
    assert evaluation.reason == "no_apex_benefit"


def test_apex_turn_sign_is_symmetric(monkeypatch):
    _patch_phase_rollout(
        monkeypatch,
        base_terminal=(1.0, 0.0, -0.50),
        candidate_terminal=(0.94, -0.04, -0.62),
    )

    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=-0.12,
        exact_residual_rad=-0.0175,
        speed_mps=2.0,
        benefit_mode="apex",
        turn_sign=-1,
    )

    assert evaluation.inward_lateral_gain_m == pytest.approx(0.04)
    assert evaluation.absolute_yaw_increase_rad == pytest.approx(0.12)
    assert evaluation.benefit_gate_passed
    assert evaluation.admissible


def test_explicit_base_mode_requires_zero_residual(monkeypatch):
    _patch_phase_rollout(monkeypatch)

    invalid = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=0.001,
        speed_mps=2.0,
        benefit_mode="base",
    )
    base = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=0.0,
        speed_mps=2.0,
        benefit_mode="base",
    )

    assert invalid.hard_gate_passed
    assert not invalid.benefit_gate_passed
    assert invalid.reason == "base_mode_requires_zero_residual"
    assert not invalid.admissible
    assert base.benefit_gate_passed
    assert base.admissible


@pytest.mark.parametrize(
    "kwargs, reason",
    (
        ({"benefit_mode": "unknown"}, "invalid_benefit_mode"),
        (
            {"benefit_mode": "apex", "turn_sign": 0},
            "invalid_turn_sign",
        ),
        (
            {"relative_clearance_credit_m": -0.001},
            "invalid_relative_clearance_credit",
        ),
        ({"relative_clearance_credit_m": math.nan}, "nonfinite_input"),
        (
            {"relative_clearance_credit_m": True},
            "invalid_relative_clearance_credit",
        ),
    ),
)
def test_phase_benefit_inputs_fail_closed(kwargs, reason):
    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.12,
        exact_residual_rad=0.0175,
        speed_mps=2.0,
        **kwargs,
    )

    assert not evaluation.hard_gate_passed
    assert not evaluation.benefit_gate_passed
    assert not evaluation.admissible
    assert evaluation.reason == reason


def test_legacy_benefit_free_call_remains_compatible():
    evaluation = evaluate_phase_residual(
        _scan(),
        base_steering_rad=0.18,
        exact_residual_rad=0.0175,
        speed_mps=2.0,
        previous_steering_rad=0.18,
        require_progress_benefit=False,
    )

    assert evaluation.benefit_mode == "legacy"
    assert evaluation.benefit_gate_passed
    assert evaluation.admissible


def test_exact_phase_residual_fails_closed_on_stale_scan():
    evaluation = evaluate_phase_residual(
        _scan(age=0.051),
        base_steering_rad=-0.18,
        exact_residual_rad=0.0175,
        speed_mps=2.0,
    )

    assert not evaluation.admissible
    assert not evaluation.hard_gate_passed
    assert evaluation.reason == "stale_scan"


def test_real_scale_scan_smoke_stays_inside_small_compute_budget():
    beam_count = 1080
    ranges = np.full(beam_count, 8.0, dtype=float)
    config = LocalTimeGainConfig(maximum_scan_points=720)
    prepared = prepare_local_scan(
        ranges,
        -2.35,
        4.70 / float(beam_count - 1),
        0.05,
        12.0,
        1,
        0.01,
        config=config,
    )

    decision = evaluate_local_time_gain(
        prepared,
        base_steering_rad=0.20,
        speed_mps=2.0,
        previous_steering_rad=0.19,
        config=config,
    )

    assert len(decision.candidates) == 5
    # A loose regression ceiling: typical Jetson execution is below 5 ms,
    # while the margin avoids making shared CI scheduling a functional test.
    assert decision.compute_time_ms < 30.0
