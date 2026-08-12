"""ROS-glue tests for the independent SN-LPTG experiment node."""

import math
import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.mapless_rh_continuous_node import (  # noqa: E402
    ContinuousMaplessRhNode,
)
from spaceracing_2026.mapless_rh_sn_lptg_node import (  # noqa: E402
    ConsecutiveSnLptgGate,
    CORE_REASON_CODES,
    METHOD_ID,
    STATE_FIELD_COUNT,
    STATE_SCHEMA_VERSION,
    STATE_TOPIC,
    SnLptgMaplessRhNode,
)
from spaceracing_2026.sn_lptg import (  # noqa: E402
    SnLptgArcEvaluation,
    SnLptgConfig,
    SnLptgDecision,
)
from spaceracing_2026.sn_lptg_residual_exposure import (  # noqa: E402
    LeakyResidualYawExposureGate,
    SnLptgExposureResult,
)


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class _Clock:
    def __init__(self, nanoseconds):
        self.nanoseconds = int(nanoseconds)

    def now(self):
        return SimpleNamespace(nanoseconds=self.nanoseconds)


def _arc(candidate_id, steering, passage_time, clearance=0.20):
    trajectory = np.zeros((2, 3), dtype=np.float64)
    profile = np.asarray((clearance, clearance), dtype=np.float64)
    speed = np.asarray((2.0, 2.0), dtype=np.float64)
    return SnLptgArcEvaluation(
        candidate_id=candidate_id,
        steering_rad=steering,
        valid=True,
        reason="valid",
        passage_time_s=passage_time,
        gate_arc_length_m=1.8,
        gate_progress_m=1.8,
        minimum_clearance_m=clearance,
        minimum_lateral_speed_mps=2.0,
        minimum_braking_speed_mps=2.0,
        minimum_reachable_speed_mps=2.0,
        trajectory_vehicle_m=trajectory,
        clearance_profile_m=profile,
        speed_profile_mps=speed,
    )


def _decision():
    return SnLptgDecision(
        selected_steering_rad=0.12,
        selected_speed_mps=2.0,
        proposed_steering_rad=0.12,
        proposed_residual_rad=0.02,
        admitted=True,
        reason="selected_sn_lptg",
        common_gate_distance_m=1.8,
        target_heading_rad=0.15,
        time_gradient_s_per_rad=-0.20,
        predicted_time_gain_s=0.010,
        required_time_gain_s=0.002,
        compute_time_ms=2.0,
        source_stamp_ns=900_000_000,
        receipt_stamp_ns=1_000_000_000,
        scan_age_s=0.010,
        evaluations=(
            _arc(0, 0.10, 1.000),
            _arc(1, 0.0825, 1.010),
            _arc(2, 0.1175, 0.990),
            _arc(3, 0.12, 0.990),
        ),
        terminal_lateral_delta_m=0.010,
        terminal_heading_delta_rad=0.020,
        terminal_heading_degradation_rad=0.005,
        terminal_rejoin_time_s=0.25,
        residual_scale=1.0,
        residual_refinement_rollouts=0,
        terminal_reentry_gate_passed=True,
        rollout_evaluation_count=4,
    )


def _drive(steering=0.10, speed=2.0):
    return SimpleNamespace(
        drive=SimpleNamespace(
            steering_angle=float(steering),
            speed=float(speed),
        )
    )


def _exposure(applied):
    rate = 2.0 / 0.25 * (math.tan(0.12) - math.tan(0.10))
    increment = rate * 0.02 if applied else 0.0
    return SnLptgExposureResult(
        evaluated=bool(applied),
        state_valid=True,
        dt_s=0.02,
        decay_tau_s=0.65,
        speed_mps=2.0,
        exposure_pre_rad=0.0,
        yaw_rate_delta_radps=rate if applied else 0.0,
        exposure_increment_rad=increment,
        exposure_trial_rad=increment,
        exposure_post_rad=increment if applied else 0.0,
        exposure_limit_rad=0.035,
        exposure_release_rad=0.021,
        latch_before=0,
        latch_after=0,
        gate_passed=bool(applied),
        reason="pass" if applied else "inactive",
    )


def _minimal_node(required=2):
    node = SnLptgMaplessRhNode.__new__(SnLptgMaplessRhNode)
    node.sn_lptg_config = SnLptgConfig(compute_budget_ms=15.0)
    node.sn_lptg_enabled = True
    node.sn_lptg_shadow_mode = False
    node._sn_confirmation_gate = ConsecutiveSnLptgGate(
        required=required,
        maximum_candidate_delta_rad=0.0175,
    )
    node._sn_exposure_gate = LeakyResidualYawExposureGate()
    node._sn_exposure_gate.last_timestamp_ns = 1_000_000_000
    node._sn_pending_state = None
    node._sn_frame_sequence = 2
    node._sn_selected_gap_index = 90
    node._sn_callback_receipt_ns = 1_000_000_000
    node._sn_last_final_steering = 0.10
    node.selected_control_scan_receipt_stamp_ns = 1_000_000_000
    node.selected_control_scan_source_stamp_ns = 900_000_000
    node.selected_control_scan_evidence_sequence = 1
    node.selected_control_scan_is_latest = False
    node.command_steering_limit = 0.22
    node.last_adaptive_stamp_ns = 1
    node.last_adaptive_steering = 0.10
    node.last_adaptive_steering_rate = 0.0
    node.last_adaptive_target_angle = 0.10
    node.previous_continuous_steering = 0.10
    node._captured_adaptive_result = None
    node._captured_recovery = None
    node.sn_lptg_evaluated_count = 0
    node.sn_lptg_admitted_count = 0
    node.sn_lptg_applied_count = 0
    node.sn_lptg_revoked_count = 0
    node.sn_lptg_state_pub = _Publisher()
    clock = _Clock(1_010_000_000)
    node.get_clock = lambda: clock
    return node, clock


def test_identity_is_a_sibling_experiment_not_the_frozen_v9_node():
    assert METHOD_ID == "mapless_rh_sn_lptg_v10"
    assert STATE_TOPIC == "/mapless_rh/sn_lptg_state"
    assert STATE_SCHEMA_VERSION == 14.0
    assert issubclass(SnLptgMaplessRhNode, ContinuousMaplessRhNode)


def test_terminal_reentry_defaults_and_ros_parameters_are_bound():
    config = SnLptgConfig()
    assert config.maximum_terminal_lateral_delta_m == pytest.approx(0.05)
    assert config.maximum_terminal_heading_delta_rad == pytest.approx(0.06)
    assert config.maximum_terminal_heading_degradation_rad == pytest.approx(0.02)
    assert config.maximum_terminal_rejoin_time_s == pytest.approx(0.65)
    assert config.terminal_scale_safety_factor == pytest.approx(0.98)
    assert config.maximum_refinement_rollouts == 2

    source = inspect.getsource(SnLptgMaplessRhNode.__init__)
    assert 'sn_lptg_terminal_lateral_limit_m", 0.045' in source
    for parameter in (
        "sn_lptg_terminal_lateral_limit_m",
        "sn_lptg_terminal_heading_limit_rad",
        "sn_lptg_terminal_heading_degradation_limit_rad",
        "sn_lptg_terminal_rejoin_time_limit_s",
        "sn_lptg_terminal_scale_safety_factor",
        "sn_lptg_terminal_refinement_rollouts",
        "sn_lptg_exposure_decay_tau_s",
        "sn_lptg_exposure_limit_rad",
        "sn_lptg_exposure_release_rad",
        "sn_lptg_exposure_maximum_dt_s",
    ):
        assert source.count(parameter) == 2


def test_confirmation_requires_distinct_consistent_scan_evidence():
    gate = ConsecutiveSnLptgGate(
        required=2,
        maximum_candidate_delta_rad=0.0175,
    )

    assert gate.update(True, 1, 0.120, 0.020) == (
        False,
        "awaiting_confirmation",
    )
    assert gate.update(True, 1, 0.120, 0.020) == (
        False,
        "duplicate_evidence",
    )
    assert gate.update(True, 2, 0.125, 0.025) == (True, "confirmed")


def test_confirmation_resets_on_residual_sign_or_candidate_change():
    gate = ConsecutiveSnLptgGate(required=2, maximum_candidate_delta_rad=0.01)
    gate.update(True, 1, 0.120, 0.020)

    authorized, reason = gate.update(True, 2, 0.090, -0.010)

    assert not authorized
    assert reason == "candidate_change"
    assert gate.count == 1
    assert gate.residual_sign == -1


def test_parent_negative_evidence_revokes_provisional_residual(
    monkeypatch,
):
    node, _ = _minimal_node(required=1)
    decision = _decision()
    prepared = SimpleNamespace(informed_beam_count=181)
    node._evaluate_current_sn_lptg = lambda *args: (decision, prepared)

    def parent_schedule(instance, data, raw_ranges, drive_msg):
        instance.last_adaptive_stamp_ns = 2
        instance.last_adaptive_steering = 0.12
        instance.last_adaptive_steering_rate = 0.02
        instance.last_adaptive_target_angle = 0.12
        instance.previous_continuous_steering = 0.12
        instance._captured_adaptive_result = SimpleNamespace(
            candidate_valid=False
        )
        instance._captured_recovery = SimpleNamespace(active=True)
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    result = node.apply_adaptive_speed_schedule(None, None, _drive())

    assert result.drive.steering_angle == pytest.approx(0.10)
    assert not node._sn_pending_state["authorized"]
    assert not node._sn_pending_state["survived_parent"]
    assert node._sn_pending_state["node_reason"] == "parent_negative"
    assert node._sn_pending_state["revoked"]
    assert node._sn_confirmation_gate.count == 0
    assert node.sn_lptg_revoked_count == 1
    assert node.last_adaptive_steering == pytest.approx(0.10)
    assert node.last_adaptive_target_angle == pytest.approx(0.10)
    assert node.previous_continuous_steering == pytest.approx(0.10)


def test_two_fresh_frames_apply_only_after_confirmation(monkeypatch):
    node, clock = _minimal_node(required=2)
    decision = _decision()
    prepared = SimpleNamespace(informed_beam_count=181)
    node._evaluate_current_sn_lptg = lambda *args: (decision, prepared)

    def parent_schedule(instance, data, raw_ranges, drive_msg):
        instance.last_adaptive_stamp_ns += 1
        instance._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        instance._captured_recovery = SimpleNamespace(active=False)
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    first = node.apply_adaptive_speed_schedule(None, None, _drive())
    node.selected_control_scan_evidence_sequence = 2
    node.selected_control_scan_receipt_stamp_ns = 1_020_000_000
    clock.nanoseconds = 1_030_000_000
    second = node.apply_adaptive_speed_schedule(None, None, _drive())

    assert first.drive.steering_angle == pytest.approx(0.10)
    assert second.drive.steering_angle == pytest.approx(0.12)
    assert node._sn_pending_state["authorized"]
    assert node._sn_pending_state["survived_parent"]


def test_parent_steering_mismatch_revokes_and_rebinds_history(monkeypatch):
    node, _ = _minimal_node(required=1)
    node._evaluate_current_sn_lptg = lambda *args: (
        _decision(),
        SimpleNamespace(informed_beam_count=181),
    )

    def parent_schedule(instance, data, raw_ranges, drive_msg):
        instance.last_adaptive_stamp_ns = 2
        instance.last_adaptive_steering = 0.18
        instance.last_adaptive_target_angle = 0.18
        instance.previous_continuous_steering = 0.18
        instance._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        instance._captured_recovery = SimpleNamespace(active=False)
        drive_msg.drive.steering_angle = 0.18
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    result = node.apply_adaptive_speed_schedule(None, None, _drive())

    assert result.drive.steering_angle == pytest.approx(0.10)
    assert not node._sn_pending_state["authorized"]
    assert node._sn_pending_state["revoked"]
    assert node._sn_pending_state["node_reason"] == "parent_steering_mismatch"
    assert node.last_adaptive_steering == pytest.approx(0.10)
    assert node.last_adaptive_target_angle == pytest.approx(0.10)
    assert node.previous_continuous_steering == pytest.approx(0.10)


def test_core_deadline_never_injects_candidate_into_parent(monkeypatch):
    node, _ = _minimal_node(required=1)
    deadline = replace(
        _decision(),
        admitted=False,
        reason="compute_deadline",
        compute_time_ms=15.1,
    )
    node._evaluate_current_sn_lptg = lambda *args: (
        deadline,
        SimpleNamespace(informed_beam_count=181),
    )
    observed = []

    def parent_schedule(instance, data, raw_ranges, drive_msg):
        observed.append(float(drive_msg.drive.steering_angle))
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    result = node.apply_adaptive_speed_schedule(None, None, _drive())

    assert observed == [pytest.approx(0.10)]
    assert result.drive.steering_angle == pytest.approx(0.10)
    assert not node._sn_pending_state["authorized"]
    assert not node._sn_pending_state["revoked"]
    assert node._sn_confirmation_gate.count == 0


def test_final_handoff_age_revokes_before_publish(monkeypatch):
    node, clock = _minimal_node(required=1)
    decision = _decision()
    node._sn_pending_state = {
        "decision": decision,
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 2.0,
        "speed_after_parent": 1.8,
        "node_reason": "authorized",
        "evidence_sequence": 1,
        "confirmation_count": 1,
        "core_admitted": True,
        "authorized": True,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": True,
        "steering_after_parent": 0.12,
        "handoff_age_s": 0.010,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
    }
    captured = []
    node._publish_sn_lptg_state = lambda state, steering, speed: captured.append(
        (dict(state), steering, speed)
    )
    clock.nanoseconds = 1_060_000_000

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda instance, data, raw_ranges, drive_msg: drive_msg,
    )

    result = node.apply_predictive_shield(None, None, _drive(0.12, 1.8))

    assert result.drive.steering_angle == pytest.approx(0.10)
    assert captured[0][0]["node_reason"] == "stale_handoff"
    assert captured[0][0]["revoked"]
    assert not captured[0][0]["authorized"]
    assert captured[0][0]["handoff_age_s"] == pytest.approx(0.060)
    assert node.sn_lptg_revoked_count == 1


def test_state_schema_is_fixed_length_and_all_finite():
    node, _ = _minimal_node(required=1)
    state = {
        "decision": _decision(),
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 2.0,
        "speed_after_parent": 2.0,
        "node_reason": "authorized",
        "evidence_sequence": 2,
        "confirmation_count": 1,
        "core_admitted": True,
        "authorized": True,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": True,
        "steering_after_parent": 0.12,
        "handoff_age_s": 0.012,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
        "exposure": _exposure(True),
    }

    node._publish_sn_lptg_state(state, 0.12, 2.0)

    values = node.sn_lptg_state_pub.messages[-1].data
    assert len(values) == STATE_FIELD_COUNT
    assert values[0] == STATE_SCHEMA_VERSION
    assert all(math.isfinite(float(value)) for value in values)
    assert values[43] == 1.0
    assert values[44] == 0.0
    assert values[50] == 4.0
    assert values[51] == pytest.approx(0.010)
    assert values[52] == pytest.approx(0.020)
    assert values[53] == pytest.approx(0.005)
    assert values[54] == pytest.approx(0.25)
    assert values[55] == pytest.approx(1.0)
    assert values[56] == 0.0
    assert values[57] == 1.0
    assert values[58] == 1.0
    assert values[59] == 1.0
    assert values[60] == pytest.approx(0.02)
    assert values[61] == pytest.approx(0.65)
    assert values[68] == pytest.approx(0.035)
    assert values[69] == pytest.approx(0.021)
    assert values[72] == 1.0
    assert values[73] == 1.0


def test_schema12_publishes_exact_refinement_rollout_count_and_reason():
    node, _ = _minimal_node(required=1)
    evaluations = _decision().evaluations + (
        _arc(4, 0.110000, 0.995, 0.21),
        _arc(5, 0.114375, 0.970, 0.27),
    )
    decision = replace(
        _decision(),
        selected_steering_rad=0.114375,
        proposed_steering_rad=0.114375,
        proposed_residual_rad=0.014375,
        predicted_time_gain_s=0.030,
        reason="selected_sn_lptg_shrunk",
        residual_scale=0.5,
        residual_refinement_rollouts=2,
        rollout_evaluation_count=6,
        evaluations=evaluations,
    )
    state = {
        "decision": decision,
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 2.0,
        "speed_after_parent": 2.0,
        "node_reason": "authorized",
        "evidence_sequence": 2,
        "confirmation_count": 2,
        "core_admitted": True,
        "authorized": True,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": True,
        "steering_after_parent": 0.114375,
        "handoff_age_s": 0.012,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
        "exposure": _exposure(True),
    }

    node._publish_sn_lptg_state(state, 0.114375, 2.0)

    values = node.sn_lptg_state_pub.messages[-1].data
    assert len(decision.evaluations) == 6
    assert values[3] == CORE_REASON_CODES["selected_sn_lptg_shrunk"]
    assert values[17] == pytest.approx(0.970)
    assert values[28] == pytest.approx(0.27)
    assert values[50] == 6.0
    assert values[55] == pytest.approx(0.5)
    assert values[56] == 2.0


@pytest.mark.parametrize("mode", ("missing", "duplicate"))
def test_schema12_admitted_proposal_requires_one_exact_valid_rollout(mode):
    node, _ = _minimal_node(required=1)
    decision = _decision()
    if mode == "missing":
        decision = replace(
            decision,
            selected_steering_rad=0.121,
            proposed_steering_rad=0.121,
            proposed_residual_rad=0.021,
        )
    else:
        decision = replace(
            decision,
            evaluations=decision.evaluations + (_arc(4, 0.12, 0.990),),
            rollout_evaluation_count=5,
        )
    state = {
        "decision": decision,
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 2.0,
        "speed_after_parent": 2.0,
        "node_reason": "authorized",
        "evidence_sequence": 2,
        "confirmation_count": 2,
        "core_admitted": True,
        "authorized": True,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": True,
        "steering_after_parent": decision.proposed_steering_rad,
        "handoff_age_s": 0.012,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
        "exposure": _exposure(False),
    }

    with pytest.raises(RuntimeError, match="matching valid exact rollout"):
        node._publish_sn_lptg_state(
            state,
            decision.proposed_steering_rad,
            2.0,
        )


@pytest.mark.parametrize("valid_refinement", (False, True))
def test_schema12_refinement_fallback_binds_candidate_to_final_exact_rollout(
    valid_refinement,
):
    node, _ = _minimal_node(required=1)
    refinement = _arc(4, 0.11, 0.985, 0.21)
    if not valid_refinement:
        refinement = replace(
            refinement,
            valid=False,
            reason="footprint_collision",
        )
    decision = replace(
        _decision(),
        selected_steering_rad=0.10,
        proposed_steering_rad=0.11,
        proposed_residual_rad=0.01,
        admitted=False,
        reason=(
            "terminal_reentry_gate"
            if valid_refinement
            else "candidate_infeasible"
        ),
        predicted_time_gain_s=(0.015 if valid_refinement else -1.0),
        evaluations=_decision().evaluations + (refinement,),
        terminal_lateral_delta_m=0.051,
        terminal_heading_delta_rad=0.020,
        terminal_heading_degradation_rad=0.005,
        terminal_rejoin_time_s=0.66,
        residual_scale=0.0,
        residual_refinement_rollouts=1,
        terminal_reentry_gate_passed=False,
        rollout_evaluation_count=5,
    )
    state = {
        "decision": decision,
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 2.0,
        "speed_after_parent": 2.0,
        "node_reason": "core_fallback",
        "evidence_sequence": 2,
        "confirmation_count": 0,
        "core_admitted": False,
        "authorized": False,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": False,
        "steering_after_parent": 0.10,
        "handoff_age_s": 0.012,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
        "exposure": _exposure(False),
    }

    node._publish_sn_lptg_state(state, 0.10, 2.0)

    values = node.sn_lptg_state_pub.messages[-1].data
    assert values[8] == pytest.approx(0.11)
    assert values[11] == pytest.approx(0.01)
    assert values[50] == 5.0
    assert values[56] == 1.0
    if valid_refinement:
        assert values[17] == pytest.approx(refinement.passage_time_s)
        assert values[24] == 1.0
        assert values[28] == pytest.approx(refinement.minimum_clearance_m)
    else:
        assert values[17] == -1.0
        assert values[24] == 0.0
        assert values[28] == -1.0


def test_final_mismatch_is_published_as_authorized_then_revoked():
    node, _ = _minimal_node(required=1)
    state = {
        "decision": _decision(),
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 2.0,
        "speed_after_parent": 1.8,
        "node_reason": "authorized",
        "evidence_sequence": 2,
        "confirmation_count": 2,
        "core_admitted": True,
        "authorized": True,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": True,
        "steering_after_parent": 0.12,
        "handoff_age_s": 0.012,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
        "exposure": _exposure(False),
    }

    node._publish_sn_lptg_state(state, 0.10, 1.8)

    values = node.sn_lptg_state_pub.messages[-1].data
    assert values[4] == 10.0
    assert values[38] == 1.0
    assert values[43] == 0.0
    assert values[44] == 1.0
    assert node.sn_lptg_revoked_count == 1


def test_final_exposure_limit_revokes_residual_but_preserves_speed(monkeypatch):
    node, clock = _minimal_node(required=1)
    node._sn_exposure_gate.exposure_post_rad = 0.034
    node._sn_pending_state = {
        "decision": _decision(),
        "prepared": SimpleNamespace(informed_beam_count=181),
        "base_steering": 0.10,
        "input_speed": 3.0,
        "speed_after_parent": 2.7,
        "node_reason": "authorized",
        "evidence_sequence": 2,
        "confirmation_count": 2,
        "core_admitted": True,
        "authorized": True,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "survived_parent": True,
        "steering_after_parent": 0.12,
        "handoff_age_s": 0.012,
        "revoked": False,
        "prior_parent_stamp": 1,
        "prior_parent_steering": 0.10,
    }
    clock.nanoseconds = 1_020_000_000
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda instance, data, raw_ranges, drive_msg: drive_msg,
    )

    result = node.apply_predictive_shield(None, None, _drive(0.12, 2.5))

    values = node.sn_lptg_state_pub.messages[-1].data
    assert result.drive.steering_angle == pytest.approx(0.10)
    assert result.drive.speed == pytest.approx(2.5)
    assert values[4] == 11.0
    assert values[38] == 0.0
    assert values[42] == 0.0
    assert values[43] == 0.0
    assert values[44] == 1.0
    assert values[58] == 1.0
    assert values[59] == 1.0
    assert values[62] == pytest.approx(3.0)
    assert values[66] > values[68]
    assert values[67] == pytest.approx(values[63])
    assert values[71] == 1.0
    assert values[72] == 0.0
    assert values[73] == 2.0
    assert node._sn_confirmation_gate.count == 0
    assert node.sn_lptg_revoked_count == 1
