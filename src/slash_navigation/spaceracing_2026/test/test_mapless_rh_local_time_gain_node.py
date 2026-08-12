"""Node-glue tests for the independently named local time-gain experiment."""

import math
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.local_time_gain import (  # noqa: E402
    LocalTimeGainConfig,
    PhaseResidualEvaluation,
)
from spaceracing_2026.corner_route_commitment import (  # noqa: E402
    CornerRouteCommitment,
    CornerRouteCommitmentConfig,
    SameTurnRecoveryReentryLockout,
)
from spaceracing_2026.mapless_rh_continuous_node import (  # noqa: E402
    ContinuousMaplessRhNode,
)
from spaceracing_2026.mapless_rh_highspeed_fresh_node import (  # noqa
    ConsecutiveEvidenceGate,
)
from spaceracing_2026.mapless_rh_local_time_gain_node import (  # noqa
    BoundedApexOnsetLatch,
    BoundedEntryApproachLatch,
    ConsecutiveCurrentCertificateGate,
    ConsecutiveRouteGate,
    LocalTimeGainMaplessRhNode,
    METHOD_ID,
    STATE_SCHEMA_VERSION,
    STATE_TOPIC,
    SteeringTrendWindow,
)


class _Clock:
    def __init__(self, value=2_000_000_000):
        self.nanoseconds = int(value)

    def now(self):
        return self


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class _Trend:
    def update(self, _stamp_ns, steering):
        sign = 1 if steering > 0.0 else (-1 if steering < 0.0 else 0)
        return abs(float(steering)), 0.20, sign, True

    def reset(self):
        return None


class _ApexOnsetTrend:
    """Deterministic rising magnitudes for ENTRY-to-APEX node tests."""

    def __init__(self, magnitudes, slopes=None):
        self._magnitudes = tuple(float(value) for value in magnitudes)
        self._slopes = (
            tuple(float(value) for value in slopes)
            if slopes is not None
            else (0.20,) * len(self._magnitudes)
        )
        if len(self._slopes) != len(self._magnitudes):
            raise ValueError("magnitude and slope sequences must align")
        self._index = 0

    def update(self, _stamp_ns, _steering):
        index = min(self._index, len(self._magnitudes) - 1)
        self._index += 1
        return self._magnitudes[index], self._slopes[index], 1, True

    def reset(self):
        return None


class _ConfirmedOpenGate:
    def __init__(self):
        self.required = 3
        self.count = 3

    def update(self, valid, _stamp_ns):
        self.count = 3 if valid else 0
        return bool(valid)

    def reset(self):
        self.count = 0


def _drive(steering=0.18, speed=2.0):
    return SimpleNamespace(
        drive=SimpleNamespace(
            steering_angle=float(steering),
            speed=float(speed),
        )
    )


def _scan():
    return SimpleNamespace(
        ranges=[8.0] * 181,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        range_min=0.05,
        range_max=12.0,
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=1, nanosec=0),
        ),
    )


def _prepared_scan(**kwargs):
    return SimpleNamespace(
        receipt_age_s=float(kwargs.get("receipt_age_s", 0.001)),
        source_stamp_ns=int(kwargs.get("source_stamp_ns", 1)),
        receipt_stamp_ns=int(kwargs.get("receipt_stamp_ns", 1)),
    )


def _set_selected_scan_evidence(node, sequence):
    resolved = int(sequence)
    node.selected_control_scan_evidence_sequence = resolved
    node.selected_control_scan_source_stamp_ns = (
        1_000_000_000 + resolved * 1_000_000
    )
    node.selected_control_scan_receipt_stamp_ns = (
        1_990_000_000 + resolved * 1_000_000
    )
    node.selected_control_scan_is_latest = True


def _set_latest_preview_evidence(node, sequence):
    resolved = int(sequence)
    source_stamp_ns = 1_000_000_000 + resolved * 1_000_000
    scan = _scan()
    scan.header.stamp.sec = source_stamp_ns // 1_000_000_000
    scan.header.stamp.nanosec = source_stamp_ns % 1_000_000_000
    node.latest_evidence_snapshot = (
        scan,
        1_990_000_000 + resolved * 1_000_000,
    )


def _set_outside_gap(node, frame, turn_sign=1):
    if int(turn_sign) > 0:
        markers = (48, 96)
        selected_index = 60
    else:
        markers = (84, 132)
        selected_index = 120
    node._route_gap_snapshot = (
        int(frame),
        markers,
        selected_index,
    )


def _set_positive_turn_gap(node, frame, side, width_bin=4):
    if int(width_bin) == 4:
        markers = (48, 96)
    elif int(width_bin) == 3:
        markers = (54, 90)
    else:
        raise ValueError("test helper supports width bins 3 and 4")
    selected_index = 60 if int(side) < 0 else 90
    node._route_gap_snapshot = (
        int(frame),
        markers,
        selected_index,
    )


def _bare_node():
    node = LocalTimeGainMaplessRhNode.__new__(LocalTimeGainMaplessRhNode)
    node._route_frame_sequence = 2
    node._route_callback_receipt_ns = 1_999_000_000
    node._route_gap_snapshot = (2, (30, 150), 120)
    node._route_pending_state = None
    node._last_route_published_steering = 0.18
    node._last_route_published_stamp_ns = 1_980_000_000
    node._last_parent_candidate_valid = True
    node._last_parent_recovery_active = False
    node.local_time_gain_applied_count = 0
    node.local_time_gain_revoked_count = 0
    node.local_time_gain_apex_preview_count = 0
    node.local_time_gain_enabled = True
    node.local_time_gain_apex_speed_decoupling_enabled = True
    node.local_time_gain_phase_apex_preview_enabled = False
    node.local_time_gain_apex_preview_residual_target_rad = 0.012
    node.local_time_gain_apex_preview_min_certificate_slope_radps = 0.08
    node.local_time_gain_apex_preview_max_gap_width_bin = 4
    node.local_time_gain_apex_preview_max_base_clearance_m = 0.32
    node.local_time_gain_apex_preview_max_continuation_clearance_m = 0.34
    node.local_time_gain_apex_preview_max_crossing_jump_rad = 0.006
    node.local_time_gain_apex_preview_max_entry_phase_frame = 9
    node.local_time_gain_compute_budget_ms = 5.0
    node.local_time_gain_minimum_abs_base_steering_rad = 0.06
    node.local_time_gain_config = LocalTimeGainConfig(
        minimum_clearance_m=0.0,
    )
    node.local_time_gain_gate = ConsecutiveRouteGate(2)
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            minimum_entry_frames=6,
        )
    )
    node._route_trend = _Trend()
    node._entry_approach_latch = BoundedEntryApproachLatch(2)
    node._apex_onset_latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_weak_frames=2,
        maximum_latch_age_frames=8,
        maximum_arm_age_frames=2,
        minimum_arm_hold_slope_radps=-0.030,
        minimum_crossing_window_slope_radps=0.10,
        maximum_crossing_jump_rad=0.006,
    )
    node._apex_preview_gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
        maximum_candidate_delta=0.0175,
    )
    node._apex_preview_evidence_identity = None
    node._apex_preview_evidence_sequence = 0
    node.latest_evidence_snapshot = None
    node._straight_stitch_gate = ConsecutiveCurrentCertificateGate(2)
    node._straight_stitch_open_gate = _ConfirmedOpenGate()
    node._reentry_lockout = SameTurnRecoveryReentryLockout(
        release_threshold_rad=0.045,
        release_confirmation_frames=3,
    )
    node.local_time_gain_phase_entry_slope_radps = 0.12
    node.local_time_gain_phase_apex_slope_radps = 0.08
    node.local_time_gain_phase_exit_slope_radps = -0.12
    node.local_time_gain_phase_apex_continuation_start_frame = 5
    node.local_time_gain_phase_apex_continuation_minimum_ratio = 0.94
    node.local_time_gain_phase_apex_continuation_maximum_debit_m = 0.018
    node.local_time_gain_apex_minimum_magnitude_ratio = 0.90
    node.local_time_gain_straight_stitch_enabled = True
    node.local_time_gain_straight_stitch_admission_rad = 0.0175
    node.local_time_gain_straight_stitch_hold_rad = 0.0175
    node.local_time_gain_straight_stitch_filtered_rad = 0.020
    node.local_time_gain_straight_stitch_maximum_slope_radps = 0.25
    node.local_time_gain_state_pub = _Publisher()
    node.recovery_committer = SimpleNamespace(state=0)
    node.continuous_config = SimpleNamespace(continuity_enabled=False)
    node.use_reachability_core = False
    node.racing_line_enabled = False
    node.raceline_local_planner_enabled = False
    node.global_raceline_advisor_enabled = False
    node.advisor_candidate_scoring_enabled = False
    node.mpc_advisor_enabled = False
    node.racing_global_enabled = False
    node.predictive_shield = None
    node.Follow = False
    node.chaoche = False
    node.dynamic_obs = False
    node.GO_STARIGHT = 0
    node.last_in_straight = False
    node.latest_straight_gate = SimpleNamespace(count=0, required=3)
    _set_selected_scan_evidence(node, 1)
    node.last_adaptive_stamp_ns = 1_900_000_000
    node.last_adaptive_steering = 0.18
    node.last_adaptive_steering_rate = 0.0
    node.last_adaptive_target_angle = 0.18
    node.previous_continuous_steering = 0.18
    node._captured_adaptive_result = SimpleNamespace(candidate_valid=True)
    node._captured_recovery = SimpleNamespace(active=False)
    node.get_clock = lambda: _Clock()
    node.current_measured_speed = lambda: 2.0
    node.apply_command_steering_limit = lambda drive: drive
    return node


def _phase_evaluation(
    admissible=True,
    compute_ms=0.5,
    *,
    residual=-0.0175,
    base_steering=0.18,
    benefit_mode="entry",
    relative_clearance_credit=0.0,
    inward_progress_ratio=2.5,
    clearance_debit=None,
):
    base_clearance = (
        0.20
        if clearance_debit is None
        else float(clearance_debit)
    )
    selected_clearance = 0.24 if clearance_debit is None else 0.0
    return PhaseResidualEvaluation(
        residual_rad=float(residual),
        steering_rad=float(base_steering + residual),
        base_minimum_clearance_m=base_clearance,
        minimum_clearance_m=selected_clearance,
        required_clearance_m=0.20,
        base_terminal_progress_m=1.70,
        terminal_progress_m=1.72,
        base_terminal_yaw_rad=0.50,
        terminal_yaw_rad=0.45,
        hard_gate_passed=bool(admissible),
        progress_gate_passed=bool(admissible),
        admissible=bool(admissible),
        reason="admissible" if admissible else "hard_gate",
        compute_time_ms=float(compute_ms),
        fixed_clearance_gate_passed=bool(admissible),
        relative_clearance_gate_passed=bool(admissible),
        benefit_gate_passed=bool(admissible),
        base_terminal_lateral_m=0.30,
        terminal_lateral_m=0.25,
        inward_lateral_gain_m=0.05,
        forward_progress_loss_m=-0.02,
        absolute_yaw_increase_rad=-0.05,
        inward_progress_ratio=float(inward_progress_ratio),
        relative_clearance_credit_m=float(relative_clearance_credit),
        benefit_mode=str(benefit_mode),
    )


def test_identity_is_separate_from_the_79_second_parent():
    assert METHOD_ID == "mapless_rh_local_time_gain_v9"
    assert STATE_SCHEMA_VERSION == 16.0
    assert STATE_TOPIC == "/mapless_rh/local_time_gain_state"
    assert issubclass(LocalTimeGainMaplessRhNode, ContinuousMaplessRhNode)


def test_apex_onset_latch_uses_distinct_scan_secant_not_window_slope():
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_weak_frames=2,
        maximum_latch_age_frames=8,
    )
    identity = (1, 6, 1)

    assert not latch.update(
        10,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.098,
        0.16,
    )
    assert latch.armed
    assert not latch.active
    assert latch.update(
        11,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        0.103,
        0.10,
    )
    assert latch.active
    assert latch.source_frame == 10
    assert latch.crossing_frame == 11
    assert latch.latch_frame == 11
    assert latch.crossing_slope_radps == pytest.approx(0.25)
    assert latch.age_frames == 0
    assert latch.update(
        12,
        identity,
        (3, 1_040_000_000, 2_040_000_000),
        0.112,
        0.09,
    )
    assert latch.age_frames == 1


@pytest.mark.parametrize(
    "crossing_window_slope,expected_active",
    ((0.099, False), (0.10, True)),
)
def test_apex_onset_latch_enforces_crossing_window_slope(
    crossing_window_slope,
    expected_active,
):
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        minimum_crossing_window_slope_radps=0.10,
        maximum_crossing_jump_rad=0.006,
    )
    identity = (1, 6, 4)

    assert not latch.update(
        10,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.097,
        0.16,
    )
    active = latch.update(
        11,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        0.101,
        crossing_window_slope,
    )
    assert active is expected_active
    assert latch.active is expected_active
    assert latch.missed is (not expected_active)


def test_apex_onset_latch_bridges_one_subthreshold_trend_wobble():
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_weak_frames=2,
        maximum_latch_age_frames=8,
        maximum_arm_age_frames=2,
        minimum_arm_hold_slope_radps=-0.030,
        maximum_crossing_jump_rad=0.006,
    )
    identity = (1, 6, 4)

    assert not latch.update(
        1551,
        identity,
        (31, 1_000_000_000, 2_000_000_000),
        0.096231,
        0.036516,
    )
    assert not latch.update(
        1552,
        identity,
        (32, 1_020_000_000, 2_020_000_000),
        0.099094,
        -0.020664,
    )
    assert latch.armed
    assert latch.source_frame == 1551
    assert latch.update(
        1553,
        identity,
        (33, 1_040_000_000, 2_040_000_000),
        0.101745,
        0.118288,
    )
    assert latch.active
    assert latch.source_frame == 1551
    assert latch.crossing_frame == 1553
    assert latch.crossing_slope_radps == pytest.approx(0.13785)


def test_apex_onset_latch_rejects_crossing_after_arm_age_limit():
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_arm_age_frames=2,
        minimum_arm_hold_slope_radps=-0.030,
        maximum_crossing_jump_rad=0.006,
    )
    identity = (1, 6, 4)

    assert not latch.update(
        20,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.096,
        0.04,
    )
    assert not latch.update(
        21,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        0.097,
        -0.01,
    )
    assert not latch.update(
        22,
        identity,
        (3, 1_040_000_000, 2_040_000_000),
        0.098,
        -0.01,
    )
    assert not latch.update(
        23,
        identity,
        (4, 1_060_000_000, 2_060_000_000),
        0.101,
        0.15,
    )
    assert latch.missed
    assert not latch.armed
    assert not latch.active


@pytest.mark.parametrize(
    "weak_magnitude,weak_slope",
    ((0.095, -0.020), (0.097, -0.031)),
)
def test_apex_onset_latch_rejects_unbounded_arm_wobble(
    weak_magnitude,
    weak_slope,
):
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_arm_age_frames=2,
        minimum_arm_hold_slope_radps=-0.030,
        maximum_crossing_jump_rad=0.006,
    )
    identity = (1, 6, 4)
    assert not latch.update(
        30,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.096,
        0.04,
    )
    assert not latch.update(
        31,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        weak_magnitude,
        weak_slope,
    )
    assert latch.missed
    assert not latch.armed


@pytest.mark.parametrize(
    "mutation",
    ("negative_slope", "identity_change", "frame_gap", "age_limit"),
)
def test_apex_onset_latch_revokes_bounded_or_negative_evidence(mutation):
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_weak_frames=2,
        maximum_latch_age_frames=2,
    )
    identity = (1, 6, 1)
    assert not latch.update(
        20,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.097,
        0.18,
    )
    assert latch.update(
        21,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        0.102,
        0.18,
    )

    if mutation == "negative_slope":
        assert not latch.update(
            22,
            identity,
            (3, 1_040_000_000, 2_040_000_000),
            0.104,
            -0.01,
        )
    elif mutation == "identity_change":
        assert not latch.update(
            22,
            (1, 7, 1),
            (3, 1_040_000_000, 2_040_000_000),
            0.104,
            0.18,
        )
    elif mutation == "frame_gap":
        assert not latch.update(
            23,
            identity,
            (3, 1_040_000_000, 2_040_000_000),
            0.104,
            0.18,
        )
    else:
        assert latch.update(
            22,
            identity,
            (3, 1_040_000_000, 2_040_000_000),
            0.104,
            0.18,
        )
        assert latch.update(
            23,
            identity,
            (4, 1_060_000_000, 2_060_000_000),
            0.105,
            0.18,
        )
        assert not latch.update(
            24,
            identity,
            (5, 1_080_000_000, 2_080_000_000),
            0.106,
            0.18,
        )
    assert not latch.active
    assert not latch.armed
    assert latch.missed


@pytest.mark.parametrize(
    "rolled_back_evidence",
    (
        (1, 1_040_000_000, 2_040_000_000),
        (3, 1_000_000_000, 2_040_000_000),
        (3, 1_040_000_000, 2_000_000_000),
    ),
)
def test_active_apex_onset_rejects_any_evidence_rollback(
    rolled_back_evidence,
):
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_weak_frames=2,
        maximum_latch_age_frames=8,
    )
    identity = (1, 6, 4)
    assert not latch.update(
        10,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.097,
        0.18,
    )
    assert latch.update(
        11,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        0.101,
        0.18,
    )

    assert not latch.update(
        12,
        identity,
        rolled_back_evidence,
        0.104,
        0.18,
    )
    assert not latch.active
    assert latch.missed


@pytest.mark.parametrize(
    "crossing_allowed,crossing_magnitude",
    ((False, 0.102), (True, 0.108)),
)
def test_apex_onset_latch_misses_neutral_or_large_first_crossing(
    crossing_allowed,
    crossing_magnitude,
):
    latch = BoundedApexOnsetLatch(
        0.10,
        0.12,
        maximum_weak_frames=2,
        maximum_crossing_jump_rad=0.006,
    )
    identity = (-1, 9, 1)

    assert not latch.update(
        30,
        identity,
        (1, 1_000_000_000, 2_000_000_000),
        0.097,
        0.18,
    )
    assert not latch.update(
        31,
        identity,
        (2, 1_020_000_000, 2_020_000_000),
        crossing_magnitude,
        0.08,
        crossing_allowed=crossing_allowed,
    )
    assert not latch.armed
    assert not latch.active
    assert latch.missed
    # MISSED is sticky for the remainder of this ENTRY epoch.
    assert not latch.update(
        32,
        identity,
        (3, 1_040_000_000, 2_040_000_000),
        0.099,
        0.18,
    )


@pytest.mark.parametrize(
    "bad_evidence",
    (
        (True, 1_000_000_000, 2_000_000_000),
        (1.5, 1_000_000_000, 2_000_000_000),
    ),
)
def test_onset_and_rollout_gates_reject_noninteger_evidence(
    bad_evidence,
):
    latch = BoundedApexOnsetLatch(0.10, 0.12)
    assert not latch.update(
        1,
        (1, 6, 4),
        bad_evidence,
        0.097,
        0.18,
    )
    assert latch.missed

    gate = ConsecutiveCurrentCertificateGate(2)
    assert gate.update(
        1,
        ("candidate",),
        bad_evidence,
        True,
    ) == (False, 0, False)
    assert gate.count == 0


def test_confirmation_requires_two_distinct_frames_and_revokes_immediately():
    gate = ConsecutiveRouteGate(2)

    assert gate.update(("gap", 2), 10) == (False, "candidate_change")
    assert gate.update(("gap", 2), 10) == (False, "awaiting_confirmation")
    assert gate.update(("gap", 2), 11) == (True, "confirmed")
    assert gate.update(("gap", 2), 12) == (True, "active")
    assert gate.reset()
    assert gate.active_identity is None
    assert gate.pending_count == 0


def test_current_certificate_gate_requires_consecutive_identity_and_revokes():
    gate = ConsecutiveCurrentCertificateGate(2)

    assert gate.update(
        10,
        ("gap", 1),
        (1, 1_000, 2_000),
        True,
    ) == (False, 1, False)
    assert gate.update(
        10,
        ("gap", 1),
        (1, 1_000, 2_000),
        True,
    ) == (False, 0, False)
    assert gate.update(
        11,
        ("gap", 1),
        (2, 1_100, 2_100),
        True,
    ) == (False, 1, False)
    assert gate.update(
        12,
        ("gap", 1),
        (3, 1_200, 2_200),
        True,
    ) == (True, 2, False)
    assert gate.update(
        13,
        ("gap", 2),
        (4, 1_300, 2_300),
        True,
    ) == (False, 1, True)
    assert gate.update(
        14,
        ("gap", 2),
        (5, 1_400, 2_400),
        False,
    ) == (False, 0, False)
    assert not gate.active
    assert gate.count == 0


def test_current_certificate_gate_quarantines_explicit_negative_scan():
    gate = ConsecutiveCurrentCertificateGate(2)
    identity = ("gap", 1)
    evidence = (10, 1_000, 2_000)

    assert gate.update(
        1, identity, evidence, False
    ) == (False, 0, False)
    assert gate._negative_evidence_floor == evidence
    assert gate.update(
        2, identity, evidence, True
    ) == (False, 0, False)
    assert gate._negative_evidence_floor == evidence
    assert gate.count == 0


def test_current_certificate_gate_needs_two_fresh_scans_after_negative():
    gate = ConsecutiveCurrentCertificateGate(2)
    identity = ("gap", 1)
    first = (10, 1_000, 2_000)
    second = (11, 1_100, 2_100)
    third = (12, 1_200, 2_200)

    assert gate.update(
        1, identity, first, False
    ) == (False, 0, False)
    assert gate.update(
        2, identity, first, True
    ) == (False, 0, False)
    assert gate.update(
        3, identity, second, True
    ) == (False, 1, False)
    assert gate.update(
        4, identity, third, True
    ) == (True, 2, False)


def test_current_certificate_gate_malformed_input_preserves_negative_floor():
    gate = ConsecutiveCurrentCertificateGate(2)
    identity = ("gap", 1)
    evidence = (10, 1_000, 2_000)

    assert gate.update(
        1, identity, evidence, False
    ) == (False, 0, False)
    assert gate.update(
        2, identity, None, True
    ) == (False, 0, False)
    assert gate._negative_evidence_floor == evidence
    assert gate.update(
        3, identity, evidence, True
    ) == (False, 0, False)


def test_current_certificate_gate_rollback_cannot_lower_negative_floor():
    gate = ConsecutiveCurrentCertificateGate(2)
    identity = ("gap", 1)
    rollback = (14, 1_400, 2_400)
    negative_floor = (15, 1_500, 2_500)
    fresh = (16, 1_600, 2_600)

    assert gate.update(
        1, identity, negative_floor, True
    ) == (False, 1, False)
    assert gate.update(
        2, identity, rollback, False
    ) == (False, 0, False)
    assert gate._negative_evidence_floor == negative_floor
    assert gate.update(
        3, identity, negative_floor, True
    ) == (False, 0, False)
    assert gate.update(
        4, identity, fresh, True
    ) == (False, 1, False)


def test_current_certificate_gate_restarts_after_frame_gap():
    gate = ConsecutiveCurrentCertificateGate(2)

    assert gate.update(
        20,
        ("zero",),
        (1, 1_000, 2_000),
        True,
    ) == (False, 1, False)
    assert gate.update(
        22,
        ("zero",),
        (2, 1_100, 2_100),
        True,
    ) == (False, 1, False)
    assert gate.update(
        23,
        ("zero",),
        (3, 1_200, 2_200),
        True,
    ) == (True, 2, False)


def test_current_certificate_gate_binds_candidate_steering_continuity():
    gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
        maximum_candidate_delta=0.0175,
    )

    assert gate.update(
        20,
        ("apex-policy",),
        (1, 1_000, 2_000),
        True,
        candidate_value=0.120,
    ) == (False, 1, False)
    # A different absolute command outside the bounded policy continuity
    # cannot inherit the first rollout certificate.
    assert gate.update(
        21,
        ("apex-policy",),
        (2, 1_100, 2_100),
        True,
        candidate_value=0.150,
    ) == (False, 1, False)
    assert gate.update(
        22,
        ("apex-policy",),
        (3, 1_200, 2_200),
        True,
        candidate_value=0.160,
    ) == (True, 2, False)


def test_duplicate_evidence_cannot_ratchet_candidate_steering_anchor():
    gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
        maximum_candidate_delta=0.0175,
    )

    assert gate.update(
        20,
        ("apex-policy",),
        (1, 1_000, 2_000),
        True,
        candidate_value=0.1000,
    ) == (False, 1, False)
    assert gate.update(
        21,
        ("apex-policy",),
        (1, 1_000, 2_000),
        True,
        candidate_value=0.1175,
    ) == (False, 1, False)
    # The fresh command is within one bound of the duplicate frame, but not
    # of the distinct scan that earned certificate one.
    assert gate.update(
        22,
        ("apex-policy",),
        (2, 1_100, 2_100),
        True,
        candidate_value=0.1350,
    ) == (False, 1, False)
    assert not gate.active


def test_current_certificate_gate_allows_one_neutral_evidence_hold():
    gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
    )

    assert gate.update(
        30,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    ) == (False, 1, False)
    # The independent evidence channel may run at half the control rate.
    # One adjacent control frame may therefore observe the same immutable
    # current certificate, but it must not increase the confirmation count.
    assert gate.update(
        31,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    ) == (False, 1, False)
    assert not gate.active
    assert gate.count == 1
    # Authorization still requires the next independent certificate to
    # advance sequence, source stamp and receipt stamp strictly together.
    assert gate.update(
        32,
        ("apex", 1),
        (9, 1_009, 2_009),
        True,
    ) == (True, 2, False)
    assert gate.active


def test_current_certificate_gate_authorizes_certified_rising_crossing():
    gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
        rising_threshold=0.10,
        minimum_rising_slope=0.12,
    )

    assert gate.update(
        30,
        ("apex", -1),
        (8, 1_008, 2_008),
        True,
        rising_value=0.097,
        rising_slope=0.18,
    ) == (False, 1, False)
    # A duplicate control frame can retain the immutable first scan, but an
    # apparent control-side threshold crossing cannot advance scan credit.
    assert gate.update(
        31,
        ("apex", -1),
        (8, 1_008, 2_008),
        True,
        rising_value=0.101,
        rising_slope=0.20,
    ) == (False, 1, False)
    assert gate.update(
        32,
        ("apex", -1),
        (9, 1_009, 2_009),
        True,
        rising_value=0.102,
        rising_slope=0.22,
    ) == (True, 2, False)
    assert gate.active


def test_current_certificate_gate_rejects_non_crossing_or_weak_onset():
    gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
        rising_threshold=0.10,
        minimum_rising_slope=0.12,
    )

    # A chain cannot arm after the onset has already passed.
    assert gate.update(
        40,
        ("late",),
        (1, 1_001, 2_001),
        True,
        rising_value=0.111,
        rising_slope=0.18,
    ) == (False, 0, False)
    # Weak pre-onset evidence is not credit.
    assert gate.update(
        41,
        ("weak",),
        (2, 1_002, 2_002),
        True,
        rising_value=0.097,
        rising_slope=0.119,
    ) == (False, 0, False)
    assert gate.update(
        42,
        ("cross",),
        (3, 1_003, 2_003),
        True,
        rising_value=0.095,
        rising_slope=0.18,
    ) == (False, 1, False)
    # A newer scan still below the threshold rolls, rather than grows, the
    # single armed certificate.
    assert gate.update(
        43,
        ("cross",),
        (4, 1_004, 2_004),
        True,
        rising_value=0.099,
        rising_slope=0.19,
    ) == (False, 1, False)
    # Weak slope on the crossing scan revokes the armed evidence.
    assert gate.update(
        44,
        ("cross",),
        (5, 1_005, 2_005),
        True,
        rising_value=0.101,
        rising_slope=0.119,
    ) == (False, 0, False)
    assert not gate.active
    assert gate.count == 0


@pytest.mark.parametrize(
    "required,threshold,minimum_slope",
    [
        (3, 0.10, 0.12),
        (2, 0.0, 0.12),
        (2, 0.10, -0.01),
        (2, None, 0.12),
    ],
)
def test_current_certificate_gate_rejects_invalid_rising_contract(
    required,
    threshold,
    minimum_slope,
):
    with pytest.raises(ValueError, match="rising-certificate"):
        ConsecutiveCurrentCertificateGate(
            required,
            rising_threshold=threshold,
            minimum_rising_slope=minimum_slope,
        )


def test_current_certificate_gate_default_rejects_adjacent_duplicate():
    gate = ConsecutiveCurrentCertificateGate(2)

    assert gate.update(
        35,
        ("strict", 1),
        (8, 1_008, 2_008),
        True,
    ) == (False, 1, False)
    assert gate.update(
        36,
        ("strict", 1),
        (8, 1_008, 2_008),
        True,
    ) == (False, 0, False)
    assert not gate.active
    assert gate.count == 0


def test_current_certificate_gate_duplicate_revokes_active_credit():
    gate = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
    )

    gate.update(
        35,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    )
    assert gate.update(
        36,
        ("apex", 1),
        (9, 1_009, 2_009),
        True,
    ) == (True, 2, False)
    assert gate.update(
        37,
        ("apex", 1),
        (9, 1_009, 2_009),
        True,
    ) == (False, 0, True)
    assert not gate.active
    assert gate.count == 0


def test_current_certificate_gate_neutral_hold_is_strictly_bounded():
    repeated = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
    )
    repeated.update(
        40,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    )
    repeated.update(
        41,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    )
    assert repeated.update(
        42,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    ) == (False, 0, False)
    assert not repeated.active
    assert repeated.count == 0

    frame_gap = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
    )
    frame_gap.update(
        50,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    )
    assert frame_gap.update(
        52,
        ("apex", 1),
        (9, 1_009, 2_009),
        True,
    ) == (False, 1, False)

    candidate_change = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
    )
    candidate_change.update(
        60,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    )
    assert candidate_change.update(
        61,
        ("apex", 2),
        (9, 1_009, 2_009),
        True,
    ) == (False, 1, False)

    uncertified = ConsecutiveCurrentCertificateGate(
        2,
        max_duplicate_holds=1,
    )
    uncertified.update(
        70,
        ("apex", 1),
        (8, 1_008, 2_008),
        True,
    )
    assert uncertified.update(
        71,
        ("apex", 1),
        (9, 1_009, 2_009),
        False,
    ) == (False, 0, False)
    assert uncertified.count == 0
    assert uncertified.update(
        72,
        ("apex", 1),
        (9, 1_009, 2_009),
        True,
    ) == (False, 0, False)
    assert uncertified.update(
        73,
        ("apex", 1),
        (10, 1_010, 2_010),
        True,
    ) == (False, 1, False)
    assert uncertified.update(
        74,
        ("apex", 1),
        (11, 1_011, 2_011),
        True,
    ) == (True, 2, False)


def test_current_certificate_gate_revokes_on_scan_source_rollback():
    gate = ConsecutiveCurrentCertificateGate(2)

    gate.update(
        10,
        ("zero",),
        (1, 1_000, 2_000),
        True,
    )
    assert gate.update(
        11,
        ("zero",),
        (2, 1_100, 2_100),
        True,
    ) == (True, 2, False)
    assert gate.update(
        12,
        ("zero",),
        (3, 900, 2_200),
        True,
    ) == (False, 0, True)
    assert not gate.active


def test_steering_trend_detects_rising_magnitude_and_stable_sign():
    trend = SteeringTrendWindow(window_frames=5, sign_frames=3)
    result = None
    for index, steering in enumerate((0.04, 0.05, 0.07, 0.09, 0.11)):
        result = trend.update(index * 20_000_000, steering)

    filtered, slope, stable_sign, ready = result
    assert ready
    assert filtered == pytest.approx(0.072)
    assert slope > 0.12
    assert stable_sign == 1


def test_entry_approach_latch_is_bounded_and_negative_evidence_revokes():
    latch = BoundedEntryApproachLatch(2)

    assert latch.update(
        10,
        1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert latch.update(
        11,
        1,
        direct_evidence=False,
    ) == (True, True, 1)
    assert latch.update(
        12,
        1,
        direct_evidence=False,
    ) == (True, True, 2)
    assert latch.update(
        13,
        1,
        direct_evidence=False,
    ) == (False, False, 0)

    assert latch.update(
        14,
        -1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert latch.update(
        15,
        -1,
        direct_evidence=False,
        negative_evidence=True,
    ) == (False, False, 0)
    assert latch.update(
        16,
        -1,
        direct_evidence=False,
    ) == (False, False, 0)

    assert latch.update(
        20,
        1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert latch.update(
        21,
        -1,
        direct_evidence=True,
    ) == (False, False, 0)
    assert latch.update(
        22,
        -1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert latch.update(
        24,
        -1,
        direct_evidence=False,
    ) == (False, False, 0)


@pytest.mark.parametrize("invalid_frame", (math.nan, math.inf, True))
def test_entry_approach_latch_rejects_nonfinite_or_boolean_frames(
    invalid_frame,
):
    latch = BoundedEntryApproachLatch(2)

    assert latch.update(
        10,
        1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert latch.update(
        invalid_frame,
        1,
        direct_evidence=False,
    ) == (False, False, 0)
    assert latch.update(
        11,
        1,
        direct_evidence=False,
    ) == (False, False, 0)


def test_entry_approach_latch_rejects_same_or_decreasing_frames():
    same_frame_latch = BoundedEntryApproachLatch(2)

    assert same_frame_latch.update(
        10,
        1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert same_frame_latch.update(
        10,
        1,
        direct_evidence=False,
    ) == (False, False, 0)

    decreasing_latch = BoundedEntryApproachLatch(2)
    assert decreasing_latch.update(
        10,
        1,
        direct_evidence=True,
    ) == (True, False, 0)
    assert decreasing_latch.update(
        9,
        1,
        direct_evidence=True,
    ) == (False, False, 0)
    assert decreasing_latch.update(
        10,
        1,
        direct_evidence=True,
    ) == (True, False, 0)


def test_entry_state_reports_only_direct_evidence_accepted_by_latch():
    node = _bare_node()
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: (0.079, 0.18, 1, True),
        reset=lambda: None,
    )

    first_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(steering=0.084),
    )
    assert first_state["entry_slope_direct"]
    assert first_state["entry_slope_evidence_source_frame"] == 2

    node._route_frame_sequence = 4
    node._route_gap_snapshot = (4, (30, 150), 120)
    gap_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(steering=0.084),
    )
    assert not gap_state["entry_slope_direct"]
    assert not gap_state["entry_slope_reused"]
    assert gap_state["entry_slope_evidence_source_frame"] == -1


def test_zero_slope_can_reuse_but_any_negative_slope_revokes():
    node = _bare_node()
    samples = iter(
        (
            (0.079, 0.18, 1, True),
            (0.082, 0.0, 1, True),
            (0.083, -5.0e-324, 1, True),
        )
    )
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: next(samples),
        reset=lambda: None,
    )

    node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(steering=0.084),
    )
    node._route_frame_sequence = 3
    node._route_gap_snapshot = (3, (30, 150), 120)
    zero_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(steering=0.084),
    )
    assert zero_state["entry_slope_reused"]
    assert zero_state["entry_slope_evidence_age_frames"] == 1

    node._route_frame_sequence = 4
    node._route_gap_snapshot = (4, (30, 150), 120)
    negative_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(steering=0.084),
    )
    assert not negative_state["entry_slope_direct"]
    assert not negative_state["entry_slope_reused"]
    assert negative_state["entry_slope_evidence_source_frame"] == -1


def test_entry_approach_latch_is_shadow_only_and_cannot_authorize_entry(
    monkeypatch,
):
    node = _bare_node()
    samples = iter(
        (
            (0.079, 0.18, 1, True),
            (0.082, 0.107, 1, True),
            (0.083, 0.043, 1, True),
        )
    )

    class _OffsetTrend:
        def update(self, _stamp_ns, _steering):
            return next(samples)

        def reset(self):
            return None

    node._route_trend = _OffsetTrend()
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(),
    )

    first = _drive(steering=0.084)
    first_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        first,
    )
    assert first_state["entry_slope_direct"]
    assert not first_state["entry_slope_reused"]
    assert not first_state["active"]

    node._route_frame_sequence = 3
    node._route_gap_snapshot = (3, (30, 150), 120)
    second = _drive(steering=0.084)
    second_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        second,
    )
    assert not second_state["entry_slope_direct"]
    assert second_state["entry_slope_reused"]
    assert second_state["entry_slope_evidence_age_frames"] == 1
    assert second_state["entry_slope_evidence_source_frame"] == 2
    assert second_state["reason"] == "entry_not_allowed"
    assert not second_state["active"]

    node._route_frame_sequence = 4
    node._route_gap_snapshot = (4, (30, 150), 120)
    third = _drive(steering=0.084)
    third_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        third,
    )
    assert third_state["entry_slope_reused"]
    assert third_state["entry_slope_evidence_age_frames"] == 2
    assert third_state["entry_slope_evidence_source_frame"] == 2
    assert third_state["reason"] == "entry_not_allowed"
    assert not third_state["active"]
    assert third.drive.steering_angle == pytest.approx(0.084)


def test_straight_stitch_requires_two_current_certificates_and_fixed_gap(
    monkeypatch,
):
    node = _bare_node()
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node.latest_straight_gate = SimpleNamespace(count=3, required=3)
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: (0.010, 0.0, 1, True),
        reset=lambda: None,
    )
    evaluations = []
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )

    def evaluate(*_args, **_kwargs):
        evaluations.append(_kwargs)
        return _phase_evaluation(
            residual=-0.010,
            base_steering=0.010,
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    first = _drive(steering=0.010)
    first_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        first,
    )
    assert first_state["reason"] == (
        "straight_stitch_awaiting_confirmation"
    )
    assert first_state["straight_stitch_context"]
    assert first_state["straight_stitch_candidate_certified"]
    assert first_state["straight_stitch_confirmation_count"] == 1
    assert first_state["straight_stitch_evidence_sequence"] == 1
    assert not first_state["straight_stitch_active"]
    assert first.drive.steering_angle == pytest.approx(0.010)

    node._route_frame_sequence = 3
    node._route_gap_snapshot = (3, (30, 150), 120)
    _set_selected_scan_evidence(node, 2)
    second = _drive(steering=0.010)
    second_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        second,
    )
    assert second_state["reason"] == "straight_stitch_committed"
    assert second_state["straight_stitch_confirmation_count"] == 2
    assert second_state["straight_stitch_active"]
    assert second_state["active"]
    assert second_state["candidate_id"] == 3
    assert second.drive.steering_angle == pytest.approx(0.0)
    assert len(evaluations) == 2
    assert all(
        call["relative_clearance_credit_m"] == 0.0
        for call in evaluations
    )
    node._publish_local_time_gain_state(second_state, 0.0)
    published = node.local_time_gain_state_pub.messages[-1]
    assert len(published.data) == 125
    assert published.data[64:72] == pytest.approx(
        [1.0, 1.0, 2.0, 1.0, 2.0, 30.0, 150.0, 1.0]
    )
    assert published.data[72:78] == pytest.approx(
        [0.0, 1002.0, 0.0, 1992.0, 3.0, 1.0]
    )
    assert published.data[78:120] == pytest.approx(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            -2.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            -1.0,
            0.0,
            0.010,
            0.0,
            -1.0,
            -2.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
        ]
    )
    assert published.data[120] == pytest.approx(-1.0)
    assert published.data[121:125] == pytest.approx(
        [-1.0, -1.0, -1.0, 0.0]
    )

    node._route_frame_sequence = 4
    node._route_gap_snapshot = (4, (100, 150), 120)
    _set_selected_scan_evidence(node, 3)
    released = _drive(steering=0.010)
    released_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        released,
    )
    assert not released_state["straight_stitch_context"]
    assert not released_state["straight_stitch_active"]
    assert released_state["revoked"]
    assert released.drive.steering_angle == pytest.approx(0.010)


def test_primary_current_scan_can_confirm_open_straight_before_stitch(
    monkeypatch,
):
    node = _bare_node()
    node._straight_stitch_open_gate = ConsecutiveEvidenceGate(3)
    node.selected_control_scan_is_latest = False
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: (0.010, 0.0, 1, True),
        reset=lambda: None,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(
            residual=-0.010,
            base_steering=0.010,
        ),
    )

    states = []
    drives = []
    for frame in (2, 3, 4, 5):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        _set_selected_scan_evidence(node, frame - 1)
        node.selected_control_scan_is_latest = False
        drive = _drive(steering=0.010)
        drives.append(drive)
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        )

    assert [state["straight_stitch_open_count"] for state in states] == [
        1,
        2,
        3,
        4,
    ]
    assert all(state["straight_stitch_open_current"] for state in states)
    assert not states[0]["straight_stitch_context"]
    assert not states[1]["straight_stitch_context"]
    assert states[2]["reason"] == "straight_stitch_awaiting_confirmation"
    assert states[2]["straight_stitch_confirmation_count"] == 1
    assert states[3]["reason"] == "straight_stitch_committed"
    assert states[3]["straight_stitch_active"]
    assert states[3]["straight_stitch_confirmation_count"] == 2
    assert not states[3]["straight_stitch_selected_latest"]
    assert drives[3].drive.steering_angle == pytest.approx(0.0)

    node._route_frame_sequence = 6
    node._route_gap_snapshot = (6, (30, 150), 120)
    _set_selected_scan_evidence(node, 5)
    node.selected_control_scan_is_latest = False
    closed_scan = _scan()
    closed_scan.ranges = [1.0] * 181
    released = _drive(steering=0.010)
    released_state = node._select_local_route(
        closed_scan,
        np.full(181, 1.0),
        released,
    )
    assert not released_state["straight_stitch_open_current"]
    assert released_state["straight_stitch_open_count"] == 0
    assert not released_state["straight_stitch_context"]
    assert released_state["revoked"]
    assert released.drive.steering_angle == pytest.approx(0.010)


def test_straight_stitch_current_negative_revokes_without_reuse(monkeypatch):
    node = _bare_node()
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node.latest_straight_gate = SimpleNamespace(count=3, required=3)
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: (0.010, 0.0, 1, True),
        reset=lambda: None,
    )
    verdicts = iter((True, True, False))
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(
            admissible=next(verdicts),
            residual=-0.010,
            base_steering=0.010,
        ),
    )

    for frame in (2, 3):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        _set_selected_scan_evidence(node, frame - 1)
        drive = _drive(steering=0.010)
        state = node._select_local_route(
            _scan(),
            np.full(181, 8.0),
            drive,
        )
    assert state["straight_stitch_active"]
    assert drive.drive.steering_angle == pytest.approx(0.0)
    revoked_before = node.local_time_gain_revoked_count

    node._route_frame_sequence = 4
    node._route_gap_snapshot = (4, (30, 150), 120)
    _set_selected_scan_evidence(node, 3)
    rejected = _drive(steering=0.010)
    rejected_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        rejected,
    )
    assert rejected_state["reason"] == "straight_stitch_rejected"
    assert rejected_state["revoked"]
    assert not rejected_state["straight_stitch_active"]
    assert rejected.drive.steering_angle == pytest.approx(0.010)
    assert node.local_time_gain_revoked_count == revoked_before + 1


def test_straight_stitch_binds_exact_gap_boundaries(monkeypatch):
    node = _bare_node()
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node.latest_straight_gate = SimpleNamespace(count=3, required=3)
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: (0.010, 0.0, 1, True),
        reset=lambda: None,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(
            residual=-0.010,
            base_steering=0.010,
        ),
    )

    for frame in (2, 3):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        _set_selected_scan_evidence(node, frame - 1)
        drive = _drive(steering=0.010)
        state = node._select_local_route(
            _scan(),
            np.full(181, 8.0),
            drive,
        )
    assert state["straight_stitch_active"]

    node._route_frame_sequence = 4
    node._route_gap_snapshot = (4, (31, 149), 120)
    _set_selected_scan_evidence(node, 3)
    changed = _drive(steering=0.010)
    changed_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        changed,
    )

    assert changed_state["reason"] == (
        "straight_stitch_awaiting_confirmation"
    )
    assert changed_state["straight_stitch_confirmation_count"] == 1
    assert not changed_state["straight_stitch_active"]
    assert changed_state["revoked"]
    assert changed.drive.steering_angle == pytest.approx(0.010)


@pytest.mark.parametrize(
    (
        "receipt_age_s",
        "perf_samples",
        "expected_reason",
        "minimum_compute_ms",
    ),
    (
        (
            0.001,
            (10.0, 10.004, 10.006),
            "compute_deadline",
            6.0,
        ),
        (
            0.049,
            (20.0, 20.001, 20.003),
            "scan_stale_at_handoff",
            3.0,
        ),
    ),
)
def test_straight_stitch_deadline_and_handoff_age_cover_full_chain(
    monkeypatch,
    receipt_age_s,
    perf_samples,
    expected_reason,
    minimum_compute_ms,
):
    node = _bare_node()
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node.latest_straight_gate = SimpleNamespace(count=3, required=3)
    node._route_trend = SimpleNamespace(
        update=lambda _stamp, _steering: (0.010, 0.0, 1, True),
        reset=lambda: None,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        lambda **kwargs: SimpleNamespace(
            receipt_age_s=float(receipt_age_s),
            source_stamp_ns=int(kwargs["source_stamp_ns"]),
            receipt_stamp_ns=int(kwargs["receipt_stamp_ns"]),
        ),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(
            residual=-0.010,
            base_steering=0.010,
        ),
    )
    samples = iter(perf_samples)
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "time.perf_counter",
        lambda: next(samples),
    )

    drive = _drive(steering=0.010)
    state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        drive,
    )

    assert state["reason"] == expected_reason
    assert state["compute_time_ms"] >= minimum_compute_ms - 1.0e-6
    assert not state["straight_stitch_candidate_certified"]
    assert state["straight_stitch_confirmation_count"] == 0
    assert not state["straight_stitch_active"]
    assert drive.drive.steering_angle == pytest.approx(0.010)
    if expected_reason == "scan_stale_at_handoff":
        assert state["scan_age_s"] > 0.05


@pytest.mark.parametrize(
    ("markers", "selected", "expected_side"),
    (
        ((20,), 10, -1),
        ((140,), 160, 1),
        ((20, 80), 50, -1),
        ((80, 110), 90, 0),
        ((110, 170), 140, 1),
    ),
)
def test_gap_identity_covers_single_and_closed_runs(
    markers,
    selected,
    expected_side,
):
    gap = LocalTimeGainMaplessRhNode._gap_identity(
        (7, markers, selected)
    )

    assert gap is not None
    assert gap[0] == 7
    assert gap[1][0] == expected_side
    assert math.isfinite(gap[2])


def test_selector_applies_only_after_confirmation(monkeypatch):
    node = _bare_node()
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(),
    )

    first = _drive()
    first_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        first,
    )
    assert first.drive.steering_angle == pytest.approx(0.18)
    assert first_state["reason"] == "awaiting_turn_confirmation"
    assert not first_state["active"]

    node._route_frame_sequence = 3
    node._route_gap_snapshot = (3, (30, 150), 120)
    second = _drive()
    second_state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        second,
    )
    assert second.drive.steering_angle == pytest.approx(0.1625)
    assert second_state["reason"] == "phase_committed"
    assert second_state["active"]


def test_rising_high_curvature_forces_entry_residual_to_return_at_apex(
    monkeypatch,
):
    node = _bare_node()
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )

    class _RisingHighCurvatureTrend:
        def update(self, _stamp_ns, _steering):
            return 0.145, 0.20, 1, True

        def reset(self):
            return None

    node._route_trend = _RisingHighCurvatureTrend()
    evaluations = []

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        evaluations.append(dict(kwargs))
        return _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    drives = []
    for frame in range(2, 8):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        drive = _drive()
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        )
        drives.append(drive)

    last_entry = states[2]
    apex_entry_polarity = states[3]
    apex_base_polarity = states[4]
    apex_inward_polarity = states[5]
    assert last_entry["phase"] == "entry"
    assert last_entry["applied_residual"] == pytest.approx(-0.035)
    assert last_entry["clearance_credit"] == pytest.approx(0.035)
    assert last_entry["clearance_credit_confirmation_count"] == 2
    assert last_entry["clearance_credit_valid"]
    assert last_entry["clearance_credit_source_frame"] == 3
    assert apex_entry_polarity["phase"] == "apex"
    assert apex_entry_polarity["phase_reason"] == "entry_to_apex"
    assert apex_entry_polarity["target_residual"] == pytest.approx(0.0175)
    assert apex_entry_polarity["applied_residual"] == pytest.approx(-0.0175)
    assert apex_base_polarity["applied_residual"] == pytest.approx(0.0)
    assert apex_inward_polarity["applied_residual"] == pytest.approx(0.0175)
    assert drives[-1].drive.steering_angle == pytest.approx(0.1975)
    assert [item["benefit_mode"] for item in evaluations] == [
        "entry",
        "entry",
        "entry",
        "base",
        "apex",
    ]
    assert [
        item["relative_clearance_credit_m"] for item in evaluations
    ] == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.035])


def test_apex_preview_requires_two_current_scans_before_early_handoff(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        # Frames 5 and 6 are the two preview scans: they straddle the
        # existing 0.10 rad exit threshold while continuing to rise.
        (0.09, 0.09, 0.09, 0.097, 0.102),
    )
    evaluations = []

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        evaluations.append((residual, dict(kwargs)))
        return _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    drives = []
    for frame in range(2, 7):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        drive = _drive()
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        )
        drives.append(drive)

    first_preview = states[-2]
    authorized = states[-1]
    assert first_preview["phase"] == "entry"
    assert first_preview["apex_preview_context"]
    assert first_preview["apex_preview_current_certified"]
    assert first_preview["apex_preview_confirmation_count"] == 1
    assert not first_preview["apex_preview_authorized"]
    assert authorized["phase"] == "apex"
    assert authorized["phase_reason"] == "entry_to_apex"
    assert authorized["apex_preview_context"]
    assert authorized["apex_preview_current_certified"]
    assert authorized["apex_preview_confirmation_count"] == 2
    assert authorized["apex_preview_triggered"]
    assert authorized["apex_preview_commit_pending"]
    assert not authorized["apex_preview_authorized"]
    assert authorized["candidate_certified"]
    assert authorized["active"]
    assert authorized["applied_residual"] == pytest.approx(-0.0175)
    assert drives[-1].drive.steering_angle == pytest.approx(0.1625)
    assert node.local_time_gain_apex_preview_count == 0

    node._finalize_apex_preview_handoff(authorized, 0.1625)
    assert authorized["apex_preview_authorized"]
    assert not authorized["apex_preview_commit_pending"]
    assert node.local_time_gain_apex_preview_count == 1
    assert [item[0] for item in evaluations[-4:]] == pytest.approx(
        [0.012, -0.035, 0.012, -0.0175]
    )
    assert evaluations[-2][1]["benefit_mode"] == "apex"
    assert evaluations[-1][1]["benefit_mode"] == "entry"

    node._publish_local_time_gain_state(authorized, 0.1625)
    published = node.local_time_gain_state_pub.messages[-1]
    assert len(published.data) == 125
    assert published.data[78:120] == pytest.approx(
        [
            1.0,       # preview context
            1.0,       # current rollout certificate
            2.0,       # two distinct current scans
            1.0,       # exact transition candidate also survived
            1.0,       # preview candidate evaluated
            0.012,     # bounded preview-bridge residual
            604.0,     # coarse parent-gap identity
            3.0,       # includes the bounded pre-arm evidence scan
            -1.0,      # outside coarse gap side
            6.0,       # coarse gap centre bin
            4.0,       # coarse gap width bin
            0.0,
            1006.0,    # source timestamp in split milliseconds
            0.0,
            1996.0,    # receipt timestamp in split milliseconds
            1.0,       # selected latest-only scan
            1.0,       # fixed clearance gate
            1.0,       # relative clearance gate
            1.0,       # APEX benefit gate
            1.0,       # onset evidence remains armed
            1.0,       # onset crossing latched
            5.0,       # latest below-threshold proof frame
            6.0,       # crossing frame
            6.0,       # latch frame
            0.0,       # latch age on the authorization frame
            6.0,       # onset gap centre bin
            1.0,       # confined-turn gate
            0.192,     # absolute preview rollout command
            0.0,       # onset epoch not missed
            4.0,       # latched gap width bin
            -1.0,      # current outside gap side
            5.0,       # arm-to-cross secant slope
            5.0,       # arm evidence sequence
            0.0,
            1005.0,    # arm source timestamp
            0.0,
            1995.0,    # arm receipt timestamp
            6.0,       # crossing evidence sequence
            0.0,
            1006.0,    # crossing source timestamp
            0.0,
            1996.0,    # crossing receipt timestamp
        ]
    )
    assert published.data[120] >= 0.0
    assert published.data[120] <= 50.0
    assert published.data[121:125] == pytest.approx(
        [0.20, 0.24, 0.20, 0.0]
    )


@pytest.mark.parametrize(
    (
        "preview_base_clearances",
        "expected_counts",
        "expected_continuation_flags",
        "expected_trigger",
    ),
    [
        ((0.33, 0.31, 0.33), (1, 2), (False, True), True),
        ((0.33, 0.33, 0.33), (0, 0), (False, False), False),
    ],
)
def test_apex_preview_continuation_band_cannot_seed_certificate(
    monkeypatch,
    preview_base_clearances,
    expected_counts,
    expected_continuation_flags,
    expected_trigger,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.102),
    )
    remaining_preview_clearances = iter(preview_base_clearances)

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        preview_call = bool(
            kwargs["benefit_mode"] == "apex"
            and residual == pytest.approx(0.012)
        )
        return _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
            clearance_debit=(
                next(remaining_preview_clearances)
                if preview_call
                else None
            ),
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    for frame in range(2, 7):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(),
            )
        )

    prearm_preview = states[-3]
    first_preview, second_preview = states[-2:]
    assert prearm_preview["apex_preview_context"]
    assert prearm_preview["apex_preview_confirmation_count"] == 0
    assert not prearm_preview["apex_preview_continuation_confined"]
    assert prearm_preview["apex_preview_base_clearance"] == pytest.approx(
        preview_base_clearances[0]
    )
    assert (
        first_preview["apex_preview_confirmation_count"],
        second_preview["apex_preview_confirmation_count"],
    ) == expected_counts
    assert (
        first_preview["apex_preview_continuation_confined"],
        second_preview["apex_preview_continuation_confined"],
    ) == expected_continuation_flags
    assert second_preview["apex_preview_triggered"] is expected_trigger
    assert first_preview["apex_preview_base_clearance"] == pytest.approx(
        preview_base_clearances[1]
    )
    assert second_preview["apex_preview_base_clearance"] == pytest.approx(
        preview_base_clearances[2]
    )


def test_apex_preview_candidate_change_cannot_launder_continuation_certificate(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.099, 0.102, 0.104),
    )
    remaining_preview_clearances = iter(
        (0.31, 0.33, 0.33, 0.31, 0.31)
    )

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        preview_call = bool(
            kwargs["benefit_mode"] == "apex"
            and residual == pytest.approx(0.012)
        )
        return _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
            clearance_debit=(
                next(remaining_preview_clearances)
                if preview_call
                else None
            ),
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    for frame in range(2, 9):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        if frame != 6:
            _set_latest_preview_evidence(node, frame)
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(steering=0.18 if frame <= 4 else 0.22),
            )
        )

    strict_seed = states[2]
    discontinuous_continuation = states[3]
    duplicate_continuation = states[4]
    first_fresh_strict = states[5]
    second_fresh_strict = states[6]
    assert strict_seed["apex_preview_confirmation_count"] == 1
    assert strict_seed["apex_preview_current_certified"]
    assert discontinuous_continuation[
        "apex_preview_continuation_confined"
    ]
    assert not discontinuous_continuation[
        "apex_preview_current_certified"
    ]
    assert (
        discontinuous_continuation[
            "apex_preview_confirmation_count"
        ]
        == 0
    )
    assert not duplicate_continuation["apex_preview_current_certified"]
    assert duplicate_continuation["apex_preview_confirmation_count"] == 0
    assert first_fresh_strict["apex_preview_current_certified"]
    assert first_fresh_strict["apex_preview_confirmation_count"] == 1
    assert not first_fresh_strict["apex_preview_triggered"]
    assert second_fresh_strict["apex_preview_current_certified"]
    assert second_fresh_strict["apex_preview_confirmation_count"] == 2
    assert second_fresh_strict["apex_preview_triggered"]


def test_apex_preview_run23_pattern_latches_early_then_waits_for_fresh_pair(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_trend = _ApexOnsetTrend(
        (
            0.090000,
            0.090000,
            0.098606,
            0.103011,
            0.105363,
            0.107972,
            0.112216,
            0.116356,
            0.120540,
            0.126447,
            0.133881,
            0.139490,
        ),
        (
            0.200000,
            0.200000,
            0.166140,
            0.106525,
            0.107477,
            0.158367,
            0.217866,
            0.231000,
            0.249636,
            0.244944,
            0.361418,
            0.399055,
        ),
    )
    preview_evaluations = 0

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        nonlocal preview_evaluations
        admissible = True
        if residual > 0.0:
            preview_evaluations += 1
            admissible = preview_evaluations > 1
        return _phase_evaluation(
            admissible=admissible,
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    for frame in range(2, 13):
        side = 0 if frame <= 4 else -1
        width = 3 if frame == 11 else 4
        _set_positive_turn_gap(node, frame, side, width)
        _set_selected_scan_evidence(node, frame)
        if frame >= 9 and frame != 11:
            _set_latest_preview_evidence(node, frame)
        node._route_frame_sequence = frame
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(),
            )
        )

    crossing = states[3]
    before_minimum_hold = states[5]
    rejected_first_rollout = states[7]
    first_certificate = states[8]
    duplicate_hold = states[9]
    authorized = states[10]
    assert states[1]["phase"] == "entry"
    assert not states[1]["apex_onset_armed"]
    assert states[2]["apex_onset_source_frame"] == 4
    assert crossing["phase"] == "entry"
    assert crossing["phase_frame_count"] == 3
    assert crossing["apex_onset_latched"]
    assert crossing["apex_onset_source_frame"] == 4
    assert crossing["apex_onset_crossing_frame"] == 5
    assert not crossing["apex_preview_context"]
    assert before_minimum_hold["phase_frame_count"] == 5
    assert not before_minimum_hold["apex_preview_context"]
    assert rejected_first_rollout["phase_frame_count"] == 7
    assert rejected_first_rollout["apex_preview_context"]
    assert not rejected_first_rollout["apex_preview_current_certified"]
    assert first_certificate["apex_preview_confirmation_count"] == 1
    assert duplicate_hold["apex_preview_gap_width"] == 3
    assert duplicate_hold["apex_preview_confirmation_count"] == 1
    assert authorized["phase"] == "apex"
    assert authorized["apex_preview_triggered"]
    assert authorized["apex_preview_confirmation_count"] == 2
    assert authorized["apex_onset_latched"]
    assert authorized["apex_onset_age_frames"] == 7


@pytest.mark.parametrize(
    "cross_side,cross_magnitude",
    ((0, 0.102), (-1, 0.110)),
)
def test_apex_preview_missed_crossing_cannot_rearm_later(
    monkeypatch,
    cross_side,
    cross_magnitude,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.090, 0.090, 0.097, cross_magnitude, 0.112, 0.120),
        (0.20, 0.20, 0.18, 0.09, 0.20, 0.20),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    states = []
    for frame in range(2, 8):
        side = cross_side if frame == 5 else (-1 if frame > 5 else 0)
        _set_positive_turn_gap(node, frame, side)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        node._route_frame_sequence = frame
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(),
            )
        )

    assert node._apex_onset_latch.missed
    assert not any(state["apex_onset_latched"] for state in states)
    assert not any(state["apex_preview_triggered"] for state in states)


def test_apex_preview_rejects_late_chain_and_preserves_trend_fallback(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.111, 0.119, 0.145),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    states = []
    for frame in range(2, 8):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(),
            )
        )

    late = states[-2]
    fallback = states[-1]
    assert late["phase"] == "entry"
    assert not late["apex_preview_context"]
    assert not late["apex_preview_current_certified"]
    assert late["apex_preview_confirmation_count"] == 0
    assert not late["apex_preview_triggered"]
    assert node._apex_onset_latch.missed
    assert fallback["phase"] == "apex"
    assert fallback["phase_reason"] == "entry_to_apex"
    assert not fallback["apex_preview_context"]
    assert not fallback["apex_preview_authorized"]


def test_apex_preview_revokes_unreachable_last_window_certificate(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node.local_time_gain_apex_preview_max_entry_phase_frame = 3
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.090, 0.090, 0.097, 0.102, 0.108),
        (0.20, 0.20, 0.18, 0.18, 0.18),
    )

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        return _phase_evaluation(
            admissible=True,
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    for frame in range(2, 7):
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        if frame == 5:
            _set_latest_preview_evidence(node, frame)
        node._route_frame_sequence = frame
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(),
            )
        )

    expired = states[-1]
    assert expired["phase"] == "entry"
    assert expired["phase_frame_count"] == 4
    assert expired["apex_preview_context"]
    assert expired["apex_preview_current_certified"]
    assert expired["apex_preview_confirmation_count"] == 0
    assert not expired["apex_preview_triggered"]
    assert expired["apex_onset_missed"]
    assert node._apex_preview_gate.count == 0


def test_apex_preview_accepts_crossing_and_certificate_slope_boundaries(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.102),
        (0.20, 0.20, 0.20, 0.18, 0.10),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    states = []
    for frame in range(2, 7):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                _drive(),
            )
        )

    assert states[-2]["apex_preview_confirmation_count"] == 1
    assert states[-1]["phase"] == "apex"
    assert states[-1]["apex_preview_current_certified"]
    assert states[-1]["apex_preview_confirmation_count"] == 2
    assert states[-1]["apex_preview_triggered"]
    assert node._apex_preview_gate.active
    assert node._apex_onset_latch.active


def test_apex_preview_can_bridge_one_control_frame_between_scans(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.099, 0.102),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    states = []
    drive = None
    for frame in range(2, 8):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        if frame <= 5 or frame == 7:
            _set_latest_preview_evidence(node, frame)
        # Frame 6 intentionally reuses frame 5's immutable latest-only
        # evidence, matching a 25 Hz shield channel under 50 Hz control.
        drive = _drive()
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        )

    pre_cross_certificate = states[-4]
    first_certificate = states[-3]
    neutral_hold = states[-2]
    triggered = states[-1]
    assert pre_cross_certificate["phase"] == "entry"
    assert pre_cross_certificate["apex_preview_evidence_sequence"] == 1
    assert pre_cross_certificate["apex_preview_confirmation_count"] == 1
    assert not pre_cross_certificate["apex_preview_triggered"]
    assert first_certificate["phase"] == "entry"
    assert first_certificate["apex_preview_evidence_sequence"] == 2
    assert first_certificate["apex_preview_confirmation_count"] == 1
    assert not first_certificate["apex_preview_triggered"]
    assert neutral_hold["phase"] == "entry"
    assert neutral_hold["apex_preview_evidence_sequence"] == 2
    assert neutral_hold["apex_preview_current_certified"]
    assert neutral_hold["apex_preview_confirmation_count"] == 1
    assert not neutral_hold["apex_preview_triggered"]
    assert triggered["apex_preview_evidence_sequence"] == 3
    assert triggered["apex_preview_confirmation_count"] == 2
    assert triggered["apex_preview_triggered"]
    assert triggered["apex_preview_commit_pending"]
    assert triggered["phase"] == "apex"
    assert triggered["candidate_certified"]
    assert triggered["active"]
    assert drive.drive.steering_angle == pytest.approx(0.1625)

    node._finalize_apex_preview_handoff(triggered, 0.1625)
    assert triggered["apex_preview_authorized"]
    assert node.local_time_gain_apex_preview_count == 1


def test_apex_preview_exact_candidate_failure_resets_whole_route(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.102),
    )
    preview_certificates = 0

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        nonlocal preview_certificates
        if residual > 0.0:
            preview_certificates += 1
            admissible = True
        else:
            # The second fixed-target preview is positive.  Its exact slew
            # candidate is negative and deliberately fails immediately after
            # the preview gate would otherwise authorize ENTRY -> APEX.
            admissible = preview_certificates < 2
        return _phase_evaluation(
            admissible=admissible,
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    drive = None
    for frame in range(2, 7):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        drive = _drive()
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        )

    failed_transition = states[-2]
    next_frame = states[-1]
    assert preview_certificates == 2
    assert failed_transition["apex_preview_context"]
    assert failed_transition["apex_preview_current_certified"]
    assert not failed_transition["apex_preview_authorized"]
    assert not failed_transition["candidate_certified"]
    assert not failed_transition["active"]
    assert failed_transition["phase"] == "entry"
    assert failed_transition["reason"] == "phase_candidate_uncertified"
    assert failed_transition["revoked"]
    assert next_frame["phase"] == "entry"
    assert not next_frame["apex_preview_context"]
    assert not next_frame["apex_preview_current_certified"]
    assert not next_frame["candidate_certified"]
    assert not next_frame["active"]
    assert node._route_commitment.phase == "entry"
    assert not node._apex_preview_gate.active
    assert node._apex_preview_gate.count == 0
    assert not node._apex_onset_latch.active
    assert node.local_time_gain_apex_preview_count == 0
    assert drive.drive.steering_angle == pytest.approx(0.18)


def test_apex_preview_finalization_rechecks_certificate_age(
    monkeypatch,
):
    node = _bare_node()
    clock = _Clock(2_000_000_000)
    node.get_clock = lambda: clock
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.102),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    state = None
    drive = None
    for frame in range(2, 7):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        drive = _drive()
        state = node._select_local_route(
            _scan(),
            np.full(181, 8.0),
            drive,
        )

    assert state["apex_preview_commit_pending"]
    assert state["phase"] == "apex"
    assert state["candidate_certified"]
    assert state["active"]
    assert state["scan_age_s"] < 0.05
    expected_steering = float(drive.drive.steering_angle)
    clock.nanoseconds = (
        int(state["apex_preview_receipt_stamp_ns"])
        + 51_000_000
    )

    node._finalize_apex_preview_handoff(state, expected_steering)

    assert not state["apex_preview_authorized"]
    assert not state["apex_preview_commit_pending"]
    assert node.local_time_gain_apex_preview_count == 0
    assert state["revoked"]
    assert not state["active"]
    assert state["phase"] == "idle"
    assert state["residual_rad"] == 0.0
    assert state["applied_residual"] == 0.0
    assert node._route_commitment.phase == "idle"
    assert not node._apex_preview_gate.active
    assert node._apex_preview_gate.count == 0


def test_missing_apex_preview_evidence_preserves_exact_entry_candidate(
    monkeypatch,
):
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    def run(preview_enabled):
        node = _bare_node()
        node.local_time_gain_phase_apex_preview_enabled = preview_enabled
        node._route_commitment = CornerRouteCommitment(
            CornerRouteCommitmentConfig(
                entry_threshold_rad=0.08,
                apex_threshold_rad=0.14,
                minimum_entry_frames=2,
            )
        )
        node._route_trend = _ApexOnsetTrend(
            (0.09, 0.09, 0.09, 0.097),
        )
        node.latest_evidence_snapshot = None
        state = None
        drive = None
        for frame in range(2, 6):
            node._route_frame_sequence = frame
            _set_outside_gap(node, frame)
            _set_selected_scan_evidence(node, frame)
            drive = _drive()
            state = node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        return node, state, drive

    disabled_node, disabled_state, disabled_drive = run(False)
    preview_node, preview_state, preview_drive = run(True)

    assert preview_state["apex_preview_context"]
    assert not preview_state["apex_preview_evaluated"]
    assert not preview_state["apex_preview_current_certified"]
    assert preview_state["apex_preview_confirmation_count"] == 0
    assert not preview_state["apex_preview_authorized"]
    assert not preview_state["apex_preview_triggered"]
    assert not preview_state["apex_preview_commit_pending"]
    assert preview_state["phase"] == disabled_state["phase"] == "entry"
    assert preview_state["candidate_certified"] is True
    assert disabled_state["candidate_certified"] is True
    assert preview_state["active"] is True
    assert disabled_state["active"] is True
    assert preview_state["reason"] == disabled_state["reason"]
    assert preview_state["candidate_residual"] == pytest.approx(
        disabled_state["candidate_residual"]
    )
    assert preview_state["applied_residual"] == pytest.approx(
        disabled_state["applied_residual"]
    )
    assert preview_drive.drive.steering_angle == pytest.approx(
        disabled_drive.drive.steering_angle
    )
    assert preview_drive.drive.steering_angle == pytest.approx(0.145)
    assert preview_node._route_commitment.phase == "entry"
    assert disabled_node._route_commitment.phase == "entry"


@pytest.mark.parametrize(
    "second_certificate_mutation",
    ("same_scan", "candidate_change"),
)
def test_apex_preview_rejects_reused_scan_or_changed_candidate(
    monkeypatch,
    second_certificate_mutation,
):
    node = _bare_node()
    node.local_time_gain_phase_apex_preview_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )
    node._route_trend = _ApexOnsetTrend(
        (0.09, 0.09, 0.09, 0.097, 0.102),
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda _scan_evidence, base, residual, _speed, **kwargs:
        _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        ),
    )

    first_preview = None
    for frame in range(2, 6):
        node._route_frame_sequence = frame
        _set_outside_gap(node, frame)
        _set_selected_scan_evidence(node, frame)
        _set_latest_preview_evidence(node, frame)
        first_preview = node._select_local_route(
            _scan(),
            np.full(181, 8.0),
            _drive(),
        )
    assert first_preview["apex_preview_confirmation_count"] == 1

    node._route_frame_sequence = 6
    if second_certificate_mutation == "same_scan":
        _set_outside_gap(node, 6)
        # Deliberately retain frame 5's evidence identity.
    else:
        node._route_gap_snapshot = (6, (42, 150), 120)
        _set_selected_scan_evidence(node, 6)
        _set_latest_preview_evidence(node, 6)
    state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert state["phase"] == "entry"
    assert not state["apex_preview_authorized"]
    assert state["apex_preview_confirmation_count"] <= 1
    assert not node._apex_preview_gate.active
    assert node.local_time_gain_apex_preview_count == 0


def test_exit_residual_is_current_scan_certified_and_speed_coupled(
    monkeypatch,
):
    node = _bare_node()
    node.local_time_gain_apex_speed_decoupling_enabled = True
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
            exit_residual_target_rad=0.0175,
        )
    )

    class _EntryApexExitTrend:
        def __init__(self):
            self.calls = 0

        def update(self, _stamp_ns, _steering):
            self.calls += 1
            if self.calls <= 3:
                return 0.145, 0.20, 1, True
            return 0.11, -0.20, 1, True

        def reset(self):
            return None

    node._route_trend = _EntryApexExitTrend()
    evaluations = []

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        evaluations.append((residual, dict(kwargs)))
        return _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    states = []
    drives = []
    for frame in range(2, 10):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        drive = _drive()
        states.append(
            node._select_local_route(
                _scan(),
                np.full(181, 8.0),
                drive,
            )
        )
        drives.append(drive)

    exit_transition = states[-2]
    exit_open = states[-1]
    assert exit_transition["phase"] == "exit"
    assert exit_transition["target_residual"] == pytest.approx(-0.0175)
    assert exit_transition["candidate_residual"] == pytest.approx(0.0)
    assert exit_transition["benefit_mode"] == "base"
    assert exit_transition["candidate_certified"]
    assert exit_open["phase"] == "exit"
    assert exit_open["target_residual"] == pytest.approx(-0.0175)
    assert exit_open["candidate_residual"] == pytest.approx(-0.0175)
    assert exit_open["benefit_mode"] == "entry"
    assert exit_open["candidate_certified"]
    assert exit_open["active"]
    assert drives[-1].drive.steering_angle == pytest.approx(0.1625)
    assert evaluations[-1][0] == pytest.approx(-0.0175)
    assert evaluations[-1][1]["benefit_mode"] == "entry"
    assert evaluations[-1][1]["relative_clearance_credit_m"] == 0.0


@pytest.mark.parametrize(
    (
        "ratio",
        "debit",
        "filtered_magnitude",
        "expected_pass",
    ),
    (
        (0.94, 0.018, 0.14 * 0.90, True),
        (np.nextafter(0.94, 0.0), 0.018, 0.14 * 0.90, False),
        (
            0.94,
            np.nextafter(0.018, math.inf),
            0.14 * 0.90,
            False,
        ),
        (
            0.94,
            0.018,
            np.nextafter(0.14 * 0.90, 0.0),
            False,
        ),
    ),
)
def test_apex_continuation_uses_strict_current_scan_efficiency_gate(
    monkeypatch,
    ratio,
    debit,
    filtered_magnitude,
    expected_pass,
):
    node = _bare_node()
    node._route_commitment = CornerRouteCommitment(
        CornerRouteCommitmentConfig(
            entry_threshold_rad=0.08,
            apex_threshold_rad=0.14,
            minimum_entry_frames=2,
        )
    )

    class _ApexTrend:
        def update(self, _stamp_ns, _steering):
            magnitude = (
                filtered_magnitude if evaluation_count >= 6 else 0.145
            )
            return magnitude, 0.20, 1, True

        def reset(self):
            return None

    node._route_trend = _ApexTrend()
    evaluation_count = 0

    def evaluate(_scan_evidence, base, residual, _speed, **kwargs):
        nonlocal evaluation_count
        evaluation_count += 1
        continuation = evaluation_count >= 7
        return _phase_evaluation(
            residual=residual,
            base_steering=base,
            benefit_mode=kwargs["benefit_mode"],
            relative_clearance_credit=kwargs[
                "relative_clearance_credit_m"
            ],
            inward_progress_ratio=ratio if continuation else 2.5,
            clearance_debit=debit if continuation else None,
        )

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        evaluate,
    )

    state = None
    drive = None
    for frame in range(2, 10):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        drive = _drive()
        state = node._select_local_route(
            _scan(),
            np.full(181, 8.0),
            drive,
        )

    assert evaluation_count == 7
    assert state["apex_continuation_required"]
    assert state["apex_continuation_passed"] is expected_pass
    assert state["apex_turn_persistence_passed"] == bool(
        filtered_magnitude >= 0.14 * 0.90
    )
    assert state["inward_progress_ratio"] == pytest.approx(ratio)
    assert state["clearance_debit"] == pytest.approx(debit)
    if expected_pass:
        assert state["phase"] == "apex"
        assert state["candidate_certified"]
        assert state["active"]
        assert drive.drive.steering_angle == pytest.approx(0.1975)
    else:
        assert state["phase"] == "exit"
        assert not state["candidate_certified"]
        assert not state["active"]
        assert state["reason"] == "apex_continuation_rejected"
        assert state["phase_reason"] == "apex_continuation_rejected"
        assert drive.drive.steering_angle == pytest.approx(0.18)


def test_same_turn_reentry_stays_blocked_until_confirmed_release(
    monkeypatch,
):
    node = _bare_node()
    node._reentry_lockout.engage(1)
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(),
    )

    locked_drive = _drive()
    locked = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        locked_drive,
    )
    assert locked["reason"] == "same_turn_reentry_locked"
    assert locked["reentry_locked"]
    assert locked["reentry_locked_sign"] == 1
    assert not locked["evaluated"]
    assert locked_drive.drive.steering_angle == pytest.approx(0.18)

    for frame in (3, 4, 5):
        node._route_frame_sequence = frame
        node._route_gap_snapshot = (frame, (30, 150), 120)
        released = node._select_local_route(
            _scan(),
            np.full(181, 8.0),
            _drive(steering=0.04),
        )

    assert not released["reentry_locked"]
    assert node._reentry_lockout.blocked_turn_sign == 0

    node._route_frame_sequence = 6
    node._route_gap_snapshot = (6, (30, 150), 120)
    reconfirming = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )
    node._route_frame_sequence = 7
    node._route_gap_snapshot = (7, (30, 150), 120)
    rearmed = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert reconfirming["reason"] == "awaiting_turn_confirmation"
    assert rearmed["reason"] == "phase_committed"
    assert rearmed["active"]


def test_parent_recovery_engages_lock_before_phase_reset(monkeypatch):
    node = _bare_node()
    state = node._base_state(0.18, 2.0, "phase_committed", True)
    state["turn_sign"] = 1
    state["clearance_credit"] = 0.025
    state["clearance_credit_confirmation_count"] = 2
    state["clearance_credit_valid"] = True
    state["clearance_credit_source_frame"] = 11
    node._select_local_route = lambda *_args: state

    def parent(self, _data, _ranges, drive):
        self.last_adaptive_stamp_ns += 1
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(active=True)
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )

    node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert node._reentry_lockout.blocked
    assert node._reentry_lockout.blocked_turn_sign == 1
    assert node._route_commitment.phase == "idle"
    assert state["reason"] == "parent_recovery"
    assert state["reentry_locked"]
    assert state["clearance_credit"] == 0.0
    assert state["clearance_credit_confirmation_count"] == 0
    assert not state["clearance_credit_valid"]
    assert state["clearance_credit_source_frame"] == -1


def test_obstacle_and_deadline_revoke_without_reusing_old_credit(monkeypatch):
    node = _bare_node()
    node.local_time_gain_gate.active_identity = ((1, 2, 3), 2)
    node.Follow = True

    state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )
    assert state["reason"] == "obstacle_mode"
    assert state["revoked"]
    assert node.local_time_gain_gate.active_identity is None

    node.Follow = False
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(compute_ms=5.01),
    )
    perf_sample = [20.0]

    def next_perf_sample():
        result = perf_sample[0]
        perf_sample[0] += 0.006
        return result

    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "time.perf_counter",
        next_perf_sample,
    )
    node._route_commitment.observe(
        2,
        0.18,
        entry_allowed=True,
    )
    node._route_frame_sequence = 3
    node._route_gap_snapshot = (3, (30, 150), 120)
    state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )
    assert state["reason"] == "compute_deadline"
    assert not state["active"]


def test_stale_committer_latch_does_not_mask_valid_parent_frame(monkeypatch):
    node = _bare_node()
    node.recovery_committer.state = 999
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "prepare_local_scan",
        _prepared_scan,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_local_time_gain_node."
        "evaluate_phase_residual",
        lambda *_args, **_kwargs: _phase_evaluation(),
    )

    first = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )
    assert first["reason"] == "awaiting_turn_confirmation"
    node._route_frame_sequence = 3
    node._route_gap_snapshot = (3, (30, 150), 120)
    state = node._select_local_route(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert state["evaluated"]
    assert state["reason"] == "phase_committed"


def test_selector_runs_before_parent_and_held_parent_keeps_selected_steering(
    monkeypatch,
):
    node = _bare_node()
    events = []

    def select(_data, _ranges, drive):
        events.append("selector")
        drive.drive.steering_angle = 0.145
        return node._base_state(0.18, 2.0, "applied", True)

    def parent(self, _data, _ranges, drive):
        events.append(("parent", drive.drive.steering_angle))
        drive.drive.speed = 1.9
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert events == ["selector", ("parent", 0.145)]
    assert result.drive.steering_angle == pytest.approx(0.145)
    assert result.drive.speed == pytest.approx(1.9)


def _certified_apex_state(node, base_steering=0.18, residual=0.0175):
    state = node._base_state(
        base_steering,
        2.0,
        "phase_committed",
        True,
    )
    state["evaluated"] = True
    state["candidate_certified"] = True
    state["active"] = True
    state["phase"] = "apex"
    state["turn_sign"] = 1
    state["benefit_mode"] = "apex"
    state["apex_continuation_required"] = True
    state["apex_continuation_passed"] = True
    state["apex_turn_persistence_passed"] = True
    state["inward_progress_ratio"] = 1.25
    state["clearance_debit"] = 0.01
    state["apex_continuation_observation_frame"] = 5
    state["base_candidate_admissible"] = True
    state["applied_residual"] = float(residual)
    state["residual_rad"] = float(residual)
    state["proposed_steering"] = float(base_steering + residual)
    return state


def test_certified_apex_due_frame_uses_base_for_speed_then_reapplies_route(
    monkeypatch,
):
    node = _bare_node()
    state = _certified_apex_state(node)
    exact_route = state["proposed_steering"]
    parent_inputs = []

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = exact_route
        return state

    def parent(self, _data, _ranges, drive):
        parent_inputs.append(float(drive.drive.steering_angle))
        self.last_adaptive_stamp_ns += 1
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(active=False)
        drive.drive.steering_angle = 0.19
        drive.drive.speed = 1.95
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert parent_inputs == pytest.approx([0.18])
    assert result.drive.steering_angle == pytest.approx(exact_route)
    assert result.drive.speed == pytest.approx(1.95)
    assert state["supervisor_steering"] == pytest.approx(0.18)
    assert state["apex_speed_decoupled"]
    assert state["schedule_steering"] == pytest.approx(exact_route)


def test_certified_apex_hold_frame_uses_cached_positive_parent(
    monkeypatch,
):
    node = _bare_node()
    state = _certified_apex_state(node)
    exact_route = state["proposed_steering"]
    prior_stamp = node.last_adaptive_stamp_ns
    parent_inputs = []

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = exact_route
        return state

    def held_parent(self, _data, _ranges, drive):
        parent_inputs.append(float(drive.drive.steering_angle))
        drive.drive.speed = 1.91
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        held_parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert node.last_adaptive_stamp_ns == prior_stamp
    assert parent_inputs == pytest.approx([0.18])
    assert result.drive.steering_angle == pytest.approx(exact_route)
    assert result.drive.speed == pytest.approx(1.91)
    assert state["apex_speed_decoupled"]


def test_certified_entry_remains_coupled_to_parent_speed_evidence(
    monkeypatch,
):
    node = _bare_node()
    state = _certified_apex_state(node, residual=-0.0175)
    state["phase"] = "entry"
    state["benefit_mode"] = "entry"
    exact_route = state["proposed_steering"]
    parent_inputs = []

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = exact_route
        return state

    def parent(self, _data, _ranges, drive):
        parent_inputs.append(float(drive.drive.steering_angle))
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert parent_inputs == pytest.approx([exact_route])
    assert result.drive.steering_angle == pytest.approx(exact_route)
    assert state["supervisor_steering"] == pytest.approx(exact_route)
    assert not state["apex_speed_decoupled"]


def test_apex_decoupling_parameter_can_preserve_legacy_coupling(monkeypatch):
    node = _bare_node()
    node.local_time_gain_apex_speed_decoupling_enabled = False
    state = _certified_apex_state(node)
    exact_route = state["proposed_steering"]
    parent_inputs = []

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = exact_route
        return state

    def parent(self, _data, _ranges, drive):
        parent_inputs.append(float(drive.drive.steering_angle))
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )

    node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert parent_inputs == pytest.approx([exact_route])
    assert not state["apex_speed_decoupled"]


def test_certified_apex_parent_negative_does_not_reapply_route(monkeypatch):
    node = _bare_node()
    state = _certified_apex_state(node)
    state["apex_onset_armed"] = True
    state["apex_onset_latched"] = True
    state["apex_preview_confirmation_count"] = 2
    state["apex_preview_authorized"] = True
    state["entry_slope_direct"] = True
    state["entry_slope_reused"] = True
    state["entry_slope_evidence_age_frames"] = 2
    state["entry_slope_evidence_source_frame"] = 77
    state["straight_stitch_context"] = True
    state["straight_stitch_candidate_certified"] = True
    state["straight_stitch_confirmation_count"] = 2
    state["straight_stitch_active"] = True
    exact_route = state["proposed_steering"]

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = exact_route
        return state

    def negative_parent(self, _data, _ranges, drive):
        assert drive.drive.steering_angle == pytest.approx(0.18)
        self.last_adaptive_stamp_ns += 1
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=False
        )
        self._captured_recovery = SimpleNamespace(active=False)
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        negative_parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert result.drive.steering_angle == pytest.approx(0.18)
    assert state["reason"] == "parent_negative"
    assert not state["active"]
    assert state["apex_speed_decoupled"]
    assert not state["entry_slope_direct"]
    assert not state["entry_slope_reused"]
    assert state["entry_slope_evidence_age_frames"] == 0
    assert state["entry_slope_evidence_source_frame"] == -1
    assert not state["straight_stitch_context"]
    assert not state["straight_stitch_candidate_certified"]
    assert state["straight_stitch_confirmation_count"] == 0
    assert not state["straight_stitch_active"]
    assert not state["apex_onset_armed"]
    assert not state["apex_onset_latched"]
    assert state["apex_onset_missed"]
    assert state["apex_preview_confirmation_count"] == 0
    assert not state["apex_preview_authorized"]
    assert node.last_adaptive_steering == pytest.approx(0.18)
    assert node.last_adaptive_target_angle == pytest.approx(0.18)
    assert node.previous_continuous_steering == pytest.approx(0.18)


def test_certified_apex_parent_recovery_does_not_reapply_route(monkeypatch):
    node = _bare_node()
    state = _certified_apex_state(node)
    state["apex_onset_armed"] = True
    state["apex_onset_latched"] = True
    state["apex_preview_confirmation_count"] = 2
    state["apex_preview_authorized"] = True
    state["entry_slope_direct"] = True
    state["entry_slope_reused"] = True
    state["entry_slope_evidence_age_frames"] = 2
    state["entry_slope_evidence_source_frame"] = 77
    state["straight_stitch_context"] = True
    state["straight_stitch_candidate_certified"] = True
    state["straight_stitch_confirmation_count"] = 2
    state["straight_stitch_active"] = True
    exact_route = state["proposed_steering"]

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = exact_route
        return state

    def recovery_parent(self, _data, _ranges, drive):
        assert drive.drive.steering_angle == pytest.approx(0.18)
        self.last_adaptive_stamp_ns += 1
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(active=True)
        drive.drive.steering_angle = 0.31
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        recovery_parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert result.drive.steering_angle == pytest.approx(0.18)
    assert state["reason"] == "parent_recovery"
    assert not state["active"]
    assert state["apex_speed_decoupled"]
    assert not state["entry_slope_direct"]
    assert not state["entry_slope_reused"]
    assert state["entry_slope_evidence_age_frames"] == 0
    assert state["entry_slope_evidence_source_frame"] == -1
    assert not state["straight_stitch_context"]
    assert not state["straight_stitch_candidate_certified"]
    assert state["straight_stitch_confirmation_count"] == 0
    assert not state["straight_stitch_active"]
    assert not state["apex_onset_armed"]
    assert not state["apex_onset_latched"]
    assert state["apex_onset_missed"]
    assert state["apex_preview_confirmation_count"] == 0
    assert not state["apex_preview_authorized"]
    assert node.last_adaptive_steering == pytest.approx(0.18)
    assert node.last_adaptive_target_angle == pytest.approx(0.18)
    assert node.previous_continuous_steering == pytest.approx(0.18)


@pytest.mark.parametrize(
    ("candidate_valid", "recovery_active", "expected_reason"),
    (
        (False, False, "parent_negative"),
        (True, True, "parent_recovery"),
    ),
)
def test_straight_stitch_late_parent_denial_preserves_local_evidence_only(
    monkeypatch,
    candidate_valid,
    recovery_active,
    expected_reason,
):
    node = _bare_node()
    node._route_frame_sequence = 3
    node._last_route_published_steering = 0.0
    node.last_adaptive_stamp_ns = 1_900_000_000
    node.last_adaptive_steering = 0.010
    node.last_adaptive_steering_rate = 0.0
    node.last_adaptive_target_angle = 0.010
    node.previous_continuous_steering = 0.0
    node._straight_stitch_gate.update(
        2,
        (30, 150, 0),
        (1, 1_001_000_000, 1_991_000_000),
        True,
    )
    node._straight_stitch_gate.update(
        3,
        (30, 150, 0),
        (2, 1_002_000_000, 1_992_000_000),
        True,
    )
    assert node._straight_stitch_gate.active

    state = node._base_state(0.010, 2.0, "straight_stitch_committed", True)
    state.update(
        {
            "candidate_id": 3,
            "proposed_steering": 0.0,
            "candidate_certified": True,
            "active": True,
            "residual_rad": -0.010,
            "applied_residual": -0.010,
            "straight_stitch_context": True,
            "straight_stitch_candidate_certified": True,
            "straight_stitch_confirmation_count": 2,
            "straight_stitch_active": True,
            "straight_stitch_evidence_sequence": 2,
        }
    )

    def select(_data, _ranges, drive):
        drive.drive.steering_angle = 0.0
        return state

    def parent(self, _data, _ranges, drive):
        self.last_adaptive_stamp_ns += 40_000_000
        self.last_adaptive_steering = 0.31 if recovery_active else 0.0
        self.last_adaptive_steering_rate = 7.5
        self.last_adaptive_target_angle = self.last_adaptive_steering
        self.previous_continuous_steering = self.last_adaptive_steering
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=candidate_valid
        )
        self._captured_recovery = SimpleNamespace(active=recovery_active)
        drive.drive.steering_angle = self.last_adaptive_steering
        return drive

    node._select_local_route = select
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )

    result = node.apply_adaptive_speed_schedule(
        _scan(),
        np.full(181, 8.0),
        _drive(steering=0.010),
    )

    assert result.drive.steering_angle == pytest.approx(0.010)
    assert state["reason"] == expected_reason
    assert state["candidate_certified"]
    assert state["straight_stitch_context"]
    assert state["straight_stitch_candidate_certified"]
    assert state["straight_stitch_evidence_sequence"] == 2
    assert state["straight_stitch_confirmation_count"] == 0
    assert not state["straight_stitch_active"]
    assert not state["active"]
    assert state["confirmation_count"] == 0
    assert not node._straight_stitch_gate.active
    assert node._straight_stitch_open_gate.count == 0
    assert node.last_adaptive_steering == pytest.approx(0.010)
    assert node.last_adaptive_steering_rate == pytest.approx(0.25)
    assert node.last_adaptive_target_angle == pytest.approx(0.010)
    assert node.previous_continuous_steering == pytest.approx(0.010)


def test_final_command_hook_records_actual_steering_and_finite_state(
    monkeypatch,
):
    node = _bare_node()
    state = node._base_state(0.18, 2.0, "applied", True)
    state["evaluated"] = True
    state["active"] = True
    state["clearance_credit"] = 0.025
    state["clearance_credit_confirmation_count"] = 2
    state["clearance_credit_valid"] = True
    state["clearance_credit_source_frame"] = 77
    state["required_clearance"] = 0.18
    state["fixed_clearance_gate_passed"] = True
    state["relative_clearance_gate_passed"] = False
    state["benefit_gate_passed"] = True
    state["clearance_delta"] = -0.02
    state["progress_delta"] = 0.03
    state["yaw_delta"] = -0.04
    state["inward_gain"] = 0.05
    state["reentry_locked"] = True
    state["reentry_locked_sign"] = -1
    state["benefit_mode"] = "apex"
    state["apex_continuation_required"] = True
    state["apex_continuation_passed"] = True
    state["apex_turn_persistence_passed"] = True
    state["inward_progress_ratio"] = 1.25
    state["clearance_debit"] = 0.01
    state["apex_continuation_observation_frame"] = 5
    state["base_candidate_admissible"] = True
    node._route_pending_state = state

    def parent_shield(self, _data, _ranges, drive):
        drive.drive.steering_angle = 0.14
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        parent_shield,
    )

    result = node.apply_predictive_shield(
        _scan(),
        np.full(181, 8.0),
        _drive(),
    )

    assert result.drive.steering_angle == pytest.approx(0.14)
    assert node._last_route_published_steering == pytest.approx(0.14)
    message = node.local_time_gain_state_pub.messages[-1]
    assert len(message.data) == 125
    assert message.data[0] == STATE_SCHEMA_VERSION
    assert message.data[59:78] == pytest.approx(
        [
            1.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
        ]
    )
    assert message.data[78:120] == pytest.approx(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            -2.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            -1.0,
            0.0,
            0.18,
            0.0,
            -1.0,
            -2.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
        ]
    )
    assert message.data[120] == pytest.approx(-1.0)
    assert message.data[121:125] == pytest.approx(
        [-1.0, -1.0, -1.0, 0.0]
    )
    assert message.data[8] == pytest.approx(0.14)
    assert message.data[36:51] == pytest.approx(
        [
            0.025,
            2.0,
            1.0,
            77.0,
            0.18,
            1.0,
            0.0,
            1.0,
            -0.02,
            0.03,
            -0.04,
            0.05,
            1.0,
            -1.0,
            2.0,
        ]
    )
    assert message.data[51:78] == pytest.approx(
        [
            0.18,
            0.0,
            1.0,
            1.0,
            1.25,
            0.01,
            5.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
        ]
    )
    assert all(math.isfinite(float(value)) for value in message.data)
