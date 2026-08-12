"""ROS-glue contract tests for active asynchronous SN-LPTG v12."""

import math
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.mapless_rh_continuous_node import (  # noqa: E402
    ContinuousMaplessRhNode,
)
from spaceracing_2026.mapless_rh_sn_lptg_async_active_node import (  # noqa: E402
    DIAGNOSTIC_NO_APPLY_PROCESS_TAG,
    ONE_SHOT_DIAGNOSTIC_PROCESS_TAG,
    HANDOFF_FIELD,
    HANDOFF_STATE_FIELD_COUNT,
    HANDOFF_STATE_SCHEMA_VERSION,
    HANDOFF_STATUS,
    METHOD_ID,
    AsyncActiveSnLptgMaplessRhNode,
    _EvidenceDrivePublisher,
    _Schema15StagePublisher,
    _diagnostic_no_apply_requested,
    _one_shot_diagnostic_requested,
)
from spaceracing_2026.mapless_rh_sn_lptg_async_shadow_node import (  # noqa: E402
    AsyncShadowFrameContext,
    AsyncShadowSnLptgMaplessRhNode,
)
from spaceracing_2026.sn_lptg import SnLptgConfig  # noqa: E402
from spaceracing_2026.sn_lptg_async_active import (  # noqa: E402
    AsyncActiveReason,
    SnLptgCertificateSnapshot,
    SnLptgAsyncActiveDecision,
    SnLptgAsyncActiveLimits,
    SnLptgDueFrameContext,
)


class _Clock:
    def __init__(self, nanoseconds):
        self.nanoseconds = int(nanoseconds)

    def now(self):
        return SimpleNamespace(nanoseconds=self.nanoseconds)


@pytest.mark.parametrize(
    "parameter_value,process_tag,expected",
    (
        (False, "", False),
        (False, "ordinary_formal_run", False),
        (False, DIAGNOSTIC_NO_APPLY_PROCESS_TAG, True),
        (True, "", True),
    ),
)
def test_diagnostic_no_apply_requires_an_explicit_parameter_or_exact_tag(
    parameter_value, process_tag, expected
):
    assert (
        _diagnostic_no_apply_requested(parameter_value, process_tag)
        is expected
    )


@pytest.mark.parametrize(
    "parameter_value,process_tag",
    (("false", ""), (False, None)),
)
def test_diagnostic_no_apply_rejects_ambiguous_types(
    parameter_value, process_tag
):
    with pytest.raises(TypeError):
        _diagnostic_no_apply_requested(parameter_value, process_tag)


@pytest.mark.parametrize(
    "process_tag,expected",
    (
        ("", False),
        (DIAGNOSTIC_NO_APPLY_PROCESS_TAG, False),
        (ONE_SHOT_DIAGNOSTIC_PROCESS_TAG, True),
    ),
)
def test_one_shot_diagnostic_requires_the_exact_process_tag(
    process_tag, expected
):
    assert _one_shot_diagnostic_requested(process_tag) is expected


def test_one_shot_diagnostic_rejects_non_string_tag():
    with pytest.raises(TypeError):
        _one_shot_diagnostic_requested(None)


def test_no_apply_and_one_shot_modes_are_constructor_mutually_exclusive():
    source = (
        PACKAGE_ROOT
        / "spaceracing_2026/mapless_rh_sn_lptg_async_active_node.py"
    ).read_text()
    assert (
        "if self._sn_diagnostic_no_apply and self._sn_one_shot_enabled:"
        in source
    )
    assert "v12 diagnostic modes are mutually exclusive" in source


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class _Worker:
    def __init__(self, *, disabled=False):
        self.disabled = bool(disabled)
        self.in_flight = False
        self.submitted = []
        self.bound = []

    def submit(self, job):
        if self.in_flight:
            return False, "worker_busy"
        self.in_flight = True
        self.submitted.append(job)
        return True, "submitted"

    def bind_context(self, job, held):
        self.bound.append((job, held))
        return True


class _Gate:
    def __init__(self, outcome=None):
        self.authorization_epoch = 0
        self.outcome = outcome or _decision(AsyncActiveReason.NO_RESULT)
        self.last_decision = self.outcome
        self.calls = []

    def observe_no_result(self, reason):
        self.calls.append(("absence", reason))
        return self.outcome

    def observe_fault(self):
        self.calls.append(("fault",))
        self.authorization_epoch += 1
        return _decision(
            AsyncActiveReason.WORKER_FAULT,
            before=self.authorization_epoch - 1,
            after=self.authorization_epoch,
        )

    def revoke(self, reason):
        self.calls.append(("revoke", reason))
        self.authorization_epoch += 1
        self.last_decision = _decision(
            reason,
            before=self.authorization_epoch - 1,
            after=self.authorization_epoch,
        )
        return self.last_decision

    def evaluate(self, job, result, held, live):
        self.calls.append(("evaluate", job, result, held, live))
        return self.outcome


class _Exposure:
    def __init__(self, passed=True):
        self.passed = bool(passed)
        self.calls = []

    def update(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            evaluated=bool(kwargs["candidate_requested"]),
            state_valid=True,
            gate_passed=bool(self.passed and kwargs["candidate_requested"]),
            reason="pass" if self.passed else "absolute_limit",
        )


def _decision(reason, *, authorized=False, candidate=0.0, before=0, after=0,
              confirmation=0, snapshot=()):
    snapshot = tuple(snapshot)
    return SnLptgAsyncActiveDecision(
        authorized=bool(authorized),
        reason=reason,
        candidate_steering_rad=float(candidate),
        epoch_before=int(before),
        epoch_after=int(after),
        confirmation_count=int(confirmation),
        core_admitted=bool(authorized or confirmation),
        identity_valid=bool(authorized or confirmation),
        handoff_age_ms=20.0,
        live_scan_age_ms=10.0,
        worker_runtime_ms=4.0,
        queue_delay_ms=1.0,
        result_wait_ms=2.0,
        base_delta_rad=0.001,
        target_delta_rad=0.001,
        previous_steering_delta_rad=0.0,
        cert1_seq=(snapshot[0].evidence_sequence if snapshot else -1),
        cert2_seq=(snapshot[1].evidence_sequence if len(snapshot) > 1 else -1),
        confirmation_span_ms=(
            (snapshot[1].handoff_stamp_ns - snapshot[0].handoff_stamp_ns)
            * 1.0e-6
            if len(snapshot) > 1 else -1.0
        ),
        certificate_snapshot=snapshot,
    )


def _drive(steering=0.10, speed=2.0):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=123, nanosec=456)),
        drive=SimpleNamespace(
            steering_angle=float(steering), speed=float(speed)
        ),
    )


def _scan():
    return SimpleNamespace(
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        range_min=0.05,
        range_max=12.0,
    )


def _bare_node(gate=None, exposure=None):
    node = AsyncActiveSnLptgMaplessRhNode.__new__(
        AsyncActiveSnLptgMaplessRhNode
    )
    node._sn_worker = None
    node._sn_worker_ready_future = None
    node._sn_worker_start_fault = False
    node._sn_worker_fault_observed = False
    node._sn_frame_sequence = 11
    node._sn_callback_receipt_ns = 1_100_000_000
    node._sn_target_heading_rad = 0.101
    node._sn_selected_gap_index = 88
    node._sn_last_final_steering = 0.10
    node._sn_harvest_parent_speed = None
    node._sn_submission_parent_speed = None
    node._sn_harvest_input_speed = None
    node._sn_submission_input_speed = None
    node._sn_harvest_math_context = None
    node._sn_submission_math_context = None
    node._sn_audit_certificates = []
    node._sn_audit_epoch = 0
    node._sn_limits = SnLptgAsyncActiveLimits()
    node._sn_active_gate = gate or _Gate()
    node._sn_active_exposure_gate = exposure or _Exposure()
    node.sn_lptg_config = SnLptgConfig(compute_budget_ms=15.0)
    node.sn_lptg_enabled = True
    node._sn_diagnostic_no_apply = False
    node._sn_one_shot_enabled = False
    node._sn_one_shot_cooldown_pending = False
    node.command_steering_limit = 0.22
    node.selected_control_scan_evidence_sequence = 11
    node.selected_control_scan_is_latest = True
    node.selected_control_scan_source_stamp_ns = 1_090_000_000
    node.selected_control_scan_receipt_stamp_ns = 1_100_000_000
    node.last_adaptive_stamp_ns = 1_050_000_000
    node.last_adaptive_steering = 0.10
    node.last_adaptive_steering_rate = 0.0
    node.previous_continuous_steering = 0.10
    node._captured_adaptive_result = None
    node._captured_recovery = None
    node.Follow = False
    node.chaoche = False
    node.dynamic_obs = False
    node.current_measured_speed = lambda: 1.9
    node.last_odom_pose = (0.0, 0.0, 0.0, 1.9)
    node.last_odom_stamp_ns = 1_100_000_000
    node.get_clock = lambda: _Clock(1_110_000_000)
    node._poll_worker_ready = lambda: node._sn_worker is not None
    node._harvest_worker = lambda: None
    node.sn_lptg_state_pub = _Publisher()
    node.sn_lptg_handoff_state_pub = _Publisher()
    node.sn_lptg_published_count = 0
    node.sn_lptg_invalid_result_count = 0
    node.sn_lptg_applied_count = 0
    node.sn_lptg_revoked_count = 0
    return node


def test_v12_is_additive_direct_v8_identity_with_unique_explicit_schema():
    assert METHOD_ID == "mapless_rh_sn_lptg_async_active_v12"
    assert issubclass(AsyncActiveSnLptgMaplessRhNode, ContinuousMaplessRhNode)
    assert HANDOFF_STATE_SCHEMA_VERSION == 15.0
    assert HANDOFF_STATE_FIELD_COUNT == len(HANDOFF_FIELD)
    assert sorted(HANDOFF_FIELD.values()) == list(range(HANDOFF_STATE_FIELD_COUNT))
    assert tuple(HANDOFF_FIELD.values()) == tuple(range(HANDOFF_STATE_FIELD_COUNT))
    assert "applied_reuse" not in HANDOFF_STATUS
    assert HANDOFF_STATE_FIELD_COUNT == 186


def _handoff_message_for_drive(drive):
    values = [-1.0] * HANDOFF_STATE_FIELD_COUNT
    sec = int(drive.header.stamp.sec)
    nanosec = int(drive.header.stamp.nanosec)
    values[HANDOFF_FIELD["drive_stamp_sec_hi"]] = float(
        (sec >> 16) & 0xFFFF
    )
    values[HANDOFF_FIELD["drive_stamp_sec_lo"]] = float(sec & 0xFFFF)
    values[HANDOFF_FIELD["drive_stamp_nsec_hi"]] = float(
        (nanosec >> 16) & 0xFFFF
    )
    values[HANDOFF_FIELD["drive_stamp_nsec_lo"]] = float(
        nanosec & 0xFFFF
    )
    return SimpleNamespace(data=values)


def test_paired_publisher_emits_schema14_schema15_drive_without_intervening_work():
    order = []

    class OrderedPublisher:
        def __init__(self, name):
            self.name = name

        def publish(self, message):
            order.append((self.name, message))

    schema14_pub = OrderedPublisher("schema14")
    schema15_pub = OrderedPublisher("schema15")
    drive_pub = OrderedPublisher("drive")
    paired = _EvidenceDrivePublisher(schema14_pub, schema15_pub, drive_pub)
    staged_schema15 = _Schema15StagePublisher(paired)
    drive = _drive()
    schema14 = object()
    schema15 = _handoff_message_for_drive(drive)

    paired.stage_schema14(schema14)
    staged_schema15.publish(schema15)
    paired.publish(drive)

    assert order == [
        ("schema14", schema14),
        ("schema15", schema15),
        ("drive", drive),
    ]
    assert not paired.pending
    with pytest.raises(RuntimeError, match="without schema15"):
        paired.publish(drive)


def test_paired_publisher_rejects_mismatched_identity_before_any_dds_write():
    schema14_pub = _Publisher()
    schema15_pub = _Publisher()
    drive_pub = _Publisher()
    paired = _EvidenceDrivePublisher(schema14_pub, schema15_pub, drive_pub)
    drive = _drive()
    schema15 = _handoff_message_for_drive(drive)
    schema15.data[HANDOFF_FIELD["drive_stamp_nsec_lo"]] += 1.0
    paired.stage_schema14(object())
    paired.stage_schema15(schema15)

    with pytest.raises(RuntimeError, match="identities differ"):
        paired.publish(drive)

    assert not paired.pending
    assert schema14_pub.messages == []
    assert schema15_pub.messages == []
    assert drive_pub.messages == []


def test_active_source_declares_and_rejects_shadow_mode_and_does_not_modify_v8():
    source = (
        PACKAGE_ROOT
        / "spaceracing_2026/mapless_rh_sn_lptg_async_active_node.py"
    ).read_text()
    assert 'declare_parameter("sn_lptg_shadow_mode", False)' in source
    assert "requires sn_lptg_shadow_mode=false" in source
    assert "requires use_reachability_core=false" in source
    assert "class AsyncActiveSnLptgMaplessRhNode(ContinuousMaplessRhNode)" in source


def test_gate_accounting_tracks_actual_epoch_delta_including_evaluate_revoke():
    gate = _Gate()
    node = _bare_node(gate=gate)

    def evaluate_revoke():
        before = gate.authorization_epoch
        gate.authorization_epoch += 1
        return _decision(
            AsyncActiveReason.CORE_FALLBACK,
            before=before,
            after=gate.authorization_epoch,
        )

    node._apply_gate_transition(evaluate_revoke)
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1
    node._apply_gate_transition(
        gate.observe_no_result, AsyncActiveReason.NO_RESULT
    )
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1


def test_parent_runs_first_then_absolute_candidate_is_inserted(monkeypatch):
    outcome = _decision(
        AsyncActiveReason.AUTHORIZED,
        authorized=True,
        candidate=0.123,
        confirmation=2,
    )
    gate = _Gate(outcome)
    node = _bare_node(gate=gate)
    harvest = SimpleNamespace(
        valid=True, job=object(), result=object(), context=object()
    )
    node._harvest_worker = lambda: harvest
    node._publish_schema14 = lambda _harvest: None
    observed = []

    def parent(instance, data, ranges, drive_msg):
        observed.append(float(drive_msg.drive.steering_angle))
        # A div2 hold is non-negative and intentionally not "evaluated".
        drive_msg.drive.steering_angle = 0.101
        drive_msg.drive.speed = 1.8
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_adaptive_speed_schedule", parent
    )
    command = _drive(0.10, 2.0)
    returned = node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, command)

    assert observed == [pytest.approx(0.10)]
    assert gate.calls[0][0] == "evaluate"
    live = gate.calls[0][-1]
    assert not live.parent_evaluated
    assert live.steering_after_parent_rad == pytest.approx(0.101)
    assert live.input_parent_speed_mps == pytest.approx(2.0)
    assert live.parent_final_speed_mps == pytest.approx(1.8)
    assert returned.drive.steering_angle == pytest.approx(0.123)
    assert returned.drive.speed == pytest.approx(1.8)


def test_diagnostic_no_apply_runs_gate_but_keeps_exact_v8_command(monkeypatch):
    outcome = _decision(
        AsyncActiveReason.AUTHORIZED,
        authorized=True,
        candidate=0.123,
        confirmation=2,
    )
    gate = _Gate(outcome)
    node = _bare_node(gate=gate)
    node._sn_diagnostic_no_apply = True
    harvest = SimpleNamespace(
        valid=True, job=object(), result=object(), context=object()
    )
    node._harvest_worker = lambda: harvest

    def parent(_instance, _data, _ranges, drive):
        drive.drive.steering_angle = 0.101
        drive.drive.speed = 1.8
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_adaptive_speed_schedule", parent
    )
    returned = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive(0.10, 2.0)
    )

    assert gate.calls[0][0] == "evaluate"
    assert node._sn_pending_state["authorized"]
    assert node._sn_pending_state["candidate"] == pytest.approx(0.123)
    assert returned.drive.steering_angle == pytest.approx(0.101)
    assert returned.drive.speed == pytest.approx(1.8)


@pytest.mark.parametrize(
    ("completion_call", "expected_harvest_calls", "expected_order"),
    (
        (1, 1, ("harvest1", "parent")),
        (2, 2, ("harvest1", "parent", "harvest2")),
        (None, 2, ("harvest1", "parent", "harvest2")),
    ),
)
def test_nonblocking_second_harvest_catches_parent_compute_window_once(
    monkeypatch,
    completion_call,
    expected_harvest_calls,
    expected_order,
):
    order = []
    harvested = SimpleNamespace(
        valid=True, job=object(), result=object(), context=object()
    )

    class _SequencedWorker:
        disabled = False
        in_flight = True

        def __init__(self):
            self.calls = 0

        def harvest(self):
            self.calls += 1
            order.append("harvest%d" % self.calls)
            if self.calls == completion_call:
                self.in_flight = False
                return harvested
            return None

    node = _bare_node()
    worker = _SequencedWorker()
    node._sn_worker = worker
    node._sn_submission_parent_speed = 1.7
    node._sn_submission_input_speed = 2.2
    math_context = object()
    node._sn_submission_math_context = math_context
    node._sn_harvest_math_context = object()
    node._harvest_worker = (
        AsyncActiveSnLptgMaplessRhNode._harvest_worker.__get__(node)
    )
    node._publish_schema14 = lambda _harvest: None

    def parent(_instance, _data, _ranges, drive):
        order.append("parent")
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_adaptive_speed_schedule", parent
    )
    node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, _drive())

    assert worker.calls == expected_harvest_calls
    assert tuple(order) == expected_order
    if completion_call is None:
        assert node._sn_pending_state["harvest"] is None
        assert node._sn_pending_state["harvest_parent_speed"] is None
        assert node._sn_pending_state["harvest_input_speed"] is None
        assert node._sn_harvest_math_context is None
    else:
        assert node._sn_pending_state["harvest"] is harvested
        assert node._sn_pending_state["harvest_parent_speed"] == pytest.approx(
            1.7
        )
        assert node._sn_pending_state["harvest_input_speed"] == pytest.approx(
            2.2
        )
        assert node._sn_harvest_math_context is math_context


def test_no_result_falls_back_to_exact_v8_command(monkeypatch):
    gate = _Gate(_decision(AsyncActiveReason.NO_RESULT))
    node = _bare_node(gate=gate)
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )
    command = _drive(0.14, 1.7)
    returned = node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, command)
    assert returned.drive.steering_angle == pytest.approx(0.14)
    assert returned.drive.speed == pytest.approx(1.7)
    assert gate.calls == [("absence", AsyncActiveReason.WORKER_WARMING)]


@pytest.mark.parametrize("negative_kind", ("obstacle", "parent_recovery"))
def test_current_negative_revokes_even_without_a_worker_result(
    monkeypatch, negative_kind
):
    gate = _Gate()
    node = _bare_node(gate=gate)
    if negative_kind == "obstacle":
        node.Follow = True

    def parent(instance, _data, _ranges, drive):
        if negative_kind == "parent_recovery":
            instance.last_adaptive_stamp_ns = 1_110_000_000
            instance._captured_adaptive_result = SimpleNamespace(
                candidate_valid=True
            )
            instance._captured_recovery = SimpleNamespace(active=True)
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_adaptive_speed_schedule", parent
    )
    returned = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive()
    )
    assert returned.drive.steering_angle == pytest.approx(0.10)
    assert gate.calls == [("revoke", AsyncActiveReason.PARENT_NEGATIVE)]
    assert not node._sn_pending_state["submission_eligible"]
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1


def test_parent_negative_preserves_admitted_worker_proposal_only_as_evidence(
    monkeypatch,
):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node.Follow = True
    proposal = 0.117
    harvest = SimpleNamespace(
        valid=True,
        job=object(),
        result=SimpleNamespace(
            decision=SimpleNamespace(
                selected_steering_rad=proposal,
                proposed_steering_rad=proposal,
                proposed_residual_rad=0.017,
                admitted=True,
            )
        ),
        context=object(),
    )
    node._harvest_worker = lambda: harvest
    node._publish_schema14 = lambda _harvest: None
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )

    returned = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive(steering=0.10)
    )

    assert gate.calls == [("revoke", AsyncActiveReason.PARENT_NEGATIVE)]
    assert returned.drive.steering_angle == pytest.approx(0.10)
    assert not node._sn_pending_state["authorized"]
    assert node._sn_pending_state["candidate"] == pytest.approx(proposal)


def test_core_fallback_keeps_selected_base_not_rejected_proposal(monkeypatch):
    gate = _Gate(_decision(AsyncActiveReason.CORE_FALLBACK))
    node = _bare_node(gate=gate)
    proposal = 0.118
    node._harvest_worker = lambda: SimpleNamespace(
        valid=True,
        job=object(),
        result=SimpleNamespace(
            decision=SimpleNamespace(
                selected_steering_rad=0.10,
                proposed_steering_rad=proposal,
                admitted=False,
            )
        ),
        context=object(),
    )
    node._publish_schema14 = lambda _harvest: None
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )

    returned = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive(0.10)
    )

    assert gate.calls[0][0] == "evaluate"
    assert returned.drive.steering_angle == pytest.approx(0.10)
    assert not node._sn_pending_state["authorized"]
    assert node._sn_pending_state["candidate"] == pytest.approx(0.10)


@pytest.mark.parametrize("proposal", (math.nan, math.inf, -math.inf))
def test_nonfinite_worker_proposal_falls_back_to_finite_base_evidence(
    monkeypatch, proposal
):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node.Follow = True
    node._harvest_worker = lambda: SimpleNamespace(
        valid=True,
        job=object(),
        result=SimpleNamespace(
            decision=SimpleNamespace(
                selected_steering_rad=proposal,
                proposed_steering_rad=proposal,
                admitted=True,
            )
        ),
        context=object(),
    )
    node._publish_schema14 = lambda _harvest: None
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )

    node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, _drive(0.10))

    assert math.isfinite(node._sn_pending_state["candidate"])
    assert node._sn_pending_state["candidate"] == pytest.approx(0.10)


def test_exposure_rejection_revokes_before_candidate_enters_parent_output(
    monkeypatch,
):
    outcome = _decision(
        AsyncActiveReason.AUTHORIZED,
        authorized=True,
        candidate=0.123,
        confirmation=2,
    )
    gate = _Gate(outcome)
    node = _bare_node(gate=gate, exposure=_Exposure(passed=False))
    node._sn_one_shot_enabled = True
    node._harvest_worker = lambda: SimpleNamespace(
        valid=True, job=object(), result=object(), context=object()
    )
    node._publish_schema14 = lambda _harvest: None
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )
    command = _drive(0.10, 2.0)
    returned = node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, command)
    assert returned.drive.steering_angle == pytest.approx(0.10)
    assert gate.calls[-1] == ("revoke", AsyncActiveReason.EXPOSURE_REVOKED)
    assert not node._sn_pending_state["authorized"]
    assert node._sn_pending_state["decision"].certificate_snapshot == ()
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1
    assert not node._sn_one_shot_cooldown_pending


def test_current_scan_stale_revokes_credit_and_forbids_next_submission(
    monkeypatch,
):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node.selected_control_scan_receipt_stamp_ns = 1_000_000_000
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, _drive())
    assert gate.calls == [("revoke", AsyncActiveReason.CURRENT_SCAN_STALE)]
    assert not node._sn_pending_state["submission_eligible"]
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1


def test_future_scan_receipt_is_negative_age_and_revoked(monkeypatch):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node.selected_control_scan_receipt_stamp_ns = 1_120_000_000
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, _drive())
    assert gate.calls == [("revoke", AsyncActiveReason.CURRENT_SCAN_STALE)]
    assert not node._sn_pending_state["submission_eligible"]


def test_invalid_worker_result_falls_back_without_throwing(monkeypatch):
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )
    gate = _Gate()
    node = _bare_node(gate=gate)
    node._sn_worker = _Worker()
    node._harvest_worker = lambda: SimpleNamespace(valid=False)
    returned = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive(0.11, 1.8)
    )
    assert returned.drive.steering_angle == pytest.approx(0.11)
    assert gate.calls == [("fault",)]
    assert node.sn_lptg_invalid_result_count == 1
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1


def test_schema14_builder_captures_one_message_and_restores_real_publisher(
    monkeypatch,
):
    node = _bare_node()
    real_publisher = node.sn_lptg_state_pub
    marker = object()
    node._sn_harvest_math_context = AsyncShadowFrameContext(
        frame_sequence=10,
        base_steering_rad=0.10,
        input_speed_mps=1.8,
        evidence_sequence=10,
        selected_gap_index=88,
        selected_is_latest=True,
        parent_evaluated=True,
        parent_candidate_valid=True,
        parent_recovery=False,
        steering_after_parent_rad=0.10,
        speed_after_parent_mps=1.8,
        final_steering_rad=0.10,
        final_speed_mps=1.8,
    )

    def build(instance, _job, _result, _context):
        instance.sn_lptg_state_pub.publish(marker)

    monkeypatch.setattr(
        AsyncShadowSnLptgMaplessRhNode, "_publish_shadow_result", build
    )
    message = node._build_schema14_message(
        SimpleNamespace(job=object(), result=object())
    )
    assert message is marker
    assert node.sn_lptg_state_pub is real_publisher
    assert real_publisher.messages == []


def test_result_evidence_is_prebuilt_then_published_schema14_schema15(
    monkeypatch,
):
    node = _bare_node()
    node.sn_lptg_enabled = False
    node._sn_pending_state = {
        "authorized": True,
        "candidate": 0.123,
        "decision": _decision(
            AsyncActiveReason.AUTHORIZED, authorized=True, candidate=0.123
        ),
        "base": 0.10,
        "prior_stamp": 1,
        "prior_steering": 0.10,
        "submission_eligible": False,
        "harvest": SimpleNamespace(valid=True),
        "math_published": False,
    }
    order = []
    schema14 = object()
    schema15 = object()
    node._build_schema14_message = lambda _harvest: (
        order.append("build14") or schema14
    )

    def build15(*_args):
        order.append("build15")
        assert node._sn_pending_state["math_published"]
        return schema15

    node._build_handoff_state_message = build15
    node._publish_schema14_message = lambda message: (
        order.append("publish14")
        if message is schema14 else pytest.fail("wrong schema14 message")
    )

    def publish15(*args):
        assert args[-1] is schema15
        order.append("publish15")

    node._publish_handoff_state = publish15
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda _self, _data, _ranges, drive: (
            order.append("shield") or drive
        ),
    )
    node.apply_command_steering_limit = lambda drive: drive

    returned = node.apply_predictive_shield(
        _scan(), (), _drive(steering=0.123, speed=1.8)
    )

    assert returned.drive.steering_angle == pytest.approx(0.123)
    assert order == [
        "shield", "build14", "build15", "publish14", "publish15"
    ]
    assert node.sn_lptg_applied_count == 1


def test_one_shot_applies_for_one_frame_without_submitting_and_sets_cooldown(
    monkeypatch,
):
    node = _bare_node()
    worker = _Worker()
    node._sn_worker = worker
    node._sn_one_shot_enabled = True
    node._sn_pending_state = {
        "authorized": True,
        "candidate": 0.123,
        "decision": _decision(
            AsyncActiveReason.AUTHORIZED,
            authorized=True,
            candidate=0.123,
            confirmation=2,
        ),
        "base": 0.101,
        "prior_stamp": 1_050_000_000,
        "prior_steering": 0.10,
        "parent_speed": 1.8,
        "input_speed": 2.0,
        "submission_eligible": True,
        "harvest": None,
        "math_published": False,
        "live": SimpleNamespace(
            parent_evaluated=False,
            parent_candidate_valid=True,
            parent_recovery=False,
        ),
    }
    published = []
    node._publish_handoff_state = lambda *args: published.append(args)
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_command_steering_limit = lambda drive: drive

    returned = node.apply_predictive_shield(
        _scan(), (), _drive(steering=0.123, speed=1.8)
    )

    assert returned.drive.steering_angle == pytest.approx(0.123)
    assert worker.submitted == []
    assert worker.bound == []
    assert node._sn_one_shot_cooldown_pending
    assert node.sn_lptg_applied_count == 1
    assert published[0][3] is True
    assert published[0][5] is False


def test_one_shot_next_frame_runs_full_v8_clears_credit_and_can_seed_new_epoch(
    monkeypatch,
):
    prior_authorized = _decision(
        AsyncActiveReason.AUTHORIZED,
        authorized=True,
        candidate=0.123,
        before=7,
        after=7,
        confirmation=2,
    )
    gate = _Gate(prior_authorized)
    gate.authorization_epoch = 7
    gate.last_decision = prior_authorized
    node = _bare_node(gate=gate)
    worker = _Worker()
    node._sn_worker = worker
    node._sn_one_shot_enabled = True
    node._sn_one_shot_cooldown_pending = True
    node._harvest_worker = lambda: None
    parent_calls = []

    def parent(_instance, _data, _ranges, drive):
        parent_calls.append(float(drive.drive.steering_angle))
        drive.drive.steering_angle = 0.087
        drive.drive.speed = 1.7
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_adaptive_speed_schedule", parent
    )
    command = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive(0.11, 2.0)
    )

    assert parent_calls == [pytest.approx(0.11)]
    assert command.drive.steering_angle == pytest.approx(0.087)
    assert command.drive.speed == pytest.approx(1.7)
    assert gate.calls == [("revoke", AsyncActiveReason.PULSE_COOLDOWN)]
    decision = node._sn_pending_state["decision"]
    assert decision.reason == AsyncActiveReason.PULSE_COOLDOWN
    assert (decision.epoch_before, decision.epoch_after) == (7, 8)
    assert decision.certificate_snapshot == ()
    assert not node._sn_pending_state["authorized"]
    assert not node._sn_one_shot_cooldown_pending

    node._publish_handoff_state = lambda *args: None
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_command_steering_limit = lambda drive: drive
    returned = node.apply_predictive_shield(_scan(), (), command)

    assert returned.drive.steering_angle == pytest.approx(0.087)
    assert len(worker.submitted) == 1
    assert len(worker.bound) == 1
    submitted_job = worker.submitted[0]
    held = worker.bound[0][1]
    assert submitted_job.authorization_epoch == 8
    assert submitted_job.previous_steering_rad == pytest.approx(0.087)
    assert held.final_steering_rad == pytest.approx(0.087)


@pytest.mark.parametrize(
    ("negative_kind", "expected_reason", "expected_call"),
    (
        (
            "parent_negative",
            AsyncActiveReason.PARENT_NEGATIVE,
            ("revoke", AsyncActiveReason.PARENT_NEGATIVE),
        ),
        (
            "scan_stale",
            AsyncActiveReason.CURRENT_SCAN_STALE,
            ("revoke", AsyncActiveReason.CURRENT_SCAN_STALE),
        ),
        (
            "worker_fault",
            AsyncActiveReason.WORKER_FAULT,
            ("fault",),
        ),
    ),
)
def test_current_negative_has_priority_over_and_consumes_one_shot_cooldown(
    monkeypatch, negative_kind, expected_reason, expected_call
):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node._sn_one_shot_enabled = True
    node._sn_one_shot_cooldown_pending = True
    if negative_kind == "parent_negative":
        node.Follow = True
    elif negative_kind == "scan_stale":
        node.selected_control_scan_receipt_stamp_ns = 1_000_000_000
    elif negative_kind == "worker_fault":
        node._harvest_worker = lambda: SimpleNamespace(valid=False)

    parent_calls = []

    def parent(_instance, _data, _ranges, drive):
        parent_calls.append(True)
        drive.drive.steering_angle = 0.091
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_adaptive_speed_schedule", parent
    )
    returned = node.apply_adaptive_speed_schedule(
        _scan(), (4.0,) * 181, _drive(0.10, 1.8)
    )

    assert parent_calls == [True]
    assert returned.drive.steering_angle == pytest.approx(0.091)
    assert gate.calls == [expected_call]
    assert node._sn_pending_state["decision"].reason == expected_reason
    assert not node._sn_one_shot_cooldown_pending


def test_schema14_build_fault_revokes_and_stops_same_frame(monkeypatch):
    gate = _Gate()
    node = _bare_node(gate=gate)
    worker = _Worker()
    node._sn_worker = worker
    node.sn_lptg_enabled = False
    node._sn_one_shot_enabled = True
    node._sn_pending_state = {
        "authorized": True,
        "candidate": 0.123,
        "decision": _decision(
            AsyncActiveReason.AUTHORIZED, authorized=True, candidate=0.123
        ),
        "base": 0.10,
        "prior_stamp": 1,
        "prior_steering": 0.10,
        "submission_eligible": False,
        "harvest": SimpleNamespace(valid=True),
        "math_published": False,
    }
    node._build_schema14_message = lambda _harvest: (_ for _ in ()).throw(
        RuntimeError("malformed math state")
    )
    node.get_logger = lambda: SimpleNamespace(error=lambda _message: None)
    rebound = []
    node._rebind_parent_steering_history = lambda *args: rebound.append(args)
    published = []
    node._publish_handoff_state = lambda *args: published.append(args)
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_command_steering_limit = lambda drive: drive

    returned = node.apply_predictive_shield(
        _scan(), (), _drive(steering=0.123, speed=1.8)
    )

    assert returned.drive.steering_angle == 0.0
    assert returned.drive.speed == 0.0
    assert worker.disabled
    assert gate.calls == [("fault",)]
    assert gate.authorization_epoch == node.sn_lptg_revoked_count == 1
    assert node.sn_lptg_invalid_result_count == 1
    assert node.sn_lptg_applied_count == 0
    assert rebound[-1][0] == 0.0
    state = published[0][0]
    assert not state["authorized"]
    assert not state["math_published"]
    assert state["decision"].reason == AsyncActiveReason.WORKER_FAULT
    assert not node._sn_one_shot_cooldown_pending


def test_worker_start_fault_advances_epoch_only_once(monkeypatch):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node._sn_worker_start_fault = True
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, _drive())
    assert gate.authorization_epoch == 1
    node.apply_adaptive_speed_schedule(_scan(), (4.0,) * 181, _drive())
    assert gate.authorization_epoch == 1
    assert node.sn_lptg_revoked_count == 1
    assert gate.calls[0] == ("fault",)
    assert gate.calls[1][0] == "absence"


def test_next_job_binds_base_before_candidate_previous_after_shield_and_speed_tail():
    node = _bare_node()
    state = {
        "live": SnLptgDueFrameContext(
            authorization_epoch=0, frame_sequence=11, evidence_sequence=11,
            selected_gap_index=88, selected_is_latest=True,
            source_stamp_ns=1_090_000_000, receipt_stamp_ns=1_100_000_000,
            handoff_stamp_ns=1_110_000_000, handoff_monotonic_ns=1,
            base_steering_rad=0.101, target_heading_rad=0.102,
            previous_final_steering_rad=0.10, input_parent_speed_mps=2.0,
            measured_speed_mps=1.9, parent_evaluated=False,
            parent_candidate_valid=True, parent_recovery=False,
            steering_after_parent_rad=0.101, parent_final_speed_mps=2.0,
            negative_evidence=False,
            allowed_steering_interval_rad=(-0.22, 0.22),
        ),
        "data": _scan(),
        "raw_ranges": (4.0,) * 181,
        "base": 0.101,
        "target": 0.102,
        "parent_speed": 2.0,
        "input_speed": 3.0,
        "measured": 1.9,
    }
    job, held = node._make_next_job(state, 0.123, 2.0, 1_110_000_000)
    assert held.base_steering_rad == pytest.approx(0.101)
    assert held.final_steering_rad == pytest.approx(0.123)
    assert job.base_steering_rad == pytest.approx(0.101)
    assert job.previous_steering_rad == pytest.approx(0.123)
    assert job.receipt_age_s == pytest.approx(0.035)
    expected_upper = 3.0 + job.config.longitudinal_accel_mps2 * 0.05
    assert held.certified_speed_upper_mps == pytest.approx(expected_upper)
    assert job.parent_speed_mps == pytest.approx(expected_upper)
    assert job.measured_speed_mps == pytest.approx(expected_upper)


def test_missing_measured_speed_uses_hardware_ceiling_not_lowered_command():
    node = _bare_node()
    node.last_odom_pose = None
    node.last_odom_stamp_ns = None
    node.current_measured_speed = lambda: None
    assert node._measured_speed(1.2) == pytest.approx(
        node.sn_lptg_config.hardware_max_speed_mps
    )


def test_no_result_frame_clears_previous_harvest_speed_evidence():
    node = _bare_node()
    node._sn_harvest_parent_speed = 1.8
    node._sn_harvest_input_speed = 2.0
    node._sn_harvest_math_context = object()
    assert AsyncActiveSnLptgMaplessRhNode._harvest_worker(node) is None
    assert node._sn_harvest_parent_speed is None
    assert node._sn_harvest_input_speed is None
    assert node._sn_harvest_math_context is None


def test_fresh_raw_odometry_bounds_ewma_and_observation_age():
    node = _bare_node()
    node.last_odom_pose = (0.0, 0.0, 0.0, 2.4)
    node.last_odom_stamp_ns = 1_100_000_000
    node.current_measured_speed = lambda: 1.5
    expected = 2.4 + node.sn_lptg_config.longitudinal_accel_mps2 * 0.01
    assert node._measured_speed(1.2) == pytest.approx(expected)


def test_final_shield_mismatch_keeps_shield_output_and_rebinds_history(
    monkeypatch,
):
    gate = _Gate()
    node = _bare_node(gate=gate)
    node.sn_lptg_enabled = False
    node._sn_one_shot_enabled = True
    node._sn_pending_state = {
        "authorized": True,
        "candidate": 0.123,
        "decision": _decision(
            AsyncActiveReason.AUTHORIZED, authorized=True, candidate=0.123
        ),
        "base": 0.101,
        "prior_stamp": 1_050_000_000,
        "prior_steering": 0.10,
        "submission_eligible": True,
        "live": SimpleNamespace(
            parent_evaluated=False,
            parent_candidate_valid=True,
            parent_recovery=False,
        ),
    }
    node._publish_handoff_state = lambda *args: None
    rebound = []
    node._rebind_parent_steering_history = lambda *args: rebound.append(args)

    def shield(_self, _data, _ranges, drive):
        drive.drive.steering_angle = 0.08
        drive.drive.speed = 1.4
        return drive

    monkeypatch.setattr(
        ContinuousMaplessRhNode, "apply_predictive_shield", shield
    )
    node.apply_command_steering_limit = lambda drive: drive
    returned = node.apply_predictive_shield(_scan(), (), _drive(0.123, 1.8))
    assert returned.drive.steering_angle == pytest.approx(0.08)
    assert returned.drive.speed == pytest.approx(1.4)
    assert gate.calls[-1] == ("revoke", AsyncActiveReason.FINAL_MISMATCH)
    assert gate.last_decision.certificate_snapshot == ()
    assert rebound[0][0] == pytest.approx(0.08)
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1
    assert not node._sn_one_shot_cooldown_pending


def test_final_frame_submits_and_binds_only_after_shield(monkeypatch):
    node = _bare_node()
    worker = _Worker()
    node._sn_worker = worker
    node._sn_pending_state = {
        "authorized": False,
        "candidate": 0.10,
        "decision": _decision(AsyncActiveReason.NO_RESULT),
        "base": 0.10,
        "prior_stamp": 1,
        "prior_steering": 0.10,
        "parent_speed": 1.8,
        "input_speed": 2.0,
        "submission_eligible": True,
        "live": SimpleNamespace(
            parent_evaluated=False,
            parent_candidate_valid=True,
            parent_recovery=False,
        ),
    }
    node._publish_handoff_state = lambda *args: None
    job = object()
    held = SimpleNamespace(
        frame_sequence=11,
        base_steering_rad=0.10,
        evidence_sequence=11,
        selected_gap_index=88,
        selected_is_latest=True,
    )
    node._make_next_job = lambda *args: (job, held)
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_command_steering_limit = lambda drive: drive
    node.apply_predictive_shield(_scan(), (), _drive())
    assert worker.submitted == [job]
    assert worker.bound == [(job, held)]
    assert node._sn_submission_parent_speed == pytest.approx(1.8)
    assert node._sn_submission_input_speed == pytest.approx(2.0)


def test_submit_fault_revokes_once_disables_worker_and_reports_no_submission(
    monkeypatch,
):
    class _SubmitFaultWorker(_Worker):
        def submit(self, job):
            self.disabled = True
            return False, "submit_fault"

    gate = _Gate()
    node = _bare_node(gate=gate)
    node._sn_worker = _SubmitFaultWorker()
    node._sn_pending_state = {
        "authorized": False,
        "candidate": 0.10,
        "decision": _decision(AsyncActiveReason.NO_RESULT),
        "base": 0.10,
        "prior_stamp": 1,
        "prior_steering": 0.10,
        "parent_speed": 1.8,
        "submission_eligible": True,
    }
    observed = []
    node._publish_handoff_state = lambda *args: observed.append(args)
    node._make_next_job = lambda *args: (object(), object())
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        lambda _self, _data, _ranges, drive: drive,
    )
    node.apply_command_steering_limit = lambda drive: drive
    node.apply_predictive_shield(_scan(), (), _drive())
    assert gate.calls[-1] == ("fault",)
    assert gate.authorization_epoch == 1
    assert node._sn_worker.disabled
    assert node.sn_lptg_invalid_result_count == 1
    assert observed[0][-2] is False
    assert observed[0][-1] is None
    state = observed[0][0]
    assert state["decision"].reason == AsyncActiveReason.NO_RESULT
    assert state["post_submit_fault"]
    assert state["post_submit_decision"].reason == AsyncActiveReason.WORKER_FAULT
    assert node.sn_lptg_revoked_count == gate.authorization_epoch == 1


def test_schema15_is_one_finite_fixed_record_with_raw_speed_and_exact_time_limbs():
    node = _bare_node()
    node.sn_lptg_handoff_state_pub = _Publisher()
    live = SnLptgDueFrameContext(
        authorization_epoch=0, frame_sequence=11, evidence_sequence=11,
        selected_gap_index=88, selected_is_latest=True,
        source_stamp_ns=1_090_000_000, receipt_stamp_ns=1_100_000_000,
        handoff_stamp_ns=1_110_000_000, handoff_monotonic_ns=1,
        base_steering_rad=0.10, target_heading_rad=0.101,
        previous_final_steering_rad=0.10, input_parent_speed_mps=1.8,
        measured_speed_mps=1.9, parent_evaluated=False,
        parent_candidate_valid=True, parent_recovery=False,
        steering_after_parent_rad=0.10, parent_final_speed_mps=1.8,
        negative_evidence=False,
        allowed_steering_interval_rad=(-0.22, 0.22),
    )
    exposure = SimpleNamespace(
        evaluated=False, state_valid=True, gate_passed=False, reason="inactive"
    )
    state = {
        "live": live, "harvest": None,
        "math_published": False,
        "decision": _decision(AsyncActiveReason.NO_RESULT),
        "base": 0.10, "candidate": 0.10, "authorized": False,
        "exposure": exposure, "harvest_parent_speed": None,
        "harvest_input_speed": None,
        "drive_msg": _drive(),
    }
    node._publish_handoff_state(state, 0.10, 1.8, False, False, False)
    assert len(node.sn_lptg_handoff_state_pub.messages) == 1
    values = node.sn_lptg_handoff_state_pub.messages[0].data
    assert len(values) == HANDOFF_STATE_FIELD_COUNT
    assert all(math.isfinite(float(value)) for value in values)
    assert values[HANDOFF_FIELD["schema"]] == 15.0
    assert values[HANDOFF_FIELD["submit_parent_raw"]] == -1.0
    assert values[HANDOFF_FIELD["certified_speed_upper"]] == -1.0
    assert values[HANDOFF_FIELD["live_source_w0"]] >= 0.0
    assert values[HANDOFF_FIELD["applied"]] == 0.0


def test_single_certificate_occupies_cert1_and_revoke_snapshot_is_not_mirrored():
    node = _bare_node()
    node.sn_lptg_handoff_state_pub = _Publisher()
    certificate = SnLptgCertificateSnapshot(
        evidence_sequence=10,
        candidate_steering_rad=0.123,
        residual_sign=1,
        handoff_stamp_ns=1_105_000_000,
    )
    decision = _decision(
        AsyncActiveReason.NO_RESULT,
        confirmation=1,
        snapshot=(certificate,),
    )
    live = SnLptgDueFrameContext(
        authorization_epoch=0, frame_sequence=11, evidence_sequence=11,
        selected_gap_index=88, selected_is_latest=True,
        source_stamp_ns=1_090_000_000, receipt_stamp_ns=1_100_000_000,
        handoff_stamp_ns=1_110_000_000, handoff_monotonic_ns=1,
        base_steering_rad=0.10, target_heading_rad=0.101,
        previous_final_steering_rad=0.10, input_parent_speed_mps=1.8,
        measured_speed_mps=1.9, parent_evaluated=False,
        parent_candidate_valid=True, parent_recovery=False,
        steering_after_parent_rad=0.10, parent_final_speed_mps=1.8,
        negative_evidence=False,
        allowed_steering_interval_rad=(-0.22, 0.22),
    )
    state = {
        "live": live, "harvest": None, "math_published": False,
        "decision": decision, "base": 0.10, "candidate": 0.10,
        "authorized": False,
        "exposure": SimpleNamespace(
            evaluated=False, state_valid=True, gate_passed=False,
            reason="inactive",
        ),
        "harvest_parent_speed": None, "harvest_input_speed": None,
        "drive_msg": _drive(),
    }
    node._publish_handoff_state(state, 0.10, 1.8, False, False, False)
    values = node.sn_lptg_handoff_state_pub.messages[0].data
    assert values[HANDOFF_FIELD["cert1_evidence"]] == 10.0
    assert values[HANDOFF_FIELD["cert1_candidate"]] == pytest.approx(0.123)
    assert values[HANDOFF_FIELD["cert1_residual_sign"]] == 1.0
    assert values[HANDOFF_FIELD["cert1_handoff_w0"]] > 0.0
    assert values[HANDOFF_FIELD["cert2_evidence"]] == -1.0
    assert values[HANDOFF_FIELD["cert2_candidate"]] == -1.0
