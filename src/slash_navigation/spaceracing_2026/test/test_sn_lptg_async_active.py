"""Pure tests for held-frame to next-due SN-LPTG authorization."""

from dataclasses import FrozenInstanceError, replace
import math
import multiprocessing
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.sn_lptg import (  # noqa: E402
    SnLptgArcEvaluation,
    SnLptgConfig,
    SnLptgDecision,
)
import spaceracing_2026.sn_lptg_async_active as active_module  # noqa: E402
from spaceracing_2026.sn_lptg_async_active import (  # noqa: E402
    AsyncActiveReason,
    SnLptgAsyncActiveDirectWorker,
    SnLptgAsyncActiveSingleFlightWorker,
    SnLptgAsyncActiveGate,
    SnLptgAsyncActiveLimits,
    SnLptgCertificateSnapshot,
    SnLptgDueFrameContext,
    SnLptgHeldFrameContext,
    charged_receipt_age_s,
    compact_sn_lptg_shadow_result,
    run_sn_lptg_async_active_job,
)
from spaceracing_2026.sn_lptg_shadow import (  # noqa: E402
    SnLptgShadowJob,
    SnLptgShadowResult,
)


def _arc(candidate_id, steering, valid=True):
    return SnLptgArcEvaluation(
        candidate_id=candidate_id,
        steering_rad=steering,
        valid=valid,
        reason="ok" if valid else "collision",
        passage_time_s=1.0,
        gate_arc_length_m=1.5,
        gate_progress_m=1.5,
        minimum_clearance_m=0.10,
        minimum_lateral_speed_mps=2.0,
        minimum_braking_speed_mps=2.0,
        minimum_reachable_speed_mps=2.0,
        trajectory_vehicle_m=(),
        clearance_profile_m=(),
        speed_profile_mps=(),
    )


def _held(**overrides):
    values = dict(
        frame_sequence=10,
        evidence_sequence=100,
        selected_gap_index=90,
        selected_is_latest=False,
        source_stamp_ns=1_000_000_000,
        receipt_stamp_ns=1_001_000_000,
        submit_stamp_ns=1_006_000_000,
        submit_monotonic_ns=2_000_000_000,
        actual_receipt_age_s=0.005,
        base_steering_rad=0.100,
        final_steering_rad=0.100,
        target_heading_rad=0.120,
        final_speed_mps=2.000,
        measured_speed_mps=1.900,
        certified_speed_upper_mps=2.000,
        negative_evidence=False,
    )
    values.update(overrides)
    return SnLptgHeldFrameContext(**values)


def _job(held=None, **overrides):
    context = held or _held()
    values = dict(
        authorization_epoch=0,
        evidence_sequence=context.evidence_sequence,
        selected_gap_index=context.selected_gap_index,
        selected_is_latest=context.selected_is_latest,
        source_stamp_ns=context.source_stamp_ns,
        receipt_stamp_ns=context.receipt_stamp_ns,
        submit_stamp_ns=context.submit_stamp_ns,
        ranges=(math.inf,) * 181,
        angle_min_rad=-math.pi / 2.0,
        angle_increment_rad=math.pi / 180.0,
        range_min_m=0.05,
        range_max_m=12.0,
        receipt_age_s=charged_receipt_age_s(context.actual_receipt_age_s),
        base_steering_rad=context.base_steering_rad,
        target_heading_rad=context.target_heading_rad,
        previous_steering_rad=context.final_steering_rad,
        parent_speed_mps=context.certified_speed_upper_mps,
        measured_speed_mps=context.certified_speed_upper_mps,
        negative_evidence=context.negative_evidence,
        allowed_steering_interval_rad=(-0.22, 0.22),
        config=SnLptgConfig(compute_budget_ms=15.0),
    )
    values.update(overrides)
    return SnLptgShadowJob(**values)


def _decision(job, candidate=None, admitted=True):
    selected = (
        job.base_steering_rad + 0.010
        if candidate is None
        else float(candidate)
    )
    residual = selected - job.base_steering_rad
    evaluations = (
        _arc(0, job.base_steering_rad),
        _arc(1, job.base_steering_rad - 0.0175),
        _arc(2, job.base_steering_rad + 0.0175),
        _arc(3, selected, valid=admitted),
    )
    return SnLptgDecision(
        selected_steering_rad=selected if admitted else job.base_steering_rad,
        selected_speed_mps=job.parent_speed_mps,
        proposed_steering_rad=selected,
        proposed_residual_rad=residual,
        admitted=admitted,
        reason="selected_sn_lptg" if admitted else "robust_time_gate",
        common_gate_distance_m=1.8,
        target_heading_rad=job.target_heading_rad,
        time_gradient_s_per_rad=-0.5,
        predicted_time_gain_s=0.010,
        required_time_gain_s=0.002,
        compute_time_ms=3.0,
        source_stamp_ns=job.source_stamp_ns,
        receipt_stamp_ns=job.receipt_stamp_ns,
        scan_age_s=job.receipt_age_s,
        evaluations=evaluations,
        terminal_reentry_gate_passed=admitted,
        rollout_evaluation_count=4,
    )


def _result(job, candidate=None, admitted=True, **overrides):
    values = dict(
        authorization_epoch=job.authorization_epoch,
        evidence_sequence=job.evidence_sequence,
        selected_gap_index=job.selected_gap_index,
        selected_is_latest=job.selected_is_latest,
        source_stamp_ns=job.source_stamp_ns,
        receipt_stamp_ns=job.receipt_stamp_ns,
        submit_stamp_ns=job.submit_stamp_ns,
        base_steering_rad=job.base_steering_rad,
        target_heading_rad=job.target_heading_rad,
        previous_steering_rad=job.previous_steering_rad,
        parent_speed_mps=job.parent_speed_mps,
        measured_speed_mps=job.measured_speed_mps,
        worker_started_ns=2_001_000_000,
        worker_finished_ns=2_006_000_000,
        scan_prepare_time_ms=1.0,
        evaluation_time_ms=4.0,
        worker_runtime_ms=5.0,
        prepared_scan_valid=True,
        informed_beam_count=181,
        decision=_decision(job, candidate=candidate, admitted=admitted),
    )
    values.update(overrides)
    return SnLptgShadowResult(**values)


def _live(**overrides):
    values = dict(
        authorization_epoch=0,
        frame_sequence=11,
        evidence_sequence=101,
        selected_gap_index=90,
        selected_is_latest=False,
        source_stamp_ns=1_020_000_000,
        receipt_stamp_ns=1_021_000_000,
        handoff_stamp_ns=1_040_000_000,
        handoff_monotonic_ns=2_010_000_000,
        base_steering_rad=0.101,
        target_heading_rad=0.121,
        previous_final_steering_rad=0.100,
        input_parent_speed_mps=2.0005,
        measured_speed_mps=2.0005,
        parent_evaluated=True,
        parent_candidate_valid=True,
        parent_recovery=False,
        steering_after_parent_rad=0.101,
        parent_final_speed_mps=2.005,
        negative_evidence=False,
        allowed_steering_interval_rad=(-0.22, 0.22),
    )
    values.update(overrides)
    return SnLptgDueFrameContext(**values)


def _certificate(gate, *, held=None, job=None, result=None, live=None):
    held = held or _held()
    job = job or _job(held, authorization_epoch=gate.authorization_epoch)
    result = result or _result(job)
    live = live or _live(authorization_epoch=gate.authorization_epoch)
    return gate.evaluate(job, result, held, live)


class _Future:
    def done(self):
        return False


class _Executor:
    def __init__(self):
        self.calls = []

    def submit(self, function, job):
        self.calls.append((function, job))
        return _Future()


class _DirectConnection:
    def __init__(self, received=()):
        self.received = list(received)
        self.sent = []
        self.closed = False

    def poll(self):
        return bool(self.received)

    def recv(self):
        return self.received.pop(0)

    def send(self, message):
        self.sent.append(message)

    def close(self):
        self.closed = True


class _DirectProcess:
    def __init__(self, alive=True):
        self.alive = bool(alive)
        self.join_calls = []
        self.terminate_calls = 0

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.join_calls.append(timeout)
        self.alive = False

    def terminate(self):
        self.terminate_calls += 1
        self.alive = False


def test_direct_worker_is_ready_single_flight_and_identity_bound():
    job = _job()
    context = _held()
    result = _result(job)
    connection = _DirectConnection((("ready", None),))
    process = _DirectProcess()
    worker = SnLptgAsyncActiveDirectWorker(connection, process)

    assert worker.poll_ready()
    assert worker.ready
    assert worker.submit(job) == (True, "submitted")
    assert worker.submit(job) == (False, "worker_busy")
    assert worker.bind_context(job, context)
    connection.received.append(("result", result))
    harvested = worker.harvest()

    assert harvested.valid
    assert harvested.job is job
    assert harvested.context is context
    assert harvested.result is result
    assert not worker.in_flight
    assert worker.submitted_count == worker.completed_count == 1
    assert worker.busy_drop_count == 1
    assert connection.sent[0] == ("job", job)

    worker.shutdown()
    assert connection.sent[-1] == ("shutdown", None)
    assert connection.closed
    assert process.terminate_calls == 0


def test_direct_worker_fails_closed_on_bad_protocol_and_result_identity():
    connection = _DirectConnection((("unexpected", None),))
    worker = SnLptgAsyncActiveDirectWorker(connection, _DirectProcess())
    assert not worker.poll_ready()
    assert worker.disabled
    assert worker.fault_count == 1

    job = _job()
    mismatch = replace(_result(job), evidence_sequence=job.evidence_sequence + 1)
    connection = _DirectConnection((("ready", None),))
    worker = SnLptgAsyncActiveDirectWorker(connection, _DirectProcess())
    assert worker.poll_ready()
    assert worker.submit(job) == (True, "submitted")
    assert worker.bind_context(job, _held())
    connection.received.append(("result", mismatch))
    harvested = worker.harvest()
    assert not harvested.valid
    assert harvested.fault_reason == "result_identity_mismatch"
    assert worker.disabled


def test_direct_worker_reports_child_death_without_reusing_old_context():
    job = _job()
    connection = _DirectConnection((("ready", None),))
    process = _DirectProcess()
    worker = SnLptgAsyncActiveDirectWorker(connection, process)
    assert worker.poll_ready()
    assert worker.submit(job) == (True, "submitted")
    assert worker.bind_context(job, _held())
    process.alive = False

    harvested = worker.harvest()
    assert not harvested.valid
    assert harvested.fault_reason == "worker_exception"
    assert worker.disabled
    assert not worker.in_flight


def test_direct_worker_spawn_roundtrip_is_nonblocking_and_compact():
    worker = SnLptgAsyncActiveDirectWorker.start(
        multiprocessing.get_context("spawn")
    )
    try:
        ready_deadline = time.monotonic() + 20.0
        while not worker.poll_ready() and time.monotonic() < ready_deadline:
            time.sleep(0.01)
        assert worker.ready

        job = _job()
        assert worker.submit(job) == (True, "submitted")
        context = _held()
        assert worker.bind_context(job, context)
        assert worker.harvest() is None

        result_deadline = time.monotonic() + 5.0
        harvested = None
        while harvested is None and time.monotonic() < result_deadline:
            time.sleep(0.002)
            harvested = worker.harvest()
        assert harvested is not None and harvested.valid
        assert harvested.context is context
        assert harvested.result.control_identity == job.control_identity
        assert all(
            getattr(evaluation, name).size == 0
            for evaluation in harvested.result.decision.evaluations
            for name in (
                "trajectory_vehicle_m",
                "clearance_profile_m",
                "speed_profile_mps",
            )
        )
    finally:
        worker.shutdown()


def test_active_worker_submits_compact_v12_job_without_changing_v11_worker():
    executor = _Executor()
    worker = SnLptgAsyncActiveSingleFlightWorker(executor)
    job = _job()

    assert worker.submit(job) == (True, "submitted")
    assert executor.calls == [(run_sn_lptg_async_active_job, job)]
    assert worker.in_flight


def test_compact_worker_payload_preserves_audit_scalars_and_drops_profiles():
    job = _job()
    original = _result(job)
    evaluations = []
    for evaluation in original.decision.evaluations:
        evaluations.append(replace(
            evaluation,
            trajectory_vehicle_m=np.ones((96, 3), dtype=np.float64),
            clearance_profile_m=np.ones(96, dtype=np.float64),
            speed_profile_mps=np.ones(96, dtype=np.float64),
        ))
    original = replace(
        original,
        decision=replace(original.decision, evaluations=tuple(evaluations)),
    )

    compact = compact_sn_lptg_shadow_result(
        original, finished_ns=2_006_250_000
    )

    assert compact.control_identity == original.control_identity
    assert compact.decision.selected_steering_rad == (
        original.decision.selected_steering_rad
    )
    assert compact.decision.predicted_time_gain_s == (
        original.decision.predicted_time_gain_s
    )
    assert compact.worker_runtime_ms == pytest.approx(5.25)
    assert compact.evaluation_time_ms == pytest.approx(4.25)
    assert compact.decision.compute_time_ms == pytest.approx(5.25)
    assert all(
        evaluation.trajectory_vehicle_m.shape == (0, 3)
        and evaluation.clearance_profile_m.shape == (0,)
        and evaluation.speed_profile_mps.shape == (0,)
        and not evaluation.trajectory_vehicle_m.flags.writeable
        for evaluation in compact.decision.evaluations
    )
    assert original.decision.evaluations[0].trajectory_vehicle_m.shape == (
        96, 3
    )
    assert len(pickle.dumps(compact)) < 0.20 * len(pickle.dumps(original))


def test_compaction_time_is_charged_and_revokes_admitted_deadline(monkeypatch):
    job = _job(config=SnLptgConfig(compute_budget_ms=15.0))
    original = _result(
        job,
        worker_started_ns=2_000_000_000,
        worker_finished_ns=2_014_900_000,
        scan_prepare_time_ms=1.0,
        evaluation_time_ms=13.9,
        worker_runtime_ms=14.9,
    )
    monkeypatch.setattr(
        active_module, "run_sn_lptg_shadow_job", lambda observed: original
    )
    monkeypatch.setattr(
        active_module.time, "perf_counter_ns", lambda: 2_015_100_000
    )

    compact = run_sn_lptg_async_active_job(job)

    assert compact.worker_runtime_ms == pytest.approx(15.1)
    assert compact.decision.compute_time_ms == pytest.approx(15.1)
    assert not compact.decision.admitted
    assert compact.decision.reason == "compute_deadline"
    assert compact.decision.selected_steering_rad == job.base_steering_rad
    assert compact.decision.selected_speed_mps == job.parent_speed_mps


def test_limits_and_contexts_are_immutable_and_latency_is_fully_charged():
    limits = SnLptgAsyncActiveLimits()
    assert limits.compute_budget_ms == 15.0
    assert limits.maximum_handoff_age_ms == 50.0
    assert limits.maximum_current_scan_age_ms == 50.0
    assert limits.minimum_charged_receipt_age_s == pytest.approx(0.035)
    assert charged_receipt_age_s(0.005) == pytest.approx(0.035)
    assert charged_receipt_age_s(0.042) == pytest.approx(0.042)
    with pytest.raises(ValueError):
        charged_receipt_age_s(-0.001)
    with pytest.raises(ValueError):
        SnLptgAsyncActiveLimits(compute_budget_ms=14.0)
    with pytest.raises(ValueError):
        SnLptgAsyncActiveLimits(maximum_current_scan_age_ms=49.0)
    with pytest.raises(FrozenInstanceError):
        _held().frame_sequence = 12


def test_false_latest_flag_is_valid_when_job_and_live_match():
    gate = SnLptgAsyncActiveGate()
    decision = _certificate(gate)
    assert decision.reason == AsyncActiveReason.AWAITING_CONFIRMATION
    assert decision.identity_valid
    assert decision.confirmation_count == 1
    assert decision.cert1_seq == 100
    assert decision.cert2_seq == -1
    assert decision.confirmation_span_ms == pytest.approx(-1.0)
    assert gate.cert1_seq == 100
    assert gate.cert2_seq == -1
    assert gate.confirmation_span_ms == pytest.approx(-1.0)
    assert decision.certificate_snapshot is gate.certificate_snapshot
    assert len(decision.certificate_snapshot) == 1
    certificate = decision.certificate_snapshot[0]
    assert isinstance(certificate, SnLptgCertificateSnapshot)
    assert certificate.evidence_sequence == certificate.seq == 100
    assert certificate.candidate_steering_rad == pytest.approx(0.110)
    assert certificate.residual_sign == 1
    assert certificate.handoff_stamp_ns == 1_040_000_000


def test_two_distinct_consistent_certificates_authorize_absolute_candidate():
    gate = SnLptgAsyncActiveGate()
    first = _certificate(gate)
    held = _held(frame_sequence=12, evidence_sequence=102,
                 source_stamp_ns=1_050_000_000,
                 receipt_stamp_ns=1_051_000_000,
                 submit_stamp_ns=1_056_000_000,
                 submit_monotonic_ns=2_020_000_000,
                 final_steering_rad=0.101)
    job = _job(held, authorization_epoch=gate.authorization_epoch)
    second = gate.evaluate(
        job,
        _result(
            job,
            candidate=0.112,
            worker_started_ns=2_021_000_000,
            worker_finished_ns=2_026_000_000,
        ),
        held,
        _live(
            authorization_epoch=gate.authorization_epoch,
            frame_sequence=13,
            evidence_sequence=103,
            source_stamp_ns=1_070_000_000,
            receipt_stamp_ns=1_071_000_000,
            handoff_stamp_ns=1_090_000_000,
            handoff_monotonic_ns=2_030_000_000,
            base_steering_rad=0.102,
            target_heading_rad=0.121,
            previous_final_steering_rad=0.101,
            steering_after_parent_rad=0.102,
        ),
    )

    assert first.authorized is False
    assert second.authorized is True
    assert second.reason == AsyncActiveReason.AUTHORIZED
    assert second.candidate_steering_rad == pytest.approx(0.112)
    assert second.confirmation_count == 2
    assert second.cert1_seq == 100
    assert second.cert2_seq == 102
    assert second.confirmation_span_ms == pytest.approx(50.0)
    assert second.certificate_snapshot is gate.certificate_snapshot
    sequences = tuple(
        item.evidence_sequence for item in second.certificate_snapshot
    )
    assert sequences == (100, 102)
    assert tuple(item.candidate_steering_rad
                 for item in second.certificate_snapshot) == pytest.approx(
        (0.110, 0.112)
    )
    residual_signs = tuple(
        item.residual_sign for item in second.certificate_snapshot
    )
    assert residual_signs == (1, 1)
    assert tuple(item.handoff_stamp_ns
                 for item in second.certificate_snapshot) == (
        1_040_000_000,
        1_090_000_000,
    )
    assert gate.authorization_epoch == 0


def test_each_later_consistent_certificate_remains_continuously_authorized():
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    previous_handoff_ns = 1_040_000_000
    for index in (1, 2):
        prior_handoff_ns = previous_handoff_ns
        frame = 10 + 2 * index
        evidence = 100 + 2 * index
        receipt = previous_handoff_ns + 1_000_000
        held = _held(
            frame_sequence=frame,
            evidence_sequence=evidence,
            source_stamp_ns=receipt - 1_000_000,
            receipt_stamp_ns=receipt,
            submit_stamp_ns=receipt + 5_000_000,
            submit_monotonic_ns=2_000_000_000 + 20_000_000 * index,
            base_steering_rad=0.100 + 0.001 * index,
            final_steering_rad=0.100 + 0.001 * index,
        )
        job = _job(held)
        finish = held.submit_monotonic_ns + 6_000_000
        handoff = receipt + 39_000_000
        decision = gate.evaluate(
            job,
            _result(
                job,
                candidate=0.110 + 0.001 * index,
                worker_started_ns=held.submit_monotonic_ns + 1_000_000,
                worker_finished_ns=finish,
            ),
            held,
            _live(
                frame_sequence=frame + 1,
                evidence_sequence=evidence + 1,
                source_stamp_ns=receipt + 20_000_000,
                receipt_stamp_ns=receipt + 21_000_000,
                handoff_stamp_ns=handoff,
                handoff_monotonic_ns=finish + 4_000_000,
                base_steering_rad=held.base_steering_rad + 0.001,
                target_heading_rad=held.target_heading_rad + 0.001,
                previous_final_steering_rad=held.final_steering_rad,
                steering_after_parent_rad=held.base_steering_rad + 0.001,
            ),
        )
        previous_handoff_ns = handoff
        assert decision.authorized is True
        assert decision.reason == AsyncActiveReason.AUTHORIZED
        assert decision.confirmation_count == 2
        assert decision.cert1_seq == evidence - 2
        assert decision.cert2_seq == evidence
        assert decision.confirmation_span_ms == pytest.approx(40.0)
        assert tuple(item.evidence_sequence
                     for item in decision.certificate_snapshot) == (
            evidence - 2,
            evidence,
        )
        candidates = tuple(
            item.candidate_steering_rad
            for item in decision.certificate_snapshot
        )
        assert candidates == pytest.approx(
            (0.109 + 0.001 * index, 0.110 + 0.001 * index)
        )
        assert tuple(item.handoff_stamp_ns
                     for item in decision.certificate_snapshot) == (
            prior_handoff_ns,
            handoff,
        )


@pytest.mark.parametrize(
    "reason",
    (
        AsyncActiveReason.NO_RESULT,
        AsyncActiveReason.WORKER_BUSY,
        AsyncActiveReason.WORKER_WARMING,
    ),
)
def test_scheduler_absence_preserves_positive_credit(reason):
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    decision = gate.observe_no_result(reason)
    assert decision.reason == reason
    assert decision.confirmation_count == 1
    assert decision.cert1_seq == 100
    assert decision.cert2_seq == -1
    assert decision.confirmation_span_ms == pytest.approx(-1.0)
    assert decision.certificate_snapshot is gate.certificate_snapshot
    assert len(decision.certificate_snapshot) == 1
    assert decision.epoch_before == decision.epoch_after == 0


def test_worker_fault_advances_epoch_and_clears_credit():
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    decision = gate.observe_fault()
    assert decision.reason == AsyncActiveReason.WORKER_FAULT
    assert decision.epoch_before == 0
    assert decision.epoch_after == 1
    assert decision.confirmation_count == 0
    assert decision.cert1_seq == -1
    assert decision.cert2_seq == -1
    assert decision.confirmation_span_ms == pytest.approx(-1.0)
    assert decision.certificate_snapshot == ()
    assert gate.certificate_snapshot == ()


@pytest.mark.parametrize(
    "job_change,result_change,expected",
    (
        ({"authorization_epoch": 9}, {}, AsyncActiveReason.EPOCH_MISMATCH),
        (
            {"receipt_age_s": 0.034},
            {},
            AsyncActiveReason.INVALID_JOB_BINDING,
        ),
        (
            {"base_steering_rad": 0.11},
            {},
            AsyncActiveReason.INVALID_JOB_BINDING,
        ),
        (
            {},
            {"evidence_sequence": 999},
            AsyncActiveReason.RESULT_IDENTITY_MISMATCH,
        ),
        (
            {},
            {"prepared_scan_valid": False},
            AsyncActiveReason.RESULT_IDENTITY_MISMATCH,
        ),
    ),
)
def test_job_and_result_echo_mismatches_fail_closed(
    job_change, result_change, expected
):
    gate = SnLptgAsyncActiveGate()
    held = _held()
    job = _job(held, **job_change)
    result = _result(job, **result_change)
    decision = gate.evaluate(job, result, held, _live())
    assert decision.reason == expected
    assert decision.epoch_after == 1
    assert gate.confirmation_count == 0


def test_certified_speed_upper_must_cover_raw_submit_speeds():
    gate = SnLptgAsyncActiveGate()
    held = _held(
        final_speed_mps=2.0,
        measured_speed_mps=2.1,
        certified_speed_upper_mps=2.0,
    )
    job = _job(held)
    decision = gate.evaluate(job, _result(job), held, _live())
    assert decision.reason == AsyncActiveReason.INVALID_JOB_BINDING
    assert decision.epoch_after == 1


@pytest.mark.parametrize(
    "result_change,live_change,expected",
    (
        (
            {
                "worker_finished_ns": 2_016_001_000,
                "scan_prepare_time_ms": 1.0,
                "evaluation_time_ms": 14.001,
                "worker_runtime_ms": 15.001,
            },
            {"handoff_monotonic_ns": 2_020_000_000},
            AsyncActiveReason.WORKER_DEADLINE,
        ),
        (
            {},
            {"handoff_stamp_ns": 1_052_000_000},
            AsyncActiveReason.STALE_HANDOFF,
        ),
        ({}, {"frame_sequence": 12}, AsyncActiveReason.FRAME_MISMATCH),
        (
            {},
            {"evidence_sequence": 102},
            AsyncActiveReason.EVIDENCE_MISMATCH,
        ),
        (
            {},
            {"source_stamp_ns": 999_000_000},
            AsyncActiveReason.STAMP_MISMATCH,
        ),
        ({}, {"selected_is_latest": True}, AsyncActiveReason.LATEST_MISMATCH),
        ({}, {"selected_gap_index": 91}, AsyncActiveReason.GAP_MISMATCH),
    ),
)
def test_temporal_and_discrete_identity_failures_revoke(
    result_change, live_change, expected
):
    gate = SnLptgAsyncActiveGate()
    held = _held()
    job = _job(held)
    result = _result(job, **result_change)
    decision = gate.evaluate(job, result, held, _live(**live_change))
    assert decision.reason == expected
    assert decision.epoch_after == 1


@pytest.mark.parametrize(
    "live_change,expected,expected_age_ms",
    (
        (
            {"receipt_stamp_ns": 1_021_000_000,
             "handoff_stamp_ns": 1_071_001_000},
            AsyncActiveReason.CURRENT_SCAN_STALE,
            50.001,
        ),
        (
            {"receipt_stamp_ns": 1_041_000_000,
             "handoff_stamp_ns": 1_040_000_000},
            AsyncActiveReason.CURRENT_SCAN_STALE,
            -1.0,
        ),
        (
            {"handoff_stamp_ns": math.nan},
            AsyncActiveReason.INVALID_NUMERIC,
            -1.0,
        ),
    ),
)
def test_current_scan_age_is_finite_nonnegative_and_bounded(
    live_change, expected, expected_age_ms
):
    gate = SnLptgAsyncActiveGate()
    decision = _certificate(gate, live=_live(**live_change))
    assert decision.reason == expected
    assert decision.authorized is False
    assert decision.epoch_before == 0
    assert decision.epoch_after == 1
    assert decision.confirmation_count == 0
    assert decision.cert1_seq == -1
    assert decision.cert2_seq == -1
    assert decision.confirmation_span_ms == pytest.approx(-1.0)
    assert decision.live_scan_age_ms == pytest.approx(expected_age_ms)


def test_current_scan_age_is_recorded_on_positive_decision():
    gate = SnLptgAsyncActiveGate()
    decision = _certificate(gate)
    assert decision.reason == AsyncActiveReason.AWAITING_CONFIRMATION
    assert decision.live_scan_age_ms == pytest.approx(19.0)


@pytest.mark.parametrize(
    "live_change,expected",
    (
        (
            {"previous_final_steering_rad": 0.100002},
            AsyncActiveReason.PREVIOUS_STEERING_MISMATCH,
        ),
        ({"base_steering_rad": 0.1031}, AsyncActiveReason.BASE_MISMATCH),
        ({"target_heading_rad": 0.1231}, AsyncActiveReason.TARGET_MISMATCH),
        ({"negative_evidence": True}, AsyncActiveReason.PARENT_NEGATIVE),
        (
            {"parent_candidate_valid": False},
            AsyncActiveReason.PARENT_NEGATIVE,
        ),
        ({"parent_recovery": True}, AsyncActiveReason.PARENT_NEGATIVE),
        (
            {"steering_after_parent_rad": 0.1031},
            AsyncActiveReason.PARENT_STEERING_MISMATCH,
        ),
        (
            {"input_parent_speed_mps": 2.0011},
            AsyncActiveReason.PARENT_SPEED_MISMATCH,
        ),
        (
            {"measured_speed_mps": 2.0011},
            AsyncActiveReason.MEASURED_SPEED_MISMATCH,
        ),
        (
            {"parent_final_speed_mps": 2.0061},
            AsyncActiveReason.FINAL_SPEED_MISMATCH,
        ),
        (
            {"allowed_steering_interval_rad": (-0.05, 0.105)},
            AsyncActiveReason.CANDIDATE_OUTSIDE_INTERVAL,
        ),
    ),
)
def test_live_parent_mismatch_and_negative_evidence_revoke(
    live_change, expected
):
    gate = SnLptgAsyncActiveGate()
    held = _held()
    job = _job(held)
    decision = gate.evaluate(job, _result(job), held, _live(**live_change))
    assert decision.reason == expected
    assert decision.epoch_after == 1
    assert decision.authorized is False


def test_core_fallback_is_explicit_negative_evidence_and_revokes():
    gate = SnLptgAsyncActiveGate()
    held = _held()
    job = _job(held)
    decision = gate.evaluate(job, _result(job, admitted=False), held, _live())
    assert decision.reason == AsyncActiveReason.CORE_FALLBACK
    assert decision.core_admitted is False
    assert decision.epoch_after == 1


def test_v8_div2_parent_hold_is_nonnegative_and_can_confirm():
    gate = SnLptgAsyncActiveGate()
    decision = _certificate(gate, live=_live(
        parent_evaluated=False,
        parent_candidate_valid=False,
        parent_recovery=True,
    ))
    assert decision.reason == AsyncActiveReason.AWAITING_CONFIRMATION
    assert decision.confirmation_count == 1
    assert decision.epoch_after == 0


def test_submission_base_and_actual_previous_final_are_separate_identities():
    gate = SnLptgAsyncActiveGate()
    held = _held(base_steering_rad=0.100, final_steering_rad=0.105)
    job = _job(held)
    live = _live(
        base_steering_rad=0.101,
        previous_final_steering_rad=0.105,
        steering_after_parent_rad=0.101,
    )
    decision = gate.evaluate(job, _result(job), held, live)
    assert job.base_steering_rad == pytest.approx(0.100)
    assert job.previous_steering_rad == pytest.approx(0.105)
    assert decision.reason == AsyncActiveReason.AWAITING_CONFIRMATION
    assert decision.previous_steering_delta_rad == pytest.approx(0.0)


def test_candidate_change_revokes_instead_of_seeding_new_epoch_credit():
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    held = _held(frame_sequence=12, evidence_sequence=102,
                 source_stamp_ns=1_050_000_000,
                 receipt_stamp_ns=1_051_000_000,
                 submit_stamp_ns=1_056_000_000,
                 submit_monotonic_ns=2_020_000_000,
                 final_steering_rad=0.101)
    job = _job(held)
    decision = gate.evaluate(
        job,
        _result(
            job,
            candidate=0.080,
            worker_started_ns=2_021_000_000,
            worker_finished_ns=2_026_000_000,
        ),
        held,
        _live(
            frame_sequence=13,
            evidence_sequence=103,
            source_stamp_ns=1_070_000_000,
            receipt_stamp_ns=1_071_000_000,
            handoff_stamp_ns=1_090_000_000,
            handoff_monotonic_ns=2_030_000_000,
            base_steering_rad=0.102,
            target_heading_rad=0.121,
            previous_final_steering_rad=0.101,
            steering_after_parent_rad=0.102,
        ),
    )
    assert decision.reason == AsyncActiveReason.CANDIDATE_CHANGE
    assert decision.epoch_after == 1
    assert decision.confirmation_count == 0


def test_confirmation_span_over_50ms_revokes_old_positive_credit():
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    held = _held(
        frame_sequence=12,
        evidence_sequence=102,
        source_stamp_ns=1_090_000_000,
        receipt_stamp_ns=1_091_000_000,
        submit_stamp_ns=1_096_000_000,
        submit_monotonic_ns=2_020_000_000,
        base_steering_rad=0.101,
        final_steering_rad=0.101,
    )
    job = _job(held)
    result = _result(
        job,
        candidate=0.112,
        worker_started_ns=2_021_000_000,
        worker_finished_ns=2_026_000_000,
    )
    live = _live(
        frame_sequence=13,
        evidence_sequence=103,
        source_stamp_ns=1_110_000_000,
        receipt_stamp_ns=1_111_000_000,
        handoff_stamp_ns=1_120_000_000,
        handoff_monotonic_ns=2_030_000_000,
        base_steering_rad=0.102,
        target_heading_rad=0.121,
        previous_final_steering_rad=0.101,
        steering_after_parent_rad=0.102,
    )
    decision = gate.evaluate(job, result, held, live)
    assert decision.reason == AsyncActiveReason.CONFIRMATION_SPAN
    assert decision.epoch_after == 1
    assert decision.confirmation_count == 0


@pytest.mark.parametrize(
    "reason",
    (
        AsyncActiveReason.FINAL_MISMATCH,
        AsyncActiveReason.EXPOSURE_REVOKED,
        AsyncActiveReason.PULSE_COOLDOWN,
    ),
)
def test_public_final_authority_revoke_advances_epoch(reason):
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    decision = gate.revoke(reason)
    assert decision.reason == reason
    assert decision.epoch_before == 0
    assert decision.epoch_after == 1
    assert decision.confirmation_count == 0
    assert decision.certificate_snapshot == ()
    assert gate.certificate_snapshot == ()


def test_certificate_snapshot_and_members_are_externally_immutable():
    gate = SnLptgAsyncActiveGate()
    decision = _certificate(gate)
    snapshot = gate.certificate_snapshot
    assert decision.certificate_snapshot is snapshot
    with pytest.raises(TypeError):
        snapshot[0] = snapshot[0]
    with pytest.raises(FrozenInstanceError):
        snapshot[0].candidate_steering_rad = 0.20
    with pytest.raises(AttributeError):
        gate.certificate_snapshot = ()
    extended_copy = snapshot + (snapshot[0],)
    assert len(extended_copy) == 2
    assert gate.certificate_snapshot is snapshot
    assert len(gate.certificate_snapshot) == 1


@pytest.mark.parametrize(
    "reason",
    tuple(
        reason for reason in AsyncActiveReason
        if reason not in (
            AsyncActiveReason.AUTHORIZED,
            AsyncActiveReason.AWAITING_CONFIRMATION,
            AsyncActiveReason.NO_RESULT,
            AsyncActiveReason.WORKER_BUSY,
            AsyncActiveReason.WORKER_WARMING,
        )
    ),
)
def test_every_explicit_revoke_reason_clears_certificate_snapshot(reason):
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    assert len(gate.certificate_snapshot) == 1
    decision = gate.revoke(reason)
    assert decision.reason == reason
    assert decision.epoch_after == 1
    assert decision.confirmation_count == 0
    assert decision.cert1_seq == -1
    assert decision.cert2_seq == -1
    assert decision.confirmation_span_ms == pytest.approx(-1.0)
    assert decision.certificate_snapshot == ()
    assert gate.certificate_snapshot == ()


def test_timing_evidence_is_separated_and_finite():
    gate = SnLptgAsyncActiveGate()
    decision = _certificate(gate)
    assert decision.worker_runtime_ms == pytest.approx(5.0)
    assert decision.queue_delay_ms == pytest.approx(1.0)
    assert decision.result_wait_ms == pytest.approx(4.0)
    assert decision.handoff_age_ms == pytest.approx(39.0)
    assert decision.base_delta_rad == pytest.approx(0.001)
    assert decision.target_delta_rad == pytest.approx(0.001)
    assert decision.previous_steering_delta_rad == pytest.approx(0.0)


def test_duplicate_certificate_evidence_revokes():
    gate = SnLptgAsyncActiveGate()
    _certificate(gate)
    held = _held(frame_sequence=12)
    job = _job(held)
    decision = gate.evaluate(
        job,
        _result(job),
        held,
        _live(frame_sequence=13),
    )
    assert decision.reason == AsyncActiveReason.EVIDENCE_MISMATCH
    assert decision.epoch_after == 1


def test_result_candidate_must_have_one_exact_valid_rollout():
    gate = SnLptgAsyncActiveGate()
    held = _held()
    job = _job(held)
    broken = replace(_decision(job), evaluations=())
    result = _result(job, decision=broken)
    decision = gate.evaluate(job, result, held, _live())
    assert decision.reason == AsyncActiveReason.CORE_FALLBACK
    assert decision.epoch_after == 1
