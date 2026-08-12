"""Pure tests for the non-queuing asynchronous SN-LPTG coordinator."""

from dataclasses import replace
import math
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.sn_lptg import SnLptgConfig  # noqa: E402
from spaceracing_2026.sn_lptg_async_shadow import (  # noqa: E402
    SnLptgSingleFlightWorker,
)
from spaceracing_2026.sn_lptg_shadow import (  # noqa: E402
    SnLptgShadowJob,
    run_sn_lptg_shadow_job,
)


def _job(**overrides):
    values = dict(
        authorization_epoch=0,
        evidence_sequence=11,
        selected_gap_index=90,
        selected_is_latest=False,
        source_stamp_ns=900_000_000,
        receipt_stamp_ns=1_000_000_000,
        submit_stamp_ns=1_005_000_000,
        ranges=(math.inf,) * 181,
        angle_min_rad=-math.pi / 2.0,
        angle_increment_rad=math.pi / 180.0,
        range_min_m=0.05,
        range_max_m=12.0,
        receipt_age_s=0.005,
        base_steering_rad=0.10,
        target_heading_rad=0.12,
        previous_steering_rad=0.09,
        parent_speed_mps=2.0,
        measured_speed_mps=1.9,
        allowed_steering_interval_rad=(-0.22, 0.22),
        config=SnLptgConfig(compute_budget_ms=1000.0),
    )
    values.update(overrides)
    return SnLptgShadowJob(**values)


class _Future:
    def __init__(self, result=None, error=None, done=True):
        self._result = result
        self._error = error
        self._done = done

    def done(self):
        return self._done

    def result(self):
        if self._error is not None:
            raise self._error
        return self._result


class _Executor:
    def __init__(self, futures=(), submit_error=None):
        self.futures = list(futures)
        self.submit_error = submit_error
        self.calls = []

    def submit(self, function, job):
        self.calls.append((function, job))
        if self.submit_error is not None:
            raise self.submit_error
        return self.futures.pop(0)


def test_single_flight_drops_busy_frame_without_submitting_or_queueing():
    first = _job()
    result = run_sn_lptg_shadow_job(first)
    future = _Future(result=result, done=False)
    executor = _Executor((future,))
    worker = SnLptgSingleFlightWorker(executor)

    assert worker.submit(first) == (True, "submitted")
    assert worker.submit(replace(first, evidence_sequence=12)) == (
        False,
        "worker_busy",
    )

    assert len(executor.calls) == 1
    assert worker.in_flight
    assert worker.submitted_count == 1
    assert worker.busy_drop_count == 1


def test_completion_waits_for_bound_frame_context_and_consumes_slot_once():
    job = _job()
    result = run_sn_lptg_shadow_job(job)
    worker = SnLptgSingleFlightWorker(_Executor((_Future(result=result),)))
    worker.submit(job)

    assert worker.harvest() is None
    assert not worker.bind_context(
        replace(job, submit_stamp_ns=job.submit_stamp_ns + 1),
        "wrong",
    )
    assert worker.bind_context(job, ("immutable", "frame"))
    harvested = worker.harvest()

    assert harvested.valid
    assert harvested.job is job
    assert harvested.context == ("immutable", "frame")
    assert harvested.result == result
    assert not worker.in_flight
    assert worker.completed_count == 1
    assert worker.harvest() is None


def test_result_identity_mismatch_fails_closed_and_disables_future_work():
    job = _job()
    result = replace(
        run_sn_lptg_shadow_job(job),
        evidence_sequence=job.evidence_sequence + 1,
    )
    executor = _Executor((_Future(result=result),))
    worker = SnLptgSingleFlightWorker(executor)
    worker.submit(job)
    worker.bind_context(job, "frame")

    harvested = worker.harvest()

    assert not harvested.valid
    assert harvested.fault_reason == "result_identity_mismatch"
    assert worker.disabled
    assert worker.fault_count == 1
    assert worker.submit(replace(job, evidence_sequence=12)) == (
        False,
        "worker_disabled",
    )
    assert len(executor.calls) == 1


def test_worker_exception_and_submit_exception_both_fail_closed():
    job = _job()
    worker = SnLptgSingleFlightWorker(
        _Executor((_Future(error=RuntimeError("worker failed")),))
    )
    worker.submit(job)
    worker.bind_context(job, "frame")
    harvested = worker.harvest()
    assert harvested.fault_reason == "worker_exception"
    assert worker.disabled

    submit_worker = SnLptgSingleFlightWorker(
        _Executor(submit_error=RuntimeError("pool broken"))
    )
    assert submit_worker.submit(job) == (False, "submit_fault")
    assert submit_worker.disabled
    assert submit_worker.fault_count == 1
