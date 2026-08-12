"""Pure single-flight coordinator for the asynchronous SN-LPTG shadow.

The coordinator deliberately owns no ROS objects and creates no processes.
It accepts an executor-like object so scheduling, identity validation and
failure behaviour can be tested without starting ROS or multiprocessing.

There is exactly one slot.  A busy slot rejects a new job instead of queuing
it, and every unexpected worker failure permanently disables further shadow
submissions.  Neither outcome can affect the inherited controller command.
"""

from dataclasses import dataclass
from typing import Any, Optional

from .sn_lptg_shadow import (
    SnLptgShadowJob,
    SnLptgShadowResult,
    run_sn_lptg_shadow_job,
)


def _submission_identity(job):
    return (job.control_identity, int(job.submit_stamp_ns))


@dataclass(frozen=True)
class SnLptgAsyncHarvest:
    """One consumed slot, either a valid completion or a fail-closed fault."""

    job: SnLptgShadowJob
    context: Any
    result: Optional[SnLptgShadowResult]
    fault_reason: Optional[str]

    @property
    def valid(self):
        return self.result is not None and self.fault_reason is None


class SnLptgSingleFlightWorker:
    """Bound one executor to one non-queuing, identity-checked worker slot."""

    def __init__(self, executor):
        if executor is None or not callable(getattr(executor, "submit", None)):
            raise TypeError("executor must provide submit")
        self._executor = executor
        self._future = None
        self._job = None
        self._context = None
        self.disabled = False
        self.submitted_count = 0
        self.busy_drop_count = 0
        self.completed_count = 0
        self.fault_count = 0

    @property
    def in_flight(self):
        return self._future is not None

    def submit(self, job):
        """Submit only into an empty slot; return a stable reason string."""

        if not isinstance(job, SnLptgShadowJob):
            raise TypeError("single-flight worker requires SnLptgShadowJob")
        if self.disabled:
            return False, "worker_disabled"
        if self._future is not None:
            self.busy_drop_count += 1
            return False, "worker_busy"
        try:
            future = self._executor.submit(run_sn_lptg_shadow_job, job)
        except Exception:
            self.disabled = True
            self.fault_count += 1
            return False, "submit_fault"
        if future is None or not callable(getattr(future, "done", None)):
            self.disabled = True
            self.fault_count += 1
            return False, "invalid_future"
        self._future = future
        self._job = job
        self._context = None
        self.submitted_count += 1
        return True, "submitted"

    def bind_context(self, job, context):
        """Attach the immutable final command evidence for the submitted frame."""

        if self._job is None or self._future is None:
            return False
        if not isinstance(job, SnLptgShadowJob):
            return False
        if _submission_identity(job) != _submission_identity(self._job):
            return False
        self._context = context
        return True

    def harvest(self):
        """Consume one completed and context-bound slot without ever waiting."""

        future = self._future
        job = self._job
        if future is None or job is None or self._context is None:
            return None
        if not bool(future.done()):
            return None
        context = self._context
        self._future = None
        self._job = None
        self._context = None
        try:
            result = future.result()
        except Exception:
            self.disabled = True
            self.fault_count += 1
            return SnLptgAsyncHarvest(job, context, None, "worker_exception")
        valid_result = bool(
            isinstance(result, SnLptgShadowResult)
            and result.control_identity == job.control_identity
            and int(result.submit_stamp_ns) == int(job.submit_stamp_ns)
        )
        if not valid_result:
            self.disabled = True
            self.fault_count += 1
            return SnLptgAsyncHarvest(job, context, None, "result_identity_mismatch")
        self.completed_count += 1
        return SnLptgAsyncHarvest(job, context, result, None)


__all__ = (
    "SnLptgAsyncHarvest",
    "SnLptgSingleFlightWorker",
)
