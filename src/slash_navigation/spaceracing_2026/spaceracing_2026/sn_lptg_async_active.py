"""Pure fail-closed handoff gate for asynchronous active SN-LPTG.

The process worker certifies an *absolute* steering candidate after a v8
frame's final shield.  The certificate may be consumed only by the immediately
following control frame.  This module owns no ROS objects, creates no processes
and never mutates a drive command; it only returns an immutable authorization
decision that the ROS glue may apply before the inherited predictive shield.

Every negative observation advances an authorization epoch and clears prior
positive credit.  Scheduler absence is different: a warming/busy worker or a
result that has not arrived merely falls back to v8 and preserves one prior
positive certificate.  Two distinct, direction-consistent certificates are
required before an absolute candidate can be authorized.
"""

from dataclasses import dataclass, replace
from enum import Enum
import math
import time
from typing import Optional, Tuple

from .sn_lptg import SnLptgArcEvaluation
from .sn_lptg_async_shadow import (
    SnLptgAsyncHarvest,
    SnLptgSingleFlightWorker,
)
from .sn_lptg_shadow import (
    SnLptgShadowJob,
    SnLptgShadowResult,
    initialize_sn_lptg_shadow_worker,
    run_sn_lptg_shadow_job,
)


class AsyncActiveReason(str, Enum):
    """Finite reason alphabet for online state and offline audit."""

    AUTHORIZED = "authorized"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    NO_RESULT = "no_result"
    WORKER_BUSY = "worker_busy"
    WORKER_WARMING = "worker_warming"
    WORKER_FAULT = "worker_fault"
    INVALID_NUMERIC = "invalid_numeric"
    INVALID_JOB_BINDING = "invalid_job_binding"
    RESULT_IDENTITY_MISMATCH = "result_identity_mismatch"
    EPOCH_MISMATCH = "epoch_mismatch"
    CORE_FALLBACK = "core_fallback"
    WORKER_DEADLINE = "worker_deadline"
    STALE_HANDOFF = "stale_handoff"
    CURRENT_SCAN_STALE = "current_scan_stale"
    CONFIRMATION_SPAN = "confirmation_span"
    FRAME_MISMATCH = "frame_mismatch"
    EVIDENCE_MISMATCH = "evidence_mismatch"
    STAMP_MISMATCH = "stamp_mismatch"
    LATEST_MISMATCH = "latest_mismatch"
    GAP_MISMATCH = "gap_mismatch"
    PREVIOUS_STEERING_MISMATCH = "previous_steering_mismatch"
    BASE_MISMATCH = "base_mismatch"
    TARGET_MISMATCH = "target_mismatch"
    PARENT_NOT_EVALUATED = "parent_not_evaluated"
    PARENT_NEGATIVE = "parent_negative"
    PARENT_STEERING_MISMATCH = "parent_steering_mismatch"
    PARENT_SPEED_MISMATCH = "parent_speed_mismatch"
    MEASURED_SPEED_MISMATCH = "measured_speed_mismatch"
    FINAL_SPEED_MISMATCH = "final_speed_mismatch"
    CANDIDATE_OUTSIDE_INTERVAL = "candidate_outside_interval"
    CANDIDATE_CHANGE = "candidate_change"
    FINAL_MISMATCH = "final_mismatch"
    EXPOSURE_REVOKED = "exposure_revoked"
    PULSE_COOLDOWN = "pulse_cooldown"


ASYNC_ACTIVE_REASON_CODES = {
    reason: float(index) for index, reason in enumerate(AsyncActiveReason)
}


@dataclass(frozen=True)
class SnLptgAsyncActiveLimits:
    """Frozen v12 contract; none of these fields is a tuning surface."""

    compute_budget_ms: float = 15.0
    maximum_handoff_age_ms: float = 50.0
    maximum_current_scan_age_ms: float = 50.0
    base_handoff_tolerance_rad: float = 0.003
    target_handoff_tolerance_rad: float = 0.003
    confirmation_candidate_tolerance_rad: float = 0.0175
    parent_speed_upper_tolerance_mps: float = 0.001
    final_speed_upper_tolerance_mps: float = 0.006
    previous_steering_tolerance_rad: float = 1.0e-6
    maximum_confirmation_span_ms: float = 50.0
    required_certificates: int = 2
    required_frame_delta: int = 1
    required_evidence_delta: int = 1

    def __post_init__(self):
        expected = (
            15.0,
            50.0,
            50.0,
            0.003,
            0.003,
            0.0175,
            0.001,
            0.006,
            1.0e-6,
            50.0,
            2,
            1,
            1,
        )
        observed = (
            self.compute_budget_ms,
            self.maximum_handoff_age_ms,
            self.maximum_current_scan_age_ms,
            self.base_handoff_tolerance_rad,
            self.target_handoff_tolerance_rad,
            self.confirmation_candidate_tolerance_rad,
            self.parent_speed_upper_tolerance_mps,
            self.final_speed_upper_tolerance_mps,
            self.previous_steering_tolerance_rad,
            self.maximum_confirmation_span_ms,
            self.required_certificates,
            self.required_frame_delta,
            self.required_evidence_delta,
        )
        if observed != expected:
            raise ValueError("asynchronous active v12 limits are frozen")

    @property
    def minimum_charged_receipt_age_s(self):
        return (
            self.maximum_handoff_age_ms - self.compute_budget_ms
        ) * 1.0e-3


DEFAULT_LIMITS = SnLptgAsyncActiveLimits()


def charged_receipt_age_s(actual_age_s, limits=DEFAULT_LIMITS):
    """Charge enough scan age that compute plus handoff covers 50 ms."""

    if not isinstance(limits, SnLptgAsyncActiveLimits):
        raise TypeError("limits must be SnLptgAsyncActiveLimits")
    try:
        actual = float(actual_age_s)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "actual receipt age must be finite and non-negative"
        ) from error
    if not math.isfinite(actual) or actual < 0.0:
        raise ValueError("actual receipt age must be finite and non-negative")
    return max(actual, limits.minimum_charged_receipt_age_s)


@dataclass(frozen=True)
class SnLptgHeldFrameContext:
    """Immutable evidence captured after a submission frame's final shield.

    The historical ``HeldFrame`` name remains part of the public construction
    API, but v12 submits after every eligible final frame, including a v8 div2
    schedule-evaluation frame.
    """

    frame_sequence: int
    evidence_sequence: int
    selected_gap_index: int
    selected_is_latest: bool
    source_stamp_ns: int
    receipt_stamp_ns: int
    submit_stamp_ns: int
    submit_monotonic_ns: int
    actual_receipt_age_s: float
    base_steering_rad: float
    final_steering_rad: float
    target_heading_rad: float
    final_speed_mps: float
    measured_speed_mps: float
    certified_speed_upper_mps: float
    negative_evidence: bool = False


@dataclass(frozen=True)
class SnLptgDueFrameContext:
    """Live v8 evidence at the immediately following control-frame handoff."""

    authorization_epoch: int
    frame_sequence: int
    evidence_sequence: int
    selected_gap_index: int
    selected_is_latest: bool
    source_stamp_ns: int
    receipt_stamp_ns: int
    handoff_stamp_ns: int
    handoff_monotonic_ns: int
    base_steering_rad: float
    target_heading_rad: float
    previous_final_steering_rad: float
    input_parent_speed_mps: float
    measured_speed_mps: float
    parent_evaluated: bool
    parent_candidate_valid: bool
    parent_recovery: bool
    steering_after_parent_rad: float
    parent_final_speed_mps: float
    negative_evidence: bool
    allowed_steering_interval_rad: Optional[Tuple[float, float]]

    def __post_init__(self):
        if self.allowed_steering_interval_rad is not None:
            try:
                interval = tuple(
                    float(value)
                    for value in self.allowed_steering_interval_rad
                )
            except (TypeError, ValueError, OverflowError) as error:
                raise TypeError(
                    "allowed steering interval must be numeric"
                ) from error
            if len(interval) != 2:
                raise ValueError(
                    "allowed steering interval requires two values"
                )
            object.__setattr__(self, "allowed_steering_interval_rad", interval)


@dataclass(frozen=True)
class SnLptgCertificateSnapshot:
    """One immutable positive certificate retained by the gate itself."""

    evidence_sequence: int
    candidate_steering_rad: float
    residual_sign: int
    handoff_stamp_ns: int

    def __post_init__(self):
        if not _valid_int(self.evidence_sequence, 1):
            raise ValueError("certificate evidence sequence must be positive")
        if not math.isfinite(float(self.candidate_steering_rad)):
            raise ValueError("certificate candidate must be finite")
        if self.residual_sign not in (-1, 1):
            raise ValueError("certificate residual sign must be -1 or 1")
        if not _valid_int(self.handoff_stamp_ns, 1):
            raise ValueError("certificate handoff stamp must be positive")

    @property
    def seq(self):
        """Short read-only alias used by compact state publishers."""

        return self.evidence_sequence


@dataclass(frozen=True)
class SnLptgAsyncActiveDecision:
    """Complete finite authorization outcome for one due frame."""

    authorized: bool
    reason: AsyncActiveReason
    candidate_steering_rad: float
    epoch_before: int
    epoch_after: int
    confirmation_count: int
    core_admitted: bool
    identity_valid: bool
    handoff_age_ms: float
    live_scan_age_ms: float
    worker_runtime_ms: float
    queue_delay_ms: float
    result_wait_ms: float
    base_delta_rad: float
    target_delta_rad: float
    previous_steering_delta_rad: float
    cert1_seq: int
    cert2_seq: int
    confirmation_span_ms: float
    certificate_snapshot: Tuple[SnLptgCertificateSnapshot, ...]


_ABSENCE_REASONS = frozenset((
    AsyncActiveReason.NO_RESULT,
    AsyncActiveReason.WORKER_BUSY,
    AsyncActiveReason.WORKER_WARMING,
))


def _empty_profile(values):
    """Return a detached empty profile without retaining a large array base."""

    try:
        empty = values[:0].copy()
    except (AttributeError, TypeError, ValueError):
        return ()
    setflags = getattr(empty, "setflags", None)
    if callable(setflags):
        setflags(write=False)
    return empty


def compact_sn_lptg_shadow_result(result, finished_ns=None):
    """Remove rollout arrays before process transport, preserving all evidence.

    Schema 14 and the active handoff gate consume only each rollout's scalar
    feasibility, passage-time, clearance and steering summaries.  Returning
    full trajectory, clearance-profile and speed-profile arrays through a
    ``ProcessPoolExecutor`` delays an otherwise completed result beyond the
    immediately following frame.  This v12-only wire representation retains
    every audited scalar while replacing the unused profiles with detached
    empty arrays.

    Compaction belongs to the worker compute contract: ``worker_finished_ns``
    is sampled only after the profiles have been stripped.  The production
    wrapper below then converts any admitted result that crossed the job's
    frozen deadline to the exact parent fallback before process transport.
    """

    if not isinstance(result, SnLptgShadowResult):
        raise TypeError("compact result requires SnLptgShadowResult")
    decision = result.decision
    evaluations = tuple(
        replace(
            evaluation,
            trajectory_vehicle_m=_empty_profile(
                evaluation.trajectory_vehicle_m
            ),
            clearance_profile_m=_empty_profile(
                evaluation.clearance_profile_m
            ),
            speed_profile_mps=_empty_profile(
                evaluation.speed_profile_mps
            ),
        )
        if isinstance(evaluation, SnLptgArcEvaluation)
        else evaluation
        for evaluation in tuple(getattr(decision, "evaluations", ()))
    )
    decision = replace(decision, evaluations=evaluations)
    resolved_finished_ns = (
        time.perf_counter_ns() if finished_ns is None else int(finished_ns)
    )
    resolved_finished_ns = max(
        resolved_finished_ns,
        int(result.worker_finished_ns),
        int(result.worker_started_ns),
    )
    total_ms = max(
        resolved_finished_ns - int(result.worker_started_ns), 0
    ) * 1.0e-6
    return replace(
        result,
        worker_finished_ns=resolved_finished_ns,
        evaluation_time_ms=max(
            total_ms - float(result.scan_prepare_time_ms), 0.0
        ),
        worker_runtime_ms=total_ms,
        decision=replace(decision, compute_time_ms=total_ms),
    )


def run_sn_lptg_async_active_job(job):
    """Run the frozen SN core and return its compact v12 process payload."""

    result = run_sn_lptg_shadow_job(job)
    compact = compact_sn_lptg_shadow_result(result)
    if (
        bool(compact.decision.admitted)
        and compact.worker_runtime_ms > float(job.config.compute_budget_ms)
    ):
        decision = replace(
            compact.decision,
            selected_steering_rad=float(job.base_steering_rad),
            selected_speed_mps=float(job.parent_speed_mps),
            admitted=False,
            reason="compute_deadline",
            compute_time_ms=float(compact.worker_runtime_ms),
        )
        compact = replace(compact, decision=decision)
    return compact


class SnLptgAsyncActiveSingleFlightWorker(SnLptgSingleFlightWorker):
    """Single-flight slot using the compact, deadline-charged v12 payload."""

    def submit(self, job):
        if not isinstance(job, SnLptgShadowJob):
            raise TypeError("single-flight worker requires SnLptgShadowJob")
        if self.disabled:
            return False, "worker_disabled"
        if self._future is not None:
            self.busy_drop_count += 1
            return False, "worker_busy"
        try:
            future = self._executor.submit(run_sn_lptg_async_active_job, job)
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


_DIRECT_READY = "ready"
_DIRECT_JOB = "job"
_DIRECT_RESULT = "result"
_DIRECT_FAULT = "fault"
_DIRECT_SHUTDOWN = "shutdown"


def run_sn_lptg_async_active_direct_worker(connection):
    """Serve compact v12 jobs over one direct, single-flight process pipe.

    ``ProcessPoolExecutor`` completes work in a child process but exposes its
    result through a parent-side manager thread.  At 50 Hz that thread can
    remain GIL-starved until a second scan frame even though the mathematical
    result was already complete.  A direct ``multiprocessing.Connection``
    preserves process isolation and pickle boundaries while making readiness
    synchronously observable by the next control callback.
    """

    try:
        initialize_sn_lptg_shadow_worker()
        connection.send((_DIRECT_READY, None))
        while True:
            message = connection.recv()
            if not isinstance(message, tuple) or len(message) != 2:
                raise RuntimeError("invalid direct worker request")
            kind, payload = message
            if kind == _DIRECT_SHUTDOWN:
                break
            if kind != _DIRECT_JOB or not isinstance(payload, SnLptgShadowJob):
                raise RuntimeError("invalid direct worker job")
            result = run_sn_lptg_async_active_job(payload)
            connection.send((_DIRECT_RESULT, result))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as error:  # Fail closed without transporting errors.
        try:
            connection.send((_DIRECT_FAULT, type(error).__name__))
        except BaseException:
            pass
    finally:
        try:
            connection.close()
        except BaseException:
            pass


class SnLptgAsyncActiveDirectWorker:
    """One non-queuing v12 slot backed by an isolated direct-pipe process."""

    def __init__(self, connection, process):
        required_connection = ("poll", "recv", "send", "close")
        if connection is None or any(
            not callable(getattr(connection, name, None))
            for name in required_connection
        ):
            raise TypeError("direct worker requires a pipe connection")
        if process is None or any(
            not callable(getattr(process, name, None))
            for name in ("is_alive", "join", "terminate")
        ):
            raise TypeError("direct worker requires a process handle")
        self._connection = connection
        self._process = process
        self._ready = False
        self._job = None
        self._context = None
        self.disabled = False
        self.submitted_count = 0
        self.busy_drop_count = 0
        self.completed_count = 0
        self.fault_count = 0

    @classmethod
    def start(cls, mp_context):
        """Spawn exactly one worker without inheriting any ROS node object."""

        if mp_context is None or not callable(getattr(mp_context, "Pipe", None)):
            raise TypeError("direct worker requires a multiprocessing context")
        parent_connection, child_connection = mp_context.Pipe(duplex=True)
        process = mp_context.Process(
            target=run_sn_lptg_async_active_direct_worker,
            args=(child_connection,),
            name="sn_lptg_v12_direct_worker",
            daemon=True,
        )
        try:
            process.start()
        except BaseException:
            parent_connection.close()
            child_connection.close()
            raise
        child_connection.close()
        return cls(parent_connection, process)

    @property
    def ready(self):
        return self._ready and not self.disabled

    @property
    def in_flight(self):
        return self._job is not None

    def _disable(self):
        if not self.disabled:
            self.fault_count += 1
        self.disabled = True

    def poll_ready(self):
        """Consume exactly one warm-up acknowledgement without blocking."""

        if self.ready:
            return True
        if self.disabled:
            return False
        if not self._process.is_alive() and not self._connection.poll():
            self._disable()
            return False
        if not self._connection.poll():
            return False
        try:
            message = self._connection.recv()
        except (EOFError, BrokenPipeError, OSError):
            self._disable()
            return False
        if message != (_DIRECT_READY, None):
            self._disable()
            return False
        self._ready = True
        return True

    def submit(self, job):
        if not isinstance(job, SnLptgShadowJob):
            raise TypeError("single-flight worker requires SnLptgShadowJob")
        if self.disabled:
            return False, "worker_disabled"
        if not self.ready:
            return False, "worker_warming"
        if self._job is not None:
            self.busy_drop_count += 1
            return False, "worker_busy"
        try:
            self._connection.send((_DIRECT_JOB, job))
        except (BrokenPipeError, EOFError, OSError):
            self._disable()
            return False, "submit_fault"
        self._job = job
        self._context = None
        self.submitted_count += 1
        return True, "submitted"

    def bind_context(self, job, context):
        if self._job is None or not isinstance(job, SnLptgShadowJob):
            return False
        if (
            job.control_identity != self._job.control_identity
            or int(job.submit_stamp_ns) != int(self._job.submit_stamp_ns)
        ):
            return False
        self._context = context
        return True

    def harvest(self):
        """Receive a completed compact result only when the pipe is readable."""

        job = self._job
        context = self._context
        if job is None or context is None:
            return None
        if not self._connection.poll():
            if self._process.is_alive():
                return None
            self._job = None
            self._context = None
            self._disable()
            return SnLptgAsyncHarvest(job, context, None, "worker_exception")
        try:
            message = self._connection.recv()
        except (EOFError, BrokenPipeError, OSError):
            message = (_DIRECT_FAULT, "connection_error")
        self._job = None
        self._context = None
        if (
            not isinstance(message, tuple)
            or len(message) != 2
            or message[0] != _DIRECT_RESULT
        ):
            self._disable()
            return SnLptgAsyncHarvest(job, context, None, "worker_exception")
        result = message[1]
        valid = bool(
            isinstance(result, SnLptgShadowResult)
            and result.control_identity == job.control_identity
            and int(result.submit_stamp_ns) == int(job.submit_stamp_ns)
        )
        if not valid:
            self._disable()
            return SnLptgAsyncHarvest(
                job, context, None, "result_identity_mismatch"
            )
        self.completed_count += 1
        return SnLptgAsyncHarvest(job, context, result, None)

    def shutdown(self, timeout_s=5.0):
        """Request bounded cooperative exit, then terminate only this child."""

        if self._process.is_alive():
            try:
                self._connection.send((_DIRECT_SHUTDOWN, None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            self._process.join(timeout=max(float(timeout_s), 0.0))
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        try:
            self._connection.close()
        except (BrokenPipeError, EOFError, OSError):
            pass


def _finite(values):
    try:
        return all(math.isfinite(float(value)) for value in values)
    except (TypeError, ValueError, OverflowError):
        return False


def _valid_int(value, minimum=0):
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= minimum
    )


def _residual_sign(value):
    value = float(value)
    return 0 if abs(value) <= 1.0e-12 else int(math.copysign(1, value))


class SnLptgAsyncActiveGate:
    """Two-certificate, epoch-revoked absolute-candidate handoff gate."""

    def __init__(self, limits=DEFAULT_LIMITS):
        if not isinstance(limits, SnLptgAsyncActiveLimits):
            raise TypeError("limits must be SnLptgAsyncActiveLimits")
        self.limits = limits
        self.authorization_epoch = 0
        self._reset_confirmation()

    @property
    def confirmation_count(self):
        return self._confirmation_count

    @property
    def cert1_seq(self):
        if not self._certificate_snapshot:
            return -1
        return self._certificate_snapshot[0].evidence_sequence

    @property
    def cert2_seq(self):
        if len(self._certificate_snapshot) < 2:
            return -1
        return self._certificate_snapshot[1].evidence_sequence

    @property
    def confirmation_span_ms(self):
        if len(self._certificate_snapshot) < 2:
            return -1.0
        return (
            self._certificate_snapshot[1].handoff_stamp_ns
            - self._certificate_snapshot[0].handoff_stamp_ns
        ) * 1.0e-6

    @property
    def certificate_snapshot(self):
        return self._certificate_snapshot

    def _reset_confirmation(self):
        self._confirmation_count = 0
        self._certificate_snapshot = ()
        self._last_certificate_evidence = None
        self._last_candidate_rad = None
        self._last_residual_sign = 0
        self._last_certificate_handoff_stamp_ns = None

    def _decision(
        self,
        reason,
        *,
        authorized=False,
        candidate=0.0,
        epoch_before=None,
        core_admitted=False,
        identity_valid=False,
        handoff_age_ms=0.0,
        live_scan_age_ms=-1.0,
        worker_runtime_ms=0.0,
        queue_delay_ms=0.0,
        result_wait_ms=0.0,
        base_delta_rad=0.0,
        target_delta_rad=0.0,
        previous_delta_rad=0.0,
    ):
        resolved = (
            reason
            if isinstance(reason, AsyncActiveReason)
            else AsyncActiveReason(reason)
        )
        before = (
            self.authorization_epoch
            if epoch_before is None
            else int(epoch_before)
        )
        values = (
            candidate,
            handoff_age_ms,
            live_scan_age_ms,
            worker_runtime_ms,
            queue_delay_ms,
            result_wait_ms,
            base_delta_rad,
            target_delta_rad,
            previous_delta_rad,
        )
        finite = tuple(
            float(value) if math.isfinite(float(value)) else -1.0
            for value in values
        )
        return SnLptgAsyncActiveDecision(
            authorized=bool(authorized),
            reason=resolved,
            candidate_steering_rad=finite[0],
            epoch_before=before,
            epoch_after=int(self.authorization_epoch),
            confirmation_count=int(self._confirmation_count),
            core_admitted=bool(core_admitted),
            identity_valid=bool(identity_valid),
            handoff_age_ms=max(finite[1], 0.0),
            live_scan_age_ms=finite[2],
            worker_runtime_ms=max(finite[3], 0.0),
            queue_delay_ms=max(finite[4], 0.0),
            result_wait_ms=max(finite[5], 0.0),
            base_delta_rad=finite[6],
            target_delta_rad=finite[7],
            previous_steering_delta_rad=finite[8],
            cert1_seq=int(self.cert1_seq),
            cert2_seq=int(self.cert2_seq),
            confirmation_span_ms=float(self.confirmation_span_ms),
            certificate_snapshot=self.certificate_snapshot,
        )

    def observe_no_result(self, reason=AsyncActiveReason.NO_RESULT):
        """Return v8 fallback without revoking an existing positive credit."""

        resolved = (
            reason
            if isinstance(reason, AsyncActiveReason)
            else AsyncActiveReason(reason)
        )
        if resolved not in _ABSENCE_REASONS:
            raise ValueError(
                "absence reason must be warming, busy, or no_result"
            )
        return self._decision(resolved)

    def _revoke(self, reason, **evidence):
        before = self.authorization_epoch
        self.authorization_epoch += 1
        self._reset_confirmation()
        return self._decision(reason, epoch_before=before, **evidence)

    def observe_fault(self, reason=AsyncActiveReason.WORKER_FAULT):
        """Permanently external worker faults revoke all outstanding credit."""

        resolved = (
            reason
            if isinstance(reason, AsyncActiveReason)
            else AsyncActiveReason(reason)
        )
        if resolved != AsyncActiveReason.WORKER_FAULT:
            raise ValueError("worker faults require worker_fault reason")
        return self._revoke(resolved)

    def revoke(self, reason):
        """Revoke provisional authority after a final/exposure observation."""

        resolved = (
            reason
            if isinstance(reason, AsyncActiveReason)
            else AsyncActiveReason(reason)
        )
        if resolved in _ABSENCE_REASONS or resolved in (
            AsyncActiveReason.AUTHORIZED,
            AsyncActiveReason.AWAITING_CONFIRMATION,
        ):
            raise ValueError("revoke requires an explicit negative reason")
        return self._revoke(resolved)

    def _job_binding_valid(self, job, held):
        if not isinstance(job, SnLptgShadowJob) or not isinstance(
            held, SnLptgHeldFrameContext
        ):
            return False
        expected_age = charged_receipt_age_s(
            held.actual_receipt_age_s, self.limits
        )
        return bool(
            job.authorization_epoch == self.authorization_epoch
            and job.authorization_epoch >= 0
            and job.evidence_sequence == held.evidence_sequence
            and job.selected_gap_index == held.selected_gap_index
            and job.selected_is_latest is held.selected_is_latest
            and job.source_stamp_ns == held.source_stamp_ns
            and job.receipt_stamp_ns == held.receipt_stamp_ns
            and job.submit_stamp_ns == held.submit_stamp_ns
            and job.base_steering_rad == held.base_steering_rad
            and job.previous_steering_rad == held.final_steering_rad
            and job.target_heading_rad == held.target_heading_rad
            and job.parent_speed_mps == held.certified_speed_upper_mps
            and job.measured_speed_mps == held.certified_speed_upper_mps
            and job.negative_evidence is held.negative_evidence
            and math.isclose(
                job.receipt_age_s,
                expected_age,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            and math.isclose(
                held.actual_receipt_age_s,
                (held.submit_stamp_ns - held.receipt_stamp_ns) * 1.0e-9,
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            and _valid_int(held.frame_sequence, 1)
            and _valid_int(held.evidence_sequence, 1)
            and _valid_int(held.selected_gap_index, -1)
            and _valid_int(held.source_stamp_ns, 1)
            and _valid_int(held.receipt_stamp_ns, 1)
            and _valid_int(held.submit_stamp_ns, 1)
            and _valid_int(held.submit_monotonic_ns, 1)
            and held.receipt_stamp_ns <= held.submit_stamp_ns
            and _finite((
                held.actual_receipt_age_s,
                held.base_steering_rad,
                held.final_steering_rad,
                held.target_heading_rad,
                held.final_speed_mps,
                held.measured_speed_mps,
                held.certified_speed_upper_mps,
            ))
            and held.actual_receipt_age_s >= 0.0
            and held.final_speed_mps >= 0.0
            and held.measured_speed_mps >= 0.0
            and held.certified_speed_upper_mps
            >= max(held.final_speed_mps, held.measured_speed_mps)
            and not held.negative_evidence
            and job.config.compute_budget_ms == self.limits.compute_budget_ms
        )

    @staticmethod
    def _result_identity_valid(job, result):
        if not isinstance(result, SnLptgShadowResult):
            return False
        decision = result.decision
        worker_runtime_from_stamps_ms = (
            result.worker_finished_ns - result.worker_started_ns
        ) * 1.0e-6
        return bool(
            result.control_identity == job.control_identity
            and result.submit_stamp_ns == job.submit_stamp_ns
            and decision.source_stamp_ns == job.source_stamp_ns
            and decision.receipt_stamp_ns == job.receipt_stamp_ns
            and decision.target_heading_rad == job.target_heading_rad
            and result.worker_started_ns > 0
            and result.worker_finished_ns >= result.worker_started_ns
            and result.prepared_scan_valid
            and result.informed_beam_count >= job.config.minimum_informed_beams
            and _finite((
                result.scan_prepare_time_ms,
                result.evaluation_time_ms,
                result.worker_runtime_ms,
                decision.scan_age_s,
            ))
            and result.scan_prepare_time_ms >= 0.0
            and result.evaluation_time_ms >= 0.0
            and result.worker_runtime_ms >= 0.0
            and math.isclose(
                result.worker_runtime_ms,
                worker_runtime_from_stamps_ms,
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            and math.isclose(
                result.worker_runtime_ms,
                result.scan_prepare_time_ms + result.evaluation_time_ms,
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            and math.isclose(
                decision.scan_age_s,
                job.receipt_age_s,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        )

    @staticmethod
    def _admitted_candidate_valid(job, result):
        decision = result.decision
        candidate = float(decision.selected_steering_rad)
        matches = tuple(
            evaluation
            for evaluation
            in tuple(getattr(decision, "evaluations", ()))[3:]
            if bool(getattr(evaluation, "valid", False))
            and float(getattr(evaluation, "steering_rad", math.nan))
            == candidate
        )
        return bool(
            decision.admitted
            and decision.reason in (
                "selected_sn_lptg",
                "selected_sn_lptg_shrunk",
            )
            and math.isfinite(candidate)
            and candidate == float(decision.proposed_steering_rad)
            and math.isclose(
                candidate - job.base_steering_rad,
                decision.proposed_residual_rad,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            and _residual_sign(decision.proposed_residual_rad) != 0
            and len(matches) == 1
            and decision.selected_speed_mps == job.parent_speed_mps
        )

    def evaluate(self, job, result, held, live):
        """Validate and possibly authorize one frame→next-frame certificate."""

        if not isinstance(live, SnLptgDueFrameContext):
            return self._revoke(AsyncActiveReason.INVALID_NUMERIC)
        candidate = float(
            getattr(
                getattr(result, "decision", None),
                "selected_steering_rad",
                0.0,
            )
        )
        evidence = dict(candidate=candidate)

        if not self._job_binding_valid(job, held):
            reason = (
                AsyncActiveReason.EPOCH_MISMATCH
                if isinstance(job, SnLptgShadowJob)
                and job.authorization_epoch != self.authorization_epoch
                else AsyncActiveReason.INVALID_JOB_BINDING
            )
            return self._revoke(reason, **evidence)
        if not self._result_identity_valid(job, result):
            return self._revoke(
                AsyncActiveReason.RESULT_IDENTITY_MISMATCH, **evidence
            )

        live_integer_identity = (
            _valid_int(live.authorization_epoch, 0)
            and _valid_int(live.frame_sequence, 1)
            and _valid_int(live.evidence_sequence, 1)
            and _valid_int(live.selected_gap_index, -1)
            and _valid_int(live.source_stamp_ns, 1)
            and _valid_int(live.receipt_stamp_ns, 1)
            and _valid_int(live.handoff_stamp_ns, 1)
            and _valid_int(live.handoff_monotonic_ns, 1)
        )
        if not live_integer_identity:
            return self._revoke(AsyncActiveReason.INVALID_NUMERIC, **evidence)

        worker_runtime_ms = float(result.worker_runtime_ms)
        queue_delay_ms = (
            int(result.worker_started_ns) - int(held.submit_monotonic_ns)
        ) * 1.0e-6
        result_wait_ms = (
            int(live.handoff_monotonic_ns) - int(result.worker_finished_ns)
        ) * 1.0e-6
        handoff_age_ms = (
            int(live.handoff_stamp_ns) - int(job.receipt_stamp_ns)
        ) * 1.0e-6
        live_scan_age_ms = (
            int(live.handoff_stamp_ns) - int(live.receipt_stamp_ns)
        ) * 1.0e-6
        base_delta = float(live.base_steering_rad) - job.base_steering_rad
        target_delta = float(live.target_heading_rad) - job.target_heading_rad
        previous_delta = (
            float(live.previous_final_steering_rad)
            - job.previous_steering_rad
        )
        evidence.update(
            worker_runtime_ms=worker_runtime_ms,
            queue_delay_ms=queue_delay_ms,
            result_wait_ms=result_wait_ms,
            handoff_age_ms=handoff_age_ms,
            live_scan_age_ms=live_scan_age_ms,
            base_delta_rad=base_delta,
            target_delta_rad=target_delta,
            previous_delta_rad=previous_delta,
            identity_valid=True,
        )
        numeric = (
            worker_runtime_ms,
            queue_delay_ms,
            result_wait_ms,
            handoff_age_ms,
            live_scan_age_ms,
            base_delta,
            target_delta,
            previous_delta,
            live.base_steering_rad,
            live.target_heading_rad,
            live.previous_final_steering_rad,
            live.input_parent_speed_mps,
            live.measured_speed_mps,
            live.steering_after_parent_rad,
            live.parent_final_speed_mps,
        )
        if not _finite(numeric) or any(
            value < 0.0
            for value in (
                worker_runtime_ms,
                queue_delay_ms,
                result_wait_ms,
                handoff_age_ms,
                live.input_parent_speed_mps,
                live.measured_speed_mps,
                live.parent_final_speed_mps,
            )
        ):
            return self._revoke(AsyncActiveReason.INVALID_NUMERIC, **evidence)
        if worker_runtime_ms > self.limits.compute_budget_ms:
            return self._revoke(AsyncActiveReason.WORKER_DEADLINE, **evidence)
        if (
            live_scan_age_ms < 0.0
            or live_scan_age_ms > self.limits.maximum_current_scan_age_ms
        ):
            return self._revoke(
                AsyncActiveReason.CURRENT_SCAN_STALE, **evidence
            )
        if handoff_age_ms > self.limits.maximum_handoff_age_ms:
            return self._revoke(AsyncActiveReason.STALE_HANDOFF, **evidence)
        if live.authorization_epoch != self.authorization_epoch:
            return self._revoke(AsyncActiveReason.EPOCH_MISMATCH, **evidence)
        if (
            live.frame_sequence - held.frame_sequence
            != self.limits.required_frame_delta
        ):
            return self._revoke(AsyncActiveReason.FRAME_MISMATCH, **evidence)
        if (
            live.evidence_sequence - held.evidence_sequence
            != self.limits.required_evidence_delta
        ):
            return self._revoke(
                AsyncActiveReason.EVIDENCE_MISMATCH, **evidence
            )
        if not (
            live.source_stamp_ns > held.source_stamp_ns
            and live.receipt_stamp_ns > held.receipt_stamp_ns
            and live.handoff_stamp_ns >= live.receipt_stamp_ns
            and live.handoff_monotonic_ns >= result.worker_finished_ns
        ):
            return self._revoke(AsyncActiveReason.STAMP_MISMATCH, **evidence)
        if live.selected_is_latest is not held.selected_is_latest:
            return self._revoke(AsyncActiveReason.LATEST_MISMATCH, **evidence)
        if live.selected_gap_index != held.selected_gap_index:
            return self._revoke(AsyncActiveReason.GAP_MISMATCH, **evidence)
        if abs(previous_delta) > self.limits.previous_steering_tolerance_rad:
            return self._revoke(
                AsyncActiveReason.PREVIOUS_STEERING_MISMATCH, **evidence
            )
        if abs(base_delta) > self.limits.base_handoff_tolerance_rad:
            return self._revoke(AsyncActiveReason.BASE_MISMATCH, **evidence)
        if abs(target_delta) > self.limits.target_handoff_tolerance_rad:
            return self._revoke(AsyncActiveReason.TARGET_MISMATCH, **evidence)
        if live.negative_evidence:
            return self._revoke(AsyncActiveReason.PARENT_NEGATIVE, **evidence)
        if live.parent_evaluated and (
            not live.parent_candidate_valid or live.parent_recovery
        ):
            return self._revoke(AsyncActiveReason.PARENT_NEGATIVE, **evidence)
        if (
            abs(float(live.steering_after_parent_rad) - job.base_steering_rad)
            > self.limits.base_handoff_tolerance_rad
        ):
            return self._revoke(
                AsyncActiveReason.PARENT_STEERING_MISMATCH, **evidence
            )
        if (
            live.input_parent_speed_mps
            > job.parent_speed_mps
            + self.limits.parent_speed_upper_tolerance_mps
        ):
            return self._revoke(
                AsyncActiveReason.PARENT_SPEED_MISMATCH, **evidence
            )
        if (
            live.measured_speed_mps
            > job.measured_speed_mps
            + self.limits.parent_speed_upper_tolerance_mps
        ):
            return self._revoke(
                AsyncActiveReason.MEASURED_SPEED_MISMATCH, **evidence
            )
        if (
            live.parent_final_speed_mps
            > job.parent_speed_mps
            + self.limits.final_speed_upper_tolerance_mps
        ):
            return self._revoke(
                AsyncActiveReason.FINAL_SPEED_MISMATCH, **evidence
            )
        interval = live.allowed_steering_interval_rad
        if (
            interval is None
            or not _finite(interval)
            or interval[0] > interval[1]
            or candidate < interval[0]
            or candidate > interval[1]
        ):
            return self._revoke(
                AsyncActiveReason.CANDIDATE_OUTSIDE_INTERVAL, **evidence
            )
        if not self._admitted_candidate_valid(job, result):
            return self._revoke(
                AsyncActiveReason.CORE_FALLBACK,
                core_admitted=False,
                **evidence
            )

        residual_sign = _residual_sign(result.decision.proposed_residual_rad)
        if self._last_certificate_evidence == job.evidence_sequence:
            return self._revoke(
                AsyncActiveReason.EVIDENCE_MISMATCH, **evidence
            )
        confirmation_span_ms = -1.0
        if self._last_certificate_handoff_stamp_ns is not None:
            confirmation_span_ms = (
                int(live.handoff_stamp_ns)
                - int(self._last_certificate_handoff_stamp_ns)
            ) * 1.0e-6
        if (
            self._last_certificate_handoff_stamp_ns is not None
            and confirmation_span_ms < 0.0
        ):
            return self._revoke(
                AsyncActiveReason.STAMP_MISMATCH,
                core_admitted=True,
                **evidence
            )
        if (
            self._last_certificate_handoff_stamp_ns is not None
            and confirmation_span_ms
            > self.limits.maximum_confirmation_span_ms
        ):
            return self._revoke(
                AsyncActiveReason.CONFIRMATION_SPAN,
                core_admitted=True,
                **evidence
            )
        if self._last_candidate_rad is not None and (
            residual_sign != self._last_residual_sign
            or abs(candidate - self._last_candidate_rad)
            > self.limits.confirmation_candidate_tolerance_rad
        ):
            return self._revoke(
                AsyncActiveReason.CANDIDATE_CHANGE,
                core_admitted=True,
                **evidence
            )

        certificate = SnLptgCertificateSnapshot(
            evidence_sequence=int(job.evidence_sequence),
            candidate_steering_rad=float(candidate),
            residual_sign=int(residual_sign),
            handoff_stamp_ns=int(live.handoff_stamp_ns),
        )
        if not self._certificate_snapshot:
            self._certificate_snapshot = (certificate,)
        else:
            self._certificate_snapshot = (
                self._certificate_snapshot[-1],
                certificate,
            )
        self._confirmation_count = len(self._certificate_snapshot)
        self._last_certificate_evidence = int(job.evidence_sequence)
        self._last_candidate_rad = candidate
        self._last_residual_sign = residual_sign
        self._last_certificate_handoff_stamp_ns = int(live.handoff_stamp_ns)
        authorized = (
            self._confirmation_count >= self.limits.required_certificates
        )
        reason = (
            AsyncActiveReason.AUTHORIZED
            if authorized
            else AsyncActiveReason.AWAITING_CONFIRMATION
        )
        return self._decision(
            reason,
            authorized=authorized,
            candidate=candidate,
            core_admitted=True,
            identity_valid=True,
            handoff_age_ms=handoff_age_ms,
            live_scan_age_ms=live_scan_age_ms,
            worker_runtime_ms=worker_runtime_ms,
            queue_delay_ms=queue_delay_ms,
            result_wait_ms=result_wait_ms,
            base_delta_rad=base_delta,
            target_delta_rad=target_delta,
            previous_delta_rad=previous_delta,
        )


__all__ = (
    "ASYNC_ACTIVE_REASON_CODES",
    "AsyncActiveReason",
    "DEFAULT_LIMITS",
    "SnLptgAsyncActiveDirectWorker",
    "SnLptgAsyncActiveSingleFlightWorker",
    "SnLptgAsyncActiveDecision",
    "SnLptgAsyncActiveGate",
    "SnLptgAsyncActiveLimits",
    "SnLptgCertificateSnapshot",
    "SnLptgDueFrameContext",
    "SnLptgHeldFrameContext",
    "charged_receipt_age_s",
    "compact_sn_lptg_shadow_result",
    "run_sn_lptg_async_active_direct_worker",
    "run_sn_lptg_async_active_job",
)
