"""Pickle-safe process-worker boundary for SN-LPTG.

The ROS-facing controller must never send mutable messages or node objects to
the shadow process.  This module therefore defines one frozen, self-contained
job made only from scan primitives, scalar parent state and
:class:`SnLptgConfig`, plus one frozen result that echoes every authorization
identity needed at handoff.  ``run_sn_lptg_shadow_job`` is deliberately a
module-level function so it can be used with the ``spawn`` multiprocessing
start method.

The worker deadline covers both ``prepare_sn_lptg_scan`` and
``evaluate_sn_lptg``.  A caller still has to enforce its independent handoff
age and re-check the echoed identity against the live parent state.
"""

from dataclasses import dataclass, replace
import math
import time
from typing import Optional, Tuple

from .sn_lptg import (
    SnLptgConfig,
    SnLptgDecision,
    SnLptgScan,
    evaluate_sn_lptg,
    prepare_sn_lptg_scan,
    warm_sn_lptg_kernels,
)


ShadowIdentity = Tuple[int, int, int, bool, int, int]
ShadowControlIdentity = Tuple[
    int,
    int,
    int,
    bool,
    int,
    int,
    float,
    float,
    float,
    float,
    float,
]


@dataclass(frozen=True)
class SnLptgShadowJob:
    """One immutable latest-scan counterfactual evaluation request.

    ``ranges`` is copied to a tuple during construction.  Consequently a ROS
    callback can release or mutate its source message without changing an
    already submitted job.  IEEE ``+inf`` and ``NaN`` values are retained:
    they are legitimate LaserScan no-return/unknown primitives and are dealt
    with by ``prepare_sn_lptg_scan``.
    """

    authorization_epoch: int
    evidence_sequence: int
    selected_gap_index: int
    selected_is_latest: bool
    source_stamp_ns: int
    receipt_stamp_ns: int
    submit_stamp_ns: int
    ranges: Tuple[float, ...]
    angle_min_rad: float
    angle_increment_rad: float
    range_min_m: float
    range_max_m: float
    receipt_age_s: float
    base_steering_rad: float
    target_heading_rad: float
    previous_steering_rad: float
    parent_speed_mps: float
    measured_speed_mps: float
    negative_evidence: bool = False
    allowed_steering_interval_rad: Optional[Tuple[float, float]] = None
    config: SnLptgConfig = SnLptgConfig()

    def __post_init__(self):
        if not isinstance(self.config, SnLptgConfig):
            raise TypeError("config must be a frozen SnLptgConfig")
        try:
            immutable_ranges = tuple(float(value) for value in self.ranges)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("ranges must be a one-dimensional numeric iterable") from exc
        object.__setattr__(self, "ranges", immutable_ranges)
        if self.allowed_steering_interval_rad is not None:
            try:
                interval = tuple(
                    float(value) for value in self.allowed_steering_interval_rad
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise TypeError("allowed steering interval must be numeric") from exc
            if len(interval) != 2:
                raise ValueError("allowed steering interval must contain two values")
            object.__setattr__(self, "allowed_steering_interval_rad", interval)

    @property
    def evidence_identity(self) -> ShadowIdentity:
        """Identity that must still describe the selected live scan/gap."""

        return (
            self.authorization_epoch,
            self.evidence_sequence,
            self.selected_gap_index,
            self.selected_is_latest,
            self.source_stamp_ns,
            self.receipt_stamp_ns,
        )

    @property
    def control_identity(self) -> ShadowControlIdentity:
        """Strict evidence plus parent-command identity for final handoff."""

        return self.evidence_identity + (
            self.base_steering_rad,
            self.target_heading_rad,
            self.previous_steering_rad,
            self.parent_speed_mps,
            self.measured_speed_mps,
        )


@dataclass(frozen=True)
class SnLptgShadowResult:
    """Completed worker result with an explicit, strictly matchable identity."""

    authorization_epoch: int
    evidence_sequence: int
    selected_gap_index: int
    selected_is_latest: bool
    source_stamp_ns: int
    receipt_stamp_ns: int
    submit_stamp_ns: int
    base_steering_rad: float
    target_heading_rad: float
    previous_steering_rad: float
    parent_speed_mps: float
    measured_speed_mps: float
    worker_started_ns: int
    worker_finished_ns: int
    scan_prepare_time_ms: float
    evaluation_time_ms: float
    worker_runtime_ms: float
    prepared_scan_valid: bool
    informed_beam_count: int
    decision: SnLptgDecision

    @property
    def evidence_identity(self) -> ShadowIdentity:
        return (
            self.authorization_epoch,
            self.evidence_sequence,
            self.selected_gap_index,
            self.selected_is_latest,
            self.source_stamp_ns,
            self.receipt_stamp_ns,
        )

    @property
    def control_identity(self) -> ShadowControlIdentity:
        return self.evidence_identity + (
            self.base_steering_rad,
            self.target_heading_rad,
            self.previous_steering_rad,
            self.parent_speed_mps,
            self.measured_speed_mps,
        )


# Kept as an indirection so timing semantics can be tested without sleeping.
_monotonic_ns = time.perf_counter_ns


def initialize_sn_lptg_shadow_worker():
    """Pickle-safe process initializer that removes JIT warm-up from jobs."""

    warm_sn_lptg_kernels()


def _valid_integer(value, minimum):
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= minimum
    )


def _job_scalar_reason(job):
    """Return a fail-fast reason without rejecting valid non-finite beams."""

    if not isinstance(job, SnLptgShadowJob):
        return "invalid_shadow_job"
    if not all((
        _valid_integer(job.authorization_epoch, 0),
        _valid_integer(job.evidence_sequence, 0),
        _valid_integer(job.selected_gap_index, -1),
        _valid_integer(job.source_stamp_ns, 0),
        _valid_integer(job.receipt_stamp_ns, 0),
        _valid_integer(job.submit_stamp_ns, 0),
        isinstance(job.selected_is_latest, bool),
        isinstance(job.negative_evidence, bool),
    )):
        return "invalid_shadow_identity"
    numeric = (
        job.angle_min_rad,
        job.angle_increment_rad,
        job.range_min_m,
        job.range_max_m,
        job.receipt_age_s,
        job.base_steering_rad,
        job.target_heading_rad,
        job.previous_steering_rad,
        job.parent_speed_mps,
        job.measured_speed_mps,
    )
    try:
        finite = all(math.isfinite(float(value)) for value in numeric)
    except (TypeError, ValueError, OverflowError):
        finite = False
    if not finite:
        return "nonfinite_shadow_job"
    if job.allowed_steering_interval_rad is not None and not all(
        math.isfinite(value) for value in job.allowed_steering_interval_rad
    ):
        return "nonfinite_shadow_job"
    return None


def _finite_float_or(value, fallback, *, nonnegative=False):
    try:
        resolved = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(fallback)
    if not math.isfinite(resolved) or (nonnegative and resolved < 0.0):
        return float(fallback)
    return resolved


def _fallback_decision(job, reason, runtime_ms, prepared_scan=None):
    """Build a command-finite parent fallback without entering the core."""

    base = getattr(job, "base_steering_rad", 0.0)
    speed = getattr(job, "parent_speed_mps", 0.0)
    heading = getattr(job, "target_heading_rad", 0.0)
    base = _finite_float_or(base, 0.0)
    speed = _finite_float_or(speed, 0.0, nonnegative=True)
    heading = _finite_float_or(heading, 0.0)
    config = job.config if isinstance(job, SnLptgShadowJob) else SnLptgConfig()
    if isinstance(prepared_scan, SnLptgScan):
        source_stamp_ns = prepared_scan.source_stamp_ns
        receipt_stamp_ns = prepared_scan.receipt_stamp_ns
        scan_age_s = prepared_scan.receipt_age_s
    else:
        source_stamp_ns = (
            job.source_stamp_ns
            if isinstance(job, SnLptgShadowJob)
            and _valid_integer(job.source_stamp_ns, 0)
            else 0
        )
        receipt_stamp_ns = (
            job.receipt_stamp_ns
            if isinstance(job, SnLptgShadowJob)
            and _valid_integer(job.receipt_stamp_ns, 0)
            else 0
        )
        scan_age_s = (
            _finite_float_or(job.receipt_age_s, math.nan, nonnegative=True)
            if isinstance(job, SnLptgShadowJob)
            else math.nan
        )
    return SnLptgDecision(
        selected_steering_rad=base,
        selected_speed_mps=speed,
        proposed_steering_rad=base,
        proposed_residual_rad=0.0,
        admitted=False,
        reason=str(reason),
        common_gate_distance_m=math.nan,
        target_heading_rad=heading,
        time_gradient_s_per_rad=math.nan,
        predicted_time_gain_s=math.nan,
        required_time_gain_s=(
            config.base_error_bound_s
            + config.candidate_error_bound_s
            + config.minimum_robust_time_gain_s
        ),
        compute_time_ms=max(float(runtime_ms), 0.0),
        source_stamp_ns=int(source_stamp_ns),
        receipt_stamp_ns=int(receipt_stamp_ns),
        scan_age_s=float(scan_age_s),
        evaluations=(),
    )


def _result(job, started_ns, prepared_ns, finished_ns, prepared_scan, decision):
    total_ms = max(finished_ns - started_ns, 0) * 1.0e-6
    prepare_ms = max(prepared_ns - started_ns, 0) * 1.0e-6
    evaluation_ms = max(finished_ns - prepared_ns, 0) * 1.0e-6
    prepared_valid = isinstance(prepared_scan, SnLptgScan)
    return SnLptgShadowResult(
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
        worker_started_ns=started_ns,
        worker_finished_ns=finished_ns,
        scan_prepare_time_ms=prepare_ms,
        evaluation_time_ms=evaluation_ms,
        worker_runtime_ms=total_ms,
        prepared_scan_valid=bool(prepared_valid),
        informed_beam_count=(
            int(prepared_scan.informed_beam_count) if prepared_valid else 0
        ),
        decision=decision,
    )


def run_sn_lptg_shadow_job(job):
    """Prepare and evaluate one job; suitable for ``ProcessPoolExecutor``.

    Exactly one total deadline is enforced.  In particular, an otherwise
    admitted decision is revoked when scan conversion makes the complete
    worker runtime exceed ``config.compute_budget_ms``.
    """

    started_ns = _monotonic_ns()
    reason = _job_scalar_reason(job)
    if reason is not None:
        # A non-Job cannot be represented by SnLptgShadowResult because it has
        # no trustworthy identity to echo; reject this programming error.
        if not isinstance(job, SnLptgShadowJob):
            raise TypeError("run_sn_lptg_shadow_job requires SnLptgShadowJob")
        finished_ns = _monotonic_ns()
        decision = _fallback_decision(
            job, reason, (finished_ns - started_ns) * 1.0e-6
        )
        return _result(job, started_ns, started_ns, finished_ns, None, decision)

    if job.negative_evidence:
        finished_ns = _monotonic_ns()
        decision = _fallback_decision(
            job, "negative_evidence", (finished_ns - started_ns) * 1.0e-6
        )
        return _result(job, started_ns, started_ns, finished_ns, None, decision)

    prepared_scan = prepare_sn_lptg_scan(
        job.ranges,
        job.angle_min_rad,
        job.angle_increment_rad,
        job.range_min_m,
        job.range_max_m,
        job.source_stamp_ns,
        job.receipt_age_s,
        receipt_stamp_ns=job.receipt_stamp_ns,
        config=job.config,
    )
    prepared_ns = _monotonic_ns()
    elapsed_after_prepare_ms = (prepared_ns - started_ns) * 1.0e-6
    if elapsed_after_prepare_ms > job.config.compute_budget_ms:
        decision = _fallback_decision(
            job, "compute_deadline", elapsed_after_prepare_ms, prepared_scan
        )
        return _result(
            job, started_ns, prepared_ns, prepared_ns,
            prepared_scan, decision,
        )

    decision = evaluate_sn_lptg(
        prepared_scan,
        job.base_steering_rad,
        job.parent_speed_mps,
        job.measured_speed_mps,
        job.target_heading_rad,
        previous_steering_rad=job.previous_steering_rad,
        negative_evidence=False,
        allowed_steering_interval_rad=job.allowed_steering_interval_rad,
        config=job.config,
    )
    finished_ns = _monotonic_ns()
    total_ms = (finished_ns - started_ns) * 1.0e-6
    if decision.admitted and total_ms > job.config.compute_budget_ms:
        decision = replace(
            decision,
            selected_steering_rad=float(job.base_steering_rad),
            selected_speed_mps=float(job.parent_speed_mps),
            admitted=False,
            reason="compute_deadline",
            compute_time_ms=float(total_ms),
        )
    return _result(
        job, started_ns, prepared_ns, finished_ns,
        prepared_scan, decision,
    )


__all__ = (
    "ShadowControlIdentity",
    "ShadowIdentity",
    "SnLptgShadowJob",
    "SnLptgShadowResult",
    "initialize_sn_lptg_shadow_worker",
    "run_sn_lptg_shadow_job",
)
