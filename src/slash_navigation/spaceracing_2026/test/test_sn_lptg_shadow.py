"""Pure tests for the pickle-safe SN-LPTG process-worker boundary."""

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.sn_lptg import (  # noqa: E402
    SnLptgConfig,
    SnLptgDecision,
    prepare_sn_lptg_scan,
)
from spaceracing_2026.sn_lptg_shadow import (  # noqa: E402
    SnLptgShadowJob,
    SnLptgShadowResult,
    initialize_sn_lptg_shadow_worker,
    run_sn_lptg_shadow_job,
)
import spaceracing_2026.sn_lptg_shadow as shadow_module  # noqa: E402


def _job(**overrides):
    values = dict(
        authorization_epoch=7,
        evidence_sequence=101,
        selected_gap_index=23,
        selected_is_latest=True,
        source_stamp_ns=1_000_000_123,
        receipt_stamp_ns=1_001_000_456,
        submit_stamp_ns=1_001_100_000,
        ranges=tuple([math.inf] * 181),
        angle_min_rad=-math.pi / 2.0,
        angle_increment_rad=math.pi / 180.0,
        range_min_m=0.05,
        range_max_m=12.0,
        receipt_age_s=0.01,
        base_steering_rad=0.08,
        target_heading_rad=0.10,
        previous_steering_rad=0.075,
        parent_speed_mps=2.0,
        measured_speed_mps=1.9,
        negative_evidence=False,
        allowed_steering_interval_rad=(-0.22, 0.22),
        config=SnLptgConfig(compute_budget_ms=15.0),
    )
    values.update(overrides)
    return SnLptgShadowJob(**values)


def _prepared(job):
    return prepare_sn_lptg_scan(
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


def _decision(job, *, admitted=True, reason="selected_sn_lptg"):
    return SnLptgDecision(
        selected_steering_rad=(
            job.base_steering_rad + 0.01 if admitted else job.base_steering_rad
        ),
        selected_speed_mps=job.parent_speed_mps,
        proposed_steering_rad=job.base_steering_rad + 0.01,
        proposed_residual_rad=0.01,
        admitted=admitted,
        reason=reason,
        common_gate_distance_m=1.8,
        target_heading_rad=job.target_heading_rad,
        time_gradient_s_per_rad=-0.5,
        predicted_time_gain_s=0.01,
        required_time_gain_s=0.002,
        compute_time_ms=3.0,
        source_stamp_ns=job.source_stamp_ns,
        receipt_stamp_ns=job.receipt_stamp_ns,
        scan_age_s=job.receipt_age_s,
        evaluations=(),
    )


def _clock(monkeypatch, values):
    iterator = iter(values)
    monkeypatch.setattr(shadow_module, "_monotonic_ns", lambda: next(iterator))


def test_job_is_deeply_immutable_for_scan_and_interval_and_pickle_roundtrips():
    ranges = [math.inf] * 181
    interval = [-0.22, 0.22]
    job = _job(ranges=ranges, allowed_steering_interval_rad=interval)
    ranges[90] = 0.1
    interval[0] = -0.01

    assert isinstance(job.ranges, tuple)
    assert math.isinf(job.ranges[90])
    assert job.allowed_steering_interval_rad == (-0.22, 0.22)
    with pytest.raises(FrozenInstanceError):
        job.parent_speed_mps = 3.0

    restored = pickle.loads(pickle.dumps(job))
    assert restored == job
    assert pickle.loads(pickle.dumps(run_sn_lptg_shadow_job)) is run_sn_lptg_shadow_job
    assert (
        pickle.loads(pickle.dumps(initialize_sn_lptg_shadow_worker))
        is initialize_sn_lptg_shadow_worker
    )


def test_worker_echoes_strict_identity_and_total_runtime_includes_both_stages(
    monkeypatch,
):
    job = _job()
    scan = _prepared(job)
    observed = {}

    def fake_prepare(*args, **kwargs):
        observed["prepare"] = (args, kwargs)
        return scan

    def fake_evaluate(*args, **kwargs):
        observed["evaluate"] = (args, kwargs)
        return _decision(job)

    monkeypatch.setattr(shadow_module, "prepare_sn_lptg_scan", fake_prepare)
    monkeypatch.setattr(shadow_module, "evaluate_sn_lptg", fake_evaluate)
    _clock(monkeypatch, (1_000_000_000, 1_002_000_000, 1_006_000_000))

    result = run_sn_lptg_shadow_job(job)

    assert isinstance(result, SnLptgShadowResult)
    assert result.evidence_identity == job.evidence_identity
    assert result.control_identity == job.control_identity
    assert result.submit_stamp_ns == job.submit_stamp_ns
    assert result.worker_started_ns == 1_000_000_000
    assert result.worker_finished_ns == 1_006_000_000
    assert result.scan_prepare_time_ms == pytest.approx(2.0)
    assert result.evaluation_time_ms == pytest.approx(4.0)
    assert result.worker_runtime_ms == pytest.approx(6.0)
    assert result.worker_runtime_ms == pytest.approx(
        result.scan_prepare_time_ms + result.evaluation_time_ms
    )
    assert result.prepared_scan_valid is True
    assert result.informed_beam_count == scan.informed_beam_count
    assert result.decision.admitted is True
    assert observed["prepare"][0][0] == job.ranges
    assert observed["evaluate"][1]["previous_steering_rad"] == pytest.approx(
        job.previous_steering_rad
    )
    assert observed["evaluate"][1]["allowed_steering_interval_rad"] == (
        -0.22,
        0.22,
    )

    restored = pickle.loads(pickle.dumps(result))
    assert restored.control_identity == result.control_identity
    assert restored.decision == result.decision


@pytest.mark.parametrize(
    "override",
    (
        {"base_steering_rad": math.nan},
        {"target_heading_rad": math.inf},
        {"measured_speed_mps": math.nan},
        {"angle_increment_rad": math.nan},
        {"allowed_steering_interval_rad": (-0.2, math.inf)},
    ),
)
def test_nonfinite_control_or_metadata_fast_fails_before_scan_work(
    monkeypatch, override
):
    job = _job(**override)
    monkeypatch.setattr(
        shadow_module,
        "prepare_sn_lptg_scan",
        lambda *args, **kwargs: pytest.fail("scan preparation must not run"),
    )
    monkeypatch.setattr(
        shadow_module,
        "evaluate_sn_lptg",
        lambda *args, **kwargs: pytest.fail("evaluation must not run"),
    )
    _clock(monkeypatch, (10, 20))

    result = run_sn_lptg_shadow_job(job)

    assert result.decision.admitted is False
    assert result.decision.reason == "nonfinite_shadow_job"
    assert math.isfinite(result.decision.selected_steering_rad)
    assert math.isfinite(result.decision.selected_speed_mps)
    assert result.prepared_scan_valid is False
    assert result.informed_beam_count == 0


def test_laser_no_return_inf_and_unknown_nan_are_not_scalar_fast_fail(monkeypatch):
    ranges = [math.inf] * 181
    ranges[0] = math.nan
    job = _job(ranges=ranges)
    scan = _prepared(job)
    called = []
    monkeypatch.setattr(
        shadow_module,
        "prepare_sn_lptg_scan",
        lambda *args, **kwargs: called.append("prepare") or scan,
    )
    monkeypatch.setattr(
        shadow_module,
        "evaluate_sn_lptg",
        lambda *args, **kwargs: called.append("evaluate") or _decision(job),
    )
    _clock(monkeypatch, (0, 1_000_000, 2_000_000))

    result = run_sn_lptg_shadow_job(job)

    assert called == ["prepare", "evaluate"]
    assert result.decision.admitted is True


def test_negative_evidence_never_enters_scan_work(monkeypatch):
    job = _job(negative_evidence=True)
    monkeypatch.setattr(
        shadow_module,
        "prepare_sn_lptg_scan",
        lambda *args, **kwargs: pytest.fail("scan preparation must not run"),
    )
    monkeypatch.setattr(
        shadow_module,
        "evaluate_sn_lptg",
        lambda *args, **kwargs: pytest.fail("evaluation must not run"),
    )
    _clock(monkeypatch, (100, 200))

    result = run_sn_lptg_shadow_job(job)

    assert result.decision.reason == "negative_evidence"
    assert result.decision.admitted is False
    assert result.decision.selected_steering_rad == pytest.approx(
        job.base_steering_rad
    )


def test_selected_latest_flag_is_provenance_not_a_freshness_gate(monkeypatch):
    # False means the current primary KeepLast(1) scan was selected rather
    # than the newer shield-side snapshot.  Its explicit receipt age remains
    # authoritative and the worker must not misclassify it as stale.
    job = _job(selected_is_latest=False)
    scan = _prepared(job)
    called = []
    monkeypatch.setattr(
        shadow_module,
        "prepare_sn_lptg_scan",
        lambda *args, **kwargs: called.append("prepare") or scan,
    )
    monkeypatch.setattr(
        shadow_module,
        "evaluate_sn_lptg",
        lambda *args, **kwargs: called.append("evaluate") or _decision(job),
    )
    _clock(monkeypatch, (0, 1_000_000, 2_000_000))

    result = run_sn_lptg_shadow_job(job)

    assert called == ["prepare", "evaluate"]
    assert result.selected_is_latest is False
    assert result.decision.admitted is True


def test_scan_preparation_time_is_charged_to_worker_deadline(monkeypatch):
    job = _job(config=SnLptgConfig(compute_budget_ms=15.0))
    scan = _prepared(job)
    monkeypatch.setattr(
        shadow_module, "prepare_sn_lptg_scan", lambda *args, **kwargs: scan
    )
    monkeypatch.setattr(
        shadow_module,
        "evaluate_sn_lptg",
        lambda *args, **kwargs: pytest.fail("expired job must not evaluate"),
    )
    _clock(monkeypatch, (0, 16_000_000))

    result = run_sn_lptg_shadow_job(job)

    assert result.worker_runtime_ms == pytest.approx(16.0)
    assert result.scan_prepare_time_ms == pytest.approx(16.0)
    assert result.evaluation_time_ms == pytest.approx(0.0)
    assert result.prepared_scan_valid is True
    assert result.decision.reason == "compute_deadline"
    assert result.decision.admitted is False


def test_post_evaluation_total_deadline_revokes_an_admitted_candidate(monkeypatch):
    job = _job(config=SnLptgConfig(compute_budget_ms=15.0))
    scan = _prepared(job)
    monkeypatch.setattr(
        shadow_module, "prepare_sn_lptg_scan", lambda *args, **kwargs: scan
    )
    monkeypatch.setattr(
        shadow_module, "evaluate_sn_lptg", lambda *args, **kwargs: _decision(job)
    )
    _clock(monkeypatch, (0, 2_000_000, 16_000_000))

    result = run_sn_lptg_shadow_job(job)

    assert result.worker_runtime_ms == pytest.approx(16.0)
    assert result.decision.reason == "compute_deadline"
    assert result.decision.admitted is False
    assert result.decision.selected_steering_rad == pytest.approx(
        job.base_steering_rad
    )
    assert result.decision.selected_speed_mps == pytest.approx(job.parent_speed_mps)
    assert result.decision.compute_time_ms == pytest.approx(16.0)


def test_invalid_scan_is_delegated_to_core_as_exact_parent_fallback(monkeypatch):
    job = _job(ranges=(math.inf,) * 4)
    _clock(monkeypatch, (0, 1_000_000, 2_000_000))

    result = run_sn_lptg_shadow_job(job)

    assert result.prepared_scan_valid is False
    assert result.decision.admitted is False
    assert result.decision.reason == "no_valid_scan"
    assert result.decision.selected_steering_rad == pytest.approx(
        job.base_steering_rad
    )
    assert result.decision.selected_speed_mps == pytest.approx(job.parent_speed_mps)


def test_worker_rejects_objects_without_a_trustworthy_identity():
    with pytest.raises(TypeError, match="SnLptgShadowJob"):
        run_sn_lptg_shadow_job({"ranges": ()})
