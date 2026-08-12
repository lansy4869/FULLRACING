"""Contracts for the separate paper campaign orchestrator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_campaign():
    path = ROOT / "tools/run_paper_campaign.py"
    spec = importlib.util.spec_from_file_location("run_paper_campaign", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def metrics(
    *,
    status="completed",
    reason="duration_reached",
    laps=1,
    first_lap=80.0,
    collisions=0,
    resets=0,
    nonfinite=0,
    cleanup=True,
):
    return {
        "lap_count": laps,
        "first_lap_time_s": first_lap,
        "collision_count": collisions,
        "reset_count": resets,
        "command_finite_violations": nonfinite,
        "evidence": {
            "outcome": {"status": status, "reason": reason},
            "cleanup_proof": {
                "cleanup_complete": cleanup,
                "cleanup_evidence_failures": [],
                "recorder_sigint_sent": True,
                "expected_pgids": [10, 20],
                "absent_pgids": [20, 10],
            },
        },
    }


def test_anchor_plan_is_an_exact_ordered_eighteen_cell_grid():
    campaign = load_campaign()
    matrix = campaign.load_matrix()
    cells = campaign.expected_cells(matrix, "anchor")
    assert len(cells) == 18
    assert cells[0] == {"track": "mco", "method": "battle", "seed": 12345}
    assert cells[-1] == {
        "track": "gbr",
        "method": "rhp_fixed",
        "seed": 12345,
    }
    assert len(
        {(cell["track"], cell["method"], cell["seed"]) for cell in cells}
    ) == 18


def test_empty_metrics_reports_the_durable_finalization_failure(tmp_path):
    campaign = load_campaign()
    leaf = tmp_path / "run/method/track/seed"
    leaf.mkdir(parents=True)
    (leaf / "metrics.json").write_text("{}\n", encoding="utf-8")
    events = (
        {"event": "case_running", "time_s": 1.0},
        {
            "event": "evidence_finalization_failed",
            "time_s": 2.0,
            "error_type": "EvidenceFinalizationError",
            "reason": "planner transaction mismatch",
        },
    )
    (leaf / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )

    assert campaign.evidence_failure_reason(tmp_path) == (
        "evidence finalization failed: planner transaction mismatch"
    )


@pytest.mark.parametrize("runner_exit", (0, 1))
def test_completed_lap_is_valid_even_when_a_metric_gate_returns_one(runner_exit):
    campaign = load_campaign()
    assert campaign.classify_metrics(metrics(), runner_exit) == (
        "VALID",
        "clean_completion",
    )


def test_completed_no_lap_remains_a_valid_timeout_result():
    campaign = load_campaign()
    value = metrics(laps=0, first_lap=None)
    assert campaign.classify_metrics(value, 1) == ("VALID", "timeout_no_lap")


def test_collision_dnf_is_valid_algorithm_evidence_not_infrastructure_failure():
    campaign = load_campaign()
    value = metrics(
        status="collision",
        reason="collision_observed",
        laps=0,
        first_lap=None,
        collisions=1,
    )
    assert campaign.classify_metrics(value, 1) == ("VALID", "collision_dnf")


def test_collision_after_a_completed_lap_remains_valid_dnf_evidence():
    campaign = load_campaign()
    value = metrics(
        status="collision",
        reason="collision_observed",
        laps=1,
        first_lap=80.0,
        collisions=1,
    )
    assert campaign.classify_metrics(value, 1) == ("VALID", "collision_dnf")


def test_collision_evidence_requires_the_runner_collision_exit_code():
    campaign = load_campaign()
    value = metrics(
        status="collision",
        reason="collision_observed",
        laps=0,
        first_lap=None,
        collisions=1,
    )
    assert campaign.classify_metrics(value, 0) == (
        "INVALID",
        "infrastructure_failure",
    )


@pytest.mark.parametrize(
    "reason",
    (
        "required process bridge exited with 17",
        "evidence_failure: disk_full",
        "disk_full",
    ),
)
def test_generic_dnf_is_never_silently_counted_as_algorithm_failure(reason):
    campaign = load_campaign()
    value = metrics(status="dnf", reason=reason, laps=0, first_lap=None)
    assert campaign.classify_metrics(value, 1) == (
        "INVALID",
        "infrastructure_failure",
    )


def test_cleanup_requires_real_recorder_sigint_and_non_bool_pgids():
    campaign = load_campaign()
    missing_sigint = metrics()
    missing_sigint["evidence"]["cleanup_proof"]["recorder_sigint_sent"] = False
    assert campaign.classify_metrics(missing_sigint, 1)[0] == "INVALID"
    bool_pgids = metrics()
    bool_pgids["evidence"]["cleanup_proof"]["expected_pgids"] = [True]
    bool_pgids["evidence"]["cleanup_proof"]["absent_pgids"] = [1]
    assert campaign.classify_metrics(bool_pgids, 1)[0] == "INVALID"


@pytest.mark.parametrize(
    "value,runner_exit",
    (
        (metrics(cleanup=False), 1),
        (metrics(), 2),
        (metrics(collisions=1), 1),
        (
            metrics(
                status="collision",
                reason="collision_observed",
                laps=0,
                first_lap=None,
                collisions=0,
            ),
            1,
        ),
    ),
)
def test_contradictory_or_incomplete_evidence_fails_closed(value, runner_exit):
    campaign = load_campaign()
    assert campaign.classify_metrics(value, runner_exit) == (
        "INVALID",
        "infrastructure_failure",
    )


@pytest.mark.parametrize("field", ("reset_count", "command_finite_violations"))
def test_complete_invalid_control_is_retained_as_algorithm_negative(field):
    campaign = load_campaign()
    value = metrics(laps=0, first_lap=None)
    value[field] = 1
    assert campaign.classify_metrics(value, 1) == ("VALID", "invalid_control")


def test_duplicate_profile_cell_is_rejected():
    campaign = load_campaign()
    matrix = dict(campaign.load_matrix())
    profiles = dict(matrix["profiles"])
    anchor = dict(profiles["anchor"])
    anchor["cells"] = list(anchor["cells"]) + [dict(anchor["cells"][0])]
    profiles["anchor"] = anchor
    matrix["profiles"] = profiles
    with pytest.raises(campaign.CampaignError, match="duplicate"):
        campaign.expected_cells(matrix, "anchor")


def test_fresh_smoke_plan_freezes_and_revalidates_every_manifest(tmp_path):
    campaign = load_campaign()
    matrix = campaign.load_matrix()
    plan = campaign.create_plan(
        tmp_path, matrix, "smoke", "a" * 40, "simulation-test"
    )
    campaign.validate_frozen_plan(tmp_path, plan, matrix, "smoke")
    assert plan["expected_cell_count"] == 6
    assert len(list((tmp_path / "planned_manifests").glob("*.yaml"))) == 6
    assert (tmp_path / "manifest_registry.sha256").is_file()


def test_frozen_plan_rejects_manifest_or_cell_path_tampering(tmp_path):
    campaign = load_campaign()
    matrix = campaign.load_matrix()
    plan = campaign.create_plan(
        tmp_path, matrix, "smoke", "a" * 40, "simulation-test"
    )
    manifest = tmp_path / plan["cells"][0]["generated_manifest"]
    manifest.write_text(manifest.read_text(encoding="utf-8") + "# tamper\n")
    with pytest.raises(campaign.CampaignError, match="manifest hash changed"):
        campaign.validate_frozen_plan(tmp_path, plan, matrix, "smoke")
    plan["cells"][0]["result_root"] = "../escape"
    with pytest.raises(campaign.CampaignError, match="result_root"):
        campaign.validate_frozen_plan(tmp_path, plan, matrix, "smoke")


def test_status_jsonl_rejects_nonfinite_tokens(tmp_path):
    campaign = load_campaign()
    status = tmp_path / "campaign_status.jsonl"
    status.write_text('{"runner_exit_code": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        campaign.load_statuses(status)
