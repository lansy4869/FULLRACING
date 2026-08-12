from pathlib import Path

import pytest

from tools.run_simulation import load_matrix, summarize


def metrics(
    lap_time,
    *,
    outcome="completed",
    reason="duration_reached",
    collision_count=0,
    reset_count=0,
    command_finite_violations=0,
    minimum_clearance_m=0.50,
):
    return {
        "lap_count": 0 if lap_time is None else 1,
        "first_lap_time_s": lap_time,
        "collision_count": collision_count,
        "reset_count": reset_count,
        "command_finite_violations": command_finite_violations,
        "minimum_clearance_m": minimum_clearance_m,
        "evidence": {"outcome": {"status": outcome, "reason": reason}},
    }


def rows(tmp_path):
    values = {
        ("mco", "battle"): metrics(85.0),
        ("mco", "v9"): metrics(79.0),
        ("aut", "battle"): metrics(46.0),
        ("aut", "v9"): metrics(43.0),
        ("gbr", "battle"): metrics(95.0),
        ("gbr", "v9"): metrics(90.0),
    }
    return [
        {
            "track": track,
            "variant": variant,
            "runner_exit_code": 0,
            "metrics_path": Path(tmp_path) / "metrics.json",
            "metrics": value,
        }
        for (track, variant), value in values.items()
    ]


def row_for(evidence_rows, track, variant):
    return next(
        row
        for row in evidence_rows
        if (row["track"], row["variant"]) == (track, variant)
    )


def make_summary(tmp_path, evidence_rows):
    matrix, profile = load_matrix("full")
    return summarize(
        tmp_path,
        "full",
        profile,
        evidence_rows,
        "PASS",
        matrix["acceptance"],
    )


def check_passed(report, name):
    return next(
        check["passed"]
        for check in report["performance_checks"]
        if check["name"] == name
    )


@pytest.mark.parametrize("track", ("mco", "aut", "gbr"))
@pytest.mark.parametrize(
    ("outcome", "reason", "collision_count"),
    (
        ("dnf", "required_process_exited", 0),
        ("collision", "collision_observed", 1),
    ),
)
def test_summary_rejects_any_candidate_noncompletion(
    tmp_path,
    track,
    outcome,
    reason,
    collision_count,
):
    evidence_rows = rows(tmp_path)
    candidate = row_for(evidence_rows, track, "v9")
    candidate["runner_exit_code"] = 1
    candidate["metrics"] = metrics(
        1.0,
        outcome=outcome,
        reason=reason,
        collision_count=collision_count,
    )
    report = make_summary(tmp_path, evidence_rows)
    assert report["infrastructure_integrity"] == "FAIL"
    assert report["performance_reproduction"] == "FAIL"
    assert check_passed(report, "{}_v9_safety".format(track)) is False


def test_summary_accepts_measured_gbr_battle_collision_as_valid_evidence(
    tmp_path,
):
    evidence_rows = rows(tmp_path)
    battle = row_for(evidence_rows, "gbr", "battle")
    battle["runner_exit_code"] = 1
    battle["metrics"] = metrics(
        None,
        outcome="collision",
        reason="collision_observed",
        collision_count=1,
        minimum_clearance_m=0.0,
    )
    report = make_summary(tmp_path, evidence_rows)
    assert report["infrastructure_integrity"] == "PASS"
    assert report["performance_reproduction"] == "PASS"
    assert report["absolute_clearance_acceptance"] == "FAIL"
    assert check_passed(report, "gbr_v9_completion_or_speed_dominance") is True


@pytest.mark.parametrize("track", ("mco", "aut"))
def test_summary_rejects_battle_collision_outside_frozen_gbr_case(
    tmp_path,
    track,
):
    evidence_rows = rows(tmp_path)
    battle = row_for(evidence_rows, track, "battle")
    battle["runner_exit_code"] = 1
    battle["metrics"] = metrics(
        None,
        outcome="collision",
        reason="collision_observed",
        collision_count=1,
    )
    report = make_summary(tmp_path, evidence_rows)
    assert report["infrastructure_integrity"] == "FAIL"
    assert report["performance_reproduction"] == "FAIL"
    assert check_passed(
        report, "{}_v9_faster_than_battle".format(track)
    ) is False


def test_summary_rejects_generic_gbr_battle_dnf(tmp_path):
    evidence_rows = rows(tmp_path)
    battle = row_for(evidence_rows, "gbr", "battle")
    battle["runner_exit_code"] = 1
    battle["metrics"] = metrics(
        None,
        outcome="dnf",
        reason="required_process_exited",
    )
    report = make_summary(tmp_path, evidence_rows)
    assert report["infrastructure_integrity"] == "FAIL"
    assert report["performance_reproduction"] == "FAIL"
    assert check_passed(report, "gbr_v9_completion_or_speed_dominance") is False


def test_summary_does_not_treat_completed_without_a_lap_as_dominance(tmp_path):
    evidence_rows = rows(tmp_path)
    battle = row_for(evidence_rows, "gbr", "battle")
    battle["runner_exit_code"] = 1
    battle["metrics"] = metrics(None)
    report = make_summary(tmp_path, evidence_rows)
    assert report["infrastructure_integrity"] == "PASS"
    assert report["performance_reproduction"] == "FAIL"
    assert check_passed(report, "gbr_v9_completion_or_speed_dominance") is False


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    (
        ("runner_exit_code", 0),
        ("lap_count", 1),
        ("first_lap_time_s", 59.04),
        ("collision_count", 0),
        ("reset_count", 1),
        ("command_finite_violations", 1),
    ),
)
def test_summary_rejects_contradictory_gbr_collision_contract(
    tmp_path,
    field,
    invalid_value,
):
    evidence_rows = rows(tmp_path)
    battle = row_for(evidence_rows, "gbr", "battle")
    battle["runner_exit_code"] = 1
    battle["metrics"] = metrics(
        None,
        outcome="collision",
        reason="collision_observed",
        collision_count=1,
    )
    if field == "runner_exit_code":
        battle[field] = invalid_value
    else:
        battle["metrics"][field] = invalid_value
    report = make_summary(tmp_path, evidence_rows)
    assert report["infrastructure_integrity"] == "FAIL"
    assert report["performance_reproduction"] == "FAIL"
    assert check_passed(report, "gbr_v9_completion_or_speed_dominance") is False
