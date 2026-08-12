from pathlib import Path

from tools.run_simulation import load_matrix, summarize


def metrics(lap_time, *, outcome="completed", reason="duration_reached"):
    return {
        "lap_count": 1,
        "first_lap_time_s": lap_time,
        "collision_count": 0,
        "reset_count": 0,
        "command_finite_violations": 0,
        "minimum_clearance_m": 0.50,
        "evidence": {"outcome": {"status": outcome, "reason": reason}},
    }


def rows(tmp_path, v9_outcome="completed"):
    values = {
        ("mco", "battle"): metrics(85.0),
        ("mco", "v9"): metrics(79.0, outcome=v9_outcome),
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


def test_summary_rejects_candidate_dnf_even_with_a_fast_lap(tmp_path):
    _, profile = load_matrix("full")
    report = summarize(
        tmp_path,
        "full",
        profile,
        rows(tmp_path, v9_outcome="dnf"),
        "PASS",
    )
    assert report["infrastructure_integrity"] == "FAIL"
    assert report["performance_reproduction"] == "FAIL"
