import base64
import hashlib
import os
from pathlib import Path

import pytest
import yaml

from tools.generate_case import derive_case
from tools.run_simulation import load_matrix, summarize
from vda_rhp_benchmark.manifest import CaseManifest


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_battle_is_the_user_authoritative_source():
    expected = "0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c"
    source = (ROOT / "baselines/battle_fast2_node.py").read_bytes()
    encoded = (
        ROOT
        / "src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark/frozen/battle_fast2_node.py.b64"
    ).read_bytes()
    assert hashlib.sha256(source).hexdigest() == expected
    assert base64.b64decode(b"".join(encoded.split()), validate=True) == source


@pytest.mark.parametrize("track", ("mco", "aut", "gbr"))
@pytest.mark.parametrize("variant", ("battle", "v9"))
def test_generated_case_is_randomization_bound_and_drive_isolated(track, variant):
    map_root = Path(
        os.environ.get(
            "FULLRACING_MAP_ROOT", ROOT / ".deps/simple_f1tenth_drl/maps"
        )
    )
    case = derive_case(ROOT, map_root, track, variant, 15.0)
    assert case["seed"] == case["scan_seed"] == 12345
    assert case["start_index"] == 1
    assert case["bridge_drive_topic"] == "/drive_sim"
    assert case["planner_drive_topic"] == "/drive_vda_shadow"
    assert "/drive" not in case["topics"]
    all_arguments = [
        item
        for process in case["processes"]
        for item in process["argv"]
    ]
    assert "/drive" not in all_arguments
    assert "scan_seed:=12345" in all_arguments
    assert "start_index:=1" in all_arguments
    simulator = next(
        process for process in case["processes"] if process["role"] == "simulator"
    )
    assert simulator["startup_timeout_s"] == 120.0
    assert case["fullracing_bridge_startup_timeout_s"] == 120.0
    assert CaseManifest.from_dict(case).to_dict() == case
    assert case["vehicle_contract_path"].startswith(str(ROOT))


def test_clean_path_excludes_the_old_workspace():
    source = (ROOT / "tools/clean_path.sh").read_text(encoding="utf-8")
    assert "/home/jetson/slash_ws" not in source
    assert "/opt/ros/foxy/bin" in source


def test_formal_entrypoints_require_the_current_head_overlay():
    verifier = (ROOT / "tools/verify_overlay.sh").read_text(encoding="utf-8")
    case_runner = (ROOT / "tools/run_case.sh").read_text(encoding="utf-8")
    campaign = (ROOT / "tools/run_simulation.py").read_text(encoding="utf-8")
    assert "git -C \"$ROOT\" rev-parse --short=12 HEAD" in verifier
    assert "simulation-$SOURCE_KEY" in verifier
    assert "verify_overlay.sh" in case_runner
    assert "VERIFY_OVERLAY" in campaign


def test_full_matrix_is_sequential_complete_and_balanced():
    matrix, profile = load_matrix("full")
    assert matrix["execution_mode"] == "sequential_only"
    assert profile["duration_s"] == 120.0
    assert len(profile["cells"]) == 6
    assert {
        (cell["track"], cell["variant"]) for cell in profile["cells"]
    } == {
        (track, variant)
        for track in ("mco", "aut", "gbr")
        for variant in ("battle", "v9")
    }


def _metrics(lap, collision=0, clearance=0.1, outcome=None):
    return {
        "lap_count": 0 if lap is None else 1,
        "first_lap_time_s": lap,
        "collision_count": collision,
        "reset_count": 0,
        "command_finite_violations": 0,
        "minimum_clearance_m": clearance,
        "evidence": {
            "outcome": outcome
            or {"status": "completed", "reason": "duration_reached"}
        },
    }


def test_summary_separates_relative_performance_from_absolute_clearance(tmp_path):
    matrix, profile = load_matrix("full")
    values = {
        ("mco", "battle"): _metrics(85.4),
        ("mco", "v9"): _metrics(79.58),
        ("aut", "battle"): _metrics(46.14),
        ("aut", "v9"): _metrics(43.30),
        ("gbr", "battle"): _metrics(
            None,
            collision=1,
            clearance=0.0,
            outcome={"status": "collision", "reason": "collision_observed"},
        ),
        ("gbr", "v9"): _metrics(90.14),
    }
    rows = [
        {
            "track": track,
            "variant": variant,
            "runner_exit_code": 1,
            "metrics_path": tmp_path / (track + "_" + variant + ".json"),
            "metrics": metrics,
        }
        for (track, variant), metrics in values.items()
    ]
    report = summarize(
        tmp_path,
        "full",
        profile,
        rows,
        "PASS",
        matrix["acceptance"],
    )
    assert report["infrastructure_integrity"] == "PASS"
    assert report["performance_reproduction"] == "PASS"
    assert report["absolute_clearance_acceptance"] == "FAIL"
    persisted = yaml.safe_load((tmp_path / "summary.json").read_text())
    assert persisted["performance_reproduction"] == "PASS"
    assert persisted["absolute_clearance_acceptance"] == "FAIL"
