"""Fail-closed contracts for the separate paper baseline experiment path."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
for source_root in (
    ROOT / "src/slash_navigation/vda_rhp_core",
    ROOT / "src/slash_sim/vda_rhp_benchmark",
):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from vda_rhp_benchmark.manifest import CaseManifest  # noqa: E402
from vda_rhp_benchmark.offline_evaluator import (  # noqa: E402
    EvidenceFinalizationError,
    _expected_controller_mode,
)
from vda_rhp_benchmark.runtime_config import (  # noqa: E402
    load_method_topic_profile,
)


def load_projection():
    path = ROOT / "tools/paper_case_projection.py"
    spec = importlib.util.spec_from_file_location("paper_case_projection", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_paper_path_is_separate_from_frozen_battle_v9_matrix():
    old_matrix = yaml.safe_load(
        (ROOT / "config/full_sim_matrix.yaml").read_text(encoding="utf-8")
    )
    paper_matrix = yaml.safe_load(
        (ROOT / "config/paper_baseline_campaign.yaml").read_text(encoding="utf-8")
    )
    assert old_matrix["schema"] == "fullracing.battle_v9_matrix"
    assert old_matrix["profiles"]["full"]["cells"] == [
        {"track": "mco", "variant": "battle"},
        {"track": "mco", "variant": "v9"},
        {"track": "aut", "variant": "v9"},
        {"track": "aut", "variant": "battle"},
        {"track": "gbr", "variant": "battle"},
        {"track": "gbr", "variant": "v9"},
    ]
    assert paper_matrix["schema"] == "fullracing.paper_baseline_campaign"
    assert paper_matrix["methods"]["global_pp"]["group"] == "map_aware_upper_bound"
    assert paper_matrix["analysis"]["map_aware_rule"].startswith(
        "report global_pp separately"
    )


def test_every_paper_template_hash_is_locked_and_current():
    matrix = yaml.safe_load(
        (ROOT / "config/paper_baseline_campaign.yaml").read_text(encoding="utf-8")
    )
    for method in matrix["methods"].values():
        path = ROOT / method["canonical_template"]
        assert path.is_file() and not path.is_symlink()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == method[
            "canonical_template_sha256"
        ]


@pytest.mark.parametrize("track", ("mco", "aut", "gbr"))
@pytest.mark.parametrize(
    "method", ("battle", "ftg", "disparity", "rhp_fixed", "v9", "global_pp")
)
@pytest.mark.parametrize("seed", (12345, 1317784026))
def test_projection_binds_real_scan_seed_and_is_idempotent(track, method, seed):
    projection = load_projection()
    case = projection.derive_case(
        ROOT,
        ROOT / ".deps/simple_f1tenth_drl/maps",
        track,
        method,
        seed,
        15.0,
    )
    simulator = [p for p in case["processes"] if p["role"] == "simulator"][0]
    assert case["seed"] == case["scan_seed"] == seed
    assert case["benchmark_hold_until_command"] is True
    assert case["relay_enabled"] is True
    assert "scan_seed:={}".format(seed) in simulator["argv"]
    assert "benchmark_hold_until_command:=true" in simulator["argv"]
    assert all(
        process["environment"]["VDA_RHP_CASE_SEED"] == str(seed)
        for process in case["processes"]
    )
    assert CaseManifest.from_dict(case).to_dict() == case
    if method == "global_pp":
        controller = [p for p in case["processes"] if p["role"] == "controller"][0]
        assert "centerline_csv:={}".format(case["centerline_csv"]) in controller["argv"]


def test_paper_topic_profiles_are_registered_in_source_runtime_config():
    config_path = (
        ROOT / "src/slash_sim/vda_rhp_benchmark/config/bag_topics.yaml"
    )
    expected = {
        "battle_fast2_download_baseline",
        "bdevan5_ftg_functional",
        "disparity_extender_functional",
        "rhp_2025_functional",
        "mapless_rh_local_time_gain_v9",
        "global_centerline_pure_pursuit",
    }
    for method in expected:
        profile = load_method_topic_profile(method, config_path=config_path)
        assert "/drive_vda_shadow" in profile
        assert "/vda_benchmark/ground_truth/odom" in profile


def test_native_regime_discloses_nonmatched_speed_envelopes():
    matrix = yaml.safe_load(
        (ROOT / "config/paper_baseline_campaign.yaml").read_text(encoding="utf-8")
    )
    ceilings = {
        name: limit["declared_command_ceiling_mps"]
        for name, limit in matrix["method_limits"].items()
    }
    assert matrix["comparison_regime"] == "native_as_configured"
    assert len(set(ceilings.values())) > 1
    assert "speed ceilings differ" in matrix["analysis"]["native_regime_caveat"]


def test_pilot_seeds_recompute_from_documented_formula_and_are_disjoint():
    matrix = yaml.safe_load(
        (ROOT / "config/paper_baseline_campaign.yaml").read_text(encoding="utf-8")
    )
    expected = [
        int.from_bytes(
            hashlib.sha256(
                ("FULLRACING-paper-pilot-v1-%02d" % index).encode("ascii")
            ).digest()[:4],
            "big",
        )
        for index in range(10)
    ]
    observed = matrix["pilot_seeds"]["values"]
    assert observed == expected
    assert len(set(observed)) == 10
    assert all(0 <= seed <= 0xFFFFFFFF for seed in observed)
    assert matrix["anchor_seed"]["value"] not in observed


@pytest.mark.parametrize("profile_name", ("smoke", "anchor"))
def test_executable_paper_profiles_freeze_an_exact_unique_cell_order(profile_name):
    matrix = yaml.safe_load(
        (ROOT / "config/paper_baseline_campaign.yaml").read_text(encoding="utf-8")
    )
    profile = matrix["profiles"][profile_name]
    cells = profile["cells"]
    observed = [
        (cell["track"], cell["method"], cell["seed"])
        for cell in cells
    ]
    expected = {
        (track, method, seed)
        for track in profile["tracks"]
        for method in profile["methods"]
        for seed in profile["seeds"]
    }
    assert len(observed) == len(set(observed)) == len(expected)
    assert set(observed) == expected
    assert all(track in matrix["tracks"] for track, _, _ in observed)
    assert all(method in matrix["methods"] for _, method, _ in observed)


def test_paper_registry_locks_primary_reference_urls():
    matrix = yaml.safe_load(
        (ROOT / "config/paper_baseline_campaign.yaml").read_text(encoding="utf-8")
    )
    references = matrix["references"]
    assert references["follow_the_gap_original"].startswith("https://doi.org/")
    assert references["rhp_2025"].startswith("https://doi.org/")
    assert "nathanotterness.com" in references["disparity_extender_description"]
    assert "publications.ri.cmu.edu" in references["pure_pursuit_original"]


def test_paper_identity_wrapper_binds_its_own_provenance_tools():
    text = (ROOT / "tools/run_paper_case.sh").read_text(encoding="utf-8")
    for path in (
        "$ROOT/tools/write_case_identity.py",
        "$ROOT/tools/check_environment.py",
        "$ROOT/src/slash_navigation/spaceracing_2026/setup.py",
        "$ROOT/src/slash_navigation/spaceracing_2026/package.xml",
    ):
        assert path in text


@pytest.mark.parametrize("method", ("disparity", "global_pp"))
def test_new_paper_baselines_have_exact_offline_evaluator_identity(method):
    projection = load_projection()
    case = projection.derive_case(
        ROOT,
        ROOT / ".deps/simple_f1tenth_drl/maps",
        "mco",
        method,
        12345,
        15.0,
    )
    assert _expected_controller_mode(case, case["method"]) is None
    controller = [p for p in case["processes"] if p["role"] == "controller"][0]
    controller["argv"][3] = "wrong_executable"
    with pytest.raises(EvidenceFinalizationError, match="payload is invalid"):
        _expected_controller_mode(case, case["method"])
