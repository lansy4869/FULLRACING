"""Formal benchmark identity tests for the independent SN-LPTG v10 method."""

from copy import deepcopy
import hashlib
from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.case_runner import (
    _expected_control_roles,
    build_production_runner,
)
from vda_rhp_benchmark.graph_guard import validate_controller_graph
from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
from vda_rhp_benchmark.offline_evaluator import _expected_controller_mode
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
CASES_ROOT = PACKAGE_ROOT / "config/cases"
SN_STATE_TOPIC = "/mapless_rh/sn_lptg_state"
V9_CORE = (
    REPOSITORY_ROOT
    / "src/slash_navigation/spaceracing_2026/spaceracing_2026"
    / "mapless_rh_local_time_gain_node.py"
)
CASES = (
    (
        "mco_mapless_rh_continuous_60s.yaml",
        "mco_mapless_rh_sn_lptg_60s.yaml",
        "mco_mapless_rh_sn_lptg_60s",
        "mapless_rh_sn_lptg_mco_60s",
        60.0,
        165,
    ),
    (
        "mco_mapless_rh_continuous_lap.yaml",
        "mco_mapless_rh_sn_lptg_lap.yaml",
        "mco_mapless_rh_sn_lptg_lap",
        "mapless_rh_sn_lptg_mco_lap",
        120.0,
        166,
    ),
)
SN_PARAMETERS = {
    "sn_lptg_enabled": "true",
    "sn_lptg_shadow_mode": "false",
    "sn_lptg_gate_horizon_s": "0.90",
    "sn_lptg_gate_min_distance_m": "0.80",
    "sn_lptg_gate_max_distance_m": "2.50",
    "sn_lptg_neighbor_step_rad": "0.0175",
    "sn_lptg_gradient_gain_rad2_per_s": "0.015",
    "sn_lptg_maximum_residual_rad": "0.035",
    "sn_lptg_terminal_lateral_limit_m": "0.045",
    "sn_lptg_terminal_heading_limit_rad": "0.06",
    "sn_lptg_terminal_heading_degradation_limit_rad": "0.02",
    "sn_lptg_terminal_rejoin_time_limit_s": "0.65",
    "sn_lptg_terminal_scale_safety_factor": "0.98",
    "sn_lptg_terminal_refinement_rollouts": "2",
    "sn_lptg_exposure_decay_tau_s": "0.65",
    "sn_lptg_exposure_limit_rad": "0.035",
    "sn_lptg_exposure_release_rad": "0.021",
    "sn_lptg_exposure_maximum_dt_s": "0.10",
    "sn_lptg_rollout_step_m": "0.05",
    "sn_lptg_maximum_path_length_m": "4.0",
    "sn_lptg_wheelbase_m": "0.25",
    "sn_lptg_vehicle_length_m": "0.55",
    "sn_lptg_vehicle_width_m": "0.293",
    "sn_lptg_laser_x_offset_m": "0.12",
    "sn_lptg_minimum_clearance_m": "0.05",
    "sn_lptg_hardware_max_speed_mps": "3.2",
    "sn_lptg_maximum_lateral_accel_mps2": "4.5",
    "sn_lptg_braking_deceleration_mps2": "5.0",
    "sn_lptg_longitudinal_acceleration_mps2": "3.0",
    "sn_lptg_minimum_speed_mps": "0.10",
    "sn_lptg_control_delay_s": "0.10",
    "sn_lptg_maximum_scan_age_s": "0.05",
    "sn_lptg_base_error_bound_s": "0.0",
    "sn_lptg_candidate_error_bound_s": "0.0",
    "sn_lptg_minimum_robust_time_gain_s": "0.002",
    "sn_lptg_minimum_informed_beams": "20",
    "sn_lptg_maximum_scan_points": "360",
    "sn_lptg_compute_budget_ms": "15.0",
    "sn_lptg_confirm_scans": "2",
    "sn_lptg_state_topic": SN_STATE_TOPIC,
}


def test_graph_guard_allows_sn_state_as_controller_output_evidence():
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow", SN_STATE_TOPIC],
            }
        },
    )

    assert verdict.accepted


def raw_manifest(name):
    return yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))


def controller(raw):
    return next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "parent_name,v10_name,case_id,run_id,duration_s,domain",
    CASES,
)
def test_v10_changes_only_identity_topic_and_explicit_sn_parameters(
    parent_name,
    v10_name,
    case_id,
    run_id,
    duration_s,
    domain,
):
    parent = raw_manifest(parent_name)
    v10 = raw_manifest(v10_name)
    parsed = CaseManifest.from_dict(v10)
    parent_controller = controller(parent)
    v10_controller = controller(v10)
    parent_parameters = ros_parameters(parent_controller["argv"])
    v10_parameters = ros_parameters(v10_controller["argv"])

    assert parsed.case_id == case_id
    assert parsed.run_id == run_id
    assert parsed.method == "mapless_rh_sn_lptg_v10"
    assert parsed.duration_s == duration_s
    assert parsed.ros_domain_id == domain
    assert parsed.vehicle_ros_domain_id == 10
    assert parsed.topics[-1] == SN_STATE_TOPIC
    assert tuple(parsed.topics[:-1]) == tuple(parent["topics"])
    assert "/mapless_rh/local_time_gain_state" not in parsed.topics
    assert v10_controller["argv"][1:4] == [
        "run",
        "spaceracing_2026",
        "mapless_rh_sn_lptg",
    ]
    assert {
        name: value
        for name, value in v10_parameters.items()
        if name not in SN_PARAMETERS
    } == parent_parameters
    assert {
        name: v10_parameters[name] for name in SN_PARAMETERS
    } == SN_PARAMETERS
    assert not any(name.startswith("local_time_gain_") for name in v10_parameters)
    assert v10_controller["environment"] == parent_controller["environment"]
    assert v10["processes"][0] == parent["processes"][0]
    assert v10["processes"][2] == parent["processes"][2]
    for key in set(parent) - {
        "case_id",
        "run_id",
        "method",
        "ros_domain_id",
        "topics",
        "processes",
    }:
        assert v10[key] == parent[key]
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }
    assert _expected_controller_mode(v10, parsed.method) is None


def test_v10_method_requires_parent_and_sn_diagnostics_without_v9_state():
    profile = load_method_topic_profile(
        "mapless_rh_sn_lptg_v10",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "mapless_rh_sn_lptg_v10",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile)[-3:] == (
        "/battle_fast2/adaptive_speed_debug",
        "/mapless_rh/continuous_state",
        SN_STATE_TOPIC,
    )
    assert "/mapless_rh/local_time_gain_state" not in profile
    assert gates.method == "mapless_rh_sn_lptg_v10"
    assert gates.required_topics == tuple(profile.items())
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


def test_v10_manifest_builds_production_runner(tmp_path):
    parsed = CaseManifest.from_dict(
        raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml")
    )

    runner = build_production_runner(
        parsed,
        tmp_path / "new-results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == parsed


@pytest.mark.parametrize(
    "name,expected_sha256",
    (
        (
            "mco_mapless_rh_local_time_gain_60s.yaml",
            "e9dd26b9067631b2b97c17758befa757b6829fbe2744237114f3a168eea6e7b9",
        ),
        (
            "mco_mapless_rh_local_time_gain_lap.yaml",
            "7e02b7de457ad27c85c6527ee33d48d6e9b5e5645f80081eed912dc366a71036",
        ),
    ),
)
def test_v10_registration_does_not_modify_frozen_v9_cases(name, expected_sha256):
    assert sha256(CASES_ROOT / name) == expected_sha256


def test_v10_registration_does_not_modify_frozen_v9_core():
    assert sha256(V9_CORE) == (
        "28ede3c4665ad6d6122b3755c3f3b6e1f1c3409f1558bf77c8b8fa2437edc6d2"
    )


@pytest.mark.parametrize(
    "mutation,match",
    (
        ("missing", "must equal"),
        ("changed", "must equal"),
        ("unknown", "unapproved ROS parameter"),
        ("v9_parameter", "unapproved ROS parameter"),
    ),
)
def test_v10_exact_parameter_contract_fails_closed(mutation, match):
    raw = deepcopy(raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml"))
    process = controller(raw)
    argv = process["argv"]
    if mutation == "missing":
        index = argv.index("sn_lptg_gate_horizon_s:=0.90")
        del argv[index - 1:index + 1]
    elif mutation == "changed":
        index = argv.index("sn_lptg_compute_budget_ms:=15.0")
        argv[index] = "sn_lptg_compute_budget_ms:=20.0"
    elif mutation == "unknown":
        argv[-2:-2] = ["-p", "sn_lptg_unregistered:=1"]
    else:
        argv[-2:-2] = ["-p", "local_time_gain_enabled:=true"]

    with pytest.raises(ValueError, match=match):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "shadow,step,horizon,gain,minimum_gain",
    (
        ("true", "0.0175", "0.90", "0.015", "0.002"),
        ("false", "0.0125", "0.75", "0.010", "0.001"),
        ("false", "0.0225", "1.05", "0.020", "0.003"),
    ),
)
def test_v10_reviewed_calibration_profiles_are_accepted(
    shadow,
    step,
    horizon,
    gain,
    minimum_gain,
):
    raw = deepcopy(raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml"))
    argv = controller(raw)["argv"]
    replacements = {
        "sn_lptg_shadow_mode": shadow,
        "sn_lptg_neighbor_step_rad": step,
        "sn_lptg_gate_horizon_s": horizon,
        "sn_lptg_gradient_gain_rad2_per_s": gain,
        "sn_lptg_minimum_robust_time_gain_s": minimum_gain,
    }
    for name, value in replacements.items():
        index = next(
            index
            for index, token in enumerate(argv)
            if token.startswith(name + ":=")
        )
        argv[index] = "{}:={}".format(name, value)

    parsed = CaseManifest.from_dict(raw)

    assert parsed.method == "mapless_rh_sn_lptg_v10"


def test_v10_unreviewed_mixed_calibration_profile_is_rejected():
    raw = deepcopy(raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml"))
    argv = controller(raw)["argv"]
    for name, value in (
        ("sn_lptg_neighbor_step_rad", "0.0125"),
        ("sn_lptg_gate_horizon_s", "1.05"),
        ("sn_lptg_gradient_gain_rad2_per_s", "0.020"),
        ("sn_lptg_minimum_robust_time_gain_s", "0.003"),
    ):
        index = next(
            index
            for index, token in enumerate(argv)
            if token.startswith(name + ":=")
        )
        argv[index] = "{}:={}".format(name, value)

    with pytest.raises(ValueError, match="approved calibration profile"):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "name,value,replacement",
    (
        ("sn_lptg_terminal_lateral_limit_m", "0.045", "0.046"),
        ("sn_lptg_terminal_heading_limit_rad", "0.06", "0.061"),
        (
            "sn_lptg_terminal_heading_degradation_limit_rad",
            "0.02",
            "0.021",
        ),
        ("sn_lptg_terminal_rejoin_time_limit_s", "0.65", "0.66"),
        ("sn_lptg_terminal_scale_safety_factor", "0.98", "0.97"),
        ("sn_lptg_terminal_refinement_rollouts", "2", "1"),
        ("sn_lptg_exposure_decay_tau_s", "0.65", "0.66"),
        ("sn_lptg_exposure_limit_rad", "0.035", "0.036"),
        ("sn_lptg_exposure_release_rad", "0.021", "0.022"),
        ("sn_lptg_exposure_maximum_dt_s", "0.10", "0.11"),
    ),
)
@pytest.mark.parametrize("mutation", ("missing", "changed"))
def test_v10_terminal_parameter_contract_fails_closed(
    name,
    value,
    replacement,
    mutation,
):
    raw = deepcopy(raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml"))
    argv = controller(raw)["argv"]
    index = argv.index("{}:={}".format(name, value))
    if mutation == "missing":
        del argv[index - 1:index + 1]
    else:
        argv[index] = "{}:={}".format(name, replacement)

    with pytest.raises(ValueError, match="must equal"):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "method,executable",
    (
        ("mapless_rh_continuous_v8", "mapless_rh_sn_lptg"),
        ("mapless_rh_sn_lptg_v10", "mapless_rh_continuous"),
        ("mapless_rh_local_time_gain_v9", "mapless_rh_sn_lptg"),
    ),
)
def test_v8_v9_v10_executable_identities_cannot_be_crossed(method, executable):
    raw = deepcopy(raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml"))
    raw["method"] = method
    process = controller(raw)
    process["argv"][process["argv"].index("mapless_rh_sn_lptg")] = executable

    with pytest.raises(ValueError):
        CaseManifest.from_dict(raw)


def test_v10_60s_and_lap_differ_only_in_bound_run_identity():
    smoke = raw_manifest("mco_mapless_rh_sn_lptg_60s.yaml")
    lap = raw_manifest("mco_mapless_rh_sn_lptg_lap.yaml")

    for key in set(smoke) - {
        "case_id",
        "run_id",
        "ros_domain_id",
        "duration_s",
    }:
        assert smoke[key] == lap[key]
    assert (smoke["ros_domain_id"], lap["ros_domain_id"]) == (165, 166)
    assert (smoke["duration_s"], lap["duration_s"]) == (60.0, 120.0)


def test_v10_console_entry_point_is_explicit():
    setup_source = (
        REPOSITORY_ROOT / "src/slash_navigation/spaceracing_2026/setup.py"
    ).read_text(encoding="utf-8")

    assert (
        "mapless_rh_sn_lptg = "
        "spaceracing_2026.mapless_rh_sn_lptg_node:main"
    ) in setup_source


def test_benchmark_declares_direct_std_msgs_runtime_dependency():
    package_xml = (PACKAGE_ROOT / "package.xml").read_text(encoding="utf-8")

    assert "<exec_depend>std_msgs</exec_depend>" in package_xml
