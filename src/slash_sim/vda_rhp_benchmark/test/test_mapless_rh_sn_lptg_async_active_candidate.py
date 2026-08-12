"""Formal benchmark identity for additive async-active SN-LPTG v12."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from spaceracing_2026.sn_lptg_async_active import DEFAULT_LIMITS
from vda_rhp_benchmark.case_runner import _expected_control_roles
from vda_rhp_benchmark.graph_guard import validate_controller_graph
from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
from vda_rhp_benchmark.offline_evaluator import _expected_controller_mode
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CASES_ROOT = PACKAGE_ROOT / "config/cases"
METHOD = "mapless_rh_sn_lptg_async_active_v12"
EXECUTABLE = "mapless_rh_sn_lptg_async_active"
SCHEMA14_TOPIC = "/mapless_rh/sn_lptg_state"
SCHEMA15_TOPIC = "/mapless_rh/sn_lptg_handoff_state"
ASYNC_PARAMETERS = {
    "sn_lptg_handoff_state_topic": SCHEMA15_TOPIC,
}


def _raw_v12():
    raw = yaml.safe_load(
        (CASES_ROOT / "mco_mapless_rh_sn_lptg_60s.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["case_id"] = "mco_sn_async_active_60s_seed12345"
    raw["run_id"] = "sn_async_active_mco_60s_seed12345"
    raw["method"] = METHOD
    controller = _controller(raw)
    controller["name"] = EXECUTABLE
    controller["argv"][3] = EXECUTABLE
    marker = controller["argv"].index("--ros-args")
    additions = []
    for name, value in ASYNC_PARAMETERS.items():
        additions.extend(("-p", "{}:={}".format(name, value)))
    controller["argv"][marker + 1:marker + 1] = additions
    raw["topics"].append(SCHEMA15_TOPIC)
    return raw


def _controller(raw):
    return next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )


def test_v12_payload_method_and_both_audit_topics_are_accepted():
    raw = _raw_v12()
    parsed = CaseManifest.from_dict(raw)
    controller = _controller(raw)

    assert parsed.method == METHOD
    assert controller["argv"][1:4] == [
        "run",
        "spaceracing_2026",
        EXECUTABLE,
    ]
    parameters = ros_parameters(controller["argv"])
    assert parameters["sn_lptg_shadow_mode"] == "false"
    assert {name: parameters[name] for name in ASYNC_PARAMETERS} == (
        ASYNC_PARAMETERS
    )
    assert tuple(parsed.topics)[-2:] == (SCHEMA14_TOPIC, SCHEMA15_TOPIC)
    assert _expected_controller_mode(raw, METHOD) is None
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }


def test_v12_topic_contract_is_v10_plus_schema15_and_keeps_clearance_gate():
    v10_topics = load_method_topic_profile(
        "mapless_rh_sn_lptg_v10",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    v12_topics = load_method_topic_profile(
        METHOD,
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        METHOD,
        dict(v12_topics),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(v12_topics.items())[:-1] == tuple(v10_topics.items())
    assert tuple(v12_topics.items())[-1] == (
        SCHEMA15_TOPIC,
        "std_msgs/msg/Float32MultiArray",
    )
    assert gates.method == METHOD
    assert gates.required_topics == tuple(v12_topics.items())
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )
    assert gates.metric_gates[0].minimum == 0.43


def test_v12_code_identity_freezes_async_deadline_and_confirmation_limits():
    assert DEFAULT_LIMITS.compute_budget_ms == 15.0
    assert DEFAULT_LIMITS.maximum_handoff_age_ms == 50.0
    assert DEFAULT_LIMITS.maximum_current_scan_age_ms == 50.0
    assert DEFAULT_LIMITS.base_handoff_tolerance_rad == 0.003
    assert DEFAULT_LIMITS.target_handoff_tolerance_rad == 0.003
    assert DEFAULT_LIMITS.confirmation_candidate_tolerance_rad == 0.0175
    assert DEFAULT_LIMITS.maximum_confirmation_span_ms == 50.0
    assert DEFAULT_LIMITS.required_certificates == 2


def test_v12_console_entrypoint_is_explicit():
    setup_source = (
        PACKAGE_ROOT.parents[2]
        / "src/slash_navigation/spaceracing_2026/setup.py"
    ).read_text(encoding="utf-8")

    assert (
        "mapless_rh_sn_lptg_async_active = "
        "spaceracing_2026.mapless_rh_sn_lptg_async_active_node:main"
        in setup_source
    )


def test_v12_schema15_is_an_allowed_controller_output_only():
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow", SCHEMA15_TOPIC],
            }
        },
    )

    assert verdict.accepted


def test_v12_schema15_cannot_feed_back_into_the_controller():
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom", SCHEMA15_TOPIC],
                "publishers": ["/drive_vda_shadow"],
            }
        },
    )

    assert not verdict.accepted
    assert any(SCHEMA15_TOPIC in item for item in verdict.violations)


@pytest.mark.parametrize(
    "parameter,replacement",
    (
        ("sn_lptg_shadow_mode:=false", "sn_lptg_shadow_mode:=true"),
        ("sn_lptg_compute_budget_ms:=15.0", "sn_lptg_compute_budget_ms:=20.0"),
        (
            "sn_lptg_handoff_state_topic:=/mapless_rh/sn_lptg_handoff_state",
            "sn_lptg_handoff_state_topic:=/mapless_rh/wrong_handoff_state",
        ),
    ),
)
def test_v12_parameter_identity_rejects_any_gate_drift(parameter, replacement):
    raw = _raw_v12()
    argv = _controller(raw)["argv"]
    argv[argv.index(parameter)] = replacement

    with pytest.raises(ValueError, match="must equal"):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "method,executable",
    (
        (METHOD, "mapless_rh_sn_lptg_async_shadow"),
        ("mapless_rh_sn_lptg_async_shadow_v11", EXECUTABLE),
        ("mapless_rh_sn_lptg_v10", EXECUTABLE),
    ),
)
def test_v10_v11_v12_executable_identities_cannot_be_crossed(
    method, executable
):
    raw = deepcopy(_raw_v12())
    raw["method"] = method
    _controller(raw)["argv"][3] = executable

    with pytest.raises(ValueError):
        CaseManifest.from_dict(raw)
