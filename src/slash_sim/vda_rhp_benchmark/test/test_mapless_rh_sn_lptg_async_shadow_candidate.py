"""Formal benchmark identity for the additive async-shadow SN-LPTG v11."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
from vda_rhp_benchmark.case_runner import _expected_control_roles
from vda_rhp_benchmark.offline_evaluator import _expected_controller_mode
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CASES_ROOT = PACKAGE_ROOT / "config/cases"
METHOD = "mapless_rh_sn_lptg_async_shadow_v11"
EXECUTABLE = "mapless_rh_sn_lptg_async_shadow"
STATE_TOPIC = "/mapless_rh/sn_lptg_state"


def _raw_v11():
    raw = yaml.safe_load(
        (CASES_ROOT / "mco_mapless_rh_sn_lptg_60s.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["case_id"] = "mco_sn_async_shadow_60s_seed12345"
    raw["run_id"] = "sn_async_shadow_mco_60s_seed12345"
    raw["method"] = METHOD
    controller = next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )
    controller["name"] = EXECUTABLE
    controller["argv"][3] = EXECUTABLE
    shadow = controller["argv"].index("sn_lptg_shadow_mode:=false")
    controller["argv"][shadow] = "sn_lptg_shadow_mode:=true"
    return raw


def _controller(raw):
    return next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )


def test_v11_async_shadow_payload_method_and_schema14_topics_are_accepted():
    raw = _raw_v11()
    parsed = CaseManifest.from_dict(raw)
    controller = _controller(raw)

    assert parsed.method == METHOD
    assert controller["argv"][1:4] == [
        "run",
        "spaceracing_2026",
        EXECUTABLE,
    ]
    assert ros_parameters(controller["argv"])["sn_lptg_shadow_mode"] == "true"
    assert tuple(parsed.topics)[-1] == STATE_TOPIC
    assert _expected_controller_mode(raw, METHOD) is None
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }


def test_v11_reuses_v10_topic_and_gate_contract_exactly():
    v10_topics = load_method_topic_profile(
        "mapless_rh_sn_lptg_v10",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    v11_topics = load_method_topic_profile(
        METHOD,
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        METHOD,
        dict(v11_topics),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(v11_topics.items()) == tuple(v10_topics.items())
    assert gates.method == METHOD
    assert gates.required_topics == tuple(v11_topics.items())
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


@pytest.mark.parametrize(
    "parameter,replacement",
    (
        ("sn_lptg_shadow_mode:=true", "sn_lptg_shadow_mode:=false"),
        ("sn_lptg_neighbor_step_rad:=0.0175", "sn_lptg_neighbor_step_rad:=0.0125"),
        ("sn_lptg_gate_horizon_s:=0.90", "sn_lptg_gate_horizon_s:=1.05"),
        (
            "sn_lptg_gradient_gain_rad2_per_s:=0.015",
            "sn_lptg_gradient_gain_rad2_per_s:=0.020",
        ),
        (
            "sn_lptg_minimum_robust_time_gain_s:=0.002",
            "sn_lptg_minimum_robust_time_gain_s:=0.001",
        ),
    ),
)
def test_v11_parameter_identity_rejects_any_profile_drift(
    parameter, replacement
):
    raw = _raw_v11()
    argv = _controller(raw)["argv"]
    argv[argv.index(parameter)] = replacement

    with pytest.raises(ValueError, match="must equal"):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "method,executable",
    (
        (METHOD, "mapless_rh_sn_lptg"),
        ("mapless_rh_sn_lptg_v10", EXECUTABLE),
    ),
)
def test_v10_and_v11_executable_identities_cannot_be_crossed(
    method, executable
):
    raw = deepcopy(_raw_v11())
    raw["method"] = method
    _controller(raw)["argv"][3] = executable

    with pytest.raises(ValueError):
        CaseManifest.from_dict(raw)
