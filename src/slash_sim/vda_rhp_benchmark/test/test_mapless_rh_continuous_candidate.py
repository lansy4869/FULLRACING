"""Formal benchmark identity tests for the v8 continuity candidate."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.case_runner import (
    _expected_control_roles,
    build_production_runner,
)
from vda_rhp_benchmark.manifest import CaseManifest
from vda_rhp_benchmark.offline_evaluator import _expected_controller_mode
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
CASES_ROOT = PACKAGE_ROOT / "config/cases"
CORE_TOPICS = (
    ("/scan", "sensor_msgs/msg/LaserScan"),
    ("/odom", "nav_msgs/msg/Odometry"),
    ("/drive_vda_shadow", "ackermann_msgs/msg/AckermannDriveStamped"),
    (
        "/f1tenth_gym/experiment_status",
        "vda_rhp_msgs/msg/ExperimentStatus",
    ),
    ("/vda_benchmark/ground_truth/odom", "nav_msgs/msg/Odometry"),
)
CONTINUOUS_TOPICS = CORE_TOPICS + (
    (
        "/battle_fast2/adaptive_speed_debug",
        "std_msgs/msg/Float32MultiArray",
    ),
    ("/mapless_rh/continuous_state", "std_msgs/msg/Float32MultiArray"),
)
CASES = (
    (
        "mco_mapless_rh_highspeed_fresh_60s.yaml",
        "mco_mapless_rh_continuous_60s.yaml",
        "mco_mapless_rh_continuous_60s",
        "mapless_rh_continuous_mco_60s",
        60.0,
        159,
    ),
    (
        "mco_mapless_rh_highspeed_fresh_lap.yaml",
        "mco_mapless_rh_continuous_lap.yaml",
        "mco_mapless_rh_continuous_lap",
        "mapless_rh_continuous_mco_lap",
        120.0,
        160,
    ),
)


def raw_manifest(name):
    return yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))


def controller(raw):
    return next(
        process for process in raw["processes"] if process["role"] == "controller"
    )


@pytest.mark.parametrize(
    "fresh_name,continuous_name,case_id,run_id,duration_s,domain",
    CASES,
)
def test_v8_formal_manifests_change_only_explicit_identity_and_evidence(
    fresh_name,
    continuous_name,
    case_id,
    run_id,
    duration_s,
    domain,
):
    fresh = raw_manifest(fresh_name)
    continuous = raw_manifest(continuous_name)
    parsed = CaseManifest.from_dict(continuous)
    fresh_controller = controller(fresh)
    continuous_controller = controller(continuous)

    assert parsed.case_id == case_id
    assert parsed.run_id == run_id
    assert parsed.method == "mapless_rh_continuous_v8"
    assert parsed.duration_s == duration_s
    assert parsed.ros_domain_id == domain
    assert parsed.vehicle_ros_domain_id == 10
    assert parsed.topics == tuple(topic for topic, _type in CONTINUOUS_TOPICS)
    assert continuous_controller["argv"][1:4] == [
        "run",
        "spaceracing_2026",
        "mapless_rh_continuous",
    ]
    assert continuous_controller["argv"][4:] == fresh_controller["argv"][4:]
    assert continuous_controller["environment"] == fresh_controller["environment"]
    assert (
        continuous_controller["startup_timeout_s"]
        == fresh_controller["startup_timeout_s"]
    )
    assert (
        continuous_controller["shutdown_timeout_s"]
        == fresh_controller["shutdown_timeout_s"]
    )
    assert continuous_controller["required"] == fresh_controller["required"]
    assert continuous["processes"][0] == fresh["processes"][0]
    assert continuous["processes"][2] == fresh["processes"][2]
    for key in set(fresh) - {
        "case_id",
        "run_id",
        "method",
        "ros_domain_id",
        "topics",
        "processes",
    }:
        assert continuous[key] == fresh[key]
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }
    assert _expected_controller_mode(continuous, parsed.method) is None


def test_v8_method_uses_diagnostic_topics_and_foundation_gates():
    profile = load_method_topic_profile(
        "mapless_rh_continuous_v8",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "mapless_rh_continuous_v8",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == CONTINUOUS_TOPICS
    assert gates.method == "mapless_rh_continuous_v8"
    assert gates.required_topics == CONTINUOUS_TOPICS
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


def test_v8_manifest_builds_production_runner(tmp_path):
    parsed = CaseManifest.from_dict(
        raw_manifest("mco_mapless_rh_continuous_60s.yaml")
    )

    runner = build_production_runner(
        parsed,
        tmp_path / "results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == parsed


@pytest.mark.parametrize(
    "method,executable",
    (
        ("mapless_rh_continuous_v8", "mapless_rh_highspeed"),
        ("mapless_rh_highspeed_hybrid", "mapless_rh_continuous"),
    ),
)
def test_v8_and_frozen_v5_identities_cannot_be_crossed(method, executable):
    raw = deepcopy(raw_manifest("mco_mapless_rh_continuous_60s.yaml"))
    raw["method"] = method
    controller_process = controller(raw)
    controller_process["argv"][
        controller_process["argv"].index("mapless_rh_continuous")
    ] = (
        executable
    )

    with pytest.raises(ValueError, match="method.*controller executable"):
        CaseManifest.from_dict(raw)


def test_v8_console_entry_point_is_explicit():
    setup_source = (
        REPOSITORY_ROOT
        / "src/slash_navigation/spaceracing_2026/setup.py"
    ).read_text(encoding="utf-8")

    assert (
        "mapless_rh_continuous = "
        "spaceracing_2026.mapless_rh_continuous_node:main"
    ) in setup_source
