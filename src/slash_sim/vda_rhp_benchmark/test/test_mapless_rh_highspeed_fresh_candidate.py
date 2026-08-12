"""Formal identity and isolation tests for the straight-stability candidate."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.case_runner import (
    _expected_control_roles,
    build_production_runner,
)
from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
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
CASES = (
    (
        "mco_mapless_rh_highspeed_60s.yaml",
        "mco_mapless_rh_highspeed_fresh_60s.yaml",
        60.0,
        157,
    ),
    (
        "mco_mapless_rh_highspeed_lap.yaml",
        "mco_mapless_rh_highspeed_fresh_lap.yaml",
        120.0,
        158,
    ),
)


def raw_manifest(name):
    return yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))


def controller(raw):
    return next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )


@pytest.mark.parametrize(
    "frozen_name,fresh_name,duration_s,domain",
    CASES,
)
def test_fresh_manifest_changes_only_identity_and_controller_implementation(
    frozen_name,
    fresh_name,
    duration_s,
    domain,
):
    frozen = raw_manifest(frozen_name)
    fresh = raw_manifest(fresh_name)
    parsed = CaseManifest.from_dict(fresh)

    assert parsed.method == "mapless_rh_highspeed_hybrid_fresh"
    assert parsed.track == "mco"
    assert parsed.seed == 1
    assert parsed.duration_s == duration_s
    assert parsed.ros_domain_id == domain
    assert parsed.vehicle_ros_domain_id == 10
    assert parsed.auto_reset_on_collision is False
    assert parsed.relay_enabled is True
    assert parsed.topics == tuple(topic for topic, _type in CORE_TOPICS)
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }

    frozen_controller = controller(frozen)
    fresh_controller = controller(fresh)
    assert fresh_controller["argv"][1:4] == [
        "run",
        "spaceracing_2026",
        "mapless_rh_highspeed_fresh",
    ]
    assert ros_parameters(fresh_controller["argv"]) == ros_parameters(
        frozen_controller["argv"]
    )
    assert _expected_controller_mode(fresh, parsed.method) is None


def test_fresh_method_uses_core_topics_and_foundation_gates():
    profile = load_method_topic_profile(
        "mapless_rh_highspeed_hybrid_fresh",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "mapless_rh_highspeed_hybrid_fresh",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == CORE_TOPICS
    assert gates.method == "mapless_rh_highspeed_hybrid_fresh"
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


def test_fresh_manifest_builds_production_runner(tmp_path):
    parsed = CaseManifest.from_dict(
        raw_manifest("mco_mapless_rh_highspeed_fresh_60s.yaml")
    )

    runner = build_production_runner(
        parsed,
        tmp_path / "results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == parsed


def test_fresh_manifest_rejects_old_executable_under_new_method():
    raw = raw_manifest("mco_mapless_rh_highspeed_fresh_60s.yaml")
    fresh_controller = controller(raw)
    executable_index = fresh_controller["argv"].index(
        "mapless_rh_highspeed_fresh"
    )
    fresh_controller["argv"][executable_index] = "mapless_rh_highspeed"

    with pytest.raises(ValueError, match="method.*controller executable"):
        CaseManifest.from_dict(raw)


def test_frozen_v5_manifests_remain_parseable_and_unchanged_in_identity():
    for name in (
        "mco_mapless_rh_highspeed_60s.yaml",
        "mco_mapless_rh_highspeed_lap.yaml",
    ):
        raw = deepcopy(raw_manifest(name))
        parsed = CaseManifest.from_dict(raw)
        assert parsed.method == "mapless_rh_highspeed_hybrid"
        assert controller(raw)["argv"][3] == "mapless_rh_highspeed"
