"""Formal MCO harness for the isolated high-speed hybrid candidate."""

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
EXPECTED_PARAMETERS = {
    "scan_topic": "/scan",
    "drive_topic": "/drive_vda_shadow",
    "marker_topic": "/vda_rhp/mapless_rh_highspeed/arrow",
    "debug_scan_topic": "/vda_rhp/mapless_rh_highspeed/front_scan",
    "base_speed_scale": "1.65",
    "command_speed_limit": "3.2",
    "command_steering_limit": "0.4189",
    "use_reachability_core": "false",
    "racing_line_enabled": "false",
    "adaptive_speed_enabled": "true",
    "adaptive_passthrough_ceiling_enabled": "true",
    "adaptive_recovery_enabled": "true",
    "adaptive_recovery_max_speed": "1.2",
    "adaptive_recovery_min_clearance": "0.08",
    "adaptive_recovery_max_steering_rate": "1.4",
    "adaptive_recovery_steering_ready_tolerance": "0.03",
    "adaptive_primary_fallback_enabled": "true",
    "adaptive_primary_fallback_max_speed": "1.2",
    "adaptive_primary_fallback_min_clearance": "0.03",
    "adaptive_primary_fallback_min_front_clearance": "0.45",
    "adaptive_alternative_clearance_improvement": "0.08",
    "adaptive_recovery_scan_stride": "2",
    "hard_speed_limit": "3.2",
    "nominal_straight_speed": "3.2",
    "minimum_speed": "1.6",
    "preview_base_distance": "2.0",
    "preview_time": "1.0",
    "preview_min_distance": "3.0",
    "preview_max_distance": "7.0",
    "clearance_hard": "0.25",
    "clearance_free": "0.60",
    "clearance_speed_min": "1.6",
    "stopping_margin": "0.35",
    "reachability_max_speed": "2.5",
    "reachability_wheelbase": "0.25",
    "reachability_vehicle_width": "0.29",
    "reachability_max_steer": "0.4189",
    "reachability_steer_samples": "15",
    "reachability_base_margin": "0.10",
    "shield_enabled": "false",
    "global_raceline_advisor_enabled": "false",
    "minimum_time_speed_advisor_enabled": "false",
    "mpc_advisor_enabled": "false",
    "advisor_candidate_scoring_enabled": "false",
    "advisor_reference_candidate_enabled": "false",
    "advisor_guided_candidate_enabled": "false",
    "racing_global_enabled": "false",
    "raceline_local_planner_enabled": "false",
    "raceline_map_topic": "/mapless_rh/disabled/map",
    "global_raceline_state_topic": (
        "/mapless_rh/disabled/global_raceline_state"
    ),
    "global_speed_state_topic": (
        "/mapless_rh/disabled/global_speed_state"
    ),
    "use_sim_time": "false",
}
MANIFESTS = {
    "mco_mapless_rh_highspeed_60s.yaml": (60.0, 150),
    "mco_mapless_rh_highspeed_lap.yaml": (120.0, 151),
}


def _raw_manifest(name):
    return yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,expected", MANIFESTS.items())
def test_candidate_manifest_is_exact_safe_and_parseable(name, expected):
    raw = _raw_manifest(name)
    manifest = CaseManifest.from_dict(raw)
    duration_s, domain = expected

    assert manifest.method == "mapless_rh_highspeed_hybrid"
    assert manifest.track == "mco"
    assert manifest.seed == 1
    assert manifest.duration_s == duration_s
    assert manifest.ros_domain_id == domain
    assert manifest.vehicle_ros_domain_id == 10
    assert manifest.auto_reset_on_collision is False
    assert manifest.relay_enabled is True
    assert manifest.topics == tuple(topic for topic, _ in CORE_TOPICS)
    assert [process.role for process in manifest.processes] == [
        "simulator",
        "controller",
        "relay",
    ]
    assert _expected_control_roles(manifest) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }

    bridge, controller, relay = manifest.processes
    assert ros_parameters(bridge.argv)["timestep"] == "0.02"
    assert controller.argv[1:4] == (
        "run",
        "spaceracing_2026",
        "mapless_rh_highspeed",
    )
    assert ros_parameters(controller.argv) == EXPECTED_PARAMETERS
    assert relay.argv[relay.argv.index("--input-topic") + 1] == (
        "/drive_vda_shadow"
    )
    assert relay.argv[relay.argv.index("--output-topic") + 1] == "/drive_sim"
    assert _expected_controller_mode(raw, manifest.method) is None


def test_candidate_method_uses_core_topics_and_foundation_gates():
    profile = load_method_topic_profile(
        "mapless_rh_highspeed_hybrid",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "mapless_rh_highspeed_hybrid",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == CORE_TOPICS
    assert gates.method == "mapless_rh_highspeed_hybrid"
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


def test_candidate_manifest_builds_the_production_runner(tmp_path):
    manifest = CaseManifest.from_dict(
        _raw_manifest("mco_mapless_rh_highspeed_60s.yaml")
    )

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == manifest


@pytest.mark.parametrize(
    "parameter,replacement",
    (
        ("base_speed_scale:=1.65", "base_speed_scale:=1.66"),
        ("command_speed_limit:=3.2", "command_speed_limit:=3.3"),
        ("adaptive_primary_fallback_max_speed:=1.2", "adaptive_primary_fallback_max_speed:=1.3"),
        ("shield_enabled:=false", "shield_enabled:=true"),
        ("raceline_map_topic:=/mapless_rh/disabled/map", "raceline_map_topic:=/map"),
    ),
)
def test_candidate_manifest_rejects_parameter_drift(parameter, replacement):
    raw = _raw_manifest("mco_mapless_rh_highspeed_60s.yaml")
    controller = next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )
    index = controller["argv"].index(parameter)
    controller["argv"][index] = replacement

    with pytest.raises(ValueError, match="mapless high-speed candidate"):
        CaseManifest.from_dict(raw)


def test_benchmark_package_declares_candidate_runtime_dependency():
    package_xml = (PACKAGE_ROOT / "package.xml").read_text(encoding="utf-8")

    assert (
        "<exec_depend>spaceracing_2026</exec_depend>" in package_xml
    )
