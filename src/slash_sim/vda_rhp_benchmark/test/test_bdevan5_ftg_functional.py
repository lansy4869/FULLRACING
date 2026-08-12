"""Strict benchmark identity tests for the independent FTG adaptation."""

from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.case_runner import (
    _expected_control_roles,
    build_production_runner,
)
from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
CASE_PATH = PACKAGE_ROOT / "config/cases/mco_bdevan5_ftg_functional_lap.yaml"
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
PINNED_PARAMETERS = {
    "scan_topic": "/scan",
    "drive_topic": "/drive_vda_shadow",
    "expected_beam_count": "1080",
    "expected_field_of_view_rad": "4.7",
    "field_of_view_tolerance_rad": "0.001",
    "crop_beams_each_side": "135",
    "preprocess_conv_size": "3",
    "best_point_conv_size": "80",
    "max_lidar_dist_m": "10.0",
    "bubble_radius_beams": "160",
    "safe_threshold_beams": "5",
    "fast_speed_mps": "5.0",
    "straights_speed_mps": "5.0",
    "corners_speed_mps": "3.0",
    "straights_steering_angle_rad": "0.174",
    "fast_steering_angle_rad": "0.0785",
    "maximum_steering_angle_rad": "0.4",
    "use_sim_time": "false",
}


def _raw_manifest():
    return yaml.safe_load(CASE_PATH.read_text(encoding="utf-8"))


def test_canonical_mco_manifest_binds_identity_provenance_and_native_params():
    raw = _raw_manifest()
    manifest = CaseManifest.from_dict(raw)
    controller = next(
        process for process in manifest.processes if process.role == "controller"
    )

    assert manifest.case_id == "mco_bdevan5_ftg_functional_lap"
    assert manifest.run_id == "bdevan5_ftg_functional_mco_lap"
    assert manifest.method == "bdevan5_ftg_functional"
    assert manifest.track == "mco"
    assert manifest.seed == 1
    assert manifest.duration_s == 120.0
    assert manifest.ros_domain_id == 167
    assert manifest.vehicle_ros_domain_id == 10
    assert manifest.ros_localhost_only is True
    assert manifest.auto_reset_on_collision is False
    assert manifest.relay_enabled is True
    assert manifest.topics == tuple(topic for topic, _ in CORE_TOPICS)
    assert controller.argv[1:4] == (
        "run",
        "spaceracing_2026",
        "bdevan5_ftg_functional",
    )
    assert ros_parameters(controller.argv) == PINNED_PARAMETERS
    assert raw["upstream_commit"] == (
        "c9730789dd0fa85fc18dd4b600c5246e134ebe22"
    )
    assert raw["upstream_source_sha256"] == (
        "ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd"
    )
    assert raw["upstream_params_sha256"] == (
        "c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4"
    )
    assert raw["adaptation_kind"] == "behavior_derived_functional"
    assert "rightmost-first" in raw["adaptation_notice"]
    assert _expected_control_roles(manifest) == {
        "/bdevan5_ftg_functional": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }


def test_ftg_uses_core_topics_and_unchanged_foundation_clearance_gate():
    profile = load_method_topic_profile(
        "bdevan5_ftg_functional",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "bdevan5_ftg_functional",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == CORE_TOPICS
    assert gates.method == "bdevan5_ftg_functional"
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )
    assert gates.metric_gates[0].minimum == 0.43


def test_ftg_manifest_builds_production_runner_without_starting_ros(tmp_path):
    manifest = CaseManifest.from_dict(_raw_manifest())

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == manifest


@pytest.mark.parametrize(
    "parameter,replacement",
    (
        ("fast_speed_mps:=5.0", "fast_speed_mps:=3.2"),
        ("safe_threshold_beams:=5", "safe_threshold_beams:=6"),
        ("expected_beam_count:=1080", "expected_beam_count:=720"),
        ("drive_topic:=/drive_vda_shadow", "drive_topic:=/drive_sim"),
    ),
)
def test_manifest_rejects_parameter_or_authority_drift(parameter, replacement):
    raw = _raw_manifest()
    controller = next(
        process for process in raw["processes"] if process["role"] == "controller"
    )
    index = controller["argv"].index(parameter)
    controller["argv"][index] = replacement

    with pytest.raises(ValueError):
        CaseManifest.from_dict(raw)


def test_manifest_rejects_false_method_identity():
    raw = _raw_manifest()
    raw["method"] = "battle_fast2_download_baseline"

    with pytest.raises(ValueError, match="method must match"):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "field,replacement",
    (
        ("upstream_source_id", "UNREVIEWED_SOURCE"),
        ("upstream_commit", "0" * 40),
        ("upstream_source_path", "other/FollowTheGap.py"),
        ("upstream_source_sha256", "0" * 64),
        ("upstream_params_path", "other/FollowTheGap.yaml"),
        ("upstream_params_sha256", "0" * 64),
        ("upstream_license", "MIT"),
        ("upstream_license_sha256", "0" * 64),
        ("adaptation_kind", "exact_reproduction"),
        ("adaptation_notice", "rightmost-first details omitted"),
    ),
)
def test_manifest_rejects_every_ftg_provenance_drift(field, replacement):
    raw = _raw_manifest()
    raw[field] = replacement

    with pytest.raises(ValueError, match=field):
        CaseManifest.from_dict(raw)


def test_source_ledger_names_actual_selector_and_records_adapted_paths():
    ledger_path = (
        REPOSITORY_ROOT / "docs/research/vda_rhp/upstream_sources.yaml"
    )
    ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    source = next(
        item
        for item in ledger["sources"]
        if item["source_id"] == "F1TENTH_BENCHMARKS"
    )
    ftg = next(
        item
        for item in source["selected_files"]
        if item["path"].endswith("FollowTheGap.py")
    )

    assert "qualifying-gap" in ftg["reuse_boundary"]
    assert "maximum-gap selection" not in ftg["reuse_boundary"]
    assert ftg["modification_date"] == "2026-08-09"
    assert set(ftg["adapted_runtime_paths"]) == {
        "src/slash_navigation/spaceracing_2026/spaceracing_2026/"
        "bdevan5_ftg_core.py",
        "src/slash_navigation/spaceracing_2026/spaceracing_2026/"
        "bdevan5_ftg_node.py",
    }
    assert all((REPOSITORY_ROOT / path).is_file() for path in ftg[
        "adapted_runtime_paths"
    ])
