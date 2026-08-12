"""Frozen Download controller and its exact MCO benchmark bindings."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import vda_rhp_benchmark.battle_fast2_baseline_node as baseline_entrypoint
from vda_rhp_benchmark.case_runner import (
    _expected_control_roles,
    build_production_runner,
)
from vda_rhp_benchmark.frozen_battle_fast2 import (
    FROZEN_BATTLE_FAST2_SHA256,
    FROZEN_BATTLE_FAST2_SIZE_BYTES,
    load_frozen_controller_module,
    load_frozen_provenance_bytes,
    load_frozen_source_bytes,
)
from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
CASES_ROOT = PACKAGE_ROOT / "config/cases"
SOURCE_SHA256 = (
    "0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c"
)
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
MANIFESTS = {
    "mco_battle_fast2_baseline_60s.yaml": (60.0, 148),
    "mco_battle_fast2_baseline_lap.yaml": (120.0, 149),
}


def _raw_manifest(name):
    return yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))


def test_frozen_payload_is_the_authenticated_byte_exact_download_source():
    payload = load_frozen_source_bytes()
    provenance = yaml.safe_load(load_frozen_provenance_bytes())

    assert len(payload) == FROZEN_BATTLE_FAST2_SIZE_BYTES == 28040
    assert hashlib.sha256(payload).hexdigest() == FROZEN_BATTLE_FAST2_SHA256
    assert FROZEN_BATTLE_FAST2_SHA256 == SOURCE_SHA256
    assert len(payload.splitlines()) == 651
    assert payload.count(b"\n") == 650
    assert not payload.endswith(b"\n")
    assert provenance == {
        "schema_version": 1,
        "artifact": "battle_fast2_node.py",
        "captured_on": "2026-07-17",
        "source_path": "/home/jetson/Downloads/battle_fast2_node.py",
        "source_sha256": SOURCE_SHA256,
        "source_size_bytes": 28040,
        "source_logical_line_count": 651,
        "source_newline_count": 650,
        "source_terminal_newline": False,
        "storage_resource": "battle_fast2_node.py.b64",
        "storage_encoding": "base64",
        "decision_logic_changes": "none",
        "runtime_adapter_changes": [
            "suppress module-global print calls",
        ],
    }

    original = Path(provenance["source_path"])
    if original.is_file():
        assert payload == original.read_bytes()


@pytest.mark.filterwarnings("ignore:invalid escape sequence.*")
def test_frozen_runtime_changes_only_the_module_print_binding(capsys):
    module = load_frozen_controller_module()

    assert module.__name__ == "vda_rhp_benchmark._frozen_battle_fast2_runtime"
    assert module.BattleVehicleNode.__module__ == module.__name__
    assert callable(module.main)
    module.__dict__["print"]("high-rate diagnostic", flush=True)
    assert capsys.readouterr().out == ""


def test_ros_entrypoint_delegates_arguments_to_frozen_main(monkeypatch):
    observed = []
    module = SimpleNamespace(main=lambda args=None: observed.append(args))
    monkeypatch.setattr(
        baseline_entrypoint,
        "load_frozen_controller_module",
        lambda: module,
    )

    baseline_entrypoint.main(args=["--example"])

    assert observed == [["--example"]]


@pytest.mark.parametrize("name,expected", MANIFESTS.items())
def test_mco_exact_baseline_manifest_is_safe_and_parseable(name, expected):
    raw = _raw_manifest(name)
    manifest = CaseManifest.from_dict(raw)
    duration_s, domain = expected

    assert manifest.method == "battle_fast2_download_baseline"
    assert manifest.track == "mco"
    assert manifest.seed == 1
    assert manifest.duration_s == duration_s
    assert manifest.ros_domain_id == domain
    assert manifest.vehicle_ros_domain_id == 10
    assert manifest.ros_localhost_only is True
    assert manifest.auto_reset_on_collision is False
    assert manifest.relay_enabled is True
    assert manifest.topics == tuple(topic for topic, _ in CORE_TOPICS)
    assert raw["baseline_source_sha256"] == SOURCE_SHA256
    assert raw["baseline_source_size_bytes"] == 28040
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
    bridge_parameters = ros_parameters(bridge.argv)
    controller_parameters = ros_parameters(controller.argv)
    assert bridge_parameters["benchmark_mode"] == "true"
    assert bridge_parameters["timestep"] == "0.02"
    assert bridge_parameters["map_base"].endswith("/maps/mco")
    assert bridge_parameters["drive_topic"] == "/drive_sim"
    assert bridge_parameters["scan_topic"] == "/scan"
    assert bridge_parameters["odom_topic"] == "/odom"
    assert bridge_parameters["auto_reset_on_collision"] == "false"
    assert controller.argv[1:4] == (
        "run",
        "vda_rhp_benchmark",
        "vda_rhp_battle_fast2_baseline",
    )
    assert controller_parameters == {
        "scan_topic": "/scan",
        "drive_topic": "/drive_vda_shadow",
        "marker_topic": "/vda_rhp/battle_fast2/arrow",
        "debug_scan_topic": "/vda_rhp/battle_fast2/front_scan",
        "use_sim_time": "false",
    }
    assert relay.argv[relay.argv.index("--input-topic") + 1] == (
        "/drive_vda_shadow"
    )
    assert relay.argv[relay.argv.index("--output-topic") + 1] == "/drive_sim"


def test_baseline_method_uses_core_topics_and_foundation_gates():
    profile = load_method_topic_profile(
        "battle_fast2_download_baseline",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "battle_fast2_download_baseline",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == CORE_TOPICS
    assert gates.method == "battle_fast2_download_baseline"
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


def test_baseline_manifest_builds_the_production_runner(tmp_path):
    manifest = CaseManifest.from_dict(
        _raw_manifest("mco_battle_fast2_baseline_60s.yaml")
    )

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == manifest


def test_aut_baseline_lap_reuses_the_frozen_controller_and_vehicle_contract():
    raw = _raw_manifest("aut_battle_fast2_baseline_lap.yaml")
    mco = _raw_manifest("mco_battle_fast2_baseline_lap.yaml")
    manifest = CaseManifest.from_dict(raw)
    bridge, controller, relay = manifest.processes
    bridge_parameters = ros_parameters(bridge.argv)

    assert manifest.case_id == "aut_battle_fast2_baseline_lap"
    assert manifest.run_id == "battle_fast2_aut_baseline_lap"
    assert manifest.method == "battle_fast2_download_baseline"
    assert manifest.track == "aut"
    assert manifest.duration_s == 120.0
    assert manifest.ros_domain_id == 163
    assert raw["baseline_source_sha256"] == SOURCE_SHA256
    assert raw["baseline_source_size_bytes"] == 28040
    assert raw["vehicle_contract_sha256"] == mco["vehicle_contract_sha256"]
    assert bridge_parameters["map_base"].endswith("/maps/aut")
    assert bridge_parameters["centerline_csv"].endswith(
        "/maps/aut_centerline.csv"
    )
    assert controller.argv == tuple(
        next(
            process["argv"]
            for process in mco["processes"]
            if process["role"] == "controller"
        )
    )
    assert relay.argv[relay.argv.index("--input-topic") + 1] == (
        "/drive_vda_shadow"
    )
    assert relay.argv[relay.argv.index("--output-topic") + 1] == "/drive_sim"


@pytest.mark.parametrize(
    "mutation,match",
    (
        ("source_sha", "baseline_source_sha256"),
        ("drive_topic", "drive_topic"),
        ("scan_topic", "scan_topic"),
    ),
)
def test_baseline_manifest_rejects_identity_or_topic_drift(mutation, match):
    raw = _raw_manifest("mco_battle_fast2_baseline_60s.yaml")
    if mutation == "source_sha":
        raw["baseline_source_sha256"] = "0" * 64
    else:
        controller = next(
            process
            for process in raw["processes"]
            if process["role"] == "controller"
        )
        old = {
            "drive_topic": "drive_topic:=/drive_vda_shadow",
            "scan_topic": "scan_topic:=/scan",
        }[mutation]
        index = controller["argv"].index(old)
        controller["argv"][index] = old.split(":=", 1)[0] + ":=/changed"

    with pytest.raises(ValueError, match=match):
        CaseManifest.from_dict(raw)


def test_package_metadata_installs_frozen_data_and_ros_entrypoint():
    setup_text = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    package_xml = (PACKAGE_ROOT / "package.xml").read_text(encoding="utf-8")

    assert '"vda_rhp_benchmark.frozen": ["*.b64", "*.yaml"]' in setup_text
    assert "vda_rhp_battle_fast2_baseline = " in setup_text
    for dependency in (
        "builtin_interfaces",
        "geometry_msgs",
        "visualization_msgs",
    ):
        assert "<exec_depend>{}</exec_depend>".format(dependency) in package_xml
