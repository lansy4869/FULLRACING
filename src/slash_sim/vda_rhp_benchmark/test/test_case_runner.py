import argparse
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import types

import pytest
import yaml

import vda_rhp_benchmark.case_runner as case_runner_module
from vda_rhp_benchmark.case_runner import (
    ARTIFACT_NAMES,
    CaseResult,
    CaseRunner,
    CleanupIncomplete,
    EventCollisionPredicate,
    MonitorEvidence,
    PrivateDriveRelayIO,
    ProductionStartupProbe,
    GraphTransitionFilter,
    StatusTransitionFilter,
    RequiredProcessExited,
    RunnerTermination,
    _append_framed_event,
    _ackermann_command_is_finite,
    _load_case_from_cli,
    _monitor_main,
    _relay_main,
    _validated_internal_mode_arguments,
    append_external_collision_event,
    append_monitor_event,
    bind_track_assets,
    build_production_runner,
    collect_cpu_governor,
    collect_track_assets,
    discover_repository_root,
    repository_dirty_sha256,
    resolve_module_origin,
    result_directory,
    run_with_signal_handlers,
    sanitize_package_lock,
    validate_provenance_hints,
)
from vda_rhp_benchmark.graph_guard import validate_controller_graph
from vda_rhp_benchmark.manifest import (
    CaseManifest,
    ProcessSpec,
    RESOLVED_VEHICLE_CONTRACT,
)
from vda_rhp_benchmark.offline_evaluator import (
    ArtifactBinding,
    DeferredVerdictCommit,
    FileBinding,
    FinalizationResult,
    OfflineMetricSamples,
)
from vda_rhp_benchmark.verdict import CaseEvidence, Verdict


ROOT = Path(__file__).resolve().parents[4]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VEHICLE_CONFIG = (
    ROOT / "src/slash_navigation/vda_rhp_planner/config/vehicle.yaml"
)

VEHICLE_ROS_ARGUMENTS = [
    "-p",
    "vehicle_length:=0.50",
    "-p",
    "vehicle_width:=0.29",
    "-p",
    "vehicle_wheelbase:=0.25",
    "-p",
    "vehicle_lf:=0.125",
    "-p",
    "vehicle_lr:=0.125",
    "-p",
    "laser_x_offset:=0.12",
]


def test_startup_command_finite_check_matches_all_five_drive_fields():
    drive = types.SimpleNamespace(
        steering_angle=0.1,
        steering_angle_velocity=0.0,
        speed=2.0,
        acceleration=0.0,
        jerk=0.0,
    )
    message = types.SimpleNamespace(drive=drive)

    assert _ackermann_command_is_finite(message) is True
    for field in vars(drive):
        invalid = types.SimpleNamespace(**vars(drive))
        setattr(invalid, field, float("nan"))
        assert _ackermann_command_is_finite(
            types.SimpleNamespace(drive=invalid)
        ) is False


def valid_manifest(relay_enabled=False, duration_s=0.3):
    return CaseManifest.from_dict(
        {
            "case_id": "case",
            "run_id": "run-001",
            "method": "zero_command",
            "track": "spielberg",
            "seed": 7,
            "ros_domain_id": 140,
            "vehicle_ros_domain_id": 10,
            "ros_localhost_only": True,
            "duration_s": duration_s,
            "bridge_drive_topic": "/drive_sim",
            "planner_drive_topic": "/drive_vda_shadow",
            "auto_reset_on_collision": False,
            "relay_enabled": relay_enabled,
            **RESOLVED_VEHICLE_CONTRACT,
            "topics": [
                "/scan",
                "/odom",
                "/drive_vda_shadow",
                "/f1tenth_gym/experiment_status",
            ],
            "processes": [
                {
                    "name": "bridge",
                    "role": "simulator",
                    "argv": [
                        "ros2",
                        "run",
                        "f1tenth_gym_ros_bridge",
                        "f1tenth_gym_bridge",
                        "--ros-args",
                    ] + VEHICLE_ROS_ARGUMENTS,
                    "environment": {"PROCESS_TAG": "bridge"},
                    "startup_timeout_s": 1.0,
                    "shutdown_timeout_s": 0.2,
                    "required": True,
                },
                {
                    "name": "controller",
                    "role": "controller",
                    "argv": [
                        "ros2",
                        "run",
                        "vda_rhp_benchmark",
                        "vda_rhp_zero_command",
                    ],
                    "startup_timeout_s": 1.0,
                    "shutdown_timeout_s": 0.2,
                    "required": True,
                },
            ],
        }
    )


def write_production_track_assets(tmp_path):
    track = tmp_path / "production_track"
    track.mkdir(parents=True, exist_ok=True)
    map_base = track / "Spielberg_map"
    map_yaml = track / "Spielberg_map.yaml"
    map_image = track / "Spielberg_map.png"
    centerline = track / "Spielberg_reftrack.csv"
    map_yaml.write_text(
        "image: Spielberg_map.png\n"
        "resolution: 0.05\n"
        "origin: [0.0, 0.0, 0.0]\n"
        "negate: 0\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.196\n",
        encoding="utf-8",
    )
    map_image.write_bytes(b"controlled-map-image")
    centerline.write_text("x,y\n0.0,0.0\n1.0,0.0\n", encoding="utf-8")
    return {
        "map_base": str(map_base.resolve()),
        "map_yaml": str(map_yaml.resolve()),
        "map_image": str(map_image.resolve()),
        "centerline_csv": str(centerline.resolve()),
    }


def production_manifest(tmp_path, duration_s=0.3):
    assets = write_production_track_assets(tmp_path)
    vehicle_contract_path = tmp_path / "vehicle.yaml"
    vehicle_contract_path.write_bytes(VEHICLE_CONFIG.read_bytes())
    vehicle_contract_sha256 = hashlib.sha256(
        vehicle_contract_path.read_bytes()
    ).hexdigest()
    raw = valid_manifest(duration_s=duration_s).to_dict()
    raw.update(
        {
            **assets,
            "benchmark_mode": True,
            "vehicle_contract_path": str(vehicle_contract_path.resolve()),
            "vehicle_contract_sha256": vehicle_contract_sha256,
            "ground_truth_odom_topic": "/vda_benchmark/ground_truth/odom",
            "command_timeout_s": 0.2,
            "publish_path": False,
            "publish_markers": False,
            "publish_map": False,
        }
    )
    raw["processes"][0]["argv"] = [
        "ros2",
        "run",
        "f1tenth_gym_ros_bridge",
        "f1tenth_gym_bridge",
        "--ros-args",
        "-p",
        "benchmark_mode:=true",
        "-p",
        "vehicle_contract_path:={}".format(vehicle_contract_path.resolve()),
        "-p",
        "vehicle_contract_sha256:={}".format(vehicle_contract_sha256),
        "-p",
        "map_base:={}".format(assets["map_base"]),
        "-p",
        "centerline_csv:={}".format(assets["centerline_csv"]),
        "-p",
        "drive_topic:=/drive_sim",
        "-p",
        "scan_topic:=/scan",
        "-p",
        "odom_topic:=/odom",
        "-p",
        "ground_truth_odom_topic:=/vda_benchmark/ground_truth/odom",
        "-p",
        "auto_reset_on_collision:=false",
        "-p",
        "command_timeout_s:=0.2",
    ] + VEHICLE_ROS_ARGUMENTS + [
        "-p",
        "publish_path:=false",
        "-p",
        "publish_markers:=false",
        "-p",
        "publish_map:=false",
    ]
    raw["processes"][1]["argv"] = [
        "ros2",
        "run",
        "vda_rhp_benchmark",
        "vda_rhp_zero_command",
        "--ros-args",
        "-p",
        "output_topic:=/drive_vda_shadow",
    ]
    raw["topics"].append("/vda_benchmark/ground_truth/odom")
    return CaseManifest.from_dict(raw)


def production_manifest_with_endpoints(tmp_path, planner_topic, bridge_topic):
    manifest = production_manifest(tmp_path)
    processes = []
    for process in manifest.processes:
        argv = tuple(
            token.replace(manifest.planner_drive_topic, planner_topic).replace(
                manifest.bridge_drive_topic, bridge_topic
            )
            for token in process.argv
        )
        processes.append(replace(process, argv=argv))
    return replace(
        manifest,
        planner_drive_topic=planner_topic,
        bridge_drive_topic=bridge_topic,
        processes=tuple(processes),
    )


def production_relay_manifest(
    tmp_path, duration_s=0.1, startup_timeout_s=1.0
):
    raw = production_manifest(tmp_path, duration_s=duration_s).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append(
        {
            "name": "relay",
            "role": "relay",
            "argv": [
                "ros2",
                "run",
                "vda_rhp_benchmark",
                "vda_rhp_run_case",
                "--relay",
                "--input-topic",
                "/drive_vda_shadow",
                "--output-topic",
                "/drive_sim",
            ],
            "startup_timeout_s": startup_timeout_s,
            "shutdown_timeout_s": 0.1,
            "required": True,
        }
    )
    return CaseManifest.from_dict(raw)


def append_ready_monitor_evidence(events, guard_generations=()):
    append_monitor_event(
        events,
        "experiment_status_sample",
        collision=False,
        collision_count=0,
        reset_count=0,
        sim_step=1,
        sim_time_s=0.1,
        wall_elapsed_s=0.2,
        real_time_factor=0.5,
    )
    append_safe_graph_snapshot(events)
    append_planner_command_sample(events)
    for status_generation, graph_generation in guard_generations:
        append_monitor_event(
            events,
            "relay_guard_evidence",
            status_generation=status_generation,
            graph_generation=graph_generation,
            ready=True,
            graph_safe=True,
        )


def append_planner_command_sample(events, finite=True):
    append_monitor_event(
        events,
        "planner_command_sample",
        finite=finite,
        status_generation=1,
        graph_generation=1,
    )


def safe_graph_verdict_payload():
    return production_graph_verdict(relay_enabled=False).to_dict()


def production_graph_verdict(relay_enabled):
    roles = {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_zero_command": "controller",
        "/_ros2cli_rosbag2": "infrastructure",
        "/vda_rhp_experiment_status_monitor": "evaluator",
    }
    node_infos = {
        "/f1tenth_gym_bridge": {
            "subscriptions": ["/drive_sim"],
            "publishers": [
                "/f1tenth_gym/experiment_status",
                "/odom",
                "/scan",
                "/vda_benchmark/ground_truth/odom",
            ],
        },
        "/vda_rhp_zero_command": {
            "subscriptions": ["/odom", "/scan"],
            "publishers": ["/drive_vda_shadow"],
        },
        "/_ros2cli_rosbag2": {
            "subscriptions": [
                "/drive_vda_shadow",
                "/f1tenth_gym/experiment_status",
                "/odom",
                "/scan",
                "/vda_benchmark/ground_truth/odom",
            ],
            "publishers": ["/rosout"],
        },
        "/vda_rhp_experiment_status_monitor": {
            "subscriptions": ["/f1tenth_gym/experiment_status"],
            "publishers": ["/rosout"],
        },
    }
    expected_control_roles = {
        "/vda_rhp_zero_command": "controller",
    }
    if relay_enabled:
        roles["/vda_rhp_private_drive_relay"] = "relay"
        node_infos["/vda_rhp_private_drive_relay"] = {
            "subscriptions": ["/drive_vda_shadow"],
            "publishers": ["/drive_sim"],
        }
        expected_control_roles[
            "/vda_rhp_private_drive_relay"
        ] = "relay"
    return validate_controller_graph(
        roles,
        node_infos,
        required_role_counts={
            "controller": 1,
            "relay": 1 if relay_enabled else 0,
        },
        expected_control_roles=expected_control_roles,
        trusted_non_control_roles={
            "/f1tenth_gym_bridge": "simulator",
            "/vda_rhp_experiment_status_monitor": "evaluator",
            "/_ros2cli_rosbag2": "infrastructure",
        },
    )


def append_safe_graph_snapshot(events, **changes):
    snapshot = {
        "schema_version": 1,
        "availability": {
            "scan_publisher": True,
            "odom_publisher": True,
            "status_publisher": True,
            "planner_output_publisher": True,
            "forbidden_drive_publisher": False,
        },
        "graph_verdict": safe_graph_verdict_payload(),
    }
    snapshot.update(changes)
    append_monitor_event(events, "experiment_graph_snapshot", **snapshot)


def append_post_relay_graph_snapshot(events, **changes):
    verdict = production_graph_verdict(relay_enabled=True)
    assert verdict.accepted is True
    append_safe_graph_snapshot(
        events,
        graph_verdict=verdict.to_dict(),
        **changes
    )


def post_guard_evidence_sleeper(clock, events, guard_generations):
    pending = iter(guard_generations)

    def sleep_and_emit(duration):
        clock.sleep(duration)
        if not events.is_file() or not any(
            json.loads(line).get("event") == "relay_guard_sample"
            for line in events.read_text().splitlines()
        ):
            return
        try:
            sample = next(pending)
        except StopIteration:
            return
        status_generation, graph_generation = sample[:2]
        ready, graph_safe = sample[2:] if len(sample) == 4 else (True, True)
        append_monitor_event(
            events,
            "relay_guard_evidence",
            status_generation=status_generation,
            graph_generation=graph_generation,
            ready=ready,
            graph_safe=graph_safe,
        )

    return sleep_and_emit


def auxiliary_spec(name, role="infrastructure", timeout=0.2):
    if name == "recorder":
        argv = ["ros2", "bag", "record", "-o", "/tmp/test-bag", "/scan"]
    elif name == "monitor":
        argv = [
            "ros2",
            "run",
            "vda_rhp_benchmark",
            "vda_rhp_run_case",
            "--monitor",
            "--events-path",
            "/tmp/test-events.jsonl",
            "--status-topic",
            "/f1tenth_gym/experiment_status",
        ]
    elif name == "relay":
        argv = [
            "ros2",
            "run",
            "vda_rhp_benchmark",
            "vda_rhp_run_case",
            "--relay",
            "--input-topic",
            "/drive_vda_shadow",
            "--output-topic",
            "/drive_sim",
        ]
    else:
        raise ValueError("unsupported test auxiliary")
    return ProcessSpec.from_dict(
        {
            "name": name,
            "role": role,
            "argv": argv,
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": timeout,
            "required": True,
        }
    )


def manifest_with_relay(duration_s=0.3, relay=None):
    raw = valid_manifest(relay_enabled=False, duration_s=duration_s).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append((relay or auxiliary_spec("relay", "relay")).to_dict())
    return CaseManifest.from_dict(raw)


class FakeClock:
    def __init__(self, now=100.0):
        self.value = now
        self.sleeps = []

    def now(self):
        return self.value

    def sleep(self, duration):
        assert 0.0 <= duration <= 2.0
        self.sleeps.append(duration)
        self.value += duration


class FakeProcess:
    def __init__(self, pid, returncode=None):
        self.pid = pid
        self.returncode = returncode
        self.wait_calls = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired(["fake"], timeout)
        return self.returncode


class FakeProcessFactory:
    def __init__(self, before_spawn=None, returncodes=None):
        self.before_spawn = before_spawn
        self.returncodes = list(returncodes or [])
        self.calls = []
        self.processes = []

    def __call__(self, argv, **kwargs):
        if self.before_spawn is not None and not self.calls:
            self.before_spawn()
        process = FakeProcess(
            3100 + len(self.calls),
            self.returncodes.pop(0) if self.returncodes else None,
        )
        call = {"argv": argv, **kwargs}
        self.calls.append(call)
        self.processes.append(process)
        return process


def mark_fake_process_killed(factory, pgid, sig):
    process = next(
        candidate for candidate in factory.processes if candidate.pid == pgid
    )
    process.returncode = -int(sig)


class FakeSignalApi:
    SIGTERM = signal.SIGTERM
    SIGHUP = signal.SIGHUP
    SIGINT = signal.SIGINT

    def __init__(self):
        self.original = {
            self.SIGTERM: object(),
            self.SIGHUP: object(),
            self.SIGINT: object(),
        }
        self.handlers = dict(self.original)

    def signal(self, signum, handler):
        previous = self.handlers[signum]
        self.handlers[signum] = handler
        return previous


def complete_provenance():
    return {
        "repository_commit": "a" * 40,
        "dirty_diff_sha256": "b" * 64,
        "host": "test-host",
        "kernel": "test-kernel",
        "python_package_lock": ["pytest==test"],
        "f1tenth_gym_path": "/opt/f110_gym",
        "f1tenth_gym_commit": "c" * 40,
        "track_sha256": "d" * 64,
        "track_assets": {
            "centerline_csv": {"path": "/tmp/centerline.csv", "sha256": "d" * 64},
            "map_image": {"path": "/tmp/map.png", "sha256": "e" * 64},
            "map_yaml": {"path": "/tmp/map.yaml", "sha256": "f" * 64},
        },
        "cpu_governor": "performance",
    }


def fake_finalization_result(passed=True, failed_gates=()):
    return FinalizationResult(
        evidence=CaseEvidence(
            bag=None,
            graph=None,
            graph_identity_contract=None,
            metrics=None,
            vehicle_contract=None,
        ),
        verdict=Verdict(
            passed=passed,
            failed_gates=tuple(failed_gates),
            results=(),
            method="zero_command",
        ),
        native_samples=OfflineMetricSamples(
            status=(),
            commands=(),
            scans=(),
            odometry=(),
            ground_truth=(),
        ),
        artifact_paths={},
    )


def fake_deferred_finalization_result(request, passed=True):
    case_directory = Path(request.case_directory)
    payload = (
        "# Verdict: {}\n".format("PASS" if passed else "FAIL")
    ).encode("utf-8")
    pending_path = case_directory / ".verdict.md.pending"
    final_path = case_directory / "verdict.md"
    pending_path.write_bytes(payload)
    events_path = case_directory / "events.jsonl"
    events_payload = events_path.read_bytes()
    process_path = case_directory / "processes.json"
    fake_bag_directory = case_directory / "bag"
    fake_bag_path = fake_bag_directory / "recording_0.db3"
    fake_bag_path.write_bytes(b"closed fake bag evidence")
    process_binding = FileBinding(
        path=process_path,
        sha256=hashlib.sha256(process_path.read_bytes()).hexdigest(),
    )
    bag_binding = FileBinding(
        path=fake_bag_path,
        sha256=hashlib.sha256(fake_bag_path.read_bytes()).hexdigest(),
    )
    artifact_paths = {}
    artifact_bindings = []
    for key, name in (
        ("graph_json", "graph.json"),
        ("vehicle_contract_json", "vehicle_contract.json"),
        ("metrics_json", "metrics.json"),
        ("metrics_csv", "metrics.csv"),
    ):
        artifact_path = case_directory / name
        artifact_payload = ("sealed fake {} evidence\n".format(name)).encode(
            "utf-8"
        )
        artifact_path.write_bytes(artifact_payload)
        artifact_paths[key] = artifact_path
        artifact_bindings.append(
            ArtifactBinding(
                path=artifact_path,
                sha256=hashlib.sha256(artifact_payload).hexdigest(),
                size_bytes=len(artifact_payload),
            )
        )
    artifact_paths["verdict_markdown"] = final_path
    return replace(
        fake_finalization_result(passed=passed),
        artifact_paths=artifact_paths,
        deferred_verdict=DeferredVerdictCommit(
            pending_path=pending_path,
            final_path=final_path,
            sha256=hashlib.sha256(payload).hexdigest(),
            events_path=events_path,
            events_prefix_sha256=hashlib.sha256(events_payload).hexdigest(),
            events_prefix_size_bytes=len(events_payload),
            expected_terminal_status=request.outcome.status,
            expected_terminal_reason=request.outcome.reason,
            input_bindings=(
                request.vehicle_contract_binding,
                request.map_yaml_binding,
                request.map_image_binding,
            )
            + request.runtime_bindings
            + request.prepared_input_bindings
            + (process_binding,),
            bag_bindings=(bag_binding,),
            artifact_bindings=tuple(artifact_bindings),
        ),
    )


def make_runner(tmp_path, **changes):
    clock = changes.pop("clock", FakeClock())
    factory = changes.pop("process_factory", FakeProcessFactory())
    signals = changes.pop("signals", [])
    signal_process_group = changes.pop("signal_process_group", None)
    if signal_process_group is None:
        def signal_process_group(pgid, sig):
            signals.append((pgid, sig))
            if sig == signal.SIGKILL:
                for process in factory.processes:
                    if process.pid == pgid:
                        process.returncode = -int(sig)
                        break
    runner = CaseRunner(
        manifest=changes.pop("manifest", valid_manifest()),
        results_root=tmp_path / "results/vda_rhp",
        repository_root=ROOT,
        process_factory=factory,
        signal_process_group=signal_process_group,
        clock=clock.now,
        sleeper=changes.pop("sleeper", clock.sleep),
        readiness_predicate=changes.pop("readiness_predicate", lambda: True),
        graph_predicate=changes.pop("graph_predicate", lambda: True),
        post_relay_graph_baseline=changes.pop(
            "post_relay_graph_baseline", lambda: 0
        ),
        post_relay_graph_predicate=changes.pop(
            "post_relay_graph_predicate", lambda generation: True
        ),
        collision_predicate=changes.pop("collision_predicate", lambda: False),
        startup_probe=changes.pop("startup_probe", lambda spec, target: True),
        provenance_collector=changes.pop("provenance_collector", complete_provenance),
        recorder_spec=changes.pop("recorder_spec", auxiliary_spec("recorder")),
        monitor_spec=changes.pop("monitor_spec", auxiliary_spec("monitor", "evaluator")),
        sample_period_s=changes.pop("sample_period_s", 0.1),
        parent_environment=changes.pop(
            "parent_environment",
            {"ROS_DOMAIN_ID": "7", "ROS_LOCALHOST_ONLY": "0", "HOME": "/home/test"},
        ),
        **changes,
    )
    return runner, factory, clock, signals


def test_result_directory_uses_exact_hierarchy():
    path = result_directory(Path("results/vda_rhp"), valid_manifest())
    assert path == Path(
        "results/vda_rhp/run-001/zero_command/spielberg/seed_007"
    )


@pytest.mark.parametrize(
    "sample_period_s",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False, "0.1"],
)
def test_runner_rejects_non_finite_non_numeric_or_boolean_sample_period(
    tmp_path, sample_period_s
):
    with pytest.raises((TypeError, ValueError), match="sample_period_s"):
        make_runner(tmp_path, sample_period_s=sample_period_s)


def test_prepare_creates_exact_layout_once_and_refuses_preexisting_target(tmp_path):
    runner, _, _, _ = make_runner(tmp_path)
    target = runner.prepare()
    assert target == (
        tmp_path
        / "results/vda_rhp/run-001/zero_command/spielberg/seed_007"
    )
    assert {path.name for path in target.iterdir()} == ARTIFACT_NAMES
    assert "verdict.md" not in ARTIFACT_NAMES
    assert not (target / "verdict.md").exists()
    assert (target / "bag").is_dir()
    sentinel = target / "manifest.yaml"
    before = sentinel.read_bytes()
    second, _, _, _ = make_runner(tmp_path)
    with pytest.raises(FileExistsError):
        second.prepare()
    assert sentinel.read_bytes() == before


def test_legacy_run_without_finalizer_never_creates_verdict_commit_marker(
    tmp_path,
):
    runner, _, _, _ = make_runner(tmp_path)

    result = runner.run()

    assert result.status == "completed"
    assert not (runner.case_directory / "verdict.md").exists()
    assert not (runner.case_directory / ".verdict.md.pending").exists()


def test_default_recorder_uses_resolved_qos_case_output_and_exact_topic_order(
    tmp_path,
):
    qos_path = tmp_path / "installed/config/rosbag_qos.yaml"
    qos_path.parent.mkdir(parents=True)
    qos_path.write_text("/scan: {}\n", encoding="utf-8")
    bag_topics_path = PACKAGE_ROOT / "config/bag_topics.yaml"

    def resolve_config(name):
        if name == "rosbag_qos.yaml":
            return qos_path.resolve()
        return (PACKAGE_ROOT / "config" / name).resolve()

    manifest_data = valid_manifest().to_dict()
    manifest_data["processes"][0]["startup_timeout_s"] = 120.0
    manifest = CaseManifest.from_dict(manifest_data)
    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        recorder_spec=None,
        monitor_spec=None,
        config_path_resolver=resolve_config,
    )
    target = result_directory(tmp_path / "results/vda_rhp", manifest)

    assert runner._recorder_spec.argv == (
        "ros2",
        "bag",
        "record",
        "--qos-profile-overrides-path",
        str(qos_path.resolve()),
        "-o",
        str(target / "bag/recording"),
        *manifest.topics,
    )
    assert runner._recorder_spec.startup_timeout_s == 1.0
    assert runner._monitor_spec.startup_timeout_s == 1.0
    runner.prepare()
    params = yaml.safe_load((target / "params.yaml").read_text(encoding="utf-8"))
    assert params["evidence_config"] == {
        "method": "zero_command",
        "rosbag_qos_path": str(qos_path.resolve()),
        "runtime_configs": {
            "bag_topics.yaml": {
                "path": str(bag_topics_path.resolve()),
                "sha256": hashlib.sha256(
                    bag_topics_path.read_bytes()
                ).hexdigest(),
            },
            "rosbag_qos.yaml": {
                "path": str(qos_path.resolve()),
                "sha256": hashlib.sha256(qos_path.read_bytes()).hexdigest(),
            },
            "gates.yaml": {
                "path": str((PACKAGE_ROOT / "config/gates.yaml").resolve()),
                "sha256": hashlib.sha256(
                    (PACKAGE_ROOT / "config/gates.yaml").read_bytes()
                ).hexdigest(),
            },
        },
        "required_topics": {
            "/scan": "sensor_msgs/msg/LaserScan",
            "/odom": "nav_msgs/msg/Odometry",
            "/drive_vda_shadow": "ackermann_msgs/msg/AckermannDriveStamped",
            "/f1tenth_gym/experiment_status": (
                "vda_rhp_msgs/msg/ExperimentStatus"
            ),
            "/vda_benchmark/ground_truth/odom": "nav_msgs/msg/Odometry",
        },
    }
    runner.cleanup()


@pytest.mark.parametrize("phase", ["before_prepare", "after_prepare"])
def test_runtime_config_changes_fail_before_the_first_process(tmp_path, phase):
    config_root = tmp_path / "installed/config"
    config_root.mkdir(parents=True)
    for name in ("bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"):
        source = PACKAGE_ROOT / "config" / name
        (config_root / name).write_bytes(source.read_bytes())

    runner, factory, _, _ = make_runner(
        tmp_path,
        config_path_resolver=lambda name: (config_root / name).resolve(),
    )
    if phase == "after_prepare":
        runner.prepare()
    qos_path = config_root / "rosbag_qos.yaml"
    qos_path.write_bytes(qos_path.read_bytes() + b"\n/map: {}\n")

    with pytest.raises(ValueError, match="runtime config.*changed"):
        if phase == "before_prepare":
            runner.prepare()
        else:
            runner._spawn(runner._base_process_specs[0])

    assert factory.calls == []
    runner.cleanup()


def test_runtime_config_change_after_first_spawn_blocks_recorder(tmp_path):
    config_root = tmp_path / "installed/config"
    config_root.mkdir(parents=True)
    for name in ("bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"):
        source = PACKAGE_ROOT / "config" / name
        (config_root / name).write_bytes(source.read_bytes())

    runner, factory, _, _ = make_runner(
        tmp_path,
        config_path_resolver=lambda name: (config_root / name).resolve(),
    )
    runner.prepare()
    runner._spawn(runner._base_process_specs[0])
    qos_path = config_root / "rosbag_qos.yaml"
    qos_path.write_bytes(qos_path.read_bytes() + b"\n/map: {}\n")

    with pytest.raises(ValueError, match="runtime config.*changed"):
        runner._spawn(runner._recorder_spec)

    assert [call["name"] for call in factory.calls] == ["bridge"]
    runner.cleanup()


def test_production_runner_cannot_override_the_qos_recorder(tmp_path):
    with pytest.raises(ValueError, match="recorder_spec.*cannot be overridden"):
        build_production_runner(
            production_manifest(tmp_path),
            tmp_path / "results",
            ROOT,
            recorder_spec=auxiliary_spec("recorder"),
        )


def test_production_runner_cannot_override_the_monitor(tmp_path):
    with pytest.raises(ValueError, match="monitor_spec.*cannot be overridden"):
        build_production_runner(
            production_manifest(tmp_path),
            tmp_path / "results",
            ROOT,
            monitor_spec=auxiliary_spec("monitor", "evaluator"),
        )


def test_production_runner_cannot_override_the_offline_finalizer(tmp_path):
    with pytest.raises(ValueError, match="evidence_finalizer.*cannot be overridden"):
        build_production_runner(
            production_manifest(tmp_path),
            tmp_path / "results",
            ROOT,
            evidence_finalizer=lambda request: None,
        )


@pytest.mark.parametrize(
    "option,value",
    [
        ("post_relay_graph_baseline", lambda: 0),
        ("post_relay_graph_predicate", lambda generation: True),
        ("runtime_graph_baseline", lambda: 0),
        ("runtime_graph_predicate", lambda generation: True),
    ],
)
def test_production_runner_cannot_override_runtime_graph_evidence(
    tmp_path, option, value
):
    with pytest.raises(ValueError, match="predicates cannot be overridden"):
        build_production_runner(
            production_manifest(tmp_path),
            tmp_path / "results",
            ROOT,
            **{option: value}
        )


def test_production_manifest_cannot_add_a_second_recorder(tmp_path):
    raw = production_manifest(tmp_path).to_dict()
    raw["processes"].append(
        {
            "name": "extra_recorder",
            "role": "infrastructure",
            "argv": [
                "ros2",
                "bag",
                "record",
                "-o",
                str((tmp_path / "outside-case-bag").resolve()),
                "/map",
            ],
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": 1.0,
            "required": True,
        }
    )

    with pytest.raises(ValueError, match="runner-owned.*infrastructure"):
        build_production_runner(
            CaseManifest.from_dict(raw),
            tmp_path / "results",
            ROOT,
        )


def test_all_provenance_and_placeholders_exist_before_first_spawn(tmp_path):
    runner_ref = []

    def assert_prepared():
        target = runner_ref[0].case_directory
        assert target is not None
        assert {path.name for path in target.iterdir()} == ARTIFACT_NAMES
        manifest_data = yaml.safe_load((target / "manifest.yaml").read_text())
        params_data = yaml.safe_load((target / "params.yaml").read_text())
        processes_data = json.loads((target / "processes.json").read_text())
        first_event = json.loads((target / "events.jsonl").read_text().splitlines()[0])
        assert manifest_data["ros_domain_id"] == 140
        assert set(complete_provenance()) <= set(params_data["provenance"])
        assert params_data["child_environments"]["bridge"]["ROS_DOMAIN_ID"] == "140"
        assert params_data["child_environments"]["bridge"]["ROS_LOCALHOST_ONLY"] == "1"
        assert params_data["commands"]["bridge"].count("use_sim_time:=false") == 1
        assert params_data["ros_parameters"]["bridge"] == {
            "use_sim_time": "false",
            "vehicle_length": "0.50",
            "vehicle_width": "0.29",
            "vehicle_wheelbase": "0.25",
            "vehicle_lf": "0.125",
            "vehicle_lr": "0.125",
            "laser_x_offset": "0.12",
        }
        assert processes_data == []
        assert first_event["event"] == "case_prepared"
        assert first_event["time_s"] == 100.0

    factory = FakeProcessFactory(before_spawn=assert_prepared)
    runner, _, _, _ = make_runner(tmp_path, process_factory=factory)
    runner_ref.append(runner)
    runner.run()
    assert factory.calls


def test_explicit_empty_parent_environment_does_not_fall_back_to_host(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SECRET_TOKEN", "host-secret-must-not-appear")
    monkeypatch.setenv("PATH", "/host/path-must-not-be-inherited")
    runner, _, _, _ = make_runner(tmp_path, parent_environment={})
    target = runner.prepare()
    params = yaml.safe_load((target / "params.yaml").read_text())
    assert "SECRET_TOKEN" not in str(params)
    assert all(
        "PATH" not in environment
        for environment in params["child_environments"].values()
    )
    runner.cleanup()


def test_execution_and_persisted_environments_drop_unknown_secrets_and_urls(
    tmp_path,
):
    parent = {
        "PATH": "/safe/bin",
        "ROS_DISTRO": "foxy",
        "AMENT_PREFIX_PATH": "/opt/ros/foxy",
        "PYTHONPATH": "/safe/python",
        "LD_LIBRARY_PATH": "/safe/lib",
        "SECRET_TOKEN": "secret-token-value",
        "GITHUB_TOKEN": "github-token-value",
        "UNRELATED_SETTING": "unrelated-value",
        "PIP_INDEX_URL": "https://user:password@example.invalid/simple",
    }
    runner, factory, _, _ = make_runner(
        tmp_path, parent_environment=parent, collision_predicate=lambda: True
    )
    runner.run()

    for call in factory.calls:
        environment = call["env"]
        assert environment["PATH"] == "/safe/bin"
        assert environment["ROS_DISTRO"] == "foxy"
        assert environment["AMENT_PREFIX_PATH"] == "/opt/ros/foxy"
        assert environment["PYTHONPATH"] == "/safe/python"
        assert environment["LD_LIBRARY_PATH"] == "/safe/lib"
        assert not {
            "SECRET_TOKEN",
            "GITHUB_TOKEN",
            "UNRELATED_SETTING",
            "PIP_INDEX_URL",
        } & set(environment)

    params = yaml.safe_load((runner.case_directory / "params.yaml").read_text())
    processes = json.loads((runner.case_directory / "processes.json").read_text())
    persisted = json.dumps({"params": params, "processes": processes})
    for forbidden in (
        "SECRET_TOKEN",
        "GITHUB_TOKEN",
        "secret-token-value",
        "github-token-value",
        "unrelated-value",
        "user:password",
    ):
        assert forbidden not in persisted
    assert params["child_environments"]["bridge"]["ROS_DISTRO"] == "foxy"


def test_provenance_snapshot_precedes_result_tree_creation(tmp_path):
    target = (
        tmp_path
        / "results/vda_rhp/run-001/zero_command/spielberg/seed_007"
    )

    def collect_before_mutation():
        assert not target.exists()
        return complete_provenance()

    runner, _, _, _ = make_runner(
        tmp_path, provenance_collector=collect_before_mutation
    )
    assert runner.prepare() == target


def test_dirty_diff_hash_changes_when_untracked_file_content_changes(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "Test"],
        check=True,
    )
    tracked = repository / "tracked.txt"
    tracked.write_text("tracked\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repository), "add", "tracked.txt"], check=True
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-q", "-m", "baseline"],
        check=True,
    )
    untracked = repository / "algorithm.py"
    untracked.write_text("gain = 1\n", encoding="utf-8")
    first = repository_dirty_sha256(repository)
    untracked.write_text("gain = 2\n", encoding="utf-8")
    second = repository_dirty_sha256(repository)
    assert len(first) == 64
    assert len(second) == 64
    assert first != second


def test_repository_root_discovery_is_independent_of_invocation_subdirectory(tmp_path):
    repository = tmp_path / "repository"
    nested = repository / "deep/nested"
    nested.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    assert discover_repository_root(nested) == repository.resolve()


def test_cpu_governor_collection_supports_linux_policy_layout(tmp_path):
    policy0 = tmp_path / "cpufreq/policy0"
    policy4 = tmp_path / "cpufreq/policy4"
    policy0.mkdir(parents=True)
    policy4.mkdir(parents=True)
    (policy0 / "scaling_governor").write_text("performance\n", encoding="utf-8")
    (policy4 / "scaling_governor").write_text("schedutil\n", encoding="utf-8")
    assert collect_cpu_governor(tmp_path) == (
        "policy0=performance,policy4=schedutil"
    )


def test_cpu_governor_collection_names_legacy_cpu_directories(tmp_path):
    cpu0 = tmp_path / "cpu0/cpufreq"
    cpu2 = tmp_path / "cpu2/cpufreq"
    cpu0.mkdir(parents=True)
    cpu2.mkdir(parents=True)
    (cpu0 / "scaling_governor").write_text("performance\n", encoding="utf-8")
    (cpu2 / "scaling_governor").write_text("powersave\n", encoding="utf-8")
    assert collect_cpu_governor(tmp_path) == (
        "cpu0=performance,cpu2=powersave"
    )


def test_track_provenance_hashes_map_yaml_referenced_image_and_centerline(tmp_path):
    map_yaml = tmp_path / "Spielberg_map.yaml"
    map_image = tmp_path / "Spielberg_map.png"
    centerline = tmp_path / "centerline.csv"
    map_yaml.write_text("image: Spielberg_map.png\nresolution: 0.05\n", encoding="utf-8")
    map_image.write_bytes(b"png-bytes")
    centerline.write_text("x,y\n0,0\n", encoding="utf-8")
    manifest_assets = {
        "map_base": str(tmp_path / "Spielberg_map"),
        "map_yaml": str(map_yaml),
        "map_image": str(map_image),
        "centerline_csv": str(centerline),
    }
    assets, combined = collect_track_assets(manifest_assets)
    assert set(assets) == {"map_yaml", "map_image", "centerline_csv"}
    assert all(len(record["sha256"]) == 64 for record in assets.values())
    assert len(combined) == 64
    map_image.write_bytes(b"changed")
    _, changed = collect_track_assets(manifest_assets)
    assert changed != combined


def test_bound_track_assets_are_immutable_and_reusable_without_yaml_reload(
    tmp_path, monkeypatch
):
    manifest_assets = write_production_track_assets(tmp_path)
    bound = case_runner_module.bind_track_assets(manifest_assets)

    assert isinstance(bound, case_runner_module.BoundTrackAssets)
    with pytest.raises(FrozenInstanceError):
        bound.map_image = bound.map_yaml
    with pytest.raises(FrozenInstanceError):
        bound.map_image.path = bound.map_yaml.path

    def unexpected_reload(path):
        raise AssertionError("bound track assets reloaded map YAML")

    monkeypatch.setattr(case_runner_module, "_load_map_metadata", unexpected_reload)
    records, track_hash = collect_track_assets(bound)

    assert records["map_yaml"]["path"] == manifest_assets["map_yaml"]
    assert records["map_image"]["path"] == manifest_assets["map_image"]
    assert records["centerline_csv"]["path"] == manifest_assets["centerline_csv"]
    assert track_hash == bound.track_sha256


def test_track_asset_binding_rejects_explicit_image_that_differs_from_yaml(
    tmp_path
):
    manifest_assets = write_production_track_assets(tmp_path)
    forged_image = tmp_path / "production_track/forged.png"
    forged_image.write_bytes(b"different-existing-image")
    manifest_assets["map_image"] = str(forged_image.resolve())

    with pytest.raises(ValueError, match="map_image.*YAML image"):
        collect_track_assets(manifest_assets)


def test_track_provenance_and_wrapper_hints_fail_closed_on_mismatch(tmp_path):
    with pytest.raises(ValueError, match="map_yaml.*regular file"):
        collect_track_assets(
            {
                "map_base": str(tmp_path / "missing_map"),
                "map_yaml": str(tmp_path / "missing_map.yaml"),
                "map_image": str(tmp_path / "missing_map.png"),
                "centerline_csv": str(tmp_path / "missing.csv"),
            }
        )
    provenance = complete_provenance()
    validate_provenance_hints(
        provenance, {"VDA_RHP_REPOSITORY_COMMIT": provenance["repository_commit"]}
    )
    with pytest.raises(ValueError, match="hint.*repository_commit"):
        validate_provenance_hints(
            provenance, {"VDA_RHP_REPOSITORY_COMMIT": "0" * 40}
        )


def test_module_origin_and_wrapper_hint_share_canonical_symlink_identity(tmp_path):
    module_file = tmp_path / "real" / "f110_gym" / "__init__.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("", encoding="utf-8")
    symlink = tmp_path / "linked_f110_gym.py"
    symlink.symlink_to(module_file)

    class FakeSpec:
        origin = str(symlink)

    canonical = resolve_module_origin(
        "f110_gym", finder=lambda module_name: FakeSpec()
    )
    assert canonical == str(module_file.resolve())
    provenance = complete_provenance()
    provenance["f1tenth_gym_path"] = canonical
    validate_provenance_hints(
        provenance, {"VDA_RHP_F1TENTH_GYM_PATH": canonical}
    )
    with pytest.raises(ValueError, match="f1tenth_gym_path"):
        validate_provenance_hints(
            provenance, {"VDA_RHP_F1TENTH_GYM_PATH": str(symlink)}
        )


def test_python_package_lock_redacts_credential_bearing_direct_urls():
    sanitized = sanitize_package_lock(
        [
            "safe==1.0",
            "private @ https://user:super-secret@example.invalid/private.git",
            "tokenized @ ssh://deploy-key@example.invalid/repository",
            (
                "queried @ https://example.invalid/repository"
                "?token=query-secret#password=fragment-secret"
            ),
        ]
    )
    assert sanitized[0] == "safe==1.0"
    assert "user" not in sanitized[1]
    assert "super-secret" not in sanitized[1]
    assert "deploy-key" not in sanitized[2]
    assert sanitized[1] == (
        "private @ https://example.invalid/private.git"
    )
    assert sanitized[2] == "tokenized @ ssh://example.invalid/repository"
    assert "query-secret" not in sanitized[3]
    assert "fragment-secret" not in sanitized[3]
    assert sanitized[3].count("<redacted>") == 2


def test_sanitized_package_lock_passes_real_provenance_validation(tmp_path):
    provenance = complete_provenance()
    provenance["python_package_lock"] = sanitize_package_lock(
        [
            (
                "private @ https://user:super-secret@example.invalid/private.git"
                "?token=query-secret#password=fragment-secret"
            )
        ]
    )
    runner, _, _, _ = make_runner(
        tmp_path, provenance_collector=lambda: provenance
    )
    target = runner.prepare()
    persisted = (target / "params.yaml").read_text(encoding="utf-8")
    assert "super-secret" not in persisted
    assert "query-secret" not in persisted
    assert "fragment-secret" not in persisted
    assert "https://example.invalid/private.git" in persisted
    runner.cleanup()


@pytest.mark.parametrize("field", ["python_package_lock", "f1tenth_gym_path", "track_assets"])
def test_provenance_rejects_unsanitized_credential_urls_before_artifacts(
    tmp_path, field
):
    provenance = complete_provenance()
    credential_url = "https://user:super-secret@example.invalid/private"
    if field == "python_package_lock":
        provenance[field] = ["private @ " + credential_url]
    elif field == "track_assets":
        provenance[field] = dict(provenance[field])
        provenance[field]["map_yaml"] = dict(provenance[field]["map_yaml"])
        provenance[field]["map_yaml"]["path"] = credential_url
    else:
        provenance[field] = credential_url
    runner, _, _, _ = make_runner(
        tmp_path, provenance_collector=lambda: provenance
    )

    with pytest.raises(ValueError, match="credential-bearing URL") as error:
        runner.prepare()
    assert "super-secret" not in str(error.value)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(
    "credential_url",
    [
        "https://example.invalid/private?token=super-secret",
        "https://example.invalid/private#password=super-secret",
    ],
)
def test_provenance_rejects_query_and_fragment_credentials_without_echo(
    tmp_path, credential_url
):
    provenance = complete_provenance()
    provenance["python_package_lock"] = ["private @ " + credential_url]
    runner, _, _, _ = make_runner(
        tmp_path, provenance_collector=lambda: provenance
    )
    with pytest.raises(ValueError, match="credential-bearing URL") as error:
        runner.prepare()
    assert "super-secret" not in str(error.value)
    assert not (tmp_path / "results").exists()


def test_provenance_hints_reject_credentials_without_echoing_them():
    with pytest.raises(ValueError, match="credential-bearing URL") as error:
        validate_provenance_hints(
            complete_provenance(),
            {
                "VDA_RHP_F1TENTH_GYM_PATH": (
                    "https://user:super-secret@example.invalid/f110"
                )
            },
        )
    assert "super-secret" not in str(error.value)


@pytest.mark.parametrize(
    "missing_key, missing_value",
    [
        ("repository_commit", "UNAVAILABLE"),
        ("dirty_diff_sha256", "UNAVAILABLE"),
        ("host", ""),
        ("kernel", ""),
        ("python_package_lock", None),
        ("f1tenth_gym_path", "UNAVAILABLE"),
        ("f1tenth_gym_commit", "UNAVAILABLE"),
        ("track_sha256", "UNAVAILABLE"),
        ("track_assets", None),
        ("cpu_governor", "UNAVAILABLE"),
    ],
)
def test_prepare_fails_closed_on_missing_reproducibility_provenance(
    tmp_path, missing_key, missing_value
):
    provenance = complete_provenance()
    provenance[missing_key] = missing_value
    runner, factory, _, _ = make_runner(
        tmp_path, provenance_collector=lambda: provenance
    )
    with pytest.raises(ValueError, match=missing_key):
        runner.prepare()
    assert runner.case_directory is None
    assert factory.calls == []
    assert not (
        tmp_path
        / "results/vda_rhp/run-001/zero_command/spielberg/seed_007"
    ).exists()


def test_collision_predicate_retains_partial_json_until_writer_finishes_line(tmp_path):
    events = tmp_path / "events.jsonl"
    events.touch()
    predicate = EventCollisionPredicate(events)
    payload = json.dumps(
        {
            "event": "experiment_collision_observed",
            "source": "experiment_status_monitor",
            "time_s": 10.0,
        },
        sort_keys=True,
    ) + "\n"
    split = len(payload) // 2
    with events.open("a", encoding="utf-8") as stream:
        stream.write(payload[:split])
        stream.flush()
    assert predicate() is False
    with events.open("a", encoding="utf-8") as stream:
        stream.write(payload[split:])
    assert predicate() is True


def test_monitor_evidence_requires_status_ack_and_latches_collision_or_reset(tmp_path):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)
    assert evidence.status_received() is False
    assert evidence.collision_observed() is False

    append_monitor_event(
        events,
        "experiment_status_sample",
        collision=False,
        collision_count=0,
        reset_count=0,
        sim_step=1,
        sim_time_s=float("nan"),
        wall_elapsed_s=1.0,
        real_time_factor=1.0,
    )
    assert evidence.status_received() is False
    append_monitor_event(
        events,
        "experiment_status_sample",
        collision=False,
        collision_count=0,
        reset_count=0,
        sim_step=1,
        sim_time_s=0.1,
        wall_elapsed_s=0.2,
        real_time_factor=0.5,
    )
    assert evidence.status_received() is True
    assert evidence.collision_observed() is False

    append_monitor_event(
        events,
        "experiment_status_sample",
        collision=False,
        collision_count=0,
        reset_count=1,
        sim_step=2,
        sim_time_s=0.2,
        wall_elapsed_s=0.4,
        real_time_factor=0.5,
    )
    assert evidence.collision_observed() is True


def test_monitor_evidence_ignores_legacy_graph_booleans_and_naked_acceptance(
    tmp_path,
):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)

    append_monitor_event(
        events,
        "experiment_graph_sample",
        scan_publisher=True,
        odom_publisher=True,
        status_publisher=True,
        planner_output_publisher=True,
        forbidden_drive_publisher=False,
        controller_nodes_found=True,
        controller_subscription_safe=True,
    )
    append_monitor_event(
        events,
        "experiment_graph_snapshot",
        schema_version=1,
        accepted=True,
        availability={
            "scan_publisher": True,
            "odom_publisher": True,
            "status_publisher": True,
            "planner_output_publisher": True,
            "forbidden_drive_publisher": False,
        },
    )

    assert evidence.controller_ready() is False
    assert evidence.graph_safe() is False


def test_monitor_evidence_parses_a_complete_typed_graph_snapshot(tmp_path):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)

    append_safe_graph_snapshot(events)

    assert evidence.controller_ready() is False
    append_planner_command_sample(events)
    assert evidence.controller_ready() is True
    assert evidence.graph_safe() is True


@pytest.mark.parametrize(
    "payload",
    [
        {"finite": True},
        {
            "finite": True,
            "status_generation": 0,
            "graph_generation": 1,
        },
        {
            "finite": True,
            "status_generation": 1,
            "graph_generation": 0,
        },
        {
            "finite": False,
            "status_generation": 1,
            "graph_generation": 1,
        },
    ],
)
def test_controller_readiness_rejects_unbound_or_nonfinite_command_event(
    tmp_path, payload
):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)
    append_safe_graph_snapshot(events)
    append_monitor_event(events, "planner_command_sample", **payload)

    assert evidence.controller_ready() is False


def test_recorder_readiness_requires_every_manifest_topic_subscription(tmp_path):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(
        events,
        trusted_non_control_roles={
            "/f1tenth_gym_bridge": "simulator",
            "/vda_rhp_experiment_status_monitor": "evaluator",
            "/_ros2cli_rosbag2": "infrastructure",
        },
        required_topics=("/scan", "/missing_required_topic"),
    )
    append_safe_graph_snapshot(events)

    assert evidence.recorder_ready() is False


def test_monitor_evidence_compares_trusted_identities_to_protected_contract(
    tmp_path,
):
    events = tmp_path / "events.jsonl"
    events.touch()
    expected_controls = {"/vda_rhp_zero_command": "controller"}
    protected_trusted = {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_experiment_status_monitor": "evaluator",
        "/_ros2cli_rosbag2": "infrastructure",
    }
    evidence = MonitorEvidence(
        events,
        expected_control_roles=expected_controls,
        trusted_non_control_roles=protected_trusted,
    )
    valid = production_graph_verdict(relay_enabled=False)
    roles = {node.node_name: node.role for node in valid.inspected_nodes}
    node_infos = {
        node.node_name: {
            "subscriptions": node.subscriptions,
            "publishers": node.publishers,
        }
        for node in valid.inspected_nodes
    }
    roles["/evil"] = "infrastructure"
    node_infos["/evil"] = node_infos.pop(
        "/vda_rhp_experiment_status_monitor"
    )
    del roles["/vda_rhp_experiment_status_monitor"]
    forged_trusted = dict(protected_trusted)
    del forged_trusted["/vda_rhp_experiment_status_monitor"]
    forged_trusted["/evil"] = "infrastructure"
    forged = validate_controller_graph(
        roles,
        node_infos,
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles=expected_controls,
        trusted_non_control_roles=forged_trusted,
    )
    assert forged.accepted is True

    append_safe_graph_snapshot(events, graph_verdict=forged.to_dict())

    assert evidence.graph_safe() is False


@pytest.mark.parametrize(
    "envelope_change",
    [
        {"source": "controller"},
        {"time_s": float("nan")},
    ],
)
def test_monitor_evidence_rejects_invalid_graph_snapshot_envelope(
    tmp_path, envelope_change
):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)
    append_safe_graph_snapshot(events)
    assert evidence.graph_safe() is True
    payload = {
        "event": "experiment_graph_snapshot",
        "source": "experiment_status_monitor",
        "time_s": 1.0,
        "schema_version": 1,
        "availability": {
            "scan_publisher": True,
            "odom_publisher": True,
            "status_publisher": True,
            "planner_output_publisher": True,
            "forbidden_drive_publisher": False,
        },
        "graph_verdict": safe_graph_verdict_payload(),
    }
    payload.update(envelope_change)
    _append_framed_event(events, payload)

    assert evidence.graph_safe() is False


def test_post_relay_graph_requires_a_fresh_snapshot_and_revalidates_it_as_one_relay(
    tmp_path,
):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)
    append_safe_graph_snapshot(events)
    baseline = evidence.graph_snapshot_generation()
    assert evidence.post_relay_graph_safe(baseline) is False

    append_post_relay_graph_snapshot(events)

    assert evidence.post_relay_graph_safe(baseline) is True
    assert evidence.graph_safe() is False


@pytest.mark.parametrize("relay_enabled", [False, True])
def test_runtime_graph_guard_latches_an_unsafe_transition_before_recovery(
    tmp_path, relay_enabled
):
    events = tmp_path / "events.jsonl"
    events.touch()
    expected_controls = {"/vda_rhp_zero_command": "controller"}
    if relay_enabled:
        expected_controls["/vda_rhp_private_drive_relay"] = "relay"
    evidence = MonitorEvidence(
        events,
        expected_control_roles=expected_controls,
        trusted_non_control_roles={
            "/f1tenth_gym_bridge": "simulator",
            "/vda_rhp_experiment_status_monitor": "evaluator",
            "/_ros2cli_rosbag2": "infrastructure",
        },
    )
    append_snapshot = (
        append_post_relay_graph_snapshot
        if relay_enabled
        else append_safe_graph_snapshot
    )
    append_snapshot(events)
    baseline = evidence.graph_snapshot_generation()
    assert evidence.runtime_graph_safe(baseline) is True
    unsafe_availability = {
        "scan_publisher": True,
        "odom_publisher": True,
        "status_publisher": True,
        "planner_output_publisher": True,
        "forbidden_drive_publisher": True,
    }

    append_snapshot(events, availability=unsafe_availability)
    append_snapshot(events)

    assert evidence.runtime_graph_safe(baseline) is False


@pytest.mark.parametrize(
    "malformed_snapshot",
    [
        {"schema_version": True},
        {
            "schema_version": 1,
            "availability": {
                "scan_publisher": True,
                "odom_publisher": True,
                "status_publisher": True,
                "planner_output_publisher": True,
            },
            "graph_verdict": safe_graph_verdict_payload(),
        },
        {
            "schema_version": 1,
            "availability": {
                "scan_publisher": True,
                "odom_publisher": True,
                "status_publisher": True,
                "planner_output_publisher": True,
                "forbidden_drive_publisher": False,
            },
            "graph_verdict": {"accepted": True},
        },
    ],
)
def test_malformed_new_graph_snapshot_immediately_invalidates_safe_evidence(
    tmp_path, malformed_snapshot
):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)
    append_safe_graph_snapshot(events)
    assert evidence.graph_safe() is True

    append_monitor_event(
        events,
        "experiment_graph_snapshot",
        **malformed_snapshot
    )

    assert evidence.controller_ready() is False
    assert evidence.graph_safe() is False


def test_invalid_graph_snapshot_clears_sticky_command_ack_before_recovery(
    tmp_path,
):
    events = tmp_path / "events.jsonl"
    events.touch()
    evidence = MonitorEvidence(events)
    append_safe_graph_snapshot(events)
    append_planner_command_sample(events)
    assert evidence.controller_ready() is True

    append_monitor_event(
        events,
        "experiment_graph_snapshot",
        schema_version=True,
    )
    assert evidence.controller_ready() is False

    append_safe_graph_snapshot(events)
    assert evidence.controller_ready() is False
    append_monitor_event(
        events,
        "planner_command_sample",
        finite=True,
        status_generation=2,
        graph_generation=3,
    )
    assert evidence.controller_ready() is True


def test_status_transition_filter_suppresses_repeated_100hz_samples():
    transitions = StatusTransitionFilter()
    first = transitions.observe(False, 0, 0, 1, 0.01, 0.02, 0.5)
    assert first is not None
    assert first["first_valid_ack"] is True
    for step in range(2, 102):
        assert transitions.observe(
            False, 0, 0, step, step * 0.01, step * 0.02, 0.5
        ) is None
    counter_change = transitions.observe(False, 1, 0, 102, 1.02, 2.04, 0.5)
    assert counter_change is not None
    assert counter_change["collision_count"] == 1
    unsafe_change = transitions.observe(True, 1, 0, 103, 1.03, 2.06, 0.5)
    assert unsafe_change is not None
    assert unsafe_change["collision"] is True


@pytest.mark.parametrize(
    "sim_time_s, wall_elapsed_s, real_time_factor",
    [
        (float("nan"), 1.0, 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, 1.0, float("nan")),
        (-1.0, 1.0, 1.0),
    ],
)
def test_status_ack_rejects_nonfinite_or_negative_timing(
    sim_time_s, wall_elapsed_s, real_time_factor
):
    with pytest.raises(ValueError, match="status timing"):
        StatusTransitionFilter().observe(
            False,
            0,
            0,
            1,
            sim_time_s,
            wall_elapsed_s,
            real_time_factor,
        )


def test_graph_transition_filter_preserves_complete_json_and_writes_only_changes():
    transitions = GraphTransitionFilter()
    sample = {
        "schema_version": 1,
        "availability": {
            "scan_publisher": True,
            "odom_publisher": True,
            "status_publisher": True,
            "planner_output_publisher": True,
            "forbidden_drive_publisher": False,
        },
        "graph_verdict": {
            "accepted": False,
            "violations": ["controller /planner has forbidden /map input"],
            "inspected_nodes": [
                {
                    "node_name": "/planner",
                    "role": "controller",
                    "subscriptions": ["/map", "/scan"],
                    "publishers": ["/drive_vda_shadow"],
                }
            ],
            "inspected_edges": [],
            "required_role_counts": {"controller": 1, "relay": 0},
            "expected_control_roles": {"/planner": "controller"},
            "trusted_non_control_roles": {},
            "observation_errors": [],
        },
    }
    assert transitions.observe(sample) == sample
    assert transitions.observe(dict(sample)) is None
    changed = json.loads(json.dumps(sample))
    changed["graph_verdict"]["accepted"] = True
    changed["graph_verdict"]["violations"] = []
    assert transitions.observe(changed) == changed


def run_fake_monitor(
    monkeypatch,
    events,
    duplicate_node=False,
    query_error=False,
    rogue_node=False,
    relay_after_first=False,
    unexpected_relay_after_first=False,
    relay_node="vda_rhp_private_drive_relay",
    controller_node="vda_rhp_zero_command",
):
    relay_visible = {"value": False}
    monitor_manifest = (
        manifest_with_relay(duration_s=0.1)
        if relay_after_first
        else valid_manifest(duration_s=0.1)
    )
    (events.parent / "manifest.yaml").write_text(
        yaml.safe_dump(monitor_manifest.to_dict(), sort_keys=False),
        encoding="utf-8",
    )

    class Endpoint:
        def __init__(self, node_name, node_namespace="/"):
            self.node_name = node_name
            self.node_namespace = node_namespace

    class FakeNode:
        def __init__(self, name):
            self.name = name
            self.graph_callback = None

        def create_subscription(self, *args):
            return args

        def create_timer(self, period, callback):
            assert period == 0.1
            self.graph_callback = callback
            return callback

        def get_node_names_and_namespaces(self):
            nodes = [
                ("f1tenth_gym_bridge", "/"),
                (controller_node, "/"),
                ("_ros2cli_rosbag2", "/"),
                ("vda_rhp_experiment_status_monitor", "/"),
            ]
            if duplicate_node:
                nodes.append((controller_node, "/"))
            if rogue_node:
                nodes.append(("rogue", "/"))
            if relay_visible["value"]:
                nodes.append((relay_node, "/"))
            return nodes

        def get_publishers_info_by_topic(self, topic):
            return {
                "/scan": [Endpoint("bridge")],
                "/odom": [Endpoint("bridge")],
                "/f1tenth_gym/experiment_status": [Endpoint("bridge")],
                "/drive_vda_shadow": [Endpoint(controller_node)],
                "/drive_sim": (
                    [Endpoint(relay_node)]
                    if relay_visible["value"]
                    else []
                ),
                "/drive": [],
            }.get(topic, [])

        def get_subscriber_names_and_types_by_node(self, name, namespace):
            assert namespace == "/"
            if query_error and name == controller_node:
                raise RuntimeError("planner disappeared")
            if name == controller_node:
                return [
                    ("/scan", ["sensor_msgs/msg/LaserScan"]),
                    ("/odom", ["nav_msgs/msg/Odometry"]),
                    (
                        "/parameter_events",
                        ["rcl_interfaces/msg/ParameterEvent"],
                    ),
                ]
            return {
                "f1tenth_gym_bridge": [
                    (
                        "/drive_sim",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    )
                ],
                "_ros2cli_rosbag2": [
                    ("/scan", ["sensor_msgs/msg/LaserScan"]),
                    ("/odom", ["nav_msgs/msg/Odometry"]),
                    (
                        "/f1tenth_gym/experiment_status",
                        ["vda_rhp_msgs/msg/ExperimentStatus"],
                    ),
                    (
                        "/vda_benchmark/ground_truth/odom",
                        ["nav_msgs/msg/Odometry"],
                    ),
                    (
                        "/drive_vda_shadow",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    ),
                ],
                "vda_rhp_experiment_status_monitor": [
                    (
                        "/f1tenth_gym/experiment_status",
                        ["vda_rhp_msgs/msg/ExperimentStatus"],
                    )
                ],
                "rogue": [],
                relay_node: [
                    (
                        "/drive_vda_shadow",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    )
                ],
            }[name]

        def get_publisher_names_and_types_by_node(self, name, namespace):
            assert namespace == "/"
            if name == controller_node:
                return [
                    (
                        "/drive_vda_shadow",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    ),
                    ("/rosout", ["rcl_interfaces/msg/Log"]),
                ]
            return {
                "f1tenth_gym_bridge": [
                    ("/scan", ["sensor_msgs/msg/LaserScan"]),
                    ("/odom", ["nav_msgs/msg/Odometry"]),
                    (
                        "/f1tenth_gym/experiment_status",
                        ["vda_rhp_msgs/msg/ExperimentStatus"],
                    ),
                ],
                "_ros2cli_rosbag2": [
                    ("/rosout", ["rcl_interfaces/msg/Log"])
                ],
                "vda_rhp_experiment_status_monitor": [
                    ("/rosout", ["rcl_interfaces/msg/Log"])
                ],
                "rogue": [("/rosout", ["rcl_interfaces/msg/Log"])],
                relay_node: [
                    (
                        "/drive_sim",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    )
                ],
            }[name]

        def destroy_node(self):
            return None

    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda args: None

    def spin(node):
        node.graph_callback()
        if relay_after_first or unexpected_relay_after_first:
            relay_visible["value"] = True
        node.graph_callback()

    rclpy.spin = spin
    rclpy.shutdown = lambda: None
    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = FakeNode
    messages = types.ModuleType("vda_rhp_msgs.msg")
    messages.ExperimentStatus = type("ExperimentStatus", (), {})
    package = types.ModuleType("vda_rhp_msgs")
    package.msg = messages
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", rclpy_node)
    monkeypatch.setitem(sys.modules, "vda_rhp_msgs", package)
    monkeypatch.setitem(sys.modules, "vda_rhp_msgs.msg", messages)

    assert _monitor_main(
        [
            "--monitor",
            "--events-path",
            str(events),
            "--ros-args",
            "-p",
            "use_sim_time:=false",
        ]
    ) == 0
    return [json.loads(line) for line in events.read_text().splitlines()]


def test_monitor_emits_one_deterministic_complete_graph_snapshot(monkeypatch, tmp_path):
    events = tmp_path / "events.jsonl"
    events.touch()

    emitted = run_fake_monitor(monkeypatch, events)

    snapshots = [
        event for event in emitted
        if event["event"] == "experiment_graph_snapshot"
    ]
    assert len(snapshots) == 1
    snapshot = snapshots[0]
    assert snapshot["schema_version"] == 1
    assert snapshot["availability"] == {
        "scan_publisher": True,
        "odom_publisher": True,
        "status_publisher": True,
        "planner_output_publisher": True,
        "forbidden_drive_publisher": False,
    }
    assert snapshot["graph_verdict"]["accepted"] is True
    assert snapshot["graph_verdict"]["required_role_counts"] == {
        "controller": 1,
        "relay": 0,
    }
    assert snapshot["graph_verdict"]["observation_errors"] == []
    assert snapshot["graph_verdict"]["trusted_non_control_roles"] == {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_experiment_status_monitor": "evaluator",
        "/_ros2cli_rosbag2": "infrastructure",
    }
    inspected_nodes = {
        node["node_name"]: node
        for node in snapshot["graph_verdict"]["inspected_nodes"]
    }
    assert {
        name: node["role"] for name, node in inspected_nodes.items()
    } == {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_zero_command": "controller",
        "/_ros2cli_rosbag2": "infrastructure",
        "/vda_rhp_experiment_status_monitor": "evaluator",
    }
    assert inspected_nodes["/vda_rhp_zero_command"] == {
        "node_name": "/vda_rhp_zero_command",
        "role": "controller",
        "subscriptions": ["/odom", "/parameter_events", "/scan"],
        "publishers": ["/drive_vda_shadow", "/rosout"],
    }
    guards = [
        event for event in emitted if event["event"] == "relay_guard_evidence"
    ]
    assert len(guards) == 2
    assert all(event["graph_safe"] is True for event in guards)


@pytest.mark.parametrize(
    "duplicate_node,query_error,rogue_node,error_fragment",
    [
        (True, False, False, "duplicate fully qualified graph node"),
        (False, True, False, "planner disappeared"),
        (False, False, True, "untrusted graph node /rogue"),
    ],
)
def test_monitor_graph_observation_failures_are_emitted_as_unsafe_snapshots(
    monkeypatch,
    tmp_path,
    duplicate_node,
    query_error,
    rogue_node,
    error_fragment,
):
    events = tmp_path / "events.jsonl"
    events.touch()

    emitted = run_fake_monitor(
        monkeypatch,
        events,
        duplicate_node=duplicate_node,
        query_error=query_error,
        rogue_node=rogue_node,
    )

    snapshot = next(
        event for event in emitted
        if event["event"] == "experiment_graph_snapshot"
    )
    verdict = snapshot["graph_verdict"]
    assert verdict["accepted"] is False
    assert any(error_fragment in item for item in verdict["observation_errors"])
    assert all(
        event["graph_safe"] is False
        for event in emitted
        if event["event"] == "relay_guard_evidence"
    )


def test_monitor_emits_a_fresh_complete_transition_when_relay_appears(
    monkeypatch, tmp_path
):
    events = tmp_path / "events.jsonl"
    events.touch()

    emitted = run_fake_monitor(
        monkeypatch, events, relay_after_first=True
    )

    snapshots = [
        event for event in emitted
        if event["event"] == "experiment_graph_snapshot"
    ]
    assert len(snapshots) == 2
    assert snapshots[0]["graph_verdict"]["accepted"] is True
    post_relay = snapshots[1]["graph_verdict"]
    assert post_relay["accepted"] is True
    assert post_relay["expected_control_roles"] == {
        "/vda_rhp_private_drive_relay": "relay",
        "/vda_rhp_zero_command": "controller",
    }
    relay = next(
        node for node in post_relay["inspected_nodes"]
        if node["role"] == "relay"
    )
    assert relay["subscriptions"] == ["/drive_vda_shadow"]
    assert relay["publishers"] == ["/drive_sim"]


def test_monitor_rejects_a_wrong_fqn_relay_when_bridge_publisher_appears(
    monkeypatch, tmp_path
):
    events = tmp_path / "events.jsonl"
    events.touch()

    emitted = run_fake_monitor(
        monkeypatch,
        events,
        relay_after_first=True,
        relay_node="substitute_relay",
    )

    snapshots = [
        event for event in emitted
        if event["event"] == "experiment_graph_snapshot"
    ]
    assert len(snapshots) == 2
    post_relay = snapshots[1]["graph_verdict"]
    assert post_relay["required_role_counts"] == {
        "controller": 1,
        "relay": 1,
    }
    assert post_relay["expected_control_roles"] == {
        "/vda_rhp_private_drive_relay": "relay",
        "/vda_rhp_zero_command": "controller",
    }
    assert post_relay["accepted"] is False
    failures = post_relay["violations"] + post_relay["observation_errors"]
    assert any(
        "substitute_relay" in failure and "relay" in failure
        for failure in failures
    )


def test_monitor_rejects_bridge_publisher_when_relay_is_disabled(
    monkeypatch, tmp_path
):
    events = tmp_path / "events.jsonl"
    events.touch()

    emitted = run_fake_monitor(
        monkeypatch,
        events,
        unexpected_relay_after_first=True,
    )

    snapshots = [
        event for event in emitted
        if event["event"] == "experiment_graph_snapshot"
    ]
    assert len(snapshots) == 2
    unexpected_relay = snapshots[1]["graph_verdict"]
    assert unexpected_relay["required_role_counts"] == {
        "controller": 1,
        "relay": 0,
    }
    assert unexpected_relay["expected_control_roles"] == {
        "/vda_rhp_zero_command": "controller",
    }
    assert unexpected_relay["accepted"] is False
    failures = (
        unexpected_relay["violations"]
        + unexpected_relay["observation_errors"]
    )
    assert any(
        "/vda_rhp_private_drive_relay" in failure
        and "relay" in failure
        for failure in failures
    )


def test_monitor_rejects_a_substitute_controller_publishing_the_right_topic(
    monkeypatch, tmp_path
):
    events = tmp_path / "events.jsonl"
    events.touch()

    emitted = run_fake_monitor(
        monkeypatch,
        events,
        controller_node="substitute_controller",
    )

    verdict = next(
        event["graph_verdict"] for event in emitted
        if event["event"] == "experiment_graph_snapshot"
    )
    assert verdict["accepted"] is False
    failures = verdict["violations"] + verdict["observation_errors"]
    assert any(
        "substitute_controller" in failure and "controller" in failure
        for failure in failures
    )


def test_production_startup_probe_uses_role_evidence_and_bag_readiness(tmp_path):
    events = tmp_path / "events.jsonl"
    events.touch()
    bag = tmp_path / "bag/recording"
    bag.mkdir(parents=True)
    evidence = MonitorEvidence(events)
    probe = ProductionStartupProbe(evidence)
    simulator = valid_manifest().processes[0]
    controller = valid_manifest().processes[1]
    monitor = auxiliary_spec("monitor", "evaluator")
    recorder = auxiliary_spec("recorder")
    relay = auxiliary_spec("relay", "relay")

    assert probe(simulator, tmp_path) is False
    assert probe(controller, tmp_path) is False
    assert probe(monitor, tmp_path) is False
    assert probe(recorder, tmp_path) is False
    assert probe(relay, tmp_path) is False

    append_monitor_event(
        events,
        "experiment_status_sample",
        collision=False,
        collision_count=0,
        reset_count=0,
        sim_step=1,
        sim_time_s=0.1,
        wall_elapsed_s=0.2,
        real_time_factor=0.5,
    )
    append_safe_graph_snapshot(events)
    (bag / "recording_0.db3").touch()
    append_monitor_event(events, "relay_ready")

    assert probe(simulator, tmp_path) is True
    assert probe(controller, tmp_path) is False
    assert probe(monitor, tmp_path) is True
    assert probe(recorder, tmp_path) is True
    assert probe(relay, tmp_path) is True
    append_planner_command_sample(events)
    assert probe(controller, tmp_path) is True
    assert evidence.relay_guard_ready() is True
    assert evidence.graph_safe() is True


def test_production_runtime_latches_transient_unsafe_graph_transition(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.3)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        return process

    clock = FakeClock()
    injected = {"value": False}

    def sleep_and_inject(duration):
        clock.sleep(duration)
        events = target / "events.jsonl"
        if injected["value"] or not events.is_file():
            return
        parsed = [json.loads(line) for line in events.read_text().splitlines()]
        if not any(event.get("event") == "case_running" for event in parsed):
            return
        injected["value"] = True
        append_safe_graph_snapshot(
            events,
            availability={
                "scan_publisher": True,
                "odom_publisher": True,
                "status_publisher": True,
                "planner_output_publisher": True,
                "forbidden_drive_publisher": True,
            },
        )
        append_safe_graph_snapshot(events)

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=sleep_and_inject,
        provenance_collector=complete_provenance,
        parent_environment={},
    )

    with pytest.raises(RuntimeError, match="runtime controller graph"):
        runner.run()

    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    assert any(event["event"] == "runtime_graph_rejected" for event in events)
    assert not any(event["event"] == "duration_reached" for event in events)


def test_production_runtime_checks_graph_after_duration_cutoff_marker(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.1)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        return process

    clock = FakeClock()

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=clock.sleep,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    append_event = runner._append_event
    injected = {"value": False}

    def append_with_final_interleave(event, **details):
        if event == "duration_reached" and not injected["value"]:
            injected["value"] = True
            append_safe_graph_snapshot(
                target / "events.jsonl",
                availability={
                    "scan_publisher": True,
                    "odom_publisher": True,
                    "status_publisher": True,
                    "planner_output_publisher": True,
                    "forbidden_drive_publisher": True,
                },
            )
            append_safe_graph_snapshot(target / "events.jsonl")
        append_event(event, **details)

    runner._append_event = append_with_final_interleave

    with pytest.raises(RuntimeError, match="runtime controller graph"):
        runner.run()

    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    assert injected["value"] is True
    assert any(event["event"] == "duration_reached" for event in events)
    assert any(event["event"] == "runtime_graph_rejected" for event in events)
    assert not any(event["event"] == "case_finished" for event in events)


def test_spawn_uses_argv_new_sessions_and_registers_owned_process_groups(tmp_path):
    runner, factory, _, _ = make_runner(tmp_path)
    result = runner.run()
    assert isinstance(result, CaseResult)
    assert result.status == "completed"
    assert [call["name"] for call in factory.calls] == [
        "bridge",
        "controller",
        "monitor",
        "recorder",
    ]
    for call in factory.calls:
        assert isinstance(call["argv"], list)
        assert call["start_new_session"] is True
        assert "shell" not in call
        assert call["env"]["ROS_DOMAIN_ID"] == "140"
        assert call["env"]["ROS_LOCALHOST_ONLY"] == "1"
        expected_sim_time_count = 1 if call["argv"][1] == "run" else 0
        assert call["argv"].count("use_sim_time:=false") == expected_sim_time_count
    assert factory.calls[0]["argv"][2:] == [
        "f1tenth_gym_ros_bridge",
        "f1tenth_gym_bridge",
        "--ros-args",
    ] + VEHICLE_ROS_ARGUMENTS + [
        "-p",
        "use_sim_time:=false",
    ]
    assert factory.calls[0]["env"]["PROCESS_TAG"] == "bridge"

    registry = json.loads((runner.case_directory / "processes.json").read_text())
    assert [item["name"] for item in registry] == [
        "bridge",
        "controller",
        "monitor",
        "recorder",
    ]
    for item, process in zip(registry, factory.processes):
        assert item["pid"] == process.pid
        assert item["pgid"] == process.pid
        assert item["owned_process_group"] is True
        assert item["state_history"][0]["state"] == "running"
        assert item["environment"]["ROS_DOMAIN_ID"] == "140"
        assert item["isolation"] == {
            "ros_domain_id": 140,
            "ros_localhost_only": True,
            "new_session": True,
        }


def test_default_runner_wires_monitor_pid_to_real_collision_event_predicate(tmp_path):
    target = (
        tmp_path
        / "results/vda_rhp/run-001/zero_command/spielberg/seed_007"
    )
    fake_factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = fake_factory(argv, **kwargs)
        if kwargs["name"] == "monitor":
            append_monitor_event(
                target / "events.jsonl",
                "experiment_status_sample",
                collision=False,
                collision_count=0,
                reset_count=0,
                sim_step=1,
                sim_time_s=0.1,
                wall_elapsed_s=0.2,
                real_time_factor=0.5,
            )
            append_safe_graph_snapshot(target / "events.jsonl")
            append_planner_command_sample(target / "events.jsonl")
        if kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        return process

    clock = FakeClock()
    signals = []
    collision_written = []

    def sleep_and_observe(duration):
        clock.sleep(duration)
        if not collision_written:
            collision_written.append(True)
            append_external_collision_event(target / "events.jsonl", clock.now())

    def record_signal(pgid, sig):
        signals.append((pgid, sig))
        if sig == signal.SIGKILL:
            mark_fake_process_killed(fake_factory, pgid, sig)

    runner = build_production_runner(
        manifest=production_manifest(tmp_path, duration_s=10.0),
        results_root=tmp_path / "results/vda_rhp",
        repository_root=ROOT,
        process_factory=process_factory,
        signal_process_group=record_signal,
        clock=clock.now,
        sleeper=sleep_and_observe,
        provenance_collector=complete_provenance,
        sample_period_s=0.1,
        parent_environment={},
    )
    result = runner.run()
    assert result.status == "collision"
    names = [call["name"] for call in fake_factory.calls]
    assert "monitor" in names
    monitor_call = next(call for call in fake_factory.calls if call["name"] == "monitor")
    assert "--monitor" in monitor_call["argv"]
    assert str(target / "events.jsonl") in monitor_call["argv"]
    registry = json.loads((target / "processes.json").read_text())
    assert next(item for item in registry if item["name"] == "monitor")["pid"] > 0


def test_production_runner_rejects_missing_resolved_safety_parameters(tmp_path):
    with pytest.raises(ValueError, match="production.*parameter"):
        build_production_runner(
            manifest=valid_manifest(),
            results_root=tmp_path,
            repository_root=ROOT,
            process_factory=FakeProcessFactory(),
            provenance_collector=complete_provenance,
        )


@pytest.mark.parametrize("mutation", ["missing", "extra", "reordered"])
def test_production_topics_must_match_the_ordered_method_profile(tmp_path, mutation):
    raw = production_manifest(tmp_path).to_dict()
    if mutation == "missing":
        raw["topics"].remove("/vda_benchmark/ground_truth/odom")
    elif mutation == "extra":
        raw["topics"].append("/map")
    else:
        raw["topics"][0], raw["topics"][1] = raw["topics"][1], raw["topics"][0]

    with pytest.raises(ValueError, match="production.*topic profile"):
        build_production_runner(
            CaseManifest.from_dict(raw),
            tmp_path / "results",
            ROOT,
        )


def test_production_rejects_an_unknown_method_topic_profile(tmp_path):
    forged = replace(production_manifest(tmp_path), method="not_registered")
    with pytest.raises(ValueError, match="method profile"):
        build_production_runner(forged, tmp_path / "results", ROOT)


def test_production_ground_truth_parameter_must_match_method_profile(tmp_path):
    raw = production_manifest(tmp_path).to_dict()
    raw["ground_truth_odom_topic"] = "/other/ground_truth"
    bridge = next(item for item in raw["processes"] if item["role"] == "simulator")
    bridge["argv"] = [
        token.replace(
            "ground_truth_odom_topic:=/vda_benchmark/ground_truth/odom",
            "ground_truth_odom_topic:=/other/ground_truth",
        )
        for token in bridge["argv"]
    ]

    with pytest.raises(ValueError, match="ground_truth.*method topic profile"):
        build_production_runner(
            CaseManifest.from_dict(raw),
            tmp_path / "results",
            ROOT,
        )


def test_production_resolves_each_canonical_runtime_config_only_once(
    tmp_path, monkeypatch
):
    calls = {}

    def resolve_once(name):
        calls[name] = calls.get(name, 0) + 1
        if calls[name] > 1:
            raise RuntimeError("runtime config was resolved twice: {}".format(name))
        return PACKAGE_ROOT / "config" / name

    monkeypatch.setattr(case_runner_module, "resolve_config_path", resolve_once)

    build_production_runner(
        production_manifest(tmp_path),
        tmp_path / "results",
        ROOT,
    )

    assert calls == {
        "bag_topics.yaml": 1,
        "gates.yaml": 1,
        "rosbag_qos.yaml": 1,
    }


@pytest.mark.parametrize(
    "forged_name", ["bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"]
)
def test_production_rejects_external_runtime_config_resolver_override(
    tmp_path, forged_name
):
    forged = tmp_path / "forged/config"
    forged.mkdir(parents=True)
    (forged / "bag_topics.yaml").write_text(
        "version: 1\nmethods:\n  zero_command:\n    /map: std_msgs/msg/String\n",
        encoding="utf-8",
    )
    (forged / "rosbag_qos.yaml").write_text(
        "/map:\n  reliability: best_effort\n",
        encoding="utf-8",
    )
    (forged / "gates.yaml").write_text(
        "version: 1\nfoundation:\n  metrics: {}\n",
        encoding="utf-8",
    )

    def forged_resolver(name):
        if name == forged_name:
            return (forged / name).resolve()
        return PACKAGE_ROOT / "config" / name

    with pytest.raises(
        ValueError, match="config_path_resolver.*cannot be overridden"
    ):
        build_production_runner(
            production_manifest(tmp_path),
            tmp_path / "results",
            ROOT,
            config_path_resolver=forged_resolver,
        )


def test_production_rejects_bound_track_assets_override(tmp_path):
    manifest = production_manifest(tmp_path)
    forged = case_runner_module.bind_track_assets(manifest.extra)

    with pytest.raises(
        ValueError, match="bound_track_assets.*cannot be overridden"
    ):
        build_production_runner(
            manifest,
            tmp_path / "results",
            ROOT,
            bound_track_assets=forged,
        )


def test_production_rejects_bound_vehicle_contract_override(tmp_path):
    manifest = production_manifest(tmp_path)
    forged = case_runner_module.bind_vehicle_contract(manifest.extra)

    with pytest.raises(
        ValueError, match="bound_vehicle_contract.*cannot be overridden"
    ):
        build_production_runner(
            manifest,
            tmp_path / "results",
            ROOT,
            bound_vehicle_contract=forged,
        )


def test_production_keeps_one_bound_vehicle_object_and_records_it(tmp_path):
    manifest = production_manifest(tmp_path)
    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        provenance_collector=complete_provenance,
    )

    bound = runner._bound_vehicle_contract
    assert bound.path == Path(manifest.extra["vehicle_contract_path"])
    assert bound.sha256 == manifest.extra["vehicle_contract_sha256"]
    runner.prepare()
    params = yaml.safe_load((runner.case_directory / "params.yaml").read_text())
    assert params["evidence_config"]["vehicle_contract"] == (
        bound.evidence_record()
    )
    assert params["evidence_config"]["planner_surface"] == "not_applicable"
    runner.cleanup()


@pytest.mark.parametrize("phase", ("before_prepare", "before_first_spawn"))
def test_vehicle_contract_mutation_fails_before_any_process(tmp_path, phase):
    manifest = production_manifest(tmp_path)
    factory = FakeProcessFactory()
    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=factory,
        provenance_collector=complete_provenance,
    )
    if phase == "before_first_spawn":
        runner.prepare()
    with runner._bound_vehicle_contract.path.open("ab") as stream:
        stream.write(b"\n# mutation after binding\n")

    with pytest.raises(ValueError, match="vehicle contract.*changed"):
        if phase == "before_prepare":
            runner.prepare()
        else:
            runner._spawn(runner._base_process_specs[0])

    assert factory.calls == []
    if runner.case_directory is not None:
        runner.cleanup()


def test_production_parses_the_method_topic_profile_only_once(tmp_path, monkeypatch):
    real_loader = case_runner_module.load_method_topic_profile
    calls = []

    def count_profile_load(*args, **kwargs):
        calls.append((args, kwargs))
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(case_runner_module, "load_method_topic_profile", count_profile_load)

    build_production_runner(production_manifest(tmp_path), tmp_path / "results", ROOT)

    assert len(calls) == 1


def test_production_binds_profile_bytes_to_the_recorded_config_digest(
    tmp_path, monkeypatch
):
    config_root = tmp_path / "installed/config"
    config_root.mkdir(parents=True)
    for name in ("bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"):
        source = PACKAGE_ROOT / "config" / name
        (config_root / name).write_bytes(source.read_bytes())

    monkeypatch.setattr(
        case_runner_module,
        "resolve_config_path",
        lambda name: (config_root / name).resolve(),
    )
    real_loader = case_runner_module.load_method_topic_profile

    def mutate_after_load(*args, **kwargs):
        profile = real_loader(*args, **kwargs)
        path = Path(kwargs["config_path"])
        path.write_bytes(path.read_bytes() + b"\n# changed after parse\n")
        return profile

    monkeypatch.setattr(
        case_runner_module, "load_method_topic_profile", mutate_after_load
    )

    with pytest.raises(ValueError, match="runtime config.*changed"):
        build_production_runner(
            production_manifest(tmp_path),
            tmp_path / "results",
            ROOT,
        )


@pytest.mark.parametrize(
    "field",
    ["map_yaml", "map_image", *sorted(RESOLVED_VEHICLE_CONTRACT)],
)
def test_production_manifest_requires_explicit_map_and_geometry_fields(
    tmp_path, field
):
    manifest = production_manifest(tmp_path)
    incomplete = dict(manifest.extra)
    del incomplete[field]

    with pytest.raises(ValueError, match="production.*missing.*{}".format(field)):
        build_production_runner(
            replace(manifest, extra=incomplete),
            tmp_path / "results",
            ROOT,
        )


def test_clearance_gate_must_match_the_bound_vehicle_contract(tmp_path):
    manifest = production_manifest(tmp_path)
    raw = manifest.to_dict()
    vehicle_path = Path(raw["vehicle_contract_path"])
    document = yaml.safe_load(vehicle_path.read_text(encoding="utf-8"))
    document["safety"]["minimum_footprint_clearance_m"] = 0.44
    vehicle_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    digest = hashlib.sha256(vehicle_path.read_bytes()).hexdigest()
    raw["vehicle_contract_sha256"] = digest
    bridge = next(
        process for process in raw["processes"] if process["role"] == "simulator"
    )
    bridge["argv"] = [
        "vehicle_contract_sha256:={}".format(digest)
        if token.startswith("vehicle_contract_sha256:=")
        else token
        for token in bridge["argv"]
    ]
    rebound = CaseManifest.from_dict(raw)

    with pytest.raises(ValueError, match="clearance.*vehicle contract"):
        build_production_runner(rebound, tmp_path / "results", ROOT)


@pytest.mark.parametrize("role", ["simulator", "controller", "relay"])
def test_production_runtime_processes_cannot_be_optional(tmp_path, role):
    manifest = (
        production_relay_manifest(tmp_path)
        if role == "relay"
        else production_manifest(tmp_path)
    )
    processes = tuple(
        replace(process, required=False) if process.role == role else process
        for process in manifest.processes
    )

    with pytest.raises(ValueError, match="runtime processes must be required"):
        build_production_runner(
            replace(manifest, processes=processes),
            tmp_path / "results",
            ROOT,
        )


@pytest.mark.parametrize(
    "field", ["map_base", "map_yaml", "map_image", "centerline_csv"]
)
def test_production_map_asset_paths_must_be_absolute(tmp_path, field):
    manifest = production_manifest(tmp_path)
    extra = dict(manifest.extra)
    extra[field] = "relative/asset"

    with pytest.raises(ValueError, match="{}.*absolute path".format(field)):
        build_production_runner(
            replace(manifest, extra=extra),
            tmp_path / "results",
            ROOT,
        )


def test_production_map_yaml_must_match_the_explicit_map_base(tmp_path):
    manifest = production_manifest(tmp_path)
    extra = dict(manifest.extra)
    extra["map_yaml"] = "/tmp/another_map.yaml"

    with pytest.raises(ValueError, match="map_yaml.*map_base"):
        build_production_runner(
            replace(manifest, extra=extra),
            tmp_path / "results",
            ROOT,
        )


def test_production_map_image_must_match_the_yaml_reference(tmp_path):
    manifest = production_manifest(tmp_path)
    forged_image = tmp_path / "production_track/forged.png"
    forged_image.write_bytes(b"different-existing-image")
    extra = dict(manifest.extra)
    extra["map_image"] = str(forged_image.resolve())

    with pytest.raises(ValueError, match="map_image.*YAML image"):
        build_production_runner(
            replace(manifest, extra=extra),
            tmp_path / "results",
            ROOT,
        )


@pytest.mark.parametrize("field", ["map_yaml", "map_image", "centerline_csv"])
def test_production_track_assets_must_exist_as_regular_files(tmp_path, field):
    manifest = production_manifest(tmp_path)
    Path(manifest.extra[field]).unlink()

    with pytest.raises(ValueError, match="{}.*regular file".format(field)):
        build_production_runner(manifest, tmp_path / "results", ROOT)


@pytest.mark.parametrize("field", ["map_yaml", "map_image", "centerline_csv"])
def test_production_track_asset_directories_are_not_files(tmp_path, field):
    manifest = production_manifest(tmp_path)
    path = Path(manifest.extra[field])
    path.unlink()
    path.mkdir()

    with pytest.raises(ValueError, match="{}.*regular file".format(field)):
        build_production_runner(manifest, tmp_path / "results", ROOT)


def test_production_rejects_malformed_map_yaml(tmp_path):
    manifest = production_manifest(tmp_path)
    Path(manifest.extra["map_yaml"]).write_text("image: [\n", encoding="utf-8")

    with pytest.raises(ValueError, match="map YAML.*invalid"):
        build_production_runner(manifest, tmp_path / "results", ROOT)


@pytest.mark.parametrize(
    "contents",
    ["[]\n", "resolution: 0.05\n", "image: ''\n", "image: 7\n"],
)
def test_production_map_yaml_requires_a_mapping_with_image_string(
    tmp_path, contents
):
    manifest = production_manifest(tmp_path)
    Path(manifest.extra["map_yaml"]).write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="map YAML.*image.*string"):
        build_production_runner(manifest, tmp_path / "results", ROOT)


def test_production_rejects_missing_yaml_referenced_image(tmp_path):
    manifest = production_manifest(tmp_path)
    missing = tmp_path / "production_track/missing.png"
    Path(manifest.extra["map_yaml"]).write_text(
        "image: {}\nresolution: 0.05\n".format(missing.name),
        encoding="utf-8",
    )
    extra = dict(manifest.extra)
    extra["map_image"] = str(missing.resolve())

    with pytest.raises(ValueError, match="map_image.*regular file"):
        build_production_runner(
            replace(manifest, extra=extra),
            tmp_path / "results",
            ROOT,
        )


def test_production_binds_track_assets_once_for_provenance_and_params(
    tmp_path, monkeypatch
):
    real_loader = case_runner_module._load_map_metadata
    loaded = []

    def load_once(path):
        loaded.append(Path(path))
        return real_loader(path)

    monkeypatch.setattr(case_runner_module, "_load_map_metadata", load_once)
    manifest = production_manifest(tmp_path)
    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        provenance_collector=complete_provenance,
    )
    runner.prepare()

    assert loaded == [Path(manifest.extra["map_yaml"])]
    records, track_hash = collect_track_assets(runner._bound_track_assets)
    params = yaml.safe_load((runner.case_directory / "params.yaml").read_text())
    assert params["provenance"]["track_assets"] == records
    assert params["provenance"]["track_sha256"] == track_hash
    assert params["evidence_config"]["track_assets"] == records
    assert params["evidence_config"]["track_sha256"] == track_hash
    assert loaded == [Path(manifest.extra["map_yaml"])]
    runner.cleanup()


def test_production_freezes_a_canonical_manifest_snapshot_before_binding(tmp_path):
    manifest = production_manifest(tmp_path)
    mutable_extra = dict(manifest.extra)
    mutable_manifest = replace(manifest, extra=mutable_extra)
    original_image = mutable_extra["map_image"]
    runner = build_production_runner(
        mutable_manifest,
        tmp_path / "results",
        ROOT,
        provenance_collector=complete_provenance,
    )

    mutable_extra["map_image"] = "/tmp/forged-after-validation.png"
    runner.prepare()

    params = yaml.safe_load((runner.case_directory / "params.yaml").read_text())
    assert runner.manifest.extra["map_image"] == original_image
    assert params["parameters"]["map_image"] == original_image
    assert (
        params["evidence_config"]["track_assets"]["map_image"]["path"]
        == original_image
    )
    runner.cleanup()


@pytest.mark.parametrize(
    "phase,field",
    [
        ("before_prepare", "map_yaml"),
        ("before_prepare", "map_image"),
        ("after_prepare", "map_yaml"),
        ("after_prepare", "map_image"),
    ],
)
def test_production_detects_bound_asset_changes_before_first_process(
    tmp_path, phase, field
):
    manifest = production_manifest(tmp_path, duration_s=0.01)
    factory = FakeProcessFactory()
    clock = FakeClock()
    signals = []

    def reap_fixture(pgid, sig):
        signals.append((pgid, sig))
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=clock.sleep,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    if phase == "after_prepare":
        runner.prepare()
    path = Path(manifest.extra[field])
    path.write_bytes(path.read_bytes() + b"\n# changed after binding\n")

    with pytest.raises(ValueError, match="track asset.*changed"):
        runner.run()

    assert factory.calls == []


def test_first_spawn_rechecks_bound_assets_before_process_factory(tmp_path):
    manifest = production_manifest(tmp_path)
    factory = FakeProcessFactory()
    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=factory,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    runner.prepare()
    image = Path(manifest.extra["map_image"])
    image.write_bytes(image.read_bytes() + b"changed-before-spawn")

    with pytest.raises(ValueError, match="track asset.*changed"):
        runner._spawn(runner._base_process_specs[0])

    assert factory.calls == []
    runner.cleanup()


@pytest.mark.parametrize(
    "planner_topic, bridge_topic",
    [
        ("/alternate_shadow_drive", "/drive_sim"),
        ("/drive_vda_shadow", "/alternate_sim_drive"),
    ],
)
def test_production_runner_requires_exact_private_drive_endpoints(
    tmp_path, planner_topic, bridge_topic
):
    manifest = production_manifest_with_endpoints(
        tmp_path, planner_topic, bridge_topic
    )
    with pytest.raises(ValueError, match="production.*endpoint"):
        build_production_runner(
            manifest,
            tmp_path / "results",
            ROOT,
        )


def test_private_drive_relay_forwards_exact_message_and_announces_ready_last():
    lifecycle = []

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            lifecycle.append("publish")
            self.messages.append(message)

    class Node:
        def __init__(self):
            self.publisher = Publisher()
            self.subscription = None

        def create_publisher(self, message_type, topic, depth):
            lifecycle.append(("publisher", message_type, topic, depth))
            return self.publisher

        def create_subscription(self, message_type, topic, callback, depth):
            lifecycle.append(("subscription", message_type, topic, depth))
            self.subscription = callback
            return object()

    message_type = object()
    node = Node()
    relay = PrivateDriveRelayIO(
        node,
        message_type=message_type,
        input_topic="/drive_vda_shadow",
        output_topic="/drive_sim",
        ready_callback=lambda: lifecycle.append("ready"),
    )

    assert lifecycle == [
        ("publisher", message_type, "/drive_sim", 10),
        ("subscription", message_type, "/drive_vda_shadow", 10),
        "ready",
    ]
    message = types.SimpleNamespace(
        drive=types.SimpleNamespace(
            steering_angle=0.1,
            steering_angle_velocity=0.0,
            speed=1.0,
            acceleration=0.0,
            jerk=0.0,
        )
    )
    node.subscription(message)
    assert node.publisher.messages == [message]
    assert relay.publisher is node.publisher


def test_gated_private_drive_relay_holds_before_arm_then_forwards_and_rejects_nan():
    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    class Node:
        def __init__(self):
            self.publisher = Publisher()
            self.subscription = None

        def create_publisher(self, unused_type, unused_topic, unused_depth):
            return self.publisher

        def create_subscription(
            self, unused_type, unused_topic, callback, unused_depth
        ):
            self.subscription = callback
            return object()

    def message(speed):
        return types.SimpleNamespace(
            drive=types.SimpleNamespace(
                steering_angle=0.1,
                steering_angle_velocity=0.0,
                speed=speed,
                acceleration=0.0,
                jerk=0.0,
            )
        )

    node = Node()
    armed_events = []
    relay = PrivateDriveRelayIO(
        node,
        message_type=object(),
        input_topic="/drive_vda_shadow",
        output_topic="/drive_sim",
        ready_callback=lambda: None,
        armed_callback=lambda: armed_events.append("armed"),
        gated=True,
    )
    held = message(1.0)
    node.subscription(held)

    assert relay.armed is False
    assert node.publisher.messages == []
    assert relay.request_arm() is True
    assert relay.armed is True
    assert armed_events == ["armed"]
    assert node.publisher.messages == [held]

    forwarded = message(1.1)
    node.subscription(forwarded)
    node.subscription(message(float("nan")))
    assert node.publisher.messages == [held, forwarded]


def test_gated_private_drive_relay_refuses_nonfinite_cache_until_finite_arrives():
    published = []

    class Node:
        def create_publisher(self, unused_type, unused_topic, unused_depth):
            return types.SimpleNamespace(publish=published.append)

        def create_subscription(
            self, unused_type, unused_topic, callback, unused_depth
        ):
            self.forward = callback
            return object()

    def message(speed):
        return types.SimpleNamespace(
            drive=types.SimpleNamespace(
                steering_angle=0.0,
                steering_angle_velocity=0.0,
                speed=speed,
                acceleration=0.0,
                jerk=0.0,
            )
        )

    node = Node()
    relay = PrivateDriveRelayIO(
        node,
        message_type=object(),
        input_topic="/drive_vda_shadow",
        output_topic="/drive_sim",
        ready_callback=lambda: None,
        gated=True,
    )
    node.forward(message(float("inf")))

    assert relay.request_arm() is False
    assert relay.armed is False
    assert published == []

    finite = message(0.5)
    node.forward(finite)
    assert relay.armed is True
    assert published == [finite]


def test_production_relay_guard_does_not_reuse_one_latched_evidence_generation(
    tmp_path,
):
    manifest = production_relay_manifest(tmp_path, startup_timeout_s=0.5)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events, [(1, 1)])
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            append_monitor_event(events, "relay_ready")
        return process

    clock = FakeClock()

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=clock.sleep,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    with pytest.raises(TimeoutError, match="relay readiness"):
        runner.run()
    assert "relay" not in [call["name"] for call in factory.calls]


def test_production_relay_guard_rejects_safe_backlog_followed_by_unsafe_state(
    tmp_path,
):
    manifest = production_relay_manifest(tmp_path, startup_timeout_s=0.5)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(
                events, [(value, value) for value in range(1, 6)]
            )
            append_monitor_event(
                events,
                "relay_guard_evidence",
                status_generation=6,
                graph_generation=6,
                ready=False,
                graph_safe=False,
            )
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            append_monitor_event(events, "relay_ready")
        return process

    clock = FakeClock()

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=clock.sleep,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    with pytest.raises(TimeoutError, match="relay readiness"):
        runner.run()
    assert "relay" not in [call["name"] for call in factory.calls]
    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    baseline = next(
        event for event in events if event["event"] == "relay_guard_baseline"
    )
    assert baseline["ready"] is False
    assert baseline["graph_safe"] is False
    assert (baseline["status_generation"], baseline["graph_generation"]) == (6, 6)
    assert not any(event["event"] == "relay_guard_passed" for event in events)
    timeout = next(
        event for event in events if event["event"] == "relay_guard_timeout"
    )
    assert timeout["streak"] == 0


def test_production_relay_guard_resets_on_asymmetric_unsafe_graph_generation(
    tmp_path,
):
    manifest = production_relay_manifest(tmp_path, startup_timeout_s=1.0)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()
    evidence = [
        (1, 1, True, True),
        (1, 2, True, False),
        (2, 3, True, True),
        (3, 4, True, True),
        (4, 5, True, True),
        (5, 6, True, True),
    ]

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            append_monitor_event(events, "relay_ready")
        return process

    clock = FakeClock()
    sleep_and_emit = post_guard_evidence_sleeper(
        clock, target / "events.jsonl", evidence
    )

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=sleep_and_emit,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    with pytest.raises(TimeoutError, match="relay readiness"):
        runner.run()
    assert "relay" not in [call["name"] for call in factory.calls]
    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    samples = [
        event
        for event in events
        if event["event"] == "relay_guard_sample"
        and event.get("status_generation") is not None
    ]
    assert [event["streak"] for event in samples] == [1, 0, 1, 2, 3, 4]
    assert not any(event["event"] == "relay_guard_passed" for event in events)


def test_production_relay_guard_drains_unsafe_tail_of_post_guard_burst(tmp_path):
    manifest = production_relay_manifest(tmp_path, startup_timeout_s=1.0)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()
    evidence = [
        (value, value, True, True) for value in range(1, 6)
    ] + [(6, 6, False, False)]

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            append_monitor_event(events, "relay_ready")
        return process

    clock = FakeClock()
    burst_emitted = {"value": False}

    def sleep_and_emit_burst(duration):
        clock.sleep(duration)
        events = target / "events.jsonl"
        if burst_emitted["value"] or not events.is_file() or not any(
            json.loads(line).get("event") == "relay_guard_sample"
            for line in events.read_text().splitlines()
        ):
            return
        burst_emitted["value"] = True
        for status_generation, graph_generation, ready, graph_safe in evidence:
            append_monitor_event(
                events,
                "relay_guard_evidence",
                status_generation=status_generation,
                graph_generation=graph_generation,
                ready=ready,
                graph_safe=graph_safe,
            )

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=sleep_and_emit_burst,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    with pytest.raises(TimeoutError, match="relay readiness"):
        runner.run()
    assert "relay" not in [call["name"] for call in factory.calls]
    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    samples = [
        event
        for event in events
        if event["event"] == "relay_guard_sample"
        and event.get("status_generation") is not None
    ]
    assert [event["streak"] for event in samples] == [1, 2, 3, 4, 5, 0]
    assert not any(event["event"] == "relay_guard_passed" for event in events)


def test_production_relay_guard_accepts_five_distinct_evidence_generations(
    tmp_path, monkeypatch
):
    import vda_rhp_benchmark.offline_evaluator as offline_evaluator

    monkeypatch.setattr(
        offline_evaluator,
        "finalize_case_evidence",
        lambda request: fake_finalization_result(),
    )
    manifest = production_relay_manifest(tmp_path, startup_timeout_s=0.5)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()
    generations = [(value, value) for value in range(1, 6)]

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            append_monitor_event(events, "relay_ready")
            append_post_relay_graph_snapshot(events)
        return process

    clock = FakeClock()
    sleep_and_emit = post_guard_evidence_sleeper(
        clock, target / "events.jsonl", generations
    )

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=sleep_and_emit,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    assert runner.run().status == "completed"
    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    guard_samples = [
        event for event in events if event["event"] == "relay_guard_sample"
    ]
    assert [
        (event.get("status_generation"), event.get("graph_generation"))
        for event in guard_samples
        if event["streak"] > 0
    ] == generations
    baseline_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "post_relay_graph_baseline"
    )
    recorder_spawn_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "process_spawned"
        and event["process"] == "recorder"
    )
    relay_spawn_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "process_spawned"
        and event["process"] == "relay"
    )
    graph_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "post_relay_graph_observed"
    )
    running_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "case_running"
    )
    assert recorder_spawn_index < baseline_index
    assert baseline_index < relay_spawn_index < graph_index < running_index


@pytest.mark.parametrize("post_relay_snapshot", ["missing", "without_relay"])
def test_production_relay_requires_fresh_post_relay_graph_with_relay_endpoints(
    tmp_path, post_relay_snapshot
):
    manifest = production_relay_manifest(tmp_path, startup_timeout_s=0.5)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            append_monitor_event(events, "relay_ready")
            if post_relay_snapshot == "without_relay":
                append_safe_graph_snapshot(events)
        return process

    clock = FakeClock()
    sleep_and_emit = post_guard_evidence_sleeper(
        clock,
        target / "events.jsonl",
        [(value, value) for value in range(1, 6)],
    )

    def reap_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_fixture,
        clock=clock.now,
        sleeper=sleep_and_emit,
        provenance_collector=complete_provenance,
        parent_environment={},
    )

    with pytest.raises(TimeoutError, match="post-relay graph observation"):
        runner.run()

    events = [
        json.loads(line)
        for line in (target / "events.jsonl").read_text().splitlines()
    ]
    assert not any(event["event"] == "case_running" for event in events)
    relay_spawned = next(
        event for event in events
        if event["event"] == "process_spawned"
        and event["process"] == "relay"
    )
    timeout = next(
        event for event in events
        if event["event"] == "post_relay_graph_timeout"
    )
    assert timeout["timeout_s"] == manifest.processes[-1].startup_timeout_s
    assert timeout["time_s"] - relay_spawned["time_s"] <= (
        manifest.processes[-1].startup_timeout_s + 1.0e-9
    )


def test_production_relay_is_manifest_owned_and_gets_case_event_channel(
    tmp_path, monkeypatch
):
    import vda_rhp_benchmark.offline_evaluator as offline_evaluator

    monkeypatch.setattr(
        offline_evaluator,
        "finalize_case_evidence",
        lambda request: fake_finalization_result(),
    )
    raw = production_manifest(tmp_path, duration_s=0.1).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append(
        {
            "name": "relay",
            "role": "relay",
            "argv": [
                "ros2",
                "run",
                "vda_rhp_benchmark",
                "vda_rhp_run_case",
                "--relay",
                "--input-topic",
                "/drive_vda_shadow",
                "--output-topic",
                "/drive_sim",
            ],
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": 0.1,
            "required": True,
        }
    )
    manifest = CaseManifest.from_dict(raw)
    target = result_directory(tmp_path / "results", manifest)
    factory = FakeProcessFactory()

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        events = target / "events.jsonl"
        if kwargs["name"] == "monitor":
            append_ready_monitor_evidence(events)
        elif kwargs["name"] == "recorder":
            recording = target / "bag/recording"
            recording.mkdir(parents=True)
            (recording / "recording_0.db3").touch()
        elif kwargs["name"] == "relay":
            assert kwargs["env"]["VDA_RHP_EVENTS_PATH"] == str(events)
            append_monitor_event(events, "relay_ready")
            append_post_relay_graph_snapshot(events)
        return process

    clock = FakeClock()
    sleep_and_emit = post_guard_evidence_sleeper(
        clock,
        target / "events.jsonl",
        [(value, value) for value in range(1, 6)],
    )

    def reap_relay_fixture(pgid, sig):
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner = build_production_runner(
        manifest,
        tmp_path / "results",
        ROOT,
        process_factory=process_factory,
        signal_process_group=reap_relay_fixture,
        clock=clock.now,
        sleeper=sleep_and_emit,
        provenance_collector=complete_provenance,
        parent_environment={},
    )
    assert runner.run().status == "completed"
    assert [call["name"] for call in factory.calls].count("relay") == 1


def test_required_child_early_exit_fails_immediately_with_bounded_clock(tmp_path):
    factory = FakeProcessFactory(returncodes=[23])
    runner, _, clock, _ = make_runner(tmp_path, process_factory=factory)
    with pytest.raises(RequiredProcessExited, match="bridge.*23"):
        runner.run()
    assert len(factory.calls) == 1
    assert sum(clock.sleeps) <= 2.2 + 1.0e-9


def test_collision_during_final_duration_sleep_is_observed_before_success(tmp_path):
    clock = FakeClock()
    collision = {"latched": False}

    def final_sleep(duration):
        clock.sleep(duration)
        collision["latched"] = True

    runner, _, _, _ = make_runner(
        tmp_path,
        clock=clock,
        sleeper=final_sleep,
        manifest=valid_manifest(duration_s=0.1),
        collision_predicate=lambda: collision["latched"],
        sample_period_s=0.1,
    )
    result = runner.run()
    assert result.status == "collision"
    assert result.reason == "collision_observed"


def test_clock_crossing_duration_boundary_before_sleep_is_clamped(tmp_path):
    class AdvancingReadClock(FakeClock):
        def now(self):
            observed = self.value
            self.value += 0.06
            return observed

    clock = AdvancingReadClock()
    delivered_sleeps = []

    def reject_negative_sleep(duration):
        assert duration >= 0.0
        delivered_sleeps.append(duration)
        clock.sleep(duration)

    runner, _, _, _ = make_runner(
        tmp_path,
        clock=clock,
        sleeper=reject_negative_sleep,
        manifest=valid_manifest(duration_s=0.1),
        sample_period_s=0.1,
    )

    result = runner.run()

    assert result.status == "completed"
    assert 0.0 in delivered_sleeps


def test_required_exit_during_final_duration_sleep_fails_before_success(tmp_path):
    clock = FakeClock()
    factory = FakeProcessFactory()

    def final_sleep(duration):
        clock.sleep(duration)
        factory.processes[0].returncode = 91

    runner, _, _, _ = make_runner(
        tmp_path,
        clock=clock,
        sleeper=final_sleep,
        process_factory=factory,
        manifest=valid_manifest(duration_s=0.1),
        sample_period_s=0.1,
    )
    with pytest.raises(RequiredProcessExited, match="bridge.*91"):
        runner.run()


def test_alive_child_that_never_becomes_ready_hits_its_startup_timeout(tmp_path):
    runner, factory, clock, _ = make_runner(
        tmp_path,
        monitor_spec=auxiliary_spec("monitor", "evaluator", timeout=0.1),
        startup_probe=lambda spec, target: spec.name != "monitor",
    )
    with pytest.raises(TimeoutError, match="monitor.*startup"):
        runner.run()
    assert "monitor" in [call["name"] for call in factory.calls]
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["event"] == "process_startup_timeout"
        and event["process"] == "monitor"
        for event in events
    )
    assert clock.value - 100.0 < 4.0


def test_startup_probe_cannot_report_ready_at_or_after_its_deadline(tmp_path):
    clock = FakeClock()

    def late_probe(spec, target):
        del target
        if spec.name == "bridge":
            clock.sleep(spec.startup_timeout_s)
        return True

    runner, _, _, _ = make_runner(
        tmp_path,
        clock=clock,
        startup_probe=late_probe,
    )

    with pytest.raises(TimeoutError, match="bridge.*startup"):
        runner.run()

    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert not any(
        event["event"] == "process_ready" and event["process"] == "bridge"
        for event in events
    )


def test_recorder_ready_event_precedes_first_relay_guard_sample(tmp_path):
    raw = valid_manifest(relay_enabled=False, duration_s=0.1).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append(auxiliary_spec("relay", "relay").to_dict())
    recorder_attempts = []

    def startup_probe(spec, target):
        del target
        if spec.name != "recorder":
            return True
        recorder_attempts.append(spec.name)
        return len(recorder_attempts) >= 3

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=CaseManifest.from_dict(raw),
        startup_probe=startup_probe,
    )
    runner.run()
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    recorder_ready = next(
        index
        for index, event in enumerate(events)
        if event["event"] == "process_ready" and event["process"] == "recorder"
    )
    first_guard = next(
        index
        for index, event in enumerate(events)
        if event["event"] == "relay_guard_sample"
    )
    assert recorder_ready < first_guard


def test_relay_wait_requires_five_consecutive_ready_and_graph_samples(tmp_path):
    readiness = iter([True, True, False, True, True, True, True, True])
    graph = iter([True, True, True, True, True, True, True, True])
    relay = auxiliary_spec("relay", "relay")
    runner, factory, clock, _ = make_runner(
        tmp_path,
        manifest=manifest_with_relay(duration_s=0.1, relay=relay),
        readiness_predicate=lambda: next(readiness),
        graph_predicate=lambda: next(graph),
    )
    runner.run()
    names = [call["name"] for call in factory.calls]
    assert names.index("recorder") < names.index("relay")
    assert len(clock.sleeps) >= 7
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    guard_events = [event for event in events if event["event"] == "relay_guard_sample"]
    assert [event["streak"] for event in guard_events] == [1, 2, 0, 1, 2, 3, 4, 5]
    assert next(
        index for index, event in enumerate(events) if event.get("process") == "recorder"
    ) < next(
        index for index, event in enumerate(events) if event.get("process") == "relay"
    )


def test_manifest_relay_spec_is_never_spawned_before_recorder_and_guard(tmp_path):
    raw = valid_manifest(relay_enabled=False, duration_s=0.1).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append(auxiliary_spec("relay", "relay").to_dict())
    manifest = CaseManifest.from_dict(raw)
    readiness = iter([True, True, True, True, True])
    runner, factory, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        readiness_predicate=lambda: next(readiness),
        graph_predicate=lambda: True,
    )
    runner.run()
    names = [call["name"] for call in factory.calls]
    assert names.count("relay") == 1
    assert names.index("recorder") < names.index("relay")


@pytest.mark.parametrize("deadline_overrun_s", [0.0, 0.01])
def test_post_relay_graph_cannot_pass_at_or_after_absolute_deadline(
    tmp_path, deadline_overrun_s
):
    clock = FakeClock()
    relay = auxiliary_spec("relay", "relay", timeout=0.2)

    def late_graph_observation(generation):
        assert generation == 7
        clock.sleep(relay.startup_timeout_s + deadline_overrun_s)
        return True

    runner, _, _, _ = make_runner(
        tmp_path,
        clock=clock,
        manifest=manifest_with_relay(duration_s=0.1, relay=relay),
        post_relay_graph_baseline=lambda: 7,
        post_relay_graph_predicate=late_graph_observation,
    )

    with pytest.raises(TimeoutError, match="post-relay graph observation"):
        runner.run()

    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert not any(event["event"] == "case_running" for event in events)
    assert any(
        event["event"] == "post_relay_graph_timeout" for event in events
    )


def test_collision_latched_inside_fifth_guard_sample_blocks_relay_spawn(tmp_path):
    collision = {"latched": False}
    samples = {"count": 0}

    def graph_sample():
        samples["count"] += 1
        if samples["count"] == 5:
            collision["latched"] = True
        return True

    runner, factory, _, _ = make_runner(
        tmp_path,
        manifest=manifest_with_relay(duration_s=0.1),
        readiness_predicate=lambda: True,
        graph_predicate=graph_sample,
        collision_predicate=lambda: collision["latched"],
    )
    result = runner.run()
    assert result.status == "collision"
    assert samples["count"] == 5
    assert "relay" not in [call["name"] for call in factory.calls]


def test_relay_enabled_fails_closed_without_supplied_guard_predicates(tmp_path):
    raw = valid_manifest(relay_enabled=False).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append(auxiliary_spec("relay", "relay").to_dict())
    with pytest.raises(ValueError, match="predicates"):
        CaseRunner(
            manifest=CaseManifest.from_dict(raw),
            results_root=tmp_path,
            repository_root=ROOT,
            process_factory=FakeProcessFactory(),
            provenance_collector=complete_provenance,
            recorder_spec=auxiliary_spec("recorder"),
            monitor_spec=auxiliary_spec("monitor", "evaluator"),
            parent_environment={},
        )


def test_relay_enabled_requires_post_relay_graph_observation_callbacks(tmp_path):
    raw = valid_manifest(relay_enabled=False).to_dict()
    raw["relay_enabled"] = True
    raw["processes"].append(auxiliary_spec("relay", "relay").to_dict())
    with pytest.raises(ValueError, match="post-relay graph observation"):
        CaseRunner(
            manifest=CaseManifest.from_dict(raw),
            results_root=tmp_path,
            repository_root=ROOT,
            process_factory=FakeProcessFactory(),
            provenance_collector=complete_provenance,
            recorder_spec=auxiliary_spec("recorder"),
            monitor_spec=auxiliary_spec("monitor", "evaluator"),
            readiness_predicate=lambda: True,
            graph_predicate=lambda: True,
            startup_probe=lambda spec, target: True,
            parent_environment={},
        )


def test_relay_guard_generation_reader_requires_guard_entry_baseline(tmp_path):
    with pytest.raises(ValueError, match="baseline"):
        make_runner(
            tmp_path,
            manifest=manifest_with_relay(),
            relay_guard_evidence=lambda: None,
        )


def test_relay_role_is_rejected_when_manifest_disables_relay(tmp_path):
    raw = valid_manifest(relay_enabled=False).to_dict()
    raw["processes"].append(auxiliary_spec("relay", "relay").to_dict())
    with pytest.raises(ValueError, match="relay_enabled"):
        CaseRunner(
            manifest=CaseManifest.from_dict(raw),
            results_root=tmp_path,
            repository_root=ROOT,
            process_factory=FakeProcessFactory(),
            provenance_collector=complete_provenance,
            recorder_spec=auxiliary_spec("recorder"),
            monitor_spec=auxiliary_spec("monitor", "evaluator"),
            readiness_predicate=lambda: True,
            graph_predicate=lambda: True,
            parent_environment={},
        )


def test_relay_guard_timeout_is_bounded_by_relay_startup_timeout(tmp_path):
    clock = FakeClock()
    relay = ProcessSpec.from_dict(
        {
            "name": "relay",
            "role": "relay",
            "argv": [
                "ros2",
                "run",
                "vda_rhp_benchmark",
                "vda_rhp_run_case",
                "--relay",
                "--input-topic",
                "/drive_vda_shadow",
                "--output-topic",
                "/drive_sim",
            ],
            "startup_timeout_s": 0.25,
            "shutdown_timeout_s": 0.1,
            "required": True,
        }
    )
    runner, factory, _, _ = make_runner(
        tmp_path,
        clock=clock,
        manifest=manifest_with_relay(relay=relay),
        readiness_predicate=lambda: False,
    )
    with pytest.raises(TimeoutError, match="relay"):
        runner.run()
    assert "relay" not in [call["name"] for call in factory.calls]
    assert clock.value - 100.0 < 3.0


def test_collision_stops_immediately_and_recorder_finalization_starts_with_sigint(
    tmp_path,
):
    observations = iter([True])
    runner, factory, clock, signals = make_runner(
        tmp_path,
        manifest=valid_manifest(duration_s=10.0),
        collision_predicate=lambda: next(observations),
    )
    result = runner.run()
    assert result.status == "collision"
    assert result.reason == "collision_observed"
    recorder_pid = next(
        process.pid
        for call, process in zip(factory.calls, factory.processes)
        if call["name"] == "recorder"
    )
    assert signals[0] == (recorder_pid, signal.SIGINT)
    assert clock.value - 100.0 < 10.0


def test_cleanup_signals_only_owned_groups_in_escalation_order(tmp_path):
    runner, factory, _, signals = make_runner(
        tmp_path,
        collision_predicate=lambda: True,
    )
    runner.run()
    owned = {process.pid for process in factory.processes}
    assert {pgid for pgid, _ in signals} == owned
    assert 999999 not in {pgid for pgid, _ in signals}
    recorder_pid = next(
        process.pid
        for call, process in zip(factory.calls, factory.processes)
        if call["name"] == "recorder"
    )
    for pgid in owned:
        observed = [sig for candidate, sig in signals if candidate == pgid]
        if pgid == recorder_pid:
            assert observed == [signal.SIGINT]
        else:
            assert observed == [
                signal.SIGINT,
                signal.SIGTERM,
                signal.SIGKILL,
            ]


def test_each_process_kill_deadline_is_two_seconds_after_its_own_term(tmp_path):
    raw = valid_manifest().to_dict()
    raw["processes"][0]["shutdown_timeout_s"] = 0.05
    raw["processes"][1]["shutdown_timeout_s"] = 0.30
    clock = FakeClock()
    timed_signals = []
    factory = FakeProcessFactory()

    def record_signal(pgid, sig):
        timed_signals.append((pgid, sig, clock.now()))
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        manifest=CaseManifest.from_dict(raw),
        clock=clock,
        recorder_spec=auxiliary_spec("recorder", timeout=0.10),
        monitor_spec=auxiliary_spec("monitor", "evaluator", timeout=0.20),
        signal_process_group=record_signal,
        collision_predicate=lambda: True,
    )
    runner.run()
    recorder_pid = next(
        process.pid
        for call, process in zip(factory.calls, factory.processes)
        if call["name"] == "recorder"
    )
    for pgid in {item[0] for item in timed_signals} - {recorder_pid}:
        term_at = next(
            item[2]
            for item in timed_signals
            if item[0] == pgid and item[1] == signal.SIGTERM
        )
        kill_at = next(
            item[2]
            for item in timed_signals
            if item[0] == pgid and item[1] == signal.SIGKILL
        )
        assert kill_at - term_at == pytest.approx(2.0)


def test_cleanup_treats_an_owned_group_that_vanished_before_signal_as_exited(tmp_path):
    delivered = []

    def race_safe_signal(pgid, sig):
        if pgid == 3103:
            raise ProcessLookupError("group exited between poll and signal")
        delivered.append((pgid, sig))
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner, factory, _, _ = make_runner(
        tmp_path,
        signal_process_group=race_safe_signal,
        collision_predicate=lambda: True,
    )
    result = runner.run()
    assert result.status == "collision"
    recorder = next(
        process for process in factory.processes if process.pid == 3103
    )
    assert recorder.poll() is None
    registry = json.loads((runner.case_directory / "processes.json").read_text())
    recorder_record = next(item for item in registry if item["pgid"] == 3103)
    assert recorder_record["state_history"][-1]["state"] == "exited"
    assert all(pgid != 3103 for pgid, _ in delivered)


def test_cleanup_signals_owned_group_even_when_its_leader_already_exited(tmp_path):
    factory = FakeProcessFactory(returncodes=[17])
    runner, _, _, signals = make_runner(tmp_path, process_factory=factory)
    with pytest.raises(RequiredProcessExited):
        runner.run()
    assert [sig for pgid, sig in signals if pgid == 3100] == [
        signal.SIGINT,
        signal.SIGTERM,
        signal.SIGKILL,
    ]
    assert factory.processes[0].wait_calls


def test_cleanup_does_not_treat_reaped_leader_as_absent_while_descendant_survives(
    tmp_path,
):
    factory = FakeProcessFactory(returncodes=[17])
    probes = []

    def surviving_group(pgid):
        probes.append(pgid)
        return False

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        process_group_probe=surviving_group,
    )
    with pytest.raises(CleanupIncomplete, match="3100"):
        runner.run()
    assert probes == [3100]
    assert factory.processes[0].poll() is not None


def test_cleanup_accepts_only_esrch_as_conclusive_group_absence(tmp_path):
    factory = FakeProcessFactory(returncodes=[17])

    def esrch_probe(pgid):
        del pgid
        raise ProcessLookupError("no such process group")

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        process_group_probe=esrch_probe,
    )
    with pytest.raises(RequiredProcessExited):
        runner.run()


@pytest.mark.parametrize(
    "probe_error",
    [
        PermissionError("probe denied"),
        OSError("probe result unknown"),
    ],
)
def test_cleanup_group_probe_errors_fail_closed(tmp_path, probe_error):
    factory = FakeProcessFactory(returncodes=[17])

    def inconclusive_probe(pgid):
        del pgid
        raise probe_error

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        process_group_probe=inconclusive_probe,
    )
    with pytest.raises(CleanupIncomplete, match="3100"):
        runner.run()


def test_exited_leader_with_permission_denied_group_is_still_unresolved(tmp_path):
    factory = FakeProcessFactory(returncodes=[17])

    def deny_group(pgid, sig):
        del pgid, sig
        raise PermissionError("descendant group cannot be inspected")

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=deny_group,
        process_group_probe=lambda pgid: False,
    )
    with pytest.raises(CleanupIncomplete, match="3100"):
        runner.run()
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["event"] == "cleanup_complete"
    assert events[-1]["no_alive"] is False


def test_esrch_proven_group_is_tombstoned_before_cleanup_retry(tmp_path):
    attempts = []
    denied = {3101}
    factory = FakeProcessFactory()

    def mixed_signal_outcomes(pgid, sig):
        attempts.append((pgid, sig))
        if pgid == 3100:
            raise ProcessLookupError("group is conclusively absent")
        if pgid in denied:
            raise PermissionError("retry later")
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=mixed_signal_outcomes,
        process_group_probe=lambda pgid: pgid != 3101 or pgid not in denied,
        collision_predicate=lambda: True,
    )
    with pytest.raises(CleanupIncomplete, match="3101"):
        runner.run()
    esrch_attempts = sum(pgid == 3100 for pgid, _ in attempts)
    assert esrch_attempts == 1

    denied.clear()
    runner.cleanup()
    assert sum(pgid == 3100 for pgid, _ in attempts) == esrch_attempts


def test_cleanup_continues_after_permission_error_and_records_completion(tmp_path):
    delivered = []
    denied = {3101}

    def partially_denied(pgid, sig):
        if pgid in denied:
            raise PermissionError("denied")
        delivered.append((pgid, sig))
        if sig == signal.SIGKILL:
            for process in factory.processes:
                if process.pid == pgid:
                    process.returncode = -int(sig)
                    break

    runner, factory, _, _ = make_runner(
        tmp_path,
        signal_process_group=partially_denied,
        process_group_probe=lambda pgid: pgid not in denied,
        collision_predicate=lambda: True,
    )
    with pytest.raises(CleanupIncomplete, match="owned process groups remain"):
        runner.run()
    assert {pgid for pgid, _ in delivered} == {
        process.pid for process in factory.processes if process.pid != 3101
    }
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["event"] == "signal_failed" and event["process"] == "controller"
        for event in events
    )
    completion = [event for event in events if event["event"] == "cleanup_complete"]
    assert len(completion) == 1
    assert completion[0]["no_alive"] is False
    assert all(process.wait_calls for process in factory.processes)

    denied.clear()
    for process in factory.processes:
        process.returncode = 0
    runner.cleanup()
    assert any(pgid == 3101 for pgid, _ in delivered)
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    completion = [event for event in events if event["event"] == "cleanup_complete"]
    assert len(completion) == 2
    assert completion[-1]["no_alive"] is True


def test_completed_duration_cannot_return_when_cleanup_is_unproven(tmp_path):
    def deny_every_signal(pgid, sig):
        del pgid, sig
        raise PermissionError("persistent denial")

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=valid_manifest(duration_s=0.1),
        signal_process_group=deny_every_signal,
        process_group_probe=lambda pgid: False,
    )

    with pytest.raises(CleanupIncomplete, match="owned process groups remain"):
        runner.run()

    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(event["event"] == "duration_reached" for event in events)
    assert events[-1] == {
        "event": "cleanup_complete",
        "no_alive": False,
        "time_s": events[-1]["time_s"],
    }
    assert not any(event["event"] == "case_finished" for event in events)


def test_cleanup_started_is_durable_before_signals_and_finalizer_gets_typed_proof(
    tmp_path,
):
    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    observed_requests = []
    first_signal_events = []

    def signal_owned(pgid, delivered_signal):
        if not first_signal_events:
            first_signal_events.extend(
                json.loads(line)
                for line in (
                    runner.case_directory / "events.jsonl"
                ).read_text().splitlines()
            )
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    def finalize(request):
        assert all(owned.group_absent for owned in runner._owned)
        observed_requests.append(request)
        return fake_finalization_result()

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        signal_process_group=signal_owned,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=finalize,
    )

    result = runner.run()

    assert result.status == "completed"
    assert first_signal_events[-1]["event"] == "cleanup_started"
    assert first_signal_events[-1]["expected_pgids"] == [
        process.pid for process in factory.processes
    ]
    recorder = next(
        process
        for process, call in zip(factory.processes, factory.calls)
        if call["name"] == "recorder"
    )
    assert first_signal_events[-1]["recorder_pgid"] == recorder.pid
    assert len(observed_requests) == 1
    request = observed_requests[0]
    assert request.cleanup.recorder_pgid == recorder.pid
    assert request.cleanup.expected_pgids == request.cleanup.absent_pgids
    assert request.cleanup.recorder_sigint_sent is True
    assert request.cleanup.cleanup_complete is True
    assert request.cleanup.cleanup_evidence_failures == ()
    assert {binding.path.name for binding in request.runtime_bindings} == {
        "bag_topics.yaml",
        "gates.yaml",
        "rosbag_qos.yaml",
    }
    assert {binding.path.name for binding in request.prepared_input_bindings} == {
        "manifest.yaml",
        "params.yaml",
    }
    assert all(
        binding.sha256 == hashlib.sha256(binding.path.read_bytes()).hexdigest()
        for binding in request.prepared_input_bindings
    )
    assert request.gates.method == manifest.method
    assert request.outcome.status == "completed"
    assert request.defer_verdict_commit is True
    assert request.vehicle_contract is runner._bound_vehicle_contract.contract
    assert request.vehicle_contract_binding == FileBinding(
        path=runner._bound_vehicle_contract.path,
        sha256=runner._bound_vehicle_contract.sha256,
    )


def test_finalization_request_retains_prepare_time_manifest_binding(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.1)
    observed_requests = []

    def finalize(request):
        observed_requests.append(request)
        return fake_finalization_result()

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=finalize,
    )
    case_directory = runner.prepare()
    manifest_path = case_directory / "manifest.yaml"
    prepared_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    with manifest_path.open("a", encoding="utf-8") as stream:
        stream.write("mutated_after_prepare: true\n")

    result = runner.run()

    assert result.status == "completed"
    request = observed_requests[0]
    manifest_binding = next(
        binding for binding in request.prepared_input_bindings
        if binding.path.name == "manifest.yaml"
    )
    assert manifest_binding.sha256 == prepared_sha256
    assert manifest_binding.sha256 != hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()


def test_deferred_pass_is_committed_only_after_case_finished(
    tmp_path, monkeypatch
):
    import vda_rhp_benchmark.offline_evaluator as evaluator

    manifest = production_manifest(tmp_path, duration_s=0.1)
    observed_terminal_events = []
    real_commit = evaluator.commit_deferred_verdict

    def finalize(request):
        return fake_deferred_finalization_result(request)

    def commit_after_terminal(result):
        events = [
            json.loads(line)
            for line in (
                runner.case_directory / "events.jsonl"
            ).read_text().splitlines()
        ]
        observed_terminal_events.append(events[-1])
        return real_commit(result)

    monkeypatch.setattr(
        evaluator, "commit_deferred_verdict", commit_after_terminal
    )
    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=finalize,
    )

    result = runner.run()

    assert result.status == "completed"
    assert observed_terminal_events[0]["event"] == "case_finished"
    assert observed_terminal_events[0]["status"] == "completed"
    assert (runner.case_directory / "verdict.md").read_text().startswith(
        "# Verdict: PASS"
    )


def test_case_finished_failure_cannot_publish_a_deferred_pass(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    manifest = production_manifest(tmp_path, duration_s=0.1)

    def finalize(request):
        return fake_deferred_finalization_result(request)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=finalize,
    )
    real_append = runner._append_event

    def fail_terminal_event(event, **details):
        if event == "case_finished":
            raise OSError("terminal event unavailable")
        return real_append(event, **details)

    runner._append_event = fail_terminal_event

    with pytest.raises(EvidenceFinalizationError, match="case_finished"):
        runner.run()

    assert not (runner.case_directory / "verdict.md").exists()
    assert (runner.case_directory / ".verdict.md.pending").is_file()


def test_deferred_commit_failure_leaves_no_verdict_commit_marker(
    tmp_path, monkeypatch
):
    import vda_rhp_benchmark.offline_evaluator as evaluator

    manifest = production_manifest(tmp_path, duration_s=0.1)

    def finalize(request):
        return fake_deferred_finalization_result(request)

    def reject_commit(result):
        del result
        raise evaluator.EvidenceFinalizationError("sealed evidence changed")

    monkeypatch.setattr(evaluator, "commit_deferred_verdict", reject_commit)
    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=finalize,
    )

    with pytest.raises(
        evaluator.EvidenceFinalizationError, match="sealed evidence changed"
    ):
        runner.run()

    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(event["event"] == "case_finished" for event in events)
    assert not (runner.case_directory / "verdict.md").exists()
    assert (runner.case_directory / ".verdict.md.pending").is_file()


def test_gate_config_mutation_during_cleanup_blocks_finalizer(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    config_root = tmp_path / "installed/config"
    config_root.mkdir(parents=True)
    for name in ("bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"):
        (config_root / name).write_bytes(
            (PACKAGE_ROOT / "config" / name).read_bytes()
        )
    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    finalizer_calls = []
    mutated = {"value": False}

    def signal_owned(pgid, delivered_signal):
        if not mutated["value"]:
            mutated["value"] = True
            gates = config_root / "gates.yaml"
            gates.write_bytes(gates.read_bytes() + b"\n# changed during cleanup\n")
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        signal_process_group=signal_owned,
        config_path_resolver=lambda name: (config_root / name).resolve(),
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=lambda request: finalizer_calls.append(request),
    )

    with pytest.raises(EvidenceFinalizationError, match="runtime config.*changed"):
        runner.run()

    assert finalizer_calls == []
    finished = json.loads(
        (runner.case_directory / "events.jsonl").read_text().splitlines()[-1]
    )
    assert finished["event"] == "case_finished"
    assert finished["status"] == "dnf"
    assert "runtime config" in finished["evidence_failure"]


def test_vehicle_contract_mutation_during_cleanup_blocks_finalizer(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    finalizer_calls = []
    mutated = {"value": False}

    def signal_owned(pgid, delivered_signal):
        if not mutated["value"]:
            mutated["value"] = True
            path = Path(manifest.extra["vehicle_contract_path"])
            with path.open("ab") as stream:
                stream.write(b"\n# changed during cleanup\n")
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        signal_process_group=signal_owned,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=lambda request: finalizer_calls.append(request),
    )

    with pytest.raises(EvidenceFinalizationError, match="vehicle contract.*changed"):
        runner.run()

    assert finalizer_calls == []
    finished = json.loads(
        (runner.case_directory / "events.jsonl").read_text().splitlines()[-1]
    )
    assert finished["status"] == "dnf"
    assert "vehicle contract" in finished["evidence_failure"]


def test_finalizer_is_never_called_while_an_owned_group_may_be_alive(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.1)
    calls = []

    def deny_signals(pgid, delivered_signal):
        del pgid, delivered_signal
        raise PermissionError("signal denied")

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        signal_process_group=deny_signals,
        process_group_probe=lambda pgid: False,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=lambda request: calls.append(request),
    )

    with pytest.raises(CleanupIncomplete):
        runner.run()

    assert calls == []


def test_recorder_sigint_timeout_never_escalates_or_reaches_finalizer(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    delivered = []
    finalizer_calls = []

    def signal_owned(pgid, delivered_signal):
        delivered.append((pgid, delivered_signal))
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        signal_process_group=signal_owned,
        process_group_probe=lambda pgid: False,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=lambda request: finalizer_calls.append(request),
    )

    with pytest.raises(CleanupIncomplete):
        runner.run()

    recorder_pid = next(
        process.pid
        for call, process in zip(factory.calls, factory.processes)
        if call["name"] == "recorder"
    )
    assert [
        delivered_signal
        for pgid, delivered_signal in delivered
        if pgid == recorder_pid
    ] == [signal.SIGINT]
    assert finalizer_calls == []
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["event"] == "recorder_sigint_timeout"
        and event["pgid"] == recorder_pid
        for event in events
    )


def test_recorder_timeout_permanently_blocks_finalizer_after_late_absence(
    tmp_path,
):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    probe_counts = {}
    finalizer_calls = []

    def signal_owned(pgid, delivered_signal):
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    def prove_absent_after_recorder_timeout(pgid):
        probe_counts[pgid] = probe_counts.get(pgid, 0) + 1
        if pgid == 3103:
            return probe_counts[pgid] >= 2
        return True

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        signal_process_group=signal_owned,
        process_group_probe=prove_absent_after_recorder_timeout,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=lambda request: finalizer_calls.append(request),
    )

    with pytest.raises(EvidenceFinalizationError, match="cleanup proof"):
        runner.run()

    assert probe_counts[3103] == 2
    assert finalizer_calls == []
    assert runner._cleanup_proof.cleanup_complete is True
    assert runner._cleanup_proof.cleanup_evidence_failures == (
        ("recorder_sigint_timeout", "TimeoutError"),
    )
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["event"] == "recorder_sigint_timeout" for event in events
    )


def test_recorder_is_reaped_before_sigint_deadline_absence_probe(tmp_path):
    factory = FakeProcessFactory()
    delivered = []

    def signal_owned(pgid, delivered_signal):
        delivered.append((pgid, delivered_signal))
        process = next(item for item in factory.processes if item.pid == pgid)
        if pgid == 3103 and delivered_signal == signal.SIGINT:
            process.returncode = 0
        elif delivered_signal == signal.SIGKILL:
            process.returncode = -int(delivered_signal)

    def prove_absent(pgid):
        if pgid == 3103:
            recorder = next(
                process for process in factory.processes if process.pid == pgid
            )
            assert recorder.wait_calls
        return True

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=signal_owned,
        process_group_probe=prove_absent,
        collision_predicate=lambda: True,
    )

    assert runner.run().status == "collision"
    assert [sig for pgid, sig in delivered if pgid == 3103] == [signal.SIGINT]
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert not any(
        event["event"] == "recorder_sigint_timeout" for event in events
    )


def test_cleanup_proof_snapshots_stream_close_failure_before_finalization(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    class FailingStream:
        closed = False

        def close(self):
            raise OSError("stdout close failed")

    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    finalizer_calls = []

    def process_factory(argv, **kwargs):
        process = factory(argv, **kwargs)
        if kwargs["name"] == "recorder":
            runner._stdout_stream = FailingStream()
        return process

    def signal_owned(pgid, delivered_signal):
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=process_factory,
        signal_process_group=signal_owned,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=lambda request: finalizer_calls.append(request),
    )

    with pytest.raises(EvidenceFinalizationError, match="cleanup proof"):
        runner.run()

    assert finalizer_calls == []
    assert runner._cleanup_proof.cleanup_evidence_failures == (
        ("close_stream:_stdout_stream", "OSError"),
    )


def test_collision_preserves_primary_status_when_finalization_fails(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    manifest = production_manifest(tmp_path, duration_s=0.1)
    calls = []

    def fail_finalization(request):
        calls.append(request)
        raise EvidenceFinalizationError("bag evidence rejected")

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        collision_predicate=lambda: True,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=fail_finalization,
    )

    result = runner.run()

    assert result.status == "collision"
    assert result.reason == "collision_observed"
    assert result.evidence_failure == "bag evidence rejected"
    assert len(calls) == 1
    assert calls[0].outcome.status == "collision"


def test_required_exit_remains_primary_after_partial_finalization_failure(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    manifest = production_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    clock = FakeClock()
    calls = []

    def fail_during_duration(duration):
        clock.sleep(duration)
        factory.processes[0].returncode = 17

    def fail_finalization(request):
        calls.append(request)
        raise EvidenceFinalizationError("partial bag evidence rejected")

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        clock=clock,
        sleeper=fail_during_duration,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=fail_finalization,
    )

    with pytest.raises(RequiredProcessExited, match="bridge.*17") as error:
        runner.run()

    assert len(calls) == 1
    assert calls[0].outcome.status == "dnf"
    assert error.value.evidence_failure == "partial bag evidence rejected"
    finished = json.loads(
        (runner.case_directory / "events.jsonl").read_text().splitlines()[-1]
    )
    assert finished["status"] == "dnf"
    assert finished["reason"].startswith("required process bridge exited")


def test_required_exit_survives_case_failed_event_commit_failure(tmp_path):
    factory = FakeProcessFactory()
    clock = FakeClock()

    def fail_during_duration(duration):
        clock.sleep(duration)
        factory.processes[0].returncode = 17

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        clock=clock,
        sleeper=fail_during_duration,
    )
    real_append = runner._append_event

    def fail_case_failed(event, **details):
        if event == "case_failed":
            raise OSError("case_failed event sink unavailable")
        return real_append(event, **details)

    runner._append_event = fail_case_failed

    with pytest.raises(RequiredProcessExited, match="bridge.*17") as error:
        runner.run()

    assert error.value.evidence_failure == (
        "case_failed evidence commit failed: OSError"
    )
    assert runner._primary_error_pending is False


def test_runner_termination_survives_case_failed_event_commit_failure(tmp_path):
    def terminate():
        raise RunnerTermination(signal.SIGTERM)

    runner, _, _, _ = make_runner(tmp_path, collision_predicate=terminate)
    real_append = runner._append_event

    def fail_case_failed(event, **details):
        if event == "case_failed":
            raise OSError("case_failed event sink unavailable")
        return real_append(event, **details)

    runner._append_event = fail_case_failed

    with pytest.raises(RunnerTermination) as error:
        runner.run()

    assert error.value.signum == signal.SIGTERM


def test_collision_case_finished_commit_failure_is_separate_evidence_failure(
    tmp_path,
):
    runner, _, _, _ = make_runner(
        tmp_path,
        collision_predicate=lambda: True,
    )
    real_append = runner._append_event

    def fail_case_finished(event, **details):
        if event == "case_finished":
            raise OSError("case_finished event sink unavailable")
        return real_append(event, **details)

    runner._append_event = fail_case_finished

    result = runner.run()

    assert result.status == "collision"
    assert result.reason == "collision_observed"
    assert result.evidence_failure == (
        "case_finished evidence commit failed: OSError"
    )


def test_required_exit_case_finished_failure_is_separate_evidence_failure(
    tmp_path,
):
    factory = FakeProcessFactory()
    clock = FakeClock()

    def fail_during_duration(duration):
        clock.sleep(duration)
        factory.processes[0].returncode = 17

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        clock=clock,
        sleeper=fail_during_duration,
    )
    real_append = runner._append_event

    def fail_case_finished(event, **details):
        if event == "case_finished":
            raise OSError("case_finished event sink unavailable")
        return real_append(event, **details)

    runner._append_event = fail_case_finished

    with pytest.raises(RequiredProcessExited, match="bridge.*17") as error:
        runner.run()

    assert error.value.evidence_failure == (
        "case_finished evidence commit failed: OSError"
    )


def test_runner_termination_during_finalizer_propagates_unchanged(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.1)

    def request_termination_during_finalization(request):
        del request
        runner.request_termination(signal.SIGTERM)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=request_termination_during_finalization,
    )

    with pytest.raises(RunnerTermination) as error:
        runner.run()

    assert error.value.signum == signal.SIGTERM
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert not any(event["event"] == "case_finished" for event in events)


def test_failed_offline_verdict_cannot_return_completed(tmp_path):
    manifest = production_manifest(tmp_path, duration_s=0.1)

    def reject(request):
        del request
        return fake_finalization_result(
            passed=False,
            failed_gates=("minimum_clearance_m",),
        )

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        bound_track_assets=bind_track_assets(manifest.extra),
        evidence_finalizer=reject,
    )

    result = runner.run()

    assert result.status == "dnf"
    assert result.reason == "evidence_verdict_failed: minimum_clearance_m"
    finished = json.loads(
        (runner.case_directory / "events.jsonl").read_text().splitlines()[-1]
    )
    assert finished["status"] == "dnf"


def test_custom_recorder_spec_gets_first_sigint_before_relay(tmp_path):
    manifest = production_relay_manifest(tmp_path, duration_s=0.1)
    factory = FakeProcessFactory()
    delivered = []
    recorder_spec = ProcessSpec.from_dict(
        {
            "name": "bagger",
            "role": "infrastructure",
            "argv": [
                "ros2",
                "bag",
                "record",
                "-o",
                "/tmp/test-bag",
                "/scan",
            ],
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": 0.2,
            "required": True,
        }
    )

    def signal_owned(pgid, delivered_signal):
        delivered.append((pgid, delivered_signal))
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        manifest=manifest,
        process_factory=factory,
        recorder_spec=recorder_spec,
        signal_process_group=signal_owned,
    )

    assert runner.run().status == "completed"

    process_name_by_pgid = {
        process.pid: call["name"]
        for call, process in zip(factory.calls, factory.processes)
    }
    assert process_name_by_pgid[delivered[0][0]] == "bagger"
    assert delivered[0][1] == signal.SIGINT
    assert [
        delivered_signal
        for pgid, delivered_signal in delivered
        if process_name_by_pgid[pgid] == "bagger"
    ] == [signal.SIGINT]


def test_cleanup_without_owned_processes_still_emits_complete_no_alive(tmp_path):
    runner, _, _, _ = make_runner(tmp_path)
    runner.prepare()
    runner.cleanup()
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["event"] == "cleanup_complete"
    assert events[-1]["no_alive"] is True


def test_sigterm_handler_unwinds_run_and_cleans_every_registered_group(tmp_path):
    fake_signals = FakeSignalApi()
    group_signals = []

    def request_termination():
        fake_signals.handlers[signal.SIGTERM](signal.SIGTERM, None)
        return False

    def record_group_signal(pgid, sig):
        group_signals.append((pgid, sig))
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner, factory, _, _ = make_runner(
        tmp_path,
        signal_process_group=record_group_signal,
        collision_predicate=request_termination,
    )
    with pytest.raises(RunnerTermination):
        run_with_signal_handlers(runner, signal_api=fake_signals)
    assert {pgid for pgid, _ in group_signals} == {
        process.pid for process in factory.processes
    }
    assert fake_signals.handlers == fake_signals.original


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_spawn_is_deferred_until_child_is_registered_and_owned(
    tmp_path, signum
):
    fake_signals = FakeSignalApi()
    group_signals = []

    def signal_during_factory_call():
        fake_signals.handlers[signum](signum, None)

    factory = FakeProcessFactory(before_spawn=signal_during_factory_call)

    def record_group_signal(pgid, sig):
        group_signals.append((pgid, sig))
        if sig == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, sig)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=record_group_signal,
    )

    with pytest.raises(RunnerTermination):
        run_with_signal_handlers(runner, signal_api=fake_signals)

    assert [process.pid for process in factory.processes] == [3100]
    assert {pgid for pgid, _ in group_signals} == {3100}
    registry = json.loads((runner.case_directory / "processes.json").read_text())
    assert [record["pgid"] for record in registry] == [3100]
    assert fake_signals.handlers == fake_signals.original


@pytest.mark.parametrize(
    "signum", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT]
)
def test_signal_during_cleanup_is_rethrown_only_after_all_groups_are_gone(
    tmp_path, signum
):
    fake_signals = FakeSignalApi()
    group_signals = []
    injected = {"done": False}
    factory = FakeProcessFactory()

    def record_group_signal(pgid, delivered_signal):
        group_signals.append((pgid, delivered_signal))
        if not injected["done"]:
            injected["done"] = True
            fake_signals.handlers[signum](signum, None)
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=record_group_signal,
        collision_predicate=lambda: True,
    )
    with pytest.raises(RunnerTermination) as error:
        run_with_signal_handlers(runner, signal_api=fake_signals)
    assert error.value.signum == signum
    assert {pgid for pgid, _ in group_signals} == {
        process.pid for process in factory.processes
    }
    assert all(owned.group_absent for owned in runner._owned)
    assert all(
        process.poll() is not None
        for call, process in zip(factory.calls, factory.processes)
        if call["name"] != "recorder"
    )
    events = [
        json.loads(line)
        for line in (runner.case_directory / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["event"] == "cleanup_complete"
    assert events[-1]["no_alive"] is True


def test_cleanup_evidence_failures_never_interrupt_signal_escalation(
    tmp_path, monkeypatch
):
    factory = FakeProcessFactory()
    group_signals = []
    cleanup_started = {"value": False}
    runner_ref = []
    real_append = _append_framed_event

    def failing_append(path, payload):
        if runner_ref and runner_ref[0]._cleanup_in_progress:
            raise OSError("persistent event sink failure")
        return real_append(path, payload)

    def record_group_signal(pgid, delivered_signal):
        cleanup_started["value"] = True
        group_signals.append((pgid, delivered_signal))
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=record_group_signal,
        collision_predicate=lambda: True,
    )
    runner_ref.append(runner)
    real_persist = runner._persist_processes

    def failing_persist():
        if cleanup_started["value"]:
            raise OSError("persistent process evidence failure")
        return real_persist()

    monkeypatch.setattr(
        "vda_rhp_benchmark.case_runner._append_framed_event", failing_append
    )
    monkeypatch.setattr(runner, "_persist_processes", failing_persist)
    result = runner.run()
    assert result.status == "collision"
    owned = {process.pid for process in factory.processes}
    assert {pgid for pgid, _ in group_signals} == owned
    recorder_pid = next(
        process.pid
        for call, process in zip(factory.calls, factory.processes)
        if call["name"] == "recorder"
    )
    for pgid in owned:
        observed = [
            sig for candidate, sig in group_signals if candidate == pgid
        ]
        if pgid == recorder_pid:
            assert observed == [signal.SIGINT]
        else:
            assert observed == [
                signal.SIGINT,
                signal.SIGTERM,
                signal.SIGKILL,
            ]
    assert runner._cleaned is True
    assert len(runner._cleanup_evidence_failures) > 0


def test_cleanup_evidence_failure_does_not_replace_primary_runner_error(
    tmp_path, monkeypatch
):
    factory = FakeProcessFactory(returncodes=[17])
    cleanup_started = {"value": False}
    real_append = _append_framed_event

    def failing_append(path, payload):
        if cleanup_started["value"]:
            raise OSError("cleanup evidence unavailable")
        return real_append(path, payload)

    def record_group_signal(pgid, delivered_signal):
        del pgid, delivered_signal
        cleanup_started["value"] = True

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=record_group_signal,
    )
    monkeypatch.setattr(
        "vda_rhp_benchmark.case_runner._append_framed_event", failing_append
    )
    with pytest.raises(RequiredProcessExited, match="bridge.*17"):
        runner.run()
    assert runner._cleaned is True


def test_deferred_cleanup_signal_does_not_replace_primary_runner_error(tmp_path):
    fake_signals = FakeSignalApi()
    factory = FakeProcessFactory(returncodes=[17])
    injected = {"done": False}

    def record_group_signal(pgid, delivered_signal):
        del pgid, delivered_signal
        if not injected["done"]:
            injected["done"] = True
            fake_signals.handlers[signal.SIGTERM](signal.SIGTERM, None)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=record_group_signal,
    )
    with pytest.raises(RequiredProcessExited, match="bridge.*17"):
        run_with_signal_handlers(runner, signal_api=fake_signals)
    assert runner._cleaned is True


def test_process_evidence_failure_before_cleanup_remains_fail_fast(
    tmp_path, monkeypatch
):
    factory = FakeProcessFactory()
    group_signals = []

    def record_group_signal(pgid, delivered_signal):
        group_signals.append((pgid, delivered_signal))
        if delivered_signal == signal.SIGKILL:
            mark_fake_process_killed(factory, pgid, delivered_signal)

    runner, _, _, _ = make_runner(
        tmp_path,
        process_factory=factory,
        signal_process_group=record_group_signal,
    )

    def fail_persist():
        raise OSError("pre-cleanup process evidence failure")

    monkeypatch.setattr(runner, "_persist_processes", fail_persist)
    with pytest.raises(OSError, match="pre-cleanup process evidence failure"):
        runner.run()
    assert [process.pid for process in factory.processes] == [3100]
    assert {pgid for pgid, _ in group_signals} == {3100}
    assert factory.processes[0].poll() is not None


def test_lifecycle_events_are_append_only_deterministic_json_lines(tmp_path):
    runner, _, _, _ = make_runner(tmp_path, collision_predicate=lambda: True)
    runner.run()
    path = runner.case_directory / "events.jsonl"
    before = path.read_bytes()
    events = [json.loads(line) for line in before.decode().splitlines()]
    assert events[0] == {"event": "case_prepared", "time_s": 100.0}
    assert all("event" in event and "time_s" in event for event in events)
    assert any(
        event["event"] == "process_spawned"
        and event["process"] == "bridge"
        and event["pid"] == 3100
        for event in events
    )
    assert any(event["event"] == "collision_observed" for event in events)
    assert len(before) == path.stat().st_size


def test_cli_identity_must_match_the_registered_manifest_exactly(tmp_path):
    manifest = valid_manifest()
    manifest_path = tmp_path / "case.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest.to_dict()), encoding="utf-8")
    arguments = argparse.Namespace(
        manifest=str(manifest_path),
        run_id=manifest.run_id,
        method=manifest.method,
        track=manifest.track,
        seed=manifest.seed,
        domain=manifest.ros_domain_id,
        vehicle_domain=manifest.vehicle_ros_domain_id,
        ros_localhost_only="1",
    )
    assert _load_case_from_cli(arguments) == manifest
    arguments.method = "relabeled_method"
    with pytest.raises(ValueError, match="CLI.*method.*manifest"):
        _load_case_from_cli(arguments)


@pytest.mark.parametrize(
    "entrypoint, application_arguments",
    [
        (
            _monitor_main,
            [
                "--monitor",
                "--events-path",
                "/tmp/events.jsonl",
            ],
        ),
        (
            _relay_main,
            [
                "--relay",
                "--input-topic",
                "/drive_vda_shadow",
                "--output-topic",
                "/drive_sim",
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    "ros_arguments, error_pattern",
    [
        (["--ros-args", "-r", "/drive_sim:=/drive"], "unapproved ROS argument"),
        (
            ["--ros-args", "--params-file", "/tmp/unsafe.yaml"],
            "unapproved ROS argument",
        ),
        (
            ["--ros-args", "-p", "output_topic:=/drive"],
            "unapproved ROS parameter",
        ),
        (["-p", "use_sim_time:=false"], "before --ros-args"),
        (
            ["--ros-args", "-p", "use_sim_time:=false", "--ros-args"],
            "duplicate --ros-args",
        ),
        ([], "must be normalized"),
        (["--ros-args", "-p", "use_sim_time:=0"], "must be normalized"),
    ],
)
def test_direct_internal_modes_apply_the_manifest_ros_tail_validator(
    monkeypatch, entrypoint, application_arguments, ros_arguments, error_pattern
):
    real_import = __import__

    def forbid_ros_import(name, *args, **kwargs):
        if name == "rclpy" or name.startswith("rclpy."):
            raise AssertionError("invalid internal argv reached ROS import")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", forbid_ros_import)
    with pytest.raises(ValueError, match=error_pattern):
        entrypoint(application_arguments + ros_arguments)


@pytest.mark.parametrize(
    "application_arguments",
    [
        ["--monitor", "--events-path", "/tmp/events.jsonl"],
        [
            "--relay",
            "--input-topic",
            "/drive_vda_shadow",
            "--output-topic",
            "/drive_sim",
        ],
    ],
)
def test_internal_modes_forward_only_the_exact_normalized_ros_tail(
    application_arguments,
):
    application, ros_arguments = _validated_internal_mode_arguments(
        application_arguments
        + ["--ros-args", "-p", "use_sim_time:=false"]
    )
    assert application == tuple(application_arguments)
    assert ros_arguments == ["--ros-args", "-p", "use_sim_time:=false"]


def test_wrapper_uses_real_validator_and_contains_no_shared_cleanup(tmp_path):
    script = ROOT / "scripts/run_vda_rhp_benchmark.sh"
    text = script.read_text(encoding="utf-8")
    forbidden = ("pkill", "killall", "kill -", "killall")
    assert not any(token in text for token in forbidden)
    assert "validate_host_options" in text
    assert text.index("validate_host_options") < text.index(
        'exec "${runner_command[@]}"'
    )
    assert '[[ "$entrypoint" == "vda_rhp_run_case" ]]' in text
    assert 'runner_command=(ros2 run vda_rhp_benchmark "$entrypoint")' in text
    assert 'exec "$entrypoint"' not in text
    for option in (
        "--run-id",
        "--method",
        "--track",
        "--seed",
        "--domain",
        "--vehicle-domain",
        "--ros-localhost-only",
    ):
        assert option in text
    assert "export ROS_LOCALHOST_ONLY=1" in text
    assert "repository_dirty_sha256" in text
    assert "collect_track_assets" in text
    assert "collect_cpu_governor" in text
    assert "discover_repository_root" in text
    assert "sanitize_package_lock" in text
    for provenance_name in (
        "VDA_RHP_HOST_OS",
        "VDA_RHP_KERNEL",
        "VDA_RHP_PYTHON_LOCK",
        "VDA_RHP_F1TENTH_GYM_PATH",
        "VDA_RHP_F1TENTH_GYM_COMMIT",
        "VDA_RHP_TRACK_SHA256",
        "VDA_RHP_REPOSITORY_COMMIT",
        "VDA_RHP_DIRTY_DIFF_SHA256",
        "VDA_RHP_CPU_GOVERNOR",
    ):
        assert provenance_name in text


def test_case_runner_source_never_uses_shell_or_name_wide_cleanup():
    source = Path(__file__).resolve().parents[1] / (
        "vda_rhp_benchmark/case_runner.py"
    )
    text = source.read_text(encoding="utf-8")
    assert "shell=True" not in text
    assert "pkill" not in text
    assert "killall" not in text
    assert "os.killpg" in text
    assert "start_new_session=True" in text
