from dataclasses import FrozenInstanceError
import hashlib
from pathlib import Path

import pytest
import yaml

from vda_rhp_core.vehicle_contract import RESOLVED_VEHICLE_PARAMETERS
import vda_rhp_benchmark.manifest as manifest_module
from vda_rhp_benchmark.manifest import (
    CaseManifest,
    HostRunOptions,
    PROCESS_ROLES,
    ProcessSpec,
    derive_child_environment,
    normalize_ros_argv,
    resolve_package_resource_uri,
    ros_parameters,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]

RESOLVED_VEHICLE_CONTRACT = {
    "vehicle_length": 0.50,
    "vehicle_width": 0.29,
    "vehicle_wheelbase": 0.25,
    "vehicle_lf": 0.125,
    "vehicle_lr": 0.125,
    "laser_x_offset": 0.12,
}


def bridge_parameter_index(argv, field):
    prefix = "{}:=".format(field)
    return next(
        index for index, token in enumerate(argv) if token.startswith(prefix)
    )


def append_ros_parameter(argv, parameter):
    if "--ros-args" not in argv:
        argv.append("--ros-args")
    argv.extend(["-p", parameter])


def test_manifest_uses_the_canonical_core_vehicle_contract():
    assert (
        manifest_module.RESOLVED_VEHICLE_CONTRACT
        is RESOLVED_VEHICLE_PARAMETERS
    )


@pytest.mark.parametrize("mode", ["fixed", "adaptive"])
def test_rhp_controller_payload_is_bounded_to_shadow_authority(mode):
    spec = ProcessSpec.from_dict(
        {
            "name": "controller",
            "role": "controller",
            "argv": [
                "ros2",
                "run",
                "vda_rhp_planner",
                "vda_rhp_controller",
                "--ros-args",
                "-p",
                "output_topic:=/drive_vda_shadow",
                "-p",
                "vehicle_contract_path:=/tmp/vehicle.yaml",
                "-p",
                "mode:={}".format(mode),
                "-p",
                "maximum_speed_mps:=1.0",
                "-p",
                "minimum_segments:=3",
                "-p",
                "minimum_remaining_distance_m:=0.35",
                "-p",
                "boundary_position_half_window_points:=2",
                "-p",
                "adaptive_minimum_committed_progress:=0.30",
            ],
            "startup_timeout_s": 10.0,
            "shutdown_timeout_s": 5.0,
            "required": True,
        }
    )

    assert spec.role == "controller"
    assert ros_parameters(spec.argv)["output_topic"] == "/drive_vda_shadow"
    assert (
        ros_parameters(spec.argv)["boundary_position_half_window_points"]
        == "2"
    )
    assert ros_parameters(spec.argv)["minimum_segments"] == "3"
    assert (
        ros_parameters(spec.argv)["adaptive_minimum_committed_progress"]
        == "0.30"
    )
    assert (
        ros_parameters(spec.argv)["minimum_remaining_distance_m"]
        == "0.35"
    )


@pytest.mark.parametrize(
    "parameter,error",
    [
        ("output_topic:=/drive_sim", "output_topic"),
        ("vehicle_contract_path:=relative.yaml", "absolute"),
        ("mode:=unknown", "mode"),
        ("maximum_speed_mps:=5.1", "safety limit"),
        ("minimum_segments:=0", "minimum_segments.*positive"),
        ("minimum_segments:=4.0", "minimum_segments.*integer"),
        (
            "minimum_remaining_distance_m:=0.14",
            "minimum_remaining_distance_m.*safety floor",
        ),
        (
            "boundary_position_half_window_points:=0",
            "boundary_position_half_window_points.*positive",
        ),
        (
            "boundary_position_half_window_points:=2.0",
            "boundary_position_half_window_points.*integer",
        ),
        (
            "adaptive_minimum_committed_progress:=0.325",
            "committed progress.*pre-handoff",
        ),
        (
            "adaptive_minimum_committed_progress:=-0.1",
            "committed progress.*pre-handoff",
        ),
    ],
)
def test_rhp_controller_payload_rejects_unsafe_overrides(parameter, error):
    parameters = [
        "output_topic:=/drive_vda_shadow",
        "vehicle_contract_path:=/tmp/vehicle.yaml",
        "mode:=fixed",
        "maximum_speed_mps:=1.0",
    ]
    name = parameter.split(":=", 1)[0]
    parameters = [
        parameter if item.startswith(name + ":=") else item
        for item in parameters
    ]
    if not any(item.startswith(name + ":=") for item in parameters):
        parameters.append(parameter)
    argv = ["ros2", "run", "vda_rhp_planner", "vda_rhp_controller", "--ros-args"]
    for item in parameters:
        argv.extend(["-p", item])

    with pytest.raises(ValueError, match=error):
        ProcessSpec.from_dict(
            {
                "name": "controller",
                "role": "controller",
                "argv": argv,
                "startup_timeout_s": 10.0,
                "shutdown_timeout_s": 5.0,
                "required": True,
            }
        )


def valid_manifest():
    return {
        "case_id": "spielberg_shadow",
        "run_id": "foundation_smoke",
        "method": "zero_command",
        "track": "spielberg",
        "seed": 1,
        "ros_domain_id": 140,
        "vehicle_ros_domain_id": 10,
        "ros_localhost_only": True,
        "duration_s": 30.0,
        "bridge_drive_topic": "/drive_sim",
        "planner_drive_topic": "/drive_vda_shadow",
        "auto_reset_on_collision": False,
        "relay_enabled": False,
        **RESOLVED_VEHICLE_CONTRACT,
        "topics": [
            "/scan",
            "/odom",
            "/drive_vda_shadow",
            "/f1tenth_gym/experiment_status",
            "/vda_benchmark/ground_truth/odom",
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
                ],
                "environment": {"BRIDGE_MODE": "benchmark"},
                "startup_timeout_s": 15.0,
                "shutdown_timeout_s": 5.0,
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
                "startup_timeout_s": 10.0,
                "shutdown_timeout_s": 5.0,
                "required": True,
            },
        ],
    }


def test_manifest_rejects_vehicle_domain_and_real_drive_topic():
    data = valid_manifest()
    data["ros_domain_id"] = data["vehicle_ros_domain_id"]
    data["planner_drive_topic"] = "/drive"
    with pytest.raises(ValueError):
        CaseManifest.from_dict(data)


def test_manifest_rejects_collision_auto_reset():
    data = valid_manifest()
    data["auto_reset_on_collision"] = True
    with pytest.raises(ValueError, match="auto_reset"):
        CaseManifest.from_dict(data)


def test_manifest_requires_localhost_isolation_and_bounded_processes():
    data = valid_manifest()
    data["ros_localhost_only"] = False
    data["processes"][0]["startup_timeout_s"] = 0.0
    with pytest.raises(ValueError):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize("domain_id", [119, 180, -1, True, "140"])
def test_manifest_rejects_domain_outside_reserved_integer_range(domain_id):
    data = valid_manifest()
    data["ros_domain_id"] = domain_id
    with pytest.raises((TypeError, ValueError), match="ros_domain_id"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize("duration", [0.0, -1.0, float("inf"), "5.0", True])
def test_manifest_rejects_non_positive_or_non_numeric_duration(duration):
    data = valid_manifest()
    data["duration_s"] = duration
    with pytest.raises((TypeError, ValueError), match="duration_s"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize("endpoint", ["bridge_drive_topic", "planner_drive_topic"])
def test_manifest_rejects_public_drive_as_either_private_endpoint(endpoint):
    data = valid_manifest()
    data[endpoint] = "/drive"
    with pytest.raises(ValueError, match="private"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "endpoint, alias",
    [
        ("bridge_drive_topic", "/alternate_sim_drive"),
        ("planner_drive_topic", "/alternate_shadow_drive"),
    ],
)
def test_manifest_requires_exact_private_drive_endpoints(endpoint, alias):
    data = valid_manifest()
    original = data[endpoint]
    data[endpoint] = alias
    if endpoint == "planner_drive_topic":
        data["topics"][data["topics"].index(original)] = alias
        data["processes"][1]["argv"].extend(
            ["--ros-args", "-p", "output_topic:={}".format(alias)]
        )
    else:
        append_ros_parameter(
            data["processes"][0]["argv"],
            "drive_topic:={}".format(alias),
        )

    with pytest.raises(ValueError, match="must equal"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "missing_topic",
    ["/scan", "/odom", "/drive_vda_shadow", "/f1tenth_gym/experiment_status"],
)
def test_manifest_requires_evidence_and_private_command_topics(missing_topic):
    data = valid_manifest()
    data["topics"].remove(missing_topic)
    with pytest.raises(ValueError, match="topics"):
        CaseManifest.from_dict(data)


def test_manifest_rejects_duplicate_process_names():
    data = valid_manifest()
    data["processes"][1]["name"] = "bridge"
    with pytest.raises(ValueError, match="duplicate"):
        CaseManifest.from_dict(data)


def test_manifest_relay_flag_and_role_require_exactly_one_owned_spec():
    data = valid_manifest()
    data["relay_enabled"] = True
    with pytest.raises(ValueError, match="exactly one.*relay"):
        CaseManifest.from_dict(data)

    data = valid_manifest()
    relay = dict(data["processes"][1])
    relay.update(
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
        }
    )
    data["processes"].append(relay)
    with pytest.raises(ValueError, match="relay_enabled"):
        CaseManifest.from_dict(data)

    data["relay_enabled"] = True
    data["processes"][-1]["argv"] = data["processes"][-1]["argv"][:-2]
    with pytest.raises(ValueError, match="relay.*output-topic"):
        CaseManifest.from_dict(data)


def test_process_role_cannot_disguise_relay_or_publish_to_bridge_before_guard():
    disguised = valid_manifest()
    disguised["processes"][1].update(
        {
            "role": "evaluator",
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
        }
    )
    with pytest.raises(ValueError, match="relay.*role"):
        CaseManifest.from_dict(disguised)

    direct_publisher = valid_manifest()
    direct_publisher["processes"][1]["argv"].extend(
        ["--ros-args", "-p", "output_topic:=/drive_sim"]
    )
    with pytest.raises(ValueError, match="bridge_drive_topic"):
        CaseManifest.from_dict(direct_publisher)

    wrong_relay_payload = valid_manifest()
    wrong_relay_payload["relay_enabled"] = True
    wrong_relay_payload["processes"][1]["role"] = "relay"
    with pytest.raises(ValueError, match="relay role.*relay payload"):
        CaseManifest.from_dict(wrong_relay_payload)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"role": "planner"}, "role"),
        ({"argv": []}, "argv"),
        ({"argv": ["bash", "-c", "true"]}, "executable"),
        ({"startup_timeout_s": 0.0}, "startup_timeout_s"),
        ({"shutdown_timeout_s": -1.0}, "shutdown_timeout_s"),
    ],
)
def test_process_specs_reject_unsafe_or_unbounded_values(change, expected):
    data = valid_manifest()
    data["processes"][0].update(change)
    with pytest.raises((TypeError, ValueError), match=expected):
        CaseManifest.from_dict(data)


def test_process_specs_reject_unapproved_ros_payloads_and_parameters():
    data = valid_manifest()
    data["processes"][0]["argv"] = ["ros2", "run", "unknown_pkg", "node"]
    with pytest.raises(ValueError, match="payload"):
        CaseManifest.from_dict(data)

    data = valid_manifest()
    append_ros_parameter(
        data["processes"][0]["argv"],
        "shell_command:=rm -rf /tmp/no",
    )
    with pytest.raises(ValueError, match="parameter"):
        CaseManifest.from_dict(data)

    data = valid_manifest()
    data["processes"][1]["argv"].append("--unexpected-application-argument")
    with pytest.raises(ValueError, match="argument"):
        CaseManifest.from_dict(data)

    data = valid_manifest()
    data["processes"][1]["argv"] = [
        "ros2",
        "bag",
        "record",
        "-o",
        "/tmp/bag",
        "--all",
    ]
    with pytest.raises(ValueError, match="bag.*topic"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "ros_tail",
    [
        ["--ros-args", "-r", "/drive_sim:=/drive"],
        ["--ros-args", "--remap", "/drive_sim:=/drive"],
        ["--ros-args", "--params-file", "/tmp/unsafe.yaml"],
        ["--ros-args", "--log-level", "debug"],
        ["--ros-args", "--ros-args"],
    ],
)
def test_internal_relay_rejects_remaps_unknown_ros_flags_and_duplicate_marker(
    ros_tail,
):
    data = valid_manifest()
    data["relay_enabled"] = True
    data["processes"].append(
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
            ]
            + ros_tail,
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": 1.0,
            "required": True,
        }
    )
    with pytest.raises(ValueError, match="ROS argument|--ros-args"):
        CaseManifest.from_dict(data)


def test_ros_parameters_before_marker_are_rejected_as_inert_configuration():
    data = valid_manifest()
    data["processes"][0]["argv"] = data["processes"][0]["argv"][:4] + [
        "-p",
        "benchmark_mode:=true",
    ]
    with pytest.raises(ValueError, match="before --ros-args"):
        CaseManifest.from_dict(data)


def test_relay_cannot_override_runner_owned_case_event_channel():
    data = valid_manifest()
    data["relay_enabled"] = True
    data["processes"].append(
        {
            "name": "relay",
            "role": "relay",
            "argv": [
                "ros2",
                "run",
                "vda_rhp_benchmark",
                "vda_rhp_run_case",
                "--relay",
                "--events-path",
                "/tmp/another-case/events.jsonl",
                "--input-topic",
                "/drive_vda_shadow",
                "--output-topic",
                "/drive_sim",
            ],
            "environment": {
                "VDA_RHP_EVENTS_PATH": "/tmp/another-case/events.jsonl"
            },
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": 1.0,
            "required": True,
        }
    )
    with pytest.raises(ValueError, match="event.*runner-owned|environment.*key"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "parameter",
    [
        "benchmark_mode:=maybe",
        "auto_reset_on_collision:=true",
        "command_timeout_s:=-1",
        "timestep:=0.01",
        "timestep:=nan",
        "drive_topic:=/drive",
        "map_base:=relative/map",
    ],
)
def test_bridge_safety_parameters_are_typed_and_fail_closed(parameter):
    data = valid_manifest()
    append_ros_parameter(data["processes"][0]["argv"], parameter)
    with pytest.raises(ValueError, match="parameter"):
        CaseManifest.from_dict(data)


def test_process_roles_are_the_five_registered_lifecycle_roles():
    assert PROCESS_ROLES == frozenset(
        {"simulator", "controller", "relay", "evaluator", "infrastructure"}
    )
    payloads = {
        "simulator": [
            "ros2",
            "run",
            "f1tenth_gym_ros_bridge",
            "f1tenth_gym_bridge",
        ],
        "controller": [
            "ros2",
            "run",
            "vda_rhp_benchmark",
            "vda_rhp_zero_command",
        ],
        "relay": [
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
        "evaluator": [
            "ros2",
            "run",
            "vda_rhp_benchmark",
            "vda_rhp_run_case",
            "--monitor",
            "--events-path",
            "/tmp/test-events.jsonl",
        ],
        "infrastructure": [
            "ros2",
            "bag",
            "record",
            "-o",
            "/tmp/test-bag",
            "/scan",
        ],
    }
    for role in sorted(PROCESS_ROLES):
        data = valid_manifest()
        data["processes"][0]["role"] = role
        if role != "simulator":
            data["processes"][0]["argv"] = payloads[role]
            for field in RESOLVED_VEHICLE_CONTRACT:
                del data[field]
        data["relay_enabled"] = role == "relay"
        assert CaseManifest.from_dict(data).processes[0].role == role


def test_manifest_method_is_proven_by_controller_executable_identity():
    data = valid_manifest()
    data["method"] = "reactive"
    data["processes"][1]["argv"].extend(
        ["--ros-args", "-p", "publish_rate_hz:=37"]
    )

    with pytest.raises(ValueError, match="controller executable identity"):
        CaseManifest.from_dict(data)


def test_manifest_and_processes_are_deep_immutable_snapshots():
    data = valid_manifest()
    manifest = CaseManifest.from_dict(data)

    data["topics"].append("/later")
    data["processes"][0]["argv"].append("later")
    data["processes"][0]["environment"]["BRIDGE_MODE"] = "mutated"
    assert "/later" not in manifest.topics
    assert "later" not in manifest.processes[0].argv
    assert manifest.processes[0].environment["BRIDGE_MODE"] == "benchmark"

    with pytest.raises(FrozenInstanceError):
        manifest.seed = 2
    with pytest.raises(FrozenInstanceError):
        manifest.processes[0].role = "relay"
    with pytest.raises(TypeError):
        manifest.processes[0].environment["NEW"] = "value"


def test_unknown_case_parameters_are_preserved_as_deep_immutable_provenance():
    data = valid_manifest()
    data["future_parameters"] = {"thresholds": [1, 2, {"enabled": True}]}
    manifest = CaseManifest.from_dict(data)
    data["future_parameters"]["thresholds"][2]["enabled"] = False
    assert manifest.extra["future_parameters"]["thresholds"][2]["enabled"] is True
    with pytest.raises(TypeError):
        manifest.extra["future_parameters"]["thresholds"][2]["enabled"] = False
    assert manifest.to_dict()["future_parameters"] == {
        "thresholds": [1, 2, {"enabled": True}]
    }


def test_child_environment_is_isolated_without_mutating_parent_or_process_mapping():
    data = valid_manifest()
    manifest = CaseManifest.from_dict(data)
    parent = {"ROS_DOMAIN_ID": "7", "ROS_LOCALHOST_ONLY": "0", "HOME": "/tmp/home"}
    original = dict(parent)
    child = manifest.child_environment(parent, manifest.processes[0])
    assert parent == original
    assert child["ROS_DOMAIN_ID"] == "140"
    assert child["ROS_LOCALHOST_ONLY"] == "1"
    assert child["HOME"] == "/tmp/home"
    assert child["BRIDGE_MODE"] == "benchmark"


def test_child_environment_inherits_only_explicit_ros_runtime_allowlist():
    parent = {
        "PATH": "/safe/bin",
        "HOME": "/safe/home",
        "ROS_DISTRO": "foxy",
        "AMENT_PREFIX_PATH": "/opt/ros/foxy",
        "PYTHONPATH": "/safe/python",
        "LD_LIBRARY_PATH": "/safe/lib",
        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
        "SECRET_TOKEN": "do-not-copy",
        "GITHUB_TOKEN": "also-do-not-copy",
        "UNRELATED_SETTING": "drop-me",
        "PIP_INDEX_URL": "https://user:password@example.invalid/simple",
    }
    child = derive_child_environment(parent, 140, 10, {"PROCESS_TAG": "bridge"})

    for key in (
        "PATH",
        "HOME",
        "ROS_DISTRO",
        "AMENT_PREFIX_PATH",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "RMW_IMPLEMENTATION",
        "PROCESS_TAG",
    ):
        assert key in child
    assert set(parent) - set(child) == {
        "SECRET_TOKEN",
        "GITHUB_TOKEN",
        "UNRELATED_SETTING",
        "PIP_INDEX_URL",
    }


@pytest.mark.parametrize(
    "key", ["SECRET_TOKEN", "GITHUB_TOKEN", "DB_PASSWORD", "PRIVATE_KEY"]
)
def test_manifest_process_environment_rejects_sensitive_keys(key):
    data = valid_manifest()
    data["processes"][0]["environment"][key] = "credential"
    with pytest.raises(ValueError, match="environment.*key"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "key",
    [
        "PATH",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "ROS_DOMAIN_ID",
        "ROS_LOCALHOST_ONLY",
        "ROS_DISCOVERY_SERVER",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "CYCLONEDDS_URI",
        "VDA_RHP_EVENTS_PATH",
    ],
)
def test_manifest_process_environment_cannot_override_execution_or_isolation(key):
    data = valid_manifest()
    data["processes"][0]["environment"][key] = "unsafe"
    with pytest.raises(ValueError, match="environment.*key"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "key",
    (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ),
)
def test_numerical_thread_environment_requires_single_thread(key):
    data = valid_manifest()
    data["processes"][0]["environment"][key] = "1"
    manifest = CaseManifest.from_dict(data)
    assert manifest.processes[0].environment[key] == "1"

    data["processes"][0]["environment"][key] = "2"
    with pytest.raises(ValueError, match="thread environment.*exactly 1"):
        CaseManifest.from_dict(data)


@pytest.mark.parametrize(
    "value",
    [
        "https://user:password@example.invalid/path",
        "https://example.invalid/path?token=super-secret",
        "https://example.invalid/path#password=super-secret",
    ],
)
def test_manifest_process_environment_rejects_credential_bearing_urls(value):
    data = valid_manifest()
    data["processes"][0]["environment"]["PROCESS_TAG"] = value
    with pytest.raises(ValueError, match="credential-bearing URL"):
        CaseManifest.from_dict(data)


def test_environment_builder_rejects_vehicle_domain_even_if_called_directly():
    with pytest.raises(ValueError, match="vehicle"):
        derive_child_environment({}, 10, 10, {})


def test_ros_node_argv_has_exactly_one_false_use_sim_time_parameter():
    absent = ("ros2", "run", "pkg", "node", "--ros-args", "-p", "answer:=42")
    normalized = normalize_ros_argv(absent)
    assert normalized[:-2] == absent
    assert normalized[-2:] == ("-p", "use_sim_time:=false")
    assert normalized.count("use_sim_time:=false") == 1

    duplicate = absent + ("-p", "use_sim_time:=false", "-p", "use_sim_time:=false")
    normalized_duplicate = normalize_ros_argv(duplicate)
    assert normalized_duplicate.count("use_sim_time:=false") == 1


def test_ros_node_argv_rejects_true_use_sim_time_and_preserves_tokens():
    argv = (
        "ros2",
        "run",
        "pkg with spaces",
        "node",
        "--ros-args",
        "-p",
        "label:=two words",
        "-p",
        "use_sim_time:=true",
    )
    with pytest.raises(ValueError, match="use_sim_time"):
        normalize_ros_argv(argv)

    safe = normalize_ros_argv(argv[:-2])
    assert safe[2] == "pkg with spaces"
    assert safe[6] == "label:=two words"
    assert isinstance(safe, tuple)


def test_non_node_ros_commands_are_not_given_node_parameters():
    recorder = ("ros2", "bag", "record", "/scan")
    assert normalize_ros_argv(recorder) == recorder


def recorder_process(argv):
    return ProcessSpec.from_dict(
        {
            "name": "recorder",
            "role": "infrastructure",
            "argv": argv,
            "startup_timeout_s": 1.0,
            "shutdown_timeout_s": 1.0,
            "required": True,
        }
    )


def test_bag_payload_accepts_exact_qos_contract_and_legacy_test_seam():
    exact = [
        "ros2",
        "bag",
        "record",
        "--qos-profile-overrides-path",
        "/tmp/rosbag_qos.yaml",
        "-o",
        "/tmp/bag/recording",
        "/scan",
        "/odom",
    ]
    assert recorder_process(exact).argv == tuple(exact)

    legacy = ["ros2", "bag", "record", "-o", "/tmp/test-bag", "/scan"]
    assert recorder_process(legacy).argv == tuple(legacy)


@pytest.mark.parametrize(
    "tail",
    [
        ["--qos-profile-overrides-path", "relative.yaml", "-o", "/tmp/bag", "/scan"],
        [
            "--qos-profile-overrides-path",
            "/tmp/qos.yaml",
            "--qos-profile-overrides-path",
            "/tmp/other.yaml",
            "-o",
            "/tmp/bag",
            "/scan",
        ],
        ["--qos-profile-overrides-path", "/tmp/qos.yaml", "-o", "/tmp/bag"],
        ["--qos-profile-overrides-path", "/tmp/qos.yaml", "-o", "/tmp/bag", "--all"],
        [
            "--qos-profile-overrides-path",
            "/tmp/qos.yaml",
            "-o",
            "/tmp/bag",
            "/scan",
            "--compression-mode",
        ],
        [
            "--qos-profile-overrides-path",
            "/tmp/qos.yaml",
            "-o",
            "/tmp/bag",
            "/scan",
            "/scan",
        ],
        ["-o", "relative-bag", "/scan"],
    ],
)
def test_bag_payload_rejects_unsafe_qos_output_options_or_topics(tail):
    with pytest.raises(ValueError, match="bag|qos|topic|output"):
        recorder_process(["ros2", "bag", "record", *tail])


@pytest.mark.parametrize(
    "change",
    [
        {"run_id": ""},
        {"method": None},
        {"track": ""},
        {"seed": None},
        {"ros_domain_id": 119},
        {"ros_domain_id": 180},
        {"vehicle_ros_domain_id": None},
        {"ros_domain_id": 140, "vehicle_ros_domain_id": 140},
        {"ros_localhost_only": False},
    ],
)
def test_host_options_reject_missing_identity_or_unsafe_isolation(change):
    options = {
        "run_id": "run",
        "method": "method",
        "track": "track",
        "seed": 1,
        "ros_domain_id": 140,
        "vehicle_ros_domain_id": 10,
        "ros_localhost_only": True,
    }
    options.update(change)
    with pytest.raises((TypeError, ValueError)):
        HostRunOptions.from_mapping(options)


def test_exact_spielberg_shadow_manifest_parses_to_plan_values():
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    manifest = CaseManifest.from_dict(raw)
    resolved = manifest.to_dict()
    resolved_vehicle_path = (
        PACKAGE_ROOT.parents[1]
        / "slash_navigation/vda_rhp_planner/config/vehicle.yaml"
    ).resolve()
    resolved_vehicle_sha256 = hashlib.sha256(
        resolved_vehicle_path.read_bytes()
    ).hexdigest()
    assert Path(resolved["vehicle_contract_path"]) == resolved_vehicle_path
    bridge = next(
        process
        for process in resolved["processes"]
        if process["role"] == "simulator"
    )
    assert (
        "vehicle_contract_path:={}".format(resolved_vehicle_path)
        in bridge["argv"]
    )
    assert (
        manifest.case_id,
        manifest.run_id,
        manifest.method,
        manifest.track,
        manifest.seed,
        manifest.ros_domain_id,
        manifest.vehicle_ros_domain_id,
        manifest.duration_s,
    ) == (
        "spielberg_shadow",
        "foundation_smoke",
        "zero_command",
        "spielberg",
        1,
        140,
        10,
        5.0,
    )
    assert manifest.bridge_drive_topic == "/drive_sim"
    assert manifest.planner_drive_topic == "/drive_vda_shadow"
    assert manifest.auto_reset_on_collision is False
    assert manifest.relay_enabled is False
    assert manifest.extra == {
        "map_base": "/home/jetson/sim_ws/src/f1tenth_gym_ros/maps/Spielberg_map",
        "map_yaml": (
            "/home/jetson/sim_ws/src/f1tenth_gym_ros/maps/Spielberg_map.yaml"
        ),
        "map_image": (
            "/home/jetson/sim_ws/src/f1tenth_gym_ros/maps/Spielberg_map.png"
        ),
        "centerline_csv": (
            "/home/jetson/SpaceRacing_win0711_hw/generated/spielberg/"
            "Spielberg_reftrack.csv"
        ),
        "benchmark_mode": True,
        "vehicle_contract_path": str(resolved_vehicle_path),
        "vehicle_contract_sha256": resolved_vehicle_sha256,
        "ground_truth_odom_topic": "/vda_benchmark/ground_truth/odom",
        "command_timeout_s": 0.20,
        **RESOLVED_VEHICLE_CONTRACT,
        "publish_path": False,
        "publish_markers": False,
        "publish_map": False,
    }
    assert [process.role for process in manifest.processes] == [
        "simulator",
        "controller",
    ]
    assert all(
        process.argv.count("use_sim_time:=false") == 1
        for process in manifest.processes
    )
    assert manifest.topics == (
        "/scan",
        "/odom",
        "/drive_vda_shadow",
        "/f1tenth_gym/experiment_status",
        "/vda_benchmark/ground_truth/odom",
    )


def test_shipped_vehicle_binding_uses_one_portable_authority_and_real_digest():
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    vehicle_path = (
        PACKAGE_ROOT.parents[1]
        / "slash_navigation/vda_rhp_planner/config/vehicle.yaml"
    ).resolve()
    digest = hashlib.sha256(vehicle_path.read_bytes()).hexdigest()
    bridge = next(
        process
        for process in raw["processes"]
        if process["role"] == "simulator"
    )
    parameters = ros_parameters(bridge["argv"])

    assert raw["vehicle_contract_path"] == (
        "package://vda_rhp_planner/config/vehicle.yaml"
    )
    assert parameters["vehicle_contract_path"] == raw["vehicle_contract_path"]
    assert raw["vehicle_contract_sha256"] == digest
    assert parameters["vehicle_contract_sha256"] == digest
    assert vehicle_path.is_file()
    assert not vehicle_path.is_symlink()


def test_package_vehicle_uri_resolves_from_an_installed_share(
    tmp_path, monkeypatch
):
    package_share = tmp_path / "share/vda_rhp_planner"
    installed_vehicle = package_share / "config/vehicle.yaml"
    installed_vehicle.parent.mkdir(parents=True)
    source_vehicle = (
        PACKAGE_ROOT.parents[1]
        / "slash_navigation/vda_rhp_planner/config/vehicle.yaml"
    )
    installed_vehicle.write_bytes(source_vehicle.read_bytes())
    monkeypatch.setattr(
        manifest_module,
        "__file__",
        str(tmp_path / "site-packages/vda_rhp_benchmark/manifest.py"),
    )
    monkeypatch.setattr(
        "ament_index_python.packages.get_package_share_directory",
        lambda package: str(package_share),
    )

    resolved = resolve_package_resource_uri(
        "package://vda_rhp_planner/config/vehicle.yaml"
    )

    assert Path(resolved) == installed_vehicle.resolve()


def test_source_vehicle_uri_does_not_depend_on_an_ambient_ament_overlay(
    monkeypatch,
):
    monkeypatch.setattr(
        "ament_index_python.packages.get_package_share_directory",
        lambda package: pytest.fail(
            "source resolution consulted the ambient overlay for {}".format(
                package
            )
        ),
    )

    resolved = resolve_package_resource_uri(
        "package://vda_rhp_planner/config/vehicle.yaml"
    )

    assert Path(resolved) == (
        PACKAGE_ROOT.parents[1]
        / "slash_navigation/vda_rhp_planner/config/vehicle.yaml"
    ).resolve()


@pytest.mark.parametrize(
    "uri",
    (
        "package://vda_rhp_planner/../vehicle.yaml",
        "package://vda_rhp_planner/config/../../vehicle.yaml",
        "package:///config/vehicle.yaml",
    ),
)
def test_package_vehicle_uri_rejects_invalid_or_traversing_resources(uri):
    with pytest.raises(ValueError, match="invalid package resource URI"):
        resolve_package_resource_uri(uri)


@pytest.mark.parametrize(
    "field", ("vehicle_contract_path", "vehicle_contract_sha256")
)
def test_production_manifest_requires_vehicle_contract_binding(field):
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    del raw[field]

    with pytest.raises(ValueError, match="vehicle contract.*binding|{}".format(field)):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize(
    "field", ("vehicle_contract_path", "vehicle_contract_sha256")
)
def test_production_bridge_binding_must_match_manifest(field):
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    bridge = next(
        process for process in raw["processes"] if process["role"] == "simulator"
    )
    index = bridge_parameter_index(bridge["argv"], field)
    bridge["argv"][index] = "{}:={}".format(
        field,
        "/tmp/forged.yaml" if field.endswith("path") else "0" * 64,
    )

    with pytest.raises(ValueError, match="{}.*disagrees".format(field)):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize("field", sorted(RESOLVED_VEHICLE_CONTRACT))
def test_production_manifest_requires_every_vehicle_contract_field(field):
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    del raw[field]

    with pytest.raises(ValueError, match="vehicle contract.*{}".format(field)):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize("field", sorted(RESOLVED_VEHICLE_CONTRACT))
def test_production_manifest_rejects_vehicle_contract_value_drift(field):
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw[field] = RESOLVED_VEHICLE_CONTRACT[field] + 0.01

    with pytest.raises(ValueError, match="vehicle contract.*{}".format(field)):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize("field", sorted(RESOLVED_VEHICLE_CONTRACT))
def test_production_bridge_must_pass_every_vehicle_contract_field(field):
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    bridge = next(
        process
        for process in raw["processes"]
        if process["role"] == "simulator"
    )
    index = bridge_parameter_index(bridge["argv"], field)
    del bridge["argv"][index - 1:index + 1]

    with pytest.raises(ValueError, match="vehicle contract.*{}".format(field)):
        CaseManifest.from_dict(raw)


@pytest.mark.parametrize("field", sorted(RESOLVED_VEHICLE_CONTRACT))
def test_production_bridge_rejects_vehicle_parameter_drift(field):
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    bridge = next(
        process
        for process in raw["processes"]
        if process["role"] == "simulator"
    )
    index = bridge_parameter_index(bridge["argv"], field)
    bridge["argv"][index] = "{}:={}".format(
        field, RESOLVED_VEHICLE_CONTRACT[field] + 0.01
    )

    with pytest.raises(ValueError, match="vehicle contract.*{}".format(field)):
        CaseManifest.from_dict(raw)


def test_bridge_cannot_remove_both_copies_of_the_vehicle_contract():
    path = PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    bridge = next(
        process
        for process in raw["processes"]
        if process["role"] == "simulator"
    )
    for field in RESOLVED_VEHICLE_CONTRACT:
        del raw[field]
        index = bridge_parameter_index(bridge["argv"], field)
        del bridge["argv"][index - 1:index + 1]

    with pytest.raises(ValueError, match="vehicle contract.*missing"):
        CaseManifest.from_dict(raw)
