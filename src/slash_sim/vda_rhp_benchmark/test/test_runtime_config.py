import hashlib
from dataclasses import replace
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError
import pytest
import yaml

from vda_rhp_core.vehicle_contract import load_vehicle_contract

from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
    resolve_config_path,
    validate_gate_set_vehicle_contract,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VEHICLE_CONFIG = (
    PACKAGE_ROOT.parents[1]
    / "slash_navigation/vda_rhp_planner/config/vehicle.yaml"
)

ZERO_COMMAND_TOPICS = (
    ("/scan", "sensor_msgs/msg/LaserScan"),
    ("/odom", "nav_msgs/msg/Odometry"),
    ("/drive_vda_shadow", "ackermann_msgs/msg/AckermannDriveStamped"),
    (
        "/f1tenth_gym/experiment_status",
        "vda_rhp_msgs/msg/ExperimentStatus",
    ),
    ("/vda_benchmark/ground_truth/odom", "nav_msgs/msg/Odometry"),
)
RHP_2025_FUNCTIONAL_TOPICS = ZERO_COMMAND_TOPICS + (
    ("/vda_rhp/planner_debug", "vda_rhp_msgs/msg/PlannerDebug"),
    ("/vda_rhp/planner_profiling", "vda_rhp_msgs/msg/PlannerProfiling"),
    ("/vda_rhp/committed_trajectory", "nav_msgs/msg/Path"),
)
VDA_RHP_FULL_TOPICS = RHP_2025_FUNCTIONAL_TOPICS + (
    ("/vda_rhp/temporal_corridor", "vda_rhp_msgs/msg/TemporalCorridor"),
)
MAPLESS_RH_CONTINUOUS_TOPICS = ZERO_COMMAND_TOPICS + (
    (
        "/battle_fast2/adaptive_speed_debug",
        "std_msgs/msg/Float32MultiArray",
    ),
    ("/mapless_rh/continuous_state", "std_msgs/msg/Float32MultiArray"),
)
METHOD_TOPICS = {
    "battle_fast2_download_baseline": ZERO_COMMAND_TOPICS,
    "mapless_rh_highspeed_hybrid": ZERO_COMMAND_TOPICS,
    "mapless_rh_highspeed_hybrid_fresh": ZERO_COMMAND_TOPICS,
    "mapless_rh_continuous_v8": MAPLESS_RH_CONTINUOUS_TOPICS,
    "zero_command": ZERO_COMMAND_TOPICS,
    "rhp_2025_functional": RHP_2025_FUNCTIONAL_TOPICS,
    "vda_rhp_full": VDA_RHP_FULL_TOPICS,
}


def gate_signature(gates):
    return tuple(
        (
            gate.name,
            gate.minimum,
            gate.maximum,
            gate.required,
            gate.minimum_inclusive,
            gate.maximum_inclusive,
        )
        for gate in gates.metric_gates
    )


FOUNDATION_GATE_SIGNATURE = (
    ("minimum_clearance_m", 0.43, None, True, True, True),
)
FUTURE_GATE_SIGNATURE = (
    (
        "adaptive_consistency_valid_rate",
        0.80,
        None,
        False,
        True,
        True,
    ),
    ("adaptive_evaluation_rate", 0.80, None, False, True, True),
    ("adaptive_switch_rate", 0.001, None, False, True, True),
    ("adaptive_trigger_rate", 0.001, None, False, True, True),
    (
        "adaptive_trigger_to_switch_success_rate",
        1.0,
        None,
        False,
        True,
        True,
    ),
    ("candidate_feasible_rate", 0.90, None, True, True, True),
    (
        "commit_handoff_discontinuity_p95_m",
        None,
        0.10,
        True,
        True,
        True,
    ),
    ("committed_coverage", 0.95, None, True, True, True),
    ("deadline_miss_rate", None, 0.01, True, True, False),
    ("emergency_brake_rate", None, 0.02, True, True, True),
    ("fallback_rate", None, 0.05, True, True, True),
    ("lateral_error_rms_m", None, 0.08, True, True, True),
    ("minimum_clearance_m", 0.43, None, True, True, True),
    (
        "mpc_internal_deadline_miss_rate",
        None,
        0.01,
        True,
        True,
        False,
    ),
    ("mpc_solve_p95_s", None, 0.125, True, True, False),
    ("mpc_success_rate", 0.95, None, True, True, True),
    ("odom_age_slope_s_per_s", -0.01, 0.01, True, True, True),
    ("scan_age_slope_s_per_s", -0.01, 0.01, True, True, True),
    ("tracking_error_valid_rate", 0.95, None, True, True, True),
)


@pytest.mark.parametrize("method", tuple(METHOD_TOPICS))
def test_gate_clearance_is_bound_to_the_vehicle_contract(method):
    contract = load_vehicle_contract(
        VEHICLE_CONFIG,
        expected_sha256=hashlib.sha256(VEHICLE_CONFIG.read_bytes()).hexdigest(),
    )
    gates = load_gate_set(method, dict(METHOD_TOPICS[method]))

    validate_gate_set_vehicle_contract(gates, contract)

    with pytest.raises(ValueError, match="clearance.*vehicle contract"):
        validate_gate_set_vehicle_contract(
            gates,
            replace(contract, minimum_footprint_clearance_m=0.44),
        )


def test_config_resolver_prefers_registered_ament_share(tmp_path):
    share = tmp_path / "install/share/vda_rhp_benchmark"
    config = share / "config/rosbag_qos.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("/scan: {}\n", encoding="utf-8")

    resolved = resolve_config_path(
        "rosbag_qos.yaml",
        share_resolver=lambda package_name: str(share),
    )

    assert resolved == config.resolve()
    assert resolved.is_file()


def test_config_resolver_falls_back_to_source_only_when_package_is_unregistered():
    def package_not_found(package_name):
        raise PackageNotFoundError(package_name)

    resolved = resolve_config_path(
        "bag_topics.yaml",
        share_resolver=package_not_found,
    )

    assert resolved == (PACKAGE_ROOT / "config/bag_topics.yaml").resolve()
    assert resolved.is_file()


def test_registered_share_with_missing_config_fails_closed(tmp_path):
    share = tmp_path / "install/share/vda_rhp_benchmark"
    share.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="rosbag_qos.yaml"):
        resolve_config_path(
            "rosbag_qos.yaml",
            share_resolver=lambda package_name: str(share),
        )


def test_config_resolver_rejects_relative_registered_share():
    with pytest.raises(ValueError, match="share.*absolute"):
        resolve_config_path(
            "rosbag_qos.yaml",
            share_resolver=lambda package_name: "relative/install/share",
        )


def test_config_resolver_propagates_unexpected_ament_errors():
    def broken_index(package_name):
        raise RuntimeError("ament index is unreadable")

    with pytest.raises(RuntimeError, match="ament index is unreadable"):
        resolve_config_path("rosbag_qos.yaml", share_resolver=broken_index)


@pytest.mark.parametrize(
    "name",
    [
        "/tmp/rosbag_qos.yaml",
        "../rosbag_qos.yaml",
        "config/rosbag_qos.yaml",
        "unknown.yaml",
        "",
        None,
    ],
)
def test_config_resolver_rejects_unsafe_or_unknown_names(name):
    with pytest.raises((TypeError, ValueError), match="config"):
        resolve_config_path(name, share_resolver=lambda package_name: "/unused")


def test_method_topic_profile_is_ordered_typed_and_fails_on_unknown_method():
    profile = load_method_topic_profile(
        "zero_command",
        share_resolver=lambda package_name: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == ZERO_COMMAND_TOPICS
    with pytest.raises(ValueError, match="unknown.*method"):
        load_method_topic_profile(
            "not_registered",
            share_resolver=lambda package_name: str(PACKAGE_ROOT),
        )


@pytest.mark.parametrize("contents", ["null\n", "- not\n- a\n- mapping\n"])
def test_method_topic_profile_rejects_non_mapping_yaml(tmp_path, contents):
    share = tmp_path / "install/share/vda_rhp_benchmark"
    config = share / "config/bag_topics.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="bag topic config"):
        load_method_topic_profile(
            "zero_command",
            share_resolver=lambda package_name: str(share),
        )


def test_method_topic_profile_rejects_boolean_schema_version(tmp_path):
    share = tmp_path / "install/share/vda_rhp_benchmark"
    config = share / "config/bag_topics.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "version: true\nmethods:\n  zero_command:\n    /scan: sensor_msgs/msg/LaserScan\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="version 1"):
        load_method_topic_profile(
            "zero_command",
            share_resolver=lambda package_name: str(share),
        )


def test_method_topic_profile_rejects_relative_injected_config_path():
    with pytest.raises(ValueError, match="config path.*absolute"):
        load_method_topic_profile(
            "zero_command",
            config_path=Path("relative/bag_topics.yaml"),
        )


def test_method_topic_profile_is_parsed_from_the_expected_digest(tmp_path):
    config = tmp_path / "bag_topics.yaml"
    config.write_bytes((PACKAGE_ROOT / "config/bag_topics.yaml").read_bytes())
    expected = hashlib.sha256(config.read_bytes()).hexdigest()

    profile = load_method_topic_profile(
        "zero_command", config_path=config, expected_sha256=expected
    )
    assert tuple(profile.items()) == ZERO_COMMAND_TOPICS

    config.write_bytes(config.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="changed while binding"):
        load_method_topic_profile(
            "zero_command", config_path=config, expected_sha256=expected
        )


@pytest.mark.parametrize("method", tuple(METHOD_TOPICS))
def test_every_known_method_topic_profile_matches_code_authority(method):
    profile = load_method_topic_profile(
        method,
        share_resolver=lambda package_name: str(PACKAGE_ROOT),
    )

    assert tuple(profile.items()) == METHOD_TOPICS[method]


@pytest.mark.parametrize("method", tuple(METHOD_TOPICS))
@pytest.mark.parametrize(
    "mutation",
    ("remove", "wrong_type", "reorder", "add_topic", "add_method"),
)
def test_method_topic_profile_rejects_self_authorized_drift(
    tmp_path, method, mutation
):
    data = yaml.safe_load((PACKAGE_ROOT / "config/bag_topics.yaml").read_text())
    profile = data["methods"][method]
    if mutation == "remove":
        profile.pop(next(reversed(profile)))
    elif mutation == "wrong_type":
        profile[next(iter(profile))] = "std_msgs/msg/String"
    elif mutation == "reorder":
        data["methods"][method] = dict(reversed(tuple(profile.items())))
    elif mutation == "add_topic":
        profile["/unexpected_evidence"] = "std_msgs/msg/String"
    else:
        data["methods"]["unexpected_method"] = dict(profile)
    path = tmp_path / "bag_topics.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="topic profile.*authority"):
        load_method_topic_profile(
            method,
            config_path=path,
            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )


def test_gate_set_is_loaded_from_the_bound_gate_config():
    path = PACKAGE_ROOT / "config/gates.yaml"
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    gates = load_gate_set(
        "zero_command",
        dict(ZERO_COMMAND_TOPICS),
        config_path=path,
        expected_sha256=expected,
    )

    assert gates.method == "zero_command"
    assert gates.required_topics == ZERO_COMMAND_TOPICS
    assert gate_signature(gates) == FOUNDATION_GATE_SIGNATURE


def test_gate_set_digest_is_rechecked_while_loading(tmp_path):
    path = tmp_path / "gates.yaml"
    path.write_bytes((PACKAGE_ROOT / "config/gates.yaml").read_bytes())
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes() + b"\n# changed\n")

    with pytest.raises(ValueError, match="gate config changed"):
        load_gate_set(
            "zero_command",
            dict(ZERO_COMMAND_TOPICS),
            config_path=path,
            expected_sha256=expected,
        )


@pytest.mark.parametrize(
    "mutation",
    ("wrong_topic_profile", "missing_hard_gate", "duplicate_hard_gate", "reordered"),
)
def test_gate_set_rejects_semantically_forged_profile(tmp_path, mutation):
    data = yaml.safe_load((PACKAGE_ROOT / "config/gates.yaml").read_text())
    foundation = data["foundation"]
    if mutation == "wrong_topic_profile":
        foundation["required_topics_profile"] = "vda_rhp_full"
    elif mutation == "missing_hard_gate":
        foundation["hard_gates"].pop()
    elif mutation == "duplicate_hard_gate":
        foundation["hard_gates"][-1] = foundation["hard_gates"][0]
    else:
        foundation["hard_gates"].reverse()
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="gate profile"):
        load_gate_set(
            "zero_command",
            dict(ZERO_COMMAND_TOPICS),
            config_path=path,
            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )


@pytest.mark.parametrize(
    "method,expected_topics",
    (
        ("rhp_2025_functional", RHP_2025_FUNCTIONAL_TOPICS),
        ("vda_rhp_full", VDA_RHP_FULL_TOPICS),
    ),
)
def test_future_gate_methods_bind_the_full_metric_authority(
    method, expected_topics
):
    path = PACKAGE_ROOT / "config/gates.yaml"

    gates = load_gate_set(
        method,
        dict(expected_topics),
        config_path=path,
        expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )

    assert gates.method == method
    assert gates.required_topics == expected_topics
    assert gate_signature(gates) == FUTURE_GATE_SIGNATURE


@pytest.mark.parametrize(
    "profile_name,method,required_topics,mutation",
    (
        ("foundation", "zero_command", ZERO_COMMAND_TOPICS, "empty"),
        ("foundation", "zero_command", ZERO_COMMAND_TOPICS, "lower"),
        ("foundation", "zero_command", ZERO_COMMAND_TOPICS, "add"),
        ("foundation", "zero_command", ZERO_COMMAND_TOPICS, "required"),
        ("foundation", "zero_command", ZERO_COMMAND_TOPICS, "inclusive"),
        (
            "future_vda_rhp",
            "rhp_2025_functional",
            RHP_2025_FUNCTIONAL_TOPICS,
            "empty",
        ),
        (
            "future_vda_rhp",
            "rhp_2025_functional",
            RHP_2025_FUNCTIONAL_TOPICS,
            "lower",
        ),
        (
            "future_vda_rhp",
            "rhp_2025_functional",
            RHP_2025_FUNCTIONAL_TOPICS,
            "add",
        ),
        (
            "future_vda_rhp",
            "rhp_2025_functional",
            RHP_2025_FUNCTIONAL_TOPICS,
            "required",
        ),
        (
            "future_vda_rhp",
            "rhp_2025_functional",
            RHP_2025_FUNCTIONAL_TOPICS,
            "inclusive",
        ),
    ),
)
def test_gate_set_rejects_self_authorized_metric_drift(
    tmp_path, profile_name, method, required_topics, mutation
):
    data = yaml.safe_load((PACKAGE_ROOT / "config/gates.yaml").read_text())
    metrics = data[profile_name]["metrics"]
    if mutation == "empty":
        metrics.clear()
    elif mutation == "lower":
        metrics["minimum_clearance_m"]["minimum"] = 0.0
    elif mutation == "add":
        metrics["maximum_command_speed_mps"] = {
            "maximum": 1000.0,
            "required": False,
        }
    elif mutation == "required":
        metrics["minimum_clearance_m"]["required"] = False
    elif profile_name == "foundation":
        metrics["minimum_clearance_m"]["minimum_inclusive"] = False
    else:
        metrics["mpc_solve_p95_s"]["maximum_inclusive"] = True
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="metric authority"):
        load_gate_set(
            method,
            dict(required_topics),
            config_path=path,
            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )


@pytest.mark.parametrize("method", tuple(METHOD_TOPICS))
@pytest.mark.parametrize("mutation", ("remove", "reorder", "wrong_type", "add"))
def test_gate_set_rejects_noncanonical_method_topic_contract(
    method, mutation
):
    path = PACKAGE_ROOT / "config/gates.yaml"
    topics = dict(METHOD_TOPICS[method])
    if mutation == "remove":
        topics.pop(next(reversed(topics)))
    elif mutation == "reorder":
        topics = dict(reversed(tuple(topics.items())))
    elif mutation == "wrong_type":
        topics[next(iter(topics))] = "std_msgs/msg/String"
    else:
        topics["/unexpected_evidence"] = "std_msgs/msg/String"

    with pytest.raises(ValueError, match="method topic authority"):
        load_gate_set(
            method,
            topics,
            config_path=path,
            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
