import ast
from pathlib import Path

import pytest

from fullracing_bringup.hardware_contract import (
    CANDIDATE_TOPIC,
    CONTROLLER_OVERRIDES,
    CONTROL_SCAN_TOPIC,
    DEFAULT_MAX_SPEED_MPS,
    DEFAULT_STAGE,
    DEFAULT_TARGET,
    FORBIDDEN_EXACT_TOPICS,
    FORBIDDEN_EXECUTABLE_FRAGMENTS,
    FORMAL_CASE_FILENAME,
    GUARD_PARAMETERS,
    ISOLATED_GUARD_OUTPUT_TOPIC,
    LIVOX_PARAMETERS,
    LIVOX_POINTCLOUD2_TOPIC,
    POINTCLOUD_TO_SCAN_PARAMETERS,
    PROCESS_SPECS,
    RAW_SCAN_TOPIC,
    SCAN_POOL_PARAMETERS,
    ContractError,
    controller_parameters_from_formal_case,
    qualified_speed_profile,
    validate_static_contract,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
LAUNCH_PATH = PACKAGE_ROOT / "launch" / "hardware_shadow.launch.py"
GUARD_NODE_PATH = (
    PACKAGE_ROOT / "fullracing_bringup" / "hardware_guard_node.py"
)
FORMAL_CASE = (
    REPO_ROOT
    / "src"
    / "slash_sim"
    / "vda_rhp_benchmark"
    / "config"
    / "cases"
    / FORMAL_CASE_FILENAME
)


def all_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from all_strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from all_strings(item)
    elif isinstance(value, str):
        yield value


def test_static_contract_has_safe_hardware_shadow_defaults():
    assert validate_static_contract()
    assert (DEFAULT_TARGET, DEFAULT_STAGE) == ("hardware", "shadow")
    assert DEFAULT_MAX_SPEED_MPS == 1.20
    assert LIVOX_POINTCLOUD2_TOPIC == "/livox/lidar/pointcloud"
    assert LIVOX_PARAMETERS["xfer_format"] == 4
    assert LIVOX_PARAMETERS["publish_freq"] == 10.0
    assert POINTCLOUD_TO_SCAN_PARAMETERS["scan_time"] == 0.10
    assert POINTCLOUD_TO_SCAN_PARAMETERS["range_min"] == 0.05
    assert POINTCLOUD_TO_SCAN_PARAMETERS["min_height"] == -0.30
    assert POINTCLOUD_TO_SCAN_PARAMETERS["max_height"] == -0.05


def test_scan_candidate_and_guard_topics_are_exactly_isolated():
    assert SCAN_POOL_PARAMETERS["input_topic"] == RAW_SCAN_TOPIC
    assert SCAN_POOL_PARAMETERS["output_topic"] == CONTROL_SCAN_TOPIC
    assert CONTROLLER_OVERRIDES["scan_topic"] == CONTROL_SCAN_TOPIC
    assert CONTROLLER_OVERRIDES["shield_scan_topic"] == RAW_SCAN_TOPIC
    assert CONTROLLER_OVERRIDES["drive_topic"] == CANDIDATE_TOPIC
    assert CANDIDATE_TOPIC == "/drive_v9_shadow"
    assert GUARD_PARAMETERS["candidate_topic"] == CANDIDATE_TOPIC
    assert GUARD_PARAMETERS["scan_topic"] == RAW_SCAN_TOPIC
    assert GUARD_PARAMETERS["obstacle_scan_topic"] == CONTROL_SCAN_TOPIC
    assert GUARD_PARAMETERS["output_topic"] == ISOLATED_GUARD_OUTPUT_TOPIC
    assert ISOLATED_GUARD_OUTPUT_TOPIC == "/v5_hw/ackermann_cmd"
    assert GUARD_PARAMETERS["arming_enabled"] is False


def test_process_allowlist_contains_no_actuator_or_old_bringup_process():
    assert {role for role, _package, _executable in PROCESS_SPECS} == {
        "static_tf",
        "livox",
        "pointcloud_to_scan",
        "scan_pool",
        "controller",
        "joy",
        "guard",
    }
    for _role, package, executable in PROCESS_SPECS:
        description = "{} {}".format(package, executable).lower()
        assert not any(
            fragment in description
            for fragment in FORBIDDEN_EXECUTABLE_FRAGMENTS
        )
        assert package != "f1tenth_stack"


def test_no_contract_value_is_a_public_actuator_topic():
    values = tuple(
        all_strings(
            (
                LIVOX_PARAMETERS,
                POINTCLOUD_TO_SCAN_PARAMETERS,
                SCAN_POOL_PARAMETERS,
                CONTROLLER_OVERRIDES,
                GUARD_PARAMETERS,
            )
        )
    )
    assert not FORBIDDEN_EXACT_TOPICS.intersection(values)


@pytest.mark.parametrize(
    "raw,expected",
    (("0.30", 0.30), ("0.60", 0.60), ("1.20", 1.20), (1.2, 1.20)),
)
def test_only_qualified_hardware_speed_profiles_are_accepted(raw, expected):
    assert qualified_speed_profile(raw) == expected


@pytest.mark.parametrize("raw", ("0.31", "1.0", "1.21", "nan", "bad"))
def test_arbitrary_hardware_speed_profiles_are_rejected(raw):
    with pytest.raises(ContractError):
        qualified_speed_profile(raw)


def test_formal_controller_identity_is_verified_then_shadow_overrides_apply():
    parameters = controller_parameters_from_formal_case(FORMAL_CASE)
    assert parameters["drive_topic"] == CANDIDATE_TOPIC
    assert parameters["scan_topic"] == CONTROL_SCAN_TOPIC
    assert parameters["shield_scan_topic"] == RAW_SCAN_TOPIC
    assert parameters["command_steering_limit"] == 0.22
    assert parameters["hardware_steering_reverse_confirm_scans"] == 2
    assert parameters["hardware_side_obstacle_commitment_enabled"] is True
    assert parameters["hardware_side_sector_commitment_enabled"] is False
    assert parameters["hardware_side_positive_scan_angle_is_vehicle_left"] is False


def test_launch_ast_contains_only_declared_nodes_and_no_dynamic_process_include():
    tree = ast.parse(LAUNCH_PATH.read_text(encoding="utf-8"))
    identifiers = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    }
    assert "IncludeLaunchDescription" not in identifiers
    assert "ExecuteProcess" not in identifiers
    assert "TimerAction" not in identifiers

    node_pairs = []
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        if not isinstance(call.func, ast.Name) or call.func.id != "Node":
            continue
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        package = keywords.get("package")
        executable = keywords.get("executable")
        assert isinstance(package, ast.Constant) and isinstance(
            package.value, str
        )
        assert isinstance(executable, ast.Constant) and isinstance(
            executable.value, str
        )
        node_pairs.append((package.value, executable.value))

    assert node_pairs == [
        (package, executable)
        for _role, package, executable in PROCESS_SPECS
    ]


def test_launch_exposes_no_arm_or_actuation_argument():
    tree = ast.parse(LAUNCH_PATH.read_text(encoding="utf-8"))
    arguments = []
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        if not isinstance(call.func, ast.Name):
            continue
        if call.func.id != "DeclareLaunchArgument" or not call.args:
            continue
        assert isinstance(call.args[0], ast.Constant)
        arguments.append(call.args[0].value)
    assert arguments == ["target", "stage", "max_speed_mps"]
    assert not any("arm" in name or "actuat" in name for name in arguments)


def test_first_stage_guard_has_no_code_path_that_sets_armed_true():
    tree = ast.parse(GUARD_NODE_PATH.read_text(encoding="utf-8"))
    true_arm_assignments = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.value, ast.Constant) or node.value.value is not True:
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "_armed"
            ):
                true_arm_assignments.append(node)
    assert true_arm_assignments == []
    assert "arming_disabled_in_shadow_prearm_stage" in (
        GUARD_NODE_PATH.read_text(encoding="utf-8")
    )
