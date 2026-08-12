import re
import shlex
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

MESSAGE_CONTRACTS = (
    (
        "CorridorSample.msg",
        (
            "uint8 SOURCE_CURRENT_SCAN=0",
            "uint8 SOURCE_TRANSFORMED_HISTORY=1",
            "uint8 SOURCE_INFERRED_BOUNDARY=2",
            "float32 s_m",
            "geometry_msgs/Point32 center",
            "geometry_msgs/Point32 left_point",
            "geometry_msgs/Point32 right_point",
            "float32 left_width_m",
            "float32 right_width_m",
            "float32 left_confidence",
            "float32 right_confidence",
            "uint8 left_source",
            "uint8 right_source",
            "float32 left_age_s",
            "float32 right_age_s",
            "float32 left_odom_distance_m",
            "float32 right_odom_distance_m",
            "uint32 left_support_count",
            "uint32 right_support_count",
        ),
    ),
    (
        "TemporalCorridor.msg",
        (
            "std_msgs/Header header",
            "uint8 OBSERVATION_NONE=0",
            "uint8 OBSERVATION_LEFT=1",
            "uint8 OBSERVATION_RIGHT=2",
            "uint8 OBSERVATION_BOTH=3",
            "CorridorSample[] samples",
            "float32 trusted_horizon_m",
            "float32 minimum_confidence",
            "uint8 current_observation",
            "bool continuous",
            "bool odom_degraded",
            "uint32 history_segment_count",
            "bool left_directly_observed",
            "bool right_directly_observed",
        ),
    ),
    (
        "PlannerDebug.msg",
        (
            "std_msgs/Header header",
            "uint8 MODE_NORMAL=0",
            "uint8 MODE_VISIBILITY_LIMITED=1",
            "uint8 MODE_ODOM_DEGRADED=2",
            "uint8 MODE_DEADLINE_FALLBACK=3",
            "uint8 MODE_NO_FEASIBLE_TRAJECTORY=4",
            "uint8 MODE_EMERGENCY_BRAKE=5",
            "string method_variant",
            "uint8 TRACKER_GEOMETRIC=0",
            "uint8 TRACKER_OSQP_MPC=1",
            "uint8 tracker_backend",
            "uint8 mode",
            "string failure_reason",
            "uint32 candidate_total",
            "uint32 candidate_feasible",
            "bool committed_valid",
            "bool fallback",
            "bool emergency_brake",
            "bool no_feasible_trajectory",
            "bool trajectory_switched",
            "bool trusted_horizon_violated",
            "float32 trusted_horizon_m",
            "float32 committed_remaining_m",
            "float32 minimum_clearance_m",
            "float32 minimum_ttc_s",
            "float32 max_abs_curvature_inv_m",
            "float32 max_abs_curvature_rate_inv_m2",
            "float32 visibility_speed_limit_mps",
            "float32 curvature_speed_limit_mps",
            "float32 remaining_length_speed_limit_mps",
            "float32 ttc_speed_limit_mps",
            "float32 steering_rate_speed_limit_mps",
            "float32 hardware_speed_limit_mps",
            "float32 selected_speed_limit_mps",
            "float32 command_speed_mps",
            "float32 command_steering_rad",
            "float32 tracking_lateral_error_m",
            "float32 tracking_heading_error_rad",
            "uint32 history_conflict_count",
            "uint32 history_rejection_count",
            "uint32 trajectory_switch_count",
            "uint32 steering_limit_violation_count",
            "uint32 curvature_limit_violation_count",
            "uint32 curvature_rate_limit_violation_count",
            "uint32 speed_limit_violation_count",
            "uint32 limit_violation_count",
            "string tracker_backend_identity",
            "bool commit_reused",
            "string commit_reason",
            "float32 commit_progress",
            "float32 commit_displacement_m",
            "float32 commit_discontinuity_m",
            "bool adaptive_enabled",
            "bool adaptive_evaluated",
            "bool adaptive_consistency_valid",
            "float32 adaptive_consistency",
            "bool adaptive_triggered",
            "uint32 adaptive_consecutive",
            "float32 adaptive_hold_elapsed_s",
            "bool adaptive_hold_satisfied",
            "bool mpc_attempted",
            "bool mpc_success",
            "string mpc_status",
            "bool mpc_deadline_missed",
            "bool mpc_workspace_reused",
            "bool tracking_error_valid",
            "bool minimum_clearance_valid",
        ),
    ),
    (
        "PlannerProfiling.msg",
        (
            "std_msgs/Header header",
            "uint64 frame_sequence",
            "builtin_interfaces/Time scan_stamp",
            "builtin_interfaces/Time odom_stamp",
            "float32 scan_age_ms",
            "float32 odom_age_ms",
            "float32 predicted_e2e_delay_ms",
            "float32 e2e_delay_ms",
            "float32 sensor_pipeline_ms",
            "bool perception_breakdown_valid",
            "float32 ground_segmentation_ms",
            "float32 pointcloud_to_scan_ms",
            "float32 ros_transport_ms",
            "float32 corridor_ms",
            "float32 tier0_ms",
            "float32 tier1_ms",
            "float32 tier2_ms",
            "float32 tier3_ms",
            "float32 tier4_ms",
            "float32 planning_ms",
            "float32 tracking_ms",
            "float32 command_transport_ms",
            "float32 actuator_response_ms",
            "float32 total_ms",
            "float32 deadline_ms",
            "uint8 highest_completed_tier",
            "bool deadline_missed",
            "uint32 dropped_scan_count",
            "uint32 dropped_odom_count",
            "uint32 invalid_scan_count",
            "uint32 invalid_odom_count",
            "uint8 planner_queue_depth",
            "float32 utility_per_compute_ms",
            "float32 age_pressure",
            "float32 delay_pressure",
            "float32 braking_pressure",
            "uint32 allocated_candidate_count",
            "float32 allocated_corridor_history_ms",
            "float32 mpc_solve_ms",
            "bool scan_stamp_valid",
            "bool odom_stamp_valid",
        ),
    ),
    (
        "ExperimentStatus.msg",
        (
            "std_msgs/Header header",
            "bool collision",
            "uint32 collision_count",
            "uint32 reset_count",
            "float32 progress_m",
            "uint32 lap_count",
            "uint32 rejected_progress_jump_count",
            "float32 current_lap_time_s",
            "float32 last_lap_time_s",
            "uint64 sim_step",
            "float64 sim_time_s",
            "float64 wall_elapsed_s",
            "float32 real_time_factor",
            "builtin_interfaces/Time last_command_source_stamp",
            "bool command_transport_age_valid",
            "float32 command_transport_age_ms",
        ),
    ),
)

INTERFACE_DEPENDENCIES = (
    "builtin_interfaces",
    "geometry_msgs",
    "std_msgs",
)


def _normalized_contract_lines(path):
    lines = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        content = raw_line.split("#", 1)[0].strip()
        if content:
            lines.append(" ".join(content.split()))
    return tuple(lines)


def _cmake_without_comments(path):
    lines = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        lines.append(raw_line.split("#", 1)[0])
    return "\n".join(lines)


def _element_texts(root, tag):
    return tuple(" ".join((element.text or "").split())
                 for element in root.findall(tag))


@pytest.mark.parametrize(
    "filename,expected_lines",
    MESSAGE_CONTRACTS,
    ids=[contract[0] for contract in MESSAGE_CONTRACTS],
)
def test_serialized_message_contract_is_exact(filename, expected_lines):
    actual_lines = _normalized_contract_lines(ROOT / "msg" / filename)
    assert actual_lines == expected_lines


def test_cmake_registers_exact_interface_contract():
    source = _cmake_without_comments(ROOT / "CMakeLists.txt")
    interface_calls = re.findall(
        r"\brosidl_generate_interfaces\s*\((.*?)\)", source, re.DOTALL
    )
    assert len(interface_calls) == 1

    tokens = shlex.split(interface_calls[0])
    assert tokens.count("DEPENDENCIES") == 1
    dependencies_index = tokens.index("DEPENDENCIES")
    assert tokens[0] == "${PROJECT_NAME}"
    assert tuple(tokens[1:dependencies_index]) == tuple(
        "msg/{}".format(contract[0]) for contract in MESSAGE_CONTRACTS
    )
    assert tuple(tokens[dependencies_index + 1:]) == INTERFACE_DEPENDENCIES

    find_package_calls = re.findall(
        r"\bfind_package\s*\((.*?)\)", source, re.DOTALL
    )
    assert tuple(tuple(shlex.split(call)) for call in find_package_calls) == (
        ("ament_cmake", "REQUIRED"),
        ("builtin_interfaces", "REQUIRED"),
        ("geometry_msgs", "REQUIRED"),
        ("rosidl_default_generators", "REQUIRED"),
        ("std_msgs", "REQUIRED"),
    )


def test_package_xml_declares_exact_interface_dependencies():
    root = ElementTree.parse(str(ROOT / "package.xml")).getroot()

    assert _element_texts(root, "buildtool_depend") == (
        "ament_cmake",
        "rosidl_default_generators",
    )
    assert _element_texts(root, "build_depend") == INTERFACE_DEPENDENCIES
    assert _element_texts(root, "exec_depend") == (
        "builtin_interfaces",
        "geometry_msgs",
        "rosidl_default_runtime",
        "std_msgs",
    )
    assert _element_texts(root, "member_of_group") == (
        "rosidl_interface_packages",
    )
