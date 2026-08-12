"""Pure, testable contract for the first hardware shadow/prearm stage.

This module deliberately imports neither :mod:`rclpy` nor ROS launch.  The
launch file consumes these constants only after validating the immutable v9
formal case, while unit tests can prove the topology without creating a node.
"""

import hashlib
from pathlib import Path

import yaml


DEFAULT_TARGET = "hardware"
DEFAULT_STAGE = "shadow"
DEFAULT_MAX_SPEED_MPS = 1.20
QUALIFIED_SPEED_PROFILES_MPS = (0.30, 0.60, 1.20)

FORMAL_CASE_FILENAME = "mco_mapless_rh_local_time_gain_lap.yaml"
FORMAL_CASE_SHA256 = (
    "7e02b7de457ad27c85c6527ee33d48d6e9b5e5645f80081eed912dc366a71036"
)
FORMAL_METHOD = "mapless_rh_local_time_gain_v9"
FORMAL_CONTROLLER_PREFIX = (
    "ros2",
    "run",
    "spaceracing_2026",
    "mapless_rh_local_time_gain",
)

CANDIDATE_TOPIC = "/drive_v9_shadow"
RAW_SCAN_TOPIC = "/scan_raw"
CONTROL_SCAN_TOPIC = "/scan_control_hw"
ISOLATED_GUARD_OUTPUT_TOPIC = "/v5_hw/ackermann_cmd"
LIVOX_POINTCLOUD2_TOPIC = "/livox/lidar/pointcloud"

FORBIDDEN_EXECUTABLE_FRAGMENTS = (
    "vesc",
    "ackermann_to_vesc",
    "joy_teleop",
    "drive_arbiter",
    "mux",
)
FORBIDDEN_EXACT_TOPICS = frozenset(
    (
        "/drive",
        "/commands/motor/speed",
        "/commands/servo/position",
        "/commands/motor/current",
        "/commands/motor/brake",
        "/commands/motor/duty_cycle",
        "/commands/motor/position",
        "ackermann_drive",
    )
)

# xfer_format=4 is required: /livox/lidar remains the Livox CustomMsg while
# the PointCloud2 consumed below is /livox/lidar/pointcloud.
LIVOX_PARAMETERS = {
    "xfer_format": 4,
    "multi_topic": 0,
    "data_src": 0,
    "publish_freq": 10.0,
    "output_data_type": 0,
    "frame_id": "livox_frame",
    "lvx_file_path": "",
    "cmdline_input_bd_code": "livox0000000001",
}

# These values are intentionally not inherited from the legacy
# pointcloud_to_laserscan launch.  In particular scan_time=0.10 satisfies the
# front-stop acquisition-time contract and range_min=0.05 does not erase the
# 0.40 m stop corridor.
POINTCLOUD_TO_SCAN_PARAMETERS = {
    "queue_size": 1,
    "min_height": -0.30,
    "max_height": -0.05,
    "angle_min": -3.14159,
    "angle_max": 3.14159,
    "angle_increment": 0.0043,
    "scan_time": 0.10,
    "range_min": 0.05,
    "range_max": 10.0,
    "use_inf": True,
    "inf_epsilon": 1.0,
}

SCAN_POOL_PARAMETERS = {
    "input_topic": RAW_SCAN_TOPIC,
    "output_topic": CONTROL_SCAN_TOPIC,
    "radius_bins": 1,
    "wraparound": True,
}

JOY_PARAMETERS = {
    "device_id": 0,
    "deadzone": 0.01,
    "autorepeat_rate": 20.0,
    "coalesce_interval": 0.01,
}

GUARD_PARAMETERS = {
    "candidate_topic": CANDIDATE_TOPIC,
    "scan_topic": RAW_SCAN_TOPIC,
    "obstacle_scan_topic": CONTROL_SCAN_TOPIC,
    "odom_topic": "/odom",
    "joy_topic": "/joy",
    "output_topic": ISOLATED_GUARD_OUTPUT_TOPIC,
    "arming_enabled": False,
    "deadman_button": 7,
    "deadman_hold_s": 0.50,
    "publish_rate_hz": 50.0,
    "candidate_timeout_s": 0.30,
    "scan_timeout_s": 0.25,
    "odom_timeout_s": 0.20,
    "joy_timeout_s": 0.20,
    "max_speed_mps": DEFAULT_MAX_SPEED_MPS,
    "max_steering_rad": 0.22,
    "steering_output_rate_limit_radps": 1.20,
    "steering_output_max_dt_s": 0.025,
    "obstacle_timeout_s": 0.25,
    "obstacle_minimum_scan_time_s": 0.08,
    "obstacle_maximum_scan_time_s": 0.12,
    "obstacle_expected_frame_id": "livox_frame",
    "obstacle_vehicle_width_m": 0.293,
    "obstacle_vehicle_length_m": 0.55,
    "obstacle_laser_x_offset_m": 0.095,
    "obstacle_lateral_margin_m": 0.05,
    "obstacle_stop_forward_distance_m": 0.40,
    "obstacle_release_forward_distance_m": 0.42,
    "obstacle_required_forward_half_angle_rad": 1.5707963267948966,
    "obstacle_minimum_forward_valid_fraction": 1.0,
    "obstacle_maximum_angle_increment_rad": 0.0045,
    "obstacle_minimum_finite_return_count": 20,
}

# Every diagnostic emitted through a fixed parent-class topic is remapped into
# the v9 shadow namespace.  None of these remaps creates an actuator path.
CONTROLLER_REMAPS = (
    ("/mapless_rh/continuous_state", "/vda_rhp/v9_shadow/continuous_state"),
    ("/battle_fast2/candidate_debug", "/vda_rhp/v9_shadow/candidate_debug"),
    (
        "/battle_fast2/candidate_predictions",
        "/vda_rhp/v9_shadow/candidate_predictions",
    ),
    (
        "/battle_fast2/selected_candidate",
        "/vda_rhp/v9_shadow/selected_candidate",
    ),
    (
        "/battle_fast2/local_trajectory_candidates",
        "/vda_rhp/v9_shadow/local_trajectory_candidates",
    ),
    (
        "/battle_fast2/rejected_local_trajectories",
        "/vda_rhp/v9_shadow/rejected_local_trajectories",
    ),
    (
        "/battle_fast2/selected_local_trajectory",
        "/vda_rhp/v9_shadow/selected_local_trajectory",
    ),
    (
        "/battle_fast2/committed_trajectory",
        "/vda_rhp/v9_shadow/committed_trajectory",
    ),
    (
        "/battle_fast2/trajectory_footprints",
        "/vda_rhp/v9_shadow/trajectory_footprints",
    ),
    (
        "/battle_fast2/trajectory_min_clearance",
        "/vda_rhp/v9_shadow/trajectory_min_clearance",
    ),
    (
        "/battle_fast2/raceline_tracking_debug",
        "/vda_rhp/v9_shadow/raceline_tracking_debug",
    ),
    (
        "/battle_fast2/local_planner_debug",
        "/vda_rhp/v9_shadow/local_planner_debug",
    ),
    (
        "/battle_fast2/controller_lookahead",
        "/vda_rhp/v9_shadow/controller_lookahead",
    ),
)

CONTROLLER_OVERRIDES = {
    "scan_topic": CONTROL_SCAN_TOPIC,
    "shield_scan_topic": RAW_SCAN_TOPIC,
    "shield_odom_topic": "/odom",
    "shield_wheelbase": 0.25,
    "shield_vehicle_length": 0.55,
    "shield_vehicle_width": 0.293,
    "shield_laser_x_offset": 0.12,
    "drive_topic": CANDIDATE_TOPIC,
    "command_steering_limit": 0.22,
    "hardware_steering_stabilizer_enabled": True,
    "hardware_steering_maximum_rad": 0.22,
    "hardware_steering_reverse_threshold_rad": 0.04,
    "hardware_steering_reverse_confirm_scans": 2,
    "hardware_steering_rate_limit_radps": 1.4,
    "hardware_steering_ready_tolerance_rad": 0.03,
    "hardware_steering_zero_deadband_enter_rad": 0.025,
    "hardware_steering_zero_deadband_exit_rad": 0.045,
    "hardware_steering_innovation_threshold_rad": 0.06,
    "hardware_steering_innovation_consistency_rad": 0.03,
    "hardware_speed_schedule_divider": 1,
    "reachability_max_steer": 0.22,
    "hardware_steering_state_topic": (
        "/vda_rhp/v9_shadow/steering_stability_state"
    ),
    "marker_topic": "/vda_rhp/v9_shadow/arrow",
    "debug_scan_topic": "/vda_rhp/v9_shadow/front_scan",
    "front_clearance_topic": "/vda_rhp/v9_shadow/front_clearance_m",
    "risk_min_margin_topic": "/vda_rhp/v9_shadow/risk_min_margin_m",
    "reactive_speed_limit_topic": (
        "/vda_rhp/v9_shadow/reactive_speed_limit_mps"
    ),
    "adaptive_speed_debug_topic": "/vda_rhp/v9_shadow/adaptive_speed_debug",
    "local_time_gain_state_topic": (
        "/vda_rhp/v9_shadow/local_time_gain_state"
    ),
    "racing_line_debug_topic": "/vda_rhp/v9_shadow/racing_line_debug",
    "racing_line_marker_topic": "/vda_rhp/v9_shadow/racing_line_markers",
    "shield_marker_topic": "/vda_rhp/v9_shadow/ac_arps_markers",
    "shield_debug_topic": "/vda_rhp/v9_shadow/ac_arps_debug",
    "hardware_nonreversal_motion_hold_enabled": True,
    "hardware_side_obstacle_commitment_enabled": True,
    "hardware_side_vehicle_length_m": 0.55,
    "hardware_side_vehicle_width_m": 0.293,
    "hardware_side_vehicle_height_m": 0.26,
    "hardware_side_wheelbase_m": 0.25,
    "hardware_side_laser_to_front_bumper_m": 0.18,
    "hardware_side_geometry_lateral_margin_m": 0.05,
    "hardware_side_design_speed_mps": 1.20,
    "hardware_side_response_time_budget_s": 0.30,
    "hardware_side_longitudinal_min_m": -0.10,
    "hardware_side_longitudinal_max_m": 0.80,
    "hardware_side_minimum_angle_rad": 0.20943951023931953,
    "hardware_side_maximum_angle_rad": 1.3962634015954636,
    "hardware_side_minimum_samples": 5,
    "hardware_side_robust_quantile": 0.10,
    "hardware_side_enter_clearance_m": 0.16,
    "hardware_side_release_clearance_m": 0.26,
    "hardware_side_dominance_margin_m": 0.10,
    "hardware_side_confirmation_scans": 2,
    "hardware_side_pending_neutral_grace_scans": 1,
    "hardware_side_release_scans": 5,
    "hardware_side_minimum_steering_rad": 0.14,
    "hardware_side_close_clearance_m": 0.08,
    "hardware_side_close_steering_rad": 0.18,
    "hardware_side_critical_clearance_m": 0.0,
    "hardware_side_critical_steering_rad": 0.22,
    "hardware_side_maximum_steering_rad": 0.22,
    "hardware_side_target_step_rad": 0.025,
    "hardware_side_positive_scan_angle_is_vehicle_left": False,
    "hardware_side_sector_commitment_enabled": False,
    "hardware_side_sector_minimum_angle_rad": 0.17453292519943295,
    "hardware_side_sector_maximum_angle_rad": 1.4835298641951802,
    "hardware_side_sector_minimum_samples": 5,
    "hardware_side_sector_robust_quantile": 0.10,
    "hardware_side_sector_enter_range_m": 0.95,
    "hardware_side_sector_release_range_m": 1.15,
    "hardware_side_sector_range_dominance_m": 0.10,
    "hardware_side_sector_median_dominance_m": 0.15,
    "hardware_side_sector_minimum_steering_rad": 0.12,
    "hardware_side_sector_close_range_m": 0.85,
    "hardware_side_sector_close_steering_rad": 0.16,
    "hardware_side_geometry_preview_enabled": True,
    "hardware_side_geometry_preview_lateral_influence_m": 0.455,
    "hardware_side_geometry_preview_minimum_angle_rad": 0.05235987755982989,
    "hardware_side_geometry_preview_maximum_angle_rad": 1.4835298641951802,
    "hardware_side_geometry_preview_local_window_rad": 0.08726646259971647,
    "hardware_side_geometry_preview_compact_support_enabled": True,
    "hardware_side_geometry_preview_enter_range_m": 3.00,
    "hardware_side_geometry_preview_release_range_m": 3.20,
    "hardware_side_geometry_preview_range_dominance_m": 0.15,
    "hardware_side_geometry_preview_median_dominance_m": 0.20,
    "hardware_side_geometry_preview_minimum_steering_rad": 0.12,
    "hardware_side_geometry_preview_close_range_m": 1.25,
    "hardware_side_geometry_preview_close_steering_rad": 0.18,
    "hardware_side_geometry_preview_critical_range_m": 1.12,
    "hardware_side_geometry_preview_critical_steering_rad": 0.22,
    "hardware_side_state_topic": (
        "/vda_rhp/v9_shadow/side_obstacle_commitment_state"
    ),
    "hardware_side_final_block_topic": (
        "/vda_rhp/v9_shadow/side_obstacle_final_block"
    ),
    "use_sim_time": False,
}

# Static process inventory.  Tests treat this as the allowlist; the launch file
# must instantiate exactly these roles.  No actuator/converter process exists.
PROCESS_SPECS = (
    ("static_tf", "tf2_ros", "static_transform_publisher"),
    ("livox", "livox_ros_driver2", "livox_ros_driver2_node"),
    ("pointcloud_to_scan", "pointcloud_to_laserscan", "pointcloud_to_laserscan_node"),
    ("scan_pool", "fullracing_bringup", "hardware_scan_pool"),
    (
        "controller",
        "spaceracing_2026",
        "mapless_rh_local_time_gain_hardware_side_commit",
    ),
    ("joy", "joy", "joy_node"),
    ("guard", "fullracing_bringup", "hardware_guard"),
)


class ContractError(RuntimeError):
    """Raised when a launch proposal leaves the shadow/prearm boundary."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def qualified_speed_profile(value):
    """Return a qualified speed or reject arbitrary hardware speeds."""
    try:
        speed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError("max speed is not numeric") from exc
    for qualified in QUALIFIED_SPEED_PROFILES_MPS:
        if abs(speed - qualified) <= 1.0e-9:
            return qualified
    raise ContractError("speed must be exactly 0.30, 0.60, or 1.20 m/s")


def _scalar_from_ros_argument(value):
    parsed = yaml.safe_load(str(value))
    # ROS scalar parameters cannot be mappings; accepting one here would turn
    # a malformed `name:=value` token into surprising nested configuration.
    if isinstance(parsed, (dict, list, tuple)):
        raise ContractError("formal controller parameter is not a scalar")
    return parsed


def _formal_parameter_assignments(argv):
    parameters = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("-p", "--param"):
            if index + 1 >= len(argv) or ":=" not in argv[index + 1]:
                raise ContractError("malformed formal ROS parameter")
            name, value = argv[index + 1].split(":=", 1)
            if not name or name in parameters:
                raise ContractError("duplicate or empty formal parameter")
            parameters[name] = _scalar_from_ros_argument(value)
            index += 2
            continue
        index += 1
    return parameters


def controller_parameters_from_formal_case(case_path):
    """Derive and validate the v9 controller configuration from provenance."""
    path = Path(case_path)
    observed_hash = sha256_file(path)
    if observed_hash != FORMAL_CASE_SHA256:
        raise ContractError(
            "formal case identity mismatch: expected={} actual={}".format(
                FORMAL_CASE_SHA256,
                observed_hash,
            )
        )
    with path.open("r", encoding="utf-8") as stream:
        case = yaml.safe_load(stream)
    if not isinstance(case, dict) or case.get("method") != FORMAL_METHOD:
        raise ContractError("unexpected formal v9 case")
    matches = [
        process
        for process in case.get("processes", [])
        if process.get("role") == "controller"
        and process.get("name") == "mapless_rh_local_time_gain"
    ]
    if len(matches) != 1:
        raise ContractError("expected exactly one formal v9 controller")
    argv = tuple(str(value) for value in matches[0].get("argv", ()))
    if argv[:4] != FORMAL_CONTROLLER_PREFIX:
        raise ContractError("unexpected formal v9 executable")
    parameters = _formal_parameter_assignments(argv)
    parameters.update(CONTROLLER_OVERRIDES)
    validate_controller_parameters(parameters)
    return parameters


def _all_string_values(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _all_string_values(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _all_string_values(item)
    elif isinstance(value, str):
        yield value


def validate_controller_parameters(parameters):
    if parameters.get("scan_topic") != CONTROL_SCAN_TOPIC:
        raise ContractError("controller must consume the pooled control scan")
    if parameters.get("shield_scan_topic") != RAW_SCAN_TOPIC:
        raise ContractError("shield must retain the raw scan")
    if parameters.get("drive_topic") != CANDIDATE_TOPIC:
        raise ContractError("candidate output is not isolated")
    if parameters.get("command_steering_limit") != 0.22:
        raise ContractError("controller steering limit drifted")
    for token in _all_string_values(parameters):
        if token in FORBIDDEN_EXACT_TOPICS:
            raise ContractError("forbidden controller topic: {}".format(token))


def validate_static_contract():
    """Prove invariant constants without importing ROS or opening devices."""
    if DEFAULT_TARGET != "hardware" or DEFAULT_STAGE != "shadow":
        raise ContractError("the first-stage default must be hardware shadow")
    if LIVOX_PARAMETERS.get("xfer_format") != 4:
        raise ContractError("Livox must publish all-message format")
    if POINTCLOUD_TO_SCAN_PARAMETERS.get("scan_time") != 0.10:
        raise ContractError("LaserScan acquisition duration must be 0.10 s")
    if POINTCLOUD_TO_SCAN_PARAMETERS.get("range_min") != 0.05:
        raise ContractError("LaserScan range_min must preserve near obstacles")
    if SCAN_POOL_PARAMETERS != {
        "input_topic": RAW_SCAN_TOPIC,
        "output_topic": CONTROL_SCAN_TOPIC,
        "radius_bins": 1,
        "wraparound": True,
    }:
        raise ContractError("scan pool topology drifted")
    if GUARD_PARAMETERS.get("candidate_topic") != CANDIDATE_TOPIC:
        raise ContractError("guard candidate topic drifted")
    if GUARD_PARAMETERS.get("output_topic") != ISOLATED_GUARD_OUTPUT_TOPIC:
        raise ContractError("guard output is not isolated")
    if GUARD_PARAMETERS.get("arming_enabled") is not False:
        raise ContractError("arming must remain disabled in first-stage bringup")
    if GUARD_PARAMETERS.get("max_speed_mps") != DEFAULT_MAX_SPEED_MPS:
        raise ContractError("default speed cap drifted")
    roles = [role for role, _package, _executable in PROCESS_SPECS]
    if len(roles) != len(set(roles)):
        raise ContractError("duplicate process role")
    for _role, package, executable in PROCESS_SPECS:
        lowered = "{} {}".format(package, executable).lower()
        for fragment in FORBIDDEN_EXECUTABLE_FRAGMENTS:
            if fragment in lowered:
                raise ContractError("forbidden process in shadow stage")
    for token in _all_string_values(
        (
            LIVOX_PARAMETERS,
            POINTCLOUD_TO_SCAN_PARAMETERS,
            SCAN_POOL_PARAMETERS,
            GUARD_PARAMETERS,
            CONTROLLER_OVERRIDES,
            CONTROLLER_REMAPS,
        )
    ):
        if token in FORBIDDEN_EXACT_TOPICS:
            raise ContractError("forbidden exact topic in static contract")
    return True
