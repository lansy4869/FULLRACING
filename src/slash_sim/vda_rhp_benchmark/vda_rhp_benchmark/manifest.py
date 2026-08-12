"""Immutable benchmark manifests and isolation validation."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from vda_rhp_core.adaptive_handoff import PAPER_FIXED_PROGRESS_THRESHOLD
from vda_rhp_core.vehicle_contract import RESOLVED_VEHICLE_PARAMETERS

from .frozen_battle_fast2 import (
    FROZEN_BATTLE_FAST2_SHA256,
    FROZEN_BATTLE_FAST2_SIZE_BYTES,
)


PROCESS_ROLES = frozenset(
    {"simulator", "controller", "relay", "evaluator", "infrastructure"}
)
BRIDGE_DRIVE_TOPIC = "/drive_sim"
PLANNER_DRIVE_TOPIC = "/drive_vda_shadow"
APPROVED_EXECUTABLES = frozenset({"ros2", "/opt/ros/foxy/bin/ros2"})
APPROVED_RUN_PAYLOADS = frozenset(
    {
        ("f1tenth_gym_ros_bridge", "f1tenth_gym_bridge"),
        ("spaceracing_2026", "mapless_rh_highspeed"),
        ("spaceracing_2026", "mapless_rh_highspeed_fresh"),
        ("spaceracing_2026", "mapless_rh_continuous"),
        ("spaceracing_2026", "mapless_rh_local_time_gain"),
        ("spaceracing_2026", "mapless_rh_sn_lptg"),
        ("spaceracing_2026", "mapless_rh_sn_lptg_async_shadow"),
        ("spaceracing_2026", "mapless_rh_sn_lptg_async_active"),
        ("spaceracing_2026", "bdevan5_ftg_functional"),
        ("spaceracing_2026", "disparity_extender_functional"),
        ("spaceracing_2026", "global_centerline_pure_pursuit"),
        ("vda_rhp_benchmark", "vda_rhp_battle_fast2_baseline"),
        ("vda_rhp_benchmark", "vda_rhp_zero_command"),
        ("vda_rhp_benchmark", "vda_rhp_run_case"),
        ("vda_rhp_planner", "vda_rhp_controller"),
    }
)
CONTROLLER_METHOD_IDENTITIES = {
    (
        "spaceracing_2026",
        "mapless_rh_highspeed",
    ): "mapless_rh_highspeed_hybrid",
    (
        "spaceracing_2026",
        "mapless_rh_highspeed_fresh",
    ): "mapless_rh_highspeed_hybrid_fresh",
    (
        "spaceracing_2026",
        "mapless_rh_continuous",
    ): "mapless_rh_continuous_v8",
    (
        "spaceracing_2026",
        "mapless_rh_local_time_gain",
    ): "mapless_rh_local_time_gain_v9",
    (
        "spaceracing_2026",
        "mapless_rh_sn_lptg",
    ): "mapless_rh_sn_lptg_v10",
    (
        "spaceracing_2026",
        "mapless_rh_sn_lptg_async_shadow",
    ): "mapless_rh_sn_lptg_async_shadow_v11",
    (
        "spaceracing_2026",
        "mapless_rh_sn_lptg_async_active",
    ): "mapless_rh_sn_lptg_async_active_v12",
    (
        "spaceracing_2026",
        "bdevan5_ftg_functional",
    ): "bdevan5_ftg_functional",
    (
        "spaceracing_2026",
        "disparity_extender_functional",
    ): "disparity_extender_functional",
    (
        "spaceracing_2026",
        "global_centerline_pure_pursuit",
    ): "global_centerline_pure_pursuit",
    (
        "vda_rhp_benchmark",
        "vda_rhp_battle_fast2_baseline",
    ): "battle_fast2_download_baseline",
    ("vda_rhp_benchmark", "vda_rhp_zero_command"): "zero_command",
    ("vda_rhp_planner", "vda_rhp_controller"): "rhp_2025_functional",
}
BDEVAN5_FTG_PROVENANCE = MappingProxyType(
    {
        "upstream_source_id": "F1TENTH_BENCHMARKS",
        "upstream_commit": "c9730789dd0fa85fc18dd4b600c5246e134ebe22",
        "upstream_source_path": (
            "f1tenth_benchmarks/mapless_racing/FollowTheGap.py"
        ),
        "upstream_source_sha256": (
            "ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd"
        ),
        "upstream_params_path": "params/FollowTheGap.yaml",
        "upstream_params_sha256": (
            "c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4"
        ),
        "upstream_license": "Apache-2.0",
        "upstream_license_sha256": (
            "094bedda295c0702807d1027a00e1134f4cb71d523dc49f6d4b3caf589053068"
        ),
        "adaptation_kind": "behavior_derived_functional",
        "adaptation_notice": (
            "SpaceRacing 2026 ROS2/pure-function adaptation with strict "
            "scan-contract validation and fail-closed empty/nonfinite/no-gap "
            "handling; pinned rightmost-first qualifying-gap selection remains "
            "unchanged."
        ),
    }
)
RESOLVED_VEHICLE_CONTRACT = RESOLVED_VEHICLE_PARAMETERS
VEHICLE_CONTRACT_BINDING_FIELDS = frozenset(
    {"vehicle_contract_path", "vehicle_contract_sha256"}
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_USE_SIM_TIME_PREFIX = "use_sim_time:="
_CREDENTIAL_URL_PATTERN = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^\s/@]+@"
)
_SENSITIVE_URL_PARAMETER_PATTERN = re.compile(
    r"(?P<prefix>[?&#])"
    r"(?P<key>[^?&#=\s]*(?:secret|token|passw(?:or)?d|credential|"
    r"private[_-]?key|api[_-]?key)[^?&#=\s]*)="
    r"(?P<value>[^&#\s]*)",
    re.IGNORECASE,
)
_SENSITIVE_ENVIRONMENT_KEY_PATTERN = re.compile(
    r"(?:secret|token|passw(?:or)?d|credential|private[_-]?key|api[_-]?key)",
    re.IGNORECASE,
)
_INHERITED_ENVIRONMENT_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_RUNTIME_DIR",
        "LD_LIBRARY_PATH",
        "PKG_CONFIG_PATH",
        "CMAKE_PREFIX_PATH",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONNOUSERSITE",
        "PYTHONUNBUFFERED",
        "RMW_IMPLEMENTATION",
        "ROS_DISTRO",
        "ROS_VERSION",
        "ROS_PYTHON_VERSION",
        "ROS_ETC_DIR",
        "ROS_HOME",
        "ROS_LOG_DIR",
    }
)
_INHERITED_ENVIRONMENT_PREFIXES = (
    "AMENT_",
    "COLCON_",
    "PYTHON",
    "RMW_",
    "RCUTILS_",
    "RCL_",
    "LC_",
)
_NUMERICAL_THREAD_ENVIRONMENT_KEYS = frozenset(
    {
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    }
)
_PROCESS_ENVIRONMENT_KEYS = _NUMERICAL_THREAD_ENVIRONMENT_KEYS | frozenset(
    {
        "BRIDGE_MODE",
        "PROCESS_TAG",
        "TRACK_VARIANT",
        "VDA_RHP_CASE_SEED",
    }
)
_RUNNER_ENVIRONMENT_KEYS = frozenset(
    {"VDA_RHP_EVENTS_PATH", "VDA_RHP_GATED_RELAY"}
)
_PACKAGE_URI_PATTERN = re.compile(
    r"^package://(?P<package>[A-Za-z0-9][A-Za-z0-9_-]*)/"
    r"(?P<resource>[^/][A-Za-z0-9_./-]*)$"
)
_SOURCE_PACKAGE_LOCATIONS = {
    "vda_rhp_planner": Path("src/slash_navigation/vda_rhp_planner"),
}


def resolve_package_resource_uri(value: str) -> str:
    """Resolve one package URI to the canonical regular-file target.

    Source worktrees are preferred over ambient overlays so a development
    checkout cannot silently bind a stale package from another workspace.
    Installed package shares remain the fallback for source-free deployment.
    """

    if not isinstance(value, str):
        raise TypeError("package resource URI must be a string")
    if not value.startswith("package://"):
        return value
    match = _PACKAGE_URI_PATTERN.fullmatch(value)
    if match is None or ".." in Path(match.group("resource")).parts:
        raise ValueError("invalid package resource URI")
    package = match.group("package")
    resource = Path(match.group("resource"))
    source_location = _SOURCE_PACKAGE_LOCATIONS.get(package)
    if source_location is not None:
        for workspace_root in Path(__file__).absolute().parents:
            source_candidate = workspace_root / source_location / resource
            try:
                resolved = source_candidate.resolve(strict=True)
            except OSError:
                continue
            else:
                if resolved.is_file() and not resolved.is_symlink():
                    return str(resolved)
    try:
        from ament_index_python.packages import get_package_share_directory

        installed_candidate = (
            Path(get_package_share_directory(package)) / resource
        )
    except (ImportError, LookupError):
        installed_candidate = None
    if installed_candidate is not None:
        try:
            resolved = installed_candidate.resolve(strict=True)
        except OSError:
            pass
        else:
            if resolved.is_file() and not resolved.is_symlink():
                return str(resolved)
    raise ValueError("package resource is unavailable: {}".format(value))


def _resolve_case_vehicle_contract_uri(
    data: Mapping[str, Any]
) -> Mapping[str, Any]:
    raw_path = data.get("vehicle_contract_path")
    if not isinstance(raw_path, str) or not raw_path.startswith("package://"):
        return data
    resolved_path = resolve_package_resource_uri(raw_path)
    resolved_data = dict(data)
    resolved_data["vehicle_contract_path"] = resolved_path
    resolved_processes = []
    raw_parameter = "vehicle_contract_path:={}".format(raw_path)
    resolved_parameter = "vehicle_contract_path:={}".format(resolved_path)
    for raw_process in data.get("processes", ()):
        if not isinstance(raw_process, Mapping):
            resolved_processes.append(raw_process)
            continue
        process = dict(raw_process)
        argv = process.get("argv")
        if isinstance(argv, (list, tuple)):
            process["argv"] = [
                resolved_parameter if token == raw_parameter else token
                for token in argv
            ]
        resolved_processes.append(process)
    resolved_data["processes"] = resolved_processes
    return resolved_data


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_finite(value: Any, field_name: str) -> float:
    if not _is_number(value):
        raise TypeError("{} must be a number".format(field_name))
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError("{} must be finite and positive".format(field_name))
    return resolved


def _integer(value: Any, field_name: str, minimum: Optional[int] = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("{} must be an integer".format(field_name))
    if minimum is not None and value < minimum:
        raise ValueError("{} must be at least {}".format(field_name, minimum))
    return value


def _boolean(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError("{} must be a boolean".format(field_name))
    return value


def _component(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _COMPONENT_PATTERN.fullmatch(value):
        raise ValueError("{} must be a non-empty safe identifier".format(field_name))
    return value


def _topic(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.startswith("/") or value == "/":
        raise ValueError("{} must be an absolute ROS topic".format(field_name))
    return value


def contains_credential_url(value: str) -> bool:
    """Return whether text contains URL user-info that could expose a secret."""
    if _CREDENTIAL_URL_PATTERN.search(value):
        return True
    return any(
        match.group("value") != "<redacted>"
        for match in _SENSITIVE_URL_PARAMETER_PATTERN.finditer(value)
    )


def sanitize_credential_urls(value: str) -> str:
    """Remove URL user-info and redact sensitive query or fragment values."""
    without_userinfo = _CREDENTIAL_URL_PATTERN.sub(r"\g<scheme>", value)

    def redact_parameter(match: Any) -> str:
        return "{}{}=<redacted>".format(
            match.group("prefix"), match.group("key")
        )

    return _SENSITIVE_URL_PARAMETER_PATTERN.sub(
        redact_parameter, without_userinfo
    )


def _sensitive_environment_key(key: str) -> bool:
    return bool(_SENSITIVE_ENVIRONMENT_KEY_PATTERN.search(key))


def _inherited_environment_key(key: str) -> bool:
    return key in _INHERITED_ENVIRONMENT_KEYS or key.startswith(
        _INHERITED_ENVIRONMENT_PREFIXES
    )


def _validate_process_environment(environment: Mapping[str, str]) -> None:
    for key, value in environment.items():
        if _sensitive_environment_key(key) or key not in _PROCESS_ENVIRONMENT_KEYS:
            raise ValueError("process environment key is sensitive or unapproved")
        if key in _NUMERICAL_THREAD_ENVIRONMENT_KEYS and value != "1":
            raise ValueError(
                "numerical thread environment values must be exactly 1"
            )
        if contains_credential_url(value):
            raise ValueError("process environment contains a credential-bearing URL")


def safe_environment_evidence(environment: Mapping[str, str]) -> Dict[str, str]:
    """Copy only non-sensitive, approved runtime keys for result artifacts."""
    return {
        key: value
        for key, value in environment.items()
        if not _sensitive_environment_key(key)
        and not contains_credential_url(value)
        and (
            _inherited_environment_key(key)
            or key in _PROCESS_ENVIRONMENT_KEYS
            or key in _RUNNER_ENVIRONMENT_KEYS
            or key in {"ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY"}
        )
    }


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_thaw(item) for item in value)
    return value


def normalize_ros_argv(argv: Sequence[str]) -> Tuple[str, ...]:
    """Return token-preserving ROS argv with wall-clock node semantics."""
    resolved = tuple(argv)
    if len(resolved) < 2 or resolved[0] not in APPROVED_EXECUTABLES:
        return resolved
    if resolved[1] not in ("run", "launch"):
        return resolved

    normalized = []
    index = 0
    while index < len(resolved):
        token = resolved[index]
        if token in ("-p", "--param") and index + 1 < len(resolved):
            parameter = resolved[index + 1]
            if parameter.startswith(_USE_SIM_TIME_PREFIX):
                value = parameter[len(_USE_SIM_TIME_PREFIX):].strip().lower()
                if value not in ("false", "0"):
                    raise ValueError("use_sim_time must be false")
                index += 2
                continue
        if token.startswith(_USE_SIM_TIME_PREFIX):
            value = token[len(_USE_SIM_TIME_PREFIX):].strip().lower()
            if value not in ("false", "0"):
                raise ValueError("use_sim_time must be false")
            index += 1
            continue
        normalized.append(token)
        index += 1

    if "--ros-args" not in normalized:
        normalized.append("--ros-args")
    normalized.extend(("-p", "use_sim_time:=false"))
    return tuple(normalized)


def _ros_parameters(argv: Sequence[str]) -> Dict[str, str]:
    parameters = {}
    index = 0
    while index < len(argv):
        if argv[index] in ("-p", "--param"):
            if index + 1 >= len(argv) or ":=" not in argv[index + 1]:
                raise ValueError("ROS parameter must use name:=value syntax")
            name, value = argv[index + 1].split(":=", 1)
            if not name or name in parameters:
                raise ValueError("ROS parameter names must be unique and non-empty")
            parameters[name] = value
            index += 2
            continue
        index += 1
    return parameters


def ros_parameters(argv: Sequence[str]) -> Dict[str, str]:
    """Return a validated copy of explicit ROS parameters in an argv vector."""
    return dict(_ros_parameters(argv))


def split_and_validate_ros_arguments(
    arguments: Sequence[str],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Split application argv from a strictly parameter-only ROS tail."""
    markers = [
        index for index, token in enumerate(arguments) if token == "--ros-args"
    ]
    if len(markers) > 1:
        raise ValueError("duplicate --ros-args marker")
    if not markers:
        if any(token in ("-p", "--param") for token in arguments):
            raise ValueError("ROS parameters cannot appear before --ros-args")
        return tuple(arguments), ()

    marker = markers[0]
    application = tuple(arguments[:marker])
    ros_arguments = tuple(arguments[marker + 1:])
    index = 0
    while index < len(ros_arguments):
        token = ros_arguments[index]
        if token not in ("-p", "--param") or index + 1 >= len(ros_arguments):
            raise ValueError("unapproved ROS argument after --ros-args")
        parameter = ros_arguments[index + 1]
        if ":=" not in parameter:
            raise ValueError("ROS parameter must use name:=value syntax")
        index += 2
    return application, ros_arguments


def _validated_bool_parameter(
    parameters: Mapping[str, str], name: str, required_value: Optional[bool] = None
) -> None:
    if name not in parameters:
        return
    value = parameters[name].strip().lower()
    if value not in ("true", "false"):
        raise ValueError("{} parameter must be boolean".format(name))
    if required_value is not None and (value == "true") != required_value:
        raise ValueError("{} parameter has an unsafe value".format(name))


def _validate_vehicle_parameter_contract(parameters: Mapping[str, str]) -> None:
    configured = set(parameters) & set(RESOLVED_VEHICLE_CONTRACT)
    if not configured:
        return
    missing = set(RESOLVED_VEHICLE_CONTRACT) - set(parameters)
    if missing:
        raise ValueError(
            "vehicle contract missing parameter {}".format(sorted(missing)[0])
        )
    for name, expected in RESOLVED_VEHICLE_CONTRACT.items():
        try:
            value = float(parameters[name])
        except ValueError:
            raise ValueError(
                "vehicle contract parameter {} must be numeric".format(name)
            )
        if not math.isfinite(value) or not math.isclose(
            value, expected, rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise ValueError(
                "vehicle contract parameter {} must equal {}".format(
                    name, expected
                )
            )


def _validate_vehicle_file_parameters(parameters: Mapping[str, str]) -> None:
    configured = set(parameters) & VEHICLE_CONTRACT_BINDING_FIELDS
    if not configured:
        return
    if configured != VEHICLE_CONTRACT_BINDING_FIELDS:
        raise ValueError(
            "vehicle contract path and SHA256 parameters must be paired"
        )
    path = parameters["vehicle_contract_path"]
    digest = parameters["vehicle_contract_sha256"]
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError("vehicle_contract_path must be absolute")
    if not isinstance(digest, str) or _SHA256_PATTERN.fullmatch(digest) is None:
        raise ValueError(
            "vehicle_contract_sha256 must be 64 lowercase hex digits"
        )


def _validate_node_parameters(
    payload: Tuple[str, str], parameters: Mapping[str, str]
) -> None:
    common = {"use_sim_time"}
    if payload == ("f1tenth_gym_ros_bridge", "f1tenth_gym_bridge"):
        allowed = common | {
            "benchmark_mode",
            "benchmark_hold_until_command",
            "map_base",
            "centerline_csv",
            "start_index",
            "scan_seed",
            "drive_topic",
            "scan_topic",
            "odom_topic",
            "ground_truth_odom_topic",
            "auto_reset_on_collision",
            "command_timeout_s",
            "timestep",
            "publish_path",
            "publish_markers",
            "publish_map",
            *VEHICLE_CONTRACT_BINDING_FIELDS,
            *RESOLVED_VEHICLE_CONTRACT,
        }
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        _validated_bool_parameter(parameters, "benchmark_mode", True)
        _validated_bool_parameter(parameters, "benchmark_hold_until_command")
        _validated_bool_parameter(parameters, "auto_reset_on_collision", False)
        for name in ("publish_path", "publish_markers", "publish_map"):
            _validated_bool_parameter(parameters, name, False)
        if "command_timeout_s" in parameters:
            try:
                timeout = float(parameters["command_timeout_s"])
            except ValueError:
                raise ValueError("command_timeout_s parameter must be numeric")
            if not math.isfinite(timeout) or timeout <= 0.0:
                raise ValueError("command_timeout_s parameter must be positive")
        if "timestep" in parameters:
            try:
                timestep = float(parameters["timestep"])
            except ValueError:
                raise ValueError("timestep parameter must be numeric")
            if not math.isfinite(timestep) or not math.isclose(
                timestep, 0.02, rel_tol=0.0, abs_tol=1.0e-12
            ):
                raise ValueError(
                    "timestep parameter must equal the formal 0.02 s"
                )
        for name in ("start_index", "scan_seed"):
            if name in parameters:
                try:
                    value = int(parameters[name])
                except ValueError:
                    raise ValueError("{} parameter must be an integer".format(name))
                if str(value) != parameters[name].strip():
                    raise ValueError("{} parameter must be a canonical integer".format(name))
                if value < 0 or (name == "scan_seed" and value > 0xFFFFFFFF):
                    raise ValueError("{} parameter is outside its valid range".format(name))
        for name in (
            "drive_topic",
            "scan_topic",
            "odom_topic",
            "ground_truth_odom_topic",
        ):
            if name in parameters:
                _topic(parameters[name], "{} parameter".format(name))
        if parameters.get("drive_topic") == "/drive":
            raise ValueError("drive_topic parameter must remain private")
        for name in ("map_base", "centerline_csv"):
            if name in parameters and not parameters[name].startswith("/"):
                raise ValueError("{} parameter must be an absolute path".format(name))
        _validate_vehicle_parameter_contract(parameters)
        _validate_vehicle_file_parameters(parameters)
    elif payload == ("spaceracing_2026", "bdevan5_ftg_functional"):
        expected = {
            "scan_topic": "/scan",
            "drive_topic": PLANNER_DRIVE_TOPIC,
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
        }
        allowed = common | set(expected)
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        for name, value in expected.items():
            if parameters.get(name) != value:
                raise ValueError(
                    "BDEvan5 FTG functional baseline {} must equal {}".format(
                        name, value
                    )
                )
        _topic(parameters["scan_topic"], "scan_topic parameter")
        _topic(parameters["drive_topic"], "drive_topic parameter")
    elif payload == ("spaceracing_2026", "disparity_extender_functional"):
        expected = {
            "scan_topic": "/scan",
            "drive_topic": PLANNER_DRIVE_TOPIC,
            "expected_beam_count": "1080",
            "expected_field_of_view_rad": "4.7",
            "field_of_view_tolerance_rad": "0.001",
            "forward_half_angle_rad": "1.5707963267948966",
            "disparity_threshold_m": "0.20",
            "vehicle_half_width_m": "0.145",
            "safety_margin_m": "0.10",
            "maximum_lidar_distance_m": "10.0",
            "rear_side_safe_distance_m": "0.50",
            "stop_distance_m": "0.45",
            "full_speed_distance_m": "3.00",
            "minimum_progress_speed_mps": "1.20",
            "maximum_speed_mps": "3.00",
            "maximum_lateral_acceleration_mps2": "2.20",
            "wheelbase_m": "0.25",
            "maximum_steering_rad": "0.4189",
        }
        allowed = common | set(expected)
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        for name, value in expected.items():
            if parameters.get(name) != value:
                raise ValueError(
                    "Disparity Extender baseline {} must equal {}".format(
                        name, value
                    )
                )
        _topic(parameters["scan_topic"], "scan_topic parameter")
        _topic(parameters["drive_topic"], "drive_topic parameter")
    elif payload == ("spaceracing_2026", "global_centerline_pure_pursuit"):
        expected = {
            "odom_topic": "/odom",
            "drive_topic": PLANNER_DRIVE_TOPIC,
            "start_index": "1",
            "wheelbase_m": "0.25",
            "lookahead_base_m": "0.75",
            "lookahead_speed_gain_s": "0.20",
            "minimum_lookahead_m": "0.70",
            "maximum_lookahead_m": "1.45",
            "minimum_speed_mps": "1.20",
            "maximum_speed_mps": "3.00",
            "maximum_lateral_acceleration_mps2": "2.20",
            "maximum_steering_rad": "0.4189",
        }
        allowed = common | set(expected) | {"centerline_csv"}
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        for name, value in expected.items():
            if parameters.get(name) != value:
                raise ValueError(
                    "global Pure Pursuit upper bound {} must equal {}".format(
                        name, value
                    )
                )
        centerline = parameters.get("centerline_csv")
        if not centerline or not Path(centerline).is_absolute():
            raise ValueError("global Pure Pursuit centerline must be absolute")
        _topic(parameters["odom_topic"], "odom_topic parameter")
        _topic(parameters["drive_topic"], "drive_topic parameter")
    elif payload in {
        ("spaceracing_2026", "mapless_rh_highspeed"),
        ("spaceracing_2026", "mapless_rh_highspeed_fresh"),
        ("spaceracing_2026", "mapless_rh_continuous"),
        ("spaceracing_2026", "mapless_rh_local_time_gain"),
        ("spaceracing_2026", "mapless_rh_sn_lptg"),
        ("spaceracing_2026", "mapless_rh_sn_lptg_async_shadow"),
        ("spaceracing_2026", "mapless_rh_sn_lptg_async_active"),
    }:
        expected = {
            "scan_topic": "/scan",
            "drive_topic": PLANNER_DRIVE_TOPIC,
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
        }
        if payload == (
            "spaceracing_2026",
            "mapless_rh_local_time_gain",
        ):
            expected.update(
                {
                    "local_time_gain_enabled": "true",
                    "local_time_gain_apex_speed_decoupling_enabled": "true",
                    "local_time_gain_residuals_csv": (
                        "0.0,0.035,-0.035,0.070,-0.070"
                    ),
                    "local_time_gain_prediction_horizon_s": "0.90",
                    "local_time_gain_prediction_dt_s": "0.05",
                    "local_time_gain_control_delay_s": "0.10",
                    "local_time_gain_maximum_scan_age_s": "0.05",
                    "local_time_gain_compute_budget_ms": "5.0",
                    "local_time_gain_confirm_scans": "2",
                    "local_time_gain_straight_stitch_enabled": "false",
                    (
                        "local_time_gain_straight_stitch_"
                        "admission_rad"
                    ): "0.0175",
                    (
                        "local_time_gain_straight_stitch_hold_rad"
                    ): "0.0175",
                    (
                        "local_time_gain_straight_stitch_"
                        "filtered_rad"
                    ): "0.020",
                    (
                        "local_time_gain_straight_stitch_"
                        "maximum_slope_radps"
                    ): "0.25",
                    (
                        "local_time_gain_straight_stitch_"
                        "confirm_frames"
                    ): "2",
                    (
                        "local_time_gain_straight_stitch_"
                        "open_confirm_frames"
                    ): "3",
                    "local_time_gain_minimum_abs_base_steering_rad": "0.060",
                    "local_time_gain_wheelbase_m": "0.25",
                    "local_time_gain_vehicle_length_m": "0.55",
                    "local_time_gain_vehicle_width_m": "0.293",
                    "local_time_gain_laser_x_offset_m": "0.12",
                    "local_time_gain_minimum_clearance_m": "0.05",
                    "local_time_gain_clearance_comparison_tolerance_m": "1e-9",
                    "local_time_gain_minimum_forward_progress_gain_m": "0.002",
                    (
                        "local_time_gain_minimum_curvature_"
                        "continuity_gain_inv_m"
                    ): "0.02",
                    "local_time_gain_minimum_time_gain_score_s": "0.001",
                    "local_time_gain_curvature_time_weight_s_m": "0.010",
                    "local_time_gain_residual_penalty_s_per_rad": "0.020",
                    "local_time_gain_curvature_transition_weight": "0.50",
                    "local_time_gain_minimum_speed_mps": "0.10",
                    "local_time_gain_range_roi_m": "6.0",
                    "local_time_gain_roi_half_angle_rad": "2.40",
                    "local_time_gain_minimum_informed_beams": "20",
                    "local_time_gain_maximum_scan_points": "360",
                    "local_time_gain_phase_entry_rad": "0.080",
                    "local_time_gain_phase_apex_rad": "0.140",
                    "local_time_gain_phase_exit_rad": "0.100",
                    "local_time_gain_phase_release_rad": "0.055",
                    "local_time_gain_phase_entry_slope_radps": "0.120",
                    "local_time_gain_phase_entry_slope_latch_frames": "2",
                    "local_time_gain_phase_apex_slope_radps": "0.080",
                    "local_time_gain_phase_exit_slope_radps": "-0.120",
                    (
                        "local_time_gain_phase_minimum_entry_frames"
                    ): "6",
                    (
                        "local_time_gain_phase_minimum_apex_frames"
                    ): "3",
                    (
                        "local_time_gain_phase_maximum_apex_frames"
                    ): "7",
                    (
                        "local_time_gain_phase_minimum_exit_frames"
                    ): "2",
                    "local_time_gain_phase_residual_target_rad": "0.035",
                    (
                        "local_time_gain_phase_apex_residual_target_rad"
                    ): "0.0175",
                    (
                        "local_time_gain_phase_exit_residual_target_rad"
                    ): "0.0",
                    (
                        "local_time_gain_phase_apex_preview_enabled"
                    ): "true",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "confirm_scans"
                    ): "2",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "residual_target_rad"
                    ): "0.012",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "maximum_arm_age_frames"
                    ): "2",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "minimum_arm_hold_slope_radps"
                    ): "-0.030",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "minimum_certificate_slope_radps"
                    ): "0.08",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "minimum_crossing_window_slope_radps"
                    ): "0.10",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "maximum_gap_width_bin"
                    ): "4",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "maximum_base_clearance_m"
                    ): "0.32",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "maximum_continuation_base_clearance_m"
                    ): "0.34",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "maximum_crossing_jump_rad"
                    ): "0.006",
                    (
                        "local_time_gain_phase_apex_preview_"
                        "maximum_entry_phase_frame"
                    ): "9",
                    (
                        "local_time_gain_phase_residual_"
                        "slew_per_frame_rad"
                    ): "0.0175",
                    (
                        "local_time_gain_phase_clearance_credit_cap_m"
                    ): "0.035",
                    (
                        "local_time_gain_phase_clearance_credit_"
                        "confirmation_frames"
                    ): "2",
                    (
                        "local_time_gain_phase_trend_window_frames"
                    ): "5",
                    "local_time_gain_phase_sign_frames": "3",
                    (
                        "local_time_gain_phase_apex_continuation_"
                        "start_frame"
                    ): "5",
                    (
                        "local_time_gain_phase_apex_continuation_"
                        "minimum_inward_progress_ratio"
                    ): "0.94",
                    (
                        "local_time_gain_phase_apex_continuation_"
                        "maximum_clearance_debit_m"
                    ): "0.018",
                    (
                        "local_time_gain_phase_apex_continuation_"
                        "minimum_filtered_magnitude_ratio"
                    ): "0.90",
                    "local_time_gain_state_topic": (
                        "/mapless_rh/local_time_gain_state"
                    ),
                }
            )
        if payload in {
            ("spaceracing_2026", "mapless_rh_sn_lptg"),
            (
                "spaceracing_2026",
                "mapless_rh_sn_lptg_async_shadow",
            ),
            (
                "spaceracing_2026",
                "mapless_rh_sn_lptg_async_active",
            ),
        }:
            expected.update(
                {
                    "sn_lptg_enabled": "true",
                    "sn_lptg_shadow_mode": "true" if payload == (
                        "spaceracing_2026",
                        "mapless_rh_sn_lptg_async_shadow",
                    ) else "false",
                    "sn_lptg_gate_horizon_s": "0.90",
                    "sn_lptg_gate_min_distance_m": "0.80",
                    "sn_lptg_gate_max_distance_m": "2.50",
                    "sn_lptg_neighbor_step_rad": "0.0175",
                    "sn_lptg_gradient_gain_rad2_per_s": "0.015",
                    "sn_lptg_maximum_residual_rad": "0.035",
                    "sn_lptg_terminal_lateral_limit_m": "0.045",
                    "sn_lptg_terminal_heading_limit_rad": "0.06",
                    (
                        "sn_lptg_terminal_heading_"
                        "degradation_limit_rad"
                    ): "0.02",
                    "sn_lptg_terminal_rejoin_time_limit_s": "0.65",
                    "sn_lptg_terminal_scale_safety_factor": "0.98",
                    "sn_lptg_terminal_refinement_rollouts": "2",
                    "sn_lptg_exposure_decay_tau_s": "0.65",
                    "sn_lptg_exposure_limit_rad": "0.035",
                    "sn_lptg_exposure_release_rad": "0.021",
                    "sn_lptg_exposure_maximum_dt_s": "0.10",
                    "sn_lptg_rollout_step_m": "0.05",
                    "sn_lptg_maximum_path_length_m": "4.0",
                    "sn_lptg_wheelbase_m": "0.25",
                    "sn_lptg_vehicle_length_m": "0.55",
                    "sn_lptg_vehicle_width_m": "0.293",
                    "sn_lptg_laser_x_offset_m": "0.12",
                    "sn_lptg_minimum_clearance_m": "0.05",
                    "sn_lptg_hardware_max_speed_mps": "3.2",
                    "sn_lptg_maximum_lateral_accel_mps2": "4.5",
                    "sn_lptg_braking_deceleration_mps2": "5.0",
                    "sn_lptg_longitudinal_acceleration_mps2": "3.0",
                    "sn_lptg_minimum_speed_mps": "0.10",
                    "sn_lptg_control_delay_s": "0.10",
                    "sn_lptg_maximum_scan_age_s": "0.05",
                    "sn_lptg_base_error_bound_s": "0.0",
                    "sn_lptg_candidate_error_bound_s": "0.0",
                    "sn_lptg_minimum_robust_time_gain_s": "0.002",
                    "sn_lptg_minimum_informed_beams": "20",
                    "sn_lptg_maximum_scan_points": "360",
                    "sn_lptg_compute_budget_ms": "15.0",
                    "sn_lptg_confirm_scans": "2",
                    "sn_lptg_state_topic": "/mapless_rh/sn_lptg_state",
                }
            )
            if payload == (
                "spaceracing_2026",
                "mapless_rh_sn_lptg_async_active",
            ):
                expected.update(
                    {
                        "sn_lptg_handoff_state_topic": (
                            "/mapless_rh/sn_lptg_handoff_state"
                        ),
                    }
                )
            # Calibration is deliberately limited to a finite, reviewed L8
            # design plus the frozen centre point and its compute-only shadow.
            # All geometry, terminal, exposure, age, deadline and confirmation
            # gates remain byte-for-byte fixed.  This avoids turning a formal
            # manifest into an arbitrary parameter injection surface.
            if payload == ("spaceracing_2026", "mapless_rh_sn_lptg"):
                sn_lptg_tunable_names = (
                    "sn_lptg_shadow_mode",
                    "sn_lptg_neighbor_step_rad",
                    "sn_lptg_gate_horizon_s",
                    "sn_lptg_gradient_gain_rad2_per_s",
                    "sn_lptg_minimum_robust_time_gain_s",
                )
                sn_lptg_approved_calibration_profiles = frozenset(
                    {
                        ("false", "0.0175", "0.90", "0.015", "0.002"),
                        ("true", "0.0175", "0.90", "0.015", "0.002"),
                        ("false", "0.0125", "0.75", "0.010", "0.001"),
                        ("false", "0.0125", "0.75", "0.020", "0.003"),
                        ("false", "0.0125", "1.05", "0.010", "0.003"),
                        ("false", "0.0125", "1.05", "0.020", "0.001"),
                        ("false", "0.0225", "0.75", "0.010", "0.003"),
                        ("false", "0.0225", "0.75", "0.020", "0.001"),
                        ("false", "0.0225", "1.05", "0.010", "0.001"),
                        ("false", "0.0225", "1.05", "0.020", "0.003"),
                    }
                )
        allowed = common | set(expected)
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        for name, value in expected.items():
            if (
                payload == ("spaceracing_2026", "mapless_rh_sn_lptg")
                and name in sn_lptg_tunable_names
            ):
                continue
            if parameters.get(name) != value:
                raise ValueError(
                    "mapless high-speed candidate {} must equal {}".format(
                        name, value
                    )
                )
        if payload == ("spaceracing_2026", "mapless_rh_sn_lptg"):
            observed_sn_lptg_profile = tuple(
                parameters.get(name) for name in sn_lptg_tunable_names
            )
            if (
                observed_sn_lptg_profile
                not in sn_lptg_approved_calibration_profiles
            ):
                raise ValueError(
                    "SN-LPTG tunable parameters must equal one approved "
                    "calibration profile"
                )
        for name in (
            "scan_topic",
            "drive_topic",
            "marker_topic",
            "debug_scan_topic",
            "raceline_map_topic",
            "global_raceline_state_topic",
            "global_speed_state_topic",
            "local_time_gain_state_topic",
            "sn_lptg_state_topic",
            "sn_lptg_handoff_state_topic",
        ):
            if name in parameters:
                _topic(parameters[name], "{} parameter".format(name))
    elif payload == (
        "vda_rhp_benchmark",
        "vda_rhp_battle_fast2_baseline",
    ):
        expected = {
            "scan_topic": "/scan",
            "drive_topic": PLANNER_DRIVE_TOPIC,
            "marker_topic": "/vda_rhp/battle_fast2/arrow",
            "debug_scan_topic": "/vda_rhp/battle_fast2/front_scan",
        }
        allowed = common | set(expected)
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        for name, value in expected.items():
            if parameters.get(name) != value:
                raise ValueError(
                    "battle_fast2 baseline {} must equal {}".format(name, value)
                )
            _topic(value, "{} parameter".format(name))
    elif payload == ("vda_rhp_benchmark", "vda_rhp_zero_command"):
        allowed = common | {"output_topic", "publish_rate_hz"}
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        if "output_topic" in parameters:
            _topic(parameters["output_topic"], "output_topic parameter")
            if parameters["output_topic"] == "/drive":
                raise ValueError("output_topic parameter must remain private")
        if "publish_rate_hz" in parameters:
            try:
                rate = float(parameters["publish_rate_hz"])
            except ValueError:
                raise ValueError("publish_rate_hz parameter must be numeric")
            if not math.isfinite(rate) or rate <= 0.0:
                raise ValueError("publish_rate_hz parameter must be positive")
    elif payload == ("vda_rhp_planner", "vda_rhp_controller"):
        allowed = common | {
            "output_topic",
            "vehicle_contract_path",
            "mode",
            "maximum_local_horizon_m",
            "minimum_segments",
            "minimum_remaining_distance_m",
            "boundary_position_half_window_points",
            "boundary_tangent_half_window_points",
            "maximum_speed_mps",
            "adaptive_minimum_fresh_clearance_m",
            "adaptive_minimum_committed_progress",
        }
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))
        if parameters.get("output_topic", PLANNER_DRIVE_TOPIC) != PLANNER_DRIVE_TOPIC:
            raise ValueError("RHP output_topic must remain /drive_vda_shadow")
        contract_path = parameters.get("vehicle_contract_path")
        if not contract_path or not Path(contract_path).is_absolute():
            raise ValueError("RHP vehicle_contract_path must be absolute")
        if parameters.get("mode", "fixed") not in ("fixed", "adaptive"):
            raise ValueError("RHP mode must be fixed or adaptive")
        if "maximum_local_horizon_m" in parameters:
            try:
                maximum_local_horizon = float(
                    parameters["maximum_local_horizon_m"]
                )
            except ValueError:
                raise ValueError(
                    "RHP maximum_local_horizon_m must be numeric"
                )
            if (
                not math.isfinite(maximum_local_horizon)
                or maximum_local_horizon <= 0.0
            ):
                raise ValueError(
                    "RHP maximum_local_horizon_m must be positive"
                )
        if "minimum_remaining_distance_m" in parameters:
            try:
                minimum_remaining_distance = float(
                    parameters["minimum_remaining_distance_m"]
                )
            except ValueError:
                raise ValueError(
                    "RHP minimum_remaining_distance_m must be numeric"
                )
            if (
                not math.isfinite(minimum_remaining_distance)
                or minimum_remaining_distance < 0.15
            ):
                raise ValueError(
                    "RHP minimum_remaining_distance_m is below the "
                    "tracker safety floor"
                )
        for parameter_name in (
            "minimum_segments",
            "boundary_position_half_window_points",
            "boundary_tangent_half_window_points",
        ):
            if parameter_name not in parameters:
                continue
            try:
                half_window = int(parameters[parameter_name])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "RHP {} must be an integer".format(parameter_name)
                ) from error
            if (
                str(half_window) != parameters[parameter_name]
                or half_window <= 0
            ):
                raise ValueError(
                    "RHP {} must be positive".format(parameter_name)
                )
        if "maximum_speed_mps" in parameters:
            try:
                maximum_speed = float(parameters["maximum_speed_mps"])
            except ValueError:
                raise ValueError("RHP maximum_speed_mps must be numeric")
            if (
                not math.isfinite(maximum_speed)
                or maximum_speed <= 0.0
                or maximum_speed > 5.0
            ):
                raise ValueError("RHP maximum_speed_mps is outside the safety limit")
        if "adaptive_minimum_fresh_clearance_m" in parameters:
            try:
                minimum_fresh_clearance = float(
                    parameters["adaptive_minimum_fresh_clearance_m"]
                )
            except ValueError:
                raise ValueError(
                    "RHP adaptive_minimum_fresh_clearance_m must be numeric"
                )
            if (
                not math.isfinite(minimum_fresh_clearance)
                or minimum_fresh_clearance < 0.43
            ):
                raise ValueError(
                    "RHP adaptive minimum fresh clearance is below the "
                    "physical contract"
                )
        if "adaptive_minimum_committed_progress" in parameters:
            try:
                minimum_committed_progress = float(
                    parameters["adaptive_minimum_committed_progress"]
                )
            except ValueError:
                raise ValueError(
                    "RHP adaptive_minimum_committed_progress must be numeric"
                )
            if (
                not math.isfinite(minimum_committed_progress)
                or minimum_committed_progress < 0.0
                or minimum_committed_progress
                >= PAPER_FIXED_PROGRESS_THRESHOLD
            ):
                raise ValueError(
                    "RHP adaptive minimum committed progress must remain "
                    "inside the pre-handoff interval"
                )
    else:
        unknown = set(parameters) - common
        if unknown:
            raise ValueError("unapproved ROS parameter: {}".format(sorted(unknown)))


def validate_process_payload(argv: Sequence[str]) -> None:
    """Allow only the bounded ROS payloads required by the foundation harness."""
    if len(argv) < 3:
        raise ValueError("unapproved process payload")
    if tuple(argv[1:3]) == ("bag", "record"):
        tail = tuple(argv[3:])
        index = 0
        if tail and tail[0] == "--qos-profile-overrides-path":
            if len(tail) < 3:
                raise ValueError("ros2 bag record qos path is incomplete")
            qos_path = tail[1]
            if not isinstance(qos_path, str) or not qos_path.startswith("/"):
                raise ValueError("ros2 bag record qos path must be absolute")
            index = 2
        if index >= len(tail) or tail[index] != "-o":
            raise ValueError("ros2 bag record payload requires an output")
        if index + 1 >= len(tail):
            raise ValueError("ros2 bag record output is missing")
        output = tail[index + 1]
        if not isinstance(output, str) or not output.startswith("/"):
            raise ValueError("ros2 bag record output must be absolute")
        topics = tail[index + 2:]
        if not topics:
            raise ValueError("ros2 bag record payload requires topics")
        if len(set(topics)) != len(topics):
            raise ValueError("ros2 bag record topics must not contain duplicates")
        for topic in topics:
            try:
                _topic(topic, "ros2 bag record topic")
            except ValueError:
                raise ValueError("ros2 bag record topic is not an absolute topic")
        return
    if argv[1] != "run" or len(argv) < 4:
        raise ValueError("unapproved process payload")
    payload = (argv[2], argv[3])
    if payload not in APPROVED_RUN_PAYLOADS:
        raise ValueError("unapproved process payload: {}".format(payload))
    application, ros_arguments = split_and_validate_ros_arguments(argv[4:])
    parameters = _ros_parameters(ros_arguments)
    _validate_node_parameters(payload, parameters)
    if payload == ("vda_rhp_benchmark", "vda_rhp_run_case"):
        application = list(application)
        modes = [mode for mode in ("--monitor", "--relay") if mode in application]
        if len(modes) != 1:
            raise ValueError("case-runner child payload requires one internal mode")
        valued_options = {
            "--events-path",
            "--status-topic",
            "--planner-topic",
            "--input-topic",
            "--output-topic",
        }
        parsed_options = {}
        index = 0
        while index < len(application):
            token = application[index]
            if token in ("--monitor", "--relay"):
                index += 1
            elif token in valued_options and index + 1 < len(application):
                if token in parsed_options:
                    raise ValueError(
                        "duplicate case-runner child argument: {}".format(token)
                    )
                parsed_options[token] = application[index + 1]
                index += 2
            else:
                raise ValueError("unapproved case-runner child argument: {}".format(token))
        mode = modes[0]
        allowed_options = (
            {"--events-path", "--status-topic", "--planner-topic"}
            if mode == "--monitor"
            else {"--input-topic", "--output-topic"}
        )
        if mode == "--relay" and "--events-path" in parsed_options:
            raise ValueError("relay event channel is runner-owned")
        unexpected_options = set(parsed_options) - allowed_options
        if unexpected_options:
            raise ValueError(
                "unapproved {} child arguments: {}".format(
                    mode[2:], sorted(unexpected_options)
                )
            )
        if mode == "--monitor" and "--events-path" not in parsed_options:
            raise ValueError("monitor child requires --events-path")
        if mode == "--relay":
            for required in ("--input-topic", "--output-topic"):
                if required not in parsed_options:
                    raise ValueError("relay child requires {}".format(required))
            for required in ("--input-topic", "--output-topic"):
                _topic(parsed_options[required], "relay {}".format(required))
                if parsed_options[required] == "/drive":
                    raise ValueError("relay {} must remain private".format(required))
            if parsed_options["--input-topic"] == parsed_options["--output-topic"]:
                raise ValueError("relay input and output topics must differ")
        for topic_option in ("--status-topic", "--planner-topic"):
            if topic_option in parsed_options:
                _topic(parsed_options[topic_option], "monitor {}".format(topic_option))
        if "--events-path" in parsed_options and not parsed_options[
            "--events-path"
        ].startswith("/"):
            raise ValueError("case-runner --events-path must be absolute")
    else:
        if application:
            raise ValueError(
                "unapproved ROS node application argument: {}".format(
                    application[0]
                )
            )


def validate_process_role_payload(role: str, argv: Sequence[str]) -> None:
    """Bind every privileged child payload to its lifecycle role."""
    command = tuple(argv[1:4])
    if tuple(argv[1:3]) == ("bag", "record"):
        if role != "infrastructure":
            raise ValueError("rosbag payload requires infrastructure role")
        return
    if command == ("run", "f1tenth_gym_ros_bridge", "f1tenth_gym_bridge"):
        if role != "simulator":
            raise ValueError("bridge payload requires simulator role")
        return
    if command == (
        "run",
        "spaceracing_2026",
        "bdevan5_ftg_functional",
    ):
        if role != "controller":
            raise ValueError(
                "BDEvan5 FTG functional payload requires controller role"
            )
        return
    if command in {
        (
            "run",
            "spaceracing_2026",
            "disparity_extender_functional",
        ),
        (
            "run",
            "spaceracing_2026",
            "global_centerline_pure_pursuit",
        ),
    }:
        if role != "controller":
            raise ValueError("paper baseline payload requires controller role")
        return
    if command in {
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_highspeed",
        ),
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_highspeed_fresh",
        ),
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_continuous",
        ),
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_local_time_gain",
        ),
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_sn_lptg",
        ),
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_sn_lptg_async_shadow",
        ),
        (
            "run",
            "spaceracing_2026",
            "mapless_rh_sn_lptg_async_active",
        ),
    }:
        if role != "controller":
            raise ValueError(
                "mapless high-speed payload requires controller role"
            )
        return
    if command == (
        "run",
        "vda_rhp_benchmark",
        "vda_rhp_battle_fast2_baseline",
    ):
        if role != "controller":
            raise ValueError(
                "battle_fast2 baseline payload requires controller role"
            )
        return
    if command == ("run", "vda_rhp_benchmark", "vda_rhp_zero_command"):
        if role == "relay":
            raise ValueError("relay role requires internal relay payload")
        if role != "controller":
            raise ValueError("zero-command payload requires controller role")
        return
    if command == ("run", "vda_rhp_planner", "vda_rhp_controller"):
        if role != "controller":
            raise ValueError("RHP controller payload requires controller role")
        return
    if command == ("run", "vda_rhp_benchmark", "vda_rhp_run_case"):
        relay_mode = "--relay" in argv
        monitor_mode = "--monitor" in argv
        if relay_mode and role != "relay":
            raise ValueError("relay payload requires relay role")
        if monitor_mode and role != "evaluator":
            raise ValueError("monitor payload requires evaluator role")
        if role == "relay" and not relay_mode:
            raise ValueError("relay role requires internal relay payload")
        return
    raise ValueError("process payload has no approved lifecycle role binding")


def derive_child_environment(
    parent: Mapping[str, str],
    ros_domain_id: int,
    vehicle_ros_domain_id: int,
    overrides: Mapping[str, str],
) -> Dict[str, str]:
    """Build a child-only environment in the reserved localhost domain."""
    domain = _integer(ros_domain_id, "ros_domain_id")
    vehicle_domain = _integer(vehicle_ros_domain_id, "vehicle_ros_domain_id", 0)
    if domain == vehicle_domain:
        raise ValueError("simulation domain must differ from vehicle domain")
    if not 120 <= domain <= 179:
        raise ValueError("ros_domain_id must be in inclusive range 120..179")
    if not all(
        isinstance(key, str) and isinstance(value, str)
        for mapping in (parent, overrides)
        for key, value in mapping.items()
    ):
        raise TypeError("child environment keys and values must be strings")
    _validate_process_environment(overrides)
    child = {
        key: value
        for key, value in parent.items()
        if _inherited_environment_key(key)
        and not _sensitive_environment_key(key)
        and not contains_credential_url(value)
    }
    child.update(dict(overrides))
    child["ROS_DOMAIN_ID"] = str(domain)
    child["ROS_LOCALHOST_ONLY"] = "1"
    return child


@dataclass(frozen=True)
class ProcessSpec:
    """A validated immutable child-process contract."""

    name: str
    role: str
    argv: Tuple[str, ...]
    environment: Mapping[str, str]
    startup_timeout_s: float
    shutdown_timeout_s: float
    required: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProcessSpec":
        if not isinstance(data, Mapping):
            raise TypeError("process must be a mapping")
        allowed = {
            "name",
            "role",
            "argv",
            "environment",
            "startup_timeout_s",
            "shutdown_timeout_s",
            "required",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError("unknown process keys: {}".format(sorted(unknown)))
        missing = allowed - {"environment"} - set(data)
        if missing:
            raise ValueError("missing process keys: {}".format(sorted(missing)))

        name = _component(data["name"], "process name")
        role = data["role"]
        if not isinstance(role, str) or role not in PROCESS_ROLES:
            raise ValueError("process role must be one of {}".format(sorted(PROCESS_ROLES)))
        raw_argv = data["argv"]
        if not isinstance(raw_argv, (list, tuple)) or not raw_argv:
            raise ValueError("process argv must be a non-empty list")
        if not all(isinstance(token, str) and token for token in raw_argv):
            raise TypeError("process argv tokens must be non-empty strings")
        if raw_argv[0] not in APPROVED_EXECUTABLES:
            raise ValueError("unapproved process executable: {}".format(raw_argv[0]))
        validate_process_payload(tuple(raw_argv))
        validate_process_role_payload(role, tuple(raw_argv))
        argv = normalize_ros_argv(raw_argv)

        raw_environment = data.get("environment", {})
        if not isinstance(raw_environment, Mapping):
            raise TypeError("process environment must be a mapping")
        if not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_environment.items()
        ):
            raise TypeError("process environment keys and values must be strings")
        _validate_process_environment(raw_environment)
        environment = MappingProxyType(dict(raw_environment))
        return cls(
            name=name,
            role=role,
            argv=argv,
            environment=environment,
            startup_timeout_s=_positive_finite(
                data["startup_timeout_s"], "startup_timeout_s"
            ),
            shutdown_timeout_s=_positive_finite(
                data["shutdown_timeout_s"], "shutdown_timeout_s"
            ),
            required=_boolean(data["required"], "required"),
        )

    def to_dict(self) -> Dict[str, Any]:
        resolved = {
            "name": self.name,
            "role": self.role,
            "argv": list(self.argv),
            "startup_timeout_s": self.startup_timeout_s,
            "shutdown_timeout_s": self.shutdown_timeout_s,
            "required": self.required,
        }
        if self.environment:
            resolved["environment"] = dict(self.environment)
        return resolved


_CASE_FIELDS = {
    "case_id",
    "run_id",
    "method",
    "track",
    "seed",
    "ros_domain_id",
    "vehicle_ros_domain_id",
    "ros_localhost_only",
    "duration_s",
    "bridge_drive_topic",
    "planner_drive_topic",
    "auto_reset_on_collision",
    "relay_enabled",
    "topics",
    "processes",
}


def _validate_case_vehicle_contract(
    data: Mapping[str, Any], processes: Sequence[ProcessSpec]
) -> None:
    bridge_parameters = [
        ros_parameters(process.argv)
        for process in processes
        if tuple(process.argv[2:4])
        == ("f1tenth_gym_ros_bridge", "f1tenth_gym_bridge")
    ]
    configured_in_manifest = bool(
        set(data)
        & (set(RESOLVED_VEHICLE_CONTRACT) | VEHICLE_CONTRACT_BINDING_FIELDS)
    )
    if not bridge_parameters and not configured_in_manifest:
        return

    if len(bridge_parameters) != 1:
        raise ValueError("vehicle contract requires exactly one simulator bridge")
    missing = set(RESOLVED_VEHICLE_CONTRACT) - set(data)
    if missing:
        raise ValueError(
            "vehicle contract missing manifest field {}".format(
                sorted(missing)[0]
            )
        )

    parameters = bridge_parameters[0]
    strict_binding = (
        data.get("benchmark_mode") is True
        or parameters.get("benchmark_mode", "").lower() == "true"
        or bool(set(data) & VEHICLE_CONTRACT_BINDING_FIELDS)
        or bool(set(parameters) & VEHICLE_CONTRACT_BINDING_FIELDS)
    )
    if strict_binding:
        binding_missing = VEHICLE_CONTRACT_BINDING_FIELDS - set(data)
        if binding_missing:
            raise ValueError(
                "vehicle contract missing manifest binding field {}".format(
                    sorted(binding_missing)[0]
                )
            )
        contract_path = data["vehicle_contract_path"]
        contract_sha256 = data["vehicle_contract_sha256"]
        if (
            not isinstance(contract_path, str)
            or not Path(contract_path).is_absolute()
        ):
            raise ValueError("vehicle_contract_path must be an absolute path")
        if (
            not isinstance(contract_sha256, str)
            or _SHA256_PATTERN.fullmatch(contract_sha256) is None
        ):
            raise ValueError(
                "vehicle_contract_sha256 must be 64 lowercase hex digits"
            )
        for name, expected in (
            ("vehicle_contract_path", contract_path),
            ("vehicle_contract_sha256", contract_sha256),
        ):
            if parameters.get(name) != expected:
                raise ValueError(
                    "vehicle contract bridge parameter {} disagrees with "
                    "manifest".format(name)
                )
    for name, expected in RESOLVED_VEHICLE_CONTRACT.items():
        value = data[name]
        is_number = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
        )
        is_resolved = is_number and math.isfinite(float(value))
        is_resolved = is_resolved and math.isclose(
            float(value), expected, rel_tol=0.0, abs_tol=1.0e-12
        )
        if not is_resolved:
            raise ValueError(
                "vehicle contract manifest field {} must equal {}".format(
                    name, expected
                )
            )
        if name not in parameters:
            raise ValueError(
                "vehicle contract missing bridge parameter {}".format(name)
            )
        if not math.isclose(
            float(parameters[name]), float(value), rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise ValueError(
                "vehicle contract bridge parameter {} disagrees with "
                "manifest".format(name)
            )


def _validate_case_randomization_contract(
    data: Mapping[str, Any], processes: Sequence[ProcessSpec]
) -> None:
    """Bind optional formal scan RNG/start-pose metadata to the bridge argv.

    Historical cases predate this contract and intentionally keep the Gym
    compatibility defaults.  New formal randomized cases must provide each
    field on both surfaces, and the benchmark ``seed`` must be the seed that
    actually reaches the simulator rather than a provenance-only label.
    """

    bridge_parameters = [
        ros_parameters(process.argv)
        for process in processes
        if tuple(process.argv[2:4])
        == ("f1tenth_gym_ros_bridge", "f1tenth_gym_bridge")
    ]
    if len(bridge_parameters) != 1:
        return
    parameters = bridge_parameters[0]
    configured = bool(
        {"scan_seed", "start_index"} & (set(data) | set(parameters))
    )
    if not configured:
        return
    for name in ("scan_seed", "start_index"):
        if name not in data or name not in parameters:
            raise ValueError(
                "formal randomization field {} must be bound in both the "
                "manifest and bridge parameters".format(name)
            )
        manifest_value = _integer(data[name], name, 0)
        try:
            parameter_value = int(parameters[name])
        except ValueError:
            raise ValueError("bridge {} parameter must be an integer".format(name))
        if str(parameter_value) != parameters[name].strip():
            raise ValueError(
                "bridge {} parameter must be a canonical integer".format(name)
            )
        if manifest_value != parameter_value:
            raise ValueError(
                "bridge {} parameter disagrees with manifest".format(name)
            )
        if name == "scan_seed" and manifest_value > 0xFFFFFFFF:
            raise ValueError("scan_seed must be in 0..4294967295")
    if _integer(data["seed"], "seed", 0) != _integer(
        data["scan_seed"], "scan_seed", 0
    ):
        raise ValueError("manifest seed must equal the effective scan_seed")


@dataclass(frozen=True)
class CaseManifest:
    """A deeply immutable, fully resolved case snapshot."""

    case_id: str
    run_id: str
    method: str
    track: str
    seed: int
    ros_domain_id: int
    vehicle_ros_domain_id: int
    ros_localhost_only: bool
    duration_s: float
    bridge_drive_topic: str
    planner_drive_topic: str
    auto_reset_on_collision: bool
    relay_enabled: bool
    topics: Tuple[str, ...]
    processes: Tuple[ProcessSpec, ...]
    extra: Mapping[str, Any]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CaseManifest":
        if not isinstance(data, Mapping):
            raise TypeError("manifest must be a mapping")
        data = _resolve_case_vehicle_contract_uri(data)
        missing = _CASE_FIELDS - set(data)
        if missing:
            raise ValueError("missing manifest keys: {}".format(sorted(missing)))

        method = _component(data["method"], "method")
        domain = _integer(data["ros_domain_id"], "ros_domain_id")
        if not 120 <= domain <= 179:
            raise ValueError("ros_domain_id must be in inclusive range 120..179")
        vehicle_domain = _integer(
            data["vehicle_ros_domain_id"], "vehicle_ros_domain_id", 0
        )
        if domain == vehicle_domain:
            raise ValueError("ros_domain_id must differ from vehicle_ros_domain_id")
        localhost_only = _boolean(data["ros_localhost_only"], "ros_localhost_only")
        if not localhost_only:
            raise ValueError("ros_localhost_only must be true")
        auto_reset = _boolean(
            data["auto_reset_on_collision"], "auto_reset_on_collision"
        )
        if auto_reset:
            raise ValueError("auto_reset_on_collision must be false")

        bridge_topic = _topic(data["bridge_drive_topic"], "bridge_drive_topic")
        planner_topic = _topic(data["planner_drive_topic"], "planner_drive_topic")
        if bridge_topic != BRIDGE_DRIVE_TOPIC:
            raise ValueError(
                "bridge_drive_topic private endpoint must equal {}".format(
                    BRIDGE_DRIVE_TOPIC
                )
            )
        if planner_topic != PLANNER_DRIVE_TOPIC:
            raise ValueError(
                "planner_drive_topic private endpoint must equal {}".format(
                    PLANNER_DRIVE_TOPIC
                )
            )

        raw_topics = data["topics"]
        if not isinstance(raw_topics, (list, tuple)) or not raw_topics:
            raise TypeError("topics must be a non-empty list")
        topics = tuple(_topic(topic, "topics") for topic in raw_topics)
        if len(set(topics)) != len(topics):
            raise ValueError("topics must not contain duplicates")
        required_topics = {
            "/scan",
            "/odom",
            planner_topic,
            "/f1tenth_gym/experiment_status",
        }
        absent_topics = required_topics - set(topics)
        if absent_topics:
            raise ValueError("topics missing required entries: {}".format(sorted(absent_topics)))

        raw_processes = data["processes"]
        if not isinstance(raw_processes, (list, tuple)) or not raw_processes:
            raise TypeError("processes must be a non-empty list")
        processes = tuple(ProcessSpec.from_dict(item) for item in raw_processes)
        _validate_case_vehicle_contract(data, processes)
        _validate_case_randomization_contract(data, processes)
        names = [process.name for process in processes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate process name")
        controller_identities = {
            CONTROLLER_METHOD_IDENTITIES.get(tuple(process.argv[2:4]))
            for process in processes
            if process.role == "controller"
        }
        if not controller_identities or controller_identities != {method}:
            raise ValueError(
                "method must match the controller executable identity"
            )
        if method == "battle_fast2_download_baseline":
            if data.get("baseline_source_sha256") != FROZEN_BATTLE_FAST2_SHA256:
                raise ValueError(
                    "baseline_source_sha256 must bind the frozen battle_fast2 bytes"
                )
            if (
                data.get("baseline_source_size_bytes")
                != FROZEN_BATTLE_FAST2_SIZE_BYTES
            ):
                raise ValueError(
                    "baseline_source_size_bytes must bind the frozen battle_fast2 bytes"
                )
        if method == "bdevan5_ftg_functional":
            for name, expected in BDEVAN5_FTG_PROVENANCE.items():
                if data.get(name) != expected:
                    raise ValueError(
                        "{} must bind the pinned BDEvan5 FTG provenance".format(
                            name
                        )
                    )
        relay_enabled = _boolean(data["relay_enabled"], "relay_enabled")
        relay_count = sum(process.role == "relay" for process in processes)
        if relay_enabled and relay_count != 1:
            raise ValueError("relay_enabled requires exactly one relay process")
        if not relay_enabled and relay_count:
            raise ValueError("relay process requires relay_enabled=true")
        for process in processes:
            payload = tuple(process.argv[2:4])
            parameters = ros_parameters(process.argv)
            if payload in {
                ("spaceracing_2026", "mapless_rh_highspeed"),
                ("spaceracing_2026", "mapless_rh_highspeed_fresh"),
                ("spaceracing_2026", "mapless_rh_continuous"),
                ("spaceracing_2026", "mapless_rh_local_time_gain"),
                ("spaceracing_2026", "mapless_rh_sn_lptg"),
                ("spaceracing_2026", "bdevan5_ftg_functional"),
                ("spaceracing_2026", "disparity_extender_functional"),
                ("spaceracing_2026", "global_centerline_pure_pursuit"),
                (
                    "vda_rhp_benchmark",
                    "vda_rhp_battle_fast2_baseline",
                ),
            }:
                output_topic = parameters["drive_topic"]
                if output_topic == bridge_topic:
                    raise ValueError(
                        "non-relay process cannot publish to bridge_drive_topic"
                    )
                if output_topic != planner_topic:
                    raise ValueError(
                        "controller drive_topic must equal planner_drive_topic"
                    )
            elif payload == ("vda_rhp_benchmark", "vda_rhp_zero_command"):
                output_topic = parameters.get(
                    "output_topic", "/drive_vda_shadow"
                )
                if output_topic == bridge_topic:
                    raise ValueError(
                        "non-relay process cannot publish to bridge_drive_topic"
                    )
                if output_topic != planner_topic:
                    raise ValueError(
                        "controller output_topic must equal planner_drive_topic"
                    )
            elif payload == ("vda_rhp_planner", "vda_rhp_controller"):
                output_topic = parameters.get(
                    "output_topic", "/drive_vda_shadow"
                )
                if output_topic != planner_topic:
                    raise ValueError(
                        "RHP output_topic must equal planner_drive_topic"
                    )
                if parameters.get("vehicle_contract_path") != data.get(
                    "vehicle_contract_path"
                ):
                    raise ValueError(
                        "RHP vehicle_contract_path disagrees with manifest"
                    )
            elif payload == (
                "spaceracing_2026",
                "global_centerline_pure_pursuit",
            ):
                if parameters["drive_topic"] != planner_topic:
                    raise ValueError(
                        "global Pure Pursuit drive_topic disagrees with manifest"
                    )
                if parameters["centerline_csv"] != data.get("centerline_csv"):
                    raise ValueError(
                        "global Pure Pursuit centerline disagrees with manifest"
                    )
                if int(parameters["start_index"]) != int(
                    data.get("start_index", -1)
                ):
                    raise ValueError(
                        "global Pure Pursuit start_index disagrees with manifest"
                    )
            elif payload == (
                "f1tenth_gym_ros_bridge",
                "f1tenth_gym_bridge",
            ):
                configured_drive = parameters.get("drive_topic")
                if configured_drive is not None and configured_drive != bridge_topic:
                    raise ValueError(
                        "simulator drive_topic must equal bridge_drive_topic"
                    )
                hold_in_manifest = "benchmark_hold_until_command" in data
                hold_in_parameters = "benchmark_hold_until_command" in parameters
                if hold_in_manifest != hold_in_parameters:
                    raise ValueError(
                        "benchmark_hold_until_command must be bound in both "
                        "the manifest and bridge parameters"
                    )
                if hold_in_manifest:
                    manifest_hold = _boolean(
                        data["benchmark_hold_until_command"],
                        "benchmark_hold_until_command",
                    )
                    parameter_hold = (
                        parameters["benchmark_hold_until_command"].lower()
                        == "true"
                    )
                    if manifest_hold != parameter_hold:
                        raise ValueError(
                            "bridge benchmark_hold_until_command disagrees "
                            "with manifest"
                        )
                    if parameters.get("timestep") != "0.02":
                        raise ValueError(
                            "held benchmark requires explicit timestep:=0.02"
                        )
            elif process.role == "relay":
                for option, expected in (
                    ("--input-topic", planner_topic),
                    ("--output-topic", bridge_topic),
                ):
                    index = process.argv.index(option)
                    if process.argv[index + 1] != expected:
                        raise ValueError(
                            "relay {} must match manifest endpoint".format(option)
                        )

        if data.get("benchmark_hold_until_command") is True and not relay_enabled:
            raise ValueError(
                "benchmark_hold_until_command requires relay_enabled=true"
            )

        return cls(
            case_id=_component(data["case_id"], "case_id"),
            run_id=_component(data["run_id"], "run_id"),
            method=method,
            track=_component(data["track"], "track"),
            seed=_integer(data["seed"], "seed", 0),
            ros_domain_id=domain,
            vehicle_ros_domain_id=vehicle_domain,
            ros_localhost_only=localhost_only,
            duration_s=_positive_finite(data["duration_s"], "duration_s"),
            bridge_drive_topic=bridge_topic,
            planner_drive_topic=planner_topic,
            auto_reset_on_collision=auto_reset,
            relay_enabled=relay_enabled,
            topics=topics,
            processes=processes,
            extra=_freeze({key: value for key, value in data.items() if key not in _CASE_FIELDS}),
        )

    def child_environment(
        self, parent: Mapping[str, str], process: ProcessSpec
    ) -> Dict[str, str]:
        return derive_child_environment(
            parent,
            self.ros_domain_id,
            self.vehicle_ros_domain_id,
            process.environment,
        )

    def to_dict(self) -> Dict[str, Any]:
        resolved = {
            "case_id": self.case_id,
            "run_id": self.run_id,
            "method": self.method,
            "track": self.track,
            "seed": self.seed,
            "ros_domain_id": self.ros_domain_id,
            "vehicle_ros_domain_id": self.vehicle_ros_domain_id,
            "ros_localhost_only": self.ros_localhost_only,
            "duration_s": self.duration_s,
            "bridge_drive_topic": self.bridge_drive_topic,
            "planner_drive_topic": self.planner_drive_topic,
            "auto_reset_on_collision": self.auto_reset_on_collision,
            "relay_enabled": self.relay_enabled,
        }
        resolved.update(_thaw(self.extra))
        resolved["topics"] = list(self.topics)
        resolved["processes"] = [process.to_dict() for process in self.processes]
        return resolved


@dataclass(frozen=True)
class HostRunOptions:
    """Validated identity and isolation fields required by the host wrapper."""

    run_id: str
    method: str
    track: str
    seed: int
    ros_domain_id: int
    vehicle_ros_domain_id: int
    ros_localhost_only: bool

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "HostRunOptions":
        required = {
            "run_id",
            "method",
            "track",
            "seed",
            "ros_domain_id",
            "vehicle_ros_domain_id",
            "ros_localhost_only",
        }
        missing = required - set(data)
        if missing:
            raise ValueError("missing host options: {}".format(sorted(missing)))
        domain = _integer(data["ros_domain_id"], "ros_domain_id")
        if not 120 <= domain <= 179:
            raise ValueError("ros_domain_id must be in inclusive range 120..179")
        vehicle_domain = _integer(
            data["vehicle_ros_domain_id"], "vehicle_ros_domain_id", 0
        )
        if domain == vehicle_domain:
            raise ValueError("simulation domain must differ from vehicle domain")
        localhost = _boolean(data["ros_localhost_only"], "ros_localhost_only")
        if not localhost:
            raise ValueError("ros_localhost_only must be true")
        return cls(
            run_id=_component(data["run_id"], "run_id"),
            method=_component(data["method"], "method"),
            track=_component(data["track"], "track"),
            seed=_integer(data["seed"], "seed", 0),
            ros_domain_id=domain,
            vehicle_ros_domain_id=vehicle_domain,
            ros_localhost_only=localhost,
        )

    def manifest_overrides(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "method": self.method,
            "track": self.track,
            "seed": self.seed,
            "ros_domain_id": self.ros_domain_id,
            "vehicle_ros_domain_id": self.vehicle_ros_domain_id,
            "ros_localhost_only": self.ros_localhost_only,
        }


def validate_host_options(
    run_id: str,
    method: str,
    track: str,
    seed: int,
    ros_domain_id: int,
    vehicle_ros_domain_id: int,
    ros_localhost_only: bool,
) -> HostRunOptions:
    """Shell-friendly adapter for host argument validation."""
    return HostRunOptions.from_mapping(
        {
            "run_id": run_id,
            "method": method,
            "track": track,
            "seed": seed,
            "ros_domain_id": ros_domain_id,
            "vehicle_ros_domain_id": vehicle_ros_domain_id,
            "ros_localhost_only": ros_localhost_only,
        }
    )
