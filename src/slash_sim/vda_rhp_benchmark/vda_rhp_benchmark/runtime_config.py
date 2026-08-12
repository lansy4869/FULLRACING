"""Resolve immutable benchmark runtime configuration from install or source."""

import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, Optional

import yaml

from vda_rhp_core.vehicle_contract import (
    VEHICLE_CONTRACT_ABS_TOLERANCE,
    VehicleContract,
    validate_vehicle_contract,
)

from .verdict import GateSet


PACKAGE_NAME = "vda_rhp_benchmark"
ALLOWED_CONFIG_NAMES = frozenset(
    {"bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"}
)
_ZERO_COMMAND_TOPICS = (
    ("/scan", "sensor_msgs/msg/LaserScan"),
    ("/odom", "nav_msgs/msg/Odometry"),
    ("/drive_vda_shadow", "ackermann_msgs/msg/AckermannDriveStamped"),
    (
        "/f1tenth_gym/experiment_status",
        "vda_rhp_msgs/msg/ExperimentStatus",
    ),
    ("/vda_benchmark/ground_truth/odom", "nav_msgs/msg/Odometry"),
)
_RHP_2025_FUNCTIONAL_TOPICS = _ZERO_COMMAND_TOPICS + (
    ("/vda_rhp/planner_debug", "vda_rhp_msgs/msg/PlannerDebug"),
    ("/vda_rhp/planner_profiling", "vda_rhp_msgs/msg/PlannerProfiling"),
    ("/vda_rhp/committed_trajectory", "nav_msgs/msg/Path"),
)
_VDA_RHP_FULL_TOPICS = _RHP_2025_FUNCTIONAL_TOPICS + (
    ("/vda_rhp/temporal_corridor", "vda_rhp_msgs/msg/TemporalCorridor"),
)
_MAPLESS_RH_CONTINUOUS_TOPICS = _ZERO_COMMAND_TOPICS + (
    (
        "/battle_fast2/adaptive_speed_debug",
        "std_msgs/msg/Float32MultiArray",
    ),
    ("/mapless_rh/continuous_state", "std_msgs/msg/Float32MultiArray"),
)
_MAPLESS_RH_LOCAL_TIME_GAIN_TOPICS = _MAPLESS_RH_CONTINUOUS_TOPICS + (
    (
        "/mapless_rh/local_time_gain_state",
        "std_msgs/msg/Float32MultiArray",
    ),
)
_MAPLESS_RH_SN_LPTG_TOPICS = _MAPLESS_RH_CONTINUOUS_TOPICS + (
    (
        "/mapless_rh/sn_lptg_state",
        "std_msgs/msg/Float32MultiArray",
    ),
)
_MAPLESS_RH_SN_LPTG_ASYNC_ACTIVE_TOPICS = _MAPLESS_RH_SN_LPTG_TOPICS + (
    (
        "/mapless_rh/sn_lptg_handoff_state",
        "std_msgs/msg/Float32MultiArray",
    ),
)
_METHOD_TOPIC_AUTHORITY = MappingProxyType(
    {
        "battle_fast2_download_baseline": _ZERO_COMMAND_TOPICS,
        "bdevan5_ftg_functional": _ZERO_COMMAND_TOPICS,
        "disparity_extender_functional": _ZERO_COMMAND_TOPICS,
        "global_centerline_pure_pursuit": _ZERO_COMMAND_TOPICS,
        "mapless_rh_highspeed_hybrid": _ZERO_COMMAND_TOPICS,
        "mapless_rh_highspeed_hybrid_fresh": _ZERO_COMMAND_TOPICS,
        "mapless_rh_continuous_v8": _MAPLESS_RH_CONTINUOUS_TOPICS,
        "mapless_rh_local_time_gain_v9": (
            _MAPLESS_RH_LOCAL_TIME_GAIN_TOPICS
        ),
        "mapless_rh_sn_lptg_v10": _MAPLESS_RH_SN_LPTG_TOPICS,
        "mapless_rh_sn_lptg_async_shadow_v11": (
            _MAPLESS_RH_SN_LPTG_TOPICS
        ),
        "mapless_rh_sn_lptg_async_active_v12": (
            _MAPLESS_RH_SN_LPTG_ASYNC_ACTIVE_TOPICS
        ),
        "zero_command": _ZERO_COMMAND_TOPICS,
        "rhp_2025_functional": _RHP_2025_FUNCTIONAL_TOPICS,
        "vda_rhp_full": _VDA_RHP_FULL_TOPICS,
    }
)
_GATE_PROFILE_BY_METHOD = MappingProxyType(
    {
        "battle_fast2_download_baseline": "foundation",
        "bdevan5_ftg_functional": "foundation",
        "disparity_extender_functional": "foundation",
        "global_centerline_pure_pursuit": "foundation",
        "mapless_rh_highspeed_hybrid": "foundation",
        "mapless_rh_highspeed_hybrid_fresh": "foundation",
        "mapless_rh_continuous_v8": "foundation_continuous",
        "mapless_rh_local_time_gain_v9": "foundation_local_time_gain",
        "mapless_rh_sn_lptg_v10": "foundation_sn_lptg",
        "mapless_rh_sn_lptg_async_shadow_v11": "foundation_sn_lptg",
        "mapless_rh_sn_lptg_async_active_v12": (
            "foundation_sn_lptg_async_active"
        ),
        "zero_command": "foundation",
        "rhp_2025_functional": "future_vda_rhp",
        "vda_rhp_full": "future_vda_rhp",
    }
)
_GATE_TOPIC_PROFILE_BY_METHOD = MappingProxyType(
    {
        "battle_fast2_download_baseline": "zero_command",
        "bdevan5_ftg_functional": "zero_command",
        "disparity_extender_functional": "zero_command",
        "global_centerline_pure_pursuit": "zero_command",
        "mapless_rh_highspeed_hybrid": "zero_command",
        "mapless_rh_highspeed_hybrid_fresh": "zero_command",
        "mapless_rh_continuous_v8": "mapless_rh_continuous_v8",
        "mapless_rh_local_time_gain_v9": (
            "mapless_rh_local_time_gain_v9"
        ),
        "mapless_rh_sn_lptg_v10": "mapless_rh_sn_lptg_v10",
        "mapless_rh_sn_lptg_async_shadow_v11": "mapless_rh_sn_lptg_v10",
        "mapless_rh_sn_lptg_async_active_v12": (
            "mapless_rh_sn_lptg_async_active_v12"
        ),
        "zero_command": "zero_command",
        "rhp_2025_functional": "vda_rhp_full",
        "vda_rhp_full": "vda_rhp_full",
    }
)
_REQUIRED_HARD_GATES = (
    "bag_integrity",
    "graph_isolation",
    "vehicle_contract",
    "collision_count",
    "reset_count",
    "command_finite",
    "simulator_and_wall_time",
)
_FOUNDATION_GATE_METRICS = (
    ("minimum_clearance_m", 0.43, None, True, True, True),
)
_FUTURE_GATE_METRICS = (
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
_GATE_PROFILE_AUTHORITY = MappingProxyType(
    {
        "foundation": ("zero_command", _FOUNDATION_GATE_METRICS),
        "foundation_continuous": (
            "mapless_rh_continuous_v8",
            _FOUNDATION_GATE_METRICS,
        ),
        "foundation_local_time_gain": (
            "mapless_rh_local_time_gain_v9",
            _FOUNDATION_GATE_METRICS,
        ),
        "foundation_sn_lptg": (
            "mapless_rh_sn_lptg_v10",
            _FOUNDATION_GATE_METRICS,
        ),
        "foundation_sn_lptg_async_active": (
            "mapless_rh_sn_lptg_async_active_v12",
            _FOUNDATION_GATE_METRICS,
        ),
        "future_vda_rhp": ("vda_rhp_full", _FUTURE_GATE_METRICS),
    }
)


def _source_config_path(name: str) -> Path:
    return Path(__file__).resolve().parents[1] / "config" / name


def _absolute_path(value: object, field_name: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("{} must be absolute".format(field_name))
    return path.resolve()


def _registered_share_path(
    share_resolver: Optional[Callable[[str], str]],
) -> Optional[Path]:
    if share_resolver is None:
        try:
            from ament_index_python.packages import (
                PackageNotFoundError,
                get_package_share_directory,
            )
        except ImportError:
            return None
        share_resolver = get_package_share_directory
    else:
        try:
            from ament_index_python.packages import PackageNotFoundError
        except ImportError:
            return _absolute_path(
                share_resolver(PACKAGE_NAME), "ament package share"
            )
    try:
        return _absolute_path(
            share_resolver(PACKAGE_NAME), "ament package share"
        )
    except PackageNotFoundError:
        return None


def resolve_config_path(
    name: str,
    share_resolver: Optional[Callable[[str], str]] = None,
) -> Path:
    """Return one allowed regular config file without CWD-dependent lookup."""
    if not isinstance(name, str):
        raise TypeError("config name must be a string")
    if name not in ALLOWED_CONFIG_NAMES:
        raise ValueError("config name is unsafe or unknown: {!r}".format(name))

    registered_share = _registered_share_path(share_resolver)
    candidate = (
        registered_share / "config" / name
        if registered_share is not None
        else _source_config_path(name)
    ).resolve()
    if not candidate.is_file():
        raise FileNotFoundError("benchmark config is unavailable: {}".format(candidate))
    return candidate


def _validate_topic_profiles(methods: object) -> None:
    if (
        not isinstance(methods, Mapping)
        or set(methods) != set(_METHOD_TOPIC_AUTHORITY)
    ):
        raise ValueError(
            "bag_topics.yaml disagrees: bag topic profiles disagree with "
            "the code authority"
        )
    for method, expected in _METHOD_TOPIC_AUTHORITY.items():
        profile = methods.get(method)
        if not isinstance(profile, Mapping):
            raise ValueError(
                "bag_topics.yaml disagrees: bag topic profile {} disagrees "
                "with the code authority".format(method)
            )
        observed = tuple(profile.items())
        if observed != expected:
            raise ValueError(
                "bag_topics.yaml disagrees: bag topic profile {} disagrees "
                "with the code authority".format(method)
            )


def _metric_signature(gates: GateSet) -> tuple:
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


def _validate_gate_profiles(data: Mapping) -> None:
    for profile_name, authority in _GATE_PROFILE_AUTHORITY.items():
        profile = data.get(profile_name)
        if not isinstance(profile, Mapping) or set(profile) != {
            "required_topics_profile",
            "hard_gates",
            "metrics",
        }:
            raise ValueError(
                "gates.yaml disagrees: gate profile {} is invalid".format(
                    profile_name
                )
            )
        expected_topic_profile, expected_metrics = authority
        if profile["required_topics_profile"] != expected_topic_profile:
            raise ValueError(
                "gates.yaml disagrees: gate profile {} "
                "required_topics_profile is invalid".format(profile_name)
            )
        if (
            not isinstance(profile["hard_gates"], list)
            or tuple(profile["hard_gates"]) != _REQUIRED_HARD_GATES
        ):
            raise ValueError(
                "gates.yaml disagrees: gate profile {} is invalid".format(
                    profile_name
                )
            )
        try:
            parsed = GateSet.from_mapping(
                profile,
                method=profile_name,
                required_topics={},
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "gates.yaml disagrees: gate profile {} violates metric "
                "authority: {}".format(profile_name, error)
            ) from error
        if _metric_signature(parsed) != expected_metrics:
            raise ValueError(
                "gates.yaml disagrees: gate profile {} violates metric "
                "authority".format(profile_name)
            )


def load_method_topic_profile(
    method: str,
    share_resolver: Optional[Callable[[str], str]] = None,
    config_path: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
) -> Mapping[str, str]:
    """Load one ordered, typed method evidence profile from bag_topics.yaml."""
    if not isinstance(method, str) or method not in _METHOD_TOPIC_AUTHORITY:
        raise ValueError("unknown benchmark method profile")
    if config_path is not None and share_resolver is not None:
        raise ValueError("bag topic config accepts only one path resolution source")
    path = (
        _absolute_path(config_path, "bag topic config path")
        if config_path is not None
        else resolve_config_path("bag_topics.yaml", share_resolver=share_resolver)
    )
    if not path.is_file():
        raise FileNotFoundError("bag topic config is unavailable: {}".format(path))
    try:
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
                raise ValueError("expected bag topic config SHA256 is invalid")
            if digest != expected_sha256:
                raise ValueError("bag topic config changed while binding")
        data = yaml.safe_load(contents.decode("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError("bag topic config is invalid: {}".format(error))
    if not isinstance(data, Mapping):
        raise ValueError("bag topic config must be a mapping")
    methods = data.get("methods")
    version = data.get("version")
    if (
        set(data) != {"version", "methods"}
        or type(version) is not int
        or version != 1
    ):
        raise ValueError("bag topic config must contain version 1 method profiles")
    _validate_topic_profiles(methods)
    return MappingProxyType(dict(_METHOD_TOPIC_AUTHORITY[method]))


def load_gate_set(
    method: str,
    required_topics: Mapping[str, str],
    share_resolver: Optional[Callable[[str], str]] = None,
    config_path: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
) -> GateSet:
    """Load one typed gate profile from immutable gates.yaml bytes."""
    if not isinstance(method, str) or method not in _GATE_PROFILE_BY_METHOD:
        raise ValueError("unknown benchmark gate profile: {}".format(method))
    if not isinstance(required_topics, Mapping):
        raise TypeError("required_topics must be a mapping")
    if tuple(required_topics.items()) != _METHOD_TOPIC_AUTHORITY[method]:
        raise ValueError(
            "required_topics disagree with the method topic authority"
        )
    if config_path is not None and share_resolver is not None:
        raise ValueError("gate config accepts only one path resolution source")
    path = (
        _absolute_path(config_path, "gate config path")
        if config_path is not None
        else resolve_config_path("gates.yaml", share_resolver=share_resolver)
    )
    if not path.is_file():
        raise FileNotFoundError("gate config is unavailable: {}".format(path))
    try:
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
                raise ValueError("expected gate config SHA256 is invalid")
            if digest != expected_sha256:
                raise ValueError("gate config changed while binding")
        data = yaml.safe_load(contents.decode("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError("gate config is invalid: {}".format(error))
    if not isinstance(data, Mapping) or set(data) != {
        "version",
        "foundation",
        "foundation_continuous",
        "foundation_local_time_gain",
        "foundation_sn_lptg",
        "foundation_sn_lptg_async_active",
        "future_vda_rhp",
    }:
        raise ValueError("gate config must contain the exact version 1 profiles")
    if type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("gate config must contain version 1 profiles")
    _validate_gate_profiles(data)
    profile_name = _GATE_PROFILE_BY_METHOD[method]
    profile = data.get(profile_name)
    if profile["required_topics_profile"] != _GATE_TOPIC_PROFILE_BY_METHOD[method]:
        raise ValueError(
            "gates.yaml disagrees: gate profile {} required_topics_profile "
            "is invalid".format(profile_name)
        )
    return GateSet.from_mapping(
        profile,
        method=method,
        required_topics=required_topics,
    )


def validate_gate_set_vehicle_contract(
    gates: GateSet, vehicle_contract: VehicleContract
) -> None:
    """Require the clearance acceptance gate to match the vehicle authority."""

    if not isinstance(gates, GateSet):
        raise TypeError("gates must be a GateSet")
    contract = validate_vehicle_contract(vehicle_contract)
    clearance_gates = tuple(
        gate
        for gate in gates.metric_gates
        if gate.name == "minimum_clearance_m"
    )
    if len(clearance_gates) != 1:
        raise ValueError(
            "gate set must contain exactly one minimum_clearance_m gate"
        )
    gate = clearance_gates[0]
    valid = (
        gate.required is True
        and gate.minimum_inclusive is True
        and gate.minimum is not None
        and gate.maximum is None
        and math.isclose(
            float(gate.minimum),
            float(contract.minimum_footprint_clearance_m),
            rel_tol=0.0,
            abs_tol=VEHICLE_CONTRACT_ABS_TOLERANCE,
        )
    )
    if not valid:
        raise ValueError(
            "minimum_clearance_m gate disagrees with the vehicle contract"
        )


__all__ = (
    "ALLOWED_CONFIG_NAMES",
    "load_gate_set",
    "load_method_topic_profile",
    "resolve_config_path",
)
