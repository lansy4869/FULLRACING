"""Strict, ROS-free vehicle authority for VDA-RHP experiments."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
import errno
import hashlib
import math
from numbers import Real
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType

import yaml


VEHICLE_CONTRACT_ABS_TOLERANCE = 1.0e-12

RESOLVED_VEHICLE_PARAMETERS = MappingProxyType(
    {
        "vehicle_length": 0.50,
        "vehicle_width": 0.29,
        "vehicle_wheelbase": 0.25,
        "vehicle_lf": 0.125,
        "vehicle_lr": 0.125,
        "laser_x_offset": 0.12,
    }
)

F110_DEFAULT_DYNAMICS = MappingProxyType(
    {
        "mu": 1.0489,
        "C_Sf": 4.718,
        "C_Sr": 5.4562,
        "h": 0.074,
        "m": 3.74,
        "I": 0.04712,
        "s_min": -0.4189,
        "s_max": 0.4189,
        "sv_min": -3.2,
        "sv_max": 3.2,
        "v_switch": 7.319,
        "a_max": 9.51,
        "v_min": -5.0,
        "v_max": 20.0,
    }
)

_METADATA_SOURCE = "existing_f1tenth_and_validated_mincurv_configuration"
_METADATA_STATUS = "SIMULATION_ONLY_PROVISIONAL_FOR_HARDWARE"

_ROOT_KEYS = (
    "geometry",
    "safety",
    "steering",
    "dynamics",
    "f110_dynamics",
    "metadata",
)
_GROUP_KEYS = {
    "geometry": (
        "wheelbase_m",
        "lf_m",
        "lr_m",
        "vehicle_length_m",
        "vehicle_width_m",
        "laser_x_offset_m",
        "lidar_dist_m",
    ),
    "safety": (
        "minimum_footprint_clearance_m",
        "collision_check_ds_m",
    ),
    "steering": (
        "maximum_angle_rad",
        "maximum_rate_radps",
        "maximum_curvature_rate_inv_m2",
    ),
    "dynamics": (
        "maximum_acceleration_mps2",
        "conservative_brake_deceleration_mps2",
        "maximum_lateral_acceleration_mps2",
        "hardware_speed_limit_mps",
    ),
    "f110_dynamics": tuple(F110_DEFAULT_DYNAMICS),
    "metadata": ("source", "validation_status"),
}


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a numeric scalar, not bool".format(label))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be finite".format(label))
    return number


def _positive(value, label):
    number = _finite_number(value, label)
    if number <= 0.0:
        raise ValueError("{} must be positive".format(label))
    return number


def _equal(left, right):
    return math.isclose(
        float(left),
        float(right),
        rel_tol=0.0,
        abs_tol=VEHICLE_CONTRACT_ABS_TOLERANCE,
    )


@dataclass(frozen=True)
class VehicleGeometry:
    wheelbase_m: float
    lf_m: float
    lr_m: float
    length_m: float
    width_m: float
    laser_x_offset_m: float
    lidar_dist_m: float

    def __post_init__(self):
        for field in fields(self):
            value = _positive(
                getattr(self, field.name),
                "geometry.{}".format(field.name),
            )
            object.__setattr__(self, field.name, value)
        if not _equal(self.wheelbase_m, self.lf_m + self.lr_m):
            raise ValueError("geometry.wheelbase_m must equal lf_m + lr_m")
        if not _equal(self.laser_x_offset_m, self.lidar_dist_m):
            raise ValueError(
                "geometry.laser_x_offset_m must equal lidar_dist_m"
            )


@dataclass(frozen=True)
class VehicleSafety:
    minimum_footprint_clearance_m: float
    collision_check_ds_m: float

    def __post_init__(self):
        for field in fields(self):
            value = _positive(
                getattr(self, field.name),
                "safety.{}".format(field.name),
            )
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True)
class VehicleSteering:
    maximum_angle_rad: float
    maximum_rate_radps: float
    maximum_curvature_rate_inv_m2: float

    def __post_init__(self):
        for field in fields(self):
            value = _positive(
                getattr(self, field.name),
                "steering.{}".format(field.name),
            )
            object.__setattr__(self, field.name, value)
        if self.maximum_angle_rad >= 0.5 * math.pi:
            raise ValueError(
                "steering.maximum_angle_rad must be less than pi/2"
            )


@dataclass(frozen=True)
class VehicleDynamics:
    maximum_acceleration_mps2: float
    conservative_brake_deceleration_mps2: float
    maximum_lateral_acceleration_mps2: float
    hardware_speed_limit_mps: float

    def __post_init__(self):
        for field in fields(self):
            value = _positive(
                getattr(self, field.name),
                "dynamics.{}".format(field.name),
            )
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True)
class F110Dynamics:
    mu: float
    C_Sf: float
    C_Sr: float
    h: float
    m: float
    I: float
    s_min: float
    s_max: float
    sv_min: float
    sv_max: float
    v_switch: float
    a_max: float
    v_min: float
    v_max: float

    def __post_init__(self):
        for field in fields(self):
            value = _finite_number(
                getattr(self, field.name),
                "f110_dynamics.{}".format(field.name),
            )
            object.__setattr__(self, field.name, value)
        positive_names = (
            "mu",
            "C_Sf",
            "C_Sr",
            "h",
            "m",
            "I",
            "v_switch",
            "a_max",
        )
        for name in positive_names:
            if getattr(self, name) <= 0.0:
                raise ValueError(
                    "f110_dynamics.{} must be positive".format(name)
                )
        for minimum, maximum in (
            ("s_min", "s_max"),
            ("sv_min", "sv_max"),
            ("v_min", "v_max"),
        ):
            if not getattr(self, minimum) < 0.0 < getattr(self, maximum):
                raise ValueError(
                    "f110_dynamics.{} and {} must straddle zero".format(
                        minimum, maximum
                    )
                )

    def to_dict(self):
        return {
            field.name: getattr(self, field.name) for field in fields(self)
        }


@dataclass(frozen=True)
class VehicleMetadata:
    source: str
    validation_status: str

    def __post_init__(self):
        if self.source != _METADATA_SOURCE:
            raise ValueError(
                "metadata.source is not the frozen foundation source"
            )
        if self.validation_status != _METADATA_STATUS:
            raise ValueError(
                "metadata.validation_status is not the provisional "
                "hardware status"
            )


@dataclass(frozen=True)
class VehicleContract:
    """Complete immutable contract with legacy flat geometry compatibility.

    Every dataclass field is numeric so Phase-1 consumers using
    :func:`dataclasses.replace` remain source-compatible. Typed semantic groups
    are exposed through read-only properties below.
    """

    length_m: float
    width_m: float
    wheelbase_m: float
    lf_m: float
    lr_m: float
    lidar_dist_m: float
    laser_x_offset_m: float = 0.12
    minimum_footprint_clearance_m: float = 0.43
    collision_check_ds_m: float = 0.10
    maximum_angle_rad: float = 0.42
    maximum_rate_radps: float = 1.40
    maximum_curvature_rate_inv_m2: float = 3.0
    maximum_acceleration_mps2: float = 3.0
    conservative_brake_deceleration_mps2: float = 5.0
    maximum_lateral_acceleration_mps2: float = 6.0
    hardware_speed_limit_mps: float = 5.0
    mu: float = 1.0489
    C_Sf: float = 4.718
    C_Sr: float = 5.4562
    h: float = 0.074
    m: float = 3.74
    I: float = 0.04712
    s_min: float = -0.4189
    s_max: float = 0.4189
    sv_min: float = -3.2
    sv_max: float = 3.2
    v_switch: float = 7.319
    a_max: float = 9.51
    v_min: float = -5.0
    v_max: float = 20.0

    def __post_init__(self):
        for field in fields(self):
            value = _finite_number(getattr(self, field.name), field.name)
            object.__setattr__(self, field.name, value)

        geometry = self.geometry
        required_geometry = {
            "length_m": RESOLVED_VEHICLE_PARAMETERS["vehicle_length"],
            "width_m": RESOLVED_VEHICLE_PARAMETERS["vehicle_width"],
            "wheelbase_m": RESOLVED_VEHICLE_PARAMETERS["vehicle_wheelbase"],
            "lf_m": RESOLVED_VEHICLE_PARAMETERS["vehicle_lf"],
            "lr_m": RESOLVED_VEHICLE_PARAMETERS["vehicle_lr"],
            "lidar_dist_m": RESOLVED_VEHICLE_PARAMETERS["laser_x_offset"],
            "laser_x_offset_m": RESOLVED_VEHICLE_PARAMETERS["laser_x_offset"],
        }
        for name, expected in required_geometry.items():
            if not _equal(getattr(self, name), expected):
                raise ValueError(
                    "{} must equal resolved vehicle contract value {}".format(
                        name, expected
                    )
                )

        # Constructing each group makes direct dataclass construction as strict
        # as the YAML loader and keeps all sign-aware validation in one place.
        self.safety
        self.steering
        self.dynamics
        f110 = self.f110_dynamics
        for name, expected in F110_DEFAULT_DYNAMICS.items():
            if not _equal(getattr(f110, name), expected):
                raise ValueError(
                    "f110_dynamics.{} must equal {}".format(name, expected)
                )
        del geometry

    @property
    def geometry(self):
        return VehicleGeometry(
            wheelbase_m=self.wheelbase_m,
            lf_m=self.lf_m,
            lr_m=self.lr_m,
            length_m=self.length_m,
            width_m=self.width_m,
            laser_x_offset_m=self.laser_x_offset_m,
            lidar_dist_m=self.lidar_dist_m,
        )

    @property
    def safety(self):
        return VehicleSafety(
            self.minimum_footprint_clearance_m,
            self.collision_check_ds_m,
        )

    @property
    def steering(self):
        return VehicleSteering(
            self.maximum_angle_rad,
            self.maximum_rate_radps,
            self.maximum_curvature_rate_inv_m2,
        )

    @property
    def dynamics(self):
        return VehicleDynamics(
            self.maximum_acceleration_mps2,
            self.conservative_brake_deceleration_mps2,
            self.maximum_lateral_acceleration_mps2,
            self.hardware_speed_limit_mps,
        )

    @property
    def f110_dynamics(self):
        return F110Dynamics(
            **{name: getattr(self, name) for name in F110_DEFAULT_DYNAMICS}
        )

    @property
    def metadata(self):
        return VehicleMetadata(_METADATA_SOURCE, _METADATA_STATUS)

    @property
    def f110_params(self):
        return MappingProxyType(self.f110_dynamics.to_dict())

    def gym_params(self):
        """Return a fresh complete parameter dictionary for ``f110-v0``."""

        parameters = dict(self.f110_params)
        parameters.update(
            {
                "lf": self.lf_m,
                "lr": self.lr_m,
                "length": self.length_m,
                "width": self.width_m,
            }
        )
        return parameters

    @property
    def planner_geometry(self):
        return MappingProxyType(
            {
                "length_m": self.length_m,
                "width_m": self.width_m,
                "wheelbase_m": self.wheelbase_m,
                "lf_m": self.lf_m,
                "lr_m": self.lr_m,
                "laser_x_offset_m": self.laser_x_offset_m,
            }
        )

    @property
    def evaluator_geometry(self):
        return MappingProxyType(
            {
                "vehicle_length_m": self.length_m,
                "vehicle_width_m": self.width_m,
                "laser_x_offset_m": self.laser_x_offset_m,
            }
        )

    @property
    def maximum_curvature_inv_m(self):
        return math.tan(self.maximum_angle_rad) / self.wheelbase_m

    @property
    def maximum_steering_rate_radps(self):
        return self.maximum_rate_radps

    def to_dict(self):
        """Return the stable nested semantic YAML schema as a plain dict."""

        contract = validate_vehicle_contract(self)
        return {
            "geometry": {
                "wheelbase_m": contract.wheelbase_m,
                "lf_m": contract.lf_m,
                "lr_m": contract.lr_m,
                "vehicle_length_m": contract.length_m,
                "vehicle_width_m": contract.width_m,
                "laser_x_offset_m": contract.laser_x_offset_m,
                "lidar_dist_m": contract.lidar_dist_m,
            },
            "safety": {
                "minimum_footprint_clearance_m": (
                    contract.minimum_footprint_clearance_m
                ),
                "collision_check_ds_m": contract.collision_check_ds_m,
            },
            "steering": {
                "maximum_angle_rad": contract.maximum_angle_rad,
                "maximum_rate_radps": contract.maximum_rate_radps,
                "maximum_curvature_rate_inv_m2": (
                    contract.maximum_curvature_rate_inv_m2
                ),
            },
            "dynamics": {
                "maximum_acceleration_mps2": (
                    contract.maximum_acceleration_mps2
                ),
                "conservative_brake_deceleration_mps2": (
                    contract.conservative_brake_deceleration_mps2
                ),
                "maximum_lateral_acceleration_mps2": (
                    contract.maximum_lateral_acceleration_mps2
                ),
                "hardware_speed_limit_mps": contract.hardware_speed_limit_mps,
            },
            "f110_dynamics": contract.f110_dynamics.to_dict(),
            "metadata": {
                "source": contract.metadata.source,
                "validation_status": contract.metadata.validation_status,
            },
        }

    def semantically_equal(self, other):
        """Compare complete validated semantic contracts at core tolerance."""

        try:
            left = validate_vehicle_contract(self)
            right = validate_vehicle_contract(other)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False
        return all(
            _equal(getattr(left, field.name), getattr(right, field.name))
            for field in fields(VehicleContract)
        )

    def verify_runtime(
        self,
        *,
        gym_params,
        planner_geometry,
        base_to_laser_x_m,
        scan_origin_x_m,
        evaluator_geometry
    ):
        """Cross-check every runtime surface against this authority."""

        _verify_numeric_mapping(gym_params, self.gym_params(), "gym_params")
        _verify_numeric_mapping(
            planner_geometry, self.planner_geometry, "planner_geometry"
        )
        _verify_numeric_value(
            base_to_laser_x_m,
            self.laser_x_offset_m,
            "base_to_laser_x_m",
        )
        _verify_numeric_value(
            scan_origin_x_m, self.lidar_dist_m, "scan_origin_x_m"
        )
        _verify_numeric_mapping(
            evaluator_geometry,
            self.evaluator_geometry,
            "evaluator_geometry",
        )


def _verify_numeric_value(observed, expected, label):
    try:
        observed_number = _finite_number(observed, label)
    except ValueError as exc:
        raise ValueError("vehicle contract mismatch: {}".format(exc)) from exc
    if not _equal(observed_number, expected):
        raise ValueError("vehicle contract mismatch: {}".format(label))


def _verify_numeric_mapping(observed, expected, label):
    if not isinstance(observed, Mapping) or set(observed) != set(expected):
        raise ValueError("vehicle contract mismatch: {} keys".format(label))
    for name, expected_value in expected.items():
        _verify_numeric_value(
            observed[name], expected_value, "{}.{}".format(label, name)
        )


def validate_vehicle_contract(contract):
    """Return a revalidated copy, rejecting forged/incomplete values."""

    if not isinstance(contract, VehicleContract):
        raise TypeError("contract must be a VehicleContract")
    values = {}
    for field in fields(VehicleContract):
        try:
            values[field.name] = getattr(contract, field.name)
        except AttributeError as exc:
            raise ValueError(
                "vehicle contract is missing {}".format(field.name)
            ) from exc
    return VehicleContract(**values)


def make_vehicle_contract(
    *, length_m, width_m, wheelbase_m, lf_m, lr_m, lidar_dist_m
):
    """Build the complete canonical contract from the legacy six fields."""

    return VehicleContract(
        length_m=length_m,
        width_m=width_m,
        wheelbase_m=wheelbase_m,
        lf_m=lf_m,
        lr_m=lr_m,
        lidar_dist_m=lidar_dist_m,
        laser_x_offset_m=RESOLVED_VEHICLE_PARAMETERS["laser_x_offset"],
    )


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ValueError("YAML mapping key must be scalar") from exc
        if duplicate:
            raise ValueError("duplicate YAML key {!r}".format(key))
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _require_exact_keys(mapping, expected, label):
    if not isinstance(mapping, Mapping):
        raise ValueError("{} must be a mapping".format(label))
    observed = set(mapping)
    expected_set = set(expected)
    missing = sorted(expected_set - observed)
    extra = sorted(observed - expected_set, key=lambda value: str(value))
    if missing:
        raise ValueError("{} has missing keys: {}".format(label, missing))
    if extra:
        raise ValueError("{} has extra keys: {}".format(label, extra))


def _load_yaml_document(payload):
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("vehicle contract must be UTF-8 YAML") from exc
    try:
        document = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(
            "invalid vehicle contract YAML: {}".format(exc)
        ) from exc
    _require_exact_keys(document, _ROOT_KEYS, "vehicle contract")
    for group_name, keys in _GROUP_KEYS.items():
        _require_exact_keys(document[group_name], keys, group_name)
    return document


def load_vehicle_contract(path, expected_sha256):
    """Load one hash-bound exact-schema contract from ``path``.

    The file is read once, its SHA256 is checked before YAML parsing, and every
    semantic group is then revalidated by :class:`VehicleContract`.
    """

    if not isinstance(expected_sha256, str) or re.fullmatch(
        r"[0-9a-f]{64}", expected_sha256
    ) is None:
        raise ValueError("expected_sha256 must be a lowercase SHA256 digest")
    contract_path = Path(path)
    try:
        metadata = contract_path.lstat()
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("vehicle contract file is unavailable") from exc
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError("vehicle contract final path must not be a symlink")
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("vehicle contract must be a regular file")

    descriptor = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(str(contract_path), flags)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("vehicle contract must be a regular file")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = None
            payload = stream.read()
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(
                "vehicle contract final path must not be a symlink"
            ) from exc
        raise ValueError("vehicle contract file is unavailable") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != expected_sha256:
        raise ValueError("vehicle contract SHA256 mismatch")

    document = _load_yaml_document(payload)
    geometry = document["geometry"]
    safety = document["safety"]
    steering = document["steering"]
    dynamics = document["dynamics"]
    f110 = document["f110_dynamics"]
    metadata = document["metadata"]

    # Perform relation checks before canonical-value checks so diagnostics name
    # the broken invariant rather than merely the first altered scalar.
    VehicleGeometry(
        wheelbase_m=geometry["wheelbase_m"],
        lf_m=geometry["lf_m"],
        lr_m=geometry["lr_m"],
        length_m=geometry["vehicle_length_m"],
        width_m=geometry["vehicle_width_m"],
        laser_x_offset_m=geometry["laser_x_offset_m"],
        lidar_dist_m=geometry["lidar_dist_m"],
    )
    VehicleMetadata(metadata["source"], metadata["validation_status"])

    return VehicleContract(
        length_m=geometry["vehicle_length_m"],
        width_m=geometry["vehicle_width_m"],
        wheelbase_m=geometry["wheelbase_m"],
        lf_m=geometry["lf_m"],
        lr_m=geometry["lr_m"],
        lidar_dist_m=geometry["lidar_dist_m"],
        laser_x_offset_m=geometry["laser_x_offset_m"],
        minimum_footprint_clearance_m=(
            safety["minimum_footprint_clearance_m"]
        ),
        collision_check_ds_m=safety["collision_check_ds_m"],
        maximum_angle_rad=steering["maximum_angle_rad"],
        maximum_rate_radps=steering["maximum_rate_radps"],
        maximum_curvature_rate_inv_m2=(
            steering["maximum_curvature_rate_inv_m2"]
        ),
        maximum_acceleration_mps2=dynamics["maximum_acceleration_mps2"],
        conservative_brake_deceleration_mps2=(
            dynamics["conservative_brake_deceleration_mps2"]
        ),
        maximum_lateral_acceleration_mps2=(
            dynamics["maximum_lateral_acceleration_mps2"]
        ),
        hardware_speed_limit_mps=dynamics["hardware_speed_limit_mps"],
        **f110
    )


__all__ = (
    "F110_DEFAULT_DYNAMICS",
    "F110Dynamics",
    "RESOLVED_VEHICLE_PARAMETERS",
    "VEHICLE_CONTRACT_ABS_TOLERANCE",
    "VehicleContract",
    "VehicleDynamics",
    "VehicleGeometry",
    "VehicleMetadata",
    "VehicleSafety",
    "VehicleSteering",
    "load_vehicle_contract",
    "make_vehicle_contract",
    "validate_vehicle_contract",
)
