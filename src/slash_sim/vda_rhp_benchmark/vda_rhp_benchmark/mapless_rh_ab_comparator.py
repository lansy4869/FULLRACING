"""Fail-closed relative A/B comparison for the Mapless-RH benchmark.

The absolute benchmark verdict intentionally is not consumed here.  In
particular, historical runs can fail the legacy 0.43 m clearance gate while
still being valid evidence for the narrower, relative baseline comparison.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import yaml


REPORT_SCHEMA_VERSION = 1
EVIDENCE_SCHEMA_VERSION = 2
BASELINE_METHOD = "battle_fast2_download_baseline"
HYBRID_METHOD = "mapless_rh_highspeed_hybrid"
HYBRID_STEERING_LIMIT_RAD = 0.4189
# ROS messages carry this command as float32 in the recorded evidence.  The
# tolerance admits only the float32 representation error around 0.4189 rad.
STEERING_ABSOLUTE_TOLERANCE_RAD = 1.0e-6

PASS_EXIT_CODE = 0
FAIL_EXIT_CODE = 1

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_CLEARANCE_GEOMETRY_FIELDS = (
    "laser_x_offset_m",
    "vehicle_length_m",
    "vehicle_width_m",
)
_MANIFEST_VEHICLE_FIELDS = (
    "vehicle_length",
    "vehicle_width",
    "vehicle_wheelbase",
    "vehicle_lf",
    "vehicle_lr",
    "laser_x_offset",
)


class ComparisonInputError(ValueError):
    """Raised when an input is not trustworthy comparison evidence."""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_yaml_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError:
            raise ComparisonInputError("manifest YAML keys must be scalar")
        if duplicate:
            raise ComparisonInputError(
                "manifest YAML contains duplicate key {!r}".format(key)
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_yaml_mapping,
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ComparisonInputError(
                "JSON contains duplicate object key {!r}".format(key)
            )
        result[key] = value
    return result


def _reject_nonfinite_json_constant(value):
    raise ComparisonInputError(
        "JSON contains forbidden non-finite constant {!r}".format(value)
    )


def _required_int(document, field, label):
    if field not in document:
        raise ComparisonInputError(
            "{} metrics is missing required field {!r}".format(label, field)
        )
    value = document[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ComparisonInputError(
            "{} metrics field {!r} must be an integer".format(label, field)
        )
    if value < 0:
        raise ComparisonInputError(
            "{} metrics field {!r} must be non-negative".format(label, field)
        )
    return value


def _required_finite_number(document, field, label, *, allow_none=False):
    if field not in document:
        raise ComparisonInputError(
            "{} metrics is missing required field {!r}".format(label, field)
        )
    value = document[field]
    if allow_none and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        suffix = " or null" if allow_none else ""
        raise ComparisonInputError(
            "{} metrics field {!r} must be a number{}".format(
                label, field, suffix
            )
        )
    value = float(value)
    if not math.isfinite(value):
        raise ComparisonInputError(
            "{} metrics field {!r} must be finite".format(label, field)
        )
    return value


def _required_mapping(document, field, label):
    if field not in document or not isinstance(document[field], dict):
        raise ComparisonInputError(
            "{} field {!r} must be an object".format(label, field)
        )
    return document[field]


def _required_string(document, field, label):
    if field not in document or not isinstance(document[field], str):
        raise ComparisonInputError(
            "{} field {!r} must be a string".format(label, field)
        )
    if not document[field]:
        raise ComparisonInputError(
            "{} field {!r} must not be empty".format(label, field)
        )
    return document[field]


def _required_bool(document, field, label):
    if field not in document or not isinstance(document[field], bool):
        raise ComparisonInputError(
            "{} field {!r} must be a boolean".format(label, field)
        )
    return document[field]


def _canonical_regular_file(path, label):
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise ComparisonInputError("{} path must be absolute".format(label))
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ComparisonInputError(
            "{} path cannot be resolved: {} ({})".format(label, candidate, exc)
        )
    if not resolved.is_file():
        raise ComparisonInputError(
            "{} path is not a regular file: {}".format(label, resolved)
        )
    return resolved


def _verified_file_binding(binding, label, expected_path=None, expected_size=None):
    if not isinstance(binding, dict):
        raise ComparisonInputError("{} must be an object".format(label))
    path = _canonical_regular_file(_required_string(binding, "path", label), label)
    digest = _required_string(binding, "sha256", label)
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise ComparisonInputError(
            "{} SHA256 must be 64 lowercase hex digits".format(label)
        )
    if expected_path is not None and path != expected_path:
        raise ComparisonInputError(
            "{} path does not match {}".format(label, expected_path)
        )
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ComparisonInputError(
            "{} cannot be read: {} ({})".format(label, path, exc)
        )
    actual_digest = hashlib.sha256(payload).hexdigest()
    if digest != actual_digest:
        raise ComparisonInputError(
            "{} SHA256 mismatch: recorded {}, actual {}".format(
                label, digest, actual_digest
            )
        )
    if expected_size is not None and len(payload) != expected_size:
        raise ComparisonInputError(
            "{} size mismatch: recorded {}, actual {}".format(
                label, expected_size, len(payload)
            )
        )
    return {
        "path": str(path),
        "sha256": digest,
        "size_bytes": len(payload),
    }, payload


def _strict_yaml_document(payload, label):
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ComparisonInputError("{} is not valid UTF-8 ({})".format(label, exc))
    try:
        document = yaml.load(text, Loader=_UniqueKeySafeLoader)
    except ComparisonInputError:
        raise
    except yaml.YAMLError as exc:
        raise ComparisonInputError(
            "{} is not valid strict YAML ({})".format(label, exc)
        )
    if not isinstance(document, dict):
        raise ComparisonInputError("{} root must be an object".format(label))
    return document


def _ros_parameters(argv, label):
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise ComparisonInputError("{} argv must be a string list".format(label))
    result = {}
    index = 0
    while index < len(argv):
        if argv[index] in ("-p", "--param"):
            if index + 1 >= len(argv) or ":=" not in argv[index + 1]:
                raise ComparisonInputError(
                    "{} has malformed ROS parameter".format(label)
                )
            name, value = argv[index + 1].split(":=", 1)
            if not name or name in result:
                raise ComparisonInputError(
                    "{} has duplicate or empty ROS parameter".format(label)
                )
            result[name] = value
            index += 2
            continue
        index += 1
    return result


def _parameter_float(parameters, name, label, default=None):
    if name not in parameters:
        if default is None:
            raise ComparisonInputError(
                "{} is missing ROS parameter {!r}".format(label, name)
            )
        return float(default)
    try:
        value = float(parameters[name])
    except (TypeError, ValueError):
        raise ComparisonInputError(
            "{} ROS parameter {!r} must be numeric".format(label, name)
        )
    if not math.isfinite(value):
        raise ComparisonInputError(
            "{} ROS parameter {!r} must be finite".format(label, name)
        )
    return value


def _parameter_int(parameters, name, label, default=None):
    raw = parameters.get(name, default)
    if isinstance(raw, bool) or raw is None:
        raise ComparisonInputError(
            "{} ROS parameter {!r} must be an integer".format(label, name)
        )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ComparisonInputError(
            "{} ROS parameter {!r} must be an integer".format(label, name)
        )
    if str(value) != str(raw).strip() or value < 0:
        raise ComparisonInputError(
            "{} ROS parameter {!r} must be a non-negative integer".format(
                label, name
            )
        )
    return value


def _manifest_conditions(document, label, expected_method):
    if _required_string(document, "method", label) != expected_method:
        raise ComparisonInputError(
            "{} method does not match metrics method".format(label)
        )
    seed = _required_int(document, "seed", label)
    duration_s = _required_finite_number(document, "duration_s", label)
    if duration_s <= 0.0:
        raise ComparisonInputError("{} duration_s must be positive".format(label))

    processes = document.get("processes")
    if not isinstance(processes, list):
        raise ComparisonInputError("{} processes must be a list".format(label))
    simulators = [
        process
        for process in processes
        if isinstance(process, dict) and process.get("role") == "simulator"
    ]
    if len(simulators) != 1:
        raise ComparisonInputError(
            "{} must contain exactly one simulator process".format(label)
        )
    argv = simulators[0].get("argv")
    if not isinstance(argv, list) or argv[:4] != [
        "ros2",
        "run",
        "f1tenth_gym_ros_bridge",
        "f1tenth_gym_bridge",
    ]:
        raise ComparisonInputError(
            "{} simulator payload must be f1tenth_gym_bridge".format(label)
        )
    parameters = _ros_parameters(argv, "{} simulator".format(label))
    timestep = _parameter_float(parameters, "timestep", label)
    if timestep <= 0.0:
        raise ComparisonInputError("{} timestep must be positive".format(label))
    start_index = _parameter_int(parameters, "start_index", label, default="1")

    vehicle_geometry = {
        field: _required_finite_number(document, field, label)
        for field in _MANIFEST_VEHICLE_FIELDS
    }
    if any(value <= 0.0 for value in vehicle_geometry.values()):
        raise ComparisonInputError(
            "{} vehicle geometry must be positive".format(label)
        )

    map_yaml = _canonical_regular_file(
        _required_string(document, "map_yaml", label), "{} map_yaml".format(label)
    )
    map_image = _canonical_regular_file(
        _required_string(document, "map_image", label), "{} map_image".format(label)
    )
    centerline = _canonical_regular_file(
        _required_string(document, "centerline_csv", label),
        "{} centerline_csv".format(label),
    )
    vehicle_contract = _canonical_regular_file(
        _required_string(document, "vehicle_contract_path", label),
        "{} vehicle_contract".format(label),
    )
    vehicle_sha = _required_string(document, "vehicle_contract_sha256", label)
    if _SHA256_PATTERN.fullmatch(vehicle_sha) is None:
        raise ComparisonInputError(
            "{} vehicle_contract_sha256 is invalid".format(label)
        )

    expected_parameters = {
        "map_base": _required_string(document, "map_base", label),
        "centerline_csv": str(centerline),
        "vehicle_contract_path": str(vehicle_contract),
        "vehicle_contract_sha256": vehicle_sha,
        "drive_topic": _required_string(document, "bridge_drive_topic", label),
        "ground_truth_odom_topic": _required_string(
            document, "ground_truth_odom_topic", label
        ),
    }
    for name, expected in expected_parameters.items():
        if parameters.get(name) != expected:
            raise ComparisonInputError(
                "{} simulator parameter {!r} does not match manifest".format(
                    label, name
                )
            )
    for field in _MANIFEST_VEHICLE_FIELDS:
        if not math.isclose(
            _parameter_float(parameters, field, label),
            vehicle_geometry[field],
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ComparisonInputError(
                "{} simulator parameter {!r} does not match manifest".format(
                    label, field
                )
            )
    boolean_parameters = {
        "benchmark_mode": _required_bool(document, "benchmark_mode", label),
        "auto_reset_on_collision": _required_bool(
            document, "auto_reset_on_collision", label
        ),
        "publish_path": _required_bool(document, "publish_path", label),
        "publish_markers": _required_bool(document, "publish_markers", label),
        "publish_map": _required_bool(document, "publish_map", label),
    }
    for name, expected in boolean_parameters.items():
        if parameters.get(name, str(expected).lower()).lower() != str(expected).lower():
            raise ComparisonInputError(
                "{} simulator parameter {!r} does not match manifest".format(
                    label, name
                )
            )
    command_timeout_s = _required_finite_number(
        document, "command_timeout_s", label
    )
    if command_timeout_s <= 0.0 or not math.isclose(
        _parameter_float(parameters, "command_timeout_s", label),
        command_timeout_s,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ComparisonInputError(
            "{} simulator command_timeout_s does not match manifest".format(label)
        )

    topics = document.get("topics")
    if not isinstance(topics, list) or not all(isinstance(topic, str) for topic in topics):
        raise ComparisonInputError("{} topics must be a string list".format(label))
    return {
        "track": _required_string(document, "track", label),
        "seed": seed,
        "duration_s": duration_s,
        "vehicle_ros_domain_id": _required_int(
            document, "vehicle_ros_domain_id", label
        ),
        "ros_localhost_only": _required_bool(document, "ros_localhost_only", label),
        "bridge_drive_topic": expected_parameters["drive_topic"],
        "planner_drive_topic": _required_string(
            document, "planner_drive_topic", label
        ),
        "auto_reset_on_collision": _required_bool(
            document, "auto_reset_on_collision", label
        ),
        "relay_enabled": _required_bool(document, "relay_enabled", label),
        "map_base": expected_parameters["map_base"],
        "map_yaml": str(map_yaml),
        "map_image": str(map_image),
        "centerline_csv": str(centerline),
        "benchmark_mode": boolean_parameters["benchmark_mode"],
        "vehicle_contract_path": str(vehicle_contract),
        "vehicle_contract_sha256": vehicle_sha,
        "ground_truth_odom_topic": expected_parameters["ground_truth_odom_topic"],
        "command_timeout_s": command_timeout_s,
        "vehicle_geometry": vehicle_geometry,
        "publish_path": boolean_parameters["publish_path"],
        "publish_markers": boolean_parameters["publish_markers"],
        "publish_map": boolean_parameters["publish_map"],
        "topics": topics,
        "timestep_s": timestep,
        "start_index": start_index,
    }


def _normalized_geometry(document, label):
    geometry = {
        field: _required_finite_number(document, field, label)
        for field in _CLEARANCE_GEOMETRY_FIELDS
    }
    if geometry["laser_x_offset_m"] < 0.0 or any(
        geometry[field] <= 0.0
        for field in ("vehicle_length_m", "vehicle_width_m")
    ):
        raise ComparisonInputError(
            "{} contains invalid geometry values".format(label)
        )
    return geometry


def _binding_identity(binding, label):
    if not isinstance(binding, dict):
        raise ComparisonInputError("{} must be an object".format(label))
    path = _canonical_regular_file(_required_string(binding, "path", label), label)
    digest = _required_string(binding, "sha256", label)
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise ComparisonInputError("{} SHA256 is invalid".format(label))
    return {"path": str(path), "sha256": digest}


def _experiment_evidence(document, evidence, metrics_path, label, expected_method):
    evidence_label = "{} evidence".format(label)
    schema_version = _required_int(evidence, "schema_version", evidence_label)
    if schema_version != EVIDENCE_SCHEMA_VERSION:
        raise ComparisonInputError(
            "{} schema_version must equal {}".format(
                evidence_label, EVIDENCE_SCHEMA_VERSION
            )
        )
    outcome = _required_mapping(evidence, "outcome", evidence_label)
    if outcome.get("status") != "completed" or outcome.get("reason") != "duration_reached":
        raise ComparisonInputError(
            "{} outcome must be completed(duration_reached)".format(label)
        )

    case_bindings = _required_mapping(
        evidence, "case_input_bindings", evidence_label
    )
    manifest_binding = _required_mapping(
        case_bindings, "manifest.yaml", "{} case_input_bindings".format(label)
    )
    if manifest_binding.get("scope") != "complete_file":
        raise ComparisonInputError(
            "{} manifest binding scope must be complete_file".format(label)
        )
    manifest_size = _required_int(
        manifest_binding, "size_bytes", "{} manifest binding".format(label)
    )
    expected_manifest_path = _canonical_regular_file(
        metrics_path.parent / "manifest.yaml", "{} sibling manifest".format(label)
    )
    normalized_manifest_binding, manifest_payload = _verified_file_binding(
        manifest_binding,
        "{} manifest binding".format(label),
        expected_path=expected_manifest_path,
        expected_size=manifest_size,
    )
    manifest_document = _strict_yaml_document(
        manifest_payload, "{} manifest".format(label)
    )
    conditions = _manifest_conditions(
        manifest_document, "{} manifest".format(label), expected_method
    )

    coverage = _required_mapping(evidence, "coverage_contract", evidence_label)
    manifest_duration = _required_finite_number(
        coverage, "manifest_duration_s", "{} coverage_contract".format(label)
    )
    if manifest_duration != conditions["duration_s"]:
        raise ComparisonInputError(
            "{} coverage manifest_duration_s does not match manifest".format(label)
        )

    clearance = _normalized_geometry(
        _required_mapping(document, "clearance_geometry", "{} metrics".format(label)),
        "{} clearance_geometry".format(label),
    )
    measurement = _required_mapping(
        document, "minimum_clearance_measurement", "{} metrics".format(label)
    )
    measurement_geometry = _normalized_geometry(
        _required_mapping(
            measurement, "geometry", "{} minimum_clearance_measurement".format(label)
        ),
        "{} minimum_clearance_measurement.geometry".format(label),
    )
    if measurement_geometry != clearance:
        raise ComparisonInputError(
            "{} clearance geometry disagrees with minimum measurement".format(label)
        )
    measurement_clearance = _required_finite_number(
        measurement,
        "clearance_m",
        "{} minimum_clearance_measurement".format(label),
    )
    recorded_clearance = _required_finite_number(
        document, "minimum_clearance_m", "{} metrics".format(label)
    )
    if measurement_clearance != recorded_clearance:
        raise ComparisonInputError(
            "{} minimum clearance measurement disagrees with metric".format(label)
        )
    manifest_clearance = {
        "laser_x_offset_m": conditions["vehicle_geometry"]["laser_x_offset"],
        "vehicle_length_m": conditions["vehicle_geometry"]["vehicle_length"],
        "vehicle_width_m": conditions["vehicle_geometry"]["vehicle_width"],
    }
    if clearance != manifest_clearance:
        raise ComparisonInputError(
            "{} clearance geometry does not match manifest vehicle geometry".format(
                label
            )
        )

    input_bindings = _required_mapping(evidence, "input_bindings", evidence_label)
    map_image, _ = _verified_file_binding(
        _required_mapping(input_bindings, "map_image", evidence_label),
        "{} map_image binding".format(label),
        expected_path=Path(conditions["map_image"]),
    )
    map_yaml, _ = _verified_file_binding(
        _required_mapping(input_bindings, "map_yaml", evidence_label),
        "{} map_yaml binding".format(label),
        expected_path=Path(conditions["map_yaml"]),
    )
    prepared = _required_mapping(
        input_bindings, "prepared_case_inputs", evidence_label
    )
    prepared_manifest = _binding_identity(
        _required_mapping(prepared, "manifest.yaml", evidence_label),
        "{} prepared manifest binding".format(label),
    )
    if prepared_manifest != {
        "path": normalized_manifest_binding["path"],
        "sha256": normalized_manifest_binding["sha256"],
    }:
        raise ComparisonInputError(
            "{} prepared manifest binding disagrees with case binding".format(label)
        )

    input_vehicle = _verified_file_binding(
        _required_mapping(input_bindings, "vehicle_contract", evidence_label),
        "{} input vehicle_contract binding".format(label),
        expected_path=Path(conditions["vehicle_contract_path"]),
    )[0]
    vehicle_contract = _required_mapping(
        evidence, "vehicle_contract", evidence_label
    )
    vehicle_schema = _required_int(
        vehicle_contract, "schema_version", "{} vehicle_contract".format(label)
    )
    if vehicle_schema != EVIDENCE_SCHEMA_VERSION:
        raise ComparisonInputError(
            "{} vehicle_contract schema_version must equal {}".format(
                label, EVIDENCE_SCHEMA_VERSION
            )
        )
    vehicle_binding = _verified_file_binding(
        _required_mapping(
            vehicle_contract, "binding", "{} vehicle_contract".format(label)
        ),
        "{} evidence vehicle_contract binding".format(label),
        expected_path=Path(conditions["vehicle_contract_path"]),
    )[0]
    expected_vehicle_binding = {
        "path": conditions["vehicle_contract_path"],
        "sha256": conditions["vehicle_contract_sha256"],
    }
    for observed in (input_vehicle, vehicle_binding):
        if {"path": observed["path"], "sha256": observed["sha256"]} != (
            expected_vehicle_binding
        ):
            raise ComparisonInputError(
                "{} vehicle_contract binding disagrees with manifest".format(label)
            )

    contract = _required_mapping(
        vehicle_contract, "contract", "{} vehicle_contract".format(label)
    )
    contract_geometry = _required_mapping(
        contract, "geometry", "{} vehicle contract".format(label)
    )
    contract_to_manifest = {
        "laser_x_offset_m": "laser_x_offset",
        "vehicle_length_m": "vehicle_length",
        "vehicle_width_m": "vehicle_width",
        "wheelbase_m": "vehicle_wheelbase",
        "lf_m": "vehicle_lf",
        "lr_m": "vehicle_lr",
    }
    for contract_field, manifest_field in contract_to_manifest.items():
        observed = _required_finite_number(
            contract_geometry,
            contract_field,
            "{} vehicle contract geometry".format(label),
        )
        if observed != conditions["vehicle_geometry"][manifest_field]:
            raise ComparisonInputError(
                "{} vehicle contract geometry disagrees with manifest".format(label)
            )
    runtime_surfaces = _required_mapping(
        vehicle_contract,
        "runtime_surfaces",
        "{} vehicle_contract".format(label),
    )
    evaluator_geometry = _normalized_geometry(
        _required_mapping(
            runtime_surfaces,
            "evaluator_geometry",
            "{} vehicle contract runtime_surfaces".format(label),
        ),
        "{} vehicle contract evaluator_geometry".format(label),
    )
    if evaluator_geometry != clearance:
        raise ComparisonInputError(
            "{} evaluator geometry disagrees with clearance geometry".format(label)
        )

    public = {
        "evidence_schema_version": schema_version,
        "outcome": {
            "status": outcome["status"],
            "reason": outcome["reason"],
        },
        "coverage_contract": coverage,
        "clearance_geometry": clearance,
        "map_image": map_image,
        "map_yaml": map_yaml,
        "vehicle_contract_binding": expected_vehicle_binding,
        "vehicle_contract_evidence_sha256": hashlib.sha256(
            json.dumps(
                vehicle_contract,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest(),
        "manifest": {
            **normalized_manifest_binding,
            "conditions": conditions,
        },
    }
    shared = {
        "coverage_contract": coverage,
        "clearance_geometry": clearance,
        "map_image": {key: map_image[key] for key in ("path", "sha256")},
        "map_yaml": {key: map_yaml[key] for key in ("path", "sha256")},
        "vehicle_contract_binding": expected_vehicle_binding,
        "vehicle_contract": vehicle_contract,
        "conditions": conditions,
    }
    return public, shared


def _read_metrics(path, label, expected_method):
    requested_path = Path(path).expanduser()
    try:
        resolved_path = requested_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ComparisonInputError(
            "{} metrics path cannot be resolved: {} ({})".format(
                label, requested_path, exc
            )
        )
    if not resolved_path.is_file():
        raise ComparisonInputError(
            "{} metrics path is not a regular file: {}".format(
                label, resolved_path
            )
        )
    try:
        payload = resolved_path.read_bytes()
    except OSError as exc:
        raise ComparisonInputError(
            "{} metrics cannot be read: {} ({})".format(
                label, resolved_path, exc
            )
        )
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ComparisonInputError(
            "{} metrics is not valid UTF-8: {} ({})".format(
                label, resolved_path, exc
            )
        )
    try:
        document = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except ComparisonInputError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ComparisonInputError(
            "{} metrics is not valid strict JSON: {} ({})".format(
                label, resolved_path, exc
            )
        )
    if not isinstance(document, dict):
        raise ComparisonInputError(
            "{} metrics JSON root must be an object".format(label)
        )

    evidence = document.get("evidence")
    if not isinstance(evidence, dict):
        raise ComparisonInputError(
            "{} metrics field 'evidence' must be an object".format(label)
        )
    method = evidence.get("method")
    if method != expected_method:
        raise ComparisonInputError(
            "{} metrics method must be {!r}, got {!r}".format(
                label, expected_method, method
            )
        )
    experiment, shared_experiment = _experiment_evidence(
        document, evidence, resolved_path, label, expected_method
    )

    lap_count = _required_int(document, "lap_count", label)
    first_lap_time_s = _required_finite_number(
        document, "first_lap_time_s", label, allow_none=True
    )
    if first_lap_time_s is not None and first_lap_time_s <= 0.0:
        raise ComparisonInputError(
            "{} metrics field 'first_lap_time_s' must be positive or null".format(
                label
            )
        )
    if lap_count == 0 and first_lap_time_s is not None:
        raise ComparisonInputError(
            "{} metrics is inconsistent: lap_count is zero but "
            "first_lap_time_s is present".format(label)
        )
    if lap_count > 0 and first_lap_time_s is None:
        raise ComparisonInputError(
            "{} metrics is inconsistent: lap_count is positive but "
            "first_lap_time_s is null".format(label)
        )

    collision_count = _required_int(document, "collision_count", label)
    reset_count = _required_int(document, "reset_count", label)
    command_finite_violations = _required_int(
        document, "command_finite_violations", label
    )
    minimum_clearance_m = _required_finite_number(
        document, "minimum_clearance_m", label
    )
    maximum_absolute_steering_rad = _required_finite_number(
        document, "maximum_absolute_steering_rad", label
    )
    if minimum_clearance_m < 0.0:
        raise ComparisonInputError(
            "{} metrics field 'minimum_clearance_m' must be non-negative".format(
                label
            )
        )
    if maximum_absolute_steering_rad < 0.0:
        raise ComparisonInputError(
            "{} metrics field 'maximum_absolute_steering_rad' must be "
            "non-negative".format(label)
        )

    return {
        "path": str(resolved_path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
        "method": method,
        "lap_count": lap_count,
        "first_lap_time_s": first_lap_time_s,
        "collision_count": collision_count,
        "reset_count": reset_count,
        "command_finite_violations": command_finite_violations,
        "minimum_clearance_m": minimum_clearance_m,
        "maximum_absolute_steering_rad": maximum_absolute_steering_rad,
        "experiment": experiment,
        "_shared_experiment": shared_experiment,
    }


def _first_difference(left, right, path="experiment"):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return "{}.keys".format(path)
        for key in sorted(left):
            difference = _first_difference(
                left[key], right[key], "{}.{}".format(path, key)
            )
            if difference is not None:
                return difference
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return "{}.length".format(path)
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            difference = _first_difference(
                left_item, right_item, "{}[{}]".format(path, index)
            )
            if difference is not None:
                return difference
        return None
    if left != right:
        return path
    return None


def _validate_shared_experiment(baseline, hybrid):
    difference = _first_difference(
        baseline["_shared_experiment"], hybrid["_shared_experiment"]
    )
    if difference is not None:
        raise ComparisonInputError(
            "baseline and hybrid experiment evidence differs at {}".format(
                difference
            )
        )
    del baseline["_shared_experiment"]
    del hybrid["_shared_experiment"]


def _gate(name, requirement, accepted, baseline_value=None, hybrid_value=None):
    return {
        "name": name,
        "requirement": requirement,
        "accepted": bool(accepted),
        "baseline_value": baseline_value,
        "hybrid_value": hybrid_value,
    }


def compare_mapless_rh_ab(baseline_metrics, hybrid_metrics):
    """Return a deterministic relative-comparison report for two metrics files."""

    baseline = _read_metrics(
        baseline_metrics, "baseline", BASELINE_METHOD
    )
    hybrid = _read_metrics(hybrid_metrics, "hybrid", HYBRID_METHOD)
    _validate_shared_experiment(baseline, hybrid)
    steering_threshold = (
        HYBRID_STEERING_LIMIT_RAD + STEERING_ABSOLUTE_TOLERANCE_RAD
    )

    gates = [
        _gate(
            "baseline_complete_lap",
            "lap_count >= 1 and first_lap_time_s is finite and > 0",
            baseline["lap_count"] >= 1
            and baseline["first_lap_time_s"] is not None,
            {
                "lap_count": baseline["lap_count"],
                "first_lap_time_s": baseline["first_lap_time_s"],
            },
        ),
        _gate(
            "hybrid_complete_lap",
            "lap_count >= 1 and first_lap_time_s is finite and > 0",
            hybrid["lap_count"] >= 1
            and hybrid["first_lap_time_s"] is not None,
            None,
            {
                "lap_count": hybrid["lap_count"],
                "first_lap_time_s": hybrid["first_lap_time_s"],
            },
        ),
        _gate(
            "baseline_collision_free",
            "collision_count == 0",
            baseline["collision_count"] == 0,
            baseline["collision_count"],
        ),
        _gate(
            "hybrid_collision_free",
            "collision_count == 0",
            hybrid["collision_count"] == 0,
            None,
            hybrid["collision_count"],
        ),
        _gate(
            "baseline_reset_free",
            "reset_count == 0",
            baseline["reset_count"] == 0,
            baseline["reset_count"],
        ),
        _gate(
            "hybrid_reset_free",
            "reset_count == 0",
            hybrid["reset_count"] == 0,
            None,
            hybrid["reset_count"],
        ),
        _gate(
            "baseline_finite_commands",
            "command_finite_violations == 0",
            baseline["command_finite_violations"] == 0,
            baseline["command_finite_violations"],
        ),
        _gate(
            "hybrid_finite_commands",
            "command_finite_violations == 0",
            hybrid["command_finite_violations"] == 0,
            None,
            hybrid["command_finite_violations"],
        ),
        _gate(
            "hybrid_faster_first_lap",
            "hybrid first_lap_time_s < baseline first_lap_time_s",
            baseline["first_lap_time_s"] is not None
            and hybrid["first_lap_time_s"] is not None
            and hybrid["first_lap_time_s"]
            < baseline["first_lap_time_s"],
            baseline["first_lap_time_s"],
            hybrid["first_lap_time_s"],
        ),
        _gate(
            "hybrid_greater_minimum_clearance",
            "hybrid minimum_clearance_m > baseline minimum_clearance_m",
            hybrid["minimum_clearance_m"]
            > baseline["minimum_clearance_m"],
            baseline["minimum_clearance_m"],
            hybrid["minimum_clearance_m"],
        ),
        _gate(
            "hybrid_steering_within_limit",
            "hybrid maximum_absolute_steering_rad <= 0.4189 + 1e-6 rad",
            hybrid["maximum_absolute_steering_rad"] <= steering_threshold,
            None,
            hybrid["maximum_absolute_steering_rad"],
        ),
    ]
    accepted = all(gate["accepted"] for gate in gates)
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "comparison": "mapless_rh_relative_ab",
        "status": "PASS" if accepted else "FAIL",
        "accepted": accepted,
        "failure_kind": None if accepted else "comparison",
        "baseline": baseline,
        "hybrid": hybrid,
        "limits": {
            "hybrid_maximum_absolute_steering_rad": (
                HYBRID_STEERING_LIMIT_RAD
            ),
            "steering_absolute_tolerance_rad": (
                STEERING_ABSOLUTE_TOLERANCE_RAD
            ),
            "hybrid_steering_acceptance_threshold_rad": steering_threshold,
        },
        "derived": {
            "first_lap_time_improvement_s": (
                None
                if baseline["first_lap_time_s"] is None
                or hybrid["first_lap_time_s"] is None
                else baseline["first_lap_time_s"]
                - hybrid["first_lap_time_s"]
            ),
            "minimum_clearance_gain_m": (
                hybrid["minimum_clearance_m"]
                - baseline["minimum_clearance_m"]
            ),
            "hybrid_steering_margin_rad": (
                steering_threshold
                - hybrid["maximum_absolute_steering_rad"]
            ),
        },
        "gates": gates,
        "failures": [
            gate["name"] for gate in gates if not gate["accepted"]
        ],
        "errors": [],
    }


def _markdown_escape(value):
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace(
        "\r", " "
    ).replace("\n", " ")


def _markdown_value(value):
    if value is None:
        return "—"
    if isinstance(value, dict):
        return _markdown_escape(
            json.dumps(value, sort_keys=True, separators=(",", ":"))
        )
    if isinstance(value, float):
        return format(value, ".12g")
    return _markdown_escape(value)


def render_markdown(report):
    """Render a human-readable companion to the machine report."""

    lines = [
        "# Mapless-RH relative A/B report",
        "",
        "**Status: {}**".format(_markdown_escape(report["status"])),
        "",
    ]
    if report.get("failure_kind") == "invalid_input":
        lines.extend(
            [
                "The comparison was rejected because its input evidence was "
                "invalid or incomplete.",
                "",
                "## Errors",
                "",
            ]
        )
        lines.extend(
            "- {}".format(_markdown_escape(error))
            for error in report.get("errors", [])
        )
        lines.append("")
        return "\n".join(lines)

    baseline = report["baseline"]
    hybrid = report["hybrid"]
    lines.extend(
        [
            "- Baseline: `{}` (`{}`)".format(
                _markdown_escape(baseline["path"]), baseline["sha256"]
            ),
            "- Hybrid: `{}` (`{}`)".format(
                _markdown_escape(hybrid["path"]), hybrid["sha256"]
            ),
            "",
            "## Gate results",
            "",
            "| Gate | Requirement | Baseline | Hybrid | Result |",
            "|---|---|---:|---:|:---:|",
        ]
    )
    for gate in report["gates"]:
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                _markdown_escape(gate["name"]),
                _markdown_escape(gate["requirement"]),
                _markdown_value(gate["baseline_value"]),
                _markdown_value(gate["hybrid_value"]),
                "PASS" if gate["accepted"] else "FAIL",
            )
        )
    lines.extend(
        [
            "",
            "## Relative changes",
            "",
            "- First-lap improvement: `{}` s (positive is better)".format(
                _markdown_value(
                    report["derived"]["first_lap_time_improvement_s"]
                )
            ),
            "- Minimum-clearance gain: `{}` m (positive is better)".format(
                _markdown_value(
                    report["derived"]["minimum_clearance_gain_m"]
                )
            ),
            "- Hybrid steering margin: `{}` rad".format(
                _markdown_value(
                    report["derived"]["hybrid_steering_margin_rad"]
                )
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _invalid_input_report(baseline_metrics, hybrid_metrics, error):
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "comparison": "mapless_rh_relative_ab",
        "status": "FAIL",
        "accepted": False,
        "failure_kind": "invalid_input",
        "baseline": {"path": str(baseline_metrics)},
        "hybrid": {"path": str(hybrid_metrics)},
        "limits": {
            "hybrid_maximum_absolute_steering_rad": (
                HYBRID_STEERING_LIMIT_RAD
            ),
            "steering_absolute_tolerance_rad": (
                STEERING_ABSOLUTE_TOLERANCE_RAD
            ),
        },
        "derived": {},
        "gates": [],
        "failures": ["invalid_input"],
        "errors": [str(error)],
    }


def _prepare_output_path(path):
    destination = Path(path).expanduser()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        parent = destination.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise OSError(
            "cannot prepare output directory for {}: {}".format(
                destination, exc
            )
        )
    destination = parent / destination.name
    if destination.exists() and not destination.is_file():
        raise OSError("output path is not a regular file: {}".format(destination))
    if destination.is_symlink():
        raise OSError("refusing symlink output path: {}".format(destination))
    return destination


def _atomic_write_text(path, text):
    destination = _prepare_output_path(path)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=".{}-".format(destination.name)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, str(destination))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_reports(report, json_output, markdown_output):
    """Atomically write deterministic JSON and Markdown reports."""

    json_path = _prepare_output_path(json_output)
    markdown_path = _prepare_output_path(markdown_output)
    if json_path == markdown_path:
        raise OSError("JSON and Markdown output paths must be different")
    json_text = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    _atomic_write_text(json_path, json_text)
    _atomic_write_text(markdown_path, render_markdown(report))


def _argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Strict relative comparison of battle_fast2 baseline and "
            "Mapless-RH hybrid metrics"
        )
    )
    parser.add_argument("--baseline-metrics", required=True)
    parser.add_argument("--hybrid-metrics", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--markdown-out", required=True)
    return parser


def main(argv=None):
    args = _argument_parser().parse_args(argv)
    try:
        report = compare_mapless_rh_ab(
            args.baseline_metrics, args.hybrid_metrics
        )
    except ComparisonInputError as exc:
        report = _invalid_input_report(
            args.baseline_metrics, args.hybrid_metrics, exc
        )
    try:
        write_reports(report, args.json_out, args.markdown_out)
    except (OSError, TypeError, ValueError) as exc:
        print("FAIL: cannot write comparison reports: {}".format(exc), file=sys.stderr)
        return FAIL_EXIT_CODE

    print(
        "{}: Mapless-RH relative A/B report: {}".format(
            report["status"], args.json_out
        )
    )
    for failure in report["failures"]:
        print("  - {}".format(failure))
    for error in report["errors"]:
        print("  - {}".format(error), file=sys.stderr)
    return PASS_EXIT_CODE if report["accepted"] else FAIL_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
