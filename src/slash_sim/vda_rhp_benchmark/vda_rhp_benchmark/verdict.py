"""Typed, fail-closed benchmark verdicts and deterministic case artifacts."""

from collections import Counter
from collections.abc import Mapping
import csv
from dataclasses import asdict, dataclass, fields
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Optional

from vda_rhp_core.vehicle_contract import (
    VehicleContract,
    validate_vehicle_contract,
)

from .bag_reader import (
    BagEvidence,
    BagMessage,
    BagTopicEvidence,
    BagValidationError,
    validate_cdr_messages,
)
from .graph_guard import (
    GraphEdge,
    GraphVerdict,
    InspectedNode,
    validate_controller_graph,
)
from .metrics import CaseMetrics, ClearanceGeometry, ClearanceMeasurement


_CASE_METRIC_NAMES = {
    field.name
    for field in fields(CaseMetrics)
    if field.name
    not in {"clearance_geometry", "minimum_clearance_measurement"}
}


def _validated_vehicle_contract(observed):
    """Revalidate every field without defining a second numeric authority."""

    try:
        return validate_vehicle_contract(observed)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def _finite_number(value, label, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("{} must be numeric".format(label))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("{} must be finite".format(label))
    return value


def _normalize_required_topics(required_topics):
    if required_topics is None:
        return ()
    if not isinstance(required_topics, Mapping):
        raise TypeError("required_topics must be a topic-to-type mapping")
    normalized = []
    for name, type_name in required_topics.items():
        if (
            not isinstance(name, str)
            or not name.startswith("/")
            or not isinstance(type_name, str)
            or "/msg/" not in type_name
        ):
            raise ValueError("required_topics contains an invalid topic contract")
        normalized.append((name, type_name))
    return tuple(normalized)


@dataclass(frozen=True)
class GraphIdentityContract:
    """Manifest-bound authority for interpreting serialized graph evidence."""

    expected_control_roles: tuple
    trusted_non_control_roles: tuple
    relay_enabled: bool

    def __post_init__(self):
        if type(self.relay_enabled) is not bool:
            raise TypeError("relay_enabled must be boolean")

        def normalize(entries, label, allowed_roles):
            if not isinstance(entries, tuple):
                raise TypeError("{} must be a tuple".format(label))
            normalized = {}
            for item in entries:
                if (
                    not isinstance(item, tuple)
                    or len(item) != 2
                    or not isinstance(item[0], str)
                    or not item[0].startswith("/")
                    or item[0] == "/"
                    or item[0].endswith("/")
                    or "//" in item[0]
                    or any(character.isspace() for character in item[0])
                    or item[1] not in allowed_roles
                    or item[0] in normalized
                ):
                    raise ValueError("{} is invalid".format(label))
                normalized[item[0]] = item[1]
            return tuple(sorted(normalized.items()))

        controls = normalize(
            self.expected_control_roles,
            "expected_control_roles",
            {"controller", "relay"},
        )
        trusted = normalize(
            self.trusted_non_control_roles,
            "trusted_non_control_roles",
            {"simulator", "evaluator", "infrastructure"},
        )
        if set(dict(controls)).intersection(dict(trusted)):
            raise ValueError("graph identity contracts must not overlap")
        counts = Counter(role for _, role in controls)
        if (
            counts["controller"] != 1
            or counts["relay"] != int(self.relay_enabled)
        ):
            raise ValueError(
                "expected control identities disagree with relay_enabled"
            )
        object.__setattr__(self, "expected_control_roles", controls)
        object.__setattr__(self, "trusted_non_control_roles", trusted)


@dataclass(frozen=True)
class CaseEvidence:
    bag: Optional[BagEvidence]
    graph: Optional[GraphVerdict]
    graph_identity_contract: Optional[GraphIdentityContract]
    metrics: Optional[CaseMetrics]
    vehicle_contract: Optional[VehicleContract]


@dataclass(frozen=True)
class MetricGate:
    name: str
    minimum: float = None
    maximum: float = None
    required: bool = True
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True

    def __post_init__(self):
        if "planner_reported" in self.name:
            raise ValueError(
                "planner self-report cannot be used as an acceptance gate"
            )
        if self.name not in _CASE_METRIC_NAMES:
            raise ValueError("unknown case metric gate {}".format(self.name))
        if type(self.required) is not bool:
            raise TypeError("gate required flag must be boolean")
        if type(self.minimum_inclusive) is not bool:
            raise TypeError("minimum_inclusive must be boolean")
        if type(self.maximum_inclusive) is not bool:
            raise TypeError("maximum_inclusive must be boolean")
        minimum = _finite_number(
            self.minimum, "{} minimum".format(self.name), allow_none=True
        )
        maximum = _finite_number(
            self.maximum, "{} maximum".format(self.name), allow_none=True
        )
        if minimum is None and maximum is None:
            raise ValueError("gate {} requires a minimum or maximum".format(self.name))
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("gate {} has minimum above maximum".format(self.name))

    @classmethod
    def from_mapping(cls, name, values):
        if not isinstance(values, Mapping):
            raise TypeError("gate {} must be a mapping".format(name))
        allowed = {
            "minimum",
            "maximum",
            "required",
            "minimum_inclusive",
            "maximum_inclusive",
        }
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError("gate {} has unknown keys {}".format(name, unknown))
        return cls(name=name, **dict(values))


@dataclass(frozen=True)
class GateSet:
    method: str
    required_topics: tuple
    metric_gates: tuple

    def __post_init__(self):
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("gate method must be a non-empty string")
        if len({gate.name for gate in self.metric_gates}) != len(self.metric_gates):
            raise ValueError("metric gates contain duplicate names")

    @classmethod
    def from_mapping(
        cls,
        values,
        method="unspecified",
        required_topics=None,
    ):
        if not isinstance(values, Mapping):
            raise TypeError("gates must be a mapping")
        if "metrics" in values:
            metric_values = values["metrics"]
            if method == "unspecified" and isinstance(values.get("method"), str):
                method = values["method"]
        else:
            metric_values = values
        if not isinstance(metric_values, Mapping):
            raise TypeError("gate metrics must be a mapping")
        metric_gates = tuple(
            MetricGate.from_mapping(name, metric_values[name])
            for name in sorted(metric_values)
        )
        return cls(
            method=method,
            required_topics=_normalize_required_topics(required_topics),
            metric_gates=metric_gates,
        )


@dataclass(frozen=True)
class GateResult:
    name: str
    value: object
    passed: bool
    reason: str
    minimum: float = None
    maximum: float = None
    required: bool = True

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    failed_gates: tuple
    results: tuple
    method: str

    def to_dict(self):
        return {
            "passed": self.passed,
            "failed_gates": list(self.failed_gates),
            "method": self.method,
            "results": [result.to_dict() for result in self.results],
        }


def _append_once(items, value):
    if value not in items:
        items.append(value)


def _audit_bag(bag, expected_topics):
    failures = []
    if not isinstance(bag, BagEvidence):
        return ["bag_invalid"]
    if (
        type(bag.valid) is not bool
        or not bag.valid
        or not isinstance(bag.violations, tuple)
        or bag.violations
    ):
        _append_once(failures, "bag_invalid")
    valid_storage_files = (
        isinstance(bag.storage_files, tuple)
        and bool(bag.storage_files)
        and all(
            isinstance(path, str) and path.endswith(".db3")
            for path in bag.storage_files
        )
        and len(set(bag.storage_files)) == len(bag.storage_files)
    )
    valid_integer_evidence = all(
        not isinstance(value, bool) and isinstance(value, int)
        for value in (
            bag.message_count,
            bag.start_time_ns,
            bag.end_time_ns,
            bag.duration_ns,
        )
    )
    if bag.storage_id != "sqlite3" or not valid_storage_files:
        _append_once(failures, "bag_invalid")
    if not valid_integer_evidence:
        _append_once(failures, "bag_invalid")
    elif (
        bag.message_count <= 0
        or bag.duration_ns <= 0
        or bag.end_time_ns - bag.start_time_ns != bag.duration_ns
    ):
        _append_once(failures, "bag_invalid")

    valid_required_items = isinstance(bag.required_topics, tuple)
    valid_required_items = valid_required_items and all(
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[0], str)
        and item[0].startswith("/")
        and isinstance(item[1], str)
        and "/msg/" in item[1]
        for item in bag.required_topics
    )
    if not valid_required_items:
        required_items = ()
        required_map = {}
    else:
        required_items = bag.required_topics
        required_map = dict(required_items)
    if (
        not required_items
        or len(required_map) != len(required_items)
    ):
        _append_once(failures, "bag_required_topics")
    if expected_topics and required_map != dict(expected_topics):
        _append_once(failures, "bag_required_topics")

    topic_map = {}
    topics = bag.topics if isinstance(bag.topics, tuple) else ()
    if not isinstance(bag.topics, tuple):
        _append_once(failures, "bag_invalid")
    for topic in topics:
        valid_topic = isinstance(topic, BagTopicEvidence)
        valid_topic = valid_topic and isinstance(topic.name, str)
        valid_topic = valid_topic and topic.name.startswith("/")
        valid_topic = valid_topic and isinstance(topic.type_name, str)
        valid_topic = valid_topic and "/msg/" in topic.type_name
        if not valid_topic:
            _append_once(failures, "bag_invalid")
            continue
        if topic.name in topic_map:
            _append_once(failures, "bag_invalid")
            continue
        topic_map[topic.name] = topic
        integer_topic_evidence = all(
            not isinstance(value, bool) and isinstance(value, int)
            for value in (
                topic.metadata_count,
                topic.sql_count,
                topic.first_timestamp_ns,
                topic.last_timestamp_ns,
            )
        )
        if not integer_topic_evidence:
            _append_once(failures, "bag_invalid")
            continue
        if (
            topic.serialization_format != "cdr"
            or topic.metadata_count <= 0
            or topic.sql_count <= 0
            or topic.metadata_count != topic.sql_count
            or topic.first_timestamp_ns > topic.last_timestamp_ns
        ):
            _append_once(failures, "bag_invalid")

    if valid_integer_evidence and sum(
        topic.sql_count
        for topic in topic_map.values()
        if isinstance(topic.sql_count, int) and not isinstance(topic.sql_count, bool)
    ) != bag.message_count:
        _append_once(failures, "bag_invalid")
    valid_bound_topics = tuple(
        topic
        for topic in topic_map.values()
        if all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (topic.first_timestamp_ns, topic.last_timestamp_ns)
        )
    )
    if valid_integer_evidence and valid_bound_topics:
        if min(topic.first_timestamp_ns for topic in valid_bound_topics) != bag.start_time_ns:
            _append_once(failures, "bag_invalid")
        if max(topic.last_timestamp_ns for topic in valid_bound_topics) != bag.end_time_ns:
            _append_once(failures, "bag_invalid")

    selected_counts = Counter()
    required_messages = []
    messages = bag.messages if isinstance(bag.messages, tuple) else ()
    if not isinstance(bag.messages, tuple):
        _append_once(failures, "bag_invalid")
    for message in messages:
        if not isinstance(message, BagMessage):
            _append_once(failures, "bag_invalid")
            continue
        valid_message = (
            isinstance(message.topic_name, str)
            and message.topic_name.startswith("/")
            and isinstance(message.type_name, str)
            and "/msg/" in message.type_name
            and isinstance(message.timestamp_ns, int)
            and not isinstance(message.timestamp_ns, bool)
            and isinstance(message.serialized_data, bytes)
            and bool(message.serialized_data)
            and isinstance(message.storage_file, str)
        )
        if not valid_message:
            _append_once(failures, "bag_invalid")
            continue
        if not valid_storage_files or message.storage_file not in bag.storage_files:
            _append_once(failures, "bag_invalid")
        if message.topic_name in required_map:
            required_messages.append(message)
            selected_counts[message.topic_name] += 1
            if message.type_name != required_map[message.topic_name]:
                _append_once(failures, "bag_required_topics")

    for name, type_name in required_map.items():
        topic = topic_map.get(name)
        if (
            topic is None
            or topic.type_name != type_name
            or selected_counts[name] != topic.sql_count
        ):
            _append_once(failures, "bag_required_topics")
    try:
        validate_cdr_messages(tuple(required_messages))
    except BagValidationError:
        _append_once(failures, "bag_invalid")
    return failures


def _audit_graph(graph, identity_contract):
    if not isinstance(graph, GraphVerdict):
        return ["graph_rejected"]
    if not isinstance(identity_contract, GraphIdentityContract):
        return ["graph_rejected"]
    try:
        accepted = graph.accepted
        violations = graph.violations
        inspected_nodes = graph.inspected_nodes
        inspected_edges = graph.inspected_edges
        stored_role_counts = graph.required_role_counts
        stored_expected_roles = graph.expected_control_roles
        stored_trusted_roles = graph.trusted_non_control_roles
        observation_errors = graph.observation_errors
    except AttributeError:
        return ["graph_rejected"]
    if (
        type(accepted) is not bool
        or not accepted
        or not isinstance(violations, tuple)
        or violations
        or not isinstance(inspected_nodes, tuple)
        or not inspected_nodes
        or not isinstance(inspected_edges, tuple)
        or not isinstance(stored_role_counts, tuple)
        or not isinstance(stored_expected_roles, tuple)
        or not isinstance(stored_trusted_roles, tuple)
        or not isinstance(observation_errors, tuple)
    ):
        return ["graph_rejected"]
    if any(not isinstance(node, InspectedNode) for node in inspected_nodes):
        return ["graph_rejected"]
    if any(not isinstance(edge, GraphEdge) for edge in inspected_edges):
        return ["graph_rejected"]
    required_role_counts = {}
    for item in stored_role_counts:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or isinstance(item[1], bool)
            or not isinstance(item[1], int)
            or item[1] < 0
            or item[0] in required_role_counts
        ):
            return ["graph_rejected"]
        required_role_counts[item[0]] = item[1]
    if (
        set(required_role_counts) != {"controller", "relay"}
        or required_role_counts["controller"] != 1
        or required_role_counts["relay"] not in {0, 1}
    ):
        return ["graph_rejected"]
    expected_control_roles = {}
    for item in stored_expected_roles:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not item[0].startswith("/")
            or item[0] == "/"
            or item[0].endswith("/")
            or "//" in item[0]
            or any(character.isspace() for character in item[0])
            or item[1] not in {"controller", "relay"}
            or item[0] in expected_control_roles
        ):
            return ["graph_rejected"]
        expected_control_roles[item[0]] = item[1]
    expected_counts = Counter(expected_control_roles.values())
    if any(
        expected_counts[role] != required_role_counts[role]
        for role in ("controller", "relay")
    ):
        return ["graph_rejected"]
    trusted_non_control_roles = {}
    for item in stored_trusted_roles:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not item[0].startswith("/")
            or item[0] == "/"
            or item[0].endswith("/")
            or "//" in item[0]
            or any(character.isspace() for character in item[0])
            or item[1] not in {
                "simulator",
                "evaluator",
                "infrastructure",
            }
            or item[0] in trusted_non_control_roles
            or item[0] in expected_control_roles
        ):
            return ["graph_rejected"]
        trusted_non_control_roles[item[0]] = item[1]
    if (
        tuple(sorted(expected_control_roles.items()))
        != identity_contract.expected_control_roles
        or tuple(sorted(trusted_non_control_roles.items()))
        != identity_contract.trusted_non_control_roles
        or required_role_counts
        != {
            "controller": 1,
            "relay": int(identity_contract.relay_enabled),
        }
    ):
        return ["graph_rejected"]
    if any(
        not isinstance(error, str) or not error
        for error in observation_errors
    ):
        return ["graph_rejected"]
    node_names = [node.node_name for node in inspected_nodes]
    if len(set(node_names)) != len(node_names):
        return ["graph_rejected"]
    process_roles = {node.node_name: node.role for node in inspected_nodes}
    node_infos = {
        node.node_name: {
            "subscriptions": node.subscriptions,
            "publishers": node.publishers,
        }
        for node in inspected_nodes
    }
    try:
        revalidated = validate_controller_graph(
            process_roles,
            node_infos,
            required_role_counts=required_role_counts,
            expected_control_roles=expected_control_roles,
            trusted_non_control_roles=trusted_non_control_roles,
            observation_errors=observation_errors,
        )
    except (TypeError, ValueError):
        return ["graph_rejected"]
    if (
        not revalidated.accepted
        or revalidated != graph
    ):
        return ["graph_rejected"]
    return []


def _audit_metrics(metrics):
    failures = []
    if not isinstance(metrics, CaseMetrics):
        return ["missing_metrics"]
    if isinstance(metrics.sample_count, bool) or not isinstance(
        metrics.sample_count, int
    ):
        return ["metrics_invalid"]
    if metrics.sample_count < 2:
        _append_once(failures, "sample_count")
    integer_fields = {
        "collision_count",
        "reset_count",
        "command_finite_violations",
        "lap_count",
    }
    for field in fields(CaseMetrics):
        if field.name == "sample_count":
            continue
        value = getattr(metrics, field.name)
        if value is None:
            continue
        if field.name == "minimum_clearance_measurement":
            if type(value) is not ClearanceMeasurement:
                _append_once(failures, "metrics_invalid")
            continue
        if field.name == "clearance_geometry":
            if type(value) is not ClearanceGeometry:
                _append_once(failures, "metrics_invalid")
            continue
        if field.name in integer_fields:
            valid_type = not isinstance(value, bool) and isinstance(value, int)
            if not valid_type or value < 0:
                _append_once(failures, "metrics_invalid")
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            _append_once(failures, "metrics_invalid")
    for name, missing_name, failure_name in (
        ("collision_count", "missing_collision_count", "collision_count"),
        ("reset_count", "missing_reset_count", "reset_count"),
        (
            "command_finite_violations",
            "missing_command_finite",
            "command_finite",
        ),
    ):
        value = getattr(metrics, name)
        if value is None:
            _append_once(failures, missing_name)
        elif (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            _append_once(failures, "metrics_invalid")
        elif value != 0:
            _append_once(failures, failure_name)
    if metrics.real_time_factor is None:
        _append_once(failures, "missing_real_time_factor")
    elif (
        isinstance(metrics.real_time_factor, bool)
        or not isinstance(metrics.real_time_factor, (int, float))
        or not math.isfinite(float(metrics.real_time_factor))
    ):
        _append_once(failures, "metrics_invalid")
    elif metrics.real_time_factor <= 0.0:
        _append_once(failures, "real_time_factor")
    if (
        metrics.minimum_clearance_m is not None
        and metrics.clearance_geometry is None
    ):
        _append_once(failures, "missing_clearance_geometry")
    measurement = metrics.minimum_clearance_measurement
    if measurement is None:
        if (
            metrics.minimum_clearance_m is not None
            or metrics.clearance_geometry is not None
        ):
            _append_once(failures, "metrics_invalid")
    elif type(measurement) is not ClearanceMeasurement:
        _append_once(failures, "metrics_invalid")
    else:
        try:
            bound = (
                type(measurement.geometry) is ClearanceGeometry
                and metrics.clearance_geometry is measurement.geometry
                and type(metrics.minimum_clearance_m) is float
                and math.isfinite(measurement.clearance_m)
                and metrics.minimum_clearance_m == measurement.clearance_m
            )
        except (AttributeError, TypeError, ValueError, OverflowError):
            bound = False
        if not bound:
            _append_once(failures, "metrics_invalid")
    return failures


def _audit_clearance_geometry(metrics, vehicle_contract):
    if not isinstance(metrics, CaseMetrics):
        return []
    measurement = metrics.minimum_clearance_measurement
    if measurement is None:
        return []
    if type(measurement) is not ClearanceMeasurement:
        return ["clearance_geometry_mismatch"]
    try:
        geometry = measurement.geometry
    except (AttributeError, TypeError):
        return ["clearance_geometry_mismatch"]
    if (
        type(geometry) is not ClearanceGeometry
        or metrics.clearance_geometry is not geometry
    ):
        return ["clearance_geometry_mismatch"]
    validated_contract = _validated_vehicle_contract(vehicle_contract)
    if validated_contract is None:
        return []
    try:
        expected_pairs = (
            (geometry.vehicle_length_m, validated_contract.length_m),
            (geometry.vehicle_width_m, validated_contract.width_m),
            (geometry.laser_x_offset_m, validated_contract.lidar_dist_m),
        )
        for observed, expected in expected_pairs:
            if (
                isinstance(observed, bool)
                or not isinstance(observed, (int, float))
                or not math.isfinite(float(observed))
                or not math.isclose(
                    float(observed),
                    float(expected),
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
            ):
                return ["clearance_geometry_mismatch"]
    except (AttributeError, TypeError, ValueError, OverflowError):
        return ["clearance_geometry_mismatch"]
    return []


def _evaluate_metric_gate(metrics, gate):
    value = getattr(metrics, gate.name) if isinstance(metrics, CaseMetrics) else None
    if value is None:
        passed = not gate.required
        reason = "unavailable" if gate.required else "optional unavailable"
        return GateResult(
            name=gate.name,
            value=None,
            passed=passed,
            reason=reason,
            minimum=gate.minimum,
            maximum=gate.maximum,
            required=gate.required,
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return GateResult(
            gate.name,
            value,
            False,
            "metric is not numeric",
            gate.minimum,
            gate.maximum,
            gate.required,
        )
    value = float(value)
    if not math.isfinite(value):
        return GateResult(
            gate.name,
            value,
            False,
            "metric is non-finite",
            gate.minimum,
            gate.maximum,
            gate.required,
        )

    passed = True
    reasons = []
    if gate.minimum is not None:
        minimum_ok = (
            value >= gate.minimum
            if gate.minimum_inclusive
            else value > gate.minimum
        )
        if not minimum_ok:
            passed = False
            operator = ">=" if gate.minimum_inclusive else ">"
            reasons.append("requires {} {}".format(operator, gate.minimum))
    if gate.maximum is not None:
        maximum_ok = (
            value <= gate.maximum
            if gate.maximum_inclusive
            else value < gate.maximum
        )
        if not maximum_ok:
            passed = False
            operator = "<=" if gate.maximum_inclusive else "<"
            reasons.append("requires {} {}".format(operator, gate.maximum))
    return GateResult(
        name=gate.name,
        value=value,
        passed=passed,
        reason="within threshold" if passed else "; ".join(reasons),
        minimum=gate.minimum,
        maximum=gate.maximum,
        required=gate.required,
    )


def evaluate_case(evidence, gates):
    """Evaluate typed evidence, applying hard failures before scalar gates."""

    if not isinstance(evidence, CaseEvidence):
        raise TypeError("evidence must be CaseEvidence")
    if not isinstance(gates, GateSet):
        if isinstance(gates, Mapping):
            gates = GateSet.from_mapping(gates)
        else:
            raise TypeError("gates must be GateSet or a gate mapping")

    failures = []
    if evidence.bag is None:
        _append_once(failures, "missing_bag")
    else:
        for failure in _audit_bag(evidence.bag, gates.required_topics):
            _append_once(failures, failure)
    if evidence.graph is None:
        _append_once(failures, "missing_graph")
    if evidence.graph_identity_contract is None:
        _append_once(failures, "missing_graph_identity_contract")
    if (
        evidence.graph is not None
        and evidence.graph_identity_contract is not None
    ):
        for failure in _audit_graph(
            evidence.graph, evidence.graph_identity_contract
        ):
            _append_once(failures, failure)
    if evidence.metrics is None:
        _append_once(failures, "missing_metrics")
    else:
        for failure in _audit_metrics(evidence.metrics):
            _append_once(failures, failure)
    if evidence.vehicle_contract is None:
        _append_once(failures, "missing_vehicle_contract")
    elif _validated_vehicle_contract(evidence.vehicle_contract) is None:
        _append_once(failures, "vehicle_contract_mismatch")
    for failure in _audit_clearance_geometry(
        evidence.metrics, evidence.vehicle_contract
    ):
        _append_once(failures, failure)

    results = tuple(
        _evaluate_metric_gate(evidence.metrics, gate) for gate in gates.metric_gates
    )
    for result in results:
        if not result.passed:
            _append_once(failures, result.name)
    return Verdict(
        passed=not failures,
        failed_gates=tuple(failures),
        results=results,
        method=gates.method,
    )


def _atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}-".format(path.name), suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, str(path))
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _csv_payload(metrics):
    values = metrics.to_dict()
    field_names = sorted(values)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=field_names, lineterminator="\n")
    writer.writeheader()
    writer.writerow(
        {name: "" if values[name] is None else values[name] for name in field_names}
    )
    return stream.getvalue().encode("utf-8")


def _markdown_payload(verdict):
    lines = [
        "# Verdict: {}".format("PASS" if verdict.passed else "FAIL"),
        "",
        "Method: `{}`".format(verdict.method),
        "",
        "| Gate | Value | Result | Reason |",
        "| --- | ---: | :---: | --- |",
    ]
    for result in verdict.results:
        value = "unavailable" if result.value is None else repr(result.value)
        lines.append(
            "| {} | {} | {} | {} |".format(
                result.name,
                value,
                "PASS" if result.passed else "FAIL",
                result.reason,
            )
        )
    if verdict.failed_gates:
        lines.extend(
            [
                "",
                "Failed gates: {}".format(
                    ", ".join("`{}`".format(name) for name in verdict.failed_gates)
                ),
            ]
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_case_outputs(output_directory, metrics, verdict):
    """Atomically render deterministic JSON, CSV, and Markdown evidence."""

    if not isinstance(metrics, CaseMetrics):
        raise TypeError("metrics must be CaseMetrics")
    if not isinstance(verdict, Verdict):
        raise TypeError("verdict must be Verdict")
    output_directory = Path(output_directory)
    paths = {
        "metrics_json": output_directory / "metrics.json",
        "metrics_csv": output_directory / "metrics.csv",
        "verdict_markdown": output_directory / "verdict.md",
    }
    json_payload = (
        json.dumps(
            metrics.to_dict(),
            allow_nan=False,
            indent=2,
            sort_keys=True,
            separators=(",", ": "),
        )
        + "\n"
    ).encode("utf-8")
    _atomic_write(paths["metrics_json"], json_payload)
    _atomic_write(paths["metrics_csv"], _csv_payload(metrics))
    _atomic_write(paths["verdict_markdown"], _markdown_payload(verdict))
    return paths


__all__ = (
    "CaseEvidence",
    "GraphIdentityContract",
    "GateResult",
    "GateSet",
    "MetricGate",
    "Verdict",
    "evaluate_case",
    "write_case_outputs",
)
