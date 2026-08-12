"""Fail-closed validation of controller-owned ROS graph evidence."""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple


_KNOWN_ROLES = frozenset(
    {"simulator", "controller", "relay", "evaluator", "infrastructure"}
)
_NON_CONTROL_ROLES = frozenset(
    {"simulator", "evaluator", "infrastructure"}
)
_CONTROLLER_SUBSCRIPTIONS = frozenset(
    {"/scan", "/odom", "/parameter_events"}
)
_DORMANT_CANDIDATE_SUBSCRIPTIONS = frozenset(
    {
        "/mapless_rh/disabled/map",
        "/mapless_rh/disabled/global_raceline_state",
        "/mapless_rh/disabled/global_speed_state",
    }
)
_ROS_INTERNAL_TOPICS = frozenset({"/parameter_events", "/rosout"})
_FORBIDDEN_GLOBAL_SUBSCRIPTIONS = frozenset(
    {"/map", "/tf", "/tf_static", "/clock", "/drive"}
)
_OUTPUT_ONLY_EVIDENCE_TOPICS = frozenset(
    {
        "/vda_rhp/planner_debug",
        "/vda_rhp/planner_profiling",
        "/vda_rhp/committed_trajectory",
        "/vda_rhp/temporal_corridor",
        "/mapless_rh/continuous_state",
        "/mapless_rh/local_time_gain_state",
        "/mapless_rh/sn_lptg_state",
        "/mapless_rh/sn_lptg_handoff_state",
    }
)
_FORBIDDEN_TOPIC_MARKERS = (
    "ground_truth",
    "centerline",
    "raceline",
    "experiment_status",
    "simulator/state",
    "simulator_state",
)
_RELAY_SUBSCRIPTIONS = ("/drive_vda_shadow",)
_RELAY_PUBLISHERS = ("/drive_sim",)


@dataclass(frozen=True)
class GraphEdge:
    """One observed publisher or subscription edge for a supplied process."""

    node_name: str
    role: str
    direction: str
    topic: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "node_name": self.node_name,
            "role": self.role,
            "direction": self.direction,
            "topic": self.topic,
        }


@dataclass(frozen=True)
class InspectedNode:
    """Normalized graph evidence inspected for a supplied process."""

    node_name: str
    role: str
    subscriptions: Tuple[str, ...]
    publishers: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_name": self.node_name,
            "role": self.role,
            "subscriptions": list(self.subscriptions),
            "publishers": list(self.publishers),
        }


@dataclass(frozen=True)
class GraphVerdict:
    """Serializable result of validating the complete supplied graph."""

    accepted: bool
    violations: Tuple[str, ...]
    inspected_nodes: Tuple[InspectedNode, ...]
    inspected_edges: Tuple[GraphEdge, ...]
    required_role_counts: Tuple[Tuple[str, int], ...] = ()
    expected_control_roles: Tuple[Tuple[str, str], ...] = ()
    trusted_non_control_roles: Tuple[Tuple[str, str], ...] = ()
    observation_errors: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "violations": list(self.violations),
            "inspected_nodes": [node.to_dict() for node in self.inspected_nodes],
            "inspected_edges": [edge.to_dict() for edge in self.inspected_edges],
            "required_role_counts": dict(self.required_role_counts),
            "expected_control_roles": dict(self.expected_control_roles),
            "trusted_non_control_roles": dict(
                self.trusted_non_control_roles
            ),
            "observation_errors": list(self.observation_errors),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GraphVerdict":
        """Load the complete JSON graph evidence without trusting its verdict."""

        payload = _mapping(value, "graph verdict")
        required_fields = {
            "accepted",
            "violations",
            "inspected_nodes",
            "inspected_edges",
            "required_role_counts",
            "expected_control_roles",
            "trusted_non_control_roles",
            "observation_errors",
        }
        if set(payload) != required_fields:
            raise ValueError("graph verdict fields do not match the evidence schema")
        if type(payload["accepted"]) is not bool:
            raise TypeError("graph verdict accepted must be boolean")

        nodes = tuple(
            _inspected_node_from_dict(item)
            for item in _sequence(payload["inspected_nodes"], "inspected_nodes")
        )
        edges = tuple(
            _graph_edge_from_dict(item)
            for item in _sequence(payload["inspected_edges"], "inspected_edges")
        )
        required_role_counts = _required_role_counts(
            payload["required_role_counts"]
        )
        if {role for role, _ in required_role_counts} != {
            "controller",
            "relay",
        }:
            raise ValueError(
                "required_role_counts must contain controller and relay"
            )
        candidate = cls(
            accepted=payload["accepted"],
            violations=_strings(payload["violations"], "violations"),
            inspected_nodes=nodes,
            inspected_edges=edges,
            required_role_counts=required_role_counts,
            expected_control_roles=_expected_control_roles(
                payload["expected_control_roles"]
            ),
            trusted_non_control_roles=tuple(
                _trusted_non_control_roles(
                    payload["trusted_non_control_roles"]
                ).items()
            ),
            observation_errors=_strings(
                payload["observation_errors"], "observation_errors"
            ),
        )
        process_roles = {
            node.node_name: node.role
            for node in candidate.inspected_nodes
            if node.role != "unassigned"
        }
        node_infos = {
            node.node_name: {
                "subscriptions": node.subscriptions,
                "publishers": node.publishers,
            }
            for node in candidate.inspected_nodes
        }
        revalidated = validate_controller_graph(
            process_roles,
            node_infos,
            required_role_counts=dict(candidate.required_role_counts),
            expected_control_roles=dict(candidate.expected_control_roles),
            trusted_non_control_roles=dict(
                candidate.trusted_non_control_roles
            ),
            observation_errors=candidate.observation_errors,
        )
        if revalidated != candidate:
            raise ValueError("graph verdict does not match its inspected evidence")
        return candidate


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("{} must be a mapping".format(field_name))
    return value


def _sequence(value: Any, field_name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("{} must be a sequence".format(field_name))
    return value


def _strings(value: Any, field_name: str) -> Tuple[str, ...]:
    values = _sequence(value, field_name)
    normalized = []
    for item in values:
        if not isinstance(item, str) or not item:
            raise ValueError("{} must contain non-empty strings".format(field_name))
        normalized.append(item)
    return tuple(normalized)


def _node_name(value: Any) -> str:
    if not isinstance(value, str) or not value or not value.startswith("/"):
        # Process identifiers are normally not ROS node names, so only reject
        # empty or non-string values. A leading slash remains valid evidence.
        if not isinstance(value, str) or not value:
            raise ValueError("process name must be a non-empty string")
    return value


def _topics(value: Any, field_name: str) -> Tuple[str, ...]:
    value = _sequence(value, field_name)

    topics = []
    for topic in value:
        if (
            not isinstance(topic, str)
            or not topic.startswith("/")
            or topic == "/"
            or any(character.isspace() for character in topic)
        ):
            raise ValueError("{} contains an invalid absolute topic".format(field_name))
        topics.append(topic)
    if len(set(topics)) != len(topics):
        raise ValueError("{} contains duplicate topics".format(field_name))
    return tuple(sorted(topics))


def _required_role_counts(value: Any) -> Tuple[Tuple[str, int], ...]:
    if value is None:
        return ()
    counts = _mapping(value, "required_role_counts")
    normalized = []
    for role, count in counts.items():
        if role not in {"controller", "relay"}:
            raise ValueError(
                "required_role_counts contains unsupported role {!r}".format(role)
            )
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                "required_role_counts for {} must be a non-negative integer".format(
                    role
                )
            )
        normalized.append((role, count))
    return tuple(sorted(normalized))


def _absolute_node_fqn(value: Any, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.startswith("/")
        or value == "/"
        or value.endswith("/")
        or "//" in value
        or any(character.isspace() for character in value)
    ):
        raise ValueError("{} contains an invalid absolute FQN".format(field_name))
    return value


def _role_binding_items(value: Any, field_name: str):
    if isinstance(value, Mapping):
        return tuple(value.items())
    records = _sequence(value, field_name)
    items = []
    for record in records:
        if (
            isinstance(record, (str, bytes))
            or not isinstance(record, Sequence)
            or len(record) != 2
        ):
            raise ValueError("{} must contain (FQN, role) pairs".format(field_name))
        items.append((record[0], record[1]))
    return tuple(items)


def _normalize_role_bindings(value, field_name, allowed_roles):
    if value is None:
        return {}
    normalized = {}
    for raw_node_name, role in _role_binding_items(value, field_name):
        node_name = _absolute_node_fqn(raw_node_name, field_name)
        if node_name in normalized:
            raise ValueError("{} contains duplicate FQNs".format(field_name))
        if role not in allowed_roles:
            raise ValueError(
                "{} node {} has invalid role {!r}".format(
                    field_name, node_name, role
                )
            )
        normalized[node_name] = role
    return {name: normalized[name] for name in sorted(normalized)}


def _trusted_non_control_roles(value: Any) -> Dict[str, str]:
    return _normalize_role_bindings(
        value, "trusted_non_control_roles", _NON_CONTROL_ROLES
    )


def _expected_control_roles(value: Any) -> Tuple[Tuple[str, str], ...]:
    normalized = _normalize_role_bindings(
        value, "expected_control_roles", {"controller", "relay"}
    )
    return tuple(normalized.items())


def _inspected_node_from_dict(value: Any) -> InspectedNode:
    payload = _mapping(value, "inspected node")
    if set(payload) != {"node_name", "role", "subscriptions", "publishers"}:
        raise ValueError("inspected node fields do not match the evidence schema")
    name = _node_name(payload["node_name"])
    role = payload["role"]
    if not isinstance(role, str) or not role:
        raise ValueError("inspected node role must be a non-empty string")
    return InspectedNode(
        node_name=name,
        role=role,
        subscriptions=_topics(payload["subscriptions"], "subscriptions"),
        publishers=_topics(payload["publishers"], "publishers"),
    )


def _graph_edge_from_dict(value: Any) -> GraphEdge:
    payload = _mapping(value, "inspected edge")
    if set(payload) != {"node_name", "role", "direction", "topic"}:
        raise ValueError("inspected edge fields do not match the evidence schema")
    name = _node_name(payload["node_name"])
    role = payload["role"]
    direction = payload["direction"]
    if not isinstance(role, str) or not role:
        raise ValueError("inspected edge role must be a non-empty string")
    if direction not in {"subscription", "publisher"}:
        raise ValueError("inspected edge direction is invalid")
    topic = _topics((payload["topic"],), "inspected edge topic")[0]
    return GraphEdge(name, role, direction, topic)


def _forbidden_controller_topic(topic: str) -> bool:
    lowered = topic.lower()
    return topic in _FORBIDDEN_GLOBAL_SUBSCRIPTIONS or any(
        marker in lowered for marker in _FORBIDDEN_TOPIC_MARKERS
    )


def _controller_subscription_allowed(topic: str) -> bool:
    if topic in _DORMANT_CANDIDATE_SUBSCRIPTIONS:
        return True
    if (
        _forbidden_controller_topic(topic)
        or topic in _OUTPUT_ONLY_EVIDENCE_TOPICS
    ):
        return False
    return topic in _CONTROLLER_SUBSCRIPTIONS


def _controller_publisher_allowed(topic: str) -> bool:
    if topic.startswith("/battle_fast2/"):
        lowered = topic.lower()
        return not any(
            marker in lowered
            for marker in (
                "ground_truth",
                "centerline",
                "experiment_status",
                "simulator/state",
                "simulator_state",
            )
        )
    if _forbidden_controller_topic(topic):
        return False
    return (
        topic in _ROS_INTERNAL_TOPICS
        or topic in _OUTPUT_ONLY_EVIDENCE_TOPICS
        or topic == "/drive_vda_shadow"
        or topic.startswith("/vda_rhp/")
    )


def validate_controller_graph(
    process_roles: Mapping[str, str],
    node_infos: Mapping[str, Mapping[str, Sequence[str]]],
    required_role_counts: Mapping[str, int] = None,
    expected_control_roles=None,
    trusted_non_control_roles=None,
    observation_errors: Sequence[str] = (),
) -> GraphVerdict:
    """Validate every supplied node and edge from a graph snapshot.

    Controller and relay roles retain their role-specific edge contracts.
    Other roles are still recorded so global command ownership and evaluator
    isolation can be proven. Unknown or missing roles are rejected so a process
    cannot evade inspection by omitting or inventing a role.
    """

    roles = _mapping(process_roles, "process_roles")
    infos = _mapping(node_infos, "node_infos")
    normalized_required_counts = _required_role_counts(required_role_counts)
    normalized_expected_roles = _expected_control_roles(
        expected_control_roles
    )
    normalized_trusted_roles = _trusted_non_control_roles(
        trusted_non_control_roles
    )
    trusted_contract_supplied = trusted_non_control_roles is not None
    normalized_observation_errors = _strings(
        observation_errors, "observation_errors"
    )
    normalized_roles = {}
    violations = [
        "graph observation error: {}".format(error)
        for error in normalized_observation_errors
    ]

    for raw_name, role in roles.items():
        name = _node_name(raw_name)
        if not isinstance(role, str):
            raise TypeError("process role for {} must be a string".format(name))
        normalized_roles[name] = role
        if role not in _KNOWN_ROLES:
            violations.append(
                "{} has unknown process role {!r}".format(name, role)
            )

    normalized_infos = {}
    for raw_name, raw_info in infos.items():
        name = _node_name(raw_name)
        normalized_infos[name] = raw_info
        if name not in normalized_roles:
            violations.append(
                "{} has node evidence but is missing process role evidence".format(
                    name
                )
            )

    inspected_nodes = []
    inspected_edges = []
    supplied_names = sorted(set(normalized_roles) | set(normalized_infos))
    for name in supplied_names:
        role = normalized_roles.get(name, "unassigned")
        raw_info = normalized_infos.get(name)
        if raw_info is None:
            violations.append("{} {} is missing node evidence".format(role, name))
            subscriptions = ()
            publishers = ()
        else:
            info = _mapping(raw_info, "node_infos[{!r}]".format(name))
            missing_fields = [
                field
                for field in ("subscriptions", "publishers")
                if field not in info
            ]
            for field in missing_fields:
                violations.append(
                    "{} {} is missing {} evidence".format(role, name, field)
                )
            subscriptions = _topics(
                info.get("subscriptions", ()),
                "node_infos[{!r}].subscriptions".format(name),
            )
            publishers = _topics(
                info.get("publishers", ()),
                "node_infos[{!r}].publishers".format(name),
            )

        inspected_nodes.append(
            InspectedNode(
                node_name=name,
                role=role,
                subscriptions=subscriptions,
                publishers=publishers,
            )
        )
        inspected_edges.extend(
            GraphEdge(name, role, "subscription", topic)
            for topic in subscriptions
        )
        inspected_edges.extend(
            GraphEdge(name, role, "publisher", topic) for topic in publishers
        )

        if role == "controller":
            for topic in subscriptions:
                if not _controller_subscription_allowed(topic):
                    violations.append(
                        "controller {} has forbidden or unknown subscription {}".format(
                            name, topic
                        )
                    )
            for topic in publishers:
                if not _controller_publisher_allowed(topic):
                    violations.append(
                        "controller {} has forbidden or unknown publisher {}".format(
                            name, topic
                        )
                    )
        elif role == "relay":
            data_subscriptions = subscriptions
            data_publishers = tuple(
                topic for topic in publishers if topic not in _ROS_INTERNAL_TOPICS
            )
            if data_subscriptions != _RELAY_SUBSCRIPTIONS:
                violations.append(
                    "relay {} data subscriptions must be exactly {}".format(
                        name, _RELAY_SUBSCRIPTIONS[0]
                    )
                )
            if data_publishers != _RELAY_PUBLISHERS:
                violations.append(
                    "relay {} data publishers must be exactly {}".format(
                        name, _RELAY_PUBLISHERS[0]
                    )
                )

        if "/drive" in publishers:
            violations.append(
                "node {} with role {} must not publish /drive".format(name, role)
            )

    observed_role_counts = {
        role: sum(1 for node in inspected_nodes if node.role == role)
        for role, _ in normalized_required_counts
    }
    for role, required_count in normalized_required_counts:
        observed_count = observed_role_counts[role]
        if observed_count != required_count:
            violations.append(
                "required exactly {} {} node(s); observed {}".format(
                    required_count, role, observed_count
                )
            )

    if normalized_required_counts:
        expected_roles = dict(normalized_expected_roles)
        required_counts = dict(normalized_required_counts)
        for role in ("controller", "relay"):
            expected_count = sum(
                1 for expected_role in expected_roles.values()
                if expected_role == role
            )
            if expected_count != required_counts.get(role, 0):
                violations.append(
                    "expected_control_roles defines {} {} node(s); "
                    "required_role_counts requires {}".format(
                        expected_count, role, required_counts.get(role, 0)
                    )
                )
        for name, expected_role in normalized_expected_roles:
            observed_role = normalized_roles.get(name)
            if observed_role != expected_role:
                violations.append(
                    "expected {} {} is missing or has observed role {}".format(
                        expected_role, name, observed_role or "none"
                    )
                )
        for name, observed_role in sorted(normalized_roles.items()):
            if (
                observed_role in {"controller", "relay"}
                and expected_roles.get(name) != observed_role
            ):
                violations.append(
                    "unexpected {} {} owns a role-defining publisher".format(
                        observed_role, name
                    )
                )

    if trusted_contract_supplied:
        expected_trusted_roles = dict(normalized_trusted_roles)
        expected_control_role_map = dict(normalized_expected_roles)
        for name in sorted(
            set(expected_control_role_map).intersection(expected_trusted_roles)
        ):
            violations.append(
                "node {} cannot be both expected control and trusted "
                "non-control".format(name)
            )
        for name, expected_role in sorted(expected_trusted_roles.items()):
            observed_role = normalized_roles.get(name)
            if observed_role != expected_role:
                violations.append(
                    "trusted {} {} is missing or has observed role {}".format(
                        expected_role, name, observed_role or "none"
                    )
                )
        for name, observed_role in sorted(normalized_roles.items()):
            if (
                observed_role in _NON_CONTROL_ROLES
                and expected_trusted_roles.get(name) != observed_role
            ):
                violations.append(
                    "unexpected non-control node {} has role {}".format(
                        name, observed_role
                    )
                )

    shadow_publishers = tuple(
        (node.node_name, node.role)
        for node in inspected_nodes
        if "/drive_vda_shadow" in node.publishers
    )
    if len(shadow_publishers) != 1:
        owners = (
            ", ".join(
                "{} ({})".format(name, role)
                for name, role in shadow_publishers
            )
            if shadow_publishers
            else "none"
        )
        violations.append(
            "exactly one node must publish /drive_vda_shadow globally; "
            "observed {} ({})".format(len(shadow_publishers), owners)
        )
    elif shadow_publishers[0][1] != "controller":
        name, role = shadow_publishers[0]
        violations.append(
            "the sole /drive_vda_shadow publisher {} has role {}; "
            "controller role required".format(name, role)
        )

    bridge_publishers = tuple(
        (node.node_name, node.role)
        for node in inspected_nodes
        if "/drive_sim" in node.publishers
    )
    for name, role in bridge_publishers:
        if role != "relay":
            violations.append(
                "/drive_sim publisher {} has role {}; relay role required".format(
                    name, role
                )
            )

    controller_nodes = tuple(
        node for node in inspected_nodes if node.role == "controller"
    )
    evaluator_nodes = tuple(
        node for node in inspected_nodes if node.role == "evaluator"
    )
    for evaluator in evaluator_nodes:
        outputs = set(evaluator.publishers)
        for controller in controller_nodes:
            for topic in sorted(outputs.intersection(controller.subscriptions)):
                violations.append(
                    "evaluator {} output {} feeds controller {} input".format(
                        evaluator.node_name, topic, controller.node_name
                    )
                )

    evidence_nodes = tuple(inspected_nodes)
    evidence_edges = tuple(inspected_edges)
    evidence_violations = tuple(violations)
    return GraphVerdict(
        accepted=not evidence_violations,
        violations=evidence_violations,
        inspected_nodes=evidence_nodes,
        inspected_edges=evidence_edges,
        required_role_counts=normalized_required_counts,
        expected_control_roles=normalized_expected_roles,
        trusted_non_control_roles=tuple(
            normalized_trusted_roles.items()
        ),
        observation_errors=normalized_observation_errors,
    )


def _append_observation_error(errors, message):
    if message not in errors:
        errors.append(message)


def _exception_message(error):
    try:
        detail = str(error)
    except Exception:
        detail = ""
    if not detail:
        detail = error.__class__.__name__
    return detail


def _endpoint_field(endpoint, field_name):
    if isinstance(endpoint, Mapping):
        if field_name not in endpoint:
            raise ValueError("endpoint is missing {}".format(field_name))
        return endpoint[field_name]
    try:
        return getattr(endpoint, field_name)
    except AttributeError:
        raise ValueError("endpoint is missing {}".format(field_name))


def _normalize_endpoint_identity(endpoint):
    node_name = _endpoint_field(endpoint, "node_name")
    namespace = _endpoint_field(endpoint, "node_namespace")
    if not isinstance(node_name, str) or not node_name:
        raise ValueError("endpoint node_name must be a non-empty string")
    if not isinstance(namespace, str):
        raise ValueError("endpoint node_namespace must be a string")
    if any(character.isspace() for character in node_name + namespace):
        raise ValueError("endpoint identity must not contain whitespace")

    query_name = node_name.strip("/")
    if not query_name or "//" in node_name:
        raise ValueError("endpoint node_name is invalid")
    namespace = namespace or "/"
    if not namespace.startswith("/"):
        namespace = "/" + namespace
    if "//" in namespace:
        raise ValueError("endpoint node_namespace is invalid")
    namespace = namespace.rstrip("/") or "/"

    if node_name.startswith("/"):
        fully_qualified_name = "/" + query_name
    elif namespace == "/":
        fully_qualified_name = "/" + query_name
    else:
        fully_qualified_name = namespace + "/" + query_name
    return fully_qualified_name, query_name, namespace


def _endpoint_sequence(value, label):
    if isinstance(value, (str, bytes)):
        raise TypeError("{} must return endpoint records".format(label))
    try:
        return tuple(value)
    except TypeError:
        raise TypeError("{} must return endpoint records".format(label))


def _topic_names_from_node_query(value, label, errors):
    try:
        records = _endpoint_sequence(value, label)
    except (TypeError, ValueError) as error:
        _append_observation_error(
            errors, "{}: {}".format(label, _exception_message(error))
        )
        return ()

    topics = set()
    for index, record in enumerate(records):
        try:
            if (
                isinstance(record, (str, bytes))
                or not isinstance(record, Sequence)
                or len(record) != 2
            ):
                raise ValueError("record must be a (topic, types) pair")
            topic = _topics(
                (record[0],), "{} record {}".format(label, index)
            )[0]
        except (TypeError, ValueError) as error:
            _append_observation_error(
                errors,
                "{} record {}: {}".format(
                    label, index, _exception_message(error)
                ),
            )
            continue
        topics.add(topic)
    return tuple(sorted(topics))


def inspect_controller_graph(
    graph_api,
    planner_topic,
    bridge_topic,
    required_role_counts,
    expected_control_roles,
    trusted_non_control_roles=None,
):
    """Collect and validate controller/relay graph evidence without ROS imports.

    ``graph_api`` is intentionally structural: an rclpy ``Node`` or a test fake
    may provide the standard graph query methods. Roles are inferred only from
    publisher endpoints. Every other graph node must be explicitly bound to a
    trusted non-control role. In particular, a recorder subscribed to the
    planner topic can never be mistaken for the relay.
    """

    planner_topic = _topics((planner_topic,), "planner_topic")[0]
    bridge_topic = _topics((bridge_topic,), "bridge_topic")[0]
    if planner_topic == bridge_topic:
        raise ValueError("planner_topic and bridge_topic must be distinct")
    normalized_required_counts = _required_role_counts(required_role_counts)
    normalized_expected_roles = _expected_control_roles(
        expected_control_roles
    )
    normalized_trusted_roles = _trusted_non_control_roles(
        trusted_non_control_roles
    )
    required_counts = dict(normalized_required_counts)
    if set(required_counts) != {"controller", "relay"}:
        raise ValueError(
            "required_role_counts must contain controller and relay"
        )
    expected_counts = {
        role: sum(
            1
            for _, expected_role in normalized_expected_roles
            if expected_role == role
        )
        for role in ("controller", "relay")
    }
    if expected_counts != required_counts:
        raise ValueError(
            "expected_control_roles must exactly match required_role_counts"
        )
    expected_roles = dict(normalized_expected_roles)

    errors = []
    identities = {}
    process_roles = {}
    graph_node_names = set()
    initial_graph_nodes = {}

    for fully_qualified_name in sorted(
        set(expected_roles).intersection(normalized_trusted_roles)
    ):
        _append_observation_error(
            errors,
            "expected control node {} cannot be classified as trusted "
            "non-control role {}".format(
                fully_qualified_name,
                normalized_trusted_roles[fully_qualified_name],
            ),
        )

    try:
        raw_graph_nodes = graph_api.get_node_names_and_namespaces()
        graph_nodes = _endpoint_sequence(raw_graph_nodes, "graph node query")
        graph_node_query_complete = True
    except Exception as error:
        _append_observation_error(
            errors,
            "graph node query: {}".format(_exception_message(error)),
        )
        graph_nodes = ()
        graph_node_query_complete = False
    for index, record in enumerate(graph_nodes):
        try:
            if (
                isinstance(record, (str, bytes))
                or not isinstance(record, Sequence)
                or len(record) != 2
            ):
                raise ValueError("record must be a (node_name, namespace) pair")
            fully_qualified_name, query_name, namespace = (
                _normalize_endpoint_identity(
                    {"node_name": record[0], "node_namespace": record[1]}
                )
            )
        except (TypeError, ValueError) as error:
            _append_observation_error(
                errors,
                "graph node query record {}: {}".format(
                    index, _exception_message(error)
                ),
            )
            continue
        if fully_qualified_name in graph_node_names:
            _append_observation_error(
                errors,
                "duplicate fully qualified graph node {}".format(
                    fully_qualified_name
                ),
            )
        graph_node_names.add(fully_qualified_name)
        initial_graph_nodes.setdefault(
            fully_qualified_name, (query_name, namespace)
        )
        previous_identity = identities.get(fully_qualified_name)
        if previous_identity is None:
            identities[fully_qualified_name] = (query_name, namespace)
        elif previous_identity != (query_name, namespace):
            _append_observation_error(
                errors,
                "conflicting graph node identity for {}".format(
                    fully_qualified_name
                ),
            )

    for fully_qualified_name in normalized_trusted_roles:
        if fully_qualified_name not in graph_node_names:
            _append_observation_error(
                errors,
                "trusted non-control graph node {} is absent".format(
                    fully_qualified_name
                ),
            )

    def discover_publishers(topic, role):
        label = "publisher endpoint query for {}".format(topic)
        try:
            raw_endpoints = graph_api.get_publishers_info_by_topic(topic)
            endpoints = _endpoint_sequence(raw_endpoints, label)
        except Exception as error:
            _append_observation_error(
                errors, "{}: {}".format(label, _exception_message(error))
            )
            return

        seen_endpoint_nodes = set()
        for index, endpoint in enumerate(endpoints):
            try:
                identity = _normalize_endpoint_identity(endpoint)
            except (TypeError, ValueError) as error:
                _append_observation_error(
                    errors,
                    "{} record {}: {}".format(
                        label, index, _exception_message(error)
                    ),
                )
                continue
            fully_qualified_name, query_name, namespace = identity
            if fully_qualified_name in seen_endpoint_nodes:
                _append_observation_error(
                    errors,
                    "multiple {} publisher endpoints observed at {}".format(
                        topic, fully_qualified_name
                    ),
                )
            seen_endpoint_nodes.add(fully_qualified_name)
            if topic == "/drive":
                _append_observation_error(
                    errors,
                    "forbidden /drive publisher endpoint observed at {}".format(
                        fully_qualified_name
                    ),
                )
            previous_identity = identities.get(fully_qualified_name)
            if previous_identity is None:
                identities[fully_qualified_name] = (query_name, namespace)
            elif previous_identity != (query_name, namespace):
                _append_observation_error(
                    errors,
                    "conflicting endpoint identity for {}".format(
                        fully_qualified_name
                    ),
                )
            if (
                graph_node_query_complete
                and fully_qualified_name not in graph_node_names
            ):
                _append_observation_error(
                    errors,
                    "publisher endpoint {} is absent from graph node query".format(
                        fully_qualified_name
                    ),
                )
            if role is None:
                continue
            previous_role = process_roles.get(fully_qualified_name)
            if previous_role is None:
                process_roles[fully_qualified_name] = role
            elif previous_role != role:
                _append_observation_error(
                    errors,
                    "{} publishes both role-defining endpoints {} and {}".format(
                        fully_qualified_name, planner_topic, bridge_topic
                    ),
                )

    discover_publishers(planner_topic, "controller")
    discover_publishers(bridge_topic, "relay")
    # A forbidden legacy command owner is evidence even when it publishes
    # neither role-defining endpoint.
    discover_publishers("/drive", None)

    for dormant_topic in sorted(_DORMANT_CANDIDATE_SUBSCRIPTIONS):
        label = "dormant endpoint publisher query for {}".format(
            dormant_topic
        )
        try:
            dormant_publishers = _endpoint_sequence(
                graph_api.get_publishers_info_by_topic(dormant_topic),
                label,
            )
        except Exception as error:
            _append_observation_error(
                errors,
                "{}: {}".format(label, _exception_message(error)),
            )
            continue
        for index, endpoint in enumerate(dormant_publishers):
            try:
                fully_qualified_name, _, _ = _normalize_endpoint_identity(
                    endpoint
                )
            except (TypeError, ValueError) as error:
                _append_observation_error(
                    errors,
                    "{} record {}: {}".format(
                        label, index, _exception_message(error)
                    ),
                )
                continue
            _append_observation_error(
                errors,
                "dormant endpoint {} has publisher {}".format(
                    dormant_topic, fully_qualified_name
                ),
            )

    for fully_qualified_name, expected_role in normalized_expected_roles:
        observed_role = process_roles.get(fully_qualified_name)
        if observed_role != expected_role:
            _append_observation_error(
                errors,
                "expected {} {} is missing its role-defining publisher".format(
                    expected_role, fully_qualified_name
                ),
            )
    for fully_qualified_name, observed_role in sorted(process_roles.items()):
        if expected_roles.get(fully_qualified_name) != observed_role:
            _append_observation_error(
                errors,
                "unexpected {} {} owns a role-defining publisher".format(
                    observed_role, fully_qualified_name
                ),
            )

    for fully_qualified_name in sorted(identities):
        control_role = process_roles.get(fully_qualified_name)
        trusted_role = normalized_trusted_roles.get(fully_qualified_name)
        expected_role = expected_roles.get(fully_qualified_name)
        if control_role is not None:
            if trusted_role is not None:
                _append_observation_error(
                    errors,
                    "command publisher {} cannot be classified as trusted "
                    "non-control role {}".format(
                        fully_qualified_name, trusted_role
                    ),
                )
            continue
        if expected_role is not None:
            continue
        if trusted_role is not None:
            process_roles[fully_qualified_name] = trusted_role
            continue
        _append_observation_error(
            errors,
            "untrusted graph node {} has no explicit role".format(
                fully_qualified_name
            ),
        )

    node_infos = {}
    for fully_qualified_name in sorted(identities):
        node_name, namespace = identities[fully_qualified_name]
        subscriptions_label = "subscription query for {}".format(
            fully_qualified_name
        )
        publishers_label = "publisher query for {}".format(fully_qualified_name)
        try:
            raw_subscriptions = graph_api.get_subscriber_names_and_types_by_node(
                node_name, namespace
            )
        except Exception as error:
            _append_observation_error(
                errors,
                "{}: {}".format(
                    subscriptions_label, _exception_message(error)
                ),
            )
            subscriptions = ()
        else:
            subscriptions = _topic_names_from_node_query(
                raw_subscriptions, subscriptions_label, errors
            )
        try:
            raw_publishers = graph_api.get_publisher_names_and_types_by_node(
                node_name, namespace
            )
        except Exception as error:
            _append_observation_error(
                errors,
                "{}: {}".format(publishers_label, _exception_message(error)),
            )
            publishers = ()
        else:
            publishers = _topic_names_from_node_query(
                raw_publishers, publishers_label, errors
            )
        node_infos[fully_qualified_name] = {
            "subscriptions": subscriptions,
            "publishers": publishers,
        }

    final_graph_nodes = {}
    try:
        raw_final_graph_nodes = graph_api.get_node_names_and_namespaces()
        final_graph_records = _endpoint_sequence(
            raw_final_graph_nodes, "final graph node query"
        )
    except Exception as error:
        _append_observation_error(
            errors,
            "final graph node query: {}".format(_exception_message(error)),
        )
        final_graph_records = ()
    for index, record in enumerate(final_graph_records):
        try:
            if (
                isinstance(record, (str, bytes))
                or not isinstance(record, Sequence)
                or len(record) != 2
            ):
                raise ValueError("record must be a (node_name, namespace) pair")
            fully_qualified_name, query_name, namespace = (
                _normalize_endpoint_identity(
                    {"node_name": record[0], "node_namespace": record[1]}
                )
            )
        except (TypeError, ValueError) as error:
            _append_observation_error(
                errors,
                "final graph node query record {}: {}".format(
                    index, _exception_message(error)
                ),
            )
            continue
        if fully_qualified_name in final_graph_nodes:
            _append_observation_error(
                errors,
                "duplicate fully qualified final graph node {}".format(
                    fully_qualified_name
                ),
            )
            continue
        final_graph_nodes[fully_qualified_name] = (query_name, namespace)
    if final_graph_nodes != initial_graph_nodes:
        added = sorted(set(final_graph_nodes) - set(initial_graph_nodes))
        removed = sorted(set(initial_graph_nodes) - set(final_graph_nodes))
        changed = sorted(
            name
            for name in set(initial_graph_nodes).intersection(final_graph_nodes)
            if initial_graph_nodes[name] != final_graph_nodes[name]
        )
        _append_observation_error(
            errors,
            "graph node set changed during observation: added={}, "
            "removed={}, changed={}".format(added, removed, changed),
        )

    return validate_controller_graph(
        process_roles,
        node_infos,
        required_role_counts=dict(normalized_required_counts),
        expected_control_roles=dict(normalized_expected_roles),
        trusted_non_control_roles=normalized_trusted_roles,
        observation_errors=tuple(errors),
    )


__all__ = [
    "GraphEdge",
    "GraphVerdict",
    "InspectedNode",
    "inspect_controller_graph",
    "validate_controller_graph",
]
