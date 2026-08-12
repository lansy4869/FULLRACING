from dataclasses import FrozenInstanceError
import json

import pytest

from vda_rhp_benchmark.graph_guard import (
    GraphVerdict,
    inspect_controller_graph,
    validate_controller_graph,
)


def safe_graph():
    return validate_controller_graph(
        {
            "/planner": "controller",
            "/safety": "controller",
            "/relay": "relay",
            "/monitor": "evaluator",
        },
        {
            "/planner": {
                "subscriptions": [
                    "/scan",
                    "/odom",
                    "/parameter_events",
                ],
                "publishers": [
                    "/drive_vda_shadow",
                    "/parameter_events",
                    "/rosout",
                ],
            },
            "/safety": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/vda_rhp/safety/status"],
            },
            "/relay": {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": ["/drive_sim", "/parameter_events", "/rosout"],
            },
            "/monitor": {
                "subscriptions": [
                    "/vda_benchmark/ground_truth/odom",
                    "/f1tenth_gym/experiment_status",
                ],
                "publishers": [],
            },
        },
        required_role_counts={"controller": 2, "relay": 1},
        expected_control_roles={
            "/planner": "controller",
            "/safety": "controller",
            "/relay": "relay",
        },
        trusted_non_control_roles={"/monitor": "evaluator"},
    )


def test_graph_guard_inspects_every_controller_and_relay_edge():
    verdict = safe_graph()

    assert verdict.accepted
    assert verdict.violations == ()
    assert {node.node_name for node in verdict.inspected_nodes} == {
        "/planner",
        "/safety",
        "/relay",
        "/monitor",
    }
    assert ("/monitor", "evaluator") in {
        (node.node_name, node.role) for node in verdict.inspected_nodes
    }
    assert {
        (edge.node_name, edge.role, edge.direction, edge.topic)
        for edge in verdict.inspected_edges
    } >= {
        ("/planner", "controller", "subscription", "/scan"),
        ("/safety", "controller", "subscription", "/odom"),
        ("/relay", "relay", "subscription", "/drive_vda_shadow"),
        ("/relay", "relay", "publisher", "/drive_sim"),
        (
            "/monitor",
            "evaluator",
            "subscription",
            "/vda_benchmark/ground_truth/odom",
        ),
    }

    payload = verdict.to_dict()
    assert json.loads(json.dumps(payload))["accepted"] is True
    assert payload["expected_control_roles"] == {
        "/planner": "controller",
        "/relay": "relay",
        "/safety": "controller",
    }
    assert payload["trusted_non_control_roles"] == {
        "/monitor": "evaluator"
    }
    assert GraphVerdict.from_dict(payload) == verdict
    with pytest.raises(FrozenInstanceError):
        verdict.accepted = False


def test_exact_rhp_controller_and_private_relay_graph_is_accepted():
    verdict = validate_controller_graph(
        {
            "/vda_rhp_controller": "controller",
            "/vda_rhp_private_drive_relay": "relay",
        },
        {
            "/vda_rhp_controller": {
                "subscriptions": ["/scan", "/odom", "/parameter_events"],
                "publishers": [
                    "/drive_vda_shadow",
                    "/vda_rhp/planner_debug",
                    "/vda_rhp/planner_profiling",
                    "/vda_rhp/committed_trajectory",
                    "/parameter_events",
                    "/rosout",
                ],
            },
            "/vda_rhp_private_drive_relay": {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": ["/drive_sim", "/parameter_events", "/rosout"],
            },
        },
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles={
            "/vda_rhp_controller": "controller",
            "/vda_rhp_private_drive_relay": "relay",
        },
    )

    assert verdict.accepted
    assert verdict.violations == ()


def test_highspeed_candidate_dormant_inputs_and_debug_outputs_are_accepted():
    verdict = validate_controller_graph(
        {
            "/wall_following2": "controller",
            "/vda_rhp_private_drive_relay": "relay",
        },
        {
            "/wall_following2": {
                "subscriptions": [
                    "/scan",
                    "/odom",
                    "/mapless_rh/disabled/map",
                    "/mapless_rh/disabled/global_raceline_state",
                    "/mapless_rh/disabled/global_speed_state",
                    "/parameter_events",
                ],
                "publishers": [
                    "/drive_vda_shadow",
                    "/battle_fast2/candidate_debug",
                    "/battle_fast2/raceline_tracking_debug",
                    "/vda_rhp/mapless_rh_highspeed/arrow",
                    "/parameter_events",
                    "/rosout",
                ],
            },
            "/vda_rhp_private_drive_relay": {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": [
                    "/drive_sim",
                    "/parameter_events",
                    "/rosout",
                ],
            },
        },
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles={
            "/wall_following2": "controller",
            "/vda_rhp_private_drive_relay": "relay",
        },
    )

    assert verdict.accepted
    assert verdict.violations == ()


@pytest.mark.parametrize(
    "controller_publishers",
    [[], ["/drive_vda_shadow"]],
)
def test_shadow_command_has_exactly_one_global_controller_owner(
    controller_publishers,
):
    verdict = validate_controller_graph(
        {"planner": "controller", "monitor": "evaluator"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": controller_publishers,
            },
            "monitor": {
                "subscriptions": [],
                "publishers": ["/drive_vda_shadow"],
            },
        },
    )

    assert not verdict.accepted
    assert any(
        "/drive_vda_shadow" in violation
        and ("controller" in violation or "exactly one" in violation)
        for violation in verdict.violations
    )


def test_evaluator_outputs_cannot_feed_a_controller_input():
    verdict = validate_controller_graph(
        {"planner": "controller", "monitor": "evaluator"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom", "/vda_rhp/evaluator/score"],
                "publishers": ["/drive_vda_shadow"],
            },
            "monitor": {
                "subscriptions": ["/vda_benchmark/ground_truth/odom"],
                "publishers": ["/vda_rhp/evaluator/score"],
            },
        },
    )

    assert not verdict.accepted
    assert any(
        "evaluator" in violation
        and "controller" in violation
        and "/vda_rhp/evaluator/score" in violation
        for violation in verdict.violations
    )


def test_undeclared_supplied_node_cannot_hide_a_shadow_publisher():
    verdict = validate_controller_graph(
        {"/planner": "controller"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            },
            "rogue": {
                "subscriptions": [],
                "publishers": ["/drive_vda_shadow"],
            },
        },
    )

    assert not verdict.accepted
    assert any(
        edge.node_name == "rogue"
        and edge.direction == "publisher"
        and edge.topic == "/drive_vda_shadow"
        for edge in verdict.inspected_edges
    )
    assert any("role" in violation and "rogue" in violation for violation in verdict.violations)


@pytest.mark.parametrize(
    "topic",
    [
        "/map",
        "/tf",
        "/tf_static",
        "/clock",
        "/drive",
        "/vda_benchmark/ground_truth/odom",
        "/track/centerline",
        "/track/raceline",
        "/f1tenth_gym/experiment_status",
        "/simulator/state",
        "/unknown",
    ],
)
def test_graph_guard_rejects_forbidden_and_unknown_controller_topics(topic):
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom", topic],
                "publishers": ["/drive_vda_shadow"],
            }
        },
    )

    assert not verdict.accepted
    assert any(topic in violation for violation in verdict.violations)


@pytest.mark.parametrize(
    "topic",
    [
        "/vda_rhp/planner_debug",
        "/vda_rhp/planner_profiling",
        "/vda_rhp/committed_trajectory",
        "/vda_rhp/temporal_corridor",
    ],
)
def test_controller_rejects_output_only_evidence_topics(topic):
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom", topic],
                "publishers": ["/drive_vda_shadow"],
            }
        },
    )

    assert not verdict.accepted
    assert any(topic in violation for violation in verdict.violations)


def test_controller_rejects_unknown_method_private_subscription():
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": [
                    "/scan",
                    "/odom",
                    "/vda_rhp/planner/private_state",
                ],
                "publishers": ["/drive_vda_shadow"],
            }
        },
    )

    assert not verdict.accepted
    assert any(
        "/vda_rhp/planner/private_state" in violation
        for violation in verdict.violations
    )


@pytest.mark.parametrize(
    "topic",
    [
        "/drive",
        "/drive_sim",
        "/vda_benchmark/ground_truth/odom",
        "/vda_rhp/ground_truth/debug",
        "/global/debug",
        "/unknown",
    ],
)
def test_controller_publishers_cannot_bypass_the_private_relay(topic):
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": [topic],
            }
        },
    )

    assert not verdict.accepted
    assert any(topic in violation for violation in verdict.violations)


@pytest.mark.parametrize(
    "topic",
    [
        "/drive_vda_shadow",
        "/vda_rhp/planner/debug",
        "/mapless_rh/continuous_state",
    ],
)
def test_controller_publishers_stay_on_private_method_topics(topic):
    publishers = ["/drive_vda_shadow"]
    if topic != "/drive_vda_shadow":
        publishers.append(topic)
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": publishers,
            }
        },
    )

    assert verdict.accepted


@pytest.mark.parametrize(
    "publishers",
    [
        {"planner": ["/vda_rhp/planner/debug"], "safety": []},
        {
            "planner": ["/drive_vda_shadow"],
            "safety": ["/drive_vda_shadow"],
        },
    ],
)
def test_exactly_one_controller_may_publish_the_shadow_command(publishers):
    verdict = validate_controller_graph(
        {"planner": "controller", "safety": "controller"},
        {
            name: {
                "subscriptions": ["/scan", "/odom"],
                "publishers": topics,
            }
            for name, topics in publishers.items()
        },
    )

    assert not verdict.accepted
    assert any(
        "exactly one" in violation and "/drive_vda_shadow" in violation
        for violation in verdict.violations
    )


@pytest.mark.parametrize(
    "node_infos",
    [
        {},
        {"planner": {"subscriptions": ["/scan"], "publishers": []}},
        {"relay": {"subscriptions": ["/drive_vda_shadow"], "publishers": []}},
    ],
)
def test_graph_guard_fails_closed_on_missing_owned_node_evidence(node_infos):
    verdict = validate_controller_graph(
        {"planner": "controller", "relay": "relay"}, node_infos
    )

    assert not verdict.accepted
    assert verdict.violations


@pytest.mark.parametrize(
    "subscriptions,publishers",
    [
        (["/scan"], ["/drive_sim"]),
        (["/drive_vda_shadow", "/parameter_events"], ["/drive_sim"]),
        (["/drive_vda_shadow"], []),
        (["/drive_vda_shadow"], ["/drive_sim", "/debug"]),
        (["/drive_vda_shadow"], ["/drive"]),
    ],
)
def test_relay_edges_must_match_the_private_command_contract(
    subscriptions, publishers
):
    verdict = validate_controller_graph(
        {"relay": "relay"},
        {
            "relay": {
                "subscriptions": subscriptions,
                "publishers": publishers,
            }
        },
    )

    assert not verdict.accepted
    assert any("relay" in violation for violation in verdict.violations)


def test_ros_internal_publishers_are_preserved_but_not_treated_as_data_edges():
    verdict = validate_controller_graph(
        {"/planner": "controller", "/relay": "relay"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom", "/parameter_events"],
                "publishers": [
                    "/drive_vda_shadow",
                    "/parameter_events",
                    "/rosout",
                ],
            },
            "/relay": {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": ["/drive_sim", "/parameter_events", "/rosout"],
            },
        },
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles={
            "/planner": "controller",
            "/relay": "relay",
        },
    )

    assert verdict.accepted
    assert verdict.required_role_counts == (("controller", 1), ("relay", 1))
    assert {
        (edge.node_name, edge.direction, edge.topic)
        for edge in verdict.inspected_edges
    } >= {
        ("/planner", "publisher", "/rosout"),
        ("/relay", "publisher", "/parameter_events"),
    }


@pytest.mark.parametrize(
    "roles,required_role_counts,missing_role",
    [
        ({"relay": "relay"}, {"controller": 1, "relay": 1}, "controller"),
        (
            {"planner": "controller", "safety": "controller", "relay": "relay"},
            {"controller": 1, "relay": 1},
            "controller",
        ),
        ({"planner": "controller"}, {"controller": 1, "relay": 1}, "relay"),
        (
            {"planner": "controller", "relay": "relay", "relay2": "relay"},
            {"controller": 1, "relay": 1},
            "relay",
        ),
    ],
)
def test_required_role_counts_fail_closed_on_missing_or_extra_owned_nodes(
    roles, required_role_counts, missing_role
):
    node_infos = {}
    for name, role in roles.items():
        if role == "controller":
            node_infos[name] = {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            }
        else:
            node_infos[name] = {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": ["/drive_sim"],
            }

    verdict = validate_controller_graph(
        roles,
        node_infos,
        required_role_counts=required_role_counts,
    )

    assert not verdict.accepted
    assert any(missing_role in item and "observed" in item for item in verdict.violations)


def test_observation_errors_are_serialized_and_fail_closed():
    verdict = validate_controller_graph(
        {"planner": "controller"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            }
        },
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles={"/planner": "controller"},
        observation_errors=("publisher query failed",),
    )

    assert not verdict.accepted
    assert verdict.observation_errors == ("publisher query failed",)
    payload = json.loads(json.dumps(verdict.to_dict()))
    assert payload["required_role_counts"] == {"controller": 1, "relay": 0}
    assert payload["expected_control_roles"] == {"/planner": "controller"}
    assert payload["observation_errors"] == ["publisher query failed"]
    assert GraphVerdict.from_dict(payload) == verdict


@pytest.mark.parametrize("forged_field", ["accepted", "violations", "edges"])
def test_graph_verdict_deserialization_revalidates_serialized_claims(forged_field):
    payload = safe_graph().to_dict()
    if forged_field == "accepted":
        payload["accepted"] = False
    elif forged_field == "violations":
        payload["violations"] = ["forged"]
    else:
        payload["inspected_edges"] = payload["inspected_edges"][:-1]

    with pytest.raises(ValueError, match="does not match"):
        GraphVerdict.from_dict(payload)


def test_graph_verdict_deserialization_rejects_forged_expected_identity():
    payload = safe_graph().to_dict()
    payload["expected_control_roles"]["/rogue"] = payload[
        "expected_control_roles"
    ].pop("/planner")

    with pytest.raises(ValueError, match="does not match"):
        GraphVerdict.from_dict(payload)


def test_graph_verdict_rejects_relabelled_trusted_non_control_identity():
    payload = safe_graph().to_dict()
    for node in payload["inspected_nodes"]:
        if node["node_name"] == "/monitor":
            node["node_name"] = "/evil"
            node["role"] = "infrastructure"
    for edge in payload["inspected_edges"]:
        if edge["node_name"] == "/monitor":
            edge["node_name"] = "/evil"
            edge["role"] = "infrastructure"

    with pytest.raises(ValueError, match="does not match"):
        GraphVerdict.from_dict(payload)


def test_graph_verdict_rejects_deleted_trusted_non_control_contract():
    payload = safe_graph().to_dict()
    payload["trusted_non_control_roles"] = {}

    with pytest.raises(ValueError, match="does not match"):
        GraphVerdict.from_dict(payload)


def test_graph_verdict_deserialization_rejects_deleted_expected_contract():
    legacy_verdict = validate_controller_graph(
        {"/planner": "controller"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            }
        },
    )
    assert legacy_verdict.accepted
    payload = legacy_verdict.to_dict()
    payload["required_role_counts"] = {"controller": 1, "relay": 0}
    payload["expected_control_roles"] = {}

    with pytest.raises(ValueError, match="does not match"):
        GraphVerdict.from_dict(payload)


def test_nonempty_required_counts_reject_an_empty_expected_contract():
    verdict = validate_controller_graph(
        {"/planner": "controller"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            }
        },
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles={},
    )

    assert not verdict.accepted
    assert any(
        "expected_control_roles" in violation
        for violation in verdict.violations
    )


@pytest.mark.parametrize(
    "required_role_counts",
    [{}, {"controller": 2}, {"relay": 1}],
)
def test_graph_verdict_deserialization_requires_complete_role_count_policy(
    required_role_counts,
):
    payload = safe_graph().to_dict()
    payload["required_role_counts"] = required_role_counts

    with pytest.raises(ValueError, match="controller.*relay"):
        GraphVerdict.from_dict(payload)


def test_drive_publication_is_rejected_globally_not_only_for_controllers():
    verdict = validate_controller_graph(
        {"planner": "controller", "monitor": "evaluator"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            },
            "monitor": {"subscriptions": [], "publishers": ["/drive"]},
        },
    )

    assert not verdict.accepted
    assert any("/drive" in item for item in verdict.violations)


class FakeEndpoint:
    def __init__(self, node_name, node_namespace):
        self.node_name = node_name
        self.node_namespace = node_namespace


EXPECTED_CONTROL_ROLES = {
    "/race/planner": "controller",
    "/private_drive_relay": "relay",
}


class FakeGraphApi:
    def __init__(self, endpoints, node_edges, failures=None, graph_nodes=None):
        self.endpoints = endpoints
        self.node_edges = node_edges
        self.failures = failures or {}
        self.graph_nodes = graph_nodes
        self.calls = []

    def get_node_names_and_namespaces(self):
        self.calls.append(("graph_nodes",))
        failure = self.failures.get(("graph_nodes",))
        if failure is not None:
            raise failure
        if self.graph_nodes is not None:
            return self.graph_nodes
        return list(self.node_edges)

    def get_publishers_info_by_topic(self, topic):
        self.calls.append(("topic_publishers", topic))
        failure = self.failures.get(("topic_publishers", topic))
        if failure is not None:
            raise failure
        return self.endpoints.get(topic, ())

    def get_subscriber_names_and_types_by_node(self, node_name, node_namespace):
        self.calls.append(("node_subscriptions", node_name, node_namespace))
        failure = self.failures.get(
            ("node_subscriptions", node_name, node_namespace)
        )
        if failure is not None:
            raise failure
        return self.node_edges[(node_name, node_namespace)]["subscriptions"]

    def get_publisher_names_and_types_by_node(self, node_name, node_namespace):
        self.calls.append(("node_publishers", node_name, node_namespace))
        failure = self.failures.get(("node_publishers", node_name, node_namespace))
        if failure is not None:
            raise failure
        return self.node_edges[(node_name, node_namespace)]["publishers"]

    def get_subscriptions_info_by_topic(self, topic):
        raise AssertionError("subscriber endpoints must not discover relay roles")


def collector_graph_api():
    return FakeGraphApi(
        endpoints={
            "/drive_vda_shadow": [FakeEndpoint("planner", "/race")],
            "/drive_sim": [FakeEndpoint("private_drive_relay", "/")],
        },
        node_edges={
            ("planner", "/race"): {
                "subscriptions": [
                    ("/scan", ["sensor_msgs/msg/LaserScan"]),
                    ("/odom", ["nav_msgs/msg/Odometry"]),
                ],
                "publishers": [
                    (
                        "/drive_vda_shadow",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    ),
                    ("/rosout", ["rcl_interfaces/msg/Log"]),
                ],
            },
            ("private_drive_relay", "/"): {
                "subscriptions": [
                    (
                        "/drive_vda_shadow",
                        ["ackermann_msgs/msg/AckermannDriveStamped"],
                    )
                ],
                "publishers": [
                    ("/drive_sim", ["ackermann_msgs/msg/AckermannDriveStamped"]),
                    ("/parameter_events", ["rcl_interfaces/msg/ParameterEvent"]),
                ],
            },
        },
    )


def test_ros_free_collector_discovers_roles_by_publishers_and_normalizes_fqns():
    graph_api = collector_graph_api()

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert verdict.accepted
    assert {node.node_name: node.role for node in verdict.inspected_nodes} == {
        "/private_drive_relay": "relay",
        "/race/planner": "controller",
    }
    assert not any(call[0] == "topic_subscriptions" for call in graph_api.calls)


def test_ros_free_collector_rejects_a_publisher_on_dormant_candidate_input():
    graph_api = collector_graph_api()
    graph_api.endpoints["/mapless_rh/disabled/map"] = [
        FakeEndpoint("map_source", "/")
    ]

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert any(
        "dormant endpoint /mapless_rh/disabled/map has publisher /map_source"
        in violation
        for violation in verdict.violations
    )


def test_ros_free_collector_accepts_tuple_expected_control_bindings():
    verdict = inspect_controller_graph(
        collector_graph_api(),
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=tuple(EXPECTED_CONTROL_ROLES.items()),
    )

    assert verdict.accepted
    assert verdict.expected_control_roles == (
        ("/private_drive_relay", "relay"),
        ("/race/planner", "controller"),
    )


def test_expected_control_bindings_must_match_required_role_counts():
    with pytest.raises(ValueError, match="exactly match"):
        inspect_controller_graph(
            collector_graph_api(),
            planner_topic="/drive_vda_shadow",
            bridge_topic="/drive_sim",
            required_role_counts={"controller": 1, "relay": 1},
            expected_control_roles={"/race/planner": "controller"},
        )


def test_ros_free_collector_rejects_unaccounted_auxiliary_graph_node():
    graph_api = collector_graph_api()
    graph_api.node_edges[("rogue_controller", "/")] = {
        "subscriptions": [("/map", ["nav_msgs/msg/OccupancyGrid"])],
        "publishers": [("/vda_rhp/helper", ["std_msgs/msg/String"])],
    }

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    rogue = next(
        node
        for node in verdict.inspected_nodes
        if node.node_name == "/rogue_controller"
    )
    assert rogue.role == "unassigned"
    assert rogue.subscriptions == ("/map",)
    assert rogue.publishers == ("/vda_rhp/helper",)
    assert any(
        "untrusted" in error and "/rogue_controller" in error
        for error in verdict.observation_errors
    )


def test_ros_free_collector_rejects_graph_node_set_change_during_snapshot():
    graph_api = collector_graph_api()
    initial_nodes = list(graph_api.node_edges)
    rogue = ("rogue_controller", "/")
    graph_api.node_edges[rogue] = {
        "subscriptions": [("/map", ["nav_msgs/msg/OccupancyGrid"])],
        "publishers": [("/vda_rhp/helper", ["std_msgs/msg/String"])],
    }
    graph_node_queries = {"count": 0}

    def changing_graph_nodes():
        graph_node_queries["count"] += 1
        if graph_node_queries["count"] == 1:
            return initial_nodes
        return initial_nodes + [rogue]

    graph_api.get_node_names_and_namespaces = changing_graph_nodes

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert graph_node_queries["count"] == 2
    assert any(
        "graph node set changed" in error
        and "/rogue_controller" in error
        for error in verdict.observation_errors
    )


def test_ros_free_collector_inspects_explicitly_trusted_non_control_node():
    graph_api = collector_graph_api()
    graph_api.node_edges[("monitor", "/benchmark")] = {
        "subscriptions": [
            ("/map", ["nav_msgs/msg/OccupancyGrid"]),
            ("/drive_vda_shadow", ["ackermann_msgs/msg/AckermannDriveStamped"]),
        ],
        "publishers": [("/rosout", ["rcl_interfaces/msg/Log"])],
    }

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
        trusted_non_control_roles={"/benchmark/monitor": "evaluator"},
    )

    assert verdict.accepted
    monitor = next(
        node
        for node in verdict.inspected_nodes
        if node.node_name == "/benchmark/monitor"
    )
    assert monitor.role == "evaluator"
    assert monitor.subscriptions == ("/drive_vda_shadow", "/map")


def test_ros_free_collector_rejects_missing_trusted_non_control_identity():
    verdict = inspect_controller_graph(
        collector_graph_api(),
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
        trusted_non_control_roles={"/expected_recorder": "infrastructure"},
    )

    assert not verdict.accepted
    assert all(
        node.node_name != "/expected_recorder"
        for node in verdict.inspected_nodes
    )
    assert any(
        "absent" in error and "/expected_recorder" in error
        for error in verdict.observation_errors
    )


def test_command_publisher_cannot_be_allowlisted_as_a_non_control_node():
    graph_api = collector_graph_api()

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
        trusted_non_control_roles={"/race/planner": "infrastructure"},
    )

    assert not verdict.accepted
    planner = next(
        node
        for node in verdict.inspected_nodes
        if node.node_name == "/race/planner"
    )
    assert planner.role == "controller"
    assert any(
        "cannot be classified" in error and "/race/planner" in error
        for error in verdict.observation_errors
    )


def test_rogue_planner_topic_publisher_cannot_replace_expected_controller():
    graph_api = collector_graph_api()
    graph_api.node_edges.pop(("planner", "/race"))
    graph_api.endpoints["/drive_vda_shadow"] = [
        FakeEndpoint("rogue_controller", "/")
    ]
    graph_api.node_edges[("rogue_controller", "/")] = {
        "subscriptions": [
            ("/scan", ["sensor_msgs/msg/LaserScan"]),
            ("/odom", ["nav_msgs/msg/Odometry"]),
        ],
        "publishers": [
            (
                "/drive_vda_shadow",
                ["ackermann_msgs/msg/AckermannDriveStamped"],
            )
        ],
    }
    trusted_roles = {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_experiment_status_monitor": "evaluator",
        "/rosbag2_recorder": "infrastructure",
    }
    for node_fqn in trusted_roles:
        namespace, node_name = node_fqn.rsplit("/", 1)
        graph_api.node_edges[(node_name, namespace or "/")] = {
            "subscriptions": [],
            "publishers": [("/rosout", ["rcl_interfaces/msg/Log"])],
        }

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
        trusted_non_control_roles=trusted_roles,
    )

    assert not verdict.accepted
    assert any(
        "expected controller" in error and "/race/planner" in error
        for error in verdict.observation_errors
    )
    assert any(
        "unexpected controller" in error and "/rogue_controller" in error
        for error in verdict.observation_errors
    )


def test_rogue_bridge_topic_publisher_cannot_replace_expected_relay():
    graph_api = collector_graph_api()
    graph_api.node_edges.pop(("private_drive_relay", "/"))
    graph_api.endpoints["/drive_sim"] = [FakeEndpoint("rogue_relay", "/")]
    graph_api.node_edges[("rogue_relay", "/")] = {
        "subscriptions": [
            (
                "/drive_vda_shadow",
                ["ackermann_msgs/msg/AckermannDriveStamped"],
            )
        ],
        "publishers": [
            ("/drive_sim", ["ackermann_msgs/msg/AckermannDriveStamped"])
        ],
    }

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert any(
        "expected relay" in error and "/private_drive_relay" in error
        for error in verdict.observation_errors
    )
    assert any(
        "unexpected relay" in error and "/rogue_relay" in error
        for error in verdict.observation_errors
    )


@pytest.mark.parametrize("role", ["controller", "relay", "unknown"])
def test_trusted_non_control_allowlist_rejects_control_or_unknown_roles(role):
    with pytest.raises(ValueError, match="trusted_non_control_roles.*invalid role"):
        inspect_controller_graph(
            collector_graph_api(),
            planner_topic="/drive_vda_shadow",
            bridge_topic="/drive_sim",
            required_role_counts={"controller": 1, "relay": 1},
            expected_control_roles=EXPECTED_CONTROL_ROLES,
            trusted_non_control_roles={"/helper": role},
        )


def test_ros_free_collector_does_not_classify_shadow_subscriber_as_relay():
    graph_api = collector_graph_api()
    graph_api.endpoints["/drive_sim"] = []
    graph_api.node_edges[("rosbag2_recorder", "/")] = {
        "subscriptions": [("/drive_vda_shadow", ["ackermann_msgs/msg/AckermannDriveStamped"])],
        "publishers": [],
    }

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    recorder = next(
        node
        for node in verdict.inspected_nodes
        if node.node_name == "/rosbag2_recorder"
    )
    assert recorder.role == "unassigned"
    assert any(
        "/rosbag2_recorder" in error for error in verdict.observation_errors
    )
    assert any("relay" in item and "observed 0" in item for item in verdict.violations)


def test_ros_free_collector_turns_graph_api_exceptions_into_evidence():
    graph_api = collector_graph_api()
    graph_api.failures[("node_subscriptions", "planner", "/race")] = RuntimeError(
        "graph changed"
    )

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert verdict.observation_errors
    assert any("graph changed" in item for item in verdict.observation_errors)


def test_ros_free_collector_rejects_drive_endpoint_even_if_node_query_changes():
    graph_api = collector_graph_api()
    graph_api.endpoints["/drive"] = [FakeEndpoint("planner", "/race")]

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert any("/drive" in item for item in verdict.observation_errors)


def test_ros_free_collector_rejects_duplicate_fully_qualified_node_names():
    graph_api = collector_graph_api()
    graph_api.graph_nodes = [
        ("planner", "/race"),
        ("planner", "/race"),
        ("private_drive_relay", "/"),
    ]

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert any(
        "duplicate" in item and "/race/planner" in item
        for item in verdict.observation_errors
    )


def test_ros_free_collector_rejects_duplicate_command_publisher_endpoints():
    graph_api = collector_graph_api()
    graph_api.endpoints["/drive_vda_shadow"] = [
        FakeEndpoint("planner", "/race"),
        FakeEndpoint("planner", "/race"),
    ]

    verdict = inspect_controller_graph(
        graph_api,
        planner_topic="/drive_vda_shadow",
        bridge_topic="/drive_sim",
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles=EXPECTED_CONTROL_ROLES,
    )

    assert not verdict.accepted
    assert any(
        "multiple" in item and "/drive_vda_shadow" in item
        for item in verdict.observation_errors
    )


def test_graph_guard_rejects_malformed_or_unknown_owned_role_evidence():
    with pytest.raises((TypeError, ValueError)):
        validate_controller_graph(
            {"planner": "controller"},
            {"planner": {"subscriptions": "/scan", "publishers": []}},
        )

    verdict = validate_controller_graph(
        {"planner": "controller", "mystery": "unknown"},
        {
            "planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            },
            "mystery": {"subscriptions": ["/map"], "publishers": []},
        },
    )
    assert not verdict.accepted
    assert any("unknown process role" in item for item in verdict.violations)
