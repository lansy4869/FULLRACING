import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from vda_rhp_benchmark.bag_reader import (
    BagEvidence,
    BagMessage,
    BagTopicEvidence,
)
from vda_rhp_benchmark.graph_guard import (
    GraphEdge,
    GraphVerdict,
    InspectedNode,
    validate_controller_graph,
)
from vda_rhp_benchmark.map_clearance import (
    MapClearanceEvaluator,
    Pose2D,
    scan_footprint_clearance,
)
from vda_rhp_benchmark.metrics import (
    ClearanceGeometry,
    ClearanceMeasurement,
    compute_case_metrics,
)
from vda_rhp_benchmark.verdict import (
    CaseEvidence,
    GateSet,
    GraphIdentityContract,
    evaluate_case,
    write_case_outputs,
)
from vda_rhp_core.vehicle_contract import VehicleContract, make_vehicle_contract


REQUIRED_TOPICS = {
    "/scan": "sensor_msgs/msg/LaserScan",
    "/odom": "nav_msgs/msg/Odometry",
    "/drive_vda_shadow": "ackermann_msgs/msg/AckermannDriveStamped",
    "/f1tenth_gym/experiment_status": "vda_rhp_msgs/msg/ExperimentStatus",
    "/vda_benchmark/ground_truth/odom": "nav_msgs/msg/Odometry",
}


@pytest.fixture(autouse=True)
def fake_ros_deserializer(monkeypatch):
    rclpy = ModuleType("rclpy")
    rclpy.__path__ = []
    serialization = ModuleType("rclpy.serialization")
    rosidl = ModuleType("rosidl_runtime_py")
    rosidl.__path__ = []
    utilities = ModuleType("rosidl_runtime_py.utilities")
    message_types = {}

    def get_message(type_name):
        message_types.setdefault(
            type_name,
            type("FakeRosMessage", (), {"_type_name": type_name}),
        )
        return message_types[type_name]

    def deserialize_message(payload, message_type):
        payload = bytes(payload)
        if payload == b"MALFORMED":
            raise ValueError("malformed CDR")
        if payload == b"WRONG_OBJECT":
            return object()
        message = message_type()
        message.payload = payload
        return message

    utilities.get_message = get_message
    serialization.deserialize_message = deserialize_message
    rclpy.serialization = serialization
    rosidl.utilities = utilities
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.serialization", serialization)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py", rosidl)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py.utilities", utilities)


def canonical_vehicle_contract():
    return make_vehicle_contract(
        length_m=0.50,
        width_m=0.29,
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        lidar_dist_m=0.12,
    )


CANONICAL_CLEARANCE_GEOMETRY = ClearanceGeometry(
    vehicle_length_m=0.50,
    vehicle_width_m=0.29,
    laser_x_offset_m=0.12,
)


def clearance_measurements(values, geometry=CANONICAL_CLEARANCE_GEOMETRY):
    return [ClearanceMeasurement(value, geometry) for value in values]


def valid_bag():
    topics = tuple(
        BagTopicEvidence(
            name=name,
            type_name=type_name,
            serialization_format="cdr",
            metadata_count=1,
            sql_count=1,
            first_timestamp_ns=100 + index * 100,
            last_timestamp_ns=100 + index * 100,
        )
        for index, (name, type_name) in enumerate(REQUIRED_TOPICS.items())
    )
    messages = tuple(
        BagMessage(
            topic_name=topic.name,
            type_name=topic.type_name,
            timestamp_ns=topic.first_timestamp_ns,
            serialized_data=b"cdr",
            storage_file="bag_0.db3",
        )
        for topic in topics
    )
    return BagEvidence(
        path=Path("/tmp/bag"),
        storage_id="sqlite3",
        storage_files=("bag_0.db3",),
        required_topics=tuple(REQUIRED_TOPICS.items()),
        topics=topics,
        messages=messages,
        message_count=5,
        start_time_ns=100,
        end_time_ns=500,
        duration_ns=400,
        valid=True,
        violations=(),
    )


def valid_graph():
    return validate_controller_graph(
        {"/planner": "controller", "/relay": "relay"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            },
            "/relay": {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": ["/drive_sim"],
            },
        },
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles={
            "/planner": "controller",
            "/relay": "relay",
        },
    )


def metric_samples(**changes):
    samples = {
        "sim_time_s": [0.0, 1.0],
        "wall_elapsed_s": [0.0, 1.0],
        "collision_count": [0, 0],
        "reset_count": [0, 0],
        "command_finite": [True, True],
        "command_speed_mps": [1.0, 1.0],
        "command_steering_rad": [0.1, 0.1],
        "candidate_total": [1, 1],
        "candidate_feasible": [1, 1],
        "committed_valid": [True, True],
        "fallback": [False, False],
        "emergency_brake": [False, False],
        "independent_map_clearance_m": clearance_measurements([0.60, 0.60]),
        "independent_scan_clearance_m": clearance_measurements([0.55, 0.55]),
        "planner_reported_clearance_m": [0.70, 0.70],
        "curvature_1pm": [1.0, 1.0],
        "curvature_rate_1pm2": [1.0, 1.0],
        "lateral_error_m": [0.02, 0.02],
        "heading_error_rad": [0.03, 0.03],
        "planner_elapsed_s": [0.01, 0.01],
        "planner_deadline_s": [0.05, 0.05],
        "scan_stamp_s": [0.0, 0.99],
        "scan_observed_ros_s": [0.01, 1.0],
        "odom_stamp_s": [0.0, 0.99],
        "odom_observed_ros_s": [0.01, 1.0],
        "progress": [0.0, 0.2],
        "lap_count": [0, 0],
        "speed_mps": [1.0, 1.0],
    }
    samples.update(changes)
    return samples


def foundation_gates():
    return GateSet.from_mapping(
        {
            "minimum_clearance_m": {"minimum": 0.43, "required": True},
            "candidate_feasible_rate": {"minimum": 0.80, "required": True},
            "committed_coverage": {"minimum": 0.95, "required": True},
            "fallback_rate": {"maximum": 0.05, "required": True},
            "emergency_brake_rate": {"maximum": 0.02, "required": True},
            "lateral_error_rms_m": {"maximum": 0.08, "required": True},
            "planner_latency_p99_s": {
                "maximum": 0.05,
                "maximum_inclusive": False,
                "required": True,
            },
            "deadline_miss_rate": {
                "maximum": 0.01,
                "maximum_inclusive": False,
                "required": True,
            },
            "scan_age_slope_s_per_s": {
                "minimum": -0.01,
                "maximum": 0.01,
                "required": True,
            },
            "odom_age_slope_s_per_s": {
                "minimum": -0.01,
                "maximum": 0.01,
                "required": True,
            },
        },
        method="future_vda_rhp",
        required_topics=REQUIRED_TOPICS,
    )


def adaptive_evidence_gates():
    return GateSet.from_mapping(
        {
            "adaptive_evaluation_rate": {
                "minimum": 0.80,
                "required": False,
            },
            "adaptive_consistency_valid_rate": {
                "minimum": 0.80,
                "required": False,
            },
            "adaptive_trigger_rate": {
                "minimum": 0.001,
                "required": False,
            },
            "adaptive_trigger_to_switch_success_rate": {
                "minimum": 1.0,
                "required": False,
            },
            "adaptive_switch_rate": {
                "minimum": 0.001,
                "required": False,
            },
        },
        method="future_vda_rhp",
        required_topics=REQUIRED_TOPICS,
    )


def adaptive_samples(**changes):
    samples = metric_samples(
        adaptive_enabled=[True, True],
        adaptive_evaluated=[True, True],
        adaptive_consistency_valid=[True, True],
        adaptive_consistency=[1.0, 1.0],
        adaptive_triggered=[False, False],
        adaptive_consecutive=[0, 0],
        adaptive_hold_elapsed_s=[0.0, 0.0],
        adaptive_hold_satisfied=[False, False],
    )
    samples.update(changes)
    return samples


def complete_evidence(metrics=None):
    return CaseEvidence(
        bag=valid_bag(),
        graph=valid_graph(),
        graph_identity_contract=GraphIdentityContract(
            expected_control_roles=(
                ("/planner", "controller"),
                ("/relay", "relay"),
            ),
            trusted_non_control_roles=(),
            relay_enabled=True,
        ),
        metrics=metrics or compute_case_metrics(metric_samples()),
        vehicle_contract=canonical_vehicle_contract(),
    )


def test_case_evidence_uses_the_single_core_vehicle_contract_type():
    evidence = complete_evidence()

    assert isinstance(evidence.vehicle_contract, VehicleContract)
    assert evidence.vehicle_contract.__class__.__module__ == (
        "vda_rhp_core.vehicle_contract"
    )


def test_vehicle_contract_audit_uses_the_core_absolute_tolerance():
    within_tolerance = replace(
        canonical_vehicle_contract(), length_m=0.50 + 0.5e-12
    )

    verdict = evaluate_case(
        replace(complete_evidence(), vehicle_contract=within_tolerance),
        foundation_gates(),
    )

    assert verdict.passed


def test_verdict_uses_the_bound_contract_without_a_local_safety_literal():
    contract = replace(
        canonical_vehicle_contract(),
        minimum_footprint_clearance_m=0.44,
    )
    gates = GateSet.from_mapping(
        {"minimum_clearance_m": {"minimum": 0.44, "required": True}},
        method="zero_command",
        required_topics=REQUIRED_TOPICS,
    )

    verdict = evaluate_case(
        replace(complete_evidence(), vehicle_contract=contract),
        gates,
    )

    assert verdict.passed


def test_vehicle_contract_audit_rejects_forged_value_outside_tolerance():
    forged = object.__new__(VehicleContract)
    for name, value in canonical_vehicle_contract().__dict__.items():
        object.__setattr__(forged, name, value)
    object.__setattr__(forged, "length_m", 0.50 + 2.0e-12)

    verdict = evaluate_case(
        replace(complete_evidence(), vehicle_contract=forged),
        foundation_gates(),
    )

    assert not verdict.passed
    assert "vehicle_contract_mismatch" in verdict.failed_gates


def test_vehicle_contract_audit_rechecks_axle_sum_invariant():
    forged = object.__new__(VehicleContract)
    for name, value in canonical_vehicle_contract().__dict__.items():
        object.__setattr__(forged, name, value)
    object.__setattr__(forged, "lf_m", 0.125 + 0.75e-12)
    object.__setattr__(forged, "lr_m", 0.125 + 0.75e-12)

    verdict = evaluate_case(
        replace(complete_evidence(), vehicle_contract=forged),
        foundation_gates(),
    )

    assert not verdict.passed
    assert "vehicle_contract_mismatch" in verdict.failed_gates


def test_incomplete_typed_vehicle_contract_fails_closed():
    incomplete = object.__new__(VehicleContract)

    verdict = evaluate_case(
        replace(complete_evidence(), vehicle_contract=incomplete),
        foundation_gates(),
    )

    assert not verdict.passed
    assert "vehicle_contract_mismatch" in verdict.failed_gates


def test_incomplete_typed_clearance_geometry_fails_closed():
    incomplete_geometry = object.__new__(ClearanceGeometry)
    incomplete_measurement = object.__new__(ClearanceMeasurement)
    object.__setattr__(incomplete_measurement, "clearance_m", 0.55)
    object.__setattr__(
        incomplete_measurement, "geometry", incomplete_geometry
    )
    metrics = replace(
        compute_case_metrics(metric_samples()),
        minimum_clearance_measurement=incomplete_measurement,
    )

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert "clearance_geometry_mismatch" in verdict.failed_gates


def test_complete_typed_evidence_passes_all_explicit_thresholds():
    verdict = evaluate_case(complete_evidence(), foundation_gates())

    assert verdict.passed
    assert verdict.failed_gates == ()
    assert all(result.passed for result in verdict.results)


def test_optional_adaptive_gates_pass_fixed_mode_unavailable_evidence():
    metrics = compute_case_metrics(metric_samples())

    verdict = evaluate_case(
        complete_evidence(metrics), adaptive_evidence_gates()
    )

    assert verdict.passed
    assert verdict.failed_gates == ()
    assert all(result.passed for result in verdict.results)
    assert all(result.value is None for result in verdict.results)
    assert all(
        result.reason == "optional unavailable" for result in verdict.results
    )


def test_optional_adaptive_gates_reject_enabled_mode_without_evaluations():
    metrics = compute_case_metrics(
        adaptive_samples(
            adaptive_evaluated=[False, False],
            adaptive_consistency_valid=[False, False],
        )
    )

    verdict = evaluate_case(
        complete_evidence(metrics), adaptive_evidence_gates()
    )

    assert not verdict.passed
    assert "adaptive_evaluation_rate" in verdict.failed_gates
    assert "adaptive_switch_rate" in verdict.failed_gates


def test_optional_adaptive_gates_reject_evaluations_without_triggers():
    metrics = compute_case_metrics(adaptive_samples())

    verdict = evaluate_case(
        complete_evidence(metrics), adaptive_evidence_gates()
    )

    assert not verdict.passed
    assert "adaptive_trigger_rate" in verdict.failed_gates
    assert "adaptive_switch_rate" in verdict.failed_gates


@pytest.mark.parametrize(
    "metric_name,value",
    (
        ("adaptive_evaluation_rate", 0.79),
        ("adaptive_consistency_valid_rate", 0.79),
        ("adaptive_trigger_rate", 0.0),
        ("adaptive_trigger_to_switch_success_rate", 0.999),
        ("adaptive_switch_rate", 0.0),
    ),
)
def test_optional_adaptive_gates_enforce_every_available_metric(
    metric_name, value
):
    metrics = replace(
        compute_case_metrics(metric_samples()), **{metric_name: value}
    )

    verdict = evaluate_case(
        complete_evidence(metrics), adaptive_evidence_gates()
    )

    assert not verdict.passed
    assert verdict.failed_gates == (metric_name,)


def test_typed_verdict_allows_a_manifest_configured_zero_relay_graph():
    controller_only_graph = validate_controller_graph(
        {"/planner": "controller"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            }
        },
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles={"/planner": "controller"},
    )

    verdict = evaluate_case(
        replace(
            complete_evidence(),
            graph=controller_only_graph,
            graph_identity_contract=GraphIdentityContract(
                expected_control_roles=(("/planner", "controller"),),
                trusted_non_control_roles=(),
                relay_enabled=False,
            ),
        ),
        foundation_gates(),
    )

    assert verdict.passed


@pytest.mark.parametrize("forged_payload", [b"MALFORMED", b"WRONG_OBJECT"])
def test_typed_verdict_reaudits_every_required_cdr_record(forged_payload):
    bag = valid_bag()
    forged_messages = (
        replace(bag.messages[0], serialized_data=forged_payload),
    ) + bag.messages[1:]

    verdict = evaluate_case(
        replace(complete_evidence(), bag=replace(bag, messages=forged_messages)),
        foundation_gates(),
    )

    assert not verdict.passed
    assert "bag_invalid" in verdict.failed_gates


def test_clearance_geometry_provenance_must_match_canonical_contract():
    noncanonical_geometry = ClearanceGeometry(
        vehicle_length_m=0.10,
        vehicle_width_m=0.10,
        laser_x_offset_m=0.12,
    )
    metrics = compute_case_metrics(
        metric_samples(
            independent_map_clearance_m=clearance_measurements(
                [0.60, 0.60], noncanonical_geometry
            ),
            independent_scan_clearance_m=clearance_measurements(
                [0.55, 0.55], noncanonical_geometry
            ),
        )
    )

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert "clearance_geometry_mismatch" in verdict.failed_gates


def test_small_evaluator_cannot_be_relabelled_with_detached_canonical_geometry():
    size = 61
    resolution = 0.05
    origin = -(size // 2) * resolution - resolution / 2.0
    occupied = np.zeros((size, size), dtype=bool)
    obstacle_column = int(round((0.70 - origin) / resolution - 0.5))
    obstacle_row = int(round((0.0 - origin) / resolution - 0.5))
    occupied[obstacle_row, obstacle_column] = True
    evaluator = MapClearanceEvaluator(
        occupied_mask=occupied,
        resolution_m=resolution,
        origin_x_m=origin,
        origin_y_m=origin,
        vehicle_length_m=0.10,
        vehicle_width_m=0.10,
        laser_x_offset_m=0.12,
    )
    map_measurement = evaluator.footprint_clearance(
        Pose2D(0.0, 0.0, 0.0)
    )
    scan_measurement = scan_footprint_clearance(
        ranges_m=[0.60],
        angle_min_rad=0.0,
        angle_increment_rad=0.1,
        laser_x_offset_m=0.12,
        vehicle_length_m=0.10,
        vehicle_width_m=0.10,
    )
    samples = metric_samples(
        independent_map_clearance_m=[map_measurement, map_measurement],
        independent_scan_clearance_m=[scan_measurement, scan_measurement],
    )
    samples["clearance_geometry"] = {
        "vehicle_length_m": 0.50,
        "vehicle_width_m": 0.29,
        "laser_x_offset_m": 0.12,
    }

    with pytest.raises(ValueError, match="unknown.*clearance_geometry"):
        compute_case_metrics(samples)

    samples.pop("clearance_geometry")
    metrics = compute_case_metrics(samples)
    assert metrics.minimum_clearance_m > 0.43

    with pytest.raises((TypeError, ValueError), match="clearance_geometry"):
        replace(metrics, clearance_geometry=CANONICAL_CLEARANCE_GEOMETRY)

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert "clearance_geometry_mismatch" in verdict.failed_gates


def test_zero_command_profile_does_not_invent_future_debug_requirements():
    samples = metric_samples()
    for field in (
        "candidate_feasible",
        "candidate_total",
        "committed_valid",
        "fallback",
        "emergency_brake",
        "planner_elapsed_s",
        "planner_deadline_s",
    ):
        samples.pop(field)
    metrics = compute_case_metrics(samples)
    gates = GateSet.from_mapping(
        {"minimum_clearance_m": {"minimum": 0.43, "required": True}},
        method="zero_command",
        required_topics=REQUIRED_TOPICS,
    )

    verdict = evaluate_case(complete_evidence(metrics), gates)

    assert verdict.passed
    assert "candidate_feasible_rate" not in {
        result.name for result in verdict.results
    }


@pytest.mark.parametrize(
    "missing",
    [
        "bag",
        "graph",
        "graph_identity_contract",
        "metrics",
        "vehicle_contract",
    ],
)
def test_verdict_fails_closed_when_typed_evidence_is_missing(missing):
    evidence = replace(complete_evidence(), **{missing: None})

    verdict = evaluate_case(evidence, foundation_gates())

    assert not verdict.passed
    assert "missing_{}".format(missing) in verdict.failed_gates


def test_bag_graph_and_vehicle_contract_are_hard_gates_before_thresholds():
    invalid_bag = replace(valid_bag(), valid=False, violations=("corrupt",))
    verdict = evaluate_case(
        replace(complete_evidence(), bag=invalid_bag), foundation_gates()
    )
    assert "bag_invalid" in verdict.failed_gates

    missing_topic = replace(valid_bag(), topics=valid_bag().topics[:-1])
    verdict = evaluate_case(
        replace(complete_evidence(), bag=missing_topic), foundation_gates()
    )
    assert "bag_required_topics" in verdict.failed_gates

    forged_contract = replace(
        valid_bag(),
        required_topics=(("/forged", "std_msgs/msg/String"),),
    )
    verdict = evaluate_case(
        replace(complete_evidence(), bag=forged_contract), foundation_gates()
    )
    assert "bag_required_topics" in verdict.failed_gates

    rejected_graph = replace(
        valid_graph(), accepted=False, violations=("forbidden subscription",)
    )
    verdict = evaluate_case(
        replace(complete_evidence(), graph=rejected_graph), foundation_gates()
    )
    assert "graph_rejected" in verdict.failed_gates

    forged_graph = replace(
        valid_graph(),
        accepted=True,
        violations=(),
        inspected_nodes=(
            InspectedNode(
                node_name="planner",
                role="controller",
                subscriptions=("/map",),
                publishers=("/drive_vda_shadow",),
            ),
        ),
        inspected_edges=(
            GraphEdge("planner", "controller", "subscription", "/map"),
            GraphEdge(
                "planner",
                "controller",
                "publisher",
                "/drive_vda_shadow",
            ),
        ),
    )
    verdict = evaluate_case(
        replace(complete_evidence(), graph=forged_graph), foundation_gates()
    )
    assert "graph_rejected" in verdict.failed_gates

    verdict = evaluate_case(
        replace(complete_evidence(), vehicle_contract=object()),
        foundation_gates(),
    )
    assert "vehicle_contract_mismatch" in verdict.failed_gates


def test_corrupt_graph_node_evidence_fails_closed_without_attribute_errors():
    corrupt_graph = replace(
        valid_graph(),
        accepted=True,
        violations=(),
        inspected_nodes=(object(),),
        inspected_edges=(),
    )

    verdict = evaluate_case(
        replace(complete_evidence(), graph=corrupt_graph), foundation_gates()
    )

    assert not verdict.passed
    assert "graph_rejected" in verdict.failed_gates


def test_incomplete_graph_verdict_fails_closed_without_attribute_errors():
    incomplete_graph = object.__new__(GraphVerdict)

    verdict = evaluate_case(
        replace(complete_evidence(), graph=incomplete_graph), foundation_gates()
    )

    assert not verdict.passed
    assert "graph_rejected" in verdict.failed_gates


@pytest.mark.parametrize(
    "forgery",
    [
        {"required_role_counts": (("controller", 2), ("relay", 0))},
        {"required_role_counts": ()},
        {"required_role_counts": (("controller", 1),)},
        {"required_role_counts": (("controller", 1), ("relay", 0))},
        {"expected_control_roles": ()},
        {"expected_control_roles": (("/planner", "controller"),)},
        {
            "expected_control_roles": (
                ("/relay", "relay"),
                ("/rogue", "controller"),
            )
        },
        {"trusted_non_control_roles": (("/evil", "infrastructure"),)},
        {"observation_errors": ("publisher query failed",)},
        {"required_role_counts": (("controller", True),)},
        {"observation_errors": (object(),)},
    ],
)
def test_typed_verdict_reaudits_role_counts_and_observation_errors(forgery):
    forged_graph = replace(
        valid_graph(),
        accepted=True,
        violations=(),
        **forgery
    )

    verdict = evaluate_case(
        replace(complete_evidence(), graph=forged_graph), foundation_gates()
    )

    assert not verdict.passed
    assert "graph_rejected" in verdict.failed_gates


def test_manifest_bound_identity_rejects_coherent_controller_substitution():
    forged_graph = validate_controller_graph(
        {"/zplanner": "controller", "/relay": "relay"},
        {
            "/zplanner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            },
            "/relay": {
                "subscriptions": ["/drive_vda_shadow"],
                "publishers": ["/drive_sim"],
            },
        },
        required_role_counts={"controller": 1, "relay": 1},
        expected_control_roles={
            "/zplanner": "controller",
            "/relay": "relay",
        },
        trusted_non_control_roles={},
    )
    assert forged_graph.accepted is True

    verdict = evaluate_case(
        replace(complete_evidence(), graph=forged_graph),
        foundation_gates(),
    )

    assert not verdict.passed
    assert "graph_rejected" in verdict.failed_gates


def test_manifest_bound_relay_policy_rejects_coherent_relay_deletion():
    forged_graph = validate_controller_graph(
        {"/planner": "controller"},
        {
            "/planner": {
                "subscriptions": ["/scan", "/odom"],
                "publishers": ["/drive_vda_shadow"],
            },
        },
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles={"/planner": "controller"},
        trusted_non_control_roles={},
    )
    assert forged_graph.accepted is True

    verdict = evaluate_case(
        replace(complete_evidence(), graph=forged_graph),
        foundation_gates(),
    )

    assert not verdict.passed
    assert "graph_rejected" in verdict.failed_gates


def test_corrupt_bag_field_types_fail_closed_without_comparison_errors():
    corrupt_bag = replace(
        valid_bag(),
        message_count="five",
        required_topics=("not-a-pair",),
        topics=(object(),),
        messages=(object(),),
    )

    verdict = evaluate_case(
        replace(complete_evidence(), bag=corrupt_bag), foundation_gates()
    )

    assert not verdict.passed
    assert "bag_invalid" in verdict.failed_gates
    assert "bag_required_topics" in verdict.failed_gates


def test_corrupt_metric_field_types_fail_closed_without_comparison_errors():
    corrupt_metrics = replace(
        compute_case_metrics(metric_samples()),
        sample_count="two",
        collision_count="zero",
        real_time_factor="fast",
    )

    verdict = evaluate_case(complete_evidence(corrupt_metrics), foundation_gates())

    assert not verdict.passed
    assert "metrics_invalid" in verdict.failed_gates


@pytest.mark.parametrize(
    "sample_change,failed_gate",
    [
        ({"collision_count": [0, 1]}, "collision_count"),
        ({"reset_count": [0, 1]}, "reset_count"),
        ({"command_finite": [True, False]}, "command_finite"),
    ],
)
def test_collision_reset_and_nonfinite_command_are_unconditional_hard_failures(
    sample_change, failed_gate
):
    metrics = compute_case_metrics(metric_samples(**sample_change))

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert failed_gate in verdict.failed_gates


def test_unavailable_required_metric_fails_instead_of_becoming_zero():
    samples = metric_samples()
    samples.pop("candidate_feasible")
    samples.pop("candidate_total")
    metrics = compute_case_metrics(samples)

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert "candidate_feasible_rate" in verdict.failed_gates
    result = next(
        item for item in verdict.results if item.name == "candidate_feasible_rate"
    )
    assert result.value is None
    assert not result.passed


@pytest.mark.parametrize(
    "field,value",
    [
        ("planner_latency_p99_s", 0.05),
        ("deadline_miss_rate", 0.01),
    ],
)
def test_strict_future_deadline_thresholds_reject_equality(field, value):
    metrics = replace(compute_case_metrics(metric_samples()), **{field: value})

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert field in verdict.failed_gates


def test_zero_age_slope_and_inclusive_bounds_pass():
    metrics = replace(
        compute_case_metrics(metric_samples()),
        scan_age_slope_s_per_s=0.01,
        odom_age_slope_s_per_s=-0.01,
    )

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert verdict.passed


def test_planner_self_report_cannot_satisfy_independent_clearance_gate():
    metrics = compute_case_metrics(
        metric_samples(
            independent_map_clearance_m=clearance_measurements(
                [0.42, 0.60]
            ),
            independent_scan_clearance_m=clearance_measurements(
                [0.50, 0.50]
            ),
            planner_reported_clearance_m=[100.0, 100.0],
        )
    )

    verdict = evaluate_case(complete_evidence(metrics), foundation_gates())

    assert not verdict.passed
    assert "minimum_clearance_m" in verdict.failed_gates


def test_gate_definitions_reject_planner_reported_clearance_as_acceptance_input():
    with pytest.raises(ValueError, match="planner.*self-report"):
        GateSet.from_mapping(
            {
                "planner_reported_clearance_m": {
                    "minimum": 0.43,
                    "required": True,
                }
            }
        )


def test_case_outputs_are_atomic_deterministic_and_machine_readable(tmp_path):
    evidence = complete_evidence()
    verdict = evaluate_case(evidence, foundation_gates())

    paths = write_case_outputs(tmp_path, evidence.metrics, verdict)
    first_contents = {name: path.read_bytes() for name, path in paths.items()}
    paths = write_case_outputs(tmp_path, evidence.metrics, verdict)

    assert set(paths) == {"metrics_json", "metrics_csv", "verdict_markdown"}
    assert first_contents == {name: path.read_bytes() for name, path in paths.items()}
    assert not list(tmp_path.glob("*.tmp"))
    metrics_payload = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics_payload["minimum_clearance_m"] == 0.55
    with (tmp_path / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]["minimum_clearance_m"]) == 0.55
    verdict_text = (tmp_path / "verdict.md").read_text()
    assert "PASS" in verdict_text
    assert "minimum_clearance_m" in verdict_text


def test_first_lap_time_is_gateable_and_exported_to_every_verdict_artifact(
    tmp_path,
):
    metrics = compute_case_metrics(
        metric_samples(
            lap_count=[0, 1],
            last_lap_time_s=[0.0, 0.75],
        )
    )
    gates = GateSet.from_mapping(
        {
            "first_lap_time_s": {
                "maximum": 0.80,
                "required": True,
            }
        },
        method="future_vda_rhp",
        required_topics=REQUIRED_TOPICS,
    )

    verdict = evaluate_case(complete_evidence(metrics), gates)
    paths = write_case_outputs(tmp_path, metrics, verdict)

    assert verdict.passed
    assert verdict.results[0].name == "first_lap_time_s"
    assert verdict.results[0].value == pytest.approx(0.75)
    metrics_payload = json.loads(paths["metrics_json"].read_text())
    assert metrics_payload["first_lap_time_s"] == pytest.approx(0.75)
    with paths["metrics_csv"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]["first_lap_time_s"]) == pytest.approx(0.75)
    verdict_text = paths["verdict_markdown"].read_text()
    assert "first_lap_time_s" in verdict_text
    assert "0.75" in verdict_text


def test_case_evidence_and_gate_set_are_immutable():
    evidence = complete_evidence()
    gates = foundation_gates()

    with pytest.raises(Exception) as evidence_error:
        evidence.bag = None
    assert evidence_error.type.__name__ == "FrozenInstanceError"
    with pytest.raises(Exception) as gates_error:
        gates.metric_gates = ()
    assert gates_error.type.__name__ == "FrozenInstanceError"
