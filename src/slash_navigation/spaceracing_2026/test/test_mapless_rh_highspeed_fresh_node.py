import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rclpy.qos import QoSHistoryPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan

from spaceracing_2026.mapless_rh_highspeed_fresh_node import (
    ConsecutiveEvidenceGate,
    FreshScanBattleVehicleNode,
    LATEST_SHIELD_QOS_DEPTH,
    METHOD_ID,
    is_latest_shield_subscription,
    is_proven_open_straight,
    latest_scan_with_conservative_header,
    latest_shield_qos,
    scan_stamp_ns,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def named_callback(name):
    def callback(_message):
        pass

    callback.__name__ = name
    return callback


def make_scan(stamp_ms, *, open_corridor=True):
    scan = LaserScan()
    scan.header.stamp.sec = stamp_ms // 1000
    scan.header.stamp.nanosec = (stamp_ms % 1000) * 1_000_000
    scan.header.frame_id = "laser"
    scan.angle_min = -math.pi / 2.0
    scan.angle_max = math.pi / 2.0
    scan.angle_increment = math.pi / 180.0
    scan.range_min = 0.05
    scan.range_max = 30.0
    ranges = np.full(181, 1.0, dtype=np.float32)
    angles = scan.angle_min + np.arange(ranges.size) * scan.angle_increment
    ranges[np.abs(angles) <= math.radians(24.0)] = (
        6.0 if open_corridor else 2.0
    )
    scan.ranges = ranges.tolist()
    return scan


def test_candidate_has_independent_identity_and_entry_point():
    setup_source = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")

    assert METHOD_ID == "mapless_rh_highspeed_hybrid_fresh"
    assert (
        "mapless_rh_highspeed_fresh = "
        "spaceracing_2026.mapless_rh_highspeed_fresh_node:main"
    ) in setup_source


def test_only_shield_scan_receives_latest_only_qos():
    qos = latest_shield_qos()

    assert LATEST_SHIELD_QOS_DEPTH == 1
    assert qos.depth == 1
    assert qos.history == QoSHistoryPolicy.KEEP_LAST
    assert qos.reliability == QoSReliabilityPolicy.BEST_EFFORT
    assert is_latest_shield_subscription(
        LaserScan,
        named_callback("shield_scan_callback"),
    )
    assert not is_latest_shield_subscription(
        LaserScan,
        named_callback("middle_line_callback"),
    )


def test_open_straight_evidence_fails_closed_on_short_forward_range():
    assert is_proven_open_straight(make_scan(1000, open_corridor=True))
    assert not is_proven_open_straight(make_scan(1000, open_corridor=False))


def test_gate_requires_three_distinct_stamps_and_revokes_immediately():
    gate = ConsecutiveEvidenceGate(required=3)

    assert not gate.update(True, 1000)
    assert not gate.update(True, 1000)
    assert not gate.update(True, 2000)
    assert gate.update(True, 3000)
    assert not gate.update(False, 4000)
    assert not gate.update(True, 5000)


def test_selected_latest_ranges_keep_older_causal_header():
    primary = make_scan(1000)
    latest = make_scan(1200)
    latest.ranges[90] = 9.0

    selected = latest_scan_with_conservative_header(latest, primary)

    assert scan_stamp_ns(selected) == scan_stamp_ns(primary)
    assert selected.ranges[90] == 9.0
    selected.ranges[90] = 3.0
    assert latest.ranges[90] == 9.0


def test_selected_scan_provenance_counts_underlying_evidence_only_once():
    node = FreshScanBattleVehicleNode.__new__(FreshScanBattleVehicleNode)
    node.selected_control_scan_source_stamp_ns = 0
    node.selected_control_scan_receipt_stamp_ns = 0
    node.selected_control_scan_evidence_sequence = 0
    node.selected_control_scan_is_latest = False
    node._selected_control_scan_identity = None

    node._record_control_scan_provenance(1_000, 2_000, True)
    assert node.selected_control_scan_evidence_sequence == 1
    assert node.selected_control_scan_source_stamp_ns == 1_000
    assert node.selected_control_scan_receipt_stamp_ns == 2_000
    assert node.selected_control_scan_is_latest

    node._record_control_scan_provenance(1_000, 2_000, True)
    assert node.selected_control_scan_evidence_sequence == 1

    node._record_control_scan_provenance(1_100, 2_100, False)
    assert node.selected_control_scan_evidence_sequence == 2
    assert not node.selected_control_scan_is_latest


def test_real_selector_does_not_recount_one_latest_scan_across_callbacks():
    node = FreshScanBattleVehicleNode.__new__(FreshScanBattleVehicleNode)
    node.latest_straight_gate = ConsecutiveEvidenceGate(required=3)
    node.latest_straight_selection_count = 0
    node.selected_control_scan_source_stamp_ns = 0
    node.selected_control_scan_receipt_stamp_ns = 0
    node.selected_control_scan_evidence_sequence = 0
    node.selected_control_scan_is_latest = False
    node._selected_control_scan_identity = None
    node._route_callback_receipt_ns = 1_990_000_000
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node.Follow = False
    node.chaoche = False
    node.dynamic_obs = False
    node.last_adaptive_steering = 0.0
    clock = SimpleNamespace(value=2_000_000_000)
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=clock.value)
    )

    for index, (primary_ms, latest_ms) in enumerate(
        ((900, 1000), (920, 1020), (940, 1040)),
        start=1,
    ):
        node.last_shield_scan = make_scan(latest_ms)
        node.last_shield_scan_stamp_ns = (
            1_990_000_000 + index * 1_000_000
        )
        node._route_callback_receipt_ns += 1_000_000
        selected = node._select_control_scan(make_scan(primary_ms))

    assert scan_stamp_ns(selected) == scan_stamp_ns(make_scan(940))
    assert node.selected_control_scan_source_stamp_ns == scan_stamp_ns(
        make_scan(1040)
    )
    assert node.selected_control_scan_evidence_sequence == 3
    assert node.selected_control_scan_is_latest

    node._route_callback_receipt_ns += 1_000_000
    selected = node._select_control_scan(make_scan(960))
    assert scan_stamp_ns(selected) == scan_stamp_ns(make_scan(960))
    assert node.selected_control_scan_evidence_sequence == 3

    node.last_shield_scan = make_scan(1060)
    node.last_shield_scan_stamp_ns += 1_000_000
    node._route_callback_receipt_ns += 1_000_000
    node._select_control_scan(make_scan(980))
    assert node.selected_control_scan_evidence_sequence == 4
    assert node.selected_control_scan_source_stamp_ns == scan_stamp_ns(
        make_scan(1060)
    )

    node.last_shield_scan = make_scan(1080, open_corridor=False)
    node.last_shield_scan_stamp_ns += 1_000_000
    node._route_callback_receipt_ns += 1_000_000
    selected = node._select_control_scan(make_scan(1000))
    assert scan_stamp_ns(selected) == scan_stamp_ns(make_scan(1000))
    assert node.selected_control_scan_evidence_sequence == 5
    assert node.selected_control_scan_source_stamp_ns == scan_stamp_ns(
        make_scan(1000)
    )
    assert not node.selected_control_scan_is_latest


def test_wrapper_keeps_existing_v5_speed_and_safety_layers():
    source = (
        PACKAGE_ROOT
        / "spaceracing_2026"
        / "mapless_rh_highspeed_fresh_node.py"
    ).read_text(encoding="utf-8")

    assert "drive.speed" not in source
    assert "apply_adaptive_speed_schedule" not in source
    assert "super().middle_line_callback(self._select_control_scan(data))" in source
    assert "_implementation.BattleVehicleNode" in source
