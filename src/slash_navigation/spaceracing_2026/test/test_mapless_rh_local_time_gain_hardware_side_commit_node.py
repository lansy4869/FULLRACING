"""Node-glue tests for the current-scan side-commit hardware entry point."""

import math
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.hardware_side_obstacle_commitment import (  # noqa: E402
    SideObstacleCommitmentConfig,
    SideObstacleCommitter,
    observe_side_obstacles,
)
from spaceracing_2026.hardware_steering_stability import (  # noqa: E402
    HardwareSteeringStabilizer,
)
from spaceracing_2026.mapless_rh_local_time_gain_hardware_side_commit_node import (  # noqa: E402,E501
    SIDE_STATE_SCHEMA_VERSION,
    SideCommitHardwareLocalTimeGainMaplessRhNode,
    side_commit_final_command_valid,
)
from spaceracing_2026.mapless_rh_local_time_gain_hardware_motion_hold_node import (  # noqa: E402,E501
    MotionHoldHardwareLocalTimeGainMaplessRhNode,
)


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _observation(angle_deg=-30.0, distance_m=0.40):
    angle_min = -math.pi
    increment = math.radians(0.25)
    count = int(round(2.0 * math.pi / increment)) + 1
    ranges = np.full(count, math.inf, dtype=np.float64)
    centre = int(
        round((math.radians(angle_deg) - angle_min) / increment)
    )
    ranges[centre - 4 : centre + 5] = distance_m
    return observe_side_obstacles(
        ranges,
        angle_min,
        increment,
        0.05,
        10.0,
    )


def _clear_observation():
    angle_min = -math.pi
    increment = math.radians(0.25)
    count = int(round(2.0 * math.pi / increment)) + 1
    return observe_side_obstacles(
        np.full(count, math.inf, dtype=np.float64),
        angle_min,
        increment,
        0.05,
        10.0,
    )


def _side_decision(
    active=True,
    direction=1,
    magnitude=0.18,
    input_valid=True,
):
    return SimpleNamespace(
        active=bool(active),
        input_valid=bool(input_valid),
        enforced_direction=int(direction),
        target_magnitude_rad=float(magnitude),
    )


def _hardware_decision(*, permitted=False, reversal=False):
    return SimpleNamespace(
        reason="waiting_for_second_distinct_innovation_evidence",
        innovation_was_reversal=bool(reversal),
        input_valid=True,
        speed_permitted=bool(permitted),
    )


def _drive(speed=1.2, steering=0.18):
    return SimpleNamespace(
        drive=SimpleNamespace(
            speed=float(speed),
            steering_angle=float(steering),
        )
    )


def _gate_node(final_decision, hardware_decision):
    node = SideCommitHardwareLocalTimeGainMaplessRhNode.__new__(
        SideCommitHardwareLocalTimeGainMaplessRhNode
    )
    node.hardware_side_obstacle_commitment_enabled = True
    node._side_commit_decision = final_decision
    node.side_final_block_pub = _Publisher()
    node._side_final_block_count = 0
    node._hardware_steering_decision = hardware_decision
    node.hardware_nonreversal_motion_hold_enabled = True
    node.nonreversal_motion_hold_pub = _Publisher()
    node._nonreversal_motion_hold_count = 0
    node.last_adaptive_command_speed = 1.2
    node._route_pending_state = {"speed": 1.2}
    node._hardware_speed_block_count = 0
    return node


@pytest.mark.parametrize(
    "steering, expected",
    (
        (0.18, True),
        (0.15, True),
        (0.061, True),
        (0.059, False),
        (0.04, False),
        (-0.18, False),
        (math.nan, False),
    ),
)
def test_final_command_requires_committed_direction_and_floor(
    steering,
    expected,
):
    assert side_commit_final_command_valid(
        _side_decision(), steering
    ) is expected


def test_inactive_commitment_does_not_change_finite_route_command():
    assert side_commit_final_command_valid(
        _side_decision(active=False), -0.22
    )


@pytest.mark.parametrize(
    "decision",
    (None, _side_decision(active=False, input_valid=False)),
)
def test_missing_or_invalid_side_evidence_is_fail_closed(decision):
    assert not side_commit_final_command_valid(decision, 0.18)


def test_side_final_block_has_priority_over_nonreversal_motion_hold():
    node = _gate_node(_side_decision(), _hardware_decision())
    message = _drive(1.2, 0.04)

    returned = node._apply_hardware_speed_gate(message)

    assert returned is message
    assert message.drive.speed == 0.0
    assert node.side_final_block_pub.messages[-1].data is True
    assert node.nonreversal_motion_hold_pub.messages[-1].data is False
    assert node._side_final_block_count == 1
    assert node._nonreversal_motion_hold_count == 0


def test_valid_side_target_can_use_existing_nonreversal_motion_hold():
    node = _gate_node(_side_decision(), _hardware_decision())
    message = _drive(1.2, 0.18)

    node._apply_hardware_speed_gate(message)

    assert message.drive.speed == pytest.approx(1.2)
    assert node.side_final_block_pub.messages[-1].data is False
    assert node.nonreversal_motion_hold_pub.messages[-1].data is True


def test_side_target_is_applied_before_the_existing_stabilizer():
    node = SideCommitHardwareLocalTimeGainMaplessRhNode.__new__(
        SideCommitHardwareLocalTimeGainMaplessRhNode
    )
    node.hardware_side_obstacle_commitment_enabled = True
    node._side_committer = SideObstacleCommitter()
    node._side_observation = _observation()
    node._side_commit_decision = None
    node._side_scan_evidence_id = None
    node._hardware_stabilizer = HardwareSteeringStabilizer()
    node._hardware_scan_evidence_id = 1_000_000_000
    node._route_frame_sequence = 1
    node.hardware_steering_state_pub = _Publisher()
    node.side_state_pub = _Publisher()
    node._hardware_steering_decision = None
    node._hardware_reverse_pending_count = 0
    node._hardware_reverse_confirmed_count = 0

    first_output = node.apply_advisor_steering_rate_limit(-0.12)
    node._hardware_scan_evidence_id = 1_100_000_000
    node._route_frame_sequence = 2
    second_output = node.apply_advisor_steering_rate_limit(-0.04)
    node._hardware_scan_evidence_id = 1_200_000_000
    node._route_frame_sequence = 3
    third_output = node.apply_advisor_steering_rate_limit(-0.05)

    assert first_output == pytest.approx(0.0)
    assert second_output == pytest.approx(0.0)
    assert third_output > 0.0
    assert node.side_state_pub.messages[0].data[0] == (
        SIDE_STATE_SCHEMA_VERSION
    )
    assert node.side_state_pub.messages[0].data[1] == pytest.approx(-0.12)
    assert node.side_state_pub.messages[0].data[2] == pytest.approx(-0.12)
    assert node.side_state_pub.messages[1].data[2] == pytest.approx(0.18)
    assert node.hardware_steering_state_pub.messages[1].data[2] == pytest.approx(
        0.18
    )
    assert node._side_commit_decision.committed_direction == 1
    assert node._side_commit_decision.committed_priority == 2


def test_side_state_schema_records_priority_and_sector_evidence():
    node = SideCommitHardwareLocalTimeGainMaplessRhNode.__new__(
        SideCommitHardwareLocalTimeGainMaplessRhNode
    )
    node._side_committer = SideObstacleCommitter()
    node.side_state_pub = _Publisher()
    observation = _observation()
    decision = node._side_committer.update(
        observation,
        -0.12,
        1_000_000_000,
    )

    node._publish_side_state(decision)

    values = node.side_state_pub.messages[-1].data
    assert values[0] == SIDE_STATE_SCHEMA_VERSION == 5.0
    assert len(values) == 48
    assert values[19] == 2.0
    assert values[20] == 0.0
    assert values[21] == 2.0
    assert values[22] == -1.0
    assert values[23] == pytest.approx(0.40)
    assert values[24] == -1.0
    assert values[25] == pytest.approx(0.40)
    assert values[26] == 0.0
    assert values[27] >= 5.0
    assert values[28] == 1.0
    assert values[29] == 0.0
    assert list(values[30:34]) == [-1.0, -1.0, -1.0, -1.0]
    assert values[34] == 0.0
    assert values[35] == -1.0
    assert values[36] == pytest.approx(0.3432251811)
    assert values[37] == pytest.approx(1.44995742527)
    assert values[38] == pytest.approx(0.18)
    assert values[39] == pytest.approx(0.55)
    assert values[40] == pytest.approx(0.293)
    assert values[41] == pytest.approx(1.20)
    assert values[42] == pytest.approx(0.30)
    assert values[43] == 1.0
    assert values[44] == pytest.approx(0.30)
    assert values[45] == pytest.approx(0.1965)
    assert values[46] == 1.0
    assert values[47] == 0.0


def test_side_state_audits_bounded_pending_neutral_grace():
    node = SideCommitHardwareLocalTimeGainMaplessRhNode.__new__(
        SideCommitHardwareLocalTimeGainMaplessRhNode
    )
    node._side_committer = SideObstacleCommitter()
    node.side_state_pub = _Publisher()
    node._side_committer.update(_observation(), 0.02, "scan-1")

    dropout = node._side_committer.update(
        _clear_observation(),
        -0.03,
        "scan-2",
    )
    node._publish_side_state(dropout)

    values = node.side_state_pub.messages[-1].data
    assert values[0] == 5.0
    assert values[3] == 0.0
    assert values[8] == 1.0
    assert values[9] == 1.0
    assert values[16] == 20.0
    assert values[43] == 0.0
    assert values[44] == pytest.approx(0.30)
    assert values[45] == pytest.approx(0.1965)
    assert values[46] == 1.0
    assert values[47] == 1.0
    assert dropout.steering_angle_rad == pytest.approx(-0.03)
    assert side_commit_final_command_valid(dropout, -0.03)


def test_side_observation_uses_the_final_scan_selected_for_v9(monkeypatch):
    angle_min = -math.pi
    increment = math.radians(0.25)
    count = int(round(2.0 * math.pi / increment)) + 1
    primary = SimpleNamespace(
        ranges=np.full(count, math.inf, dtype=np.float64),
        angle_min=angle_min,
        angle_increment=increment,
        range_min=0.05,
        range_max=10.0,
    )
    selected_ranges = np.full(count, math.inf, dtype=np.float64)
    centre = int(
        round((math.radians(30.0) - angle_min) / increment)
    )
    selected_ranges[centre - 4 : centre + 5] = 0.40
    selected = SimpleNamespace(
        ranges=selected_ranges,
        angle_min=angle_min,
        angle_increment=increment,
        range_min=0.05,
        range_max=10.0,
    )
    monkeypatch.setattr(
        MotionHoldHardwareLocalTimeGainMaplessRhNode,
        "_select_control_scan",
        lambda _node, _primary: selected,
        raising=False,
    )
    node = SideCommitHardwareLocalTimeGainMaplessRhNode.__new__(
        SideCommitHardwareLocalTimeGainMaplessRhNode
    )
    node.hardware_side_obstacle_commitment_enabled = True
    node._side_committer = SideObstacleCommitter(
        SideObstacleCommitmentConfig(
            positive_scan_angle_is_vehicle_left=False
        )
    )
    node._side_observation = None
    node._side_commit_decision = None

    returned = node._select_control_scan(primary)

    assert returned is selected
    assert node._side_observation.avoid_direction == 1
    assert node._side_observation.right_body_clearance_m < 0.10
    assert node._side_observation.left_body_clearance_m == math.inf


def test_reused_selected_scan_cannot_advance_side_confirmation(monkeypatch):
    angle_min = -math.pi
    increment = math.radians(0.25)
    count = int(round(2.0 * math.pi / increment)) + 1
    selected_ranges = np.full(count, math.inf, dtype=np.float64)
    centre = int(
        round((math.radians(30.0) - angle_min) / increment)
    )
    selected_ranges[centre - 4 : centre + 5] = 0.40
    selected = SimpleNamespace(
        ranges=selected_ranges,
        angle_min=angle_min,
        angle_increment=increment,
        range_min=0.05,
        range_max=10.0,
    )
    monkeypatch.setattr(
        MotionHoldHardwareLocalTimeGainMaplessRhNode,
        "_select_control_scan",
        lambda _node, _primary: selected,
        raising=False,
    )
    monkeypatch.setattr(
        MotionHoldHardwareLocalTimeGainMaplessRhNode,
        "apply_advisor_steering_rate_limit",
        lambda _node, steering: steering,
    )
    node = SideCommitHardwareLocalTimeGainMaplessRhNode.__new__(
        SideCommitHardwareLocalTimeGainMaplessRhNode
    )
    node.hardware_side_obstacle_commitment_enabled = True
    node._side_committer = SideObstacleCommitter(
        SideObstacleCommitmentConfig(
            positive_scan_angle_is_vehicle_left=False
        )
    )
    node._side_observation = None
    node._side_commit_decision = None
    node._side_scan_evidence_id = None
    node._hardware_scan_evidence_id = 1_000_000_000
    node.selected_control_scan_evidence_sequence = 7
    node.selected_control_scan_source_stamp_ns = 2_000_000_000
    node.selected_control_scan_receipt_stamp_ns = 3_000_000_000
    node.selected_control_scan_is_latest = True
    node.side_state_pub = _Publisher()

    node._select_control_scan(selected)
    node.apply_advisor_steering_rate_limit(-0.12)
    first = node._side_commit_decision
    assert first.evidence_is_new
    assert first.confirmation_count == 1
    assert not first.active

    node._hardware_scan_evidence_id = 1_100_000_000
    node._select_control_scan(selected)
    node.apply_advisor_steering_rate_limit(-0.04)
    repeated = node._side_commit_decision
    assert not repeated.evidence_is_new
    assert repeated.confirmation_count == 1
    assert not repeated.active

    node.selected_control_scan_evidence_sequence = 8
    node.selected_control_scan_source_stamp_ns = 2_100_000_000
    node.selected_control_scan_receipt_stamp_ns = 3_100_000_000
    node._select_control_scan(selected)
    node.apply_advisor_steering_rate_limit(-0.04)
    distinct = node._side_commit_decision
    assert distinct.evidence_is_new
    assert distinct.committed_direction == 1
    assert distinct.active
    assert node.side_state_pub.messages[-1].data[29] == 8.0
    assert node.side_state_pub.messages[-1].data[34] == 1.0


def test_side_commit_console_entry_point_is_registered():
    setup_source = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert (
        "mapless_rh_local_time_gain_hardware_side_commit = "
        "spaceracing_2026."
        "mapless_rh_local_time_gain_hardware_side_commit_node:main"
    ) in setup_source
