"""Regression tests for the raised-wheel non-reversal motion hold."""

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.mapless_rh_local_time_gain_hardware_motion_hold_node import (  # noqa: E402,E501
    MotionHoldHardwareLocalTimeGainMaplessRhNode,
    nonreversal_motion_hold_allowed,
)


class _Publisher:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(bool(message.data))


def decision(reason, *, reversal=False, valid=True, permitted=False):
    return SimpleNamespace(
        reason=str(reason),
        innovation_was_reversal=bool(reversal),
        input_valid=bool(valid),
        speed_permitted=bool(permitted),
    )


def node_for(decision_value):
    node = MotionHoldHardwareLocalTimeGainMaplessRhNode.__new__(
        MotionHoldHardwareLocalTimeGainMaplessRhNode
    )
    node._hardware_steering_decision = decision_value
    node.hardware_nonreversal_motion_hold_enabled = True
    node.nonreversal_motion_hold_pub = _Publisher()
    node._nonreversal_motion_hold_count = 0
    node.last_adaptive_command_speed = 1.2
    node._route_pending_state = {"speed": 1.2}
    node._hardware_speed_block_count = 0
    return node


def drive(speed=1.2):
    return SimpleNamespace(drive=SimpleNamespace(speed=float(speed)))


@pytest.mark.parametrize(
    "reason",
    (
        "waiting_for_second_distinct_innovation_evidence",
        "repeated_evidence_does_not_confirm_innovation",
        "innovation_replaced_by_new_distinct_target",
        "innovation_confirmed_by_distinct_evidence",
        "confirmed_innovation_target_not_settled",
    ),
)
def test_finite_nonreversal_innovation_holds_certified_speed(reason):
    subject = node_for(decision(reason))
    message = drive(1.2)

    returned = subject._apply_hardware_speed_gate(message)

    assert returned is message
    assert message.drive.speed == pytest.approx(1.2)
    assert subject.nonreversal_motion_hold_pub.values == [True]
    assert subject._nonreversal_motion_hold_count == 1
    assert subject._hardware_speed_block_count == 0


@pytest.mark.parametrize(
    "value",
    (
        decision(
            "waiting_for_second_distinct_reversal_evidence",
            reversal=True,
        ),
        decision("reversal_confirmed_by_distinct_evidence"),
        decision("confirmed_reversal_target_not_settled"),
        decision("non_finite_steering_request", valid=False),
        None,
    ),
)
def test_reversal_fault_and_missing_decisions_keep_original_zero_gate(value):
    subject = node_for(value)
    message = drive(1.2)

    subject._apply_hardware_speed_gate(message)

    assert message.drive.speed == 0.0
    assert subject.nonreversal_motion_hold_pub.values == [False]
    assert subject._nonreversal_motion_hold_count == 0
    assert subject._hardware_speed_block_count == 1


def test_policy_never_overrides_a_decision_that_already_permits_speed():
    value = decision("tracking_request", permitted=True)
    assert not nonreversal_motion_hold_allowed(value)

    subject = node_for(value)
    message = drive(1.2)
    subject._apply_hardware_speed_gate(message)

    assert message.drive.speed == pytest.approx(1.2)
    assert subject.nonreversal_motion_hold_pub.values == [False]
    assert subject._hardware_speed_block_count == 0


def test_nonfinite_speed_is_never_motion_held():
    subject = node_for(
        decision("waiting_for_second_distinct_innovation_evidence")
    )
    message = drive(float("nan"))

    subject._apply_hardware_speed_gate(message)

    assert message.drive.speed == 0.0
    assert subject.nonreversal_motion_hold_pub.values == [False]
