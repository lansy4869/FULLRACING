"""Raised-wheel v9 adapter without non-reversal speed dropouts.

The frozen v9 controller and the 2026-08-03 steering stabilizer remain
unchanged.  The stabilizer continues to hold the last accepted steering while
a material change is waiting for a second current scan.  This adapter permits
motion during that hold only for explicitly non-reversing, finite steering
innovations.  True direction reversals and every fail-closed decision retain
the original zero-speed behavior.  The downstream hardware guard remains the
authority for RB, freshness, obstacle-stop and actuator limits.
"""

import math

import rclpy
from std_msgs.msg import Bool

from . import battle_fast2_node as _implementation
from .mapless_rh_highspeed_fresh_node import _discard_legacy_print
from .mapless_rh_local_time_gain_hardware_node import (
    HardwareStableLocalTimeGainMaplessRhNode,
)


METHOD_ID = "mapless_rh_local_time_gain_v9_hardware_motion_hold"
MOTION_HOLD_TOPIC = "/vda_rhp/v9_shadow/nonreversal_motion_hold_active"

_NONREVERSAL_HOLD_REASONS = frozenset(
    (
        "waiting_for_second_distinct_innovation_evidence",
        "repeated_evidence_does_not_confirm_innovation",
        "innovation_replaced_by_new_distinct_target",
        "innovation_confirmed_by_distinct_evidence",
        "confirmed_innovation_target_not_settled",
    )
)


def nonreversal_motion_hold_allowed(decision):
    """Return whether a rejected speed may retain the certified old steer."""

    return bool(
        decision is not None
        and bool(getattr(decision, "input_valid", False))
        and not bool(getattr(decision, "speed_permitted", False))
        and not bool(getattr(decision, "innovation_was_reversal", True))
        and str(getattr(decision, "reason", ""))
        in _NONREVERSAL_HOLD_REASONS
    )


class MotionHoldHardwareLocalTimeGainMaplessRhNode(
    HardwareStableLocalTimeGainMaplessRhNode
):
    """Keep speed continuous while an already accepted steer is held."""

    def __init__(self):
        self._nonreversal_motion_hold_count = 0
        super().__init__()
        self.declare_parameter("hardware_nonreversal_motion_hold_enabled", True)
        self.hardware_nonreversal_motion_hold_enabled = bool(
            self.get_parameter(
                "hardware_nonreversal_motion_hold_enabled"
            ).value
        )
        self.declare_parameter(
            "hardware_nonreversal_motion_hold_topic",
            MOTION_HOLD_TOPIC,
        )
        self.nonreversal_motion_hold_pub = self.create_publisher(
            Bool,
            str(
                self.get_parameter(
                    "hardware_nonreversal_motion_hold_topic"
                ).value
            ),
            10,
        )

    def _publish_motion_hold(self, active):
        message = Bool()
        message.data = bool(active)
        self.nonreversal_motion_hold_pub.publish(message)

    def _apply_hardware_speed_gate(self, drive_msg):
        decision = self._hardware_steering_decision
        try:
            speed = float(drive_msg.drive.speed)
        except (AttributeError, TypeError, ValueError, OverflowError):
            speed = math.nan
        hold_active = bool(
            self.hardware_nonreversal_motion_hold_enabled
            and math.isfinite(speed)
            and speed > 0.0
            and nonreversal_motion_hold_allowed(decision)
        )
        self._publish_motion_hold(hold_active)
        if hold_active:
            self._nonreversal_motion_hold_count += 1
            return drive_msg
        return super()._apply_hardware_speed_gate(drive_msg)

    def destroy_node(self):
        self.get_logger().info(
            "v9 hardware non-reversal motion holds=%d"
            % self._nonreversal_motion_hold_count
        )
        return super().destroy_node()


def main(args=None):
    """Run the raised-wheel non-reversal motion-hold adapter."""

    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = MotionHoldHardwareLocalTimeGainMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
