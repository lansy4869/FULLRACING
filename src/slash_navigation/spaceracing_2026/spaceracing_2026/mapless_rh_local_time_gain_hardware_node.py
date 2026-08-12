"""Hardware-only anti-chatter adapter around the frozen fastest v9 node.

The formal ``mapless_rh_local_time_gain_v9`` implementation and its simulation
entry point remain untouched.  This adapter filters the inherited Battle base
steering at the existing post-P/D hook, before v9 route selection and the
adaptive speed supervisor certify the command.  A strong direction reversal
therefore needs two distinct current scans, crosses zero with bounded slew,
and carries zero speed until the newly confirmed steering has settled.

``/mapless_rh/hardware_steering_state`` is a Float32MultiArray with fields:

0 schema version, 1 v9 control-frame sequence, 2 raw post-P/D steering,
3 hard-bounded request, 4 stabilized steering, 5 applied steering target,
6 requested direction, 7 committed direction, 8 pending direction,
9 reverse confirmation pending, 10 confirmed reversal settling,
11 speed permitted, 12 slew limited, 13 update interval ms,
14 target error, 15 reason code, 16-17 scan timestamp ms high/low,
18 maximum slew rad/s, 19 maximum steering rad, 20 reversal threshold rad,
21 settled tolerance rad, 22 pending confirmation count,
23 Schmitt-filtered request, 24 zero-deadband latched,
25 material innovation pending, 26 pending innovation target,
27 pending innovation is a sign reversal, 28-29 zero deadband enter/exit,
30 material innovation threshold, 31 innovation consistency tolerance.
"""

from dataclasses import replace
import math

import rclpy
from std_msgs.msg import Float32MultiArray

from . import battle_fast2_node as _implementation
from .hardware_steering_stability import (
    HardwareSteeringStabilityConfig,
    HardwareSteeringStabilizer,
    MODE_REVERSAL_PENDING,
    MODE_REVERSAL_SETTLING,
)
from .mapless_rh_highspeed_fresh_node import (
    _discard_legacy_print,
    scan_stamp_ns,
)
from .mapless_rh_local_time_gain_node import LocalTimeGainMaplessRhNode


METHOD_ID = "mapless_rh_local_time_gain_v9_hardware_stable"
STATE_TOPIC = "/mapless_rh/hardware_steering_state"
STATE_SCHEMA_VERSION = 2.0

_REASON_CODES = {
    "tracking_request": 0.0,
    "repeated_evidence_target_held": 1.0,
    "waiting_for_second_distinct_reversal_evidence": 2.0,
    "repeated_evidence_does_not_confirm_reversal": 3.0,
    "reversal_confirmed_by_distinct_evidence": 4.0,
    "confirmed_reversal_target_not_settled": 5.0,
    "confirmed_reversal_target_settled": 6.0,
    "non_finite_time": 7.0,
    "non_finite_steering_request": 8.0,
    "time_moved_backwards": 9.0,
    "repeated_evidence_does_not_confirm_innovation": 10.0,
    "innovation_cancelled_by_return_to_accepted_target": 11.0,
    "innovation_replaced_by_new_distinct_target": 12.0,
    "innovation_confirmed_by_distinct_evidence": 13.0,
    "waiting_for_second_distinct_innovation_evidence": 14.0,
    "confirmed_innovation_target_not_settled": 15.0,
    "confirmed_innovation_target_settled": 16.0,
}


class HardwareStableLocalTimeGainMaplessRhNode(LocalTimeGainMaplessRhNode):
    """Run v9 with an evidence-bound hardware steering continuity layer."""

    def __init__(self):
        self._hardware_scan_evidence_id = None
        self._hardware_scan_receipt_ns = 0
        self._hardware_fallback_evidence_sequence = 0
        self._hardware_steering_decision = None
        self._hardware_speed_block_count = 0
        self._hardware_reverse_pending_count = 0
        self._hardware_reverse_confirmed_count = 0
        self._hardware_stabilizer = None
        super().__init__()

        self.declare_parameter("hardware_steering_stabilizer_enabled", True)
        self.declare_parameter("hardware_steering_maximum_rad", 0.22)
        self.declare_parameter(
            "hardware_steering_reverse_threshold_rad",
            0.04,
        )
        self.declare_parameter("hardware_steering_reverse_confirm_scans", 2)
        self.declare_parameter("hardware_steering_rate_limit_radps", 1.4)
        self.declare_parameter(
            "hardware_steering_ready_tolerance_rad",
            0.03,
        )
        self.declare_parameter(
            "hardware_steering_zero_deadband_enter_rad",
            0.025,
        )
        self.declare_parameter(
            "hardware_steering_zero_deadband_exit_rad",
            0.045,
        )
        self.declare_parameter(
            "hardware_steering_innovation_threshold_rad",
            0.06,
        )
        self.declare_parameter(
            "hardware_steering_innovation_consistency_rad",
            0.03,
        )
        self.declare_parameter("hardware_speed_schedule_divider", 1)
        self.declare_parameter("hardware_steering_state_topic", STATE_TOPIC)

        self.hardware_steering_stabilizer_enabled = bool(
            self.get_parameter(
                "hardware_steering_stabilizer_enabled"
            ).value
        )
        maximum_steering_rad = float(
            self.get_parameter("hardware_steering_maximum_rad").value
        )
        reverse_threshold_rad = float(
            self.get_parameter(
                "hardware_steering_reverse_threshold_rad"
            ).value
        )
        reverse_confirm_scans = int(
            self.get_parameter(
                "hardware_steering_reverse_confirm_scans"
            ).value
        )
        steering_rate_limit_radps = float(
            self.get_parameter("hardware_steering_rate_limit_radps").value
        )
        ready_tolerance_rad = float(
            self.get_parameter(
                "hardware_steering_ready_tolerance_rad"
            ).value
        )
        zero_deadband_enter_rad = float(
            self.get_parameter(
                "hardware_steering_zero_deadband_enter_rad"
            ).value
        )
        zero_deadband_exit_rad = float(
            self.get_parameter(
                "hardware_steering_zero_deadband_exit_rad"
            ).value
        )
        innovation_threshold_rad = float(
            self.get_parameter(
                "hardware_steering_innovation_threshold_rad"
            ).value
        )
        innovation_consistency_rad = float(
            self.get_parameter(
                "hardware_steering_innovation_consistency_rad"
            ).value
        )
        speed_schedule_divider = int(
            self.get_parameter("hardware_speed_schedule_divider").value
        )
        if not self.hardware_steering_stabilizer_enabled:
            raise ValueError(
                "the hardware-stable entry point requires its stabilizer"
            )
        if (
            not math.isfinite(float(self.command_steering_limit))
            or abs(float(self.command_steering_limit) - maximum_steering_rad)
            > 1.0e-9
        ):
            raise ValueError(
                "controller and hardware steering limits must be identical"
            )
        if speed_schedule_divider != 1:
            raise ValueError(
                "hardware speed scheduling must assess every current scan"
            )

        config = HardwareSteeringStabilityConfig(
            max_steering_rad=maximum_steering_rad,
            reversal_threshold_rad=reverse_threshold_rad,
            max_slew_rate_rad_s=steering_rate_limit_radps,
            settled_tolerance_rad=ready_tolerance_rad,
            reversal_confirmation_count=reverse_confirm_scans,
            zero_deadband_enter_rad=zero_deadband_enter_rad,
            zero_deadband_exit_rad=zero_deadband_exit_rad,
            innovation_threshold_rad=innovation_threshold_rad,
            innovation_consistency_rad=innovation_consistency_rad,
        )
        self._hardware_stabilizer = HardwareSteeringStabilizer(config)
        self.continuous_config = replace(
            self.continuous_config,
            curve_fast_speed_schedule_divider=speed_schedule_divider,
        )
        state_topic = str(
            self.get_parameter("hardware_steering_state_topic").value
        )
        self.hardware_steering_state_pub = self.create_publisher(
            Float32MultiArray,
            state_topic,
            10,
        )

    def middle_line_callback(self, data):
        self._hardware_fallback_evidence_sequence += 1
        source_stamp_ns = int(scan_stamp_ns(data))
        self._hardware_scan_evidence_id = (
            source_stamp_ns
            if source_stamp_ns > 0
            else -self._hardware_fallback_evidence_sequence
        )
        self._hardware_scan_receipt_ns = int(
            self.get_clock().now().nanoseconds
        )
        return super().middle_line_callback(data)

    @staticmethod
    def _split_stamp_ms(evidence_id):
        try:
            stamp_ns = int(evidence_id)
        except (TypeError, ValueError):
            return -1.0, -1.0
        if stamp_ns <= 0:
            return -1.0, -1.0
        stamp_ms = stamp_ns // 1_000_000
        return (
            float(stamp_ms // 1_000_000),
            float(stamp_ms % 1_000_000),
        )

    def _publish_hardware_steering_state(self, decision):
        stamp_high, stamp_low = self._split_stamp_ms(decision.evidence_id)
        message = Float32MultiArray()
        message.data = [
            STATE_SCHEMA_VERSION,
            float(self._route_frame_sequence),
            float(decision.requested_steering_rad),
            float(decision.bounded_request_rad),
            float(decision.steering_angle_rad),
            float(decision.applied_target_rad),
            float(decision.requested_direction),
            float(decision.active_direction),
            float(decision.pending_direction),
            1.0 if decision.mode == MODE_REVERSAL_PENDING else 0.0,
            1.0 if decision.mode == MODE_REVERSAL_SETTLING else 0.0,
            1.0 if decision.speed_permitted else 0.0,
            1.0 if decision.slew_limited else 0.0,
            max(float(decision.dt_s) * 1.0e3, 0.0),
            max(float(decision.target_error_rad), 0.0),
            _REASON_CODES.get(decision.reason, -1.0),
            stamp_high,
            stamp_low,
            float(self._hardware_stabilizer.config.max_slew_rate_rad_s),
            float(self._hardware_stabilizer.config.max_steering_rad),
            float(self._hardware_stabilizer.config.reversal_threshold_rad),
            float(self._hardware_stabilizer.config.settled_tolerance_rad),
            float(decision.reversal_confirmation_count),
            float(decision.filtered_request_rad),
            1.0 if decision.zero_deadband_latched else 0.0,
            1.0 if decision.innovation_pending else 0.0,
            float(decision.pending_target_rad),
            1.0 if decision.innovation_was_reversal else 0.0,
            float(
                self._hardware_stabilizer.config.zero_deadband_enter_rad
            ),
            float(
                self._hardware_stabilizer.config.zero_deadband_exit_rad
            ),
            float(
                self._hardware_stabilizer.config.innovation_threshold_rad
            ),
            float(
                self._hardware_stabilizer.config.innovation_consistency_rad
            ),
        ]
        self.hardware_steering_state_pub.publish(message)

    def apply_advisor_steering_rate_limit(self, steering_angle):
        if self._hardware_stabilizer is None:
            return super().apply_advisor_steering_rate_limit(steering_angle)
        evidence_id = self._hardware_scan_evidence_id
        control_time_ns = (
            int(evidence_id)
            if isinstance(evidence_id, int) and evidence_id > 0
            else int(self._hardware_scan_receipt_ns)
        )
        if control_time_ns <= 0:
            control_time_ns = int(self.get_clock().now().nanoseconds)
        decision = self._hardware_stabilizer.update(
            control_time_ns * 1.0e-9,
            steering_angle,
            evidence_id,
        )
        self._hardware_steering_decision = decision
        if decision.mode == MODE_REVERSAL_PENDING:
            self._hardware_reverse_pending_count += 1
        if decision.reason == "reversal_confirmed_by_distinct_evidence":
            self._hardware_reverse_confirmed_count += 1
        self._publish_hardware_steering_state(decision)
        return float(decision.steering_angle_rad)

    def _apply_hardware_speed_gate(self, drive_msg):
        decision = self._hardware_steering_decision
        if decision is None or not decision.speed_permitted:
            drive_msg.drive.speed = 0.0
            self.last_adaptive_command_speed = 0.0
            if self._route_pending_state is not None:
                self._route_pending_state["speed"] = 0.0
            self._hardware_speed_block_count += 1
        return drive_msg

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        drive_msg = super().apply_adaptive_speed_schedule(
            data,
            raw_ranges,
            drive_msg,
        )
        return self._apply_hardware_speed_gate(drive_msg)

    def destroy_node(self):
        self.get_logger().info(
            "v9 hardware steering pending=%d confirmed=%d speed_blocks=%d"
            % (
                self._hardware_reverse_pending_count,
                self._hardware_reverse_confirmed_count,
                self._hardware_speed_block_count,
            )
        )
        return super().destroy_node()


def main(args=None):
    """Run the hardware-only steering-stable v9 adapter."""

    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = HardwareStableLocalTimeGainMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
