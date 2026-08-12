#!/usr/bin/env python3
"""First-stage ROS guard: fail closed, publish only to an isolated topic.

The node contains the proven guard/front-stop logic but deliberately rejects
every true arm request while ``arming_enabled`` is false.  The hardware shadow
launch fixes that parameter to false and contains no actuator consumer.
"""

from copy import copy
import math
import signal
import threading
import time

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import SetBool

from .hardware_front_stop_core import (
    FrontStopConfig,
    FrontStopMonitor,
    evaluate_scan,
    scan_acquisition_end_stamp_ns,
)
from .hardware_guard_core import (
    Candidate,
    GuardConfig,
    GuardInputs,
    SteeringOutputConfig,
    SteeringOutputLimiter,
    evaluate_guard,
)


class HardwareGuard(Node):
    def __init__(self):
        super().__init__("fullracing_hardware_guard")
        self.declare_parameter("candidate_topic", "/drive_v9_shadow")
        self.declare_parameter("scan_topic", "/scan_raw")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("joy_topic", "/joy")
        self.declare_parameter("output_topic", "/v5_hw/ackermann_cmd")
        self.declare_parameter("arming_enabled", False)
        self.declare_parameter("deadman_button", 7)
        self.declare_parameter("deadman_hold_s", 0.50)
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("candidate_timeout_s", 0.30)
        self.declare_parameter("scan_timeout_s", 0.25)
        self.declare_parameter("odom_timeout_s", 0.20)
        self.declare_parameter("joy_timeout_s", 0.20)
        self.declare_parameter("max_speed_mps", 1.20)
        self.declare_parameter("max_steering_rad", 0.22)
        self.declare_parameter("steering_output_rate_limit_radps", 1.20)
        self.declare_parameter("steering_output_max_dt_s", 0.025)
        self.declare_parameter("obstacle_scan_topic", "/scan_control_hw")
        self.declare_parameter("obstacle_timeout_s", 0.25)
        self.declare_parameter("obstacle_minimum_scan_time_s", 0.08)
        self.declare_parameter("obstacle_maximum_scan_time_s", 0.12)
        self.declare_parameter("obstacle_expected_frame_id", "livox_frame")
        self.declare_parameter("obstacle_vehicle_width_m", 0.293)
        self.declare_parameter("obstacle_vehicle_length_m", 0.55)
        self.declare_parameter("obstacle_laser_x_offset_m", 0.095)
        self.declare_parameter("obstacle_lateral_margin_m", 0.05)
        self.declare_parameter("obstacle_stop_forward_distance_m", 0.40)
        self.declare_parameter("obstacle_release_forward_distance_m", 0.42)
        self.declare_parameter(
            "obstacle_required_forward_half_angle_rad",
            0.5 * math.pi,
        )
        self.declare_parameter("obstacle_minimum_forward_valid_fraction", 1.0)
        self.declare_parameter("obstacle_maximum_angle_increment_rad", 0.0045)
        self.declare_parameter("obstacle_minimum_finite_return_count", 20)

        # The parameter is retained in the reported runtime contract, but this
        # first-stage implementation never consumes a true value as authority.
        # Even a direct command-line override cannot enable motion.
        self._arming_enabled = False
        self._config = GuardConfig(
            candidate_timeout_s=float(
                self.get_parameter("candidate_timeout_s").value
            ),
            scan_timeout_s=float(self.get_parameter("scan_timeout_s").value),
            odom_timeout_s=float(self.get_parameter("odom_timeout_s").value),
            joy_timeout_s=float(self.get_parameter("joy_timeout_s").value),
            max_speed_mps=float(self.get_parameter("max_speed_mps").value),
            max_steering_rad=float(self.get_parameter("max_steering_rad").value),
        )
        self._deadman_button = int(self.get_parameter("deadman_button").value)
        self._deadman_hold_s = float(self.get_parameter("deadman_hold_s").value)
        self._steering_output = SteeringOutputLimiter(
            SteeringOutputConfig(
                max_rate_radps=float(
                    self.get_parameter(
                        "steering_output_rate_limit_radps"
                    ).value
                ),
                max_dt_s=float(
                    self.get_parameter("steering_output_max_dt_s").value
                ),
                max_steering_rad=float(
                    self.get_parameter("max_steering_rad").value
                ),
            )
        )
        self._front_stop_config = FrontStopConfig(
            vehicle_width_m=float(
                self.get_parameter("obstacle_vehicle_width_m").value
            ),
            vehicle_length_m=float(
                self.get_parameter("obstacle_vehicle_length_m").value
            ),
            laser_x_offset_m=float(
                self.get_parameter("obstacle_laser_x_offset_m").value
            ),
            lateral_margin_m=float(
                self.get_parameter("obstacle_lateral_margin_m").value
            ),
            stop_forward_distance_m=float(
                self.get_parameter("obstacle_stop_forward_distance_m").value
            ),
            release_forward_distance_m=float(
                self.get_parameter(
                    "obstacle_release_forward_distance_m"
                ).value
            ),
            required_forward_half_angle_rad=float(
                self.get_parameter(
                    "obstacle_required_forward_half_angle_rad"
                ).value
            ),
            minimum_forward_valid_fraction=float(
                self.get_parameter(
                    "obstacle_minimum_forward_valid_fraction"
                ).value
            ),
            maximum_angle_increment_rad=float(
                self.get_parameter(
                    "obstacle_maximum_angle_increment_rad"
                ).value
            ),
            minimum_finite_return_count=int(
                self.get_parameter(
                    "obstacle_minimum_finite_return_count"
                ).value
            ),
        )
        self._front_stop_monitor = FrontStopMonitor(self._front_stop_config)
        self._obstacle_timeout_s = float(
            self.get_parameter("obstacle_timeout_s").value
        )
        self._obstacle_minimum_scan_time_s = float(
            self.get_parameter("obstacle_minimum_scan_time_s").value
        )
        self._obstacle_maximum_scan_time_s = float(
            self.get_parameter("obstacle_maximum_scan_time_s").value
        )
        self._obstacle_expected_frame_id = str(
            self.get_parameter("obstacle_expected_frame_id").value
        )
        if (
            not 0.0 < self._obstacle_timeout_s <= 1.0
            or not math.isfinite(self._obstacle_timeout_s)
        ):
            raise ValueError("obstacle timeout must be finite and in (0, 1]")
        if (
            not math.isfinite(self._obstacle_minimum_scan_time_s)
            or not math.isfinite(self._obstacle_maximum_scan_time_s)
            or self._obstacle_minimum_scan_time_s <= 0.0
            or self._obstacle_maximum_scan_time_s
            < self._obstacle_minimum_scan_time_s
        ):
            raise ValueError("obstacle scan-time bounds are invalid")
        if not self._obstacle_expected_frame_id:
            raise ValueError("obstacle expected frame id cannot be empty")

        self._candidate = None
        self._candidate_received_s = None
        self._scan_received_s = None
        self._odom_received_s = None
        self._joy_received_s = None
        self._deadman_pressed = False
        self._deadman_since_s = None
        self._obstacle_scan_received_s = None
        self._obstacle_scan_source_end_stamp_ns = None
        self._obstacle_scan_frame_valid = False
        self._front_stop_latched_reason = None
        self._armed = False
        self._last_reason = None

        self._drive_pub = self.create_publisher(
            AckermannDriveStamped,
            str(self.get_parameter("output_topic").value),
            10,
        )
        self._armed_pub = self.create_publisher(
            Bool,
            "/v5_hardware_guard/armed",
            10,
        )
        self._status_pub = self.create_publisher(
            String,
            "/v5_hardware_guard/status",
            10,
        )
        self._front_stop_active_pub = self.create_publisher(
            Bool,
            "/v5_hardware_guard/front_stop_active",
            10,
        )
        self._front_stop_valid_pub = self.create_publisher(
            Bool,
            "/v5_hardware_guard/front_stop_evidence_valid",
            10,
        )
        self._front_stop_clearance_pub = self.create_publisher(
            Float32,
            "/v5_hardware_guard/front_bumper_clearance_m",
            10,
        )
        self.create_subscription(
            AckermannDriveStamped,
            str(self.get_parameter("candidate_topic").value),
            self._candidate_callback,
            10,
        )
        self.create_subscription(
            LaserScan,
            str(self.get_parameter("scan_topic").value),
            self._scan_callback,
            qos_profile_sensor_data,
        )
        obstacle_qos = copy(qos_profile_sensor_data)
        obstacle_qos.depth = 1
        self._obstacle_qos_depth = int(obstacle_qos.depth)
        self.create_subscription(
            LaserScan,
            str(self.get_parameter("obstacle_scan_topic").value),
            self._obstacle_scan_callback,
            obstacle_qos,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self._odom_callback,
            10,
        )
        self.create_subscription(
            Joy,
            str(self.get_parameter("joy_topic").value),
            self._joy_callback,
            10,
        )
        self.create_service(SetBool, "/v5_hardware_guard/arm", self._arm_callback)

        rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.create_timer(1.0 / max(rate_hz, 1.0), self._timer_callback)
        self.get_logger().warn(
            "FULLRACING first-stage guard DISARMED; arming_enabled=%s. "
            "Output is isolated at %s; no actuator consumer is launched."
            % (
                self._arming_enabled,
                str(self.get_parameter("output_topic").value),
            )
        )

    @staticmethod
    def _now_s():
        return time.monotonic()

    def _candidate_callback(self, msg):
        self._candidate = Candidate(
            speed_mps=float(msg.drive.speed),
            steering_rad=float(msg.drive.steering_angle),
        )
        self._candidate_received_s = self._now_s()

    def _scan_callback(self, _msg):
        self._scan_received_s = self._now_s()

    def _obstacle_scan_callback(self, msg):
        evidence = evaluate_scan(
            angle_min=msg.angle_min,
            angle_max=msg.angle_max,
            angle_increment=msg.angle_increment,
            range_min=msg.range_min,
            range_max=msg.range_max,
            ranges=msg.ranges,
            config=self._front_stop_config,
        )
        self._front_stop_monitor.update(evidence)
        self._obstacle_scan_frame_valid = (
            str(msg.header.frame_id) == self._obstacle_expected_frame_id
        )
        self._obstacle_scan_source_end_stamp_ns = scan_acquisition_end_stamp_ns(
            msg.header.stamp.sec,
            msg.header.stamp.nanosec,
            msg.scan_time,
            self._obstacle_minimum_scan_time_s,
            self._obstacle_maximum_scan_time_s,
        )
        self._obstacle_scan_received_s = self._now_s()

    def _odom_callback(self, _msg):
        self._odom_received_s = self._now_s()

    def _joy_callback(self, msg):
        now_s = self._now_s()
        self._joy_received_s = now_s
        pressed = (
            self._deadman_button >= 0
            and self._deadman_button < len(msg.buttons)
            and bool(msg.buttons[self._deadman_button])
        )
        if pressed and not self._deadman_pressed:
            self._deadman_since_s = now_s
        elif not pressed:
            self._deadman_since_s = None
        self._deadman_pressed = pressed

    def _inputs(self):
        return GuardInputs(
            now_s=self._now_s(),
            candidate=self._candidate,
            candidate_received_s=self._candidate_received_s,
            scan_received_s=self._scan_received_s,
            odom_received_s=self._odom_received_s,
            joy_received_s=self._joy_received_s,
            deadman_pressed=self._deadman_pressed,
        )

    def _front_stop_block_reason(self, now_s):
        if self._obstacle_scan_received_s is None:
            return "front_stop_scan_missing"
        age_s = float(now_s) - float(self._obstacle_scan_received_s)
        if not -0.01 <= age_s <= self._obstacle_timeout_s:
            return "front_stop_scan_stale"
        if not self._obstacle_scan_frame_valid:
            return "front_stop_frame_mismatch"
        if (
            self._obstacle_scan_source_end_stamp_ns is None
            or self._obstacle_scan_source_end_stamp_ns <= 0
        ):
            return "front_stop_source_stamp_invalid"
        source_age_s = (
            int(self.get_clock().now().nanoseconds)
            - int(self._obstacle_scan_source_end_stamp_ns)
        ) / 1.0e9
        if not -0.05 <= source_age_s <= self._obstacle_timeout_s:
            return "front_stop_source_stale"
        state = self._front_stop_monitor.state
        if not state.evidence_valid:
            return "front_stop_scan_invalid"
        if state.active:
            return "front_obstacle_stop"
        return None

    def _arm_callback(self, request, response):
        if not request.data:
            self._armed = False
            self._steering_output.reset(self._now_s())
            self.publish_stop_burst(count=5, interval_s=0.01)
            response.success = True
            response.message = "disarmed_and_zeroed"
            return response

        # Deliberate hard boundary: the first-stage node implements readiness
        # observation and fail-closed zero output, not an arm transition.
        self._armed = False
        self._steering_output.reset(self._now_s())
        response.success = False
        response.message = "arming_disabled_in_shadow_prearm_stage"
        return response

    def _publish(self, speed_mps, steering_rad):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.speed = float(speed_mps)
        msg.drive.steering_angle = float(steering_rad)
        self._drive_pub.publish(msg)

    def _publish_state(self, reason):
        armed_msg = Bool()
        armed_msg.data = bool(self._armed)
        self._armed_pub.publish(armed_msg)
        status_msg = String()
        status_msg.data = str(reason)
        self._status_pub.publish(status_msg)

    def _publish_front_stop_state(self, now_s):
        block_reason = self._front_stop_block_reason(now_s)
        active_msg = Bool()
        active_msg.data = bool(
            self._front_stop_latched_reason is not None
            or block_reason is not None
        )
        self._front_stop_active_pub.publish(active_msg)

        state = self._front_stop_monitor.state
        valid_msg = Bool()
        valid_msg.data = bool(
            block_reason in (None, "front_obstacle_stop")
            and state.evidence_valid
        )
        self._front_stop_valid_pub.publish(valid_msg)

        clearance_msg = Float32()
        clearance_msg.data = float(state.minimum_bumper_clearance_m)
        self._front_stop_clearance_pub.publish(clearance_msg)

    def _timer_callback(self):
        inputs = self._inputs()
        front_stop_reason = self._front_stop_block_reason(inputs.now_s)
        if self._armed and front_stop_reason is not None:
            self._front_stop_latched_reason = front_stop_reason
            self._armed = False
            self._steering_output.reset(inputs.now_s)

        if self._front_stop_latched_reason is not None:
            self._steering_output.reset(inputs.now_s)
            self._publish(0.0, 0.0)
            reason = "latched:{}".format(self._front_stop_latched_reason)
            self._publish_state(reason)
            self._publish_front_stop_state(inputs.now_s)
            self._last_reason = reason
            return

        decision = evaluate_guard(self._armed, inputs, self._config)
        decision = self._steering_output.apply(decision, inputs.now_s)
        if self._armed and not decision.allow:
            self._armed = False
            stop_inputs = self._inputs()
            decision = self._steering_output.apply(
                evaluate_guard(False, stop_inputs, self._config),
                stop_inputs.now_s,
            )
        self._publish(decision.speed_mps, decision.steering_rad)
        self._publish_state(decision.reason)
        self._publish_front_stop_state(inputs.now_s)
        self._last_reason = decision.reason

    def publish_stop_burst(self, count=10, interval_s=0.02):
        self._armed = False
        self._steering_output.reset(self._now_s())
        for _ in range(max(1, int(count))):
            self._publish(0.0, 0.0)
            time.sleep(max(0.0, float(interval_s)))


def main(args=None):
    rclpy.init(args=args)
    stop_requested = threading.Event()
    node = HardwareGuard()

    def request_stop(_signum, _frame):
        stop_requested.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        while rclpy.ok() and not stop_requested.is_set():
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        node.publish_stop_burst(count=20, interval_s=0.02)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
