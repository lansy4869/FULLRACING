"""ROS 2 adapter for the independent Disparity Extender baseline."""

from __future__ import annotations

import math

from ackermann_msgs.msg import AckermannDriveStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from .disparity_extender_core import (
    DisparityExtenderConfig,
    evaluate_disparity_extender,
)


DEFAULT_SCAN_TOPIC = "/scan"
DEFAULT_DRIVE_TOPIC = "/drive_vda_shadow"
NODE_NAME = "disparity_extender_functional"


class DisparityExtenderNode(Node):
    """Latest-scan reactive controller with a fail-closed ROS boundary."""

    def __init__(self) -> None:
        super().__init__(NODE_NAME)
        defaults = DisparityExtenderConfig()
        self.declare_parameter("scan_topic", DEFAULT_SCAN_TOPIC)
        self.declare_parameter("drive_topic", DEFAULT_DRIVE_TOPIC)
        for name in (
            "expected_beam_count",
            "expected_field_of_view_rad",
            "field_of_view_tolerance_rad",
            "forward_half_angle_rad",
            "disparity_threshold_m",
            "vehicle_half_width_m",
            "safety_margin_m",
            "maximum_lidar_distance_m",
            "rear_side_safe_distance_m",
            "stop_distance_m",
            "full_speed_distance_m",
            "minimum_progress_speed_mps",
            "maximum_speed_mps",
            "maximum_lateral_acceleration_mps2",
            "wheelbase_m",
            "maximum_steering_rad",
        ):
            self.declare_parameter(name, getattr(defaults, name))
        scan_topic = str(self.get_parameter("scan_topic").value)
        drive_topic = str(self.get_parameter("drive_topic").value)
        if scan_topic != DEFAULT_SCAN_TOPIC:
            raise ValueError("scan_topic must remain /scan")
        if drive_topic != DEFAULT_DRIVE_TOPIC:
            raise ValueError("drive_topic must remain /drive_vda_shadow")
        values = {
            name: self.get_parameter(name).value
            for name in (
                "expected_beam_count",
                "expected_field_of_view_rad",
                "field_of_view_tolerance_rad",
                "forward_half_angle_rad",
                "disparity_threshold_m",
                "vehicle_half_width_m",
                "safety_margin_m",
                "maximum_lidar_distance_m",
                "rear_side_safe_distance_m",
                "stop_distance_m",
                "full_speed_distance_m",
                "minimum_progress_speed_mps",
                "maximum_speed_mps",
                "maximum_lateral_acceleration_mps2",
                "wheelbase_m",
                "maximum_steering_rad",
            )
        }
        values["expected_beam_count"] = int(values["expected_beam_count"])
        self._config = DisparityExtenderConfig(**values)
        self._publisher = self.create_publisher(
            AckermannDriveStamped, drive_topic, 10
        )
        self._subscription = self.create_subscription(
            LaserScan,
            scan_topic,
            self._scan_callback,
            qos_profile_sensor_data,
        )
        self._last_reason = None

    @staticmethod
    def _message(scan: LaserScan, steering: float, speed: float):
        message = AckermannDriveStamped()
        message.header.stamp = scan.header.stamp
        message.header.frame_id = scan.header.frame_id
        if not math.isfinite(steering) or not math.isfinite(speed) or speed < 0.0:
            steering = 0.0
            speed = 0.0
        message.drive.steering_angle = float(steering)
        message.drive.speed = float(speed)
        return message

    def _scan_callback(self, scan: LaserScan) -> None:
        try:
            result = evaluate_disparity_extender(
                scan.ranges,
                float(scan.angle_max) - float(scan.angle_min),
                self._config,
            )
            if result.valid:
                message = self._message(
                    scan, result.steering_angle_rad, result.speed_mps
                )
            else:
                message = self._message(scan, 0.0, 0.0)
            reason = result.reason
        except Exception as error:  # fail closed at the ROS boundary
            message = self._message(scan, 0.0, 0.0)
            reason = "callback_exception:{}".format(error.__class__.__name__)
        self._publisher.publish(message)
        if reason != self._last_reason:
            if reason == "farthest_extended_ray":
                self.get_logger().info("Disparity Extender observation valid")
            else:
                self.get_logger().warn(
                    "Disparity Extender fail-closed: {}".format(reason)
                )
            self._last_reason = reason


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = DisparityExtenderNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


__all__ = (
    "DEFAULT_DRIVE_TOPIC",
    "DEFAULT_SCAN_TOPIC",
    "DisparityExtenderNode",
    "NODE_NAME",
    "main",
)


if __name__ == "__main__":
    main()
