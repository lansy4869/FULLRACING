"""ROS 2 adapter for the map-aware global-centerline Pure Pursuit baseline."""

from __future__ import annotations

import math
from pathlib import Path

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node

from .global_pure_pursuit_core import (
    GlobalPurePursuitConfig,
    centerline_in_reset_odom_frame,
    evaluate_global_pure_pursuit,
)


DEFAULT_ODOM_TOPIC = "/odom"
DEFAULT_DRIVE_TOPIC = "/drive_vda_shadow"
NODE_NAME = "global_centerline_pure_pursuit"


def _yaw_from_odometry(message: Odometry) -> float:
    orientation = message.pose.pose.orientation
    sin_yaw = 2.0 * (
        float(orientation.w) * float(orientation.z)
        + float(orientation.x) * float(orientation.y)
    )
    cos_yaw = 1.0 - 2.0 * (
        float(orientation.y) ** 2 + float(orientation.z) ** 2
    )
    return math.atan2(sin_yaw, cos_yaw)


class GlobalPurePursuitNode(Node):
    """Track a frozen centerline using reset-relative benchmark odometry."""

    def __init__(self) -> None:
        super().__init__(NODE_NAME)
        defaults = GlobalPurePursuitConfig()
        self.declare_parameter("odom_topic", DEFAULT_ODOM_TOPIC)
        self.declare_parameter("drive_topic", DEFAULT_DRIVE_TOPIC)
        self.declare_parameter("centerline_csv", "")
        self.declare_parameter("start_index", 1)
        for name in (
            "wheelbase_m",
            "lookahead_base_m",
            "lookahead_speed_gain_s",
            "minimum_lookahead_m",
            "maximum_lookahead_m",
            "minimum_speed_mps",
            "maximum_speed_mps",
            "maximum_lateral_acceleration_mps2",
            "maximum_steering_rad",
        ):
            self.declare_parameter(name, getattr(defaults, name))

        odom_topic = str(self.get_parameter("odom_topic").value)
        drive_topic = str(self.get_parameter("drive_topic").value)
        if odom_topic != DEFAULT_ODOM_TOPIC:
            raise ValueError("odom_topic must remain /odom")
        if drive_topic != DEFAULT_DRIVE_TOPIC:
            raise ValueError("drive_topic must remain /drive_vda_shadow")
        centerline_path = Path(
            str(self.get_parameter("centerline_csv").value)
        ).expanduser()
        if (
            not centerline_path.is_absolute()
            or centerline_path.is_symlink()
            or not centerline_path.is_file()
        ):
            raise ValueError("centerline_csv must be an absolute regular file")
        global_centerline = np.loadtxt(
            str(centerline_path), delimiter=",", comments="#"
        )
        self._centerline = centerline_in_reset_odom_frame(
            global_centerline,
            int(self.get_parameter("start_index").value),
        )
        self._config = GlobalPurePursuitConfig(
            **{
                name: float(self.get_parameter(name).value)
                for name in (
                    "wheelbase_m",
                    "lookahead_base_m",
                    "lookahead_speed_gain_s",
                    "minimum_lookahead_m",
                    "maximum_lookahead_m",
                    "minimum_speed_mps",
                    "maximum_speed_mps",
                    "maximum_lateral_acceleration_mps2",
                    "maximum_steering_rad",
                )
            }
        )
        self._publisher = self.create_publisher(
            AckermannDriveStamped, drive_topic, 10
        )
        self._subscription = self.create_subscription(
            Odometry, odom_topic, self._odom_callback, 10
        )
        self._last_reason = None

    @staticmethod
    def _message(odometry: Odometry, steering: float, speed: float):
        message = AckermannDriveStamped()
        message.header.stamp = odometry.header.stamp
        message.header.frame_id = odometry.child_frame_id
        if not math.isfinite(steering) or not math.isfinite(speed) or speed < 0.0:
            steering = 0.0
            speed = 0.0
        message.drive.steering_angle = float(steering)
        message.drive.speed = float(speed)
        return message

    def _odom_callback(self, odometry: Odometry) -> None:
        try:
            position = odometry.pose.pose.position
            linear = odometry.twist.twist.linear
            command = evaluate_global_pure_pursuit(
                self._centerline,
                float(position.x),
                float(position.y),
                _yaw_from_odometry(odometry),
                math.hypot(float(linear.x), float(linear.y)),
                self._config,
            )
            message = self._message(
                odometry, command.steering_rad, command.speed_mps
            )
            reason = "tracking"
        except Exception as error:  # fail closed at the ROS boundary
            message = self._message(odometry, 0.0, 0.0)
            reason = "callback_exception:{}".format(error.__class__.__name__)
        self._publisher.publish(message)
        if reason != self._last_reason:
            if reason == "tracking":
                self.get_logger().info("global Pure Pursuit tracking active")
            else:
                self.get_logger().error("Pure Pursuit fail-closed: {}".format(reason))
            self._last_reason = reason


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = GlobalPurePursuitNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


__all__ = (
    "DEFAULT_DRIVE_TOPIC",
    "DEFAULT_ODOM_TOPIC",
    "GlobalPurePursuitNode",
    "NODE_NAME",
    "main",
)


if __name__ == "__main__":
    main()
