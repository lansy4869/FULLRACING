"""ROS 2 adapter for the pinned BDEvan5 FollowTheGap behavior.

MODIFICATION NOTICE (SpaceRacing, 2026-08-09): this new ROS-facing file wraps
the Apache-2.0 behavior-derived pure core in ``bdevan5_ftg_core.py``.  It adds
private command-topic isolation and publishes a finite zero command for every
invalid observation or unexpected callback failure.  It is a functional
adaptation named ``bdevan5_ftg_functional``; it is not an exact reproduction
of Sezer and Gokasan and is not described as a true maximum-gap selector.
"""

import math

from ackermann_msgs.msg import AckermannDriveStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from .bdevan5_ftg_core import (
    Bdevan5FtgConfig,
    METHOD_ID,
    evaluate_bdevan5_ftg,
)


DEFAULT_SCAN_TOPIC = "/scan"
DEFAULT_DRIVE_TOPIC = "/drive_vda_shadow"
NODE_NAME = "bdevan5_ftg_functional"


class Bdevan5FtgFunctionalNode(Node):
    """Latest-scan reactive baseline with fail-closed command publication."""

    def __init__(self) -> None:
        super().__init__(NODE_NAME)
        self.declare_parameter("scan_topic", DEFAULT_SCAN_TOPIC)
        self.declare_parameter("drive_topic", DEFAULT_DRIVE_TOPIC)
        defaults = Bdevan5FtgConfig()
        self.declare_parameter(
            "expected_beam_count", defaults.expected_beam_count
        )
        self.declare_parameter(
            "expected_field_of_view_rad",
            defaults.expected_field_of_view_rad,
        )
        self.declare_parameter(
            "field_of_view_tolerance_rad",
            defaults.field_of_view_tolerance_rad,
        )
        self.declare_parameter(
            "crop_beams_each_side", defaults.crop_beams_each_side
        )
        self.declare_parameter(
            "preprocess_conv_size", defaults.preprocess_conv_size
        )
        self.declare_parameter(
            "best_point_conv_size", defaults.best_point_conv_size
        )
        self.declare_parameter("max_lidar_dist_m", defaults.max_lidar_dist_m)
        self.declare_parameter(
            "bubble_radius_beams", defaults.bubble_radius_beams
        )
        self.declare_parameter(
            "safe_threshold_beams", defaults.safe_threshold_beams
        )
        self.declare_parameter("fast_speed_mps", defaults.fast_speed_mps)
        self.declare_parameter(
            "straights_speed_mps", defaults.straights_speed_mps
        )
        self.declare_parameter("corners_speed_mps", defaults.corners_speed_mps)
        self.declare_parameter(
            "straights_steering_angle_rad",
            defaults.straights_steering_angle_rad,
        )
        self.declare_parameter(
            "fast_steering_angle_rad", defaults.fast_steering_angle_rad
        )
        self.declare_parameter(
            "maximum_steering_angle_rad",
            defaults.maximum_steering_angle_rad,
        )

        self._config = Bdevan5FtgConfig(
            expected_beam_count=int(
                self.get_parameter("expected_beam_count").value
            ),
            expected_field_of_view_rad=float(
                self.get_parameter("expected_field_of_view_rad").value
            ),
            field_of_view_tolerance_rad=float(
                self.get_parameter("field_of_view_tolerance_rad").value
            ),
            crop_beams_each_side=int(
                self.get_parameter("crop_beams_each_side").value
            ),
            preprocess_conv_size=int(
                self.get_parameter("preprocess_conv_size").value
            ),
            best_point_conv_size=int(
                self.get_parameter("best_point_conv_size").value
            ),
            max_lidar_dist_m=float(
                self.get_parameter("max_lidar_dist_m").value
            ),
            bubble_radius_beams=int(
                self.get_parameter("bubble_radius_beams").value
            ),
            safe_threshold_beams=int(
                self.get_parameter("safe_threshold_beams").value
            ),
            fast_speed_mps=float(self.get_parameter("fast_speed_mps").value),
            straights_speed_mps=float(
                self.get_parameter("straights_speed_mps").value
            ),
            corners_speed_mps=float(
                self.get_parameter("corners_speed_mps").value
            ),
            straights_steering_angle_rad=float(
                self.get_parameter("straights_steering_angle_rad").value
            ),
            fast_steering_angle_rad=float(
                self.get_parameter("fast_steering_angle_rad").value
            ),
            maximum_steering_angle_rad=float(
                self.get_parameter("maximum_steering_angle_rad").value
            ),
        )
        scan_topic = str(self.get_parameter("scan_topic").value)
        drive_topic = str(self.get_parameter("drive_topic").value)
        if scan_topic != DEFAULT_SCAN_TOPIC:
            raise ValueError("scan_topic must remain /scan")
        if drive_topic != DEFAULT_DRIVE_TOPIC:
            raise ValueError("drive_topic must remain /drive_vda_shadow")

        self._drive_publisher = self.create_publisher(
            AckermannDriveStamped, drive_topic, 10
        )
        self._scan_subscription = self.create_subscription(
            LaserScan,
            scan_topic,
            self._scan_callback,
            qos_profile_sensor_data,
        )
        self._last_reason = None

    @staticmethod
    def _zero_or_result_message(scan, result) -> AckermannDriveStamped:
        message = AckermannDriveStamped()
        message.header.stamp = scan.header.stamp
        message.header.frame_id = scan.header.frame_id
        steering = float(result.steering_angle_rad)
        speed = float(result.speed_mps)
        if (
            not bool(result.valid)
            or not math.isfinite(steering)
            or not math.isfinite(speed)
            or speed < 0.0
        ):
            steering = 0.0
            speed = 0.0
        message.drive.steering_angle = steering
        message.drive.speed = speed
        return message

    def _scan_callback(self, scan: LaserScan) -> None:
        try:
            result = evaluate_bdevan5_ftg(
                scan.ranges,
                float(scan.angle_max) - float(scan.angle_min),
                self._config,
            )
            message = self._zero_or_result_message(scan, result)
            reason = str(result.reason)
        except Exception as error:  # fail closed at the ROS boundary
            message = AckermannDriveStamped()
            message.header.stamp = scan.header.stamp
            message.header.frame_id = scan.header.frame_id
            message.drive.steering_angle = 0.0
            message.drive.speed = 0.0
            reason = "callback_exception:{}".format(error.__class__.__name__)
        self._drive_publisher.publish(message)
        if reason != self._last_reason:
            if reason == "selected_rightmost_qualifying_gap":
                self.get_logger().info("FTG observation valid")
            else:
                self.get_logger().warn("FTG fail-closed: {}".format(reason))
            self._last_reason = reason


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = Bdevan5FtgFunctionalNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


__all__ = (
    "Bdevan5FtgFunctionalNode",
    "DEFAULT_DRIVE_TOPIC",
    "DEFAULT_SCAN_TOPIC",
    "METHOD_ID",
    "NODE_NAME",
    "main",
)


if __name__ == "__main__":
    main()
