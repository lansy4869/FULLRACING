#!/usr/bin/env python3
"""Publish a current-frame conservative control scan for v9 hardware use."""

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import UInt32

from .hardware_scan_pool_core import conservative_angular_min_pool


class HardwareScanPool(Node):
    def __init__(self):
        super().__init__("fullracing_hardware_scan_pool")
        self.declare_parameter("input_topic", "/scan_raw")
        self.declare_parameter("output_topic", "/scan_control_hw")
        self.declare_parameter("radius_bins", 1)
        self.declare_parameter("wraparound", True)

        self._radius_bins = int(self.get_parameter("radius_bins").value)
        self._wraparound = bool(self.get_parameter("wraparound").value)
        # Validate configuration before accepting evidence.
        conservative_angular_min_pool(
            (),
            radius_bins=self._radius_bins,
            wraparound=self._wraparound,
        )
        self._publisher = self.create_publisher(
            LaserScan,
            str(self.get_parameter("output_topic").value),
            qos_profile_sensor_data,
        )
        self._changed_count_publisher = self.create_publisher(
            UInt32,
            "/v5_hw/scan_angular_pool_changed_count",
            10,
        )
        self.create_subscription(
            LaserScan,
            str(self.get_parameter("input_topic").value),
            self._callback,
            qos_profile_sensor_data,
        )
        self.get_logger().warn(
            "hardware current-frame angular min-pool active: "
            "radius=%d bin(s), wraparound=%s"
            % (self._radius_bins, self._wraparound)
        )

    def _callback(self, msg):
        pooled_ranges, changed_count = conservative_angular_min_pool(
            msg.ranges,
            radius_bins=self._radius_bins,
            wraparound=self._wraparound,
        )
        output = LaserScan()
        output.header = msg.header
        output.angle_min = msg.angle_min
        output.angle_max = msg.angle_max
        output.angle_increment = msg.angle_increment
        output.time_increment = msg.time_increment
        output.scan_time = msg.scan_time
        output.range_min = msg.range_min
        output.range_max = msg.range_max
        output.ranges = pooled_ranges
        output.intensities = list(msg.intensities)
        self._publisher.publish(output)

        count_message = UInt32()
        count_message.data = int(changed_count)
        self._changed_count_publisher.publish(count_message)


def main(args=None):
    rclpy.init(args=args)
    node = HardwareScanPool()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
