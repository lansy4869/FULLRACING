#!/usr/bin/env python3
"""ROS 2 node publishing global raceline and speed advisor state."""

import math

import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray

try:
    from .global_raceline_advisor import (
        load_global_trajectory,
        project_pose_to_reference,
        state_to_array,
    )
except ImportError:
    from global_raceline_advisor import (
        load_global_trajectory,
        project_pose_to_reference,
        state_to_array,
    )


def yaw_to_quaternion(yaw):
    half = 0.5 * float(yaw)
    return Quaternion(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half))


class GlobalRacelineAdvisorNode(Node):
    def __init__(self):
        super().__init__("global_raceline_advisor")
        self.declare_parameter("trajectory_csv", "")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("state_topic", "/global_raceline_advisor/state")
        self.declare_parameter("reference_topic", "/global_raceline_advisor/reference")
        self.declare_parameter("speed_state_topic", "/global_speed_advisor/state")
        self.declare_parameter("path_topic", "/global_raceline_advisor/path")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("lookahead_base_m", 2.0)
        self.declare_parameter("lookahead_time_s", 0.6)
        self.declare_parameter("speed_preview_base_m", 4.0)
        self.declare_parameter("speed_preview_time_s", 1.0)

        csv_path = str(self.get_parameter("trajectory_csv").value)
        if not csv_path:
            raise ValueError("trajectory_csv is required")
        self.trajectory = load_global_trajectory(csv_path)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.lookahead_base = float(self.get_parameter("lookahead_base_m").value)
        self.lookahead_time = float(self.get_parameter("lookahead_time_s").value)
        self.speed_preview_base = float(self.get_parameter("speed_preview_base_m").value)
        self.speed_preview_time = float(self.get_parameter("speed_preview_time_s").value)

        self.state_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("state_topic").value), 10
        )
        self.reference_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("reference_topic").value), 10
        )
        self.speed_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("speed_state_topic").value), 10
        )
        path_qos = QoSProfile(depth=1)
        path_qos.reliability = ReliabilityPolicy.RELIABLE
        path_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.path_pub = self.create_publisher(
            Path, str(self.get_parameter("path_topic").value), path_qos
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self.odom_callback,
            10,
        )
        self.publish_path()
        self.create_timer(1.0, self.publish_path)
        self.get_logger().info(
            "global raceline advisor loaded %d points from %s"
            % (len(self.trajectory["s"]), csv_path)
        )

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y, yaw in zip(
            self.trajectory["x"], self.trajectory["y"], self.trajectory["yaw"]
        ):
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation = yaw_to_quaternion(float(yaw))
            msg.poses.append(pose)
        self.path_pub.publish(msg)

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y))
        cosy_cosp = 1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z))
        yaw = math.atan2(siny_cosp, cosy_cosp)
        speed = math.hypot(
            float(msg.twist.twist.linear.x),
            float(msg.twist.twist.linear.y),
        )
        lookahead = self.lookahead_base + self.lookahead_time * max(speed, 0.0)
        speed_preview = self.speed_preview_base + self.speed_preview_time * max(speed, 0.0)
        state = project_pose_to_reference(
            self.trajectory,
            x=float(msg.pose.pose.position.x),
            y=float(msg.pose.pose.position.y),
            yaw=yaw,
            speed=speed,
            lookahead_s=lookahead,
            speed_preview_s=speed_preview,
        )
        out = Float32MultiArray()
        out.data = state_to_array(state, stamp_age=0.0)
        self.state_pub.publish(out)
        self.reference_pub.publish(out)

        speed_msg = Float32MultiArray()
        speed_msg.data = [
            1.0 if state.valid else 0.0,
            float(state.current_s),
            float(state.reference_speed),
            float(state.braking_flag),
            float(state.reference_curvature),
            float(state.confidence),
        ]
        self.speed_pub.publish(speed_msg)


def main(args=None):
    rclpy.init(args=args)
    node = GlobalRacelineAdvisorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
