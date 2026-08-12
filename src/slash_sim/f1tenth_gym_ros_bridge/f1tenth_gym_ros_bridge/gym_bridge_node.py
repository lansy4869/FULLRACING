#!/usr/bin/env python3
"""Bridge f1tenth_gym into ROS 2 topics used by battle_fast2 and RViz."""

import math
import os
from pathlib import Path
import time

import gym
import numpy as np
import rclpy
import yaml
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped, Vector3
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from PIL import Image
from rclpy.node import Node
from rclpy.qos import QoSProfile
try:
    from rclpy.qos import DurabilityPolicy, ReliabilityPolicy
except ImportError:  # Foxy names these enums with a QoS prefix.
    from rclpy.qos import QoSDurabilityPolicy as DurabilityPolicy
    from rclpy.qos import QoSReliabilityPolicy as ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from tf2_ros import TransformBroadcaster
from vda_rhp_msgs.msg import ExperimentStatus
from visualization_msgs.msg import Marker

import f110_gym  # noqa: F401 - registers f110-v0 with gym

from f1tenth_gym_ros_bridge.simulation_state import (
    BenchmarkRunGate,
    CommandWatchdog,
    EpisodeEndWarningLatch,
    ExperimentAccumulator,
    RelativeOdomOrigin,
    create_f110_environment,
    drive_command_is_finite,
    full_scan_view,
    racing_scan_view,
    resolve_bridge_vehicle_contract,
    scan_contract_from_environment,
)


def yaw_to_quaternion(yaw):
    half = 0.5 * float(yaw)
    return Quaternion(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half))


class F1TenthGymBridge(Node):
    """Run f1tenth_gym and expose a small ROS graph for planning and RViz."""

    def __init__(self):
        super().__init__("f1tenth_gym_bridge")

        self.declare_parameter("benchmark_mode", False)
        self.benchmark_mode = bool(self.get_parameter("benchmark_mode").value)
        self.declare_parameter("benchmark_hold_until_command", False)
        self.benchmark_hold_until_command = bool(
            self.get_parameter("benchmark_hold_until_command").value
        )
        if self.benchmark_hold_until_command and not self.benchmark_mode:
            raise ValueError(
                "benchmark_hold_until_command requires benchmark_mode=true"
            )
        self.declare_parameter("map_base", "")
        self.declare_parameter("map_ext", ".png")
        self.declare_parameter("centerline_csv", "")
        self.declare_parameter("start_index", 1)
        self.declare_parameter("scan_seed", 12345)
        self.declare_parameter("timestep", 0.01)
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("racing_scan_topic", "/scan_racing")
        self.declare_parameter("drive_topic", "/drive_sim")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("path_topic", "/f1tenth_gym/path")
        self.declare_parameter("centerline_marker_topic", "/f1tenth_gym/centerline_marker")
        self.declare_parameter("car_marker_topic", "/f1tenth_gym/car_marker")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("laser_frame", "laser")
        self.declare_parameter("publish_full_scan", True)
        self.declare_parameter("publish_racing_scan", True)
        self.declare_parameter("racing_half_angle_deg", 90.0)
        self.declare_parameter("racing_beams", 181)
        self.declare_parameter("vehicle_length", 0.50)
        self.declare_parameter("vehicle_width", 0.29)
        self.declare_parameter("vehicle_wheelbase", 0.25)
        self.declare_parameter("vehicle_lf", 0.125)
        self.declare_parameter("vehicle_lr", 0.125)
        self.declare_parameter("laser_x_offset", 0.12)
        self.declare_parameter("vehicle_contract_path", "")
        self.declare_parameter("vehicle_contract_sha256", "")
        self.declare_parameter("auto_reset_on_collision", False)
        self.declare_parameter("map_publish_period", 1.0)
        self.declare_parameter(
            "ground_truth_odom_topic", "/vda_benchmark/ground_truth/odom"
        )
        self.declare_parameter("command_timeout_s", 0.20)
        self.declare_parameter("publish_path", not self.benchmark_mode)
        self.declare_parameter("publish_markers", not self.benchmark_mode)
        self.declare_parameter("publish_map", not self.benchmark_mode)
        self.declare_parameter("path_publish_stride", 1)
        self.declare_parameter("path_max_poses", 2000)

        self.map_base = str(self.get_parameter("map_base").value)
        self.map_ext = str(self.get_parameter("map_ext").value)
        self.centerline_csv = str(self.get_parameter("centerline_csv").value)
        self.timestep = float(self.get_parameter("timestep").value)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.laser_frame = str(self.get_parameter("laser_frame").value)
        self.vehicle_contract = resolve_bridge_vehicle_contract(
            benchmark_mode=self.benchmark_mode,
            vehicle_contract_path=str(
                self.get_parameter("vehicle_contract_path").value
            ),
            vehicle_contract_sha256=str(
                self.get_parameter("vehicle_contract_sha256").value
            ),
            legacy_geometry={
                "length_m": float(self.get_parameter("vehicle_length").value),
                "width_m": float(self.get_parameter("vehicle_width").value),
                "wheelbase_m": float(
                    self.get_parameter("vehicle_wheelbase").value
                ),
                "lf_m": float(self.get_parameter("vehicle_lf").value),
                "lr_m": float(self.get_parameter("vehicle_lr").value),
                "laser_x_offset_m": float(
                    self.get_parameter("laser_x_offset").value
                ),
            },
        )
        self.auto_reset_on_collision = bool(self.get_parameter("auto_reset_on_collision").value)
        self.command_timeout_s = float(self.get_parameter("command_timeout_s").value)
        self.publish_path = bool(self.get_parameter("publish_path").value)
        self.publish_markers = bool(self.get_parameter("publish_markers").value)
        self.publish_map = bool(self.get_parameter("publish_map").value)
        self.path_publish_stride = int(
            self.get_parameter("path_publish_stride").value
        )
        self.path_max_poses = int(self.get_parameter("path_max_poses").value)
        if self.path_publish_stride < 1:
            raise ValueError("path_publish_stride must be at least 1")
        if self.path_max_poses < 1:
            raise ValueError("path_max_poses must be at least 1")
        self.publish_full_scan = bool(self.get_parameter("publish_full_scan").value)
        self.publish_racing_scan = bool(self.get_parameter("publish_racing_scan").value)
        self.racing_half_angle = math.radians(float(self.get_parameter("racing_half_angle_deg").value))
        self.racing_beams = int(self.get_parameter("racing_beams").value)

        self.centerline = self._load_centerline(self.centerline_csv)
        self.start_index = int(self.get_parameter("start_index").value)
        self.scan_seed = int(self.get_parameter("scan_seed").value)
        if self.scan_seed < 0 or self.scan_seed > 0xFFFFFFFF:
            raise ValueError("scan_seed must be in 0..4294967295")
        self.start_pose = self._start_pose_from_centerline(
            self.centerline, self.start_index
        )

        self.env = create_f110_environment(
            gym.make,
            map_base=self.map_base,
            map_ext=self.map_ext,
            num_agents=1,
            timestep=self.timestep,
            vehicle_contract=self.vehicle_contract,
            scan_seed=self.scan_seed,
        )
        self.scan_contract = scan_contract_from_environment(self.env)
        self.scan_contract.validate_racing_window(
            self.racing_half_angle,
            self.racing_beams,
        )
        self.obs, _, self.done, _ = self.env.reset(poses=self.start_pose.copy())
        self.last_drive = np.array([[0.0, 0.0]], dtype=np.float64)
        self.sim_step = 0
        self.episode_stopped = False
        self.episode_end_warning = EpisodeEndWarningLatch()
        self.benchmark_run_gate = BenchmarkRunGate(
            self.benchmark_hold_until_command
        )
        self.wall_start_s = time.monotonic()
        self.command_watchdog = CommandWatchdog(self.command_timeout_s)
        self.experiment = ExperimentAccumulator(self.centerline)
        self.experiment.initialize(
            x_m=float(self.obs["poses_x"][0]),
            y_m=float(self.obs["poses_y"][0]),
            now_s=0.0,
        )
        self.relative_odom_origin = RelativeOdomOrigin(
            x_m=float(self.obs["poses_x"][0]),
            y_m=float(self.obs["poses_y"][0]),
            yaw_rad=float(self.obs["poses_theta"][0]),
        )
        self.last_command_source_sec = 0
        self.last_command_source_nanosec = 0
        self.command_transport_age_valid = False
        self.command_transport_age_ms = 0.0

        best_effort = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self.scan_pub = self.create_publisher(
            LaserScan, str(self.get_parameter("scan_topic").value), best_effort
        )
        self.racing_scan_pub = self.create_publisher(
            LaserScan, str(self.get_parameter("racing_scan_topic").value), best_effort
        )
        self.odom_pub = self.create_publisher(Odometry, str(self.get_parameter("odom_topic").value), 10)
        self.ground_truth_odom_pub = None
        if self.benchmark_mode:
            self.ground_truth_odom_pub = self.create_publisher(
                Odometry,
                str(self.get_parameter("ground_truth_odom_topic").value),
                10,
            )
        self.experiment_status_pub = self.create_publisher(
            ExperimentStatus,
            "/f1tenth_gym/experiment_status",
            10,
        )
        self.map_pub = None
        if self.publish_map:
            self.map_pub = self.create_publisher(
                OccupancyGrid,
                str(self.get_parameter("map_topic").value),
                latched,
            )
        self.path_pub = None
        if self.publish_path:
            self.path_pub = self.create_publisher(
                NavPath,
                str(self.get_parameter("path_topic").value),
                10,
            )
        self.centerline_marker_pub = None
        self.car_marker_pub = None
        if self.publish_markers:
            self.centerline_marker_pub = self.create_publisher(
                Marker,
                str(self.get_parameter("centerline_marker_topic").value),
                latched,
            )
            self.car_marker_pub = self.create_publisher(
                Marker,
                str(self.get_parameter("car_marker_topic").value),
                10,
            )
        requested_drive_topic = str(self.get_parameter("drive_topic").value)
        self.drive_topic = "/drive_sim" if self.benchmark_mode else requested_drive_topic
        self.drive_sub = self.create_subscription(
            AckermannDriveStamped,
            self.drive_topic,
            self._drive_callback,
            10,
        )
        self.tf_broadcaster = TransformBroadcaster(self)

        self.occupancy_grid = None
        if self.publish_map:
            self.occupancy_grid = self._load_occupancy_grid(self.map_base + ".yaml")
        self.path_msg = None
        if self.publish_path:
            self.path_msg = NavPath()
            self.path_msg.header.frame_id = self.map_frame

        self.create_timer(self.timestep, self._step)
        if self.publish_map or self.publish_markers:
            self.create_timer(
                float(self.get_parameter("map_publish_period").value),
                self._publish_static_visuals,
            )
            self._publish_static_visuals()

        self.get_logger().info(
            "f1tenth_gym bridge running: map=%s benchmark=%s drive=%s "
            "scan_seed=%d start_index=%d"
            % (
                self.map_base,
                self.benchmark_mode,
                self.drive_topic,
                self.scan_seed,
                self.start_index,
            )
        )

    def _drive_callback(self, msg):
        receipt_time = self.get_clock().now()
        receipt_wall_s = time.monotonic()
        if not drive_command_is_finite(msg.drive):
            self.get_logger().error(
                "rejected non-finite command before simulator actuation"
            )
            return
        if self.benchmark_run_gate.start():
            self.wall_start_s = receipt_wall_s
        steer = float(np.clip(msg.drive.steering_angle, -math.pi / 4.0, math.pi / 4.0))
        speed = float(np.clip(msg.drive.speed, -1.0, 8.0))
        self.last_drive = np.array([[steer, speed]], dtype=np.float64)
        if self.benchmark_mode:
            self.command_watchdog.update(steer, speed, receipt_wall_s)

        self.last_command_source_sec = int(msg.header.stamp.sec)
        self.last_command_source_nanosec = int(msg.header.stamp.nanosec)
        source_stamp_is_set = (
            self.last_command_source_sec != 0
            or self.last_command_source_nanosec != 0
        )
        source_stamp_ns = (
            self.last_command_source_sec * 1_000_000_000
            + self.last_command_source_nanosec
        )
        transport_age_ns = receipt_time.nanoseconds - source_stamp_ns
        self.command_transport_age_valid = (
            source_stamp_is_set and transport_age_ns >= 0
        )
        if self.command_transport_age_valid:
            self.command_transport_age_ms = transport_age_ns / 1_000_000.0
        else:
            self.command_transport_age_ms = 0.0

    def _step(self):
        step_wall_s = time.monotonic()
        if not self.episode_stopped and self.benchmark_run_gate.started:
            drive = self.last_drive
            if self.benchmark_mode:
                command = self.command_watchdog.command_at(step_wall_s)
                drive = np.array(
                    [[command.steering_rad, command.speed_mps]],
                    dtype=np.float64,
                )
                self.last_drive = drive

            self.obs, _, self.done, _ = self.env.step(drive)
            self.sim_step += 1
            sim_time_s = self.sim_step * self.timestep
            collision = bool(self.obs["collisions"][0])
            self.experiment.update(
                x_m=float(self.obs["poses_x"][0]),
                y_m=float(self.obs["poses_y"][0]),
                collision=collision,
                reset_happened=False,
                now_s=sim_time_s,
            )

            if collision:
                self.last_drive = np.array([[0.0, 0.0]], dtype=np.float64)
                if self.benchmark_mode:
                    self.command_watchdog.update(0.0, 0.0, step_wall_s)

            episode_ended = bool(self.done or collision)
            if self.episode_end_warning.should_report(episode_ended):
                self.get_logger().warn(
                    "gym episode ended: done=%s collision=%s"
                    % (self.done, collision)
                )
            if episode_ended:
                if self.auto_reset_on_collision:
                    self.obs, _, self.done, _ = self.env.reset(
                        poses=self.start_pose.copy()
                    )
                    self.episode_end_warning.reset()
                    self.last_drive = np.array([[0.0, 0.0]], dtype=np.float64)
                    if self.benchmark_mode:
                        self.command_watchdog.update(0.0, 0.0, step_wall_s)
                    self.experiment.update(
                        x_m=float(self.obs["poses_x"][0]),
                        y_m=float(self.obs["poses_y"][0]),
                        collision=False,
                        reset_happened=True,
                        now_s=sim_time_s,
                    )
                    self.relative_odom_origin = RelativeOdomOrigin(
                        x_m=float(self.obs["poses_x"][0]),
                        y_m=float(self.obs["poses_y"][0]),
                        yaw_rad=float(self.obs["poses_theta"][0]),
                    )
                elif collision:
                    self.episode_stopped = True

        if self.episode_stopped:
            self.last_drive = np.array([[0.0, 0.0]], dtype=np.float64)

        stamp = self.get_clock().now().to_msg()
        self._publish_tf(stamp)
        self._publish_odom(stamp)
        self._publish_scans(stamp)
        if self.publish_markers:
            self._publish_car_marker(stamp)
        if (
            self.publish_path
            and not self.episode_stopped
            and self.sim_step % self.path_publish_stride == 0
        ):
            self._publish_path(stamp)
        self._publish_experiment_status(stamp, time.monotonic())

    def _publish_experiment_status(self, stamp, now_wall_s):
        wall_elapsed_s = self.benchmark_run_gate.wall_elapsed_s(
            now_wall_s, self.wall_start_s
        )
        sim_time_s = self.sim_step * self.timestep
        status = ExperimentStatus()
        status.header.stamp = stamp
        status.collision = bool(self.experiment.collision)
        status.collision_count = int(self.experiment.collision_count)
        status.reset_count = int(self.experiment.reset_count)
        status.progress_m = float(self.experiment.progress_m)
        status.lap_count = int(self.experiment.lap_count)
        status.rejected_progress_jump_count = int(
            self.experiment.rejected_progress_jump_count
        )
        status.current_lap_time_s = float(self.experiment.current_lap_time_s)
        status.last_lap_time_s = float(self.experiment.last_lap_time_s)
        status.sim_step = int(self.sim_step)
        status.sim_time_s = float(sim_time_s)
        status.wall_elapsed_s = float(wall_elapsed_s)
        status.real_time_factor = (
            float(sim_time_s / wall_elapsed_s) if wall_elapsed_s > 0.0 else 0.0
        )
        status.last_command_source_stamp.sec = self.last_command_source_sec
        status.last_command_source_stamp.nanosec = self.last_command_source_nanosec
        status.command_transport_age_valid = self.command_transport_age_valid
        status.command_transport_age_ms = float(self.command_transport_age_ms)
        self.experiment_status_pub.publish(status)

    def _publish_scans(self, stamp):
        ranges = self.obs["scans"][0]
        full_view = full_scan_view(self.scan_contract, ranges)

        if self.publish_full_scan:
            msg = self._make_scan_msg(full_view, stamp)
            self.scan_pub.publish(msg)

        if self.publish_racing_scan:
            racing_view = racing_scan_view(
                self.scan_contract,
                ranges,
                half_angle_rad=self.racing_half_angle,
                racing_beams=self.racing_beams,
            )
            racing_msg = self._make_scan_msg(racing_view, stamp)
            self.racing_scan_pub.publish(racing_msg)

    def _make_scan_msg(self, view, stamp):
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = self.laser_frame
        msg.angle_min = float(view.angle_min_rad)
        msg.angle_increment = float(view.angle_increment_rad)
        msg.angle_max = float(view.angle_max_rad)
        msg.time_increment = 0.0
        msg.scan_time = float(self.timestep)
        msg.range_min = 0.0
        msg.range_max = float(view.max_range_m)
        msg.ranges = list(view.ranges)
        return msg

    def _publish_odom(self, stamp):
        x = float(self.obs["poses_x"][0])
        y = float(self.obs["poses_y"][0])
        yaw = float(self.obs["poses_theta"][0])
        if self.benchmark_mode:
            relative = self.relative_odom_origin.to_relative(x, y, yaw)
            odom = self._make_odom(
                stamp,
                "odom",
                relative.x_m,
                relative.y_m,
                relative.yaw_rad,
            )
        else:
            odom = self._make_odom(stamp, self.map_frame, x, y, yaw)
        self.odom_pub.publish(odom)

        if self.ground_truth_odom_pub is not None:
            ground_truth = self._make_odom(stamp, "map", x, y, yaw)
            self.ground_truth_odom_pub.publish(ground_truth)

    def _make_odom(self, stamp, frame_id, x, y, yaw):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = frame_id
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.orientation = yaw_to_quaternion(yaw)
        odom.twist.twist.linear.x = float(self.obs["linear_vels_x"][0])
        odom.twist.twist.linear.y = float(self.obs["linear_vels_y"][0])
        odom.twist.twist.angular.z = float(self.obs["ang_vels_z"][0])
        return odom

    def _publish_tf(self, stamp):
        x = float(self.obs["poses_x"][0])
        y = float(self.obs["poses_y"][0])
        yaw = float(self.obs["poses_theta"][0])
        base_frame = self.map_frame
        if self.benchmark_mode:
            relative = self.relative_odom_origin.to_relative(x, y, yaw)
            x = relative.x_m
            y = relative.y_m
            yaw = relative.yaw_rad
            base_frame = "odom"

        base_tf = TransformStamped()
        base_tf.header.stamp = stamp
        base_tf.header.frame_id = base_frame
        base_tf.child_frame_id = self.base_frame
        base_tf.transform.translation = Vector3(x=x, y=y, z=0.0)
        base_tf.transform.rotation = yaw_to_quaternion(yaw)

        laser_tf = TransformStamped()
        laser_tf.header.stamp = stamp
        laser_tf.header.frame_id = self.base_frame
        laser_tf.child_frame_id = self.laser_frame
        laser_tf.transform.translation = Vector3(
            x=self.vehicle_contract.lidar_dist_m,
            y=0.0,
            z=0.10,
        )
        laser_tf.transform.rotation = yaw_to_quaternion(0.0)
        self.tf_broadcaster.sendTransform([base_tf, laser_tf])

    def _publish_car_marker(self, stamp):
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.base_frame
        marker.ns = "f1tenth_gym"
        marker.id = 1
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.05
        marker.pose.orientation = yaw_to_quaternion(0.0)
        marker.scale.x = self.vehicle_contract.length_m
        marker.scale.y = self.vehicle_contract.width_m
        marker.scale.z = 0.10
        marker.color = ColorRGBA(r=0.1, g=0.45, b=1.0, a=0.85)
        self.car_marker_pub.publish(marker)

    def _publish_path(self, stamp):
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self.map_frame
        pose.pose.position.x = float(self.obs["poses_x"][0])
        pose.pose.position.y = float(self.obs["poses_y"][0])
        pose.pose.orientation = yaw_to_quaternion(float(self.obs["poses_theta"][0]))
        self.path_msg.header.stamp = stamp
        self.path_msg.poses.append(pose)
        if len(self.path_msg.poses) > self.path_max_poses:
            self.path_msg.poses = self.path_msg.poses[-self.path_max_poses :]
        self.path_pub.publish(self.path_msg)

    def _publish_static_visuals(self):
        stamp = self.get_clock().now().to_msg()
        if self.map_pub is not None:
            self.occupancy_grid.header.stamp = stamp
            self.map_pub.publish(self.occupancy_grid)
        if self.centerline_marker_pub is not None:
            self.centerline_marker_pub.publish(self._centerline_marker(stamp))

    def _centerline_marker(self, stamp):
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.map_frame
        marker.ns = "f1tenth_gym"
        marker.id = 2
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.08
        marker.color = ColorRGBA(r=0.05, g=0.95, b=0.25, a=0.95)
        marker.points = [Point(x=float(p[0]), y=float(p[1]), z=0.03) for p in self.centerline[:, :2]]
        return marker

    def _load_occupancy_grid(self, yaml_path):
        with open(yaml_path, "r", encoding="utf-8") as stream:
            metadata = yaml.safe_load(stream)

        image_path = metadata["image"]
        if not os.path.isabs(image_path):
            image_path = str(Path(yaml_path).parent / image_path)
        image = Image.open(image_path).convert("L")
        pixels = np.asarray(image, dtype=np.float32)
        pixels = np.flipud(pixels)

        negate = int(metadata.get("negate", 0))
        occupied_thresh = float(metadata.get("occupied_thresh", 0.65))
        free_thresh = float(metadata.get("free_thresh", 0.196))
        if negate:
            occ_prob = pixels / 255.0
        else:
            occ_prob = (255.0 - pixels) / 255.0

        data = np.full(occ_prob.shape, -1, dtype=np.int8)
        data[occ_prob > occupied_thresh] = 100
        data[occ_prob < free_thresh] = 0

        grid = OccupancyGrid()
        grid.header.frame_id = self.map_frame
        grid.info.resolution = float(metadata["resolution"])
        grid.info.width = int(pixels.shape[1])
        grid.info.height = int(pixels.shape[0])
        origin = metadata["origin"]
        grid.info.origin.position.x = float(origin[0])
        grid.info.origin.position.y = float(origin[1])
        grid.info.origin.orientation.w = 1.0
        grid.data = [int(v) for v in data.reshape(-1)]
        return grid

    @staticmethod
    def _load_centerline(centerline_csv):
        centerline = np.loadtxt(centerline_csv, delimiter=",", comments="#")
        if centerline.ndim != 2 or centerline.shape[1] < 2:
            raise ValueError("centerline CSV must contain at least x,y columns")
        return centerline

    @staticmethod
    def _start_pose_from_centerline(centerline, start_index):
        idx = int(start_index) % len(centerline)
        nxt = (idx + 1) % len(centerline)
        x, y = centerline[idx, :2]
        nx, ny = centerline[nxt, :2]
        yaw = math.atan2(float(ny - y), float(nx - x))
        return np.array([[float(x), float(y), float(yaw)]], dtype=np.float64)


def main(args=None):
    rclpy.init(args=args)
    node = F1TenthGymBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
