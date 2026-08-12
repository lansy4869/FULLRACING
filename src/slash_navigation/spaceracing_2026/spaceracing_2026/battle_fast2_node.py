#! /usr/bin/env python3
#coding=utf-8

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
import math
import numpy as np
import csv
from scipy.ndimage import distance_transform_edt
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, PoseStamped
from builtin_interfaces.msg import Duration
from std_msgs.msg import Float32
from std_msgs.msg import Float32MultiArray
import copy
from collections import deque

try:
    from .local_racing_line import LocalRacingLineAdvisor, RacingLineResult
except ImportError:
    from local_racing_line import LocalRacingLineAdvisor, RacingLineResult

try:
    from .reachability_core import ReachabilityConfig, select_reachable_gap
except ImportError:
    from reachability_core import ReachabilityConfig, select_reachable_gap

try:
    from .hybrid_recovery import (
        HybridRecoveryConfig,
        HybridRecoveryDecision,
        select_hybrid_recovery,
    )
except ImportError:
    from hybrid_recovery import (
        HybridRecoveryConfig,
        HybridRecoveryDecision,
        select_hybrid_recovery,
    )

try:
    from .advisor_candidate_scoring import (
        AdvisorSnapshot,
        Candidate,
        GuidedCandidateConfig,
        filter_candidates_by_safe_gap,
        filter_guided_candidates_against_base,
        generate_guided_candidates,
        select_advisor_candidate,
        soft_deadzone,
    )
except ImportError:
    from advisor_candidate_scoring import (
        AdvisorSnapshot,
        Candidate,
        GuidedCandidateConfig,
        filter_candidates_by_safe_gap,
        filter_guided_candidates_against_base,
        generate_guided_candidates,
        select_advisor_candidate,
        soft_deadzone,
    )

try:
    from .global_raceline_advisor import load_global_trajectory, preview_points_for_pose
except ImportError:
    from global_raceline_advisor import load_global_trajectory, preview_points_for_pose

try:
    from .raceline_guided_local_planner import (
        ClosedRaceline,
        MapDistanceField,
        PlannerConfig as RacelineLocalPlannerConfig,
        RacelineGuidedLocalPlanner,
        RejectionReason,
    )
except ImportError:
    from raceline_guided_local_planner import (
        ClosedRaceline,
        MapDistanceField,
        PlannerConfig as RacelineLocalPlannerConfig,
        RacelineGuidedLocalPlanner,
        RejectionReason,
    )

try:
    from .adaptive_speed_scheduler import (
        AdaptiveSpeedConfig,
        AdaptiveSpeedScheduler,
        DirectionClearanceEnvelope,
        StabilityMetrics,
        committed_trajectory_distance,
        dynamic_direction_half_angle,
        rollout_candidate_trajectory,
    )
except ImportError:
    from adaptive_speed_scheduler import (
        AdaptiveSpeedConfig,
        AdaptiveSpeedScheduler,
        DirectionClearanceEnvelope,
        StabilityMetrics,
        committed_trajectory_distance,
        dynamic_direction_half_angle,
        rollout_candidate_trajectory,
    )

# === 【AC-ARPS】自适应保形 Ackermann 残差预测安全层（残差式预测安全过滤器）===
try:
    from .ac_arps_ros import (
        declare_shield_parameters,
        build_shield_from_parameters,
        make_shield_debug_msg,
    )
except ImportError:
    from ac_arps_ros import (
        declare_shield_parameters,
        build_shield_from_parameters,
        make_shield_debug_msg,
    )

# === 保持原代码的常量定义不变 ===
DIR_DETECT_THRESHOLD = 2.5 # 方向探测距离,用于方向判断
OBS_DETECT_THRESHOLD = 5.0 # 障碍探测距离,用于障碍物判断

MAX_SPEED_RATE = 2.0

THRESHOLD_obs = 0.5
THRESHOLD_TURN = 0.5 # 转弯阈值
START_ANGLE = -60
END_ANGLE = 60
MIN_OBS_SPEED = 0.5

class BattleVehicleNode(Node):
    def __init__(self):
        super().__init__('wall_following2')
        
        # === 【新增】实车参数声明 (参考 battle_fast2_node.py) ===
        # 默认值保持你代码里的原样，但现在可以在 launch 文件里改了
        self.declare_parameter('scan_topic', '/scan')
        # Fail-safe package default.  Vehicle actuation requires an explicit,
        # separately guarded bridge; direct ros2 run remains shadow-only.
        self.declare_parameter('drive_topic', '/drive_vda_shadow')
        self.declare_parameter('marker_topic', '/arrow_marker_02')
        self.declare_parameter('debug_scan_topic', '/front_scan_02')
        self.declare_parameter('front_clearance_topic', '/battle_fast2/front_clearance_m')
        self.declare_parameter('risk_min_margin_topic', '/battle_fast2/risk_min_margin_m')
        self.declare_parameter('reactive_speed_limit_topic', '/battle_fast2/reactive_speed_limit_mps')
        self.declare_parameter('base_speed_scale', 1.5)
        self.declare_parameter('command_speed_limit', 5.0)
        self.declare_parameter('command_steering_limit', 0.0)
        self.declare_parameter('shield_use_measured_speed', True)
        self.declare_parameter('shield_scan_topic', '/scan')
        self.declare_parameter('shield_odom_topic', '/odom')
        self.declare_parameter('shield_marker_topic', '/battle_fast2/ac_arps_markers')
        self.declare_parameter('shield_speed_filter_alpha', 0.35)
        self.declare_parameter('shield_state_timeout', 0.25)
        self.declare_parameter('shield_reset_position_jump', 1.0)
        self.declare_parameter('racing_line_enabled', False)
        self.declare_parameter('racing_line_strength', 0.35)
        self.declare_parameter('racing_line_min_confidence', 0.55)
        self.declare_parameter('racing_line_min_wall_clearance', 0.55)
        self.declare_parameter('racing_line_max_lateral_bias', 0.25)
        self.declare_parameter('racing_line_preview_distance', 2.4)
        self.declare_parameter('racing_line_smoothing', 0.78)
        # —— 赛车线层可调参数（spec §4），均可由 launch / yaml 覆盖 ——
        # 曲率进入/退出/直道阈值（1/m）：右弯 κ<0、左弯 κ>0。
        self.declare_parameter('racing_curve_enter_threshold', 0.010)
        self.declare_parameter('racing_curve_exit_threshold', 0.0045)
        self.declare_parameter('racing_straight_curvature_threshold', 0.0055)
        # near/mid/far 三段前视曲率探针距离（m）。
        self.declare_parameter('racing_near_lookahead', 3.0)
        self.declare_parameter('racing_mid_lookahead', 7.0)
        self.declare_parameter('racing_far_lookahead', 12.0)
        # 外—内—外各阶段横向偏置（占可用半宽的比例 0~1，比固定角度更随速度/宽度自适应）。
        self.declare_parameter('racing_setup_bias_fraction', 0.65)
        self.declare_parameter('racing_apex_bias_fraction', 0.70)
        self.declare_parameter('racing_exit_bias_fraction', 0.55)
        # 横向目标单帧最大变化量（m）与状态最小持续帧数。
        self.declare_parameter('racing_max_bias_step', 0.09)
        self.declare_parameter('racing_state_min_frames', 16)
        # 障碍优先级：前方近障距离阈值（m），小于此立即回退原算法。
        self.declare_parameter('racing_obstacle_front_distance', 1.2)
        # 边距/曲率滤波/限速参数。
        self.declare_parameter('racing_boundary_margin', 0.55)  # 别名，与 min_wall_clearance 同义
        self.declare_parameter('racing_curvature_filter_alpha', 0.5)
        self.declare_parameter('racing_curvature_speed_enable', True)
        self.declare_parameter('racing_max_lateral_accel', 4.5)
        self.declare_parameter('racing_speed_margin_gain', 0.0)
        self.declare_parameter('racing_min_forward_visibility', 2.0)
        self.declare_parameter('racing_debug', False)
        self.declare_parameter('global_raceline_advisor_enabled', False)
        self.declare_parameter('minimum_time_speed_advisor_enabled', False)
        self.declare_parameter('mpc_advisor_enabled', False)
        self.declare_parameter('advisor_candidate_scoring_enabled', False)
        self.declare_parameter('global_raceline_state_topic', '/global_raceline_advisor/state')
        self.declare_parameter('global_speed_state_topic', '/global_speed_advisor/state')
        self.declare_parameter('advisor_state_timeout', 0.25)
        self.declare_parameter('candidate_switch_hysteresis', 0.20)
        self.declare_parameter('minimum_candidate_hold_time', 0.25)
        self.declare_parameter('candidate_lateral_deadband', 0.10)
        self.declare_parameter('candidate_prediction_lookahead', 2.5)
        self.declare_parameter('advisor_reference_candidate_enabled', False)
        self.declare_parameter('advisor_reference_candidate_min_clearance', 0.45)
        self.declare_parameter('advisor_guided_candidate_enabled', False)
        self.declare_parameter('advisor_global_trajectory_csv', '')
        self.declare_parameter('advisor_guided_lookaheads_csv', '2.5,4.0,5.5,7.0')
        self.declare_parameter('advisor_guided_lateral_offsets_csv', '-0.10,-0.05,0.0,0.05,0.10')
        self.declare_parameter('advisor_guided_min_clearance', 0.43)
        self.declare_parameter('advisor_guided_progress_margin', 0.04)
        self.declare_parameter('advisor_guided_length_margin', 0.015)
        self.declare_parameter('advisor_guided_allowed_rate_margin', 0.12)
        self.declare_parameter('advisor_guided_allowed_jerk_margin', 1.2)
        self.declare_parameter('advisor_guided_max_angle_delta', 0.06)
        self.declare_parameter('advisor_steering_rate_limit', 0.0)
        self.declare_parameter('advisor_rate_limit_curvature_threshold', 0.18)
        self.declare_parameter('advisor_steering_deadband', 0.0)
        self.declare_parameter('racing_global_centerline_csv', '')
        self.declare_parameter('racing_global_enabled', False)
        self.declare_parameter('racing_global_lateral_bias', 0.24)
        self.declare_parameter('racing_global_prepare_distance', 8.0)
        self.declare_parameter('racing_global_lookahead', 3.2)
        self.declare_parameter('racing_line_debug_topic', '/battle_fast2/racing_line_debug')
        self.declare_parameter('racing_line_marker_topic', '/battle_fast2/racing_line_markers')
        # Minimum-curvature local trajectory planner. Disabled preserves the frozen A5 path.
        self.declare_parameter('raceline_local_planner_enabled', False)
        self.declare_parameter(
            'raceline_local_trajectory_csv',
            '',
        )
        self.declare_parameter('raceline_candidate_lookaheads_csv', '2.0,3.5,5.0,7.0')
        self.declare_parameter('raceline_candidate_offsets_csv', '-0.16,-0.08,0.0,0.08,0.16')
        self.declare_parameter('raceline_min_footprint_clearance', 0.43)
        self.declare_parameter('raceline_footprint_uncertainty_margin', 0.12)
        self.declare_parameter('raceline_trajectory_ds', 0.10)
        self.declare_parameter('raceline_max_steering_angle', 0.42)
        self.declare_parameter('raceline_max_steering_rate', 10.0)
        self.declare_parameter('raceline_max_curvature_rate', 3.0)
        self.declare_parameter('raceline_max_lateral_accel', 8.0)
        self.declare_parameter('raceline_commit_time', 0.40)
        self.declare_parameter('raceline_switch_confirm_frames', 4)
        self.declare_parameter('raceline_switch_min_interval', 0.20)
        self.declare_parameter('raceline_switch_cost_improvement', 0.08)
        self.declare_parameter('raceline_trajectory_max_lateral_error', 0.12)
        self.declare_parameter('raceline_fallback_enabled', True)
        self.declare_parameter('raceline_controller_lookahead_base', 0.80)
        self.declare_parameter('raceline_controller_lookahead_gain', 0.22)
        self.declare_parameter('raceline_steering_rate_limit', 1.40)
        self.declare_parameter('raceline_steering_jerk_limit', 18.0)
        self.declare_parameter('raceline_map_topic', '/map')
        self.declare_parameter('raceline_odom_timeout', 0.25)
        self.declare_parameter('raceline_scan_timeout', 0.25)
        self.declare_parameter('raceline_projection_max_distance', 2.5)
        self.declare_parameter('raceline_cost_reference_weight', 5.0)
        self.declare_parameter('raceline_cost_heading_weight', 1.0)
        self.declare_parameter('raceline_cost_curvature_weight', 0.12)
        self.declare_parameter('raceline_cost_curvature_rate_weight', 0.03)
        self.declare_parameter('raceline_cost_clearance_weight', 0.08)
        self.declare_parameter('raceline_cost_progress_weight', 0.02)
        self.declare_parameter('raceline_cost_switch_weight', 0.12)
        self.declare_parameter('adaptive_speed_enabled', False)
        self.declare_parameter('adaptive_passthrough_ceiling_enabled', False)
        self.declare_parameter('adaptive_speed_debug_topic', '/battle_fast2/adaptive_speed_debug')
        self.declare_parameter('adaptive_recovery_enabled', False)
        self.declare_parameter('adaptive_recovery_max_speed', 1.20)
        self.declare_parameter('adaptive_recovery_min_clearance', 0.05)
        self.declare_parameter('adaptive_recovery_max_steering_rate', 1.40)
        self.declare_parameter('adaptive_recovery_steering_ready_tolerance', 0.03)
        self.declare_parameter('adaptive_primary_fallback_enabled', True)
        self.declare_parameter('adaptive_primary_fallback_max_speed', 1.20)
        self.declare_parameter('adaptive_primary_fallback_min_clearance', 0.05)
        self.declare_parameter('adaptive_primary_fallback_min_front_clearance', 0.45)
        self.declare_parameter('adaptive_alternative_clearance_improvement', 0.05)
        self.declare_parameter('adaptive_recovery_scan_stride', 1)
        self.declare_parameter('hard_speed_limit', 5.0)
        self.declare_parameter('nominal_straight_speed', 5.0)
        self.declare_parameter('minimum_speed', 2.5)
        self.declare_parameter('preview_base_distance', 2.0)
        self.declare_parameter('preview_time', 1.2)
        self.declare_parameter('preview_min_distance', 5.0)
        self.declare_parameter('preview_max_distance', 12.0)
        self.declare_parameter('lateral_accel_limit', 6.0)
        self.declare_parameter('lateral_accel_hard_limit', 7.5)
        self.declare_parameter('clearance_hard', 0.43)
        self.declare_parameter('clearance_free', 0.75)
        self.declare_parameter('clearance_speed_min', 3.0)
        self.declare_parameter('safe_deceleration', 5.0)
        self.declare_parameter('emergency_deceleration', 7.0)
        self.declare_parameter('stopping_margin', 0.8)
        self.declare_parameter('control_delay', 0.10)
        self.declare_parameter('max_acceleration', 3.0)
        self.declare_parameter('max_deceleration', 5.0)
        self.declare_parameter('exit_acceleration', 3.5)
        self.declare_parameter('front_clearance_half_angle_deg', 6.0)
        self.declare_parameter('dynamic_front_clearance_cone_enabled', False)
        self.declare_parameter('dynamic_front_clearance_base_half_angle_deg', 6.0)
        self.declare_parameter('dynamic_front_clearance_min_half_angle_deg', 6.0)
        self.declare_parameter('dynamic_front_clearance_max_half_angle_deg', 14.0)
        self.declare_parameter('dynamic_front_clearance_k_delta_deg_per_rad', 600.162)
        self.declare_parameter('dynamic_front_clearance_k_rate_deg_per_radps', 4.433)
        self.declare_parameter('direction_clearance_envelope_enabled', False)
        self.declare_parameter('direction_clearance_envelope_window_s', 0.20)
        self.declare_parameter('direction_clearance_corridor_gate_enabled', False)
        self.declare_parameter('direction_clearance_swept_path_gate_enabled', False)
        self.declare_parameter('direction_clearance_swept_path_full_scan_enabled', False)
        self.declare_parameter('stability_steering_rate_soft', 0.8)
        self.declare_parameter('stability_steering_jerk_soft', 35.0)
        self.declare_parameter('stability_direction_change_soft', 1.0)
        self.declare_parameter('stability_candidate_switch_soft', 1.0)
        self.declare_parameter('use_reachability_core', True)
        self.declare_parameter('reachability_fallback_to_original', False)
        self.declare_parameter('reachability_max_speed', 2.5)
        self.declare_parameter('reachability_min_speed', 0.35)
        self.declare_parameter('reachability_wheelbase', 0.33)
        self.declare_parameter('reachability_vehicle_width', 0.29)
        self.declare_parameter('reachability_front_overhang', 0.20)
        self.declare_parameter('reachability_rear_overhang', 0.35)
        self.declare_parameter('reachability_horizon', 2.5)
        self.declare_parameter('reachability_max_steer', math.pi / 4.0)
        self.declare_parameter('reachability_steer_samples', 41)
        self.declare_parameter('reachability_base_margin', 0.16)
        self.declare_parameter('reachability_system_delay', 0.16)
        self.declare_parameter('reachability_max_brake_accel', 2.5)
        self.declare_parameter('reachability_max_lateral_accel', 4.5)
        self.declare_parameter('reachability_unknown_weight', 2.0)
        self.declare_parameter('reachability_range_max', 12.0)
        # 【AC-ARPS】声明 shield_* 全套参数（车辆几何/预测/分级介入/保形/TTC/模式）
        declare_shield_parameters(self)

        scan_topic = self.get_parameter('scan_topic').value
        drive_topic = self.get_parameter('drive_topic').value
        marker_topic = self.get_parameter('marker_topic').value
        debug_scan_topic = self.get_parameter('debug_scan_topic').value
        front_clearance_topic = self.get_parameter('front_clearance_topic').value
        risk_min_margin_topic = self.get_parameter('risk_min_margin_topic').value
        reactive_speed_limit_topic = self.get_parameter('reactive_speed_limit_topic').value
        self.base_speed_scale = float(self.get_parameter('base_speed_scale').value)
        self.command_speed_limit = float(self.get_parameter('command_speed_limit').value)
        self.command_steering_limit = float(
            self.get_parameter('command_steering_limit').value
        )
        self.shield_use_measured_speed = bool(self.get_parameter('shield_use_measured_speed').value)
        shield_scan_topic = self.get_parameter('shield_scan_topic').value
        shield_odom_topic = self.get_parameter('shield_odom_topic').value
        shield_marker_topic = self.get_parameter('shield_marker_topic').value
        self.shield_speed_filter_alpha = float(
            np.clip(float(self.get_parameter('shield_speed_filter_alpha').value), 0.0, 1.0)
        )
        self.shield_state_timeout = float(self.get_parameter('shield_state_timeout').value)
        self.shield_reset_position_jump = float(self.get_parameter('shield_reset_position_jump').value)
        racing_line_debug_topic = self.get_parameter('racing_line_debug_topic').value
        racing_line_marker_topic = self.get_parameter('racing_line_marker_topic').value
        adaptive_speed_debug_topic = self.get_parameter('adaptive_speed_debug_topic').value
        self.raceline_local_planner_enabled = bool(
            self.get_parameter('raceline_local_planner_enabled').value
        )
        self.raceline_local_trajectory_csv = str(
            self.get_parameter('raceline_local_trajectory_csv').value
        )
        self.raceline_fallback_enabled = bool(
            self.get_parameter('raceline_fallback_enabled').value
        )
        self.raceline_scan_timeout = float(
            self.get_parameter('raceline_scan_timeout').value
        )
        self.raceline_local_config = RacelineLocalPlannerConfig(
            enabled=self.raceline_local_planner_enabled,
            wheelbase=0.25,
            vehicle_length=0.50,
            vehicle_width=0.29,
            laser_x_offset=0.12,
            lookaheads=self.parse_float_csv(
                self.get_parameter('raceline_candidate_lookaheads_csv').value,
                (2.0, 3.5, 5.0, 7.0),
            ),
            offsets=self.parse_float_csv(
                self.get_parameter('raceline_candidate_offsets_csv').value,
                (-0.16, -0.08, 0.0, 0.08, 0.16),
            ),
            min_footprint_clearance=float(
                self.get_parameter('raceline_min_footprint_clearance').value
            ),
            footprint_uncertainty_margin=float(
                self.get_parameter('raceline_footprint_uncertainty_margin').value
            ),
            trajectory_ds=float(self.get_parameter('raceline_trajectory_ds').value),
            max_steering_angle=float(
                self.get_parameter('raceline_max_steering_angle').value
            ),
            max_steering_rate=float(
                self.get_parameter('raceline_max_steering_rate').value
            ),
            max_curvature_rate=float(
                self.get_parameter('raceline_max_curvature_rate').value
            ),
            max_lateral_accel=float(
                self.get_parameter('raceline_max_lateral_accel').value
            ),
            odom_timeout_s=float(self.get_parameter('raceline_odom_timeout').value),
            projection_max_distance=float(
                self.get_parameter('raceline_projection_max_distance').value
            ),
            commit_time_s=float(self.get_parameter('raceline_commit_time').value),
            switch_confirm_frames=int(
                self.get_parameter('raceline_switch_confirm_frames').value
            ),
            switch_min_interval_s=float(
                self.get_parameter('raceline_switch_min_interval').value
            ),
            switch_cost_improvement=float(
                self.get_parameter('raceline_switch_cost_improvement').value
            ),
            trajectory_max_lateral_error_m=float(
                self.get_parameter('raceline_trajectory_max_lateral_error').value
            ),
            controller_lookahead_base=float(
                self.get_parameter('raceline_controller_lookahead_base').value
            ),
            controller_lookahead_gain=float(
                self.get_parameter('raceline_controller_lookahead_gain').value
            ),
            steering_rate_limit=float(
                self.get_parameter('raceline_steering_rate_limit').value
            ),
            steering_jerk_limit=float(
                self.get_parameter('raceline_steering_jerk_limit').value
            ),
            cost_reference_weight=float(
                self.get_parameter('raceline_cost_reference_weight').value
            ),
            cost_heading_weight=float(
                self.get_parameter('raceline_cost_heading_weight').value
            ),
            cost_curvature_weight=float(
                self.get_parameter('raceline_cost_curvature_weight').value
            ),
            cost_curvature_rate_weight=float(
                self.get_parameter('raceline_cost_curvature_rate_weight').value
            ),
            cost_clearance_weight=float(
                self.get_parameter('raceline_cost_clearance_weight').value
            ),
            cost_progress_weight=float(
                self.get_parameter('raceline_cost_progress_weight').value
            ),
            cost_switch_weight=float(
                self.get_parameter('raceline_cost_switch_weight').value
            ),
        )
        self.raceline_local_planner = self.load_raceline_local_planner()
        self.raceline_map_field = None
        self.raceline_map_frame = 'map'
        self.racing_line_enabled = bool(self.get_parameter('racing_line_enabled').value)
        self.racing_line_advisor = LocalRacingLineAdvisor(
            enabled=self.racing_line_enabled,
            strength=float(self.get_parameter('racing_line_strength').value),
            min_confidence=float(self.get_parameter('racing_line_min_confidence').value),
            min_wall_clearance=float(self.get_parameter('racing_line_min_wall_clearance').value),
            max_lateral_bias=float(self.get_parameter('racing_line_max_lateral_bias').value),
            preview_distance=float(self.get_parameter('racing_line_preview_distance').value),
            smoothing=float(self.get_parameter('racing_line_smoothing').value),
            entry_curvature_threshold=float(
                self.get_parameter('racing_curve_enter_threshold').value),
            exit_curvature_threshold=float(
                self.get_parameter('racing_curve_exit_threshold').value),
            straight_curvature_threshold=float(
                self.get_parameter('racing_straight_curvature_threshold').value),
            near_lookahead=float(self.get_parameter('racing_near_lookahead').value),
            mid_lookahead=float(self.get_parameter('racing_mid_lookahead').value),
            far_lookahead=float(self.get_parameter('racing_far_lookahead').value),
            entry_bias_fraction=float(self.get_parameter('racing_setup_bias_fraction').value),
            apex_bias_fraction=float(self.get_parameter('racing_apex_bias_fraction').value),
            exit_bias_fraction=float(self.get_parameter('racing_exit_bias_fraction').value),
            max_target_lateral_step=float(self.get_parameter('racing_max_bias_step').value),
            minimum_state_frames=int(self.get_parameter('racing_state_min_frames').value),
            curvature_filter_alpha=float(
                self.get_parameter('racing_curvature_filter_alpha').value),
            min_forward_visibility=float(
                self.get_parameter('racing_min_forward_visibility').value),
        )
        # 节点级赛车线参数（回调中使用）
        self.racing_debug = bool(self.get_parameter('racing_debug').value)
        self.racing_obstacle_front_distance = float(
            self.get_parameter('racing_obstacle_front_distance').value)
        self.racing_curvature_speed_enable = bool(
            self.get_parameter('racing_curvature_speed_enable').value)
        self.racing_max_lateral_accel = float(self.get_parameter('racing_max_lateral_accel').value)
        self.racing_speed_margin_gain = float(self.get_parameter('racing_speed_margin_gain').value)
        self._racing_log_counter = 0
        self.global_raceline_advisor_enabled = bool(
            self.get_parameter('global_raceline_advisor_enabled').value
        )
        self.minimum_time_speed_advisor_enabled = bool(
            self.get_parameter('minimum_time_speed_advisor_enabled').value
        )
        self.mpc_advisor_enabled = bool(self.get_parameter('mpc_advisor_enabled').value)
        self.advisor_candidate_scoring_enabled = bool(
            self.get_parameter('advisor_candidate_scoring_enabled').value
        )
        self.global_raceline_state_topic = str(
            self.get_parameter('global_raceline_state_topic').value
        )
        self.global_speed_state_topic = str(
            self.get_parameter('global_speed_state_topic').value
        )
        self.advisor_state_timeout = float(self.get_parameter('advisor_state_timeout').value)
        self.candidate_switch_hysteresis = float(self.get_parameter('candidate_switch_hysteresis').value)
        self.minimum_candidate_hold_time = float(self.get_parameter('minimum_candidate_hold_time').value)
        self.candidate_lateral_deadband = float(self.get_parameter('candidate_lateral_deadband').value)
        self.candidate_prediction_lookahead = float(self.get_parameter('candidate_prediction_lookahead').value)
        self.advisor_reference_candidate_enabled = bool(
            self.get_parameter('advisor_reference_candidate_enabled').value
        )
        self.advisor_reference_candidate_min_clearance = float(
            self.get_parameter('advisor_reference_candidate_min_clearance').value
        )
        self.advisor_guided_candidate_enabled = bool(
            self.get_parameter('advisor_guided_candidate_enabled').value
        )
        self.advisor_global_trajectory_csv = str(
            self.get_parameter('advisor_global_trajectory_csv').value
        )
        self.advisor_guided_lookaheads = self.parse_float_csv(
            self.get_parameter('advisor_guided_lookaheads_csv').value,
            (2.5, 4.0, 5.5, 7.0),
        )
        self.advisor_guided_lateral_offsets = self.parse_float_csv(
            self.get_parameter('advisor_guided_lateral_offsets_csv').value,
            (-0.10, -0.05, 0.0, 0.05, 0.10),
        )
        self.advisor_guided_min_clearance = float(
            self.get_parameter('advisor_guided_min_clearance').value
        )
        self.advisor_guided_progress_margin = float(
            self.get_parameter('advisor_guided_progress_margin').value
        )
        self.advisor_guided_length_margin = float(
            self.get_parameter('advisor_guided_length_margin').value
        )
        self.advisor_guided_allowed_rate_margin = float(
            self.get_parameter('advisor_guided_allowed_rate_margin').value
        )
        self.advisor_guided_allowed_jerk_margin = float(
            self.get_parameter('advisor_guided_allowed_jerk_margin').value
        )
        self.advisor_guided_max_angle_delta = float(
            self.get_parameter('advisor_guided_max_angle_delta').value
        )
        self.advisor_global_trajectory = self.load_advisor_global_trajectory(
            self.advisor_global_trajectory_csv
        )
        self.advisor_steering_rate_limit = float(self.get_parameter('advisor_steering_rate_limit').value)
        self.advisor_rate_limit_curvature_threshold = float(
            self.get_parameter('advisor_rate_limit_curvature_threshold').value
        )
        self.advisor_steering_deadband = float(self.get_parameter('advisor_steering_deadband').value)
        self.racing_global_enabled = bool(self.get_parameter('racing_global_enabled').value)
        self.racing_global_lateral_bias = float(self.get_parameter('racing_global_lateral_bias').value)
        self.racing_global_prepare_distance = float(self.get_parameter('racing_global_prepare_distance').value)
        self.racing_global_lookahead = float(self.get_parameter('racing_global_lookahead').value)
        self.racing_global_track = self.load_global_centerline(
            self.get_parameter('racing_global_centerline_csv').value
        )
        self.use_reachability_core = bool(self.get_parameter('use_reachability_core').value)
        self.reachability_fallback_to_original = bool(
            self.get_parameter('reachability_fallback_to_original').value
        )
        self.reachability_config = ReachabilityConfig(
            max_speed=float(self.get_parameter('reachability_max_speed').value),
            min_speed=float(self.get_parameter('reachability_min_speed').value),
            wheelbase=float(self.get_parameter('reachability_wheelbase').value),
            vehicle_width=float(self.get_parameter('reachability_vehicle_width').value),
            front_overhang=float(self.get_parameter('reachability_front_overhang').value),
            rear_overhang=float(self.get_parameter('reachability_rear_overhang').value),
            horizon=float(self.get_parameter('reachability_horizon').value),
            max_steer=float(self.get_parameter('reachability_max_steer').value),
            steer_samples=int(self.get_parameter('reachability_steer_samples').value),
            base_margin=float(self.get_parameter('reachability_base_margin').value),
            system_delay=float(self.get_parameter('reachability_system_delay').value),
            max_brake_accel=float(self.get_parameter('reachability_max_brake_accel').value),
            max_lateral_accel=float(self.get_parameter('reachability_max_lateral_accel').value),
            unknown_weight=float(self.get_parameter('reachability_unknown_weight').value),
            range_max=float(self.get_parameter('reachability_range_max').value),
        )
        self.hybrid_recovery_config = HybridRecoveryConfig(
            enabled=bool(self.get_parameter('adaptive_recovery_enabled').value),
            maximum_speed_mps=float(
                self.get_parameter('adaptive_recovery_max_speed').value
            ),
            minimum_predicted_clearance_m=float(
                self.get_parameter('adaptive_recovery_min_clearance').value
            ),
            maximum_steering_rate_radps=float(
                self.get_parameter('adaptive_recovery_max_steering_rate').value
            ),
            steering_ready_tolerance_rad=float(
                self.get_parameter(
                    'adaptive_recovery_steering_ready_tolerance'
                ).value
            ),
            primary_fallback_enabled=bool(
                self.get_parameter('adaptive_primary_fallback_enabled').value
            ),
            primary_fallback_maximum_speed_mps=float(
                self.get_parameter('adaptive_primary_fallback_max_speed').value
            ),
            primary_fallback_minimum_clearance_m=float(
                self.get_parameter(
                    'adaptive_primary_fallback_min_clearance'
                ).value
            ),
            primary_fallback_minimum_front_clearance_m=float(
                self.get_parameter(
                    'adaptive_primary_fallback_min_front_clearance'
                ).value
            ),
            alternative_clearance_improvement_m=float(
                self.get_parameter(
                    'adaptive_alternative_clearance_improvement'
                ).value
            ),
            scan_stride=int(
                self.get_parameter('adaptive_recovery_scan_stride').value
            ),
        )
        self.adaptive_speed_config = AdaptiveSpeedConfig(
            enabled=bool(self.get_parameter('adaptive_speed_enabled').value),
            passthrough_ceiling_enabled=bool(
                self.get_parameter(
                    'adaptive_passthrough_ceiling_enabled'
                ).value
            ),
            hard_speed_limit=float(self.get_parameter('hard_speed_limit').value),
            nominal_straight_speed=float(self.get_parameter('nominal_straight_speed').value),
            minimum_speed=float(self.get_parameter('minimum_speed').value),
            preview_base_distance=float(self.get_parameter('preview_base_distance').value),
            preview_time=float(self.get_parameter('preview_time').value),
            preview_min_distance=float(self.get_parameter('preview_min_distance').value),
            preview_max_distance=float(self.get_parameter('preview_max_distance').value),
            lateral_accel_limit=float(self.get_parameter('lateral_accel_limit').value),
            lateral_accel_hard_limit=float(self.get_parameter('lateral_accel_hard_limit').value),
            clearance_hard=float(self.get_parameter('clearance_hard').value),
            clearance_free=float(self.get_parameter('clearance_free').value),
            clearance_speed_min=float(self.get_parameter('clearance_speed_min').value),
            safe_deceleration=float(self.get_parameter('safe_deceleration').value),
            emergency_deceleration=float(self.get_parameter('emergency_deceleration').value),
            stopping_margin=float(self.get_parameter('stopping_margin').value),
            control_delay=float(self.get_parameter('control_delay').value),
            max_acceleration=float(self.get_parameter('max_acceleration').value),
            max_deceleration=float(self.get_parameter('max_deceleration').value),
            exit_acceleration=float(self.get_parameter('exit_acceleration').value),
            front_clearance_half_angle_deg=float(
                self.get_parameter('front_clearance_half_angle_deg').value),
            dynamic_front_clearance_cone_enabled=bool(
                self.get_parameter('dynamic_front_clearance_cone_enabled').value),
            dynamic_front_clearance_base_half_angle_deg=float(
                self.get_parameter('dynamic_front_clearance_base_half_angle_deg').value),
            dynamic_front_clearance_min_half_angle_deg=float(
                self.get_parameter('dynamic_front_clearance_min_half_angle_deg').value),
            dynamic_front_clearance_max_half_angle_deg=float(
                self.get_parameter('dynamic_front_clearance_max_half_angle_deg').value),
            dynamic_front_clearance_k_delta_deg_per_rad=float(
                self.get_parameter('dynamic_front_clearance_k_delta_deg_per_rad').value),
            dynamic_front_clearance_k_rate_deg_per_radps=float(
                self.get_parameter('dynamic_front_clearance_k_rate_deg_per_radps').value),
            direction_clearance_envelope_enabled=bool(
                self.get_parameter('direction_clearance_envelope_enabled').value),
            direction_clearance_envelope_window_s=float(
                self.get_parameter('direction_clearance_envelope_window_s').value),
            direction_clearance_corridor_gate_enabled=bool(
                self.get_parameter('direction_clearance_corridor_gate_enabled').value),
            direction_clearance_swept_path_gate_enabled=bool(
                self.get_parameter('direction_clearance_swept_path_gate_enabled').value),
            direction_clearance_swept_path_full_scan_enabled=bool(
                self.get_parameter('direction_clearance_swept_path_full_scan_enabled').value),
            wheelbase=float(self.get_parameter('shield_wheelbase').value),
            vehicle_length=float(self.get_parameter('shield_vehicle_length').value),
            vehicle_width=float(self.get_parameter('shield_vehicle_width').value),
            laser_x_offset=float(self.get_parameter('shield_laser_x_offset').value),
            stability_steering_rate_soft=float(
                self.get_parameter('stability_steering_rate_soft').value),
            stability_steering_jerk_soft=float(
                self.get_parameter('stability_steering_jerk_soft').value),
            stability_direction_change_soft=float(
                self.get_parameter('stability_direction_change_soft').value),
            stability_candidate_switch_soft=float(
                self.get_parameter('stability_candidate_switch_soft').value),
        )
        self.adaptive_speed_scheduler = AdaptiveSpeedScheduler(self.adaptive_speed_config)
        self.direction_clearance_envelope = DirectionClearanceEnvelope(
            enabled=self.adaptive_speed_config.direction_clearance_envelope_enabled,
            window_seconds=self.adaptive_speed_config.direction_clearance_envelope_window_s,
        )

        # === 【AC-ARPS 位置二】初始化安全层 ===
        # 车辆尺寸参数（shield_wheelbase 等）必须按实车实测后通过 launch/yaml 覆盖。
        # 不论基础控制器走 reachability 还是原启发式，发布前都会经过同一个安全层
        self.predictive_shield = build_shield_from_parameters(self)

        self.get_logger().info(f"Battle Node Started. Topics: scan={scan_topic}, drive={drive_topic}")
        if self.predictive_shield is not None:
            self.get_logger().info(
                "AC-ARPS shield enabled. shadow_mode=%s speed_only=%s adaptive_margin=%s"
                % (
                    self.predictive_shield.shadow_mode,
                    self.predictive_shield.speed_only,
                    self.predictive_shield.adaptive_margin_enabled,
                )
            )
        else:
            self.get_logger().warn("AC-ARPS shield disabled (shield_enabled=false).")

        # === 将原代码的 global 变量初始化为类成员变量 ===
        self.last_angle = 0
        self.last_max_dir_index = 0
        self.GO_STARIGHT = 0 # 是否进入直道路段
        self.TRANSITION = 0 # 是否进入过渡路段
        self.last_in_normol = False   # 记录上一次循环是否进入隐藏款
        self.last_in_straight = False  # 记录上一次循环是否进入直道路段
        self.speed_rate = 1.0         # 速度比例因子，初始为1.0
        self.straight_cnt = 0
        self.Follow = False
        self.turn_rate = 1.0 # 转向比例因子
        self.P = 1.1
        self.D = 0.2
        self.dynamic_obs = False
        self.chaoche = False
        self.last_reachability_steer = 0.0
        self.last_reachability_speed = 0.0
        self.measured_speed = None
        self.measured_speed_stamp_ns = None
        self.estimated_actual_steering = 0.0
        self.last_applied_steering = 0.0
        self.last_shield_scan = None
        self.last_shield_scan_stamp_ns = None
        self.last_odom_xy = None
        self.last_odom_pose = None
        self.last_odom_stamp_ns = None
        self.last_raceline_plan = None
        self.last_raceline_plan_stamp_ns = None
        self.last_raceline_steering = 0.0
        self.last_raceline_steering_rate = 0.0
        self.raceline_fallback_start_ns = None
        self.raceline_fallback_count = 0
        self.raceline_planner_frames = 0
        self.raceline_fallback_frames = 0
        self.raceline_switch_times = deque()
        self.raceline_last_fallback_reason = ''
        self.last_racing_result = RacingLineResult()
        self.latest_advisor_state = None
        self.latest_advisor_state_stamp_ns = None
        self.latest_speed_state = None
        self.latest_speed_state_stamp_ns = None
        self.selected_candidate_id = None
        self.selected_candidate_cost = None
        self.selected_gap_id = -1
        self.selected_candidate_stamp_ns = None
        self.candidate_switch_count = 0
        self.candidate_reject_counts = {}
        self.last_guided_candidate_count = 0
        self.last_accepted_guided_count = 0
        self.last_rejected_safe_gap = 0
        self.last_rejected_angle_delta = 0
        self.last_selected_candidate = None
        self.last_selected_candidate_type = 'base'
        self.previous_guided_reference_index = None
        self.last_commanded_steering = 0.0
        self.last_commanded_steering_stamp_ns = None
        self.last_adaptive_stamp_ns = None
        self.last_adaptive_steering = 0.0
        self.last_adaptive_steering_rate = 0.0
        self.last_adaptive_command_speed = None
        self.last_adaptive_preview_curvature = None
        self.last_adaptive_target_angle = None
        self.adaptive_direction_change_times = deque()
        self.adaptive_candidate_switch_times = deque()

        # === ROS 2 通信配置 ===
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        map_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # 订阅雷达 (使用参数 scan_topic)
        self.scan_sub = self.create_subscription(
            LaserScan, 
            scan_topic, 
            self.middle_line_callback, 
            qos_profile)
        self.shield_scan_sub = self.create_subscription(
            LaserScan,
            shield_scan_topic,
            self.shield_scan_callback,
            qos_profile)
        self.odom_sub = self.create_subscription(
            Odometry,
            shield_odom_topic,
            self.odom_callback,
            10)
        self.raceline_map_sub = self.create_subscription(
            OccupancyGrid,
            str(self.get_parameter('raceline_map_topic').value),
            self.raceline_map_callback,
            map_qos)
        self.global_advisor_sub = self.create_subscription(
            Float32MultiArray,
            self.global_raceline_state_topic,
            self.global_advisor_callback,
            10)
        self.global_speed_sub = self.create_subscription(
            Float32MultiArray,
            self.global_speed_state_topic,
            self.global_speed_callback,
            10)
        
        # 发布控制 (使用参数 drive_topic)
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, 
            drive_topic, 
            1)
        
        # 调试话题
        self.scan_pub = self.create_publisher(
            LaserScan, 
            debug_scan_topic, 
            10)
        self.marker_pub = self.create_publisher(
            Marker, 
            marker_topic, 
            1)
        self.front_clearance_pub = self.create_publisher(
            Float32,
            front_clearance_topic,
            10)
        self.risk_min_margin_pub = self.create_publisher(
            Float32,
            risk_min_margin_topic,
            10)
        self.reactive_speed_limit_pub = self.create_publisher(
            Float32,
            reactive_speed_limit_topic,
            10)
        self.racing_debug_pub = self.create_publisher(
            Float32MultiArray,
            racing_line_debug_topic,
            10)
        self.racing_marker_pub = self.create_publisher(
            Marker,
            racing_line_marker_topic,
            10)
        self.shield_marker_pub = self.create_publisher(
            Marker,
            shield_marker_topic,
            10)
        # 【AC-ARPS】调试话题：字段顺序见 ac_arps_core.DEBUG_ARRAY_FIELDS
        # [level, base_v, sug_v, base_δ, sug_δ, applied, clearance, ttc, q_t, r_eff, ms, n_pts]
        self.shield_debug_pub = self.create_publisher(
            Float32MultiArray,
            self.get_parameter('shield_debug_topic').value,
            10)
        self.candidate_debug_pub = self.create_publisher(
            Float32MultiArray,
            '/battle_fast2/candidate_debug',
            10)
        self.candidate_predictions_pub = self.create_publisher(
            Float32MultiArray,
            '/battle_fast2/candidate_predictions',
            10)
        self.selected_candidate_pub = self.create_publisher(
            Float32MultiArray,
            '/battle_fast2/selected_candidate',
            10)
        self.adaptive_speed_debug_pub = self.create_publisher(
            Float32MultiArray,
            adaptive_speed_debug_topic,
            10)
        self.local_trajectory_candidates_pub = self.create_publisher(
            MarkerArray,
            '/battle_fast2/local_trajectory_candidates',
            10)
        self.rejected_local_trajectories_pub = self.create_publisher(
            MarkerArray,
            '/battle_fast2/rejected_local_trajectories',
            10)
        self.selected_local_trajectory_pub = self.create_publisher(
            Path,
            '/battle_fast2/selected_local_trajectory',
            10)
        self.committed_trajectory_pub = self.create_publisher(
            Path,
            '/battle_fast2/committed_trajectory',
            10)
        self.trajectory_footprints_pub = self.create_publisher(
            MarkerArray,
            '/battle_fast2/trajectory_footprints',
            10)
        self.trajectory_min_clearance_pub = self.create_publisher(
            Float32,
            '/battle_fast2/trajectory_min_clearance',
            10)
        self.raceline_tracking_debug_pub = self.create_publisher(
            Float32MultiArray,
            '/battle_fast2/raceline_tracking_debug',
            10)
        self.local_planner_debug_pub = self.create_publisher(
            Float32MultiArray,
            '/battle_fast2/local_planner_debug',
            10)
        self.controller_lookahead_pub = self.create_publisher(
            Marker,
            '/battle_fast2/controller_lookahead',
            10)
        if self.use_reachability_core:
            self.get_logger().info(
                "Reachability core enabled. fallback_to_original=%s"
                % self.reachability_fallback_to_original
            )

    # === 原样保留的辅助函数 (微调 publish_arrow_marker 适配 Frame ID) ===

    def odom_callback(self, msg):
        speed = math.hypot(
            float(msg.twist.twist.linear.x),
            float(msg.twist.twist.linear.y),
        )
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        if self.last_odom_xy is not None:
            jump = math.hypot(x - self.last_odom_xy[0], y - self.last_odom_xy[1])
            if jump > self.shield_reset_position_jump and self.predictive_shield is not None:
                self.predictive_shield.reset_state(speed=0.0, steering=0.0)
                self.measured_speed = 0.0
        self.last_odom_xy = (x, y)
        yaw = self.yaw_from_quaternion(msg.pose.pose.orientation)
        self.last_odom_pose = (x, y, yaw, speed)
        if self.predictive_shield is not None and hasattr(self.predictive_shield, "update_odometry_pose"):
            stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if stamp_sec <= 0.0:
                stamp_sec = self.get_clock().now().nanoseconds * 1e-9
            self.predictive_shield.update_odometry_pose(
                x,
                y,
                yaw,
                stamp_sec=stamp_sec,
            )

        if self.measured_speed is None:
            self.measured_speed = speed
        else:
            a = self.shield_speed_filter_alpha
            self.measured_speed = a * speed + (1.0 - a) * self.measured_speed
        self.measured_speed_stamp_ns = self.get_clock().now().nanoseconds
        self.last_odom_stamp_ns = self.measured_speed_stamp_ns

    def global_advisor_callback(self, msg):
        self.latest_advisor_state = [float(x) for x in msg.data]
        self.latest_advisor_state_stamp_ns = self.get_clock().now().nanoseconds

    def global_speed_callback(self, msg):
        self.latest_speed_state = [float(x) for x in msg.data]
        self.latest_speed_state_stamp_ns = self.get_clock().now().nanoseconds

    @staticmethod
    def parse_float_csv(value, default):
        try:
            items = [float(x.strip()) for x in str(value).split(',') if x.strip()]
        except (TypeError, ValueError):
            items = []
        return tuple(items) if items else tuple(float(x) for x in default)

    def load_advisor_global_trajectory(self, csv_path):
        if not csv_path:
            return None
        try:
            traj = load_global_trajectory(csv_path)
        except Exception as exc:
            self.get_logger().warn(f"advisor global trajectory not loaded: {exc}")
            return None
        self.get_logger().info(
            "advisor global trajectory loaded: %d points from %s"
            % (len(traj["s"]), csv_path)
        )
        return traj

    def load_raceline_local_planner(self):
        if not self.raceline_local_planner_enabled:
            return None
        try:
            trajectory = load_global_trajectory(self.raceline_local_trajectory_csv)
            raceline = ClosedRaceline.from_dict(trajectory)
            planner = RacelineGuidedLocalPlanner(raceline, self.raceline_local_config)
        except Exception as exc:
            self.get_logger().error(
                "minimum-curvature local planner not loaded from %s: %s"
                % (self.raceline_local_trajectory_csv, exc)
            )
            return None
        self.get_logger().info(
            "minimum-curvature local planner loaded: %d points, %.3f m, %d candidates"
            % (
                raceline.x.size,
                raceline.length,
                len(self.raceline_local_config.lookaheads)
                * len(self.raceline_local_config.offsets),
            )
        )
        return planner

    def raceline_map_callback(self, msg):
        width = int(msg.info.width)
        height = int(msg.info.height)
        if width <= 0 or height <= 0 or len(msg.data) != width * height:
            self.get_logger().warn("local planner ignored malformed occupancy grid")
            return
        occupancy = np.asarray(msg.data, dtype=np.int16).reshape((height, width))
        free = (occupancy >= 0) & (occupancy < 50)
        distances = distance_transform_edt(free) * float(msg.info.resolution)
        self.raceline_map_field = MapDistanceField(
            distance=distances,
            resolution=float(msg.info.resolution),
            origin_x=float(msg.info.origin.position.x),
            origin_y=float(msg.info.origin.position.y),
        )
        self.raceline_map_frame = msg.header.frame_id or 'map'

    def raceline_scan_points(self, scan):
        if scan is None:
            return np.empty((0, 2), dtype=float)
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = float(scan.angle_min) + np.arange(ranges.size) * float(scan.angle_increment)
        valid = (
            np.isfinite(ranges)
            & (ranges >= max(float(scan.range_min), 0.01))
            & (ranges <= float(scan.range_max))
        )
        ranges = ranges[valid]
        angles = angles[valid]
        return np.column_stack(
            (
                ranges * np.cos(angles) + self.raceline_local_config.laser_x_offset,
                ranges * np.sin(angles),
            )
        )

    @staticmethod
    def _yaw_to_quaternion(yaw):
        half = 0.5 * float(yaw)
        return math.sin(half), math.cos(half)

    def _trajectory_path_message(self, candidate, stamp):
        message = Path()
        message.header.frame_id = self.raceline_map_frame
        message.header.stamp = stamp
        if candidate is None:
            return message
        for point in candidate.points:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(point.x_map)
            pose.pose.position.y = float(point.y_map)
            pose.pose.orientation.z, pose.pose.orientation.w = self._yaw_to_quaternion(
                point.yaw_map
            )
            message.poses.append(pose)
        return message

    def _trajectory_marker(self, candidate, marker_id, namespace, color, stamp):
        marker = Marker()
        marker.header.frame_id = self.raceline_map_frame
        marker.header.stamp = stamp
        marker.ns = namespace
        marker.id = int(marker_id)
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.025
        marker.color.r = float(color[0])
        marker.color.g = float(color[1])
        marker.color.b = float(color[2])
        marker.color.a = float(color[3])
        marker.pose.orientation.w = 1.0
        marker.lifetime = Duration(sec=0, nanosec=250000000)
        for trajectory_point in candidate.points:
            point = Point()
            point.x = float(trajectory_point.x_map)
            point.y = float(trajectory_point.y_map)
            point.z = float(color[4]) if len(color) > 4 else 0.04
            marker.points.append(point)
        return marker

    @staticmethod
    def _rejection_color(reason):
        colors = {
            RejectionReason.CURVATURE_LIMIT.value: (0.95, 0.25, 0.20, 0.75, 0.05),
            RejectionReason.CURVATURE_RATE_LIMIT.value: (1.00, 0.55, 0.10, 0.75, 0.05),
            RejectionReason.STEERING_RATE_LIMIT.value: (0.85, 0.20, 0.65, 0.75, 0.05),
            RejectionReason.LATERAL_ACCEL_LIMIT.value: (0.70, 0.15, 0.90, 0.75, 0.05),
            RejectionReason.MAP_BOUNDARY.value: (0.65, 0.20, 0.10, 0.85, 0.05),
            RejectionReason.MAP_CLEARANCE.value: (0.95, 0.05, 0.05, 0.85, 0.05),
            RejectionReason.SCAN_COLLISION.value: (0.95, 0.95, 0.05, 0.85, 0.05),
            RejectionReason.FOOTPRINT_COLLISION.value: (0.95, 0.45, 0.05, 0.85, 0.05),
        }
        return colors.get(reason, (0.55, 0.55, 0.55, 0.65, 0.05))

    def _publish_raceline_visualization(self, plan, stamp):
        candidate_markers = MarkerArray()
        rejected_markers = MarkerArray()
        for candidate in plan.candidates:
            if candidate.feasible:
                candidate_markers.markers.append(
                    self._trajectory_marker(
                        candidate,
                        candidate.candidate_id,
                        'feasible_local_trajectory',
                        (0.10, 0.75, 0.95, 0.42, 0.04),
                        stamp,
                    )
                )
            else:
                rejected_markers.markers.append(
                    self._trajectory_marker(
                        candidate,
                        candidate.candidate_id,
                        'rejected_' + candidate.rejection_reason.lower(),
                        self._rejection_color(candidate.rejection_reason),
                        stamp,
                    )
                )
        self.local_trajectory_candidates_pub.publish(candidate_markers)
        self.rejected_local_trajectories_pub.publish(rejected_markers)
        self.selected_local_trajectory_pub.publish(
            self._trajectory_path_message(plan.selected_candidate, stamp)
        )
        self.committed_trajectory_pub.publish(
            self._trajectory_path_message(plan.committed_candidate, stamp)
        )

        footprint_markers = MarkerArray()
        committed = plan.committed_candidate
        if committed is not None:
            stride = max(1, int(round(0.30 / self.raceline_local_config.trajectory_ds)))
            for marker_id, trajectory_point in enumerate(committed.points[::stride]):
                footprint = Marker()
                footprint.header.frame_id = self.raceline_map_frame
                footprint.header.stamp = stamp
                footprint.ns = 'committed_footprint_sweep'
                footprint.id = marker_id
                footprint.type = Marker.CUBE
                footprint.action = Marker.ADD
                footprint.pose.position.x = float(trajectory_point.x_map)
                footprint.pose.position.y = float(trajectory_point.y_map)
                footprint.pose.position.z = 0.015
                footprint.pose.orientation.z, footprint.pose.orientation.w = self._yaw_to_quaternion(
                    trajectory_point.yaw_map
                )
                footprint.scale.x = self.raceline_local_config.vehicle_length
                footprint.scale.y = self.raceline_local_config.vehicle_width
                footprint.scale.z = 0.025
                footprint.color.r = 0.10
                footprint.color.g = 0.90
                footprint.color.b = 0.35
                footprint.color.a = 0.13
                footprint.lifetime = Duration(sec=0, nanosec=250000000)
                footprint_markers.markers.append(footprint)
        self.trajectory_footprints_pub.publish(footprint_markers)

        lookahead_marker = Marker()
        lookahead_marker.header.frame_id = self.raceline_map_frame
        lookahead_marker.header.stamp = stamp
        lookahead_marker.ns = 'controller_lookahead'
        lookahead_marker.id = 0
        lookahead_marker.type = Marker.SPHERE
        lookahead_marker.action = Marker.ADD
        lookahead_marker.scale.x = 0.16
        lookahead_marker.scale.y = 0.16
        lookahead_marker.scale.z = 0.16
        lookahead_marker.color.r = 1.0
        lookahead_marker.color.g = 1.0
        lookahead_marker.color.b = 1.0
        lookahead_marker.color.a = 0.95
        lookahead_marker.pose.orientation.w = 1.0
        if plan.tracking is not None and self.last_odom_pose is not None:
            local_x, local_y = plan.tracking.lookahead_point
            x, y, yaw, _speed = self.last_odom_pose
            lookahead_marker.pose.position.x = x + math.cos(yaw) * local_x - math.sin(yaw) * local_y
            lookahead_marker.pose.position.y = y + math.sin(yaw) * local_x + math.cos(yaw) * local_y
        self.controller_lookahead_pub.publish(lookahead_marker)

    @staticmethod
    def _reason_code(reason):
        reasons = [
            '', 'DISABLED', 'PLANNER_NOT_LOADED', 'ODOM_UNAVAILABLE', 'ODOM_TIMEOUT',
            'SCAN_UNAVAILABLE', 'SCAN_TIMEOUT', 'MAP_UNAVAILABLE', 'RACELINE_TIMEOUT',
            'TOO_FAR_FROM_RACELINE', 'DIRECTION_REVERSED', 'PROGRESS_REVERSED',
            'PROGRESS_JUMP', 'NO_FEASIBLE_TRAJECTORY', 'COMMIT_FAILED',
            'CURRENT_UNSAFE_NO_REPLACEMENT', 'NUMERICAL_EXCEPTION',
        ]
        try:
            return float(reasons.index(str(reason)))
        except ValueError:
            return float(len(reasons))

    def _publish_raceline_debug(self, plan, reason, now_ns, compute_ms=0.0):
        self.raceline_planner_frames += 1
        fallback = plan is None or bool(plan.fallback_active)
        if fallback:
            self.raceline_fallback_frames += 1
            if self.raceline_fallback_start_ns is None:
                self.raceline_fallback_start_ns = now_ns
                self.raceline_fallback_count += 1
        else:
            self.raceline_fallback_start_ns = None
        fallback_duration = 0.0
        if self.raceline_fallback_start_ns is not None:
            fallback_duration = (now_ns - self.raceline_fallback_start_ns) * 1e-9
        self.raceline_last_fallback_reason = str(reason)

        projection = plan.projection if plan is not None else None
        candidates = plan.candidates if plan is not None else ()
        feasible = [candidate for candidate in candidates if candidate.feasible]
        selected = plan.selected_candidate if plan is not None else None
        committed = plan.committed_candidate if plan is not None else None
        commit = plan.commit if plan is not None else None
        tracking = plan.tracking if plan is not None else None
        if commit is not None and commit.switched:
            self.raceline_switch_times.append(now_ns)
        cutoff = now_ns - int(1e9)
        while self.raceline_switch_times and self.raceline_switch_times[0] < cutoff:
            self.raceline_switch_times.popleft()
        finite_clearances = [candidate.min_clearance_m for candidate in feasible]
        minimum_clearance = min(finite_clearances) if finite_clearances else math.nan
        self.trajectory_min_clearance_pub.publish(
            Float32(data=float(minimum_clearance))
        )

        values = [
            float(self.raceline_local_planner_enabled),
            float(projection is not None and projection.valid),
            float(projection.nearest_index if projection is not None else -1),
            float(projection.progress_s if projection is not None else math.nan),
            float(projection.cross_track_error if projection is not None else math.nan),
            float(projection.heading_error if projection is not None else math.nan),
            float(len(candidates)),
            float(len(feasible)),
            float(selected.candidate_id if selected is not None else -1),
            float(committed.candidate_id if committed is not None else -1),
            float(commit.age_s if commit is not None else 0.0),
            float(commit is not None and commit.switched),
            self._reason_code(commit.reason if commit is not None else ''),
            float(minimum_clearance),
            float(fallback),
            self._reason_code(reason),
            float(fallback_duration),
            float(self.raceline_fallback_count),
            float(tracking.lateral_error_m if tracking is not None else math.nan),
            float(tracking.heading_error_rad if tracking is not None else math.nan),
            float(tracking.raw_steering if tracking is not None else math.nan),
            float(tracking.rate_limited_steering if tracking is not None else math.nan),
            float(tracking.final_steering if tracking is not None else math.nan),
            float(tracking.lookahead_m if tracking is not None else math.nan),
            float(tracking.lookahead_point[0] if tracking is not None else math.nan),
            float(tracking.lookahead_point[1] if tracking is not None else math.nan),
            float(tracking.steering_rate if tracking is not None else math.nan),
            float(tracking.steering_jerk if tracking is not None else math.nan),
            float(committed.points[-1].s_local if committed is not None else 0.0),
            0.0,
            float((now_ns - self.last_odom_stamp_ns) * 1e-9 if self.last_odom_stamp_ns else math.inf),
            float(len(self.raceline_switch_times)),
            float(compute_ms),
            float(self.raceline_fallback_frames / max(self.raceline_planner_frames, 1)),
        ]
        for rejection in RejectionReason:
            values.append(float(sum(candidate.rejection_reason == rejection.value for candidate in candidates)))
        message = Float32MultiArray()
        message.data = values
        self.local_planner_debug_pub.publish(message)
        tracking_message = Float32MultiArray()
        tracking_message.data = values[1:6] + values[18:28]
        self.raceline_tracking_debug_pub.publish(tracking_message)

    def apply_raceline_local_planner(self, scan_msg, drive_msg):
        if not self.raceline_local_planner_enabled:
            return drive_msg
        now_ns = self.get_clock().now().nanoseconds
        if self.raceline_local_planner is None:
            self._publish_raceline_debug(None, 'PLANNER_NOT_LOADED', now_ns)
            if not self.raceline_fallback_enabled:
                drive_msg.drive.speed = 0.0
            return drive_msg
        if self.last_odom_pose is None or self.last_odom_stamp_ns is None:
            self._publish_raceline_debug(None, 'ODOM_UNAVAILABLE', now_ns)
            if not self.raceline_fallback_enabled:
                drive_msg.drive.speed = 0.0
            return drive_msg
        if self.raceline_map_field is None:
            self._publish_raceline_debug(None, 'MAP_UNAVAILABLE', now_ns)
            if not self.raceline_fallback_enabled:
                drive_msg.drive.speed = 0.0
            return drive_msg
        if self.last_shield_scan is None or self.last_shield_scan_stamp_ns is None:
            self._publish_raceline_debug(None, 'SCAN_UNAVAILABLE', now_ns)
            if not self.raceline_fallback_enabled:
                drive_msg.drive.speed = 0.0
            return drive_msg
        scan_age = (now_ns - self.last_shield_scan_stamp_ns) * 1e-9
        if scan_age > self.raceline_scan_timeout:
            self._publish_raceline_debug(None, 'SCAN_TIMEOUT', now_ns)
            if not self.raceline_fallback_enabled:
                drive_msg.drive.speed = 0.0
            return drive_msg

        start_ns = self.get_clock().now().nanoseconds
        dt = 0.02
        if self.last_raceline_plan_stamp_ns is not None:
            dt = float(np.clip((now_ns - self.last_raceline_plan_stamp_ns) * 1e-9, 0.005, 0.10))
        self.last_raceline_plan_stamp_ns = now_ns
        x, y, yaw, speed = self.last_odom_pose
        try:
            plan = self.raceline_local_planner.plan(
                pose=(x, y, yaw),
                speed=speed,
                current_steering=float(drive_msg.drive.steering_angle),
                previous_steering=self.last_raceline_steering,
                previous_steering_rate=self.last_raceline_steering_rate,
                dt=dt,
                now_s=now_ns * 1e-9,
                odom_age_s=(now_ns - self.last_odom_stamp_ns) * 1e-9,
                reference_age_s=0.0,
                map_field=self.raceline_map_field,
                scan_points_vehicle=self.raceline_scan_points(self.last_shield_scan),
            )
        except Exception as exc:
            self.get_logger().error("local trajectory planner exception: %s" % exc)
            self._publish_raceline_debug(None, 'NUMERICAL_EXCEPTION', now_ns)
            if not self.raceline_fallback_enabled:
                drive_msg.drive.speed = 0.0
            return drive_msg

        compute_ms = (self.get_clock().now().nanoseconds - start_ns) * 1e-6
        self.last_raceline_plan = plan
        if plan.control_override and plan.tracking is not None:
            drive_msg.drive.steering_angle = float(plan.tracking.final_steering)
            self.last_raceline_steering = float(plan.tracking.final_steering)
            self.last_raceline_steering_rate = float(plan.tracking.steering_rate)
        elif not self.raceline_fallback_enabled:
            drive_msg.drive.speed = 0.0
        reason = plan.fallback_reason if plan.fallback_active else ''
        stamp = self.get_clock().now().to_msg()
        self._publish_raceline_visualization(plan, stamp)
        self._publish_raceline_debug(plan, reason, now_ns, compute_ms)
        return drive_msg

    def current_advisor_snapshot(self):
        if not (self.global_raceline_advisor_enabled or self.advisor_candidate_scoring_enabled):
            return AdvisorSnapshot(valid=False)
        if self.latest_advisor_state is None or self.latest_advisor_state_stamp_ns is None:
            return AdvisorSnapshot(valid=False)
        age = (self.get_clock().now().nanoseconds - self.latest_advisor_state_stamp_ns) * 1e-9
        state = self.latest_advisor_state
        if age > self.advisor_state_timeout or len(state) < 18:
            return AdvisorSnapshot(valid=False)
        valid = bool(state[0] > 0.5 and state[10] < 0.5 and state[17] > 0.2)
        return AdvisorSnapshot(
            valid=valid,
            target_heading_local=float(state[8]),
            desired_d=float(state[11]),
            current_d=float(state[4]),
            corridor_d_min=float(state[12]),
            corridor_d_max=float(state[13]),
            reference_speed=float(state[15]),
            confidence=float(state[17]),
        )

    def current_global_speed_limit(self):
        if not self.minimum_time_speed_advisor_enabled:
            return None
        if self.latest_speed_state is None or self.latest_speed_state_stamp_ns is None:
            return None
        age = (self.get_clock().now().nanoseconds - self.latest_speed_state_stamp_ns) * 1e-9
        if age > self.advisor_state_timeout or len(self.latest_speed_state) < 3:
            return None
        if self.latest_speed_state[0] <= 0.5:
            return None
        speed = float(self.latest_speed_state[2])
        if not math.isfinite(speed) or speed <= 0.0:
            return None
        return speed

    def angle_from_scan_index(self, scan_index, dis_90, max_dis):
        idx = int(np.clip(scan_index, 0, len(dis_90) - 1))
        term1 = -max(math.exp(-max_dis / DIR_DETECT_THRESHOLD), 0.7) * (idx - 90) / 360 * math.pi
        denom = max(dis_90[0] + dis_90[-1], 1e-6)
        term2 = (dis_90[0] - dis_90[-1]) / denom
        if dis_90[0] / max(dis_90[-1], 1e-6) > 3 or dis_90[-1] / max(dis_90[0], 1e-6) > 3:
            return float(1.0 * term1 + 0.05 * term2)
        return float(1.0 * term1 + 0.02 * term2)

    def build_gap_candidates(self, max_dir_num, fallback_index, dis_90, max_dis):
        candidates = []
        pairs = []
        if len(max_dir_num) >= 2 and len(max_dir_num) % 2 == 0:
            for gap_id in range(int(len(max_dir_num) / 2)):
                start = int(max_dir_num[2 * gap_id])
                end = int(max_dir_num[2 * gap_id + 1])
                if end - start >= 6:
                    pairs.append((gap_id, start, end))
        if not pairs:
            pairs = [(0, max(0, int(fallback_index) - 10), min(len(dis_90) - 1, int(fallback_index) + 10))]

        for gap_id, start, end in pairs:
            for slot, frac in enumerate((0.25, 0.50, 0.75)):
                idx = int(round(start + frac * (end - start)))
                idx = int(np.clip(idx, 1, len(dis_90) - 2))
                angle = self.angle_from_scan_index(idx, dis_90, max_dis)
                lookahead = self.candidate_prediction_lookahead
                current_d = 0.0
                if self.latest_advisor_state is not None and len(self.latest_advisor_state) > 4:
                    current_d = float(self.latest_advisor_state[4])
                predicted_d = current_d + math.sin(angle) * lookahead
                progress = max(0.0, math.cos(angle) * lookahead)
                path_length = lookahead / max(math.cos(angle), 0.20)
                clearance = max(float(dis_90[idx]) - 0.5 * self.reachability_config.vehicle_width, 0.0)
                candidates.append(
                    Candidate(
                        candidate_id=int(gap_id * 10 + slot),
                        gap_id=int(gap_id),
                        index=idx,
                        angle=angle,
                        predicted_d=predicted_d,
                        predicted_progress=progress,
                        predicted_path_length=path_length,
                        predicted_time=lookahead / max(float(self.current_measured_speed() or self.base_speed_scale), 0.5),
                        clearance=clearance,
                        minimum_predicted_footprint_clearance=clearance,
                    )
                )
        return candidates

    def build_original_base_candidate(self, angle, max_dir_index, dis_90):
        idx = int(np.clip(max_dir_index, 0, len(dis_90) - 1))
        lookahead = self.candidate_prediction_lookahead
        current_d = 0.0
        if self.latest_advisor_state is not None and len(self.latest_advisor_state) > 4:
            current_d = float(self.latest_advisor_state[4])
        predicted_d = current_d + math.sin(float(angle)) * lookahead
        predicted_progress = max(0.0, math.cos(float(angle)) * lookahead)
        path_length = lookahead / max(math.cos(float(angle)), 0.20)
        clearance = max(float(dis_90[idx]) - 0.5 * self.reachability_config.vehicle_width, 0.0)
        speed = max(float(self.current_measured_speed() or self.base_speed_scale), 0.5)
        steering_delta = float(angle) - float(self.last_applied_steering)
        horizon = 0.9
        steering_rate = abs(steering_delta) / horizon
        return Candidate(
            candidate_id=100,
            gap_id=-1,
            index=idx,
            angle=float(angle),
            predicted_d=float(predicted_d),
            predicted_progress=float(predicted_progress),
            predicted_path_length=float(path_length),
            predicted_time=float(path_length / speed),
            clearance=float(clearance),
            source="battle_fast2_base",
            minimum_predicted_footprint_clearance=float(clearance),
            terminal_speed=speed,
            steering_rate_cost=float(steering_rate),
            steering_jerk_cost=float(steering_rate / 0.05),
            identity_bucket="base",
        )

    def build_guided_candidates(self, dis_90):
        if not (
            self.advisor_guided_candidate_enabled
            and self.advisor_global_trajectory is not None
            and self.last_odom_pose is not None
        ):
            return [], {}
        x, y, yaw, speed = self.last_odom_pose
        previews = preview_points_for_pose(
            self.advisor_global_trajectory,
            x=x,
            y=y,
            yaw=yaw,
            lookahead_distances=self.advisor_guided_lookaheads,
        )
        cfg = GuidedCandidateConfig(
            lateral_offsets=self.advisor_guided_lateral_offsets,
            clearance_threshold=self.advisor_guided_min_clearance,
            vehicle_width=self.reachability_config.vehicle_width,
            wheelbase=self.reachability_config.wheelbase,
            max_steering_angle=math.pi / 4.0,
            max_steering_rate=3.2,
            rollout_horizon_s=0.9,
            rollout_dt_s=0.05,
        )
        candidates, rejected_reasons = generate_guided_candidates(
            previews,
            dis_90,
            cfg,
            current_speed=max(float(speed), 0.5),
            current_steering=float(self.last_applied_steering),
            previous_reference_index=self.previous_guided_reference_index,
        )
        rejected = {}
        for reason in rejected_reasons:
            rejected[reason] = rejected.get(reason, 0) + 1
        if candidates:
            self.previous_guided_reference_index = int(
                max(candidates, key=lambda c: c.predicted_progress).reference_index
            )
        return candidates, rejected

    @staticmethod
    def safe_gap_ranges(max_dir_num, scan_count):
        ranges = []
        if len(max_dir_num) >= 2 and len(max_dir_num) % 2 == 0:
            for gap_id in range(int(len(max_dir_num) / 2)):
                start = int(np.clip(int(max_dir_num[2 * gap_id]), 0, scan_count - 1))
                end = int(np.clip(int(max_dir_num[2 * gap_id + 1]), 0, scan_count - 1))
                if end - start >= 6:
                    ranges.append((start, end))
        return ranges

    def build_reference_candidate(self, advisor, dis_90, max_dis):
        if not self.advisor_reference_candidate_enabled or not advisor.valid:
            return None
        best_idx = None
        best_angle = None
        best_error = float("inf")
        target = float(np.clip(advisor.target_heading_local, -math.pi / 4.0, math.pi / 4.0))
        for idx in range(1, len(dis_90) - 1):
            angle = self.angle_from_scan_index(idx, dis_90, max_dis)
            err = abs(math.atan2(math.sin(angle - target), math.cos(angle - target)))
            if err < best_error:
                best_error = err
                best_idx = idx
                best_angle = angle
        if best_idx is None:
            return None
        clearance = max(float(dis_90[best_idx]) - 0.5 * self.reachability_config.vehicle_width, 0.0)
        if clearance < self.advisor_reference_candidate_min_clearance:
            return None
        lookahead = self.candidate_prediction_lookahead
        current_d = 0.0
        if self.latest_advisor_state is not None and len(self.latest_advisor_state) > 4:
            current_d = float(self.latest_advisor_state[4])
        predicted_d = current_d + math.sin(best_angle) * lookahead
        return Candidate(
            candidate_id=900,
            gap_id=90,
            index=int(best_idx),
            angle=float(best_angle),
            predicted_d=float(predicted_d),
            predicted_progress=max(0.0, math.cos(best_angle) * lookahead),
            predicted_time=lookahead / max(float(self.current_measured_speed() or self.base_speed_scale), 0.5),
            clearance=clearance,
        )

    def apply_advisor_candidate_scoring(self, angle, max_dir_index, max_dir_num, dis_90, max_dis):
        advisor = self.current_advisor_snapshot()
        if not (self.advisor_candidate_scoring_enabled and advisor.valid):
            self.last_selected_candidate = self.build_original_base_candidate(
                angle, max_dir_index, dis_90)
            self.last_selected_candidate_type = 'base'
            self.last_rejected_safe_gap = 0
            self.last_rejected_angle_delta = 0
            self.publish_candidate_debug(False, -1, -1, 0.0, 0.0, 0.0, 0.0)
            return float(angle), int(max_dir_index)

        base_candidate = self.build_original_base_candidate(angle, max_dir_index, dis_90)
        gap_candidates = self.build_gap_candidates(max_dir_num, max_dir_index, dis_90, max_dis)
        guided_candidates, generation_rejected = self.build_guided_candidates(dis_90)
        guided_candidates, safe_gap_rejected = filter_candidates_by_safe_gap(
            guided_candidates,
            self.safe_gap_ranges(max_dir_num, len(dis_90)),
        )
        accepted_guided, gate_rejected = filter_guided_candidates_against_base(
            base_candidate,
            guided_candidates,
            advisor,
            progress_margin=self.advisor_guided_progress_margin,
            length_margin=self.advisor_guided_length_margin,
            allowed_rate_margin=self.advisor_guided_allowed_rate_margin,
            allowed_jerk_margin=self.advisor_guided_allowed_jerk_margin,
            minimum_clearance=self.advisor_guided_min_clearance,
            max_angle_delta_from_base=self.advisor_guided_max_angle_delta,
        )
        rejected_counts = {}
        for source in (generation_rejected, safe_gap_rejected, gate_rejected):
            for key, value in source.items():
                rejected_counts[key] = rejected_counts.get(key, 0) + int(value)
        self.candidate_reject_counts = rejected_counts
        self.last_guided_candidate_count = len(guided_candidates)
        self.last_accepted_guided_count = len(accepted_guided)
        self.last_rejected_safe_gap = int(safe_gap_rejected.get("outside_safe_gap", 0))
        self.last_rejected_angle_delta = int(gate_rejected.get("angle_delta_limit", 0))
        candidates = [base_candidate] + accepted_guided
        now_ns = self.get_clock().now().nanoseconds
        hold_active = (
            self.selected_candidate_stamp_ns is not None
            and (now_ns - self.selected_candidate_stamp_ns) * 1e-9 < self.minimum_candidate_hold_time
        )
        if self.latest_advisor_state is not None and len(self.latest_advisor_state) > 11:
            current_d = float(self.latest_advisor_state[4])
            desired_d = float(self.latest_advisor_state[11])
            if abs(current_d - desired_d) < self.candidate_lateral_deadband:
                hold_active = True
        selected, debug = select_advisor_candidate(
            candidates,
            advisor,
            previous_candidate_id=self.selected_candidate_id,
            previous_candidate_cost=self.selected_candidate_cost,
            hold_active=hold_active,
            switch_hysteresis=self.candidate_switch_hysteresis,
        )
        candidate_changed = self.selected_candidate_id is None or selected.candidate_id != self.selected_candidate_id
        if self.selected_candidate_id is not None and candidate_changed:
            self.candidate_switch_count += 1
            self.adaptive_candidate_switch_times.append(now_ns)
        self.selected_candidate_id = selected.candidate_id
        self.selected_gap_id = selected.gap_id
        self.selected_candidate_cost = float(debug["selected_cost"])
        if candidate_changed:
            self.selected_candidate_stamp_ns = now_ns
        elif self.selected_candidate_stamp_ns is None:
            self.selected_candidate_stamp_ns = now_ns
        if selected.reference_index >= 0:
            self.previous_guided_reference_index = int(selected.reference_index)
        self.last_selected_candidate = selected
        self.last_selected_candidate_type = (
            'guided' if 500 <= int(selected.candidate_id) < 900 else 'base')
        self.publish_candidate_predictions([base_candidate] + gap_candidates + guided_candidates, selected.candidate_id)
        self.publish_candidate_debug(
            True,
            selected.gap_id,
            selected.candidate_id,
            debug["selected_cost"],
            advisor.target_heading_local,
            advisor.desired_d,
            advisor.reference_speed,
        )
        return float(selected.angle), int(selected.index)

    def apply_advisor_steering_rate_limit(self, steering_angle):
        if not self.advisor_candidate_scoring_enabled or self.advisor_steering_rate_limit <= 0.0:
            return float(steering_angle)
        now_ns = self.get_clock().now().nanoseconds
        curvature = 0.0
        braking = 0.0
        if self.latest_advisor_state is not None and len(self.latest_advisor_state) > 16:
            curvature = max(curvature, abs(float(self.latest_advisor_state[14])))
            braking = max(braking, float(self.latest_advisor_state[16]))
        if self.latest_speed_state is not None and len(self.latest_speed_state) > 4:
            curvature = max(curvature, abs(float(self.latest_speed_state[4])))
            braking = max(braking, float(self.latest_speed_state[3]))
        if curvature >= self.advisor_rate_limit_curvature_threshold or braking > 0.5:
            self.last_commanded_steering = float(steering_angle)
            self.last_commanded_steering_stamp_ns = now_ns
            return float(steering_angle)
        if self.last_commanded_steering_stamp_ns is None:
            self.last_commanded_steering = float(steering_angle)
            self.last_commanded_steering_stamp_ns = now_ns
            return float(steering_angle)
        dt = max((now_ns - self.last_commanded_steering_stamp_ns) * 1e-9, 1e-3)
        max_delta = self.advisor_steering_rate_limit * dt
        limited = float(
            np.clip(
                float(steering_angle),
                self.last_commanded_steering - max_delta,
                self.last_commanded_steering + max_delta,
            )
        )
        self.last_commanded_steering = limited
        self.last_commanded_steering_stamp_ns = now_ns
        return limited

    def apply_advisor_steering_deadband(self, steering_angle):
        if not self.advisor_candidate_scoring_enabled or self.advisor_steering_deadband <= 0.0:
            return float(steering_angle)
        return float(soft_deadzone(float(steering_angle), self.advisor_steering_deadband))

    def publish_candidate_debug(self, advisor_used, gap_id, candidate_id, cost, target_heading, desired_d, v_ref):
        msg = Float32MultiArray()
        rejected_no_gain = float(self.candidate_reject_counts.get("no_predicted_gain", 0))
        rejected_clearance = float(
            self.candidate_reject_counts.get("footprint_clearance", 0)
            + self.candidate_reject_counts.get("outside_safe_gap", 0)
        )
        rejected_gain_disabled = float(self.candidate_reject_counts.get("advisor_gain_not_allowed", 0))
        rejected_safe_gap = float(self.last_rejected_safe_gap)
        rejected_angle_delta = float(self.last_rejected_angle_delta)
        msg.data = [
            1.0 if advisor_used else 0.0,
            float(gap_id),
            float(candidate_id),
            float(cost),
            float(target_heading),
            float(desired_d),
            float(v_ref),
            float(self.candidate_switch_count),
            float(self.selected_candidate_id if self.selected_candidate_id is not None else -1),
            float(self.selected_gap_id),
            float(self.last_guided_candidate_count),
            float(self.last_accepted_guided_count),
            rejected_no_gain,
            rejected_clearance,
            rejected_gain_disabled,
            1.0 if int(candidate_id) >= 500 else 0.0,
            rejected_safe_gap,
            rejected_angle_delta,
        ]
        self.candidate_debug_pub.publish(msg)
        selected = Float32MultiArray()
        selected.data = msg.data
        self.selected_candidate_pub.publish(selected)

    def publish_candidate_predictions(self, candidates, selected_id):
        msg = Float32MultiArray()
        data = []
        for cand in candidates[:12]:
            data.extend([
                float(cand.candidate_id),
                float(cand.gap_id),
                float(cand.index),
                float(cand.angle),
                float(cand.predicted_d),
                float(cand.predicted_progress),
                float(cand.clearance),
                1.0 if cand.candidate_id == selected_id else 0.0,
            ])
        msg.data = data
        self.candidate_predictions_pub.publish(msg)

    @staticmethod
    def yaw_from_quaternion(q):
        siny_cosp = 2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y))
        cosy_cosp = 1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z))
        return math.atan2(siny_cosp, cosy_cosp)

    def load_global_centerline(self, csv_path):
        if not csv_path:
            return None
        xs = []
        ys = []
        try:
            with open(str(csv_path), newline='') as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row or row[0].strip().startswith('#'):
                        continue
                    try:
                        xs.append(float(row[0]))
                        ys.append(float(row[1]))
                    except (ValueError, IndexError):
                        continue
        except OSError as exc:
            self.get_logger().warn(f"global racing centerline not loaded: {exc}")
            return None
        if len(xs) < 8:
            self.get_logger().warn("global racing centerline has too few points")
            return None
        xy = np.column_stack((np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)))
        diffs = np.diff(np.vstack((xy, xy[0])), axis=0)
        ds = np.linalg.norm(diffs, axis=1)
        s = np.concatenate(([0.0], np.cumsum(ds[:-1])))
        length = float(np.sum(ds))
        tangents = np.zeros_like(xy)
        normals = np.zeros_like(xy)
        for i in range(len(xy)):
            prev_i = (i - 1) % len(xy)
            next_i = (i + 1) % len(xy)
            t = xy[next_i] - xy[prev_i]
            norm = np.linalg.norm(t)
            if norm < 1e-6:
                t = np.array([1.0, 0.0])
            else:
                t = t / norm
            tangents[i] = t
            normals[i] = np.array([-t[1], t[0]])
        dx = np.gradient(xy[:, 0], s, edge_order=1)
        dy = np.gradient(xy[:, 1], s, edge_order=1)
        ddx = np.gradient(dx, s, edge_order=1)
        ddy = np.gradient(dy, s, edge_order=1)
        curvature = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-6)
        segments = self._global_corner_segments(s, curvature, length)
        self.get_logger().info(
            f"global racing centerline loaded: {len(xy)} points, {len(segments)} corner segments"
        )
        return {
            "xy": xy,
            "s": s,
            "length": length,
            "normals": normals,
            "curvature": curvature,
            "segments": segments,
        }

    @staticmethod
    def _global_corner_segments(s, curvature, length):
        curv = np.asarray(curvature, dtype=np.float64)
        active = np.abs(curv) > 0.045
        segments = []
        start = None
        for i, ok in enumerate(active):
            if ok and start is None:
                start = i
            if (not ok or i == len(active) - 1) and start is not None:
                end = i if not ok else i + 1
                if end - start >= 3:
                    sl = slice(start, end)
                    local = curv[sl]
                    sign = 1.0 if np.nanmedian(local) >= 0.0 else -1.0
                    apex_local = int(np.nanargmax(np.abs(local)))
                    segments.append({
                        "start_s": float(s[start]),
                        "apex_s": float(s[start + apex_local]),
                        "exit_s": float(s[min(end - 1, len(s) - 1)]),
                        "sign": sign,
                    })
                start = None
        return segments

    def _wrap_s_delta(self, target_s, current_s):
        length = self.racing_global_track["length"]
        return (float(target_s) - float(current_s) + 0.5 * length) % length - 0.5 * length

    def _interp_centerline_point(self, s_query):
        track = self.racing_global_track
        s = track["s"]
        xy = track["xy"]
        normals = track["normals"]
        length = track["length"]
        sq = float(s_query) % length
        i = int(np.searchsorted(s, sq, side="right") - 1)
        i = int(np.clip(i, 0, len(s) - 1))
        j = (i + 1) % len(s)
        s0 = s[i]
        s1 = s[j] if j > i else length
        alpha = 0.0 if s1 <= s0 + 1e-6 else (sq - s0) / (s1 - s0)
        point = (1.0 - alpha) * xy[i] + alpha * xy[j]
        normal = (1.0 - alpha) * normals[i] + alpha * normals[j]
        norm = np.linalg.norm(normal)
        if norm > 1e-6:
            normal = normal / norm
        return point, normal, i

    def _global_lateral_offset_for_s(self, s_query):
        track = self.racing_global_track
        length = track["length"]
        amp = float(np.clip(self.racing_global_lateral_bias, 0.0, 0.55))
        prepare = max(float(self.racing_global_prepare_distance), 1.0)
        best = None
        best_delta = 1.0e9
        for seg in track["segments"]:
            delta_to_exit = self._wrap_s_delta(seg["exit_s"], s_query)
            delta_to_prepare = self._wrap_s_delta(seg["start_s"] - prepare, s_query)
            if delta_to_prepare <= 0.0 and delta_to_exit >= -1.0:
                best = seg
                break
            delta_to_start = self._wrap_s_delta(seg["start_s"], s_query)
            if 0.0 <= delta_to_start < best_delta:
                best = seg
                best_delta = delta_to_start
        if best is None:
            return 0.0, 0
        sign = float(best["sign"])
        outside = -sign * amp
        inside = sign * amp
        start = best["start_s"]
        apex = best["apex_s"]
        exit_s = best["exit_s"]
        d_start = self._wrap_s_delta(start, s_query)
        d_apex = self._wrap_s_delta(apex, s_query)
        d_exit = self._wrap_s_delta(exit_s, s_query)
        if d_start > 0.0:
            return outside, 1
        if d_apex > 0.0:
            span = max(self._wrap_s_delta(apex, start), 1e-3)
            u = np.clip(1.0 - d_apex / span, 0.0, 1.0)
            u = u * u * (3.0 - 2.0 * u)
            return float((1.0 - u) * outside + u * inside), 2
        if d_exit > 0.0:
            span = max(self._wrap_s_delta(exit_s, apex), 1e-3)
            u = np.clip(1.0 - d_exit / span, 0.0, 1.0)
            u = u * u * (3.0 - 2.0 * u)
            return float((1.0 - u) * inside + u * outside), 3
        return outside, 4

    def compute_global_racing_override(self):
        if not self.racing_global_enabled or self.racing_global_track is None or self.last_odom_pose is None:
            return None
        x, y, yaw, speed = self.last_odom_pose
        track = self.racing_global_track
        pos = np.array([x, y], dtype=np.float64)
        d = np.linalg.norm(track["xy"] - pos, axis=1)
        nearest = int(np.argmin(d))
        current_s = float(track["s"][nearest])
        lookahead = float(np.clip(self.racing_global_lookahead + 0.25 * max(speed, 0.0), 2.4, 5.0))
        target_s = current_s + lookahead
        offset, phase = self._global_lateral_offset_for_s(target_s)
        center, normal, idx = self._interp_centerline_point(target_s)
        target = center + normal * offset
        dx = float(target[0] - x)
        dy = float(target[1] - y)
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        local_x = cy * dx + sy * dy
        local_y = -sy * dx + cy * dy
        if local_x < 0.2:
            return None
        dist2 = max(local_x * local_x + local_y * local_y, 1e-6)
        heading = math.atan2(local_y, local_x)
        pp = math.atan2(2.0 * self.racing_line_advisor.wheelbase * local_y, dist2)
        angle = float(np.clip(0.62 * heading + 0.38 * pp, -0.32, 0.32))
        return {
            "angle": angle,
            "target_x": float(local_x),
            "target_y": float(local_y),
            "offset": float(offset),
            "phase": float(phase),
            "curvature": float(track["curvature"][idx]),
        }

    def shield_scan_callback(self, msg):
        self.last_shield_scan = msg
        self.last_shield_scan_stamp_ns = self.get_clock().now().nanoseconds

    def current_measured_speed(self):
        if not self.shield_use_measured_speed or self.measured_speed is None:
            return None
        if self.measured_speed_stamp_ns is None:
            return None
        age = (self.get_clock().now().nanoseconds - self.measured_speed_stamp_ns) * 1e-9
        if age > self.shield_state_timeout:
            return None
        return float(max(self.measured_speed, 0.0))

    def current_shield_scan(self, fallback_scan):
        if self.last_shield_scan is None or self.last_shield_scan_stamp_ns is None:
            return fallback_scan
        age = (self.get_clock().now().nanoseconds - self.last_shield_scan_stamp_ns) * 1e-9
        if age > self.shield_state_timeout:
            return fallback_scan
        return self.last_shield_scan

    def publish_racing_line_debug(self, result):
        msg = Float32MultiArray()
        # Field order:
        # [enabled, confidence, width, curvature, target_bias,
        #  original_gap_angle, corridor_center_angle, racing_target_angle,
        #  final_target_angle, left_clearance, right_clearance, compute_ms,
        #  phase, curvature_near, curvature_mid, curvature_far, angle_delta,
        #  fallback_reason, turn_direction, turn_confidence, usable_half_width,
        #  corridor_center_offset, lookahead_distance, lookahead_target_x,
        #  lookahead_target_y, w_gap, w_center, w_racing,
        #  state_id, locked_corner_direction, detected_corner_direction,
        #  corner_confidence, corner_start_distance, estimated_apex_distance,
        #  estimated_exit_distance, corner_peak_curvature, next_corner_direction,
        #  minimum_predicted_clearance, prepare_anchor_x, prepare_anchor_y,
        #  entry_anchor_x, entry_anchor_y, apex_anchor_x, apex_anchor_y,
        #  exit_anchor_x, exit_anchor_y,
        #  path_id, corner_id, path_age_frames, path_replanned, replan_reason,
        #  path_valid, active_controller, controller_blend_alpha,
        #  straight_hold_enabled, actual_lateral_offset,
        #  fallback_enter_count, fallback_exit_count, fallback_duration_frames]
        msg.data = [
            1.0 if result.enabled else 0.0,
            float(result.confidence),
            float(result.estimated_track_width),
            float(result.estimated_curvature),
            float(result.target_lateral_bias),
            float(result.original_gap_angle),
            float(result.corridor_center_angle),
            float(result.racing_target_angle),
            float(result.final_target_angle),
            float(result.left_clearance),
            float(result.right_clearance),
            float(result.compute_time_ms),
            float(result.phase),
            float(result.curvature_near),
            float(result.curvature_mid),
            float(result.curvature_far),
            float(result.angle_delta),
            float(result.fallback_reason),
            float(result.turn_direction),
            float(result.turn_confidence),
            float(result.usable_half_width),
            float(result.corridor_center_offset),
            float(result.lookahead_distance),
            float(result.lookahead_target_x),
            float(result.lookahead_target_y),
            float(result.w_gap),
            float(result.w_center),
            float(result.w_racing),
            float(result.state_id),
            float(result.locked_corner_direction),
            float(result.detected_corner_direction),
            float(result.corner_confidence),
            float(result.corner_start_distance),
            float(result.estimated_apex_distance),
            float(result.estimated_exit_distance),
            float(result.corner_peak_curvature),
            float(result.next_corner_direction),
            float(result.minimum_predicted_clearance),
            float(result.prepare_anchor_x),
            float(result.prepare_anchor_y),
            float(result.entry_anchor_x),
            float(result.entry_anchor_y),
            float(result.apex_anchor_x),
            float(result.apex_anchor_y),
            float(result.exit_anchor_x),
            float(result.exit_anchor_y),
            float(result.path_id),
            float(result.corner_id),
            float(result.path_age_frames),
            float(result.path_replanned),
            float(result.replan_reason),
            float(result.path_valid),
            float(result.active_controller),
            float(result.controller_blend_alpha),
            float(result.straight_hold_enabled),
            float(result.actual_lateral_offset),
            float(result.fallback_enter_count),
            float(result.fallback_exit_count),
            float(result.fallback_duration_frames),
        ]
        self.racing_debug_pub.publish(msg)

    def publish_racing_line_markers(self, result, frame_id, stamp):
        preview = self.racing_line_advisor.preview_distance
        angles = [
            ("original_gap", 0, result.original_gap_angle, (1.0, 0.6, 0.1)),
            ("corridor_center", 1, result.corridor_center_angle, (0.2, 0.8, 1.0)),
            ("racing_target", 2, result.racing_target_angle, (1.0, 0.1, 0.8)),
            ("final_target", 3, result.final_target_angle, (0.1, 1.0, 0.2)),
        ]
        for ns, marker_id, angle, color in angles:
            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = stamp
            marker.ns = "racing_line_" + ns
            marker.id = marker_id
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(preview)
            marker.pose.position.y = float(math.tan(angle) * preview)
            marker.pose.position.z = 0.05
            marker.scale.x = marker.scale.y = marker.scale.z = 0.16
            marker.color.a = 0.95
            marker.color.r, marker.color.g, marker.color.b = color
            marker.lifetime = Duration(sec=0, nanosec=200000000)
            self.racing_marker_pub.publish(marker)

        samples = self.racing_line_advisor.last_boundary_samples
        if samples is None:
            return
        xs, left_y, right_y = samples
        center_y = 0.5 * (left_y + right_y)
        for ns, marker_id, ys, color in (
            ("left_boundary", 10, left_y, (0.1, 0.6, 1.0)),
            ("right_boundary", 11, right_y, (1.0, 0.3, 0.2)),
            ("corridor_centerline", 12, center_y, (0.2, 1.0, 1.0)),
        ):
            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = stamp
            marker.ns = "racing_line_" + ns
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.points = [Point(x=float(x), y=float(y), z=0.04) for x, y in zip(xs, ys)]
            marker.scale.x = 0.04
            marker.color.a = 0.85
            marker.color.r, marker.color.g, marker.color.b = color
            marker.lifetime = Duration(sec=0, nanosec=200000000)
            self.racing_marker_pub.publish(marker)

        if result.path_points:
            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = stamp
            marker.ns = "racing_line_local_racing_path"
            marker.id = 20
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.points = [
                Point(x=float(p.x_local), y=float(p.y_local), z=0.08)
                for p in result.path_points
            ]
            marker.scale.x = 0.06
            marker.color.a = 0.95
            marker.color.r, marker.color.g, marker.color.b = (1.0, 0.9, 0.1)
            marker.lifetime = Duration(sec=0, nanosec=200000000)
            self.racing_marker_pub.publish(marker)

            anchors = [
                ("prepare_outside_anchor", 21, result.prepare_anchor_x, result.prepare_anchor_y, (0.2, 0.4, 1.0)),
                ("entry_outside_anchor", 22, result.entry_anchor_x, result.entry_anchor_y, (0.1, 0.8, 1.0)),
                ("apex_inside_anchor", 23, result.apex_anchor_x, result.apex_anchor_y, (1.0, 0.1, 0.8)),
                ("exit_outside_anchor", 24, result.exit_anchor_x, result.exit_anchor_y, (0.1, 1.0, 0.2)),
                ("racing_lookahead_target", 25, result.lookahead_target_x, result.lookahead_target_y, (1.0, 1.0, 0.1)),
            ]
            for ns, marker_id, x, y, color in anchors:
                marker = Marker()
                marker.header.frame_id = frame_id
                marker.header.stamp = stamp
                marker.ns = "racing_line_" + ns
                marker.id = marker_id
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x = float(x)
                marker.pose.position.y = float(y)
                marker.pose.position.z = 0.12
                marker.scale.x = marker.scale.y = marker.scale.z = 0.18
                marker.color.a = 0.95
                marker.color.r, marker.color.g, marker.color.b = color
                marker.lifetime = Duration(sec=0, nanosec=200000000)
                self.racing_marker_pub.publish(marker)

        if samples is not None:
            event_points = [
                ("detected_corner_start", 31, result.corner_start_distance, (1.0, 0.55, 0.05)),
                ("estimated_apex", 32, result.estimated_apex_distance, (1.0, 0.05, 0.85)),
                ("estimated_exit", 33, result.estimated_exit_distance, (0.05, 1.0, 0.35)),
            ]
            for ns, marker_id, x, color in event_points:
                if x <= 0.0:
                    continue
                y = float(np.interp(float(x), xs, center_y))
                marker = Marker()
                marker.header.frame_id = frame_id
                marker.header.stamp = stamp
                marker.ns = "racing_line_" + ns
                marker.id = marker_id
                marker.type = Marker.CUBE
                marker.action = Marker.ADD
                marker.pose.position.x = float(x)
                marker.pose.position.y = y
                marker.pose.position.z = 0.15
                marker.scale.x = 0.20
                marker.scale.y = 0.20
                marker.scale.z = 0.08
                marker.color.a = 0.95
                marker.color.r, marker.color.g, marker.color.b = color
                marker.lifetime = Duration(sec=0, nanosec=200000000)
                self.racing_marker_pub.publish(marker)

        phase_names = {
            0: "STRAIGHT_HOLD",
            1: "PREPARE_OUTSIDE",
            2: "TURN_IN",
            3: "APEX",
            4: "EXIT_RELEASE",
            5: "NEXT_CORNER_TRANSITION",
        }
        direction_names = {-1: "right", 0: "none", 1: "left"}
        controller_names = {
            0: "fallback_gap",
            1: "racing_path",
            2: "straight_hold",
        }
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = stamp
        marker.ns = "racing_line_state_text"
        marker.id = 40
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        marker.pose.position.x = 0.9
        marker.pose.position.y = -1.4
        marker.pose.position.z = 0.75
        marker.scale.z = 0.20
        marker.color.a = 0.95
        marker.color.r = 0.95
        marker.color.g = 0.95
        marker.color.b = 0.95
        locked_key = int(math.copysign(1, result.locked_corner_direction)) if abs(result.locked_corner_direction) > 0.1 else 0
        next_key = int(math.copysign(1, result.next_corner_direction)) if abs(result.next_corner_direction) > 0.1 else 0
        state_key = int(round(float(result.state_id)))
        fallback = "none" if result.fallback_reason <= 0.5 else f"{result.fallback_reason:.0f}"
        controller_key = int(round(float(result.active_controller)))
        marker.text = (
            f"locked: {direction_names.get(locked_key, 'none')}\n"
            f"phase: {phase_names.get(state_key, 'unknown')}\n"
            f"next: {direction_names.get(next_key, 'none')}\n"
            f"confidence: {result.corner_confidence:.2f}\n"
            f"path: {result.path_id:.0f}/{result.corner_id:.0f} age {result.path_age_frames:.0f} repl {result.path_replanned:.0f}\n"
            f"controller: {controller_names.get(controller_key, 'unknown')}\n"
            f"target lateral: {result.target_lateral_bias:.2f} m\n"
            f"actual lateral: {result.actual_lateral_offset:.2f} m\n"
            f"min clearance: {result.minimum_predicted_clearance:.2f} m\n"
            f"fallback: {fallback}"
        )
        marker.lifetime = Duration(sec=0, nanosec=200000000)
        self.racing_marker_pub.publish(marker)

    # 【修改】增加 frame_id 参数，不再硬编码 ego_racecar
    def publish_arrow_marker(self, max_dir_index, frame_id="laser"):
        marker = Marker()
        # 适配实车坐标系 (动态获取)
        marker.header.frame_id = frame_id 
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "direction_arrow"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        
        marker.points = []
        p0 = Point(x=0.0, y=0.0, z=0.0)
        # 计算箭头终点，假定箭头长度为1
        angle_rad = math.radians(max_dir_index)
        p1 = Point(x=math.sin(angle_rad), y=math.cos(angle_rad), z=0.0)
        marker.points.append(p0)
        marker.points.append(p1)
        marker.scale.x = 0.1  
        marker.scale.y = 0.1  
        marker.scale.z = 0.2  
        marker.color.a = 1.0
        marker.color.r = 0.1
        marker.color.g = 1.0  # 绿色
        marker.color.b = 0.1

        marker.lifetime = Duration(sec=0, nanosec=100000000) # 0.1s
        self.marker_pub.publish(marker)

    def get_dis(self, data, angle, deg=True, return_inten = True):
        if deg:
            angle = np.deg2rad(angle)
        dis = 0
        intensities = None
        # ROS 2 中 angle_min 等属性用法一致
        temp = int((angle - data.angle_min) / data.angle_increment)

        # 增加边界检查防止仿真器数据越界崩溃
        start_idx = max(0, temp-2)
        end_idx = min(len(data.ranges), temp+2)
        
        data_tmp = data.ranges[start_idx:end_idx]
        inten_tmp = data.intensities[start_idx:end_idx] if len(data.intensities) > 0 else [0]*len(data_tmp)
        
        # 必须转为 numpy 才能 sort
        data_tmp = np.sort(np.array(data_tmp))
        inten_tmp = np.sort(np.array(inten_tmp))

        # 保持原逻辑：取第2个元素（中位数/3rd）
        if len(data_tmp) > 2:
            dis = data_tmp[2]
            intensities = inten_tmp[2]
        elif len(data_tmp) > 0:
            dis = data_tmp[0]
            intensities = inten_tmp[0]
            
        if return_inten:
            return dis,intensities
        else:
            return dis

    # 严格保留原逻辑的循环调用方式
    def get_range(self, data, start_angle, end_engle, return_inten = False):
        all_dis = []
        all_inten = []
        for angle in range(start_angle,end_engle):
            tmp = self.get_dis(data, angle, return_inten = return_inten)
            all_dis.append(tmp[0])
            all_inten.append(tmp[1])
        if return_inten:
            return all_dis,all_inten
        else:
            return all_dis

    def fill_zeros_with_neighbors(self, data):
        result = list(data) # 确保复制
        n = len(result)

        for i in range(n):
            if result[i] == 0:
                # Try to use the left neighbor
                left = next((result[j] for j in range(i - 1, -1, -1) if result[j] != 0), None)
                if left is not None:
                    result[i] = left
                    continue

                # Otherwise try to use the right neighbor
                right = next((result[j] for j in range(i + 1, n) if result[j] != 0), None)
                if right is not None:
                    result[i] = right
                    continue

                result[i] = 0
                # print("Warning: No non-zero neighbors found for index", i) # 保持注释或打印
        
        return result

    def filter_obstacles_by_variance(self, Left_obs_orig, dis_90, variance_threshold=1.0):
        Left_obs = []  
        if len(Left_obs_orig) > 0:
            for i in range(0, int(len(Left_obs_orig) / 2), 1):
                idx_start = int(Left_obs_orig[2 * i])
                idx_end = int(Left_obs_orig[2 * i + 1])
                
                # dis_obs_middle = dis_90[int((idx_start + idx_end) / 2)]
                obstacle_range = dis_90[idx_start: idx_end]
                dis_obs_var = np.var(obstacle_range)

                print("in filter_obstacles_by_variance,方差：",dis_obs_var)
                Left_obs.append(idx_start)
                Left_obs.append(idx_end)
        return Left_obs

    def filter_anomalous_values(self, data, max_distance=4, angle_range=2):
        data = np.array(data)
        for i in range(1, len(data) - 1):
            if data[i] != max_distance:
                if all(data[j] == max_distance for j in range(i - angle_range, i + angle_range + 1) if 0 <= j < len(data)):
                    data[i] = (data[i-1] + data[i+1]) / 2
        return data.tolist()

    def filter_small_obstacles(self, Left_obs, min_obstacle_size=2):
        for i in range(int(len(Left_obs) / 2)):
            if abs(Left_obs[2 * i] - Left_obs[2 * i + 1]) <= min_obstacle_size:
                Left_obs[2 * i] = -1  
                Left_obs[2 * i + 1] = -1  
        Left_obs_temp = Left_obs
        Left_obs = [x for x in Left_obs_temp if x != -1]
        return Left_obs

    def pub_scan(self, dis_90, header):
        scan_msg = LaserScan()
        scan_msg.header = header
        scan_msg.angle_min =  np.pi / 2  # 90 degrees
        scan_msg.angle_max = -np.pi / 2    # 90 degrees
        scan_msg.angle_increment =  -np.pi/180  # 1 degree in radians
        scan_msg.ranges = [float(x) for x in dis_90] # 确保是float list
        scan_msg.intensities = [] 
        scan_msg.range_max = 100.0
        self.scan_pub.publish(scan_msg)

    def DynamicObastcle(self, dis_list,inten_list, max_dir_num, obs):
        if len(max_dir_num) < 3: return False # 防止索引越界
        max_range = [max_dir_num[0], max_dir_num[-1]]
        obs_range = [max_dir_num[1], max_dir_num[2]]
        
        range_list = inten_list[max_range[0]:max_range[1]]
        obs_intensity = inten_list[obs_range[0]:obs_range[1]]
        
        # 增加空数组检查
        if len(range_list) == 0 or len(obs_intensity) == 0: return False

        average_obs_intensity = np.mean(obs_intensity)
        average_intensity = np.mean(range_list)
        abs_tmp = abs(average_obs_intensity - average_intensity)
        if abs_tmp > 5:
            print('detect dynamic obs abs_tmpabs_tmpabs_tmpabs_tmp!!!!',abs_tmp)
            return True
        else:
            return False 

    # === 【AC-ARPS 位置三】发布前的安全过滤（分级介入 + 调试话题）===
    def apply_predictive_shield(self, data, raw_ranges, drive_msg):
        """对 drive_msg 中的基础指令做 AC-ARPS 过滤，返回过滤后的 drive_msg。

        - shield 未启用或异常时原样返回（异常时安全层绝不接管，保持原行为）；
        - shadow_mode 下 filter() 恒返回基础指令，只发调试数据。
        raw_ranges 必须是 nan_to_num 之前的原始扫描（inf/NaN 语义保留）。
        """
        if self.predictive_shield is None:
            return drive_msg

        base_speed = float(drive_msg.drive.speed)
        base_steering = float(drive_msg.drive.steering_angle)
        shield_scan = self.current_shield_scan(data)
        shield_ranges = np.asarray(shield_scan.ranges, dtype=np.float64)
        try:
            safe_speed, safe_steering, shield_debug = self.predictive_shield.filter(
                ranges=shield_ranges,
                angle_min=float(shield_scan.angle_min),
                angle_increment=float(shield_scan.angle_increment),
                range_min=float(shield_scan.range_min),
                range_max=float(shield_scan.range_max),
                base_speed=base_speed,
                base_steering=base_steering,
                stamp_sec=(
                    float(shield_scan.header.stamp.sec)
                    + float(shield_scan.header.stamp.nanosec) * 1e-9
                ),
                measured_speed=self.current_measured_speed(),
                measured_steering=self.estimated_actual_steering,
            )
        except Exception as exc:
            self.get_logger().error(
                f"AC-ARPS shield failed, passing base command through: {exc}")
            return drive_msg

        drive_msg.drive.speed = float(safe_speed)
        drive_msg.drive.steering_angle = float(safe_steering)
        self.last_applied_steering = float(safe_steering)
        self.estimated_actual_steering = 0.65 * self.estimated_actual_steering + 0.35 * float(safe_steering)

        self.shield_debug_pub.publish(make_shield_debug_msg(shield_debug))
        self.publish_shield_markers(shield_debug, data.header.frame_id or "laser", data.header.stamp)
        if shield_debug["intervention_level"] > 0:
            self.get_logger().info(
                "AC-ARPS L%d(%s)%s v %.2f->%.2f δ %.3f->%.3f "
                "clr=%.2f ttc=%.2f q=%.3f %.1fms"
                % (
                    shield_debug["intervention_level"],
                    shield_debug["intervention_reason"],
                    "" if shield_debug["applied"] else "[shadow]",
                    shield_debug["base_speed"],
                    shield_debug["suggested_speed"],
                    shield_debug["base_steering"],
                    shield_debug["suggested_steering"],
                    shield_debug["predicted_clearance"],
                    min(shield_debug["ttc"], 99.0),
                    shield_debug["conformal_margin"],
                    shield_debug["compute_time_ms"],
                )
            )
        return drive_msg

    def publish_shield_markers(self, debug, frame_id, stamp):
        def line_marker(ns, marker_id, poses, color, width=0.035, z=0.10):
            if poses is None:
                return
            arr = np.asarray(poses, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
                return
            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = stamp
            marker.ns = ns
            marker.id = int(marker_id)
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.points = [
                Point(x=float(p[0]), y=float(p[1]), z=float(z))
                for p in arr
            ]
            marker.scale.x = float(width)
            marker.color.a = float(color[3])
            marker.color.r = float(color[0])
            marker.color.g = float(color[1])
            marker.color.b = float(color[2])
            marker.lifetime = Duration(sec=0, nanosec=250000000)
            self.shield_marker_pub.publish(marker)

        line_marker(
            "ac_arps_nominal_predicted",
            1,
            debug.get("nominal_poses"),
            (0.15, 0.45, 1.0, 0.90),
        )
        selected_color = (1.0, 0.88, 0.10, 0.98)
        if int(debug.get("intervention_level", 0)) >= 3:
            selected_color = (0.75, 0.25, 1.0, 0.98)
        line_marker(
            "ac_arps_selected_trajectory",
            2,
            debug.get("selected_poses"),
            selected_color,
            width=0.055,
            z=0.13,
        )

        poses = debug.get("candidate_poses")
        feasible = debug.get("candidate_feasible")
        clearances = debug.get("candidate_clearances")
        if poses is None or feasible is None:
            return
        poses = np.asarray(poses, dtype=np.float64)
        feasible = np.asarray(feasible, dtype=bool).ravel()
        if poses.ndim != 3 or poses.shape[0] != feasible.size:
            return
        clearances = (
            np.asarray(clearances, dtype=np.float64).ravel()
            if clearances is not None
            else np.zeros(feasible.size)
        )
        safe_idx = np.where(feasible)[0][:10]
        rejected_idx = np.where(~feasible)[0][:10]
        for out_i, cand_i in enumerate(safe_idx):
            line_marker(
                "ac_arps_safe_candidate",
                100 + out_i,
                poses[cand_i],
                (0.20, 0.90, 0.25, 0.35),
                width=0.018,
                z=0.06,
            )
        for out_i, cand_i in enumerate(rejected_idx):
            alpha = 0.20 if cand_i < clearances.size and clearances[cand_i] > -0.05 else 0.35
            line_marker(
                "ac_arps_rejected_candidate",
                200 + out_i,
                poses[cand_i],
                (1.0, 0.10, 0.10, alpha),
                width=0.018,
                z=0.05,
            )

    def apply_command_speed_limit(self, drive_msg):
        if self.command_speed_limit > 0.0 and math.isfinite(self.command_speed_limit):
            drive_msg.drive.speed = float(
                np.clip(drive_msg.drive.speed, 0.0, self.command_speed_limit)
            )
        return drive_msg

    def apply_command_steering_limit(self, drive_msg):
        if (
            self.command_steering_limit > 0.0
            and math.isfinite(self.command_steering_limit)
        ):
            drive_msg.drive.steering_angle = float(
                np.clip(
                    drive_msg.drive.steering_angle,
                    -self.command_steering_limit,
                    self.command_steering_limit,
                )
            )
        return drive_msg

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        now_ns = self.get_clock().now().nanoseconds
        if self.last_adaptive_stamp_ns is None:
            dt = 0.01
        else:
            dt = float(np.clip((now_ns - self.last_adaptive_stamp_ns) * 1e-9, 1e-3, 0.10))
        # Certify the same primary steering that the command contract permits.
        # The post-shield clamp remains in place for any later shield residual.
        drive_msg = self.apply_command_steering_limit(drive_msg)
        steering = float(drive_msg.drive.steering_angle)
        steering_rate = (steering - self.last_adaptive_steering) / dt
        steering_jerk = (steering_rate - self.last_adaptive_steering_rate) / dt

        previous_sign = 0 if abs(self.last_adaptive_steering) < 0.006 else int(
            math.copysign(1, self.last_adaptive_steering))
        current_sign = 0 if abs(steering) < 0.006 else int(math.copysign(1, steering))
        if previous_sign and current_sign and previous_sign != current_sign:
            self.adaptive_direction_change_times.append(now_ns)
        one_second_ago = now_ns - int(1e9)
        while self.adaptive_direction_change_times and self.adaptive_direction_change_times[0] < one_second_ago:
            self.adaptive_direction_change_times.popleft()
        while self.adaptive_candidate_switch_times and self.adaptive_candidate_switch_times[0] < one_second_ago:
            self.adaptive_candidate_switch_times.popleft()

        current_speed = float(self.current_measured_speed() or 0.0)
        if self.last_selected_candidate is not None:
            candidate_distance = max(
                float(self.last_selected_candidate.predicted_path_length), 0.25)
        else:
            candidate_distance = self.candidate_prediction_lookahead
        # This layer certifies the command that would actually be published.
        # Candidate metadata describes the upstream target, but it must not
        # override the curvature or directional clearance of the final Battle
        # steering after its P/D, turn-rate, and optional raceline processing.
        target_angle = steering
        previous_target_angle = (
            target_angle
            if self.last_adaptive_target_angle is None
            else float(self.last_adaptive_target_angle)
        )
        target_angle_delta = math.atan2(
            math.sin(target_angle - previous_target_angle),
            math.cos(target_angle - previous_target_angle),
        )
        target_angle_rate = target_angle_delta / dt
        dynamic_half_angle_deg = dynamic_direction_half_angle(
            target_angle,
            previous_target_angle,
            target_angle_rate,
            self.adaptive_speed_config,
        )
        trajectory = rollout_candidate_trajectory(
            candidate_type=self.last_selected_candidate_type,
            steering_angle=steering,
            scan_ranges=raw_ranges,
            angle_min=float(data.angle_min),
            angle_increment=float(data.angle_increment),
            current_speed=current_speed,
            config=self.adaptive_speed_config,
            validity_distance=committed_trajectory_distance(
                candidate_distance,
                current_speed,
                self.adaptive_speed_config,
            ),
            path_heading=steering,
            front_clearance_half_angle_deg=dynamic_half_angle_deg,
        )
        raw_direction_clearance = float(trajectory.front_clearance)
        conservative_direction_clearance = self.direction_clearance_envelope.update(
            now_ns * 1e-9,
            raw_direction_clearance,
        )
        trajectory.front_clearance = conservative_direction_clearance
        previous_speed = (
            current_speed
            if self.last_adaptive_command_speed is None
            else float(self.last_adaptive_command_speed)
        )
        stability = StabilityMetrics(
            steering_rate=steering_rate,
            steering_jerk=steering_jerk,
            direction_change_rate=float(len(self.adaptive_direction_change_times)),
            candidate_switch_rate=float(len(self.adaptive_candidate_switch_times)),
        )
        result = self.adaptive_speed_scheduler.compute(
            trajectory=trajectory,
            current_speed=current_speed,
            previous_command_speed=previous_speed,
            dt=dt,
            stability=stability,
            passthrough_speed=float(drive_msg.drive.speed),
            previous_preview_curvature=self.last_adaptive_preview_curvature,
        )

        recovery = HybridRecoveryDecision(
            active=False,
            steering_rad=steering,
            speed_mps=0.0,
            free_distance_m=0.0,
            minimum_clearance_m=0.0,
            score=-math.inf,
            reason='not_requested',
        )
        if self.adaptive_speed_config.enabled and not result.candidate_valid:
            recovery = select_hybrid_recovery(
                ranges=raw_ranges,
                angle_min_rad=float(data.angle_min),
                angle_increment_rad=float(data.angle_increment),
                current_speed_mps=current_speed,
                previous_steering_rad=self.last_adaptive_steering,
                dt_s=dt,
                reachability_config=self.reachability_config,
                recovery_config=self.hybrid_recovery_config,
                primary_steering_rad=steering,
                primary_speed_mps=float(drive_msg.drive.speed),
                primary_minimum_clearance_m=(
                    result.minimum_predicted_clearance
                ),
                primary_front_clearance_m=result.front_clearance,
            )

        executed_steering = (
            float(recovery.steering_rad) if recovery.active else steering
        )
        executed_speed = (
            float(recovery.speed_mps)
            if recovery.active
            else float(result.final_speed)
        )
        executed_steering_rate = (
            executed_steering - self.last_adaptive_steering
        ) / dt
        drive_msg.drive.steering_angle = executed_steering
        drive_msg.drive.speed = executed_speed
        self.last_adaptive_stamp_ns = now_ns
        self.last_adaptive_steering = executed_steering
        self.last_adaptive_steering_rate = executed_steering_rate
        self.last_adaptive_command_speed = executed_speed
        self.last_adaptive_preview_curvature = float(result.preview_curvature)
        self.last_adaptive_target_angle = (
            executed_steering if recovery.active else target_angle
        )
        self.publish_adaptive_speed_debug(
            result,
            stability,
            target_angle,
            previous_target_angle,
            target_angle_delta,
            target_angle_rate,
            dynamic_half_angle_deg,
            raw_direction_clearance,
            recovery,
        )
        return drive_msg

    def publish_adaptive_speed_debug(
        self,
        result,
        stability,
        target_angle,
        previous_target_angle,
        target_angle_delta,
        target_angle_rate,
        dynamic_half_angle_deg,
        raw_direction_clearance,
        recovery,
    ):
        candidate_codes = {'base': 0.0, 'guided': 1.0}
        reason_codes = {
            'disabled': 0.0,
            'hard_limit': 1.0,
            'curvature': 2.0,
            'clearance': 3.0,
            'stopping': 4.0,
            'stability': 5.0,
            'invalid_clearance': 6.0,
            'primary_passthrough': 7.0,
        }
        msg = Float32MultiArray()
        msg.data = [
            candidate_codes.get(result.selected_candidate_type, -1.0),
            float(result.hard_speed_limit),
            float(result.curvature_speed_limit),
            float(result.clearance_speed_limit),
            float(result.stopping_speed_limit),
            float(result.stability_speed_limit),
            float(result.raw_target_speed),
            float(result.rate_limited_speed),
            float(result.final_speed),
            float(result.preview_curvature),
            float(result.minimum_predicted_clearance),
            float(result.front_clearance),
            float(result.required_stopping_distance),
            reason_codes.get(result.reason, -1.0),
            1.0 if result.candidate_valid else 0.0,
            float(result.preview_distance),
            1.0 if result.emergency else 0.0,
            float(stability.steering_rate),
            float(stability.steering_jerk),
            float(stability.direction_change_rate),
            float(stability.candidate_switch_rate),
            float(result.acceleration_command),
            float(result.stopping_distance_margin),
            float(target_angle),
            float(previous_target_angle),
            float(target_angle_delta),
            float(target_angle_rate),
            float(dynamic_half_angle_deg),
            float(raw_direction_clearance),
            float(result.front_clearance),
            1.0 if recovery.active else 0.0,
            float(recovery.speed_mps),
            float(recovery.steering_rad),
            float(recovery.free_distance_m),
            float(recovery.minimum_clearance_m),
            float(recovery.score),
            {
                'not_requested': 0.0,
                'disabled': 1.0,
                'recovery_presteer': 2.0,
                'recovery_arc': 3.0,
                'recovery_clearance_below_minimum': 4.0,
                'primary_fallback_presteer': 5.0,
                'primary_fallback': 6.0,
                'alternative_clearance_gain_too_small': 7.0,
            }.get(recovery.reason, -1.0),
        ]
        self.adaptive_speed_debug_pub.publish(msg)

    def try_reachability_control(self, data, raw_ranges, frame_id):
        if not self.use_reachability_core:
            return False

        try:
            result = select_reachable_gap(
                ranges=raw_ranges,
                angle_min=float(data.angle_min),
                angle_increment=float(data.angle_increment),
                current_speed=float(self.last_reachability_speed),
                last_steer=float(self.last_reachability_steer),
                config=self.reachability_config,
            )
        except Exception as exc:
            self.get_logger().error(f"Reachability core failed: {exc}")
            if self.reachability_fallback_to_original:
                return False
            self.publish_reachability_diagnostics(0.0, -1.0, 0.0)
            self.publish_reachability_drive(data, 0.0, 0.0, frame_id, raw_ranges)
            return True

        if not result.valid:
            self.get_logger().warn(f"Reachability core invalid: {result.reason}")
            if self.reachability_fallback_to_original:
                return False
            self.publish_reachability_diagnostics(0.0, -1.0, 0.0)
            self.publish_reachability_drive(data, 0.0, 0.0, frame_id, raw_ranges)
            return True

        self.publish_reachability_diagnostics(
            result.free_distance,
            result.min_clearance,
            result.speed,
        )
        # 过滤后的实际发布值回写 last_*，保证下一帧 reachability 的
        # current_speed / last_steer 与真实执行一致
        published_steer, published_speed = self.publish_reachability_drive(
            data, result.steer, result.speed, frame_id, raw_ranges
        )
        self.last_reachability_steer = published_steer
        self.last_reachability_speed = published_speed
        self.get_logger().debug(
            "reachability steer=%.3f speed=%.3f free=%.2f clearance=%.2f unknown=%.2f score=%.2f"
            % (
                result.steer,
                result.speed,
                result.free_distance,
                result.min_clearance,
                result.unknown_ratio,
                result.score,
            )
        )
        return True

    def publish_reachability_diagnostics(self, front_clearance, risk_min_margin, reactive_speed_limit):
        front_msg = Float32()
        front_msg.data = (
            float(front_clearance)
            if math.isfinite(float(front_clearance))
            else 0.0
        )
        self.front_clearance_pub.publish(front_msg)

        margin_msg = Float32()
        margin_msg.data = (
            float(risk_min_margin)
            if math.isfinite(float(risk_min_margin))
            else -1.0
        )
        self.risk_min_margin_pub.publish(margin_msg)

        speed_msg = Float32()
        speed_msg.data = (
            float(reactive_speed_limit)
            if math.isfinite(float(reactive_speed_limit))
            else 0.0
        )
        self.reactive_speed_limit_pub.publish(speed_msg)

    def publish_reachability_drive(self, data, steering_angle, speed, frame_id, raw_ranges=None):
        drive_msg = AckermannDriveStamped()
        drive_msg.header = data.header
        drive_msg.drive.steering_angle = float(
            np.clip(
                steering_angle,
                -self.reachability_config.max_steer,
                self.reachability_config.max_steer,
            )
        )
        drive_msg.drive.speed = float(np.clip(speed, 0.0, self.reachability_config.max_speed))
        drive_msg = self.apply_command_speed_limit(drive_msg)

        # 【AC-ARPS】reachability 基础指令同样在发布前过滤（与原启发式共用同一安全层）
        if raw_ranges is not None:
            drive_msg = self.apply_predictive_shield(data, raw_ranges, drive_msg)

        drive_msg = self.apply_command_steering_limit(drive_msg)

        self.drive_pub.publish(drive_msg)

        marker_index = int(
            np.clip(90 + math.degrees(drive_msg.drive.steering_angle), 0, 180)
        )
        self.publish_arrow_marker(marker_index, frame_id)
        return float(drive_msg.drive.steering_angle), float(drive_msg.drive.speed)

    def _forward_min_clearance(self, raw_ranges, data, half_angle_deg=18.0):
        """前向 ±half_angle_deg 锥内最小有限距离（分辨率无关，用于障碍优先级门控）。"""
        r = np.asarray(raw_ranges, dtype=np.float64)
        if r.size == 0:
            return float('inf')
        angles = float(data.angle_min) + np.arange(r.size, dtype=np.float64) * float(data.angle_increment)
        half = math.radians(half_angle_deg)
        mask = (np.abs(angles) <= half) & np.isfinite(r) & (r > 0.05)
        if not np.any(mask):
            return float('inf')
        return float(np.min(r[mask]))

    # === 核心回调逻辑（完全保持原流程） ===
    def middle_line_callback(self, data):
        # 【AC-ARPS 位置一】必须在 nan_to_num 之前保存原始扫描：
        # inf=量程内无回波(自由空间)、NaN=无效测量，安全层需要这两种语义，
        # 不能吃后面"inf/NaN→0 再邻居填补"生成的虚构距离
        raw_ranges = np.asarray(data.ranges, dtype=np.float32).copy()
        current_frame = data.header.frame_id if data.header.frame_id else "laser"

        if self.try_reachability_control(data, raw_ranges, current_frame):
            return

        # 仿真器兼容性补丁：将 inf 转为 0，因为你的算法(fill_zeros)是专门处理0的
        # 如果不加这行，get_dis 拿到的都是 inf，算法会认为没有数据
        clean_ranges = np.nan_to_num(np.array(data.ranges), posinf=0.0, neginf=0.0)
        data.ranges = clean_ranges.tolist()

        # 初始化本轮变量
        self.dynamic_obs = False
        self.chaoche = False
        self.Follow = False
        self.D = 0.2
        print("###########################################################")
        
        # 1. 调用原来的 get_range 获取数据
        dis_90, inten_90 = self.get_range(data, -89, 91, True)
        dis_90 = dis_90[::-1]
        inten_90 = inten_90[::-1]
        dis_obs_90 = copy.deepcopy(dis_90)
        lenth_dis = len(dis_90)
        
        #方向变量
        left = 0
        right = 0
        Left_obs_orig = []
        Left_obs = []
        max_dis_num = []
        max_dir_num = []
        max_dis = 0 
        max_dir_range = 0
        max_dis_index = 0
        max_dir_index = 0
        
        self.pub_scan(dis_90, data.header)
        
        # 2. 滤波流程 (保持不变)
        dis_90 = self.fill_zeros_with_neighbors(dis_90) 
        inten_90 = self.fill_zeros_with_neighbors(inten_90) 
        dis_obs_90 = self.fill_zeros_with_neighbors(dis_obs_90) 
        
        dis_90_copy = tuple(dis_90)
        
        # 3. 找最大距离 (保持不变)
        for i in range(0,lenth_dis,1):
            if dis_90[i]>max_dis and i>20 and i<160:
                max_dis = dis_90[i]
                max_dis_index = i 
            if  dis_90[i] > DIR_DETECT_THRESHOLD:
                dis_90[i] = DIR_DETECT_THRESHOLD 
            if dis_obs_90[i] > OBS_DETECT_THRESHOLD:
                dis_obs_90[i] = OBS_DETECT_THRESHOLD 
                
        dis_90 = self.filter_anomalous_values(dis_90, max_distance = DIR_DETECT_THRESHOLD, angle_range=2)
        dis_obs_90 = self.filter_anomalous_values(dis_obs_90, max_distance = OBS_DETECT_THRESHOLD, angle_range=2)

        if max_dis_index < 89:
            left = 1
        else:
            right = 1

        # 4. 障碍物提取 (保持不变)
        for i in range(len(dis_90)):
            if dis_90[i]==0:
                pass # print("zero is ???????",i)

        for i in range(0,lenth_dis-2,1):
            if dis_obs_90[i]-dis_obs_90[i+1] > THRESHOLD_obs and len(Left_obs_orig)%2 ==0:
                Left_obs_orig.append(i+1)
            elif dis_obs_90[i+1]-dis_obs_90[i] > THRESHOLD_obs and len(Left_obs_orig)%2 ==1:
                Left_obs_orig.append(i)
        
        if len(Left_obs_orig)%2 == 1:
            print('error!!!!!!!!!!!!')
            Left_obs_orig.pop()
        
        left_obs_copy = copy.deepcopy(Left_obs_orig)
        Left_obs = self.filter_small_obstacles(Left_obs_orig,min_obstacle_size = 2)
        Left_obs = self.filter_obstacles_by_variance(Left_obs, dis_obs_90, variance_threshold=1.0)
        
        # 5. 障碍膨胀 (保持不变)
        if len(Left_obs)>0 :
            for i in range(0,int(len(Left_obs)/2),1):
                idx_mid = int((Left_obs[2*i]+Left_obs[2*i+1])/2)
                obs_middle = dis_obs_90[idx_mid]
                
                start_expand = int(max(Left_obs[2*i]-min((Left_obs[2*i+1]-Left_obs[2*i])/2*(4-obs_middle),10),0))
                end_expand = int(min(Left_obs[2*i+1]+min((Left_obs[2*i+1]-Left_obs[2*i])/2*(4-obs_middle),10),lenth_dis-1))

                for j in range(start_expand, end_expand, 1):
                    dis_obs_90[j] = obs_middle
                
                Left_obs[2*i]=start_expand
                Left_obs[2*i+1]=end_expand
            print("有障碍物，障碍物是",Left_obs)
        else:
            print("没有障碍物")

        # 6. 计算可行区域 (保持不变)
        if len(Left_obs)>0 :
            for i in range(0,int(len(Left_obs)/2)+1,1):
                if i == 0:
                    for j in range(Left_obs[0]-1,0,-1):
                        if dis_obs_90[j]<=dis_obs_90[Left_obs[0]+1]:
                            max_dis_num.append(j)
                            max_dis_num.append(Left_obs[0]+1)
                            break
                    if len(max_dis_num)==0:
                        for j in range(0,Left_obs[0]-1,1):
                            if dis_obs_90[j]>=dis_obs_90[Left_obs[0]+1]:
                                max_dis_num.append(j)
                                max_dis_num.append(Left_obs[0]+1)
                                break
                elif i < int(len(Left_obs)/2):
                    max_dis_num.append(Left_obs[2*i-1])
                    max_dis_num.append(Left_obs[2*i])
                elif i == int(len(Left_obs)/2):
                    for j in range(Left_obs[2*i-1]+1,lenth_dis-1,1):
                        if dis_obs_90[j]<=dis_obs_90[Left_obs[2*i-1]-1]:
                            max_dis_num.append(Left_obs[2*i-1]-1)
                            max_dis_num.append(j)
                            break

            max_dis_val = 0
            max_dis_index_temp = max_dis_index
            
            for i in range(0,int(len(max_dis_num)/2),1):
                if max_dis_val < max_dis_num[2*i+1] - max_dis_num[2*i] :
                    max_dis_val = max_dis_num[2*i+1] - max_dis_num[2*i]
                    max_dis_index = (max_dis_num[2*i+1] + max_dis_num[2*i])/2
                if left == 1 and max_dis_index < 90 and dis_obs_90[0]<dis_obs_90[lenth_dis-1]-1:
                    max_dis_index = max_dis_index+5*abs(dis_obs_90[lenth_dis-1]-dis_obs_90[0])
                elif right == 1 and max_dis_index > 90 and dis_obs_90[0]-1>dis_obs_90[lenth_dis-1]:
                    max_dis_index = max_dis_index-5*abs(dis_obs_90[lenth_dis-1]-dis_obs_90[0])

            print("max_dis_index_temp",max_dis_index_temp)
            if len(Left_obs) ==2 :
                if max_dis_index_temp >=89:
                    print("turn right")
                    if Left_obs[0] >=89:
                        max_dis_index = int((89+Left_obs[0])/2)
                    elif Left_obs[1] <=89:
                        max_dis_index = max_dis_index_temp
                    else:
                        max_dis_index = max_dis_index_temp
                else:
                    if Left_obs[0] >=89:
                        print("1")
                        max_dis_index = max_dis_index_temp
                    elif Left_obs[1] <=89:
                        print("2")
                        max_dis_index = int((89+Left_obs[1])/2)
                    else:
                        print("3")
                        max_dis_index = max_dis_index_temp
            if len(Left_obs) ==4:
                middle_temp = int((Left_obs[1]+Left_obs[2])/2)
                if max_dis_index_temp >=89:
                    if Left_obs[0] >= 89:
                        max_dis_index = int((89+Left_obs[0])/2)
                    elif Left_obs[1] <= 89 and middle_temp >89:
                        max_dis_index = int((Left_obs[1]+max_dis_index_temp)/2)
                    elif middle_temp <= 89 and Left_obs[2] >89:
                        max_dis_index = middle_temp
                    else:
                        max_dis_index = max_dis_index_temp
                else:
                    print("turn left")
                    if Left_obs[0] > 89:
                        max_dis_index = max_dis_index_temp
                    elif Left_obs[0] <= 89 and middle_temp >89:
                        max_dis_index = middle_temp
                    elif middle_temp <= 89 and Left_obs[3] >89:
                        max_dis_index = middle_temp
                    else:
                        max_dis_index = int((Left_obs[3] + 89)/2)

        # 7. 寻找最大距离区域 (保持不变)
        for i in range(0,lenth_dis-2,1):
            if dis_90[i]<DIR_DETECT_THRESHOLD and dis_90[i+1] == DIR_DETECT_THRESHOLD and len(max_dir_num)%2==0:
                max_dir_num.append(i+1)
            elif dis_90[i]==DIR_DETECT_THRESHOLD and dis_90[i+1] < DIR_DETECT_THRESHOLD and len(max_dir_num)%2==1:
                max_dir_num.append(i)

        if len(max_dir_num) % 2 == 1 and len(max_dir_num)!= 1:
            self.get_logger().error("出现单个不封闭区域，请检查障碍物检测逻辑")
            for i in range(0,lenth_dis-2,1):
                pass 
    
        # 转弯阶段
        if len(max_dir_num) == 1:
            if max_dir_num[0] < 90:     
                max_dir_index = int((max_dir_num[0])/2)
                print("\033[32m转弯阶段1左转，最大距离朝向: %s\033[0m" % (max_dir_index - lenth_dis/2))
            elif max_dir_num[0] > 90:
                max_dir_index = int((max_dir_num[0]+lenth_dis-2)/2)
                print("\033[32m转弯阶段1右转，最大距离朝向: %s\033[0m" % (max_dir_index - lenth_dis/2))
            self.GO_STARIGHT = 0
        
        if len(max_dir_num)==2:
            print("找到 %d 个最大距离区域，区域大小 %d" % ((int(len(max_dir_num)/2)), max_dir_num[1]-max_dir_num[0]))
            max_dir_index = int((max_dir_num[0]+max_dir_num[1])/2)
            max_dir_range = max_dir_num[1]-max_dir_num[0]

        if len(max_dir_num)>2:
            print("有多个最大距离区域，障碍物个数为:",len(Left_obs)/2)

            if len(Left_obs) > 0:
                self.dynamic_obs = self.DynamicObastcle(dis_list=dis_90,inten_list = inten_90, max_dir_num = max_dir_num, obs = Left_obs)
            
            cand_space = [] 
            cand_dirs = [] 
            for i in range(0,int(len(max_dir_num)/2),1):
                cand_space.append(max_dir_num[2*(i)+1]-max_dir_num[2*(i)])
                cand_dirs.append((max_dir_num[2*(i)+1]+max_dir_num[2*(i)])/2)
            cand_dir_id = np.where(np.array(cand_space)>18)[0] 
            if len(cand_dir_id)!=0:
                selected_dirs = np.array(cand_dirs)[cand_dir_id].tolist()
                max_dir_idx = np.argmin(selected_dirs)
                selected_ranges = np.array(cand_space)[cand_dir_id].tolist()
                max_dir_index = selected_dirs[max_dir_idx]
                max_dir_range = selected_ranges[max_dir_idx]
                cand_dir_chaoche_idx = np.where(np.array(cand_space)>30)[0]
                if self.dynamic_obs:
                    if cand_dir_chaoche_idx.size:
                        self.chaoche = True
                    else:
                        self.Follow = True
            else:
                cand_dir_id = np.argmax(np.array(cand_space))
                max_dir_index = cand_dirs[cand_dir_id]
                max_dir_range = cand_space[cand_dir_id]
                if self.dynamic_obs:
                    if len(max_dir_num) >= 3:
                        max_dir_index = int((max_dir_num[1] + max_dir_num[2]) / 2)
                    max_dir_range = max_dir_num[-1] - max_dir_num[0]
                    self.Follow = True

            if max_dir_index < 90:
                max_dir_index -= 2
            else:
                max_dir_index += 2

        print(max_dir_num,self.P)
        if max_dir_index >= 75 and max_dir_index <= 105:
            mean_straight = np.mean(dis_90_copy[80:100])
            self.GO_STARIGHT = 1
            self.TRANSITION = 0      
            if self.last_in_straight and max_dir_range > 20:
                print("在直道路段保持加速，最大距离朝向:", (max_dir_index - len(dis_90) / 2)," 加速空间范围：",max_dir_range)  
                self.speed_rate *= 1.35   
                if mean_straight > 11 and len(Left_obs) == 0:
                    limit_rate = 1.8
                elif mean_straight > 8 and len(Left_obs) == 0:
                    limit_rate = 1.5
                elif mean_straight > 7 and len(Left_obs) == 0:
                    limit_rate = 1.4
                else:
                    limit_rate = 1.3
                if self.speed_rate > limit_rate:
                    self.speed_rate = limit_rate
                
                print('速度增益', self.speed_rate)
            else:
                self.speed_rate = 1.4  
                
            self.last_in_straight = True    
        elif max_dir_index < 75 and max_dir_index > 0:
            print("\033[32m转弯阶段2左转，最大距离朝向: %s\033[0m" % (max_dir_index - lenth_dis/2))
            self.P = 1.5
            self.speed_rate = 1.3
            self.turn_rate = 0.8
            self.last_in_straight = False
        elif max_dir_index > 105:
            print("\033[32m转弯阶段2右转，最大距离朝向: %s\033[0m" % (max_dir_index - lenth_dis/2))
            self.P = 1.5
            self.speed_rate = 1.3
            self.turn_rate = 0.8
            self.last_in_straight = False
        
        #过渡路段或转弯路段
        normol = 1
        if len(max_dir_num) == 0:
            if self.GO_STARIGHT == 1 or self.TRANSITION == 1:
                for i in range(0,lenth_dis-2,1):
                    if dis_90[i+1] - dis_90[i] > THRESHOLD_TURN:
                        max_dir_index = int((i+1+len(dis_90)/2)/2)
                        self.get_logger().warn("进入过渡路段，前方左转，最大距离朝向: %f" % (max_dir_index-len(dis_90)/2))
                        self.P = 0.8
                        normol = 0
                    elif dis_90[i] - dis_90[i+1] > THRESHOLD_TURN:
                        max_dir_index = int((i+len(dis_90)/2)/2)
                        self.get_logger().warn("进入过渡路段，前方右转，最大距离朝向: %f" % (max_dir_index-len(dis_90)/2))
                        self.P = 0.8
                        normol = 0
                if normol == 1:
                    max_dir_index = self.last_max_dir_index
                    print("\033[38;5;208m隐藏款，无法判断方向，保持上一次动作并减速，最大距离朝向: %f\033[0m" % (max_dir_index-len(dis_90)/2))
                    
                    if self.last_in_normol:
                        self.speed_rate *= 1.2        
                        self.turn_rate *= 1.2
                        if self.speed_rate < 0.9:
                            self.speed_rate = 0.9
                        if self.turn_rate > 2.5:
                            self.turn_rate = 2.5
                    else:
                        self.speed_rate = 1.2         
                        self.turn_rate = 1.2
                    self.last_in_normol = True
                else:
                    self.speed_rate = 1.3             
                    self.turn_rate = 1.0
                    self.last_in_normol = False

                self.TRANSITION = 1
                self.GO_STARIGHT = 0

        dis_90[0] = dis_90[0] + 0.00001
        print("视野中最大距离是",max_dis)
        dis_90[lenth_dis-1] = dis_90[lenth_dis-1] +0.00001
        
        angle = 0
        if max_dir_index != 0:
            term1 = -max(math.exp(-max_dis/DIR_DETECT_THRESHOLD),0.7)*(max_dir_index-90)/360 *math.pi
            term2 = (dis_90[0]-dis_90[lenth_dis-1])/(dis_90[0]+dis_90[lenth_dis-1])
            print(f'term1:{term1}, term2:{term2}')
            if dis_90[0]/dis_90[lenth_dis-1]>3 or dis_90[lenth_dis-1]/dis_90[0]>3:
                self.D = 0.5
                print(f'边界！！！！！！！！！！！！！！！！')
                angle = 1.0 * term1 + 0.05 * term2
            else:
                angle = 1.0 * term1 + 0.02 * term2

        else:
            if dis_90[0]/dis_90[lenth_dis-1]>3 or dis_90[lenth_dis-1]/dis_90[0]>3: 
                angle = -max(math.exp(-max_dis/DIR_DETECT_THRESHOLD),0.7)*(max_dir_index-90)/360 *math.pi + 0.1*(dis_90[0]-dis_90[lenth_dis-1])/(dis_90[0]+dis_90[lenth_dis-1])
            else:
                angle = -max(math.exp(-max_dis/DIR_DETECT_THRESHOLD),0.7)*(max_dir_index-90)/360 *math.pi + 0.05*(dis_90[0]-dis_90[lenth_dis-1])/(dis_90[0]+dis_90[lenth_dis-1]) 

        angle, max_dir_index = self.apply_advisor_candidate_scoring(
            angle,
            max_dir_index,
            max_dir_num,
            dis_90,
            max_dis,
        )

        # —— 障碍优先级门控（spec 原则3）——
        # 任一情况：Follow/超车/动态障碍/激光无效/前方近障 → 立即取消赛车线偏置，用原 Battle Fast 2 目标。
        racing_front_min = self._forward_min_clearance(raw_ranges, data, half_angle_deg=18.0)
        racing_laser_invalid = (raw_ranges.size == 0) or not np.any(np.isfinite(raw_ranges))
        racing_safety_block = bool(
            self.Follow
            or self.chaoche
            or self.dynamic_obs
            or racing_laser_invalid
            or (math.isfinite(racing_front_min)
                and racing_front_min < self.racing_obstacle_front_distance)
        )
        racing_result = self.racing_line_advisor.compute(
            raw_ranges,
            float(data.angle_min),
            float(data.angle_increment),
            original_gap_angle=float(angle),
            speed=float(self.current_measured_speed() or self.base_speed_scale),
            obstacle_blocked=racing_safety_block,
        )
        # 被安全门控拦截时不允许全局赛车线覆盖再次启用赛车控车
        global_racing = None if racing_safety_block else self.compute_global_racing_override()
        if global_racing is not None:
            racing_result.enabled = True
            racing_result.path_valid = 1.0
            racing_result.active_controller = 1.0
            racing_result.target_lateral_bias = float(global_racing["offset"])
            racing_result.lookahead_target_x = float(global_racing["target_x"])
            racing_result.lookahead_target_y = float(global_racing["target_y"])
            racing_result.racing_target_angle = float(global_racing["angle"])
            racing_result.final_target_angle = float(global_racing["angle"])
            racing_result.estimated_curvature = float(global_racing["curvature"])
            racing_result.state_id = float(global_racing["phase"])
            racing_result.phase = -1.0 if global_racing["phase"] <= 2.0 else (0.0 if global_racing["phase"] == 3.0 else 1.0)
            racing_result.w_gap = 0.0
            racing_result.w_center = 0.0
            racing_result.w_racing = 1.0
            racing_result.fallback_reason = 0.0
        self.last_racing_result = racing_result
        self.publish_racing_line_debug(racing_result)
        self.publish_racing_line_markers(racing_result, current_frame, data.header.stamp)
        racing_controls_drive = bool(racing_result.enabled and racing_result.path_valid > 0.5)
        # 节点侧 NaN/Inf 兜底（advisor 已拦截，此处防御性二次检查）+ 安全门控二次确认
        racing_result_finite = (
            math.isfinite(float(racing_result.final_target_angle))
            and math.isfinite(float(racing_result.estimated_curvature))
        )
        if (not racing_result_finite) or racing_safety_block:
            racing_controls_drive = False
        if racing_controls_drive:
            angle = float(racing_result.final_target_angle)
            steering_angle = float(np.clip(angle, -math.pi / 4, math.pi / 4))
            self.last_angle = angle
            speed = self.base_speed_scale * (0.3 * math.exp(-np.clip(abs(steering_angle), 0, 0.5)) + 0.7)
            if int(round(racing_result.state_id)) in (2, 3):
                curvature_penalty = min(0.12, abs(racing_result.estimated_curvature) * 0.80)
                speed *= max(0.88, 1.0 - curvature_penalty)
            # 横向加速度限速：v ≤ sqrt(a_lat / |κ|)（spec: racing_max_lateral_accel）
            if self.racing_curvature_speed_enable:
                kappa = abs(float(racing_result.estimated_curvature))
                if math.isfinite(kappa) and kappa > 1e-4:
                    v_lat_limit = math.sqrt(self.racing_max_lateral_accel / kappa)
                    speed = min(speed, v_lat_limit)
            # 额外转向相关速度裕度（默认 gain=0 不生效）
            if self.racing_speed_margin_gain > 0.0:
                speed *= max(0.5, 1.0 - self.racing_speed_margin_gain * abs(steering_angle))
            if racing_result.minimum_predicted_clearance > 0.0 and racing_result.minimum_predicted_clearance < 0.55:
                clearance_scale = np.clip(
                    0.55 + 0.65 * (racing_result.minimum_predicted_clearance / 0.55),
                    0.45,
                    1.0,
                )
                speed *= float(clearance_scale)
        else:
            steering_angle = self.P* angle + self.D *(angle-self.last_angle)
            self.last_angle = angle

            speed = self.base_speed_scale*(0.3*math.exp(-np.clip(abs(angle),0,0.5))+0.7)

        # 赛车线状态节流日志（每 10 帧一条，避免 50Hz 刷屏；spec §5）
        if self.racing_debug:
            self._racing_log_counter += 1
            if self._racing_log_counter % 10 == 0:
                self.get_logger().info(
                    "racing state=%s corner=%s next=%s curv=%.4f(n%.4f m%.4f f%.4f) "
                    "bias=%.3f final=%.3f base_gap=%.3f fb=%.0f front_min=%.2f blocked=%s ctrl=%s"
                    % (
                        int(racing_result.state_id),
                        int(racing_result.locked_corner_direction),
                        int(racing_result.next_corner_direction),
                        float(racing_result.estimated_curvature),
                        float(racing_result.curvature_near),
                        float(racing_result.curvature_mid),
                        float(racing_result.curvature_far),
                        float(racing_result.target_lateral_bias),
                        float(racing_result.final_target_angle),
                        float(racing_result.original_gap_angle),
                        float(racing_result.fallback_reason),
                        racing_front_min,
                        racing_safety_block,
                        racing_controls_drive,
                    )
                )

        print("max_dir_index",max_dir_index)
        if not racing_controls_drive:
            steering_angle = self.turn_rate*steering_angle
        steering_angle = self.apply_advisor_steering_rate_limit(steering_angle)
        steering_angle = self.apply_advisor_steering_deadband(steering_angle)
        steering_angle = np.clip(steering_angle, -math.pi/4, math.pi/4)  
        if steering_angle > 0:    
            print("转向左转%f度"%(abs(steering_angle*180/math.pi)))
        else:
            print("转向右转%f度"%(abs(steering_angle*180/math.pi)))
        
        # 【修改】传入当前帧 Frame ID
        self.publish_arrow_marker(max_dir_index, current_frame)
        self.last_max_dir_index = max_dir_index
    
        drive_msg = AckermannDriveStamped()
        drive_msg.header = data.header # 保持同步
        drive_msg.drive.steering_angle = float(steering_angle)
        base_command_speed = float(speed if racing_controls_drive else self.speed_rate*speed)
        global_speed_limit = self.current_global_speed_limit()
        if global_speed_limit is not None:
            base_command_speed = float(min(base_command_speed, global_speed_limit))
        drive_msg.drive.speed= base_command_speed
        
        if self.Follow:
            print('\033[35m跟随！！22222！！跟随！！2222！！\033[0m')
            drive_msg.drive.speed = float(min(MIN_OBS_SPEED, base_command_speed))
        elif self.chaoche:
            drive_msg.drive.speed= base_command_speed
            print("""
            \033[31m   _____                         _____  
            \033[32m  / ____|                       / ____| 
            \033[33m | (___  _   _ _ __   ___ _ __  | |  __ 
            \033[34m  \___ \| | | | '_ \ / _ \ '__| | | |_ |
            \033[35m  ____) | |_| | |_) |  __/ |    | |__| |
            \033[36m |_____/ \__,_| .__/ \___|_|     \_____|
            \033[37m              | |                      
            \033[35m              |_|   \033[5m超车模式启动！！！\033[0m
            """)
            print("speed:",drive_msg.drive.speed)

        drive_msg = self.apply_raceline_local_planner(data, drive_msg)
        drive_msg = self.apply_adaptive_speed_schedule(data, raw_ranges, drive_msg)
        drive_msg = self.apply_command_speed_limit(drive_msg)
        
        # 【AC-ARPS 位置三】Follow/chaoche 已作用到基础速度之后、发布之前过滤：
        # 安全时完全透传；不安全时先只减速(保持δ)，减速仍不安全才加小幅转角残差
        drive_msg = self.apply_predictive_shield(data, raw_ranges, drive_msg)
        drive_msg = self.apply_command_steering_limit(drive_msg)
        self.drive_pub.publish(drive_msg)

def main(args=None):
    rclpy.init(args=args)
    battle_node = BattleVehicleNode()
    try:
        rclpy.spin(battle_node)
    except KeyboardInterrupt:
        pass
    finally:
        battle_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
