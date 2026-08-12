"""AC-ARPS：自适应保形 Ackermann 残差预测安全层核心。

Adaptive Conformal Ackermann Residual Predictive Shield (AC-ARPS)

与 battle_fast2 基础控制器的关系（残差式预测安全过滤器）：
- 本模块**不做方向决策**，只回答一个问题：
  「基础控制器当前准备发布的 (v_base, δ_base)，按 Ackermann 自行车模型
   外推 0.4~0.9 s，是否安全？」
- 判定安全时完全透传，速度和转角一位小数都不改（第 0 级）；
- 不安全时优先只按比例减速、保持 δ_base 不变（第 1 级）；
- 减速仍不安全时才叠加 |Δδ| ≤ max_steering_residual（默认约 6°）的
  小幅转角残差（第 2 级）；
- 所有候选都不安全时输出紧急制动 v=0（第 3 级），转角取已评估候选中
  预测净空最大的一个（"最不坏"的停车轨迹）。

三个可分别消融的机制（对应论文三个创新点）：
1. Ackermann 短时轨迹预测 + 三圆车体包络（几何净空评估）；
2. 连续两帧径向 closing speed 的保守型方向性 TTC（时间维风险）；
    3. 由上一帧短时位姿预测与下一帧 odom 实际位姿误差驱动的
       在线保形余量 q_t（Adaptive Conformal 思路的安全边界校准）。

运动学模型（离散 Ackermann 自行车模型，位姿参考点取后轴中心）：

    x_{k+1}   = x_k + v_k * cos(psi_k) * dt
    y_{k+1}   = y_k + v_k * sin(psi_k) * dt
    psi_{k+1} = psi_k + v_k / L * tan(delta_k) * dt

其中 v 为车速、delta 为前轮转角、L 为轴距。候选指令并非瞬间生效：
前 tau_delay 秒维持"上一帧实际发布"的 (v, δ)（控制/底盘延迟），
之后速度以 a_brake / a_accel 的斜率向候选值逼近、转角切换为候选值。
这使得"v=0 候选"评估的是真实的**制动包络**而不是瞬间停车，
第 2 级转角残差（边刹边微调方向）也因此有意义。

本文件刻意不依赖 ROS，只用 numpy + 标准库，方便离线单元测试与复用。
"""

import math
import time
from collections import deque

import numpy as np

# 介入级别常量
LEVEL_PASS = 0        # 原命令透传
LEVEL_SPEED = 1       # 仅减速
LEVEL_RESIDUAL = 2    # 减速 + 小幅转角残差
LEVEL_EMERGENCY = 3   # 紧急制动（无安全候选）

# 调试数组字段顺序（供 Float32MultiArray 使用，与 debug_to_array() 一致）
DEBUG_ARRAY_FIELDS = (
    "intervention_level",
    "base_speed",
    "suggested_speed",
    "base_steering",
    "suggested_steering",
    "applied",
    "predicted_clearance",
    "ttc",
    "conformal_margin",
    "effective_radius",
    "compute_time_ms",
    "num_points",
    "measured_speed",
    "prediction_speed",
    "speed_cap_applied",
    "risk_intervention_applied",
    "candidate_count",
    "feasible_candidate_count",
    "selected_residual",
    "intervention_reason_code",
    "estimated_actual_steering",
    "risk_score",
    "prediction_error_m",
)


def debug_to_array(debug):
    """把 filter() 返回的 debug dict 压成固定顺序的 float 列表（发调试话题用）。"""
    out = []
    for key in DEBUG_ARRAY_FIELDS:
        value = float(debug.get(key, 0.0))
        if not math.isfinite(value):
            # inf 的 TTC / 净空压到一个大数，避免 Float32MultiArray 出 inf
            value = 1.0e6 if value > 0 else -1.0e6
        out.append(value)
    return out


class AdaptiveConformalAckermannShield:
    """自适应保形 Ackermann 残差预测安全层。

    每帧调用一次 filter()。类内部维护三份跨帧状态：
    - 上一帧实际发布的 (v, δ)（延迟建模用）；
    - 上一帧原始扫描 + 时间戳（TTC 用）；
    - 保形残差窗口 + 上一帧对"本帧净空"的预测值（在线余量用）。
    """

    def __init__(
        self,
        # --- 车辆几何（务必按实车实测修改）---
        wheelbase=0.33,             # 轴距 L [m]（注意 vesc.yaml 里记录为 0.25，上车前核实）
        vehicle_length=0.50,        # 含前后悬的车身总长 [m]
        vehicle_width=0.30,         # 车宽 [m]
        laser_x_offset=0.12,        # 雷达原点在后轴前方的纵向偏移 [m]
        # --- 预测 ---
        prediction_dt=0.05,         # 预测步长 [s]
        min_horizon=0.40,           # 预测时域下限 [s]
        max_horizon=0.85,           # 预测时域上限 [s]
        tau_delay=0.16,             # 控制+底盘延迟 [s]（与 reachability_system_delay 对齐）
        a_brake=2.5,                # 制动减速度 [m/s^2]
        a_accel=2.0,                # 加速斜率 [m/s^2]（延迟建模用）
        # --- 分级介入 ---
        speed_scales=(1.00, 0.90, 0.75, 0.60, 0.40, 0.20, 0.0),   # 候选速度比例，从高到低
        residual_step=0.035,        # 转角残差步长 [rad]
        max_steering_residual=0.105,  # 最大转角残差 [rad] ≈ 6°
        # --- 安全余量 ---
        fixed_margin=0.08,          # 固定安全余量 [m]
        adaptive_margin_enabled=False,  # 在线保形余量开关（阶段 3 再打开）
        target_miscoverage=0.05,    # 保形失覆盖率 alpha
        conformal_window=200,       # 残差滑动窗口帧数
        conformal_min_samples=30,   # 少于该样本数时 q_t 记 0
        max_conformal_margin=0.08,  # q_t 上限 [m]，防止余量爆炸
        conformal_growth_rate=0.005,  # q_t 单帧最大增长 [m/frame]
        conformal_decay_rate=0.001,   # q_t 单帧衰减 [m/frame]
        # --- TTC ---
        ttc_emergency=0.35,         # TTC 低于此值 → 速度上限压到 0 [s]
        ttc_slow=1.20,              # TTC 低于此值开始线性限速 [s]
        ttc_percentile=20.0,        # 扇区内 TTC 取的分位数（抗单点噪声）
        ttc_sector_half_width=0.35,  # 以未来行进方向为中心的扇区半宽 [rad]
        ttc_clearance_gate=0.20,    # 预测净空高于该值时忽略孤立 TTC 限速 [m]
        ttc_min_closing=0.10,       # 视为"接近中"的最小径向速度 [m/s]
        ttc_min_points=5,           # 少于该数量的接近点则本帧 TTC 记 inf
        # --- 扫描预处理 ---
        max_scan_points=90,         # 角度分桶取最近点后的目标点数
        roi_half_angle=2.4,         # 参与碰撞检查的点的方位角半宽 [rad]（后轴系）
        roi_radius=6.0,             # 参与碰撞检查的点的最大距离 [m]
        min_valid_beams=10,         # 有效+确认空旷 beam 少于此数 → 感知降级
        degraded_speed_cap=0.5,     # 感知降级时的速度上限 [m/s]
        # --- 输出限幅与模式 ---
        max_speed=2.7,              # 输出速度上限 [m/s]
        max_steer=math.pi / 4.0,    # 输出转角限幅 [rad]
        shadow_mode=True,           # 影子模式：只记录建议，不修改输出（阶段 0）
        speed_only=True,            # 只允许减速，不允许转角残差（阶段 1）
    ):
        if vehicle_length <= 0.0 or vehicle_width <= 0.0 or wheelbase <= 0.0:
            raise ValueError("vehicle geometry must be positive")
        self.wheelbase = float(wheelbase)
        self.vehicle_length = float(vehicle_length)
        self.vehicle_width = float(vehicle_width)
        self.laser_x_offset = float(laser_x_offset)

        self.prediction_dt = float(prediction_dt)
        self.min_horizon = float(min_horizon)
        self.max_horizon = float(max_horizon)
        self.tau_delay = float(tau_delay)
        self.a_brake = max(float(a_brake), 1e-3)
        self.a_accel = max(float(a_accel), 1e-3)

        self.speed_scales = tuple(float(s) for s in speed_scales)
        self.residual_step = float(residual_step)
        self.max_steering_residual = float(max_steering_residual)

        self.fixed_margin = float(fixed_margin)
        self.adaptive_margin_enabled = bool(adaptive_margin_enabled)
        self.target_miscoverage = float(np.clip(target_miscoverage, 0.001, 0.5))
        self.conformal_min_samples = int(conformal_min_samples)
        self.max_conformal_margin = float(max_conformal_margin)
        self.conformal_growth_rate = max(float(conformal_growth_rate), 0.0)
        self.conformal_decay_rate = max(float(conformal_decay_rate), 0.0)

        self.ttc_emergency = float(ttc_emergency)
        self.ttc_slow = max(float(ttc_slow), self.ttc_emergency + 1e-3)
        self.ttc_percentile = float(ttc_percentile)
        self.ttc_sector_half_width = float(ttc_sector_half_width)
        self.ttc_clearance_gate = float(ttc_clearance_gate)
        self.ttc_min_closing = float(ttc_min_closing)
        self.ttc_min_points = int(ttc_min_points)

        self.max_scan_points = max(int(max_scan_points), 8)
        self.roi_half_angle = float(roi_half_angle)
        self.roi_radius = float(roi_radius)
        self.min_valid_beams = int(min_valid_beams)
        self.degraded_speed_cap = float(degraded_speed_cap)

        self.max_speed = float(max_speed)
        self.max_steer = float(max_steer)
        self.shadow_mode = bool(shadow_mode)
        self.speed_only = bool(speed_only)

        # --- 三圆车体包络（完整覆盖 车长 x 车宽 矩形）---
        # 后悬 = (车长 - 轴距)/2（车身相对轴距居中的近似，可按实车再调）
        rear_overhang = max((self.vehicle_length - self.wheelbase) / 2.0, 0.0)
        seg = self.vehicle_length / 6.0
        # 三个圆心沿车身纵轴均布（后轴系坐标），半径取矩形覆盖圆半径
        self.circle_offsets = np.array(
            [-rear_overhang + seg, -rear_overhang + 3.0 * seg, -rear_overhang + 5.0 * seg],
            dtype=np.float64,
        )
        self.circle_radius_geom = math.hypot(seg, self.vehicle_width / 2.0)
        # TTC 用：车头最前端到雷达原点的纵向距离（径向 TTC 的距离修正量）
        self.front_reach_from_laser = (
            float(self.circle_offsets[-1]) + self.circle_radius_geom - self.laser_x_offset
        )

        # --- 跨帧状态 ---
        self._last_cmd_speed = 0.0        # 上一帧实际发布的速度（延迟建模）
        self._last_cmd_steer = 0.0        # 上一帧实际发布的转角
        self._prev_ranges = None          # 上一帧原始 ranges（TTC）
        self._prev_valid = None
        self._prev_stamp = None
        self._frame_dt = 0.05             # 帧间隔滑动估计 [s]
        self._scores = deque(maxlen=int(conformal_window))  # 保形残差窗口
        self._q_t = 0.0                    # 速率限制后的在线保形余量
        self._pred_next_clearance = None  # legacy diagnostic, not used for q_t
        self._last_observed_pose = None
        self._pending_pred_pose = None
        self._last_pose_prediction_error = 0.0
        self.frames_processed = 0

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def prime(self, speed, steering):
        """用外部信息（如里程计/上一条指令）初始化延迟建模的当前指令估计。"""
        self._last_cmd_speed = float(speed)
        self._last_cmd_steer = float(steering)

    def reset_state(self, speed=0.0, steering=0.0):
        """Reset temporal/TTC/conformal state after simulator or vehicle reset."""
        self._reset_temporal_state()
        self._last_cmd_speed = float(speed)
        self._last_cmd_steer = float(steering)
        self.frames_processed = 0

    def update_odometry_pose(self, x, y, yaw, stamp_sec=None):
        """Update adaptive conformal scores from real odometry prediction error."""
        stamp = None if stamp_sec is None else float(stamp_sec)
        pose = (float(x), float(y), float(yaw), stamp)
        previous = self._last_observed_pose
        pending = self._pending_pred_pose
        if previous is not None and pending is not None:
            x0, y0, yaw0, stamp0 = previous
            dt_ok = True
            if stamp is not None and stamp0 is not None:
                dt = stamp - stamp0
                dt_ok = 1e-4 <= dt <= 0.5
            dx_w = pose[0] - x0
            dy_w = pose[1] - y0
            if dt_ok and math.hypot(dx_w, dy_w) <= 1.5:
                c = math.cos(yaw0)
                s = math.sin(yaw0)
                dx_local = c * dx_w + s * dy_w
                dy_local = -s * dx_w + c * dy_w
                dyaw = self._wrap_angle(pose[2] - yaw0)
                px, py, pyaw = pending
                err_xy = math.hypot(dx_local - px, dy_local - py)
                err_yaw = abs(self._wrap_angle(dyaw - pyaw))
                score = err_xy + 0.25 * self.vehicle_length * err_yaw
                if math.isfinite(score) and 0.0 <= score <= 2.0:
                    self._last_pose_prediction_error = float(score)
                    self._scores.append(float(score))
                    self._update_conformal_margin()
            self._pending_pred_pose = None
        self._last_observed_pose = pose

    @property
    def conformal_margin(self):
        """当前在线保形余量 q_t [m]（未启用或样本不足时为 0）。"""
        if not self.adaptive_margin_enabled:
            return 0.0
        return float(np.clip(self._q_t, 0.0, self.max_conformal_margin))

    @property
    def effective_radius(self):
        """当前有效安全半径 = 三圆几何半径 + 固定余量 + 保形余量 [m]。"""
        return self.circle_radius_geom + self.fixed_margin + self.conformal_margin

    def filter(
        self,
        ranges,
        angle_min,
        angle_increment,
        range_min,
        range_max,
        base_speed,
        base_steering,
        stamp_sec,
        measured_speed=None,
        measured_steering=None,
    ):
        """对基础控制器的 (base_speed, base_steering) 做预测安全过滤。

        必须用**未经 nan_to_num / 补零处理的原始 ranges** 调用；
        inf 表示量程内无回波（自由空间），NaN 表示无效测量，两者语义不同。

        返回 (safe_speed, safe_steering, debug_dict)。
        shadow_mode 下返回值恒等于基础指令，建议值写在 debug 里。
        """
        t_start = time.perf_counter()
        base_speed = float(base_speed)
        base_steering = float(base_steering)
        measured_speed_value = (
            float(measured_speed)
            if measured_speed is not None and math.isfinite(float(measured_speed))
            else float(self._last_cmd_speed)
        )
        measured_steering_value = (
            float(measured_steering)
            if measured_steering is not None and math.isfinite(float(measured_steering))
            else float(self._last_cmd_steer)
        )
        measured_speed_value = max(measured_speed_value, 0.0)
        capped_base_speed = float(np.clip(base_speed, 0.0, self.max_speed))
        speed_cap_applied = capped_base_speed < base_speed - 1e-9
        # Prediction starts from actual vehicle speed, then accounts for what the
        # command can physically reach during the delay window.
        prediction_speed = max(
            measured_speed_value,
            min(capped_base_speed, measured_speed_value + self.a_accel * self.tau_delay),
        )

        # ---- 1. 帧间隔估计 ----
        stamp_sec = float(stamp_sec)
        if self._prev_stamp is not None:
            dt = stamp_sec - self._prev_stamp
            if 1e-3 < dt < 0.5:
                self._frame_dt = 0.8 * self._frame_dt + 0.2 * dt
            elif not (0.0 < dt < 2.0):
                # 时间戳异常跳变（如 rosbag 回放循环）：重置跨帧状态
                self._reset_temporal_state()

        # ---- 2. 扫描预处理（原始 inf/NaN 语义保留）----
        r_raw = np.asarray(ranges, dtype=np.float64).ravel()
        points, n_info, angles = self._preprocess_scan(
            r_raw, angle_min, angle_increment, range_min, range_max
        )
        degraded = n_info < self.min_valid_beams

        # ---- 3. 当前有效安全半径（固定余量 + 保形余量）----
        q_t = self.conformal_margin
        r_eff = self.circle_radius_geom + self.fixed_margin + q_t

        # 当前位姿的实际观测净空（保形分数用，不含任何余量）
        clearance_now = self._pose_clearance(points)

        # ---- 4. 倒车 / 停车指令直接透传（本层只保护前向运动）----
        if base_speed < 0.05:
            ttc_dir = self._update_ttc(r_raw, angle_min, angle_increment,
                                       range_min, range_max, stamp_sec,
                                       direction=0.0)
            self._finish_frame(
                executed_speed=base_speed, executed_steer=base_steering,
                pred_pose=(0.0, 0.0, 0.0), points=points,
                clearance_now=clearance_now, stamp_sec=stamp_sec,
            )
            debug = self._make_debug(
                level=LEVEL_PASS, reason="base_stop_or_reverse",
                base_speed=base_speed, base_steering=base_steering,
                suggested_speed=base_speed, suggested_steering=base_steering,
                c_min=clearance_now - r_eff, ttc=ttc_dir, q_t=q_t, r_eff=r_eff,
                n_points=points.shape[0], t_start=t_start, degraded=degraded,
                measured_speed=measured_speed_value, prediction_speed=prediction_speed,
                estimated_actual_steering=measured_steering_value,
                speed_cap_applied=False, candidate_count=1,
                feasible_candidate_count=1, selected_residual=0.0,
                risk_score=0.0,
            )
            return base_speed, base_steering, debug

        # ---- 5. 预测时域 H(v) = clip(tau + v/a_brake, min, max) ----
        v_ref = prediction_speed
        horizon = float(np.clip(
            self.tau_delay + v_ref / self.a_brake, self.min_horizon, self.max_horizon
        ))
        n_steps = max(int(math.ceil(horizon / self.prediction_dt)), 2)

        # ---- 6. 第 0 级：评估基础指令本身 ----
        c_base, poses_base = self._evaluate_candidates(
            np.array([capped_base_speed]), np.array([base_steering]),
            points, r_eff, n_steps,
            initial_speed=measured_speed_value,
            initial_steer=measured_steering_value,
        )
        c_base = float(c_base[0])
        base_poses = poses_base[0]

        # ---- 7. 方向性保守 TTC（以基础轨迹末端方向为扇区中心）----
        end_x, end_y = base_poses[-1, 0], base_poses[-1, 1]
        direction = math.atan2(end_y, end_x) if (end_x * end_x + end_y * end_y) > 1e-6 else 0.0
        ttc_dir = self._update_ttc(r_raw, angle_min, angle_increment,
                                   range_min, range_max, stamp_sec,
                                   direction=direction)

        # TTC → 速度上限：ttc >= slow 不限速；<= emergency 压到 0；中间线性
        ttc_active = bool(degraded or c_base <= self.ttc_clearance_gate)
        if (not ttc_active) or ttc_dir >= self.ttc_slow:
            ttc_cap = self.max_speed
        elif ttc_dir <= self.ttc_emergency:
            ttc_cap = 0.0
        else:
            ratio = (ttc_dir - self.ttc_emergency) / (self.ttc_slow - self.ttc_emergency)
            ttc_cap = capped_base_speed * ratio
        speed_cap = min(self.max_speed, ttc_cap)
        if degraded:
            speed_cap = min(speed_cap, self.degraded_speed_cap)

        # ---- 8. 分级决策 ----
        level = LEVEL_PASS
        reason = "pass_through"
        chosen_speed, chosen_steer = capped_base_speed, base_steering
        chosen_c, chosen_poses = c_base, base_poses
        selected_residual = 0.0
        candidate_count = 1

        base_clear_ok = c_base > 0.0
        base_speed_ok = capped_base_speed <= speed_cap + 1e-9
        feasible_candidate_count = int(base_clear_ok and base_speed_ok)

        if not (base_clear_ok and base_speed_ok):
            # 记录第 0 级失败原因（论文统计介入原因用）
            fail = []
            if not base_clear_ok:
                fail.append("clearance")
            if not base_speed_ok:
                fail.append("ttc" if ttc_cap < base_speed else "degraded")
            fail_reason = "+".join(fail)

            # --- 联合候选优化：速度比例 × 转角残差，一次性评估 ---
            if self.speed_only:
                residuals = (0.0,)
            else:
                residuals = (0.0,) + tuple(self._residual_list())
            v_list, d_list, residual_list = [], [], []
            for scale in self.speed_scales:
                for residual in residuals:
                    steer = float(np.clip(base_steering + residual, -self.max_steer, self.max_steer))
                    v_list.append(float(scale * capped_base_speed))
                    d_list.append(steer)
                    residual_list.append(float(steer - base_steering))
            v_arr = np.asarray(v_list, dtype=np.float64)
            d_arr = np.asarray(d_list, dtype=np.float64)
            residual_arr = np.asarray(residual_list, dtype=np.float64)
            c_all, poses_all = self._evaluate_candidates(
                v_arr, d_arr, points, r_eff, n_steps,
                initial_speed=measured_speed_value,
                initial_steer=measured_steering_value,
            )
            candidate_count += int(v_arr.size)
            feasible = (c_all > 0.0) & (v_arr <= speed_cap + 1e-9)
            feasible_candidate_count += int(np.count_nonzero(feasible))

            if np.any(feasible):
                scores = self._candidate_cost(
                    v_arr, d_arr, residual_arr, c_all, capped_base_speed, base_steering
                )
                scores = np.where(feasible, scores, np.inf)
                idx = int(np.argmin(scores))
                chosen_speed = float(v_arr[idx])
                chosen_steer = float(d_arr[idx])
                selected_residual = float(residual_arr[idx])
                chosen_c = float(c_all[idx])
                chosen_poses = poses_all[idx]
                if abs(selected_residual) > 1e-6 and chosen_speed > 0.05:
                    level = LEVEL_RESIDUAL
                    reason = "steer_residual:" + fail_reason
                else:
                    level = LEVEL_SPEED
                    reason = "speed_only:" + fail_reason
            else:
                # --- 第 3 级：无安全候选，紧急制动并选预测净空最大的停车转角 ---
                zero_mask = v_arr < 1e-9
                if np.any(zero_mask):
                    idx = int(np.argmax(np.where(zero_mask, c_all, -np.inf)))
                    best_stop_steer = float(d_arr[idx])
                    best_stop_c = float(c_all[idx])
                    best_stop_poses = poses_all[idx]
                else:
                    idx = int(np.argmax(c_all))
                    best_stop_steer = float(d_arr[idx])
                    best_stop_c = float(c_all[idx])
                    best_stop_poses = poses_all[idx]
                level = LEVEL_EMERGENCY
                reason = "emergency_brake:" + fail_reason
                chosen_speed = 0.0
                chosen_steer = best_stop_steer
                chosen_c, chosen_poses = best_stop_c, best_stop_poses

        # ---- 9. 输出限幅 ----
        chosen_speed = float(np.clip(chosen_speed, 0.0, self.max_speed))
        chosen_steer = float(np.clip(chosen_steer, -self.max_steer, self.max_steer))

        # ---- 10. 影子模式：只记录建议，输出保持基础指令 ----
        if self.shadow_mode:
            out_speed, out_steer = base_speed, base_steering
            executed_poses = base_poses
        else:
            out_speed, out_steer = chosen_speed, chosen_steer
            executed_poses = chosen_poses

        # ---- 11. 保形状态更新（用"实际会被执行"的轨迹预测下一帧净空）----
        pred_idx = int(np.clip(round(self._frame_dt / self.prediction_dt) - 1,
                               0, executed_poses.shape[0] - 1))
        pred_pose = (
            float(executed_poses[pred_idx, 0]),
            float(executed_poses[pred_idx, 1]),
            float(executed_poses[pred_idx, 2]),
        )
        self._finish_frame(
            executed_speed=out_speed, executed_steer=out_steer,
            pred_pose=pred_pose, points=points,
            clearance_now=clearance_now, stamp_sec=stamp_sec,
        )

        debug = self._make_debug(
            level=level, reason=reason,
            base_speed=base_speed, base_steering=base_steering,
                suggested_speed=chosen_speed, suggested_steering=chosen_steer,
            c_min=chosen_c, ttc=ttc_dir, q_t=q_t, r_eff=r_eff,
            n_points=points.shape[0], t_start=t_start, degraded=degraded,
            measured_speed=measured_speed_value, prediction_speed=prediction_speed,
            estimated_actual_steering=measured_steering_value,
            speed_cap_applied=speed_cap_applied,
            candidate_count=candidate_count,
            feasible_candidate_count=feasible_candidate_count,
            selected_residual=selected_residual,
            risk_score=float(max(0.0, -chosen_c) + (0.0 if ttc_dir >= self.ttc_slow else self.ttc_slow - ttc_dir)),
            nominal_poses=base_poses,
            selected_poses=chosen_poses,
            candidate_poses=locals().get("poses_all", None),
            candidate_clearances=locals().get("c_all", None),
            candidate_feasible=locals().get("feasible", None),
        )
        return out_speed, out_steer, debug

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------

    def _reset_temporal_state(self):
        """时间戳异常时重置所有依赖帧间连续性的状态。"""
        self._prev_ranges = None
        self._prev_valid = None
        self._prev_stamp = None
        self._pred_next_clearance = None
        self._last_observed_pose = None
        self._pending_pred_pose = None
        self._last_pose_prediction_error = 0.0
        self._scores.clear()
        self._q_t = 0.0

    def _residual_list(self):
        """生成转角残差序列：(-step, +step, -2*step, +2*step, ...)。"""
        residuals = []
        n = int(round(self.max_steering_residual / max(self.residual_step, 1e-6)))
        for k in range(1, n + 1):
            residuals.append(-k * self.residual_step)
            residuals.append(+k * self.residual_step)
        return residuals

    def _candidate_cost(self, speeds, steerings, residuals, clearances,
                        base_speed, base_steering):
        """Joint speed/steering candidate objective.

        Progress retention dominates: a small steering residual is preferred
        over a large speed loss when both are safe.  Zero residual remains best
        for ordinary L1 cases with comparable speed.
        """
        base = max(float(base_speed), 1e-6)
        speed_loss = np.maximum(base - speeds, 0.0) / base
        steer_norm = np.abs(residuals) / max(self.max_steering_residual, self.residual_step, 1e-6)
        speed_change = np.abs(speeds - self._last_cmd_speed) / base
        steer_change = np.abs(steerings - self._last_cmd_steer) / max(self.max_steer, 1e-6)
        clearance_penalty = 1.0 / np.maximum(clearances + 0.05, 0.05)
        return (
            20.0 * speed_loss * speed_loss
            + 0.35 * steer_norm * steer_norm
            + 0.15 * speed_change * speed_change
            + 0.10 * steer_change * steer_change
            + 0.02 * clearance_penalty
        )

    def _preprocess_scan(self, r_raw, angle_min, angle_increment, range_min, range_max):
        """原始扫描 → 后轴系障碍点集（角度分桶保留每桶最近点）。

        - NaN / 低于 range_min：无效测量，直接剔除（不参与碰撞，也不算空旷）；
        - inf / 达到 range_max：量程内无回波，视为自由空间（不生成障碍点）；
        - 其余为有效回波，变换到后轴坐标系后按方位角分桶取最近点降采样。
        """
        n = r_raw.size
        if n == 0 or angle_increment == 0.0:
            return np.empty((0, 2)), 0, np.empty(0)

        angles = angle_min + np.arange(n, dtype=np.float64) * angle_increment
        finite = np.isfinite(r_raw)
        lower = max(float(range_min), 0.05)
        upper = float(range_max) * 0.999 if range_max > 0 else np.inf
        valid = finite & (r_raw > lower) & (r_raw < upper)
        free = np.isposinf(r_raw) | (finite & (r_raw >= upper) & (r_raw > 0))
        n_info = int(np.count_nonzero(valid) + np.count_nonzero(free))

        if not np.any(valid):
            return np.empty((0, 2)), n_info, angles

        r_v = r_raw[valid]
        a_v = angles[valid]
        # 雷达系 → 后轴系（雷达在后轴前方 laser_x_offset 处，无旋转）
        px = r_v * np.cos(a_v) + self.laser_x_offset
        py = r_v * np.sin(a_v)
        pr = np.hypot(px, py)
        pa = np.arctan2(py, px)

        roi = (np.abs(pa) <= self.roi_half_angle) & (pr <= self.roi_radius)
        if not np.any(roi):
            return np.empty((0, 2)), n_info, angles
        px, py, pr, pa = px[roi], py[roi], pr[roi], pa[roi]

        if px.size <= self.max_scan_points:
            return np.column_stack((px, py)), n_info, angles

        # 角度分桶，每桶保留距离最近的原始点（保守降采样，不产生量化位移）
        span = 2.0 * self.roi_half_angle
        bucket = np.clip(
            ((pa + self.roi_half_angle) / span * self.max_scan_points).astype(np.int64),
            0, self.max_scan_points - 1,
        )
        order = np.lexsort((pr, bucket))
        _, first_idx = np.unique(bucket[order], return_index=True)
        keep = order[first_idx]
        return np.column_stack((px[keep], py[keep])), n_info, angles

    def _control_profiles(self, v_cmds, d_cmds, n_steps,
                          initial_speed=None, initial_steer=None):
        """构造各候选的 (速度, 转角) 时间剖面，包含控制延迟与加减速斜率。

        延迟窗口 [0, tau_delay) 内维持上一帧实际发布的指令；
        之后速度按 a_brake / a_accel 向候选值逼近（闭式解），转角切换为候选值。
        """
        dt = self.prediction_dt
        times = np.arange(n_steps, dtype=np.float64) * dt  # 每步起始时刻
        elapsed = np.maximum(times - self.tau_delay, 0.0)  # 延迟后的经过时间

        v0 = self._last_cmd_speed if initial_speed is None else float(initial_speed)
        d0 = self._last_cmd_steer if initial_steer is None else float(initial_steer)
        dv_target = v_cmds[:, None] - v0  # (n_cand, 1)
        dv = np.clip(
            dv_target,
            -self.a_brake * elapsed[None, :],
            self.a_accel * elapsed[None, :],
        )
        v_prof = np.maximum(v0 + dv, 0.0)  # 不允许倒车
        in_delay = times[None, :] < self.tau_delay
        d_prof = np.where(in_delay, d0, d_cmds[:, None])
        return v_prof, d_prof

    def _evaluate_candidates(self, v_cmds, d_cmds, points, r_eff, n_steps,
                             initial_speed=None, initial_steer=None):
        """向量化评估候选集合：Ackermann 前推 + 三圆净空。

        返回 (c_min (n_cand,), poses (n_cand, n_steps, 3))。
        c_min = 预测轨迹上所有位姿、三个包络圆到所有障碍点的最小距离 - r_eff。
        无障碍点时 c_min 取 roi_radius（视为完全空旷）。
        """
        v_cmds = np.asarray(v_cmds, dtype=np.float64)
        d_cmds = np.clip(np.asarray(d_cmds, dtype=np.float64),
                         -self.max_steer, self.max_steer)
        n_cand = v_cmds.size
        dt = self.prediction_dt

        v_prof, d_prof = self._control_profiles(
            v_cmds, d_cmds, n_steps, initial_speed=initial_speed,
            initial_steer=initial_steer,
        )

        # 逐步积分自行车模型（步数 <= 18，循环开销可忽略；候选维度向量化）
        x = np.zeros(n_cand)
        y = np.zeros(n_cand)
        psi = np.zeros(n_cand)
        poses = np.empty((n_cand, n_steps, 3), dtype=np.float64)
        tan_L = np.tan(d_prof) / self.wheelbase
        for k in range(n_steps):
            vk = v_prof[:, k]
            x = x + vk * np.cos(psi) * dt
            y = y + vk * np.sin(psi) * dt
            psi = psi + vk * tan_L[:, k] * dt
            poses[:, k, 0] = x
            poses[:, k, 1] = y
            poses[:, k, 2] = psi

        if points.shape[0] == 0:
            return np.full(n_cand, self.roi_radius), poses

        # 三圆圆心：(n_cand, n_steps, 3)
        cos_psi = np.cos(poses[:, :, 2])
        sin_psi = np.sin(poses[:, :, 2])
        cx = poses[:, :, 0:1] + self.circle_offsets[None, None, :] * cos_psi[:, :, None]
        cy = poses[:, :, 1:2] + self.circle_offsets[None, None, :] * sin_psi[:, :, None]

        # 到所有障碍点的最小平方距离：(n_cand, n_steps, 3, n_pts) → min
        dx = cx[:, :, :, None] - points[None, None, None, :, 0]
        dy = cy[:, :, :, None] - points[None, None, None, :, 1]
        d2 = dx * dx + dy * dy
        min_d = np.sqrt(d2.min(axis=(1, 2, 3)))
        return min_d - r_eff, poses

    def _pose_clearance(self, points, pose=(0.0, 0.0, 0.0)):
        """单一位姿的观测净空：三圆到障碍点的最小距离 - 几何半径（不含余量）。"""
        if points.shape[0] == 0:
            return float(self.roi_radius)
        x, y, psi = pose
        cx = x + self.circle_offsets * math.cos(psi)
        cy = y + self.circle_offsets * math.sin(psi)
        dx = cx[:, None] - points[None, :, 0]
        dy = cy[:, None] - points[None, :, 1]
        min_d = math.sqrt(float((dx * dx + dy * dy).min()))
        return min_d - self.circle_radius_geom

    def _update_ttc(self, r_raw, angle_min, angle_increment,
                    range_min, range_max, stamp_sec, direction):
        """连续两帧径向 closing speed 的保守型方向性 TTC。

        对未来行进方向 ±ttc_sector_half_width 扇区内、正在接近的 beam 计算
        TTC_i = max(r_i - 车头前伸距, 0.01) / closing_i，取低分位数（抗噪声）。
        该 TTC 含自车运动分量，属于保守估计。返回后同时缓存本帧扫描。
        """
        ttc = float("inf")
        n = r_raw.size
        lower = max(float(range_min), 0.05)
        upper = float(range_max) * 0.999 if range_max > 0 else np.inf
        finite = np.isfinite(r_raw)
        valid_now = finite & (r_raw > lower) & (r_raw < upper)

        if (
            self._prev_ranges is not None
            and self._prev_ranges.size == n
            and self._prev_stamp is not None
        ):
            dt = stamp_sec - self._prev_stamp
            if 1e-3 < dt < 0.5:
                angles = angle_min + np.arange(n, dtype=np.float64) * angle_increment
                # 扇区角度差归一化到 [-pi, pi]
                diff = np.arctan2(np.sin(angles - direction), np.cos(angles - direction))
                sector = np.abs(diff) <= self.ttc_sector_half_width
                both = valid_now & self._prev_valid & sector
                if np.any(both):
                    closing = (self._prev_ranges[both] - r_raw[both]) / dt
                    approaching = closing > self.ttc_min_closing
                    if np.count_nonzero(approaching) >= self.ttc_min_points:
                        r_eff = np.maximum(
                            r_raw[both][approaching] - self.front_reach_from_laser, 0.01
                        )
                        ttc_all = r_eff / closing[approaching]
                        ttc = float(np.percentile(ttc_all, self.ttc_percentile))

        # 缓存本帧供下一帧使用
        self._prev_ranges = r_raw.copy()
        self._prev_valid = valid_now
        return ttc

    def _finish_frame(self, executed_speed, executed_steer,
                      pred_pose, points, clearance_now, stamp_sec):
        """帧末状态更新：记录短时位姿预测和已执行指令。"""
        # q_t is updated by update_odometry_pose() from real pose prediction
        # error, not from clearance/TTC accumulation.
        self._pending_pred_pose = (
            float(pred_pose[0]),
            float(pred_pose[1]),
            float(pred_pose[2]),
        )
        if points.shape[0] > 0:
            self._pred_next_clearance = self._pose_clearance(points, pred_pose)
        else:
            self._pred_next_clearance = None

        self._last_cmd_speed = float(executed_speed)
        self._last_cmd_steer = float(executed_steer)
        self._prev_stamp = float(stamp_sec)
        self.frames_processed += 1
        self._update_conformal_margin()

    def _update_conformal_margin(self):
        if not self.adaptive_margin_enabled:
            self._q_t = 0.0
            return
        if len(self._scores) < max(self.conformal_min_samples, 2):
            target = 0.0
        else:
            target = float(
                np.quantile(np.asarray(self._scores), 1.0 - self.target_miscoverage)
            )
            target = float(np.clip(target, 0.0, self.max_conformal_margin))
        if target > self._q_t:
            self._q_t = min(target, self._q_t + self.conformal_growth_rate)
        else:
            self._q_t = max(target, self._q_t - self.conformal_decay_rate)

    @staticmethod
    def _reason_code(reason):
        if reason.startswith("pass"):
            return 0
        if "ttc" in reason:
            return 1
        if "clearance" in reason:
            return 2
        if "degraded" in reason:
            return 3
        if "base_stop" in reason:
            return 4
        return 9

    @staticmethod
    def _wrap_angle(angle):
        return math.atan2(math.sin(float(angle)), math.cos(float(angle)))

    def _make_debug(self, level, reason, base_speed, base_steering,
                    suggested_speed, suggested_steering, c_min, ttc,
                    q_t, r_eff, n_points, t_start, degraded,
                    measured_speed=0.0, prediction_speed=0.0,
                    estimated_actual_steering=0.0, risk_score=0.0,
                    speed_cap_applied=False, candidate_count=0,
                    feasible_candidate_count=0, selected_residual=0.0,
                    nominal_poses=None, selected_poses=None,
                    candidate_poses=None, candidate_clearances=None,
                    candidate_feasible=None):
        applied = (not self.shadow_mode) and (
            abs(suggested_speed - base_speed) > 1e-9
            or abs(suggested_steering - base_steering) > 1e-9
        )
        risk_intervention = int(level) > LEVEL_PASS
        debug = {
            "intervention_level": int(level),
            "intervention_reason": reason,
            "base_speed": float(base_speed),
            "base_steering": float(base_steering),
            "suggested_speed": float(suggested_speed),
            "suggested_steering": float(suggested_steering),
            "applied": bool(applied),
            "predicted_clearance": float(c_min),
            "ttc": float(ttc),
            "conformal_margin": float(q_t),
            "effective_radius": float(r_eff),
            "compute_time_ms": (time.perf_counter() - t_start) * 1000.0,
            "num_points": int(n_points),
            "sensor_degraded": bool(degraded),
            "shadow_mode": bool(self.shadow_mode),
            "measured_speed": float(measured_speed),
            "prediction_speed": float(prediction_speed),
            "speed_cap_applied": bool(speed_cap_applied),
            "risk_intervention_applied": bool(risk_intervention and applied),
            "candidate_count": int(candidate_count),
            "feasible_candidate_count": int(feasible_candidate_count),
            "selected_residual": float(selected_residual),
            "intervention_reason_code": int(self._reason_code(reason)),
            "estimated_actual_steering": float(estimated_actual_steering),
            "risk_score": float(risk_score),
            "prediction_error_m": float(self._last_pose_prediction_error),
        }
        if nominal_poses is not None:
            debug["nominal_poses"] = nominal_poses
        if selected_poses is not None:
            debug["selected_poses"] = selected_poses
        if candidate_poses is not None:
            debug["candidate_poses"] = candidate_poses
        if candidate_clearances is not None:
            debug["candidate_clearances"] = candidate_clearances
        if candidate_feasible is not None:
            debug["candidate_feasible"] = candidate_feasible
        return debug
