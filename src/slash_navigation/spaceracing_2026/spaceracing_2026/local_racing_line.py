"""Lightweight local racing-line advisor for battle_fast2.

The advisor estimates left/right track boundaries from the forward LaserScan,
fits a local center curve, and returns a constrained local target angle.  It is
deliberately local and cheap: no map, no global MPC, no learned model.
"""

import math
from dataclasses import dataclass

import numpy as np


PHASE_STRAIGHT_HOLD = 0
PHASE_PREPARE_OUTSIDE = 1
PHASE_TURN_IN = 2
PHASE_APEX = 3
PHASE_EXIT_RELEASE = 4
PHASE_NEXT_CORNER_TRANSITION = 5

PHASE_NAMES = {
    PHASE_STRAIGHT_HOLD: "STRAIGHT_HOLD",
    PHASE_PREPARE_OUTSIDE: "PREPARE_OUTSIDE",
    PHASE_TURN_IN: "TURN_IN",
    PHASE_APEX: "APEX",
    PHASE_EXIT_RELEASE: "EXIT_RELEASE",
    PHASE_NEXT_CORNER_TRANSITION: "NEXT_CORNER_TRANSITION",
}

ACTIVE_CONTROLLER_FALLBACK = 0
ACTIVE_CONTROLLER_PATH = 1
ACTIVE_CONTROLLER_STRAIGHT_HOLD = 2


@dataclass
class RacingPathPoint:
    x_local: float
    y_local: float
    s: float
    centerline_offset: float
    left_clearance: float
    right_clearance: float
    curvature: float
    phase: float


@dataclass
class RacingLineResult:
    enabled: bool = False
    confidence: float = 0.0
    estimated_track_width: float = 0.0
    estimated_curvature: float = 0.0
    target_lateral_bias: float = 0.0
    original_gap_angle: float = 0.0
    corridor_center_angle: float = 0.0
    racing_target_angle: float = 0.0
    final_target_angle: float = 0.0
    left_clearance: float = 0.0
    right_clearance: float = 0.0
    compute_time_ms: float = 0.0
    phase: float = 0.0  # -1 entry/setup, 0 apex/clip, +1 exit/release
    curvature_near: float = 0.0
    curvature_mid: float = 0.0
    curvature_far: float = 0.0
    angle_delta: float = 0.0
    fallback_reason: float = 0.0
    turn_direction: float = 0.0
    turn_confidence: float = 0.0
    usable_half_width: float = 0.0
    corridor_center_offset: float = 0.0
    lookahead_distance: float = 0.0
    lookahead_target_x: float = 0.0
    lookahead_target_y: float = 0.0
    w_gap: float = 0.0
    w_center: float = 0.0
    w_racing: float = 0.0
    state_id: float = float(PHASE_STRAIGHT_HOLD)
    locked_corner_direction: float = 0.0
    detected_corner_direction: float = 0.0
    corner_confidence: float = 0.0
    corner_start_distance: float = 0.0
    estimated_apex_distance: float = 0.0
    estimated_exit_distance: float = 0.0
    corner_peak_curvature: float = 0.0
    next_corner_direction: float = 0.0
    minimum_predicted_clearance: float = 0.0
    prepare_anchor_x: float = 0.0
    prepare_anchor_y: float = 0.0
    entry_anchor_x: float = 0.0
    entry_anchor_y: float = 0.0
    apex_anchor_x: float = 0.0
    apex_anchor_y: float = 0.0
    exit_anchor_x: float = 0.0
    exit_anchor_y: float = 0.0
    path_points: tuple = ()
    path_id: float = 0.0
    corner_id: float = 0.0
    path_age_frames: float = 0.0
    path_replanned: float = 0.0
    replan_reason: float = 0.0
    path_valid: float = 0.0
    active_controller: float = float(ACTIVE_CONTROLLER_FALLBACK)
    controller_blend_alpha: float = 0.0
    straight_hold_enabled: float = 0.0
    actual_lateral_offset: float = 0.0
    fallback_enter_count: float = 0.0
    fallback_exit_count: float = 0.0
    fallback_duration_frames: float = 0.0


class LocalRacingLineAdvisor:
    """Compute a local outside-inside-out target inside fitted boundaries."""

    def __init__(
        self,
        enabled=True,
        strength=0.35,
        min_confidence=0.55,
        min_wall_clearance=0.55,
        max_lateral_bias=0.25,
        preview_distance=2.4,
        smoothing=0.78,
        min_track_width=1.0,
        max_track_width=5.0,
        curvature_gain=3.0,
        max_angle_delta=0.24,
        vehicle_half_width=0.145,
        uncertainty_margin=0.05,
        entry_bias_fraction=0.65,
        apex_bias_fraction=0.70,
        exit_bias_fraction=0.55,
        lookahead_min=1.8,
        lookahead_max=5.0,
        lookahead_speed_gain=0.85,
        lookahead_curvature_gain=5.0,
        wheelbase=0.25,
        # —— 以下为可调阈值/几何参数（默认值与原硬编码一致，向后兼容）——
        # 曲率进入/退出/直道阈值（1/m）。右弯 κ<0、左弯 κ>0。
        entry_curvature_threshold=0.010,
        exit_curvature_threshold=0.0045,
        straight_curvature_threshold=0.0055,
        # near/mid/far 三段前视曲率探针的 x 上限（m）。
        near_lookahead=3.0,
        mid_lookahead=7.0,
        far_lookahead=12.0,
        # 横向目标单帧最大变化量（m）与状态最小持续帧数。
        max_target_lateral_step=0.09,
        minimum_state_frames=16,
        # 曲率时域 EMA 系数（0=不滤波，1=冻结；过大延迟、过小噪声）。
        curvature_filter_alpha=0.5,
        # 前方最小可视距离（m），低于此视为视野不足而回退。
        min_forward_visibility=2.0,
        # 低曲率持续多少帧后复位弯道状态（滞回，防止收紧弯被误判为出弯）。
        low_curvature_reset_frames=18,
    ):
        self.enabled = bool(enabled)
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.min_confidence = float(np.clip(min_confidence, 0.0, 1.0))
        self.min_wall_clearance = max(float(min_wall_clearance), 0.0)
        self.max_lateral_bias = max(float(max_lateral_bias), 0.0)
        self.preview_distance = max(float(preview_distance), 0.5)
        self.smoothing = float(np.clip(smoothing, 0.0, 0.98))
        self.min_track_width = max(float(min_track_width), 0.1)
        self.max_track_width = max(float(max_track_width), self.min_track_width)
        self.curvature_gain = max(float(curvature_gain), 0.0)
        self.max_angle_delta = max(float(max_angle_delta), 0.0)
        self.vehicle_half_width = max(float(vehicle_half_width), 0.0)
        self.uncertainty_margin = max(float(uncertainty_margin), 0.0)
        self.entry_bias_fraction = float(np.clip(entry_bias_fraction, 0.0, 1.0))
        self.apex_bias_fraction = float(np.clip(apex_bias_fraction, 0.0, 1.0))
        self.exit_bias_fraction = float(np.clip(exit_bias_fraction, 0.0, 1.0))
        self.lookahead_min = max(float(lookahead_min), 0.5)
        self.lookahead_max = max(float(lookahead_max), self.lookahead_min)
        self.lookahead_speed_gain = max(float(lookahead_speed_gain), 0.0)
        self.lookahead_curvature_gain = max(float(lookahead_curvature_gain), 0.0)
        self.wheelbase = max(float(wheelbase), 1e-3)
        self._last_angle = 0.0
        self._last_angle_step = 0.0
        self._filtered_target_lateral_bias = 0.0
        self._filtered_samples = None
        self._state_id = PHASE_STRAIGHT_HOLD
        self._state_age_frames = 0
        self._lock_age_frames = 0
        self._low_curvature_frames = 0
        self._fallback_frames = 0
        self._locked_corner_direction = 0.0
        self._filtered_detected_direction = 0.0
        self._candidate_direction = 0.0
        self._candidate_direction_frames = 0
        self._no_corner_frames = 0
        self._next_corner_direction = 0.0
        self._corner_start_distance = 0.0
        self._estimated_apex_distance = 0.0
        self._estimated_exit_distance = 0.0
        self._corner_peak_curvature = 0.0
        self.entry_curvature_threshold = max(float(entry_curvature_threshold), 1e-5)
        self.exit_curvature_threshold = max(float(exit_curvature_threshold), 1e-5)
        self.straight_curvature_threshold = max(float(straight_curvature_threshold), 1e-5)
        self.entry_confidence_threshold = max(self.min_confidence, 0.32)
        self.exit_confidence_threshold = 0.25
        self.minimum_state_frames = max(int(minimum_state_frames), 1)
        self.direction_lock_timeout_frames = 520
        self.max_target_lateral_step = max(float(max_target_lateral_step), 0.0)
        self.near_lookahead = max(float(near_lookahead), 0.5)
        self.mid_lookahead = max(float(mid_lookahead), self.near_lookahead + 0.5)
        self.far_lookahead = max(float(far_lookahead), self.mid_lookahead + 0.5)
        self.curvature_filter_alpha = float(np.clip(curvature_filter_alpha, 0.0, 1.0))
        self.min_forward_visibility = max(float(min_forward_visibility), 0.5)
        self.low_curvature_reset_frames = max(int(low_curvature_reset_frames), 1)
        self.max_steering_step = 0.045
        self.max_steering_jerk = 0.035
        # 曲率时域滤波状态
        self._filtered_curvature = 0.0
        self._filtered_curvature_initialized = False
        self.last_boundary_samples = None
        self._path_id = 0
        self._corner_id = 0
        self._locked_path_points = ()
        self._locked_path_state_id = None
        self._locked_path_turn_sign = 0.0
        self._locked_path_corner_id = 0
        self._locked_path_anchors = {}
        self._path_age_frames = 0
        self._last_replan_time_s = -1.0e9
        self.min_path_replan_period_s = 0.12
        self.max_locked_path_age_frames = 32
        self.max_sensor_hold_frames = 160
        self._fallback_active = False
        self._fallback_enter_count = 0
        self._fallback_exit_count = 0
        self._fallback_duration_frames = 0
        self._last_track_width = 0.0
        self._last_curvature = 0.0
        self._last_curvature_near = 0.0
        self._last_curvature_mid = 0.0
        self._last_curvature_far = 0.0
        self._last_confidence = 0.0
        self._last_usable_half_width = 0.0
        self._last_min_predicted_clearance = 0.0

    def compute(self, ranges, angle_min, angle_increment, original_gap_angle, speed=0.0,
                obstacle_blocked=False):
        import time

        t0 = time.perf_counter()
        original_gap_angle = float(original_gap_angle)
        if not self.enabled:
            return RacingLineResult(
                enabled=False,
                original_gap_angle=original_gap_angle,
                final_target_angle=original_gap_angle,
                fallback_reason=1.0,
                compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 障碍优先级高于赛车线：前方近障/动态障碍/Follow/超车/激光无效等
        # 由节点汇总为 obstacle_blocked，立即回退到原始 gap 方向，不做任何赛车偏置。
        if obstacle_blocked:
            return self._fallback(original_gap_angle, t0, reason=10.0)

        # 前方可视距离：前向 ±15° 锥内最远有效 beam（inf=无回波=开阔，按远距离计）。
        # 用原始 ranges 而非墙面点，避免平行直墙无近中心点时误判为视野不足。
        forward_visibility = self._forward_visibility(ranges, angle_min, angle_increment)
        if forward_visibility < self.min_forward_visibility:
            self.last_boundary_samples = None
            return self._hold_locked_path_or_fallback(
                original_gap_angle, t0, speed=speed, reason=11.0
            )
        points = self._scan_to_points(ranges, angle_min, angle_increment)
        samples = self._sample_boundaries(points)
        if samples is None:
            self.last_boundary_samples = None
            return self._hold_locked_path_or_fallback(original_gap_angle, t0, speed=speed, reason=2.0)

        xs, left_y, right_y = samples
        width = left_y - right_y
        nominal_width = float(np.percentile(width, 70)) if width.size else 0.0
        valid_width = (
            (width >= self.min_track_width)
            & (width <= self.max_track_width)
            & (width >= 0.72 * max(nominal_width, self.min_track_width))
            & (width <= 1.35 * max(nominal_width, self.min_track_width))
        )
        if np.count_nonzero(valid_width) < 4:
            return self._hold_locked_path_or_fallback(original_gap_angle, t0, speed=speed, reason=3.0)

        xs = xs[valid_width]
        left_y = left_y[valid_width]
        right_y = right_y[valid_width]
        width = width[valid_width]
        xs, left_y, right_y = self._filter_boundary_samples(xs, left_y, right_y)
        width = left_y - right_y
        self.last_boundary_samples = (xs.copy(), left_y.copy(), right_y.copy())
        center_y = 0.5 * (left_y + right_y)

        try:
            degree = 3 if xs.size >= 7 and (float(xs.max()) - float(xs.min())) >= 5.0 else 2
            coeff = np.polyfit(xs, center_y, deg=degree)
        except np.linalg.LinAlgError:
            return self._hold_locked_path_or_fallback(original_gap_angle, t0, speed=speed, reason=4.0)
        coeff = np.asarray(coeff, dtype=np.float64)
        # polyfit 奇异或数值溢出会产出 NaN/Inf，必须拦截，否则曲率/角度会传播非有限值
        if not np.all(np.isfinite(coeff)):
            return self._hold_locked_path_or_fallback(original_gap_angle, t0, speed=speed, reason=4.0)
        speed = float(max(speed, 0.0))
        preview_x = float(np.clip(max(self.preview_distance, 2.8 + 0.85 * speed), xs.min(), xs.max()))
        center_at_preview = float(np.polyval(coeff, preview_x))
        track_width = float(np.median(width))

        fit_y = np.polyval(coeff, xs)
        residual = float(np.sqrt(np.mean((fit_y - center_y) ** 2)))
        width_iqr = float(np.percentile(width, 75) - np.percentile(width, 25))
        width_score = float(np.clip(1.0 - width_iqr / max(track_width, 1e-3), 0.0, 1.0))
        fit_score = float(np.clip(1.0 - residual / max(0.5 * track_width, 1e-3), 0.0, 1.0))
        point_score = float(np.clip(xs.size / 8.0, 0.0, 1.0))
        confidence = width_score * fit_score * point_score
        if confidence < self.min_confidence:
            return self._hold_locked_path_or_fallback(
                original_gap_angle, t0, confidence=confidence, speed=speed, reason=5.0
            )

        near_hi = min(self.near_lookahead, float(xs.max()))
        mid_hi = min(max(near_hi + 0.5, self.mid_lookahead), float(xs.max()))
        far_hi = min(max(mid_hi + 0.5, self.far_lookahead), float(xs.max()))
        curvature_near = self._segment_curvature_from_samples(
            xs, center_y, coeff, max(0.6, float(xs.min())), near_hi
        )
        curvature_mid = self._segment_curvature_from_samples(
            xs, center_y, coeff, min(self.near_lookahead, float(xs.max())), mid_hi
        )
        curvature_far = self._segment_curvature_from_samples(
            xs, center_y, coeff, min(self.mid_lookahead, float(xs.max())), far_hi
        )
        curvatures = np.asarray([curvature_near, curvature_mid, curvature_far], dtype=np.float64)
        if not np.all(np.isfinite(curvatures)):
            return self._hold_locked_path_or_fallback(original_gap_angle, t0, speed=speed, reason=4.0)
        curvature = float(curvatures[int(np.argmax(np.abs(curvatures)))])
        # 曲率时域 EMA 滤波：抑制近场单帧噪声导致的曲率爆炸与正负抖动，
        # alpha 越大越平滑但延迟越大（spec §3.3）。
        if self.curvature_filter_alpha > 0.0:
            if self._filtered_curvature_initialized:
                curvature = float(
                    self.curvature_filter_alpha * self._filtered_curvature
                    + (1.0 - self.curvature_filter_alpha) * curvature
                )
            else:
                self._filtered_curvature_initialized = True
            self._filtered_curvature = float(curvature)
        raw_detected_direction, corner_confidence = self._detect_corner_direction(
            curvature_near, curvature_mid, curvature_far, confidence
        )
        detected_direction = self._stabilize_detected_direction(raw_detected_direction, corner_confidence)
        (
            corner_start,
            apex_distance,
            exit_distance,
            peak_curvature,
            next_direction,
        ) = self._estimate_corner_event_from_samples(xs, center_y, coeff, detected_direction)
        self._update_state_machine(
            detected_direction=detected_direction,
            corner_confidence=corner_confidence,
            curvature_near=curvature_near,
            curvature_mid=curvature_mid,
            curvature_far=curvature_far,
            corner_start=corner_start,
            apex_distance=apex_distance,
            exit_distance=exit_distance,
            peak_curvature=peak_curvature,
            next_direction=next_direction,
            speed=speed,
        )
        turn_sign = float(self._locked_corner_direction)

        usable_half_width = max(
            0.0,
            0.5 * track_width
            - self.vehicle_half_width
            - self.min_wall_clearance
            - self.uncertainty_margin,
        )
        max_safe_bias = min(self.max_lateral_bias, usable_half_width)

        if max_safe_bias <= 1e-3:
            return self._hold_locked_path_or_fallback(
                original_gap_angle, t0, confidence=confidence, speed=speed, reason=6.0
            )

        path_replanned, replan_reason = self._select_or_replan_path(
            coeff=coeff,
            xs=xs,
            left_y=left_y,
            right_y=right_y,
            turn_sign=turn_sign,
            usable_half_width=usable_half_width,
            confidence=confidence,
            now_s=t0,
        )
        if not self._locked_path_points:
            return self._hold_locked_path_or_fallback(
                original_gap_angle, t0, confidence=confidence, speed=speed, reason=6.0
            )
        path_points = self._locked_path_points

        lookahead = self._lookahead(float(speed), abs(curvature))
        target = self._path_target_for_state(path_points, self._state_id, turn_sign, lookahead)
        if target is None:
            return self._hold_locked_path_or_fallback(
                original_gap_angle, t0, confidence=confidence, speed=speed, reason=7.0
            )

        corridor_angle = math.atan2(center_at_preview, preview_x)
        target_x = max(float(target.x_local), 0.1)
        target_y = float(target.y_local)
        left_at_target = float(np.interp(target_x, xs, left_y))
        right_at_target = float(np.interp(target_x, xs, right_y))
        center_at_target = float(np.polyval(coeff, target_x))
        desired_bias = float(target.centerline_offset)
        # 直道时目标回到中线（spec: 直道保持接近赛道中线），由速率限幅平滑过渡，不瞬间横移
        if self._state_id == PHASE_STRAIGHT_HOLD and abs(curvature) < self.straight_curvature_threshold:
            desired_bias = 0.0
        actual_bias = self._rate_limit_target_bias(desired_bias, max_safe_bias)
        if self._state_id == PHASE_STRAIGHT_HOLD and abs(curvature) < self.straight_curvature_threshold:
            if abs(actual_bias) < 0.065:
                actual_bias = 0.0
                self._filtered_target_lateral_bias = 0.0
        if abs(actual_bias - target.centerline_offset) > 1e-6:
            target_y = center_at_target + actual_bias
        tracking_angle = self._path_tracking_angle(target_x, target_y)
        near_center_x = float(np.clip(1.2, xs.min(), xs.max()))
        current_lateral_offset = -float(np.polyval(coeff, near_center_x))
        current_left_clearance, current_right_clearance = self._current_side_clearances(points)
        wall_avoid_angle = self._wall_clearance_correction(current_left_clearance, current_right_clearance)
        tracking_angle += wall_avoid_angle
        if self._state_id == PHASE_STRAIGHT_HOLD:
            w_racing = 1.0
            w_center = 0.0
            w_gap = 0.0
        else:
            w_racing = 1.0
            w_center = 0.0
            w_gap = 0.0
        blended = w_racing * tracking_angle + w_center * corridor_angle + w_gap * original_gap_angle
        max_abs_angle = min(self.max_angle_delta, math.atan2(max(max_safe_bias, 1e-6), max(0.55 * target_x, 0.35)))
        blended = float(np.clip(blended, -max_abs_angle, max_abs_angle))
        effective_smoothing = self.smoothing
        if self._state_id in (PHASE_PREPARE_OUTSIDE, PHASE_TURN_IN):
            effective_smoothing = min(effective_smoothing, 0.45)
        filtered = effective_smoothing * self._last_angle + (1.0 - effective_smoothing) * blended
        final_angle = self._rate_limit_steering(filtered)
        # 任何数值异常导致最终角非有限，立即回退原始 gap（spec: 结果含 NaN/Inf → 回退原算法）
        if not math.isfinite(final_angle):
            return self._fallback(original_gap_angle, t0, reason=12.0)
        phase = self._legacy_phase_value(self._state_id)
        min_predicted_clearance = min(
            min((p.left_clearance for p in path_points), default=0.0),
            min((p.right_clearance for p in path_points), default=0.0),
            current_left_clearance,
            current_right_clearance,
        )
        anchors = self._path_anchors(path_points)
        self._fallback_frames = 0
        self._record_fallback_state(False)
        active_controller = (
            ACTIVE_CONTROLLER_STRAIGHT_HOLD
            if self._state_id == PHASE_STRAIGHT_HOLD
            else ACTIVE_CONTROLLER_PATH
        )
        self._last_track_width = track_width
        self._last_curvature = float(curvature)
        self._last_curvature_near = float(curvature_near)
        self._last_curvature_mid = float(curvature_mid)
        self._last_curvature_far = float(curvature_far)
        self._last_confidence = float(confidence)
        self._last_usable_half_width = float(usable_half_width)
        self._last_min_predicted_clearance = float(min_predicted_clearance)

        return RacingLineResult(
            enabled=True,
            confidence=float(confidence),
            estimated_track_width=track_width,
            estimated_curvature=float(curvature),
            target_lateral_bias=float(desired_bias),
            original_gap_angle=original_gap_angle,
            corridor_center_angle=float(corridor_angle),
            racing_target_angle=float(tracking_angle),
            final_target_angle=float(final_angle),
            left_clearance=float(left_at_target - target_y - self.vehicle_half_width),
            right_clearance=float(target_y - right_at_target - self.vehicle_half_width),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            phase=float(phase),
            curvature_near=float(curvature_near),
            curvature_mid=float(curvature_mid),
            curvature_far=float(curvature_far),
            angle_delta=float(final_angle - original_gap_angle),
            fallback_reason=0.0,
            turn_direction=float(turn_sign),
            turn_confidence=float(confidence),
            usable_half_width=float(usable_half_width),
            corridor_center_offset=float(center_at_target),
            lookahead_distance=float(lookahead),
            lookahead_target_x=float(target.x_local),
            lookahead_target_y=float(target_y),
            w_gap=float(w_gap),
            w_center=float(w_center),
            w_racing=float(w_racing),
            state_id=float(self._state_id),
            locked_corner_direction=float(self._locked_corner_direction),
            detected_corner_direction=float(detected_direction),
            corner_confidence=float(corner_confidence),
            corner_start_distance=float(self._corner_start_distance),
            estimated_apex_distance=float(self._estimated_apex_distance),
            estimated_exit_distance=float(self._estimated_exit_distance),
            corner_peak_curvature=float(self._corner_peak_curvature),
            next_corner_direction=float(self._next_corner_direction),
            minimum_predicted_clearance=float(min_predicted_clearance),
            prepare_anchor_x=float(anchors.get("prepare", (0.0, 0.0))[0]),
            prepare_anchor_y=float(anchors.get("prepare", (0.0, 0.0))[1]),
            entry_anchor_x=float(anchors.get("entry", (0.0, 0.0))[0]),
            entry_anchor_y=float(anchors.get("entry", (0.0, 0.0))[1]),
            apex_anchor_x=float(anchors.get("apex", (0.0, 0.0))[0]),
            apex_anchor_y=float(anchors.get("apex", (0.0, 0.0))[1]),
            exit_anchor_x=float(anchors.get("exit", (0.0, 0.0))[0]),
            exit_anchor_y=float(anchors.get("exit", (0.0, 0.0))[1]),
            path_points=tuple(path_points),
            path_id=float(self._path_id),
            corner_id=float(self._corner_id),
            path_age_frames=float(self._path_age_frames),
            path_replanned=float(1.0 if path_replanned else 0.0),
            replan_reason=float(replan_reason),
            path_valid=1.0,
            active_controller=float(active_controller),
            controller_blend_alpha=1.0,
            straight_hold_enabled=float(1.0 if self._state_id == PHASE_STRAIGHT_HOLD else 0.0),
            actual_lateral_offset=float(current_lateral_offset),
            fallback_enter_count=float(self._fallback_enter_count),
            fallback_exit_count=float(self._fallback_exit_count),
            fallback_duration_frames=float(self._fallback_duration_frames),
        )

    def _fallback(self, original_gap_angle, t0, confidence=0.0, reason=9.0):
        import time

        self._fallback_frames += 1
        self._record_fallback_state(True)
        self._last_angle = (
            self.smoothing * self._last_angle
            + (1.0 - self.smoothing) * float(original_gap_angle)
        )
        self._last_angle_step = 0.0
        return RacingLineResult(
            enabled=False,
            confidence=float(confidence),
            original_gap_angle=float(original_gap_angle),
            final_target_angle=float(original_gap_angle),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            fallback_reason=float(reason),
            state_id=float(self._state_id),
            locked_corner_direction=float(self._locked_corner_direction),
            detected_corner_direction=float(self._filtered_detected_direction),
            next_corner_direction=float(self._next_corner_direction),
            corner_start_distance=float(self._corner_start_distance),
            estimated_apex_distance=float(self._estimated_apex_distance),
            estimated_exit_distance=float(self._estimated_exit_distance),
            corner_peak_curvature=float(self._corner_peak_curvature),
            path_points=(),
            path_id=float(self._path_id),
            corner_id=float(self._corner_id),
            path_age_frames=float(self._path_age_frames),
            replan_reason=float(reason),
            active_controller=float(ACTIVE_CONTROLLER_FALLBACK),
            fallback_enter_count=float(self._fallback_enter_count),
            fallback_exit_count=float(self._fallback_exit_count),
            fallback_duration_frames=float(self._fallback_duration_frames),
        )

    def _record_fallback_state(self, active):
        active = bool(active)
        if active and not self._fallback_active:
            self._fallback_enter_count += 1
            self._fallback_duration_frames = 0
        elif not active and self._fallback_active:
            self._fallback_exit_count += 1
            self._fallback_duration_frames = 0
        self._fallback_active = active
        if active:
            self._fallback_duration_frames += 1

    def _path_tracking_angle(self, target_x, target_y):
        target_x = max(float(target_x), 0.1)
        target_y = float(target_y)
        dist2 = max(target_x * target_x + target_y * target_y, 1e-6)
        heading_angle = math.atan2(target_y, target_x)
        pure_pursuit = math.atan2(2.0 * self.wheelbase * target_y, dist2)
        return 0.66 * heading_angle + 0.34 * pure_pursuit

    def _current_side_clearances(self, points):
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return float("inf"), float("inf")
        near = arr[(arr[:, 0] > 0.15) & (arr[:, 0] < 1.65) & (np.abs(arr[:, 1]) < 2.5)]
        if near.shape[0] == 0:
            return float("inf"), float("inf")
        left = near[near[:, 1] > 0.0, 1]
        right = near[near[:, 1] < 0.0, 1]
        left_clearance = float(np.percentile(left, 12) - self.vehicle_half_width) if left.size else float("inf")
        right_clearance = float(-np.percentile(right, 88) - self.vehicle_half_width) if right.size else float("inf")
        return left_clearance, right_clearance

    def _wall_clearance_correction(self, left_clearance, right_clearance):
        margin = self.min_wall_clearance + 0.05
        correction = 0.0
        if math.isfinite(right_clearance) and right_clearance < margin:
            correction += min(0.18, 0.85 * (margin - right_clearance))
        if math.isfinite(left_clearance) and left_clearance < margin:
            correction -= min(0.18, 0.85 * (margin - left_clearance))
        return float(np.clip(correction, -0.18, 0.18))

    def _select_or_replan_path(
        self,
        coeff,
        xs,
        left_y,
        right_y,
        turn_sign,
        usable_half_width,
        confidence,
        now_s,
    ):
        state_id = int(self._state_id)
        turn_sign = float(turn_sign)
        corner_key = int(self._corner_id) if turn_sign != 0.0 else 0
        have_path = bool(self._locked_path_points)
        replan = False
        reason = 0.0
        if not have_path:
            replan = True
            reason = 1.0
        elif self._locked_path_state_id != state_id:
            replan = True
            reason = 2.0
        elif self._locked_path_corner_id != corner_key:
            replan = True
            reason = 4.0
        elif abs(self._locked_path_turn_sign - turn_sign) > 0.1:
            replan = True
            reason = 4.0
        elif (float(now_s) - self._last_replan_time_s) >= self.min_path_replan_period_s:
            replan = True
            reason = 3.0
        elif self._path_age_frames >= self.max_locked_path_age_frames:
            replan = True
            reason = 3.0

        if not replan:
            self._path_age_frames += 1
            return False, 0.0

        if state_id == PHASE_STRAIGHT_HOLD or turn_sign == 0.0:
            path_points, path_ok = self._build_straight_hold_path(
                coeff=coeff,
                xs=xs,
                left_y=left_y,
                right_y=right_y,
                usable_half_width=usable_half_width,
            )
        else:
            path_points, path_ok = self._build_oio_path(
                coeff=coeff,
                xs=xs,
                left_y=left_y,
                right_y=right_y,
                turn_sign=turn_sign,
                usable_half_width=usable_half_width,
                corner_start=self._corner_start_distance,
                apex_distance=self._estimated_apex_distance,
                exit_distance=self._estimated_exit_distance,
                next_direction=self._next_corner_direction,
            )

        if not path_ok:
            if have_path and self._path_age_frames < self.max_sensor_hold_frames:
                self._path_age_frames += 1
                return False, 8.0
            self._locked_path_points = ()
            self._locked_path_state_id = None
            return False, 8.0

        self._path_id += 1
        self._locked_path_points = tuple(path_points)
        self._locked_path_state_id = state_id
        self._locked_path_turn_sign = turn_sign
        self._locked_path_corner_id = corner_key
        self._locked_path_anchors = dict(getattr(self, "_last_anchor_points", {}))
        self._path_age_frames = 0
        self._last_replan_time_s = float(now_s)
        return True, reason

    def _hold_locked_path_or_fallback(self, original_gap_angle, t0, confidence=0.0, speed=0.0, reason=9.0):
        import time

        if self._locked_path_points and self._path_age_frames < self.max_sensor_hold_frames:
            self._path_age_frames += 1
            turn_sign = float(self._locked_path_turn_sign)
            lookahead = self._lookahead(float(max(speed, 0.0)), abs(self._last_curvature))
            target = self._path_target_for_state(
                self._locked_path_points,
                int(self._locked_path_state_id if self._locked_path_state_id is not None else self._state_id),
                turn_sign,
                lookahead,
            )
            if target is not None:
                target_x = max(float(target.x_local), 0.1)
                target_y = float(target.y_local)
                desired_bias = float(target.centerline_offset)
                safe_half = min(self.max_lateral_bias, max(self._last_usable_half_width, self.max_lateral_bias))
                actual_bias = self._rate_limit_target_bias(desired_bias, safe_half)
                target_y += actual_bias - desired_bias
                tracking_angle = self._path_tracking_angle(target_x, target_y)
                max_abs_angle = min(
                    self.max_angle_delta,
                    math.atan2(max(safe_half, 1e-6), max(0.55 * target_x, 0.35)),
                )
                tracking_angle = float(np.clip(tracking_angle, -max_abs_angle, max_abs_angle))
                final_angle = self._rate_limit_steering(tracking_angle)
                min_predicted_clearance = min(
                    min((p.left_clearance for p in self._locked_path_points), default=0.0),
                    min((p.right_clearance for p in self._locked_path_points), default=0.0),
                )
                anchors = self._path_anchors(self._locked_path_points)
                state_id = int(self._locked_path_state_id if self._locked_path_state_id is not None else self._state_id)
                active_controller = (
                    ACTIVE_CONTROLLER_STRAIGHT_HOLD
                    if state_id == PHASE_STRAIGHT_HOLD
                    else ACTIVE_CONTROLLER_PATH
                )
                self._record_fallback_state(False)
                return RacingLineResult(
                    enabled=True,
                    confidence=float(max(confidence, self._last_confidence)),
                    estimated_track_width=float(self._last_track_width),
                    estimated_curvature=float(self._last_curvature),
                    target_lateral_bias=float(desired_bias),
                    original_gap_angle=float(original_gap_angle),
                    racing_target_angle=float(tracking_angle),
                    final_target_angle=float(final_angle),
                    left_clearance=float(target.left_clearance),
                    right_clearance=float(target.right_clearance),
                    compute_time_ms=(time.perf_counter() - t0) * 1000.0,
                    phase=float(self._legacy_phase_value(state_id)),
                    curvature_near=float(self._last_curvature_near),
                    curvature_mid=float(self._last_curvature_mid),
                    curvature_far=float(self._last_curvature_far),
                    angle_delta=float(final_angle - original_gap_angle),
                    fallback_reason=0.0,
                    turn_direction=float(turn_sign),
                    turn_confidence=float(max(confidence, self._last_confidence)),
                    usable_half_width=float(self._last_usable_half_width),
                    lookahead_distance=float(lookahead),
                    lookahead_target_x=float(target_x),
                    lookahead_target_y=float(target_y),
                    w_racing=1.0,
                    state_id=float(state_id),
                    locked_corner_direction=float(self._locked_corner_direction),
                    detected_corner_direction=float(self._filtered_detected_direction),
                    corner_confidence=float(max(confidence, self._last_confidence)),
                    corner_start_distance=float(self._corner_start_distance),
                    estimated_apex_distance=float(self._estimated_apex_distance),
                    estimated_exit_distance=float(self._estimated_exit_distance),
                    corner_peak_curvature=float(self._corner_peak_curvature),
                    next_corner_direction=float(self._next_corner_direction),
                    minimum_predicted_clearance=float(min_predicted_clearance),
                    prepare_anchor_x=float(anchors.get("prepare", (0.0, 0.0))[0]),
                    prepare_anchor_y=float(anchors.get("prepare", (0.0, 0.0))[1]),
                    entry_anchor_x=float(anchors.get("entry", (0.0, 0.0))[0]),
                    entry_anchor_y=float(anchors.get("entry", (0.0, 0.0))[1]),
                    apex_anchor_x=float(anchors.get("apex", (0.0, 0.0))[0]),
                    apex_anchor_y=float(anchors.get("apex", (0.0, 0.0))[1]),
                    exit_anchor_x=float(anchors.get("exit", (0.0, 0.0))[0]),
                    exit_anchor_y=float(anchors.get("exit", (0.0, 0.0))[1]),
                    path_points=tuple(self._locked_path_points),
                    path_id=float(self._path_id),
                    corner_id=float(self._corner_id),
                    path_age_frames=float(self._path_age_frames),
                    path_replanned=0.0,
                    replan_reason=float(reason),
                    path_valid=1.0,
                    active_controller=float(active_controller),
                    controller_blend_alpha=1.0,
                    straight_hold_enabled=float(1.0 if state_id == PHASE_STRAIGHT_HOLD else 0.0),
                    fallback_enter_count=float(self._fallback_enter_count),
                    fallback_exit_count=float(self._fallback_exit_count),
                    fallback_duration_frames=float(self._fallback_duration_frames),
                )

        return self._fallback(original_gap_angle, t0, confidence=confidence, reason=reason)

    def _lookahead(self, speed, curvature):
        raw = self.lookahead_speed_gain * max(speed, 0.0) / (1.0 + self.lookahead_curvature_gain * abs(curvature))
        return float(np.clip(raw, self.lookahead_min, self.lookahead_max))

    @staticmethod
    def _smoothstep(t):
        t = float(np.clip(t, 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    def _filter_boundary_samples(self, xs, left_y, right_y):
        xs = np.asarray(xs, dtype=np.float64)
        left_y = np.asarray(left_y, dtype=np.float64)
        right_y = np.asarray(right_y, dtype=np.float64)
        prev = self._filtered_samples
        if prev is None or len(prev[0]) < 4:
            self._filtered_samples = (xs.copy(), left_y.copy(), right_y.copy())
            return xs, left_y, right_y
        prev_x, prev_left, prev_right = prev
        if xs.size < 4:
            return xs, left_y, right_y
        prev_left_i = np.interp(xs, prev_x, prev_left)
        prev_right_i = np.interp(xs, prev_x, prev_right)
        alpha = 0.24
        left_f = alpha * left_y + (1.0 - alpha) * prev_left_i
        right_f = alpha * right_y + (1.0 - alpha) * prev_right_i
        too_narrow = left_f <= right_f + 0.05
        if np.any(too_narrow):
            left_f[too_narrow] = left_y[too_narrow]
            right_f[too_narrow] = right_y[too_narrow]
        self._filtered_samples = (xs.copy(), left_f.copy(), right_f.copy())
        return xs, left_f, right_f

    def _segment_curvature(self, coeff, x0, x1):
        x0 = float(x0)
        x1 = float(x1)
        if x1 <= x0 + 1e-3:
            return self._curvature_at(coeff, 0.5 * (x0 + x1))
        xs = np.linspace(x0, x1, 7)
        curv = np.asarray([self._curvature_at(coeff, x) for x in xs], dtype=np.float64)
        if curv.size == 0:
            return 0.0
        return float(np.median(curv))

    def _segment_curvature_from_samples(self, xs, center_y, fallback_coeff, x0, x1):
        x0 = float(x0)
        x1 = float(x1)
        if x1 <= x0 + 1e-3:
            return self._curvature_at(fallback_coeff, 0.5 * (x0 + x1))
        mask = (xs >= x0 - 0.15) & (xs <= x1 + 0.15)
        local_x = np.asarray(xs[mask], dtype=np.float64)
        local_y = np.asarray(center_y[mask], dtype=np.float64)
        if local_x.size < 3:
            return self._segment_curvature(fallback_coeff, x0, x1)
        try:
            coeff = np.polyfit(local_x, local_y, deg=2)
        except np.linalg.LinAlgError:
            return self._segment_curvature(fallback_coeff, x0, x1)
        return self._curvature_at(np.asarray(coeff, dtype=np.float64), float(np.median(local_x)))

    def _detect_corner_direction(self, curvature_near, curvature_mid, curvature_far, fit_confidence):
        weighted = 0.30 * curvature_near + 1.00 * curvature_mid + 1.25 * curvature_far
        leading = curvature_far if abs(curvature_far) >= 0.70 * max(abs(curvature_mid), 1e-6) else curvature_mid
        peak = max(abs(curvature_mid), abs(curvature_far), 0.55 * abs(curvature_near))
        if peak < self.exit_curvature_threshold:
            return 0.0, 0.0
        direction_source = weighted if abs(weighted) >= 0.35 * peak else leading
        direction = 1.0 if direction_source > 0.0 else -1.0
        if peak < self.entry_curvature_threshold and self._locked_corner_direction == 0.0:
            return 0.0, float(0.35 * fit_confidence)
        confidence = fit_confidence * float(np.clip(
            (peak - self.exit_curvature_threshold)
            / max(2.8 * self.entry_curvature_threshold - self.exit_curvature_threshold, 1e-6),
            0.0,
            1.0,
        ))
        return direction, confidence

    def _stabilize_detected_direction(self, raw_direction, corner_confidence):
        raw_direction = float(raw_direction)
        if raw_direction == 0.0 or corner_confidence < self.exit_confidence_threshold:
            self._no_corner_frames += 1
            if self._no_corner_frames >= 6 and self._locked_corner_direction == 0.0:
                self._filtered_detected_direction = 0.0
            return self._filtered_detected_direction

        self._no_corner_frames = 0
        if self._filtered_detected_direction == 0.0:
            self._filtered_detected_direction = raw_direction
            self._candidate_direction = raw_direction
            self._candidate_direction_frames = 1
            return self._filtered_detected_direction

        if raw_direction == self._filtered_detected_direction:
            self._candidate_direction = raw_direction
            self._candidate_direction_frames = 0
            return self._filtered_detected_direction

        if raw_direction == self._candidate_direction:
            self._candidate_direction_frames += 1
        else:
            self._candidate_direction = raw_direction
            self._candidate_direction_frames = 1

        required_frames = 12 if self._locked_corner_direction != 0.0 else 4
        required_confidence = 0.70 if self._locked_corner_direction != 0.0 else self.entry_confidence_threshold
        if self._candidate_direction_frames >= required_frames and corner_confidence >= required_confidence:
            self._filtered_detected_direction = raw_direction
            self._candidate_direction_frames = 0
        return self._filtered_detected_direction

    def _estimate_corner_event(self, coeff, xs, detected_direction):
        direction = float(detected_direction if detected_direction != 0.0 else self._locked_corner_direction)
        if direction == 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        path_x = np.linspace(max(0.6, float(xs.min())), float(xs.max()), 36)
        curv = np.asarray([self._curvature_at(coeff, x) for x in path_x], dtype=np.float64)
        aligned = direction * curv
        active = aligned > self.exit_curvature_threshold
        if not np.any(active):
            return 3.5, min(5.5, float(xs.max())), min(7.0, float(xs.max())), 0.0, 0.0
        idx = np.where(active)[0]
        start = float(path_x[int(idx[0])])
        exit_distance = float(path_x[int(idx[-1])])
        active_idx = idx[int(np.argmax(aligned[idx]))]
        apex_distance = float(path_x[int(active_idx)])
        peak_curvature = float(curv[int(active_idx)])

        next_direction = 0.0
        tail_start = max(int(active_idx) + 3, int(0.65 * len(path_x)))
        if tail_start < len(path_x):
            tail = curv[tail_start:]
            if tail.size:
                tail_peak = float(tail[int(np.argmax(np.abs(tail)))])
                if abs(tail_peak) > self.entry_curvature_threshold and math.copysign(1.0, tail_peak) != direction:
                    next_direction = 1.0 if tail_peak > 0.0 else -1.0
        return start, apex_distance, exit_distance, peak_curvature, next_direction

    def _estimate_corner_event_from_samples(self, xs, center_y, fallback_coeff, detected_direction):
        direction = float(detected_direction if detected_direction != 0.0 else self._locked_corner_direction)
        if direction == 0.0 or xs.size < 4:
            return self._estimate_corner_event(fallback_coeff, xs, detected_direction)
        local_curv = []
        for i, x in enumerate(xs):
            lo = max(0, i - 2)
            hi = min(xs.size, i + 3)
            if hi - lo < 3:
                curv = self._curvature_at(fallback_coeff, float(x))
            else:
                try:
                    coeff = np.polyfit(xs[lo:hi], center_y[lo:hi], deg=2)
                    curv = self._curvature_at(np.asarray(coeff, dtype=np.float64), float(x))
                except np.linalg.LinAlgError:
                    curv = self._curvature_at(fallback_coeff, float(x))
            local_curv.append(curv)
        local_curv = np.asarray(local_curv, dtype=np.float64)
        aligned = direction * local_curv
        active = aligned > self.exit_curvature_threshold
        if not np.any(active):
            return self._estimate_corner_event(fallback_coeff, xs, detected_direction)
        idx = np.where(active)[0]
        start = float(xs[int(idx[0])])
        exit_distance = float(xs[int(idx[-1])])
        active_idx = idx[int(np.argmax(aligned[idx]))]
        apex_distance = float(xs[int(active_idx)])
        peak_curvature = float(local_curv[int(active_idx)])

        next_direction = 0.0
        tail_start = max(int(active_idx) + 3, int(0.65 * xs.size))
        if tail_start < xs.size:
            tail = local_curv[tail_start:]
            if tail.size:
                tail_peak = float(tail[int(np.argmax(np.abs(tail)))])
                if abs(tail_peak) > self.entry_curvature_threshold and math.copysign(1.0, tail_peak) != direction:
                    next_direction = 1.0 if tail_peak > 0.0 else -1.0
        return start, apex_distance, exit_distance, peak_curvature, next_direction

    def _transition_state(self, new_state):
        new_state = int(new_state)
        if new_state != self._state_id:
            self._state_id = new_state
            self._state_age_frames = 0

    def _reset_corner_state(self):
        self._transition_state(PHASE_STRAIGHT_HOLD)
        self._locked_corner_direction = 0.0
        self._next_corner_direction = 0.0
        self._corner_start_distance = 0.0
        self._estimated_apex_distance = 0.0
        self._estimated_exit_distance = 0.0
        self._corner_peak_curvature = 0.0
        self._lock_age_frames = 0
        self._low_curvature_frames = 0

    def _lock_corner(self, direction, corner_start, apex_distance, exit_distance, peak_curvature, next_direction):
        if self._locked_corner_direction == 0.0 or float(direction) != self._locked_corner_direction:
            self._corner_id += 1
        self._locked_corner_direction = float(direction)
        self._corner_start_distance = float(corner_start)
        self._estimated_apex_distance = float(apex_distance)
        self._estimated_exit_distance = float(exit_distance)
        self._corner_peak_curvature = float(peak_curvature)
        self._next_corner_direction = float(next_direction)
        self._lock_age_frames = 0
        self._low_curvature_frames = 0

    def _update_state_machine(
        self,
        detected_direction,
        corner_confidence,
        curvature_near,
        curvature_mid,
        curvature_far,
        corner_start,
        apex_distance,
        exit_distance,
        peak_curvature,
        next_direction,
        speed=0.0,
    ):
        self._state_age_frames += 1
        if self._locked_corner_direction != 0.0:
            self._lock_age_frames += 1
        max_abs_curvature = max(abs(curvature_near), abs(curvature_mid), abs(curvature_far))
        if max_abs_curvature < self.exit_curvature_threshold or corner_confidence < self.exit_confidence_threshold:
            self._low_curvature_frames += 1
        else:
            self._low_curvature_frames = 0

        if self._state_id == PHASE_STRAIGHT_HOLD:
            self._locked_corner_direction = 0.0
            if detected_direction != 0.0 and corner_confidence >= self.entry_confidence_threshold:
                self._lock_corner(
                    detected_direction, corner_start, apex_distance, exit_distance, peak_curvature, next_direction
                )
                self._transition_state(PHASE_PREPARE_OUTSIDE)
            return

        locked = self._locked_corner_direction
        if locked == 0.0:
            self._reset_corner_state()
            return

        if detected_direction == locked and corner_confidence >= self.exit_confidence_threshold:
            alpha = 0.16
            self._corner_start_distance = (1.0 - alpha) * self._corner_start_distance + alpha * float(corner_start)
            self._estimated_apex_distance = (1.0 - alpha) * self._estimated_apex_distance + alpha * float(apex_distance)
            self._estimated_exit_distance = (1.0 - alpha) * self._estimated_exit_distance + alpha * float(exit_distance)
            self._corner_peak_curvature = (1.0 - alpha) * self._corner_peak_curvature + alpha * float(peak_curvature)
            self._next_corner_direction = float(next_direction)

        if self._lock_age_frames > self.direction_lock_timeout_frames:
            self._reset_corner_state()
            return
        if self._state_age_frames < self.minimum_state_frames:
            return

        speed = max(float(speed), 0.4)
        prepare_min_frames = int(np.clip((2.5 / speed) * 10.0, 5.0, 18.0))
        turn_in_min_frames = int(np.clip((9.0 / speed) * 10.0, 10.0, 60.0))
        apex_lock_min_frames = int(np.clip((18.0 / speed) * 10.0, 18.0, 95.0))

        if self._state_id == PHASE_PREPARE_OUTSIDE:
            if self._low_curvature_frames >= self.low_curvature_reset_frames:
                # 弯道消失（三段曲率持续低）→ 复位回直道，避免卡在 PREPARE
                self._reset_corner_state()
            elif self._corner_start_distance < 1.15:
                self._transition_state(PHASE_TURN_IN)
        elif self._state_id == PHASE_TURN_IN:
            if self._low_curvature_frames >= self.low_curvature_reset_frames:
                # 弯→直：TURN_IN 也需在持续低曲率时复位（spec 场景20）
                self._reset_corner_state()
            elif (
                self._state_age_frames >= turn_in_min_frames
                and self._lock_age_frames >= apex_lock_min_frames
                and self._estimated_apex_distance < 1.80
            ):
                self._transition_state(PHASE_APEX)
        elif self._state_id == PHASE_APEX:
            if self._state_age_frames >= prepare_min_frames and (
                self._estimated_apex_distance < 0.85 or self._estimated_exit_distance < 1.50
            ):
                self._transition_state(PHASE_EXIT_RELEASE)
        elif self._state_id == PHASE_EXIT_RELEASE:
            if (
                next_direction != 0.0
                and self._estimated_exit_distance < 1.8
                and corner_confidence >= 0.75
            ):
                self._lock_corner(next_direction, corner_start, apex_distance, exit_distance, peak_curvature, 0.0)
                self._transition_state(PHASE_NEXT_CORNER_TRANSITION)
            elif self._low_curvature_frames >= 18:
                self._reset_corner_state()
        elif self._state_id == PHASE_NEXT_CORNER_TRANSITION:
            if self._corner_start_distance > 2.4:
                self._transition_state(PHASE_PREPARE_OUTSIDE)
            elif self._low_curvature_frames >= 18:
                self._reset_corner_state()

    def _rate_limit_target_bias(self, desired_bias, max_safe_bias):
        desired = float(np.clip(desired_bias, -max_safe_bias, max_safe_bias))
        delta = float(np.clip(
            desired - self._filtered_target_lateral_bias,
            -self.max_target_lateral_step,
            self.max_target_lateral_step,
        ))
        self._filtered_target_lateral_bias = float(np.clip(
            self._filtered_target_lateral_bias + delta,
            -max_safe_bias,
            max_safe_bias,
        ))
        return self._filtered_target_lateral_bias

    def _rate_limit_steering(self, desired_angle):
        raw_step = float(desired_angle - self._last_angle)
        step = float(np.clip(raw_step, -self.max_steering_step, self.max_steering_step))
        jerk = float(np.clip(
            step - self._last_angle_step,
            -self.max_steering_jerk,
            self.max_steering_jerk,
        ))
        step = self._last_angle_step + jerk
        step = float(np.clip(step, -self.max_steering_step, self.max_steering_step))
        self._last_angle = float(self._last_angle + step)
        self._last_angle_step = step
        return self._last_angle

    @staticmethod
    def _legacy_phase_value(state_id):
        if state_id in (PHASE_PREPARE_OUTSIDE, PHASE_TURN_IN):
            return -1.0
        if state_id == PHASE_APEX:
            return 0.0
        if state_id in (PHASE_EXIT_RELEASE, PHASE_NEXT_CORNER_TRANSITION):
            return 1.0
        return 0.0

    def _point_from_offset(self, coeff, xs, left_y, right_y, x, offset, phase):
        center = float(np.polyval(coeff, x))
        left = float(np.interp(x, xs, left_y))
        right = float(np.interp(x, xs, right_y))
        y = float(np.clip(
            center + offset,
            right + self.min_wall_clearance + self.vehicle_half_width,
            left - self.min_wall_clearance - self.vehicle_half_width,
        ))
        actual_offset = y - center
        left_clearance = left - y - self.vehicle_half_width
        right_clearance = y - right - self.vehicle_half_width
        if left_clearance < self.min_wall_clearance - 1e-6 or right_clearance < self.min_wall_clearance - 1e-6:
            return None
        return RacingPathPoint(
            x_local=float(x),
            y_local=float(y),
            s=float(x),
            centerline_offset=float(actual_offset),
            left_clearance=float(left_clearance),
            right_clearance=float(right_clearance),
            curvature=float(self._curvature_at(coeff, x)),
            phase=float(phase),
        )

    def _build_straight_hold_path(self, coeff, xs, left_y, right_y, usable_half_width):
        x_min = max(0.55, float(xs.min()))
        x_max = min(float(xs.max()), max(4.5, self.lookahead_max + 0.8))
        if x_max - x_min < 1.5:
            return (), False
        safe_half = min(self.max_lateral_bias, usable_half_width)
        hold_bias = float(np.clip(self._filtered_target_lateral_bias, -safe_half, safe_half))
        path = []
        for x in np.linspace(x_min, x_max, 16):
            point = self._point_from_offset(coeff, xs, left_y, right_y, float(x), hold_bias, 0.0)
            if point is None:
                return (), False
            path.append(point)
        self._last_anchor_points = {
            "prepare": (path[0].x_local, path[0].y_local),
            "entry": (path[0].x_local, path[0].y_local),
            "apex": (path[len(path) // 2].x_local, path[len(path) // 2].y_local),
            "exit": (path[-1].x_local, path[-1].y_local),
        }
        return tuple(path), True

    def _smooth_anchor_offset(self, anchors, x):
        anchors = sorted((float(ax), float(ay)) for ax, ay in anchors)
        if x <= anchors[0][0]:
            return anchors[0][1]
        for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
            if x <= x1:
                u = self._smoothstep((x - x0) / max(x1 - x0, 1e-6))
                return (1.0 - u) * y0 + u * y1
        return anchors[-1][1]

    def _build_oio_path(
        self,
        coeff,
        xs,
        left_y,
        right_y,
        turn_sign,
        usable_half_width,
        corner_start,
        apex_distance,
        exit_distance,
        next_direction,
    ):
        if turn_sign == 0.0 or usable_half_width <= 1e-3:
            return (), False
        x_min = max(0.55, float(xs.min()))
        x_max = min(float(xs.max()), max(7.2, float(exit_distance) + 1.4, self.lookahead_max + 1.2))
        if x_max - x_min < 2.0:
            return (), False
        safe_half = min(self.max_lateral_bias, usable_half_width)
        corner_start = float(np.clip(corner_start, x_min + 0.9, x_max - 2.0))
        apex_x = float(np.clip(apex_distance, corner_start + 0.9, x_max - 0.9))
        exit_x = float(np.clip(max(exit_distance, apex_x + 0.8), apex_x + 0.8, x_max))
        prepare_x = float(np.clip(corner_start - 2.2, x_min, corner_start - 0.35))
        entry_x = float(np.clip(corner_start, prepare_x + 0.35, apex_x - 0.55))
        turnin_x = float(np.clip(0.45 * entry_x + 0.55 * apex_x, entry_x + 0.35, apex_x - 0.15))
        next_x = float(np.clip(exit_x + 1.2, exit_x, x_max))

        outside_sign = -float(turn_sign)
        inside_sign = float(turn_sign)
        outside_prepare = outside_sign * 0.70 * safe_half
        outside_entry = outside_sign * 0.75 * safe_half
        turnin_offset = outside_sign * 0.35 * safe_half
        inside_apex = inside_sign * 0.65 * safe_half
        outside_exit = outside_sign * 0.65 * safe_half
        if next_direction != 0.0:
            next_offset = -float(next_direction) * 0.55 * safe_half
        else:
            next_offset = outside_exit

        anchors = [
            (x_min, outside_prepare),
            (prepare_x, outside_prepare),
            (entry_x, outside_entry),
            (turnin_x, turnin_offset),
            (apex_x, inside_apex),
            (exit_x, outside_exit),
            (next_x, next_offset),
        ]
        clean_anchors = []
        last_x = None
        for ax, ay in sorted(anchors):
            if last_x is None or ax > last_x + 0.08:
                clean_anchors.append((ax, ay))
                last_x = ax
            else:
                clean_anchors[-1] = (last_x, ay)
        path_x = np.linspace(x_min, x_max, 28)
        points = []
        for x in path_x:
            offset = self._smooth_anchor_offset(clean_anchors, float(x))
            if x < turnin_x:
                phase = -1.0
            elif x <= exit_x:
                phase = 0.0
            else:
                phase = 1.0
            point = self._point_from_offset(coeff, xs, left_y, right_y, float(x), offset, phase)
            if point is None:
                return (), False
            points.append(point)
        self._last_anchor_points = {
            "prepare": (prepare_x, float(np.polyval(coeff, prepare_x) + outside_prepare)),
            "entry": (entry_x, float(np.polyval(coeff, entry_x) + outside_entry)),
            "apex": (apex_x, float(np.polyval(coeff, apex_x) + inside_apex)),
            "exit": (exit_x, float(np.polyval(coeff, exit_x) + outside_exit)),
        }
        return tuple(points), True

    @staticmethod
    def _path_target(path_points, lookahead):
        if not path_points:
            return None
        for point in path_points:
            if point.s >= lookahead:
                return point
        return path_points[-1]

    @staticmethod
    def _path_target_for_state(path_points, state_id, turn_sign, lookahead):
        if not path_points:
            return None
        if state_id == PHASE_STRAIGHT_HOLD or turn_sign == 0.0:
            return LocalRacingLineAdvisor._path_target(path_points, lookahead)
        if state_id == PHASE_PREPARE_OUTSIDE:
            candidates = [p for p in path_points if p.phase < -0.5]
            if candidates:
                outside_sign = -float(turn_sign)
                desired_x = min(max(float(lookahead), 2.0), max(p.x_local for p in candidates))
                return max(candidates, key=lambda p: outside_sign * p.y_local - 0.04 * abs(p.x_local - desired_x))
        if state_id == PHASE_TURN_IN:
            candidates = [p for p in path_points if abs(p.phase) <= 0.5]
            if candidates:
                desired_x = min(max(float(lookahead), min(p.x_local for p in candidates)), max(p.x_local for p in candidates))
                return max(
                    candidates,
                    key=lambda p: 0.65 * float(turn_sign) * p.centerline_offset - 0.08 * abs(p.x_local - desired_x),
                )
        if state_id == PHASE_APEX:
            candidates = [p for p in path_points if abs(p.phase) <= 0.5]
            if candidates:
                return max(candidates, key=lambda p: float(turn_sign) * p.centerline_offset)
        if state_id in (PHASE_EXIT_RELEASE, PHASE_NEXT_CORNER_TRANSITION):
            candidates = [p for p in path_points if p.phase > 0.5]
            if candidates:
                outside_sign = -float(turn_sign)
                desired_x = min(max(float(lookahead), min(p.x_local for p in candidates)), max(p.x_local for p in candidates))
                return max(candidates, key=lambda p: outside_sign * p.centerline_offset - 0.04 * abs(p.x_local - desired_x))
        candidates = [p for p in path_points if abs(p.phase) <= 0.5]
        if candidates:
            return max(candidates, key=lambda p: turn_sign * p.centerline_offset)
        return LocalRacingLineAdvisor._path_target(path_points, lookahead)

    def _path_anchors(self, path_points):
        if self._locked_path_anchors:
            return dict(self._locked_path_anchors)
        if hasattr(self, "_last_anchor_points"):
            return dict(self._last_anchor_points)
        if not path_points:
            return {}
        return {
            "prepare": (path_points[0].x_local, path_points[0].y_local),
            "entry": (path_points[0].x_local, path_points[0].y_local),
            "apex": (path_points[len(path_points) // 2].x_local, path_points[len(path_points) // 2].y_local),
            "exit": (path_points[-1].x_local, path_points[-1].y_local),
        }

    @staticmethod
    def _curvature_at(coeff, x):
        first = float(np.polyval(np.polyder(coeff, 1), x))
        second = float(np.polyval(np.polyder(coeff, 2), x))
        return second / max((1.0 + first * first) ** 1.5, 1e-6)

    @staticmethod
    def _forward_visibility(ranges, angle_min, angle_increment, half_angle_deg=15.0):
        """前向 ±half_angle_deg 锥内最远有效距离（inf=开阔→按 1000m 计）。"""
        r = np.asarray(ranges, dtype=np.float64).ravel()
        if r.size == 0:
            return 0.0
        angles = float(angle_min) + np.arange(r.size, dtype=np.float64) * float(angle_increment)
        mask = np.abs(angles) <= math.radians(half_angle_deg)
        fwd = r[mask]
        if fwd.size == 0:
            return 0.0
        fwd = np.where(np.isfinite(fwd), fwd, 1000.0)  # inf = 无回波 = 开阔
        fwd = fwd[fwd > 0.05]
        if fwd.size == 0:
            return 0.0
        return float(np.max(fwd))

    @staticmethod
    def _scan_to_points(ranges, angle_min, angle_increment):
        r = np.asarray(ranges, dtype=np.float64).ravel()
        if r.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        angles = float(angle_min) + np.arange(r.size, dtype=np.float64) * float(angle_increment)
        valid = np.isfinite(r) & (r > 0.05) & (r < 35.0)
        if not np.any(valid):
            return np.empty((0, 2), dtype=np.float64)
        rv = r[valid]
        av = angles[valid]
        x = rv * np.cos(av)
        y = rv * np.sin(av)
        roi = (x > 0.25) & (x < 12.5) & (np.abs(y) < 4.5)
        if not np.any(roi):
            return np.empty((0, 2), dtype=np.float64)
        return np.column_stack((x[roi], y[roi]))

    @staticmethod
    def _sample_boundaries(points):
        if points.shape[0] < 12:
            return None
        bins = np.linspace(0.6, 12.0, 24)
        xs = []
        left_y = []
        right_y = []
        half = 0.45
        for x in bins:
            near = points[np.abs(points[:, 0] - x) <= half]
            if near.shape[0] < 3:
                continue
            left = near[near[:, 1] > 0.0]
            right = near[near[:, 1] < 0.0]
            if left.size > 0 and right.size > 0:
                left_inner = float(np.percentile(left[:, 1], 20))
                right_inner = float(np.percentile(right[:, 1], 80))
            else:
                spread = float(np.percentile(near[:, 1], 92) - np.percentile(near[:, 1], 8))
                if spread < 0.80:
                    continue
                left_inner = float(np.percentile(near[:, 1], 88))
                right_inner = float(np.percentile(near[:, 1], 12))
            if left_inner <= right_inner + 0.45:
                continue
            xs.append(float(x))
            left_y.append(left_inner)
            right_y.append(right_inner)
        if len(xs) < 4:
            return None
        return np.asarray(xs), np.asarray(left_y), np.asarray(right_y)
