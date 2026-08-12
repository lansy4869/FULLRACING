"""ROS-independent adaptive speed scheduling for a selected local trajectory."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class AdaptiveSpeedConfig:
    enabled: bool = False
    passthrough_ceiling_enabled: bool = False
    hard_speed_limit: float = 5.0
    nominal_straight_speed: float = 5.0
    minimum_speed: float = 2.5
    preview_base_distance: float = 2.0
    preview_time: float = 1.2
    preview_min_distance: float = 5.0
    preview_max_distance: float = 12.0
    lateral_accel_limit: float = 6.0
    lateral_accel_hard_limit: float = 7.5
    clearance_hard: float = 0.43
    clearance_free: float = 0.75
    clearance_speed_min: float = 3.0
    safe_deceleration: float = 5.0
    emergency_deceleration: float = 7.0
    stopping_margin: float = 0.8
    control_delay: float = 0.10
    max_acceleration: float = 3.0
    max_deceleration: float = 5.0
    exit_acceleration: float = 3.5
    wheelbase: float = 0.25
    vehicle_length: float = 0.50
    vehicle_width: float = 0.29
    laser_x_offset: float = 0.12
    rollout_step: float = 0.25
    curvature_percentile: float = 90.0
    curvature_smoothing_window: int = 5
    stability_steering_rate_soft: float = 0.8
    stability_steering_jerk_soft: float = 35.0
    stability_direction_change_soft: float = 1.0
    stability_candidate_switch_soft: float = 1.0
    front_clearance_half_angle_deg: float = 6.0
    dynamic_front_clearance_cone_enabled: bool = False
    dynamic_front_clearance_base_half_angle_deg: float = 6.0
    dynamic_front_clearance_min_half_angle_deg: float = 6.0
    dynamic_front_clearance_max_half_angle_deg: float = 14.0
    dynamic_front_clearance_k_delta_deg_per_rad: float = 600.162
    dynamic_front_clearance_k_rate_deg_per_radps: float = 4.433
    direction_clearance_envelope_enabled: bool = False
    direction_clearance_envelope_window_s: float = 0.20
    direction_clearance_corridor_gate_enabled: bool = False
    direction_clearance_swept_path_gate_enabled: bool = False
    direction_clearance_swept_path_full_scan_enabled: bool = False


@dataclass
class CandidateTrajectory:
    candidate_type: str
    distances: np.ndarray
    curvatures: np.ndarray
    clearances: np.ndarray
    front_clearance: float
    validity_distance: float = math.inf


@dataclass(frozen=True)
class StabilityMetrics:
    steering_rate: float = 0.0
    steering_jerk: float = 0.0
    direction_change_rate: float = 0.0
    candidate_switch_rate: float = 0.0


@dataclass(frozen=True)
class AdaptiveSpeedResult:
    selected_candidate_type: str
    candidate_valid: bool
    hard_speed_limit: float
    curvature_speed_limit: float
    clearance_speed_limit: float
    stopping_speed_limit: float
    stability_speed_limit: float
    raw_target_speed: float
    rate_limited_speed: float
    final_speed: float
    preview_distance: float
    preview_curvature: float
    minimum_predicted_clearance: float
    front_clearance: float
    required_stopping_distance: float
    stopping_distance_margin: float
    acceleration_command: float
    emergency: bool
    reason: str


class DirectionClearanceEnvelope:
    def __init__(self, enabled=False, window_seconds=0.20):
        self.enabled = bool(enabled)
        self.window_seconds = max(float(window_seconds), 1e-3)
        self._history = deque()
        self._value = None
        self._last_timestamp = None

    def reset(self):
        self._history.clear()
        self._value = None
        self._last_timestamp = None

    def update(self, timestamp, clearance):
        timestamp = float(timestamp)
        clearance = max(float(clearance), 0.0)
        if not self.enabled:
            return clearance
        if (
            self._last_timestamp is not None
            and timestamp < float(self._last_timestamp)
        ):
            self.reset()
        self._history.append((timestamp, clearance))
        cutoff = timestamp - self.window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
        recent_minimum = min(value for _, value in self._history)
        if self._value is None:
            self._value = clearance
        if recent_minimum <= self._value:
            self._value = recent_minimum
        else:
            dt = max(timestamp - float(self._last_timestamp), 0.0)
            alpha = 1.0 - math.exp(-dt / self.window_seconds)
            self._value += alpha * (recent_minimum - self._value)
        self._last_timestamp = timestamp
        return float(min(self._value, clearance))


def _finite_array(values):
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def committed_trajectory_distance(candidate_distance, current_speed, config):
    committed = (
        max(float(current_speed), 0.0) * max(float(config.control_delay), 0.0)
        + max(float(config.vehicle_length), 0.0)
    )
    return float(min(max(float(candidate_distance), 0.0), max(committed, 0.05)))


def dynamic_direction_half_angle(
    target_angle,
    previous_target_angle,
    target_angle_rate,
    config,
):
    if not bool(config.dynamic_front_clearance_cone_enabled):
        return max(float(config.front_clearance_half_angle_deg), 0.5)
    angle_delta = math.atan2(
        math.sin(float(target_angle) - float(previous_target_angle)),
        math.cos(float(target_angle) - float(previous_target_angle)),
    )
    half_angle = (
        float(config.dynamic_front_clearance_base_half_angle_deg)
        + float(config.dynamic_front_clearance_k_delta_deg_per_rad) * abs(angle_delta)
        + float(config.dynamic_front_clearance_k_rate_deg_per_radps)
        * abs(float(target_angle_rate))
    )
    lower = float(config.dynamic_front_clearance_min_half_angle_deg)
    upper = max(float(config.dynamic_front_clearance_max_half_angle_deg), lower)
    return float(np.clip(half_angle, lower, upper))


def _rolling_median(values, window):
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 3:
        return values.copy()
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.asarray(
        [np.median(padded[index:index + window]) for index in range(values.size)],
        dtype=float,
    )


def _footprint_offsets(config):
    half_l = 0.5 * float(config.vehicle_length)
    half_w = 0.5 * float(config.vehicle_width)
    return np.asarray(
        [
            [half_l, half_w],
            [half_l, -half_w],
            [-half_l, half_w],
            [-half_l, -half_w],
            [half_l, 0.0],
            [-half_l, 0.0],
            [0.0, half_w],
            [0.0, -half_w],
        ],
        dtype=float,
    )


def _rollout_poses(distances, curvature):
    distances = np.asarray(distances, dtype=float)
    if abs(float(curvature)) < 1e-9:
        return np.column_stack((distances, np.zeros_like(distances), np.zeros_like(distances)))
    yaw = float(curvature) * distances
    x = np.sin(yaw) / float(curvature)
    y = (1.0 - np.cos(yaw)) / float(curvature)
    return np.column_stack((x, y, yaw))


def rollout_candidate_trajectory(
    candidate_type,
    steering_angle,
    scan_ranges,
    angle_min,
    angle_increment,
    current_speed,
    config,
    validity_distance=None,
    path_curvature=None,
    path_heading=None,
    front_clearance_half_angle_deg=None,
):
    preview = float(
        np.clip(
            float(config.preview_base_distance) + float(config.preview_time) * max(float(current_speed), 0.0),
            float(config.preview_min_distance),
            float(config.preview_max_distance),
        )
    )
    step = max(float(config.rollout_step), 0.05)
    distances = np.arange(0.0, preview + 0.5 * step, step, dtype=float)
    curvature = (
        math.tan(float(steering_angle)) / max(float(config.wheelbase), 1e-6)
        if path_curvature is None
        else float(path_curvature)
    )
    curvatures = np.full(distances.size, curvature, dtype=float)
    poses = _rollout_poses(distances, curvature)

    ranges = np.asarray(scan_ranges, dtype=float).ravel()
    scan_angles = float(angle_min) + np.arange(ranges.size, dtype=float) * float(angle_increment)
    valid = np.isfinite(ranges) & (ranges > 0.05)
    if np.any(valid):
        scan_points = np.column_stack(
            (
                float(config.laser_x_offset) + ranges[valid] * np.cos(scan_angles[valid]),
                ranges[valid] * np.sin(scan_angles[valid]),
            )
        )
        offsets = _footprint_offsets(config)
        clearances = []
        for x, y, yaw in poses:
            cosine = math.cos(float(yaw))
            sine = math.sin(float(yaw))
            rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
            footprint = offsets @ rotation.T + np.asarray([x, y], dtype=float)
            distances_to_scan = np.linalg.norm(
                footprint[:, None, :] - scan_points[None, :, :],
                axis=2,
            )
            clearances.append(float(np.min(distances_to_scan)))
        clearances = np.asarray(clearances, dtype=float)
        heading = 0.0 if path_heading is None else float(path_heading)
        angle_delta = np.arctan2(
            np.sin(scan_angles - heading),
            np.cos(scan_angles - heading),
        )
        half_angle_deg = (
            float(config.front_clearance_half_angle_deg)
            if front_clearance_half_angle_deg is None
            else float(front_clearance_half_angle_deg)
        )
        front_mask = np.abs(angle_delta) <= math.radians(max(half_angle_deg, 0.5))
        swept_path_clearance = None
        swept_observation_mask = front_mask
        if bool(config.direction_clearance_swept_path_gate_enabled):
            corridor_half_width = (
                0.5 * float(config.vehicle_width) + float(config.clearance_hard)
            )
            centerline_distance = np.linalg.norm(
                scan_points[:, None, :] - poses[None, :, :2],
                axis=2,
            )
            nearest_pose = np.argmin(centerline_distance, axis=1)
            minimum_centerline_distance = centerline_distance[
                np.arange(scan_points.shape[0]), nearest_pose]
            swept_valid = np.zeros(ranges.size, dtype=bool)
            valid_indexes = np.flatnonzero(valid)
            swept_valid[valid_indexes] = minimum_centerline_distance <= corridor_half_width
            if bool(config.direction_clearance_swept_path_full_scan_enabled):
                swept_observation_mask = np.ones(ranges.size, dtype=bool)
            front_valid = valid & swept_observation_mask & swept_valid
            swept_path_clearance = np.full(ranges.size, math.inf, dtype=float)
            swept_path_clearance[valid_indexes] = np.maximum(
                distances[nearest_pose] - 0.5 * float(config.vehicle_length),
                0.0,
            )
        elif bool(config.direction_clearance_corridor_gate_enabled):
            corridor_half_width = (
                0.5 * float(config.vehicle_width) + float(config.clearance_hard)
            )
            lateral_distance = np.abs(ranges * np.sin(angle_delta))
            front_valid = valid & front_mask & (lateral_distance <= corridor_half_width)
        else:
            front_valid = valid & front_mask
        laser_to_front = max(
            0.5 * float(config.vehicle_length) - float(config.laser_x_offset),
            0.0,
        )
        if np.any(front_valid):
            if swept_path_clearance is not None:
                front_clearance = float(np.min(swept_path_clearance[front_valid]))
            else:
                front_clearance = max(
                    float(np.min(ranges[front_valid])) - laser_to_front,
                    0.0,
                )
        elif swept_path_clearance is not None and np.any(valid & swept_observation_mask):
            front_clearance = max(
                preview - 0.5 * float(config.vehicle_length),
                0.0,
            )
        elif np.any(front_mask & np.isposinf(ranges)):
            front_clearance = max(preview - laser_to_front, 0.0)
        else:
            front_clearance = 0.0
    else:
        clearances = np.zeros(distances.size, dtype=float)
        front_clearance = 0.0
    return CandidateTrajectory(
        candidate_type=str(candidate_type),
        distances=distances,
        curvatures=curvatures,
        clearances=clearances,
        front_clearance=float(front_clearance),
        validity_distance=float(preview if validity_distance is None else validity_distance),
    )


class AdaptiveSpeedScheduler:
    def __init__(self, config=None):
        self.config = config or AdaptiveSpeedConfig()

    def preview_distance(self, current_speed):
        return float(
            np.clip(
                float(self.config.preview_base_distance)
                + float(self.config.preview_time) * max(float(current_speed), 0.0),
                float(self.config.preview_min_distance),
                float(self.config.preview_max_distance),
            )
        )

    @staticmethod
    def required_stopping_distance(current_speed, config):
        speed = max(float(current_speed), 0.0)
        return float(
            speed * float(config.control_delay)
            + speed * speed / max(2.0 * float(config.safe_deceleration), 1e-6)
            + float(config.stopping_margin)
        )

    def _preview_metrics(self, trajectory, preview_distance):
        distances = np.asarray(trajectory.distances, dtype=float).ravel()
        curvature = np.asarray(trajectory.curvatures, dtype=float).ravel()
        clearances = np.asarray(trajectory.clearances, dtype=float).ravel()
        count = min(distances.size, curvature.size, clearances.size)
        if count == 0:
            return math.inf, 0.0
        curvature_mask = distances[:count] <= float(preview_distance) + 1e-9
        if not np.any(curvature_mask):
            curvature_mask = np.ones(count, dtype=bool)
        clearance_horizon = min(
            float(preview_distance),
            max(float(trajectory.validity_distance), 0.0),
        )
        clearance_mask = distances[:count] <= clearance_horizon + 1e-9
        if not np.any(clearance_mask):
            clearance_mask = distances[:count] <= distances[0] + 1e-9
        curvature_values = np.abs(curvature[:count][curvature_mask])
        curvature_values = _rolling_median(
            curvature_values,
            self.config.curvature_smoothing_window,
        )
        curvature_values = _finite_array(curvature_values)
        preview_curvature = (
            float(np.percentile(curvature_values, float(self.config.curvature_percentile)))
            if curvature_values.size
            else 0.0
        )
        clearance_values = _finite_array(clearances[:count][clearance_mask])
        minimum_clearance = float(np.min(clearance_values)) if clearance_values.size else 0.0
        return minimum_clearance, preview_curvature

    def _stability_limit(self, stability, hard_limit):
        config = self.config

        def normalized(value, soft):
            value = max(abs(float(value)), 0.0)
            soft = max(float(soft), 1e-6)
            return value / (value + soft)

        severity = (
            0.32 * normalized(stability.steering_rate, config.stability_steering_rate_soft)
            + 0.28 * normalized(stability.steering_jerk, config.stability_steering_jerk_soft)
            + 0.20 * normalized(stability.direction_change_rate, config.stability_direction_change_soft)
            + 0.20 * normalized(stability.candidate_switch_rate, config.stability_candidate_switch_soft)
        )
        return float(hard_limit - np.clip(severity, 0.0, 1.0) * (hard_limit - config.minimum_speed))

    def compute(
        self,
        trajectory,
        current_speed,
        previous_command_speed,
        dt,
        stability=None,
        passthrough_speed=None,
        previous_preview_curvature=None,
    ):
        config = self.config
        stability = stability or StabilityMetrics()
        passthrough = float(previous_command_speed if passthrough_speed is None else passthrough_speed)
        hard_limit = max(float(config.hard_speed_limit), 0.0)
        if not config.enabled:
            return AdaptiveSpeedResult(
                selected_candidate_type=str(trajectory.candidate_type),
                candidate_valid=True,
                hard_speed_limit=hard_limit,
                curvature_speed_limit=hard_limit,
                clearance_speed_limit=hard_limit,
                stopping_speed_limit=hard_limit,
                stability_speed_limit=hard_limit,
                raw_target_speed=passthrough,
                rate_limited_speed=passthrough,
                final_speed=passthrough,
                preview_distance=0.0,
                preview_curvature=0.0,
                minimum_predicted_clearance=math.inf,
                front_clearance=float(trajectory.front_clearance),
                required_stopping_distance=0.0,
                stopping_distance_margin=math.inf,
                acceleration_command=0.0,
                emergency=False,
                reason="disabled",
            )

        preview = self.preview_distance(current_speed)
        minimum_clearance, preview_curvature = self._preview_metrics(trajectory, preview)
        candidate_valid = minimum_clearance >= float(config.clearance_hard)
        nominal_limit = min(hard_limit, max(float(config.nominal_straight_speed), 0.0))
        if preview_curvature <= 1e-9:
            v_curve = hard_limit
        else:
            v_curve = math.sqrt(
                max(float(config.lateral_accel_limit), 0.0)
                / max(float(preview_curvature), 1e-9)
            )
        v_curve = min(float(v_curve), hard_limit)

        clearance_span = max(float(config.clearance_free) - float(config.clearance_hard), 1e-6)
        alpha = float(
            np.clip(
                (minimum_clearance - float(config.clearance_hard)) / clearance_span,
                0.0,
                1.0,
            )
        )
        v_clear = float(config.clearance_speed_min) + alpha * (
            hard_limit - float(config.clearance_speed_min)
        )
        v_clear = float(np.clip(v_clear, 0.0, hard_limit))

        front_clearance = max(float(trajectory.front_clearance), 0.0)
        stopping_room = max(front_clearance - float(config.stopping_margin), 0.0)
        safe_deceleration = max(float(config.safe_deceleration), 1e-6)
        control_delay = max(float(config.control_delay), 0.0)
        v_stop_no_delay = math.sqrt(max(2.0 * safe_deceleration * stopping_room, 0.0))
        v_stop_with_delay = (
            -safe_deceleration * control_delay
            + math.sqrt(
                (safe_deceleration * control_delay) ** 2
                + 2.0 * safe_deceleration * stopping_room
            )
        )
        v_stop = min(hard_limit, v_stop_no_delay, max(v_stop_with_delay, 0.0))
        v_stability = self._stability_limit(stability, hard_limit)
        required_distance = self.required_stopping_distance(current_speed, config)
        stopping_margin = front_clearance - required_distance
        lateral_accel = float(current_speed) ** 2 * preview_curvature
        emergency = bool(
            not candidate_valid
            or front_clearance <= float(config.stopping_margin)
            or required_distance > front_clearance
            or lateral_accel > float(config.lateral_accel_hard_limit)
        )

        if not candidate_valid:
            raw_target = 0.0
            reason = "invalid_clearance"
            passthrough_selected = False
        else:
            limits = {
                "hard_limit": nominal_limit,
                "curvature": v_curve,
                "clearance": v_clear,
                "stopping": v_stop,
                "stability": v_stability,
            }
            reason = min(limits, key=limits.get)
            raw_target = float(limits[reason])
            if not emergency:
                raw_target = max(raw_target, float(config.minimum_speed))
            bounded_passthrough = float(np.clip(passthrough, 0.0, hard_limit))
            passthrough_selected = bool(
                config.passthrough_ceiling_enabled
                and bounded_passthrough <= raw_target
            )
            if passthrough_selected:
                raw_target = bounded_passthrough
                reason = "primary_passthrough"

        dt = max(float(dt), 1e-4)
        previous = max(float(previous_command_speed), 0.0)
        if passthrough_selected:
            rate_limited = raw_target
        elif raw_target >= previous:
            recovering = (
                previous_preview_curvature is not None
                and preview_curvature < 0.75 * max(float(previous_preview_curvature), 1e-9)
                and minimum_clearance >= float(config.clearance_free)
            )
            acceleration_limit = float(config.exit_acceleration if recovering else config.max_acceleration)
            rate_limited = min(raw_target, previous + acceleration_limit * dt)
        else:
            deceleration = float(config.emergency_deceleration if emergency else config.max_deceleration)
            rate_limited = max(raw_target, previous - deceleration * dt)
        final_speed = float(np.clip(rate_limited, 0.0, hard_limit))
        if not emergency and not passthrough_selected:
            final_speed = max(final_speed, min(float(config.minimum_speed), hard_limit))
        if config.passthrough_ceiling_enabled:
            final_speed = min(
                final_speed,
                float(np.clip(passthrough, 0.0, hard_limit)),
            )
        acceleration_command = (final_speed - previous) / dt
        return AdaptiveSpeedResult(
            selected_candidate_type=str(trajectory.candidate_type),
            candidate_valid=bool(candidate_valid),
            hard_speed_limit=hard_limit,
            curvature_speed_limit=float(v_curve),
            clearance_speed_limit=float(v_clear),
            stopping_speed_limit=float(v_stop),
            stability_speed_limit=float(v_stability),
            raw_target_speed=float(raw_target),
            rate_limited_speed=float(rate_limited),
            final_speed=final_speed,
            preview_distance=preview,
            preview_curvature=float(preview_curvature),
            minimum_predicted_clearance=float(minimum_clearance),
            front_clearance=front_clearance,
            required_stopping_distance=required_distance,
            stopping_distance_margin=float(stopping_margin),
            acceleration_command=float(acceleration_command),
            emergency=emergency,
            reason=reason,
        )
