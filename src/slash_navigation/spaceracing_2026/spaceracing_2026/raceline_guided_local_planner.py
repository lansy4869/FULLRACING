"""ROS-independent minimum-curvature-guided local trajectory planning."""

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog, minimize


def wrap_angle(angle):
    return math.atan2(math.sin(float(angle)), math.cos(float(angle)))


def _trapezoid(values, coordinates):
    values = np.asarray(values, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    if values.size < 2 or coordinates.size < 2:
        return 0.0
    count = min(values.size, coordinates.size)
    return float(np.sum(0.5 * (values[:count - 1] + values[1:count]) * np.diff(coordinates[:count])))


class RejectionReason(str, Enum):
    NONE = "NONE"
    CURVATURE_LIMIT = "CURVATURE_LIMIT"
    CURVATURE_RATE_LIMIT = "CURVATURE_RATE_LIMIT"
    STEERING_RATE_LIMIT = "STEERING_RATE_LIMIT"
    LATERAL_ACCEL_LIMIT = "LATERAL_ACCEL_LIMIT"
    TERMINAL_HEADING_UNREACHABLE = "TERMINAL_HEADING_UNREACHABLE"
    TERMINAL_LATERAL_UNREACHABLE = "TERMINAL_LATERAL_UNREACHABLE"
    NON_FORWARD_PROGRESS = "NON_FORWARD_PROGRESS"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"
    MAP_BOUNDARY = "MAP_BOUNDARY"
    MAP_CLEARANCE = "MAP_CLEARANCE"
    SCAN_COLLISION = "SCAN_COLLISION"
    FOOTPRINT_COLLISION = "FOOTPRINT_COLLISION"


@dataclass
class PlannerConfig:
    enabled: bool = False
    wheelbase: float = 0.25
    vehicle_length: float = 0.50
    vehicle_width: float = 0.29
    laser_x_offset: float = 0.12
    lookaheads: tuple = (2.0, 3.5, 5.0, 7.0)
    offsets: tuple = (-0.16, -0.08, 0.0, 0.08, 0.16)
    min_footprint_clearance: float = 0.43
    footprint_uncertainty_margin: float = 0.12
    trajectory_ds: float = 0.10
    max_steering_angle: float = 0.42
    max_steering_rate: float = 10.0
    max_curvature_rate: float = 3.0
    max_lateral_accel: float = 8.0
    terminal_heading_limit: float = 0.30
    projection_search_window: int = 45
    projection_max_distance: float = 2.5
    projection_max_backward_m: float = 1.0
    projection_max_jump_m: float = 12.0
    odom_timeout_s: float = 0.25
    reference_timeout_s: float = 0.50
    commit_time_s: float = 0.40
    switch_confirm_frames: int = 4
    switch_min_interval_s: float = 0.20
    switch_cost_improvement: float = 0.08
    remaining_length_min_m: float = 0.80
    trajectory_max_lateral_error_m: float = 0.25
    trajectory_max_heading_error_rad: float = 0.30
    controller_lookahead_base: float = 0.80
    controller_lookahead_gain: float = 0.22
    controller_heading_gain: float = 0.12
    steering_rate_limit: float = 1.4
    steering_jerk_limit: float = 18.0
    cost_reference_weight: float = 5.0
    cost_heading_weight: float = 1.0
    cost_curvature_weight: float = 0.12
    cost_curvature_rate_weight: float = 0.03
    cost_clearance_weight: float = 0.08
    cost_progress_weight: float = 0.02
    cost_switch_weight: float = 0.12


@dataclass
class ClosedRaceline:
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    curvature: np.ndarray
    left_width: np.ndarray
    right_width: np.ndarray
    length: float

    @classmethod
    def from_dict(cls, trajectory):
        x = np.asarray(trajectory["x"], dtype=float).ravel()
        y = np.asarray(trajectory["y"], dtype=float).ravel()
        s = np.asarray(trajectory["s"], dtype=float).ravel()
        yaw = np.asarray(trajectory["yaw"], dtype=float).ravel()
        curvature = np.asarray(trajectory.get("curvature", np.zeros_like(s)), dtype=float).ravel()
        left = np.asarray(
            trajectory.get("left_clearance", np.full_like(s, 2.0)), dtype=float
        ).ravel()
        right = np.asarray(
            trajectory.get("right_clearance", np.full_like(s, 2.0)), dtype=float
        ).ravel()
        count = min(len(x), len(y), len(s), len(yaw), len(curvature), len(left), len(right))
        if count < 3:
            raise ValueError("closed raceline needs at least three points")
        x = x[:count]
        y = y[:count]
        supplied_yaw = np.asarray(yaw[:count], dtype=float)
        tangent_yaw = np.unwrap(
            np.arctan2(
                np.roll(y, -1) - np.roll(y, 1),
                np.roll(x, -1) - np.roll(x, 1),
            )
        )
        heading_delta = np.arctan2(
            np.sin(supplied_yaw - tangent_yaw),
            np.cos(supplied_yaw - tangent_yaw),
        )
        # Some trajectory_toolbox CSVs store psi in a north-referenced frame.
        # XY is authoritative for map-frame path tracking when the disagreement
        # is a persistent convention offset rather than local discretization noise.
        if float(np.median(np.abs(heading_delta))) > 0.35:
            map_yaw = tangent_yaw
        else:
            map_yaw = np.unwrap(supplied_yaw)
        length = float(trajectory.get("length", 0.0))
        if length <= float(s[count - 1]):
            length = float(
                s[count - 1]
                + math.hypot(x[0] - x[count - 1], y[0] - y[count - 1])
            )
        return cls(
            s=s[:count].copy(),
            x=x.copy(),
            y=y.copy(),
            yaw=map_yaw,
            curvature=curvature[:count].copy(),
            left_width=left[:count].copy(),
            right_width=right[:count].copy(),
            length=length,
        )

    def interpolate(self, progress_s):
        query = float(progress_s) % self.length
        s_ext = np.r_[self.s, self.length]
        yaw_end = self.yaw[0] + round((self.yaw[-1] - self.yaw[0]) / (2.0 * math.pi)) * 2.0 * math.pi
        if yaw_end <= self.yaw[-1] and self.yaw[-1] - self.yaw[0] > math.pi:
            yaw_end += 2.0 * math.pi
        values = {
            "x": np.r_[self.x, self.x[0]],
            "y": np.r_[self.y, self.y[0]],
            "yaw": np.r_[self.yaw, yaw_end],
            "curvature": np.r_[self.curvature, self.curvature[0]],
            "left_width": np.r_[self.left_width, self.left_width[0]],
            "right_width": np.r_[self.right_width, self.right_width[0]],
        }
        return {name: float(np.interp(query, s_ext, array)) for name, array in values.items()}


@dataclass(frozen=True)
class ProjectionResult:
    valid: bool
    nearest_index: int = -1
    progress_s: float = 0.0
    progress_unwrapped_m: float = 0.0
    cross_track_error: float = 0.0
    heading_error: float = 0.0
    reference_yaw: float = 0.0
    reference_curvature: float = 0.0
    distance_m: float = math.inf
    failure_reason: str = ""


@dataclass(frozen=True)
class TargetState:
    progress_s: float
    x: float
    y: float
    yaw: float
    curvature: float
    left_width: float
    right_width: float
    lateral_offset: float


@dataclass(frozen=True)
class LocalTrajectoryPoint:
    s_local: float
    x_vehicle: float
    y_vehicle: float
    yaw_vehicle: float
    x_map: float
    y_map: float
    yaw_map: float
    curvature: float
    left_clearance: float = math.inf
    right_clearance: float = math.inf
    footprint_clearance: float = math.inf


@dataclass(frozen=True)
class LocalTrajectoryCandidate:
    candidate_id: int
    lookahead_m: float
    lateral_offset_m: float
    points: tuple
    min_clearance_m: float
    max_curvature: float
    max_curvature_rate: float
    terminal_heading_error: float
    progress_m: float
    cost: float
    feasible: bool
    rejection_reason: str
    min_clearance_point: tuple = None
    closest_obstacle_point: tuple = None


@dataclass(frozen=True)
class CommitResult:
    candidate: LocalTrajectoryCandidate = None
    switched: bool = False
    reason: str = ""
    age_s: float = 0.0


@dataclass(frozen=True)
class TrackingCommand:
    raw_steering: float
    rate_limited_steering: float
    final_steering: float
    steering_rate: float
    steering_jerk: float
    lookahead_m: float
    lookahead_point: tuple
    lateral_error_m: float
    heading_error_rad: float


@dataclass(frozen=True)
class PlanResult:
    control_override: bool
    fallback_active: bool
    fallback_reason: str
    projection: ProjectionResult = None
    candidates: tuple = field(default_factory=tuple)
    selected_candidate: LocalTrajectoryCandidate = None
    committed_candidate: LocalTrajectoryCandidate = None
    commit: CommitResult = None
    tracking: TrackingCommand = None


@dataclass
class MapDistanceField:
    distance: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float

    def __post_init__(self):
        self.distance = np.asarray(self.distance, dtype=float)
        self.resolution = float(self.resolution)
        self.origin_x = float(self.origin_x)
        self.origin_y = float(self.origin_y)

    def sample(self, points):
        points = np.asarray(points, dtype=float).reshape((-1, 2))
        width = self.distance.shape[1]
        height = self.distance.shape[0]
        map_x = (points[:, 0] - self.origin_x) / self.resolution
        map_y = (points[:, 1] - self.origin_y) / self.resolution
        inside = (
            (map_x >= 0.0)
            & (map_y >= 0.0)
            & (map_x < width)
            & (map_y < height)
        )
        values = np.full(points.shape[0], math.nan, dtype=float)
        if np.any(inside):
            center_x = np.clip(map_x[inside] - 0.5, 0.0, width - 1.0)
            center_y = np.clip(map_y[inside] - 0.5, 0.0, height - 1.0)
            col0 = np.floor(center_x).astype(int)
            row0 = np.floor(center_y).astype(int)
            col1 = np.minimum(col0 + 1, width - 1)
            row1 = np.minimum(row0 + 1, height - 1)
            fraction_x = center_x - col0
            fraction_y = center_y - row0
            top = (
                (1.0 - fraction_x) * self.distance[row0, col0]
                + fraction_x * self.distance[row0, col1]
            )
            bottom = (
                (1.0 - fraction_x) * self.distance[row1, col0]
                + fraction_x * self.distance[row1, col1]
            )
            values[inside] = (1.0 - fraction_y) * top + fraction_y * bottom
        return values, inside


class CommitManager:
    def __init__(self, config):
        self.config = config
        self.current = None
        self.commit_start_s = None
        self.last_switch_s = -math.inf
        self.pending_id = None
        self.pending_frames = 0

    @staticmethod
    def _best(candidates):
        feasible = [candidate for candidate in candidates if candidate.feasible]
        return min(feasible, key=lambda item: (item.cost, item.candidate_id)) if feasible else None

    def _set(self, candidate, now_s, reason):
        changed = self.current is None or self.current.candidate_id != candidate.candidate_id
        self.current = candidate
        if changed:
            self.commit_start_s = float(now_s)
            self.last_switch_s = float(now_s)
        self.pending_id = None
        self.pending_frames = 0
        return CommitResult(candidate, changed, reason, 0.0 if changed else float(now_s - self.commit_start_s))

    def update(
        self,
        candidates,
        now_s,
        lateral_error=0.0,
        heading_error=0.0,
        current_valid=None,
        remaining_length=math.inf,
    ):
        best = self._best(candidates)
        if self.current is None:
            return self._set(best, now_s, "INITIAL") if best is not None else CommitResult(reason="NO_FEASIBLE")
        by_id = {candidate.candidate_id: candidate for candidate in candidates}
        current_update = by_id.get(self.current.candidate_id)
        geometry_valid = (
            bool(current_valid)
            if current_valid is not None
            else bool(current_update is not None and current_update.feasible)
        )
        current_bad = (
            current_update is None
            or not geometry_valid
            or float(remaining_length) < float(self.config.remaining_length_min_m)
            or abs(float(lateral_error)) > float(self.config.trajectory_max_lateral_error_m)
            or abs(float(heading_error)) > float(self.config.trajectory_max_heading_error_rad)
        )
        if current_bad:
            if best is None:
                self.current = None
                return CommitResult(reason="CURRENT_UNSAFE_NO_REPLACEMENT")
            return self._set(best, now_s, "CURRENT_UNSAFE")

        age = float(now_s - self.commit_start_s)
        if best is None or best.candidate_id == self.current.candidate_id:
            self.pending_id = None
            self.pending_frames = 0
            return CommitResult(self.current, False, "HOLD", age)
        improvement = float(self.current.cost - best.cost)
        interval_ok = float(now_s - self.last_switch_s) >= float(self.config.switch_min_interval_s)
        if (
            age < float(self.config.commit_time_s)
            or not interval_ok
            or improvement < float(self.config.switch_cost_improvement)
        ):
            self.pending_id = None
            self.pending_frames = 0
            return CommitResult(self.current, False, "COMMIT_HOLD", age)
        if self.pending_id == best.candidate_id:
            self.pending_frames += 1
        else:
            self.pending_id = best.candidate_id
            self.pending_frames = 1
        if self.pending_frames >= int(self.config.switch_confirm_frames):
            return self._set(best, now_s, "CONFIRMED_BETTER")
        return CommitResult(self.current, False, "SWITCH_PENDING", age)


def _footprint_samples(x, y, yaw, config):
    half_l = 0.5 * float(config.vehicle_length)
    half_w = 0.5 * float(config.vehicle_width)
    local = np.asarray(
        [
            [-half_l, -half_w], [-half_l, 0.0], [-half_l, half_w],
            [0.0, -half_w], [0.0, half_w],
            [half_l, -half_w], [half_l, 0.0], [half_l, half_w],
        ],
        dtype=float,
    )
    cosine = math.cos(float(yaw))
    sine = math.sin(float(yaw))
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
    return local @ rotation.T + np.asarray([float(x), float(y)])


def _scan_clearance(point, scan_points, config):
    if scan_points.size == 0:
        return math.inf, None
    dx = scan_points[:, 0] - float(point.x_vehicle)
    dy = scan_points[:, 1] - float(point.y_vehicle)
    cosine = math.cos(float(point.yaw_vehicle))
    sine = math.sin(float(point.yaw_vehicle))
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    outside_x = np.maximum(np.abs(local_x) - 0.5 * float(config.vehicle_length), 0.0)
    outside_y = np.maximum(np.abs(local_y) - 0.5 * float(config.vehicle_width), 0.0)
    clearance = np.hypot(outside_x, outside_y)
    index = int(np.argmin(clearance))
    return float(clearance[index]), tuple(float(v) for v in scan_points[index])


def track_candidate(candidate, speed, previous_steering, previous_rate, dt, config):
    points = list(candidate.points)
    lookahead = float(config.controller_lookahead_base) + float(config.controller_lookahead_gain) * max(float(speed), 0.0)
    target = next((point for point in points if point.s_local >= lookahead), points[-1])
    distance_sq = max(target.x_vehicle ** 2 + target.y_vehicle ** 2, 1e-6)
    raw = math.atan2(
        2.0 * float(config.wheelbase) * target.y_vehicle,
        distance_sq,
    ) + float(config.controller_heading_gain) * float(target.yaw_vehicle)
    raw = float(np.clip(raw, -float(config.max_steering_angle), float(config.max_steering_angle)))
    dt = max(float(dt), 1e-3)
    desired_rate = (raw - float(previous_steering)) / dt
    jerk_low = float(previous_rate) - float(config.steering_jerk_limit) * dt
    jerk_high = float(previous_rate) + float(config.steering_jerk_limit) * dt
    limited_rate = float(np.clip(desired_rate, jerk_low, jerk_high))
    limited_rate = float(np.clip(limited_rate, -float(config.steering_rate_limit), float(config.steering_rate_limit)))
    final = float(previous_steering) + limited_rate * dt
    final = float(np.clip(final, -float(config.max_steering_angle), float(config.max_steering_angle)))
    actual_rate = (final - float(previous_steering)) / dt
    return TrackingCommand(
        raw_steering=raw,
        rate_limited_steering=final,
        final_steering=final,
        steering_rate=actual_rate,
        steering_jerk=(actual_rate - float(previous_rate)) / dt,
        lookahead_m=lookahead,
        lookahead_point=(float(target.x_vehicle), float(target.y_vehicle)),
        lateral_error_m=float(points[0].y_vehicle),
        heading_error_rad=float(points[0].yaw_vehicle),
    )


class RacelineGuidedLocalPlanner:
    def __init__(self, raceline, config=None):
        self.raceline = raceline
        self.config = config or PlannerConfig()
        self.previous_index = None
        self.previous_progress_unwrapped = None
        self.commit_manager = CommitManager(self.config)

    @property
    def required_clearance(self):
        return float(self.config.min_footprint_clearance) + float(
            self.config.footprint_uncertainty_margin
        )

    def project_pose(self, x, y, yaw):
        count = self.raceline.x.size
        if self.previous_index is None:
            indexes = np.arange(count, dtype=int)
        else:
            radius = max(int(self.config.projection_search_window), 2)
            indexes = (self.previous_index + np.arange(-radius, radius + 1)) % count
        dx = self.raceline.x[indexes] - float(x)
        dy = self.raceline.y[indexes] - float(y)
        nearest_local = int(np.argmin(dx * dx + dy * dy))
        nearest = int(indexes[nearest_local])
        distance = float(math.hypot(dx[nearest_local], dy[nearest_local]))
        reference_yaw = float(self.raceline.yaw[nearest])
        heading_error = wrap_angle(float(yaw) - reference_yaw)
        forward_x = math.cos(reference_yaw)
        forward_y = math.sin(reference_yaw)
        left_x = -math.sin(reference_yaw)
        left_y = math.cos(reference_yaw)
        position_dx = float(x) - self.raceline.x[nearest]
        position_dy = float(y) - self.raceline.y[nearest]
        cross_track = float(
            position_dx * left_x
            + position_dy * left_y
        )
        longitudinal = position_dx * forward_x + position_dy * forward_y
        progress = float(
            (self.raceline.s[nearest] + longitudinal) % self.raceline.length
        )
        if self.previous_progress_unwrapped is None:
            unwrapped = progress
        else:
            lap = round((self.previous_progress_unwrapped - progress) / self.raceline.length)
            unwrapped = progress + lap * self.raceline.length
            delta = unwrapped - self.previous_progress_unwrapped
            if delta < -0.5 * self.raceline.length:
                unwrapped += self.raceline.length
            elif delta > 0.5 * self.raceline.length:
                unwrapped -= self.raceline.length
        failure = ""
        if distance > float(self.config.projection_max_distance):
            failure = "TOO_FAR_FROM_RACELINE"
        elif abs(heading_error) > math.pi / 2.0:
            failure = "DIRECTION_REVERSED"
        elif self.previous_progress_unwrapped is not None:
            delta = unwrapped - self.previous_progress_unwrapped
            if delta < -float(self.config.projection_max_backward_m):
                failure = "PROGRESS_REVERSED"
            elif delta > float(self.config.projection_max_jump_m):
                failure = "PROGRESS_JUMP"
        valid = not failure
        if valid:
            self.previous_index = nearest
            self.previous_progress_unwrapped = unwrapped
        return ProjectionResult(
            valid=valid,
            nearest_index=nearest,
            progress_s=progress,
            progress_unwrapped_m=unwrapped,
            cross_track_error=cross_track,
            heading_error=heading_error,
            reference_yaw=reference_yaw,
            reference_curvature=float(self.raceline.curvature[nearest]),
            distance_m=distance,
            failure_reason=failure,
        )

    def target_state(self, projection, lookahead_m, lateral_offset_m):
        sample = self.raceline.interpolate(projection.progress_s + float(lookahead_m))
        yaw = float(sample["yaw"])
        offset = float(lateral_offset_m)
        return TargetState(
            progress_s=(projection.progress_s + float(lookahead_m)) % self.raceline.length,
            x=float(sample["x"] - math.sin(yaw) * offset),
            y=float(sample["y"] + math.cos(yaw) * offset),
            yaw=yaw,
            curvature=float(sample["curvature"]),
            left_width=float(sample["left_width"]),
            right_width=float(sample["right_width"]),
            lateral_offset=offset,
        )

    def _offset_feasibility(self, sample, map_field, extra_offsets=()):
        if map_field is None:
            offsets = np.unique(np.r_[np.arange(-1.0, 1.0001, 0.02), extra_offsets])
            return offsets, np.ones(offsets.size, dtype=bool)
        yaw = float(sample["yaw"])
        normal = np.asarray([-math.sin(yaw), math.cos(yaw)], dtype=float)
        center = np.asarray([float(sample["x"]), float(sample["y"])], dtype=float)
        offsets = np.unique(
            np.r_[np.arange(-1.0, 1.0001, 0.02), extra_offsets]
        )
        centers = center[None, :] + offsets[:, None] * normal[None, :]
        half_l = 0.5 * float(self.config.vehicle_length)
        half_w = 0.5 * float(self.config.vehicle_width)
        local = np.asarray(
            [
                [-half_l, -half_w], [-half_l, 0.0], [-half_l, half_w],
                [0.0, -half_w], [0.0, half_w],
                [half_l, -half_w], [half_l, 0.0], [half_l, half_w],
            ],
            dtype=float,
        )
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
        footprint = centers[:, None, :] + (local @ rotation.T)[None, :, :]
        values, inside = map_field.sample(footprint.reshape((-1, 2)))
        values = values.reshape((offsets.size, local.shape[0]))
        inside = inside.reshape((offsets.size, local.shape[0]))
        feasible = np.all(inside, axis=1) & np.all(np.isfinite(values), axis=1)
        feasible &= np.min(values, axis=1) >= self.required_clearance
        return offsets, feasible

    def _map_safe_offset(self, sample, desired_offset, map_field, cache=None, cache_key=None):
        if map_field is None:
            return float(desired_offset)
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        offsets, feasible = self._offset_feasibility(
            sample,
            map_field,
            extra_offsets=(float(desired_offset),),
        )
        indexes = np.flatnonzero(feasible)
        if indexes.size:
            best = int(
                indexes[
                    np.argmin(
                        np.abs(offsets[indexes] - float(desired_offset))
                        + 1e-6 * np.abs(offsets[indexes])
                    )
                ]
            )
            result = float(offsets[best])
        else:
            result = float(desired_offset)
        if cache is not None:
            cache[cache_key] = result
        return result

    def _safe_offset_components(self, sample, map_field, extra_offsets=()):
        offsets, feasible = self._offset_feasibility(sample, map_field, extra_offsets)
        safe = offsets[feasible]
        if safe.size == 0:
            return tuple()
        split = np.flatnonzero(np.diff(safe) > 0.031) + 1
        groups = np.split(safe, split)
        components = []
        for group in groups:
            lower = float(group[0])
            upper = float(group[-1])
            if upper - lower > 0.02:
                lower += 0.005
                upper -= 0.005
            components.append((lower, upper))
        return tuple(components)

    @staticmethod
    def _distance_to_interval(value, interval):
        lower, upper = interval
        if value < lower:
            return lower - value
        if value > upper:
            return value - upper
        return 0.0

    def _safe_corridor_for_path(
        self,
        projection,
        distance,
        requested_offset,
        map_field,
        component_cache,
    ):
        lower = np.empty(len(distance), dtype=float)
        upper = np.empty(len(distance), dtype=float)
        previous = float(projection.cross_track_error)
        for index, forward_distance in enumerate(distance):
            progress = float(
                (projection.progress_s + float(forward_distance)) % self.raceline.length
            )
            key = round(progress, 2)
            components = component_cache.get(key)
            if components is None:
                sample = self.raceline.interpolate(progress)
                components = self._safe_offset_components(sample, map_field)
                component_cache[key] = components
            if not components:
                lower[index] = requested_offset
                upper[index] = requested_offset
                previous = requested_offset
                continue
            selected = min(
                components,
                key=lambda interval: (
                    self._distance_to_interval(previous, interval),
                    self._distance_to_interval(float(requested_offset), interval),
                    abs(0.5 * (interval[0] + interval[1])),
                ),
            )
            lower[index], upper[index] = selected
            previous = float(np.clip(previous, selected[0], selected[1]))
        return lower, upper

    def _smooth_offset_in_corridor(
        self,
        lower,
        upper,
        current_offset,
        requested_offset,
        initial_heading_error=0.0,
        sample_spacing=1.0,
    ):
        lower = np.asarray(lower, dtype=float).copy()
        upper = np.asarray(upper, dtype=float).copy()
        if lower.shape != upper.shape or lower.ndim != 1 or lower.size < 3:
            raise ValueError("safe corridor bounds must be matching one-dimensional arrays")
        if np.any(lower > upper):
            raise ValueError("safe corridor lower bound exceeds upper bound")
        start = float(current_offset)
        lower[0] = min(lower[0], start)
        upper[0] = max(upper[0], start)
        terminal = float(np.clip(requested_offset, lower[-1], upper[-1]))
        initial = np.clip(np.full(lower.size, float(requested_offset)), lower, upper)
        initial[0] = start
        initial[-1] = terminal
        reference_weight = 1.0
        slope_weight = 8.0
        curvature_weight = 80.0

        def objective(values):
            reference = values - float(requested_offset)
            slope = np.diff(values)
            curvature = np.diff(values, n=2)
            cost = (
                reference_weight * float(np.dot(reference, reference))
                + slope_weight * float(np.dot(slope, slope))
                + curvature_weight * float(np.dot(curvature, curvature))
            )
            gradient = 2.0 * reference_weight * reference
            gradient[:-1] -= 2.0 * slope_weight * slope
            gradient[1:] += 2.0 * slope_weight * slope
            gradient[:-2] += 2.0 * curvature_weight * curvature
            gradient[1:-1] -= 4.0 * curvature_weight * curvature
            gradient[2:] += 2.0 * curvature_weight * curvature
            return cost, gradient

        bounds = list(zip(lower, upper))
        bounds[0] = (start, start)
        bounds[-1] = (terminal, terminal)
        if lower.size >= 4:
            desired_start_neighbor = start + math.tan(
                float(initial_heading_error)
            ) * float(sample_spacing)
            start_neighbor = float(
                np.clip(desired_start_neighbor, lower[1], upper[1])
            )
            terminal_neighbor = float(np.clip(terminal, lower[-2], upper[-2]))
            initial[1] = start_neighbor
            initial[-2] = terminal_neighbor
            bounds[1] = (start_neighbor, start_neighbor)
            bounds[-2] = (terminal_neighbor, terminal_neighbor)
        count = lower.size
        reference_count = count
        slope_count = count - 1
        curvature_count = count - 2
        variable_count = count + reference_count + slope_count + curvature_count
        linear_cost = np.zeros(variable_count, dtype=float)
        reference_start = count
        slope_start = reference_start + reference_count
        curvature_start = slope_start + slope_count
        linear_cost[reference_start:slope_start] = reference_weight
        linear_cost[slope_start:curvature_start] = slope_weight
        linear_cost[curvature_start:] = curvature_weight
        constraint_rows = []
        constraint_limits = []

        def add_absolute_constraint(coefficients, auxiliary_index, center=0.0):
            positive = np.zeros(variable_count, dtype=float)
            positive[:count] = coefficients
            positive[auxiliary_index] = -1.0
            negative = np.zeros(variable_count, dtype=float)
            negative[:count] = -coefficients
            negative[auxiliary_index] = -1.0
            constraint_rows.extend((positive, negative))
            constraint_limits.extend((float(center), -float(center)))

        for index in range(count):
            coefficients = np.zeros(count, dtype=float)
            coefficients[index] = 1.0
            add_absolute_constraint(
                coefficients,
                reference_start + index,
                center=requested_offset,
            )
        for index in range(slope_count):
            coefficients = np.zeros(count, dtype=float)
            coefficients[index:index + 2] = (-1.0, 1.0)
            add_absolute_constraint(coefficients, slope_start + index)
        for index in range(curvature_count):
            coefficients = np.zeros(count, dtype=float)
            coefficients[index:index + 3] = (1.0, -2.0, 1.0)
            add_absolute_constraint(coefficients, curvature_start + index)

        spacing = max(float(sample_spacing), 1e-6)
        curvature_step_limit = (
            math.tan(float(self.config.max_steering_angle))
            / float(self.config.wheelbase)
            * spacing ** 2
        )
        curvature_rate_step_limit = (
            float(self.config.max_curvature_rate) * spacing ** 3
        )
        for order, coefficients, limit in (
            (2, (1.0, -2.0, 1.0), curvature_step_limit),
            (3, (-1.0, 3.0, -3.0, 1.0), curvature_rate_step_limit),
        ):
            for index in range(count - order):
                positive = np.zeros(variable_count, dtype=float)
                positive[index:index + order + 1] = coefficients
                constraint_rows.extend((positive, -positive))
                constraint_limits.extend((limit, limit))

        linear_bounds = bounds + [
            (0.0, None)
            for _ in range(variable_count - count)
        ]
        linear_result = linprog(
            linear_cost,
            A_ub=np.asarray(constraint_rows, dtype=float),
            b_ub=np.asarray(constraint_limits, dtype=float),
            bounds=linear_bounds,
            method="highs",
        )
        if linear_result.success and np.all(np.isfinite(linear_result.x[:count])):
            values = linear_result.x[:count]
        else:
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 80, "ftol": 1e-10, "maxls": 30},
            )
            result_is_usable = np.all(np.isfinite(result.x)) and (
                result.success or float(result.fun) < float(objective(initial)[0])
            )
            values = result.x if result_is_usable else initial
        values = np.clip(values, lower, upper)
        values[0] = start
        values[-1] = terminal
        return values

    def _map_safe_target_state(self, projection, lookahead_m, desired_offset, map_field, cache=None):
        target = self.target_state(projection, lookahead_m, desired_offset)
        if map_field is None:
            return target
        sample = self.raceline.interpolate(projection.progress_s + float(lookahead_m))
        key = (round(float(target.progress_s), 2), round(float(desired_offset), 3))
        safe_offset = self._map_safe_offset(
            sample,
            desired_offset,
            map_field,
            cache=cache,
            cache_key=key,
        )
        return self.target_state(projection, lookahead_m, safe_offset)

    def _generate_path(self, pose, target):
        x0, y0, yaw0 = (float(value) for value in pose)
        chord = max(math.hypot(target.x - x0, target.y - y0), 0.05)
        count = max(3, int(math.ceil(chord / max(float(self.config.trajectory_ds), 0.02))) + 1)
        u = np.linspace(0.0, 1.0, count)
        p0 = np.asarray([x0, y0], dtype=float)
        p1 = np.asarray([target.x, target.y], dtype=float)
        tangent_scale = chord
        m0 = tangent_scale * np.asarray([math.cos(yaw0), math.sin(yaw0)], dtype=float)
        m1 = tangent_scale * np.asarray([math.cos(target.yaw), math.sin(target.yaw)], dtype=float)
        h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0
        h10 = u ** 3 - 2.0 * u ** 2 + u
        h01 = -2.0 * u ** 3 + 3.0 * u ** 2
        h11 = u ** 3 - u ** 2
        xy = h00[:, None] * p0 + h10[:, None] * m0 + h01[:, None] * p1 + h11[:, None] * m1
        dxy = (
            (6.0 * u ** 2 - 6.0 * u)[:, None] * p0
            + (3.0 * u ** 2 - 4.0 * u + 1.0)[:, None] * m0
            + (-6.0 * u ** 2 + 6.0 * u)[:, None] * p1
            + (3.0 * u ** 2 - 2.0 * u)[:, None] * m1
        )
        ddxy = (
            (12.0 * u - 6.0)[:, None] * p0
            + (6.0 * u - 4.0)[:, None] * m0
            + (-12.0 * u + 6.0)[:, None] * p1
            + (6.0 * u - 2.0)[:, None] * m1
        )
        yaw = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        speed_norm = np.linalg.norm(dxy, axis=1)
        curvature = (dxy[:, 0] * ddxy[:, 1] - dxy[:, 1] * ddxy[:, 0]) / np.maximum(speed_norm ** 3, 1e-9)
        segment = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s_local = np.r_[0.0, np.cumsum(segment)]
        cy = math.cos(yaw0)
        sy = math.sin(yaw0)
        delta = xy - p0
        x_vehicle = cy * delta[:, 0] + sy * delta[:, 1]
        y_vehicle = -sy * delta[:, 0] + cy * delta[:, 1]
        points = []
        for index in range(count):
            points.append(
                LocalTrajectoryPoint(
                    s_local=float(s_local[index]),
                    x_vehicle=float(x_vehicle[index]),
                    y_vehicle=float(y_vehicle[index]),
                    yaw_vehicle=wrap_angle(float(yaw[index] - yaw0)),
                    x_map=float(xy[index, 0]),
                    y_map=float(xy[index, 1]),
                    yaw_map=float(yaw[index]),
                    curvature=float(curvature[index]),
                    left_clearance=float(target.left_width),
                    right_clearance=float(target.right_width),
                )
            )
        return tuple(points)

    def _generate_raceline_path(
        self,
        projection,
        pose,
        target,
        lookahead,
        offset_profile,
    ):
        x0, y0, yaw0 = (float(value) for value in pose)
        count = max(
            3,
            int(math.ceil(float(lookahead) / max(float(self.config.trajectory_ds), 0.02))) + 1,
        )
        distance = np.linspace(0.0, float(lookahead), count)
        offsets = np.asarray(offset_profile, dtype=float)
        if offsets.shape != distance.shape:
            raise ValueError("offset profile length does not match trajectory samples")
        xy = np.empty((count, 2), dtype=float)
        reference_yaw = np.empty(count, dtype=float)
        left_width = np.empty(count, dtype=float)
        right_width = np.empty(count, dtype=float)
        for index, forward_distance in enumerate(distance):
            sample = self.raceline.interpolate(
                projection.progress_s + float(forward_distance)
            )
            sample_yaw = float(sample["yaw"])
            reference_yaw[index] = sample_yaw
            left_width[index] = float(sample["left_width"])
            right_width[index] = float(sample["right_width"])
        for index, sample_yaw in enumerate(reference_yaw):
            sample = self.raceline.interpolate(
                projection.progress_s + float(distance[index])
            )
            xy[index, 0] = float(sample["x"] - math.sin(sample_yaw) * offsets[index])
            xy[index, 1] = float(sample["y"] + math.cos(sample_yaw) * offsets[index])
        xy[0] = (x0, y0)
        control_stride = max(1, int(round(0.50 / max(float(self.config.trajectory_ds), 0.02))))
        control_indexes = np.unique(
            np.r_[np.arange(0, count, control_stride, dtype=int), count - 1]
        )
        control_distance = distance[control_indexes]
        spline_x = CubicSpline(
            control_distance,
            xy[control_indexes, 0],
            bc_type=((1, math.cos(yaw0)), (1, math.cos(target.yaw))),
        )
        spline_y = CubicSpline(
            control_distance,
            xy[control_indexes, 1],
            bc_type=((1, math.sin(yaw0)), (1, math.sin(target.yaw))),
        )
        xy[:, 0] = spline_x(distance)
        xy[:, 1] = spline_y(distance)
        dx = spline_x(distance, 1)
        dy = spline_y(distance, 1)
        ddx = spline_x(distance, 2)
        ddy = spline_y(distance, 2)
        yaw = np.unwrap(np.arctan2(dy, dx))
        norm = np.hypot(dx, dy)
        curvature = (dx * ddy - dy * ddx) / np.maximum(norm ** 3, 1e-9)
        segment = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s_local = np.r_[0.0, np.cumsum(segment)]
        cosine = math.cos(yaw0)
        sine = math.sin(yaw0)
        delta = xy - np.asarray([x0, y0], dtype=float)
        x_vehicle = cosine * delta[:, 0] + sine * delta[:, 1]
        y_vehicle = -sine * delta[:, 0] + cosine * delta[:, 1]
        return tuple(
            LocalTrajectoryPoint(
                s_local=float(s_local[index]),
                x_vehicle=float(x_vehicle[index]),
                y_vehicle=float(y_vehicle[index]),
                yaw_vehicle=wrap_angle(float(yaw[index] - yaw0)),
                x_map=float(xy[index, 0]),
                y_map=float(xy[index, 1]),
                yaw_map=float(yaw[index]),
                curvature=float(curvature[index]),
                left_clearance=float(left_width[index]),
                right_clearance=float(right_width[index]),
            )
            for index in range(count)
        )

    def _evaluate(self, candidate_id, lookahead, offset, points, target, speed, current_steering, map_field, scan_points):
        config = self.config
        curvature = np.asarray([point.curvature for point in points], dtype=float)
        s_local = np.asarray([point.s_local for point in points], dtype=float)
        finite = np.all(np.isfinite(curvature)) and np.all(np.isfinite(s_local))
        rejection = RejectionReason.NONE
        max_curvature = float(np.max(np.abs(curvature))) if curvature.size else math.inf
        ds = np.diff(s_local)
        curvature_rate = np.diff(curvature) / np.maximum(ds, 1e-6) if curvature.size > 1 else np.asarray([0.0])
        max_curvature_rate = float(np.max(np.abs(curvature_rate)))
        terminal_heading_error = abs(wrap_angle(points[-1].yaw_map - target.yaw))
        travel_time = float(lookahead) / max(float(speed), 0.5)
        lateral_reach = 0.5 * float(config.max_lateral_accel) * travel_time ** 2
        steering = np.arctan(float(config.wheelbase) * curvature)
        point_dt = np.maximum(ds / max(float(speed), 0.5), 1e-3)
        steering_rate = np.diff(np.r_[float(current_steering), steering]) / np.r_[point_dt[0] if point_dt.size else 0.01, point_dt]
        if not finite:
            rejection = RejectionReason.NUMERICAL_FAILURE
        elif np.any(ds <= 1e-6) or points[-1].x_vehicle <= 0.05:
            rejection = RejectionReason.NON_FORWARD_PROGRESS
        elif abs(float(offset)) > lateral_reach + 1e-9:
            rejection = RejectionReason.TERMINAL_LATERAL_UNREACHABLE
        elif max_curvature > math.tan(float(config.max_steering_angle)) / float(config.wheelbase):
            rejection = RejectionReason.CURVATURE_LIMIT
        elif max_curvature_rate > float(config.max_curvature_rate):
            rejection = RejectionReason.CURVATURE_RATE_LIMIT
        elif np.max(np.abs(steering_rate)) > float(config.max_steering_rate):
            rejection = RejectionReason.STEERING_RATE_LIMIT
        elif float(speed) ** 2 * max_curvature > float(config.max_lateral_accel):
            rejection = RejectionReason.LATERAL_ACCEL_LIMIT
        elif terminal_heading_error > float(config.terminal_heading_limit):
            rejection = RejectionReason.TERMINAL_HEADING_UNREACHABLE

        minimum_clearance = math.inf
        minimum_point = None
        hard_clearance = float(config.min_footprint_clearance)
        if rejection == RejectionReason.NONE:
            if map_field is None:
                rejection = RejectionReason.MAP_BOUNDARY
            else:
                map_clearances = []
                for point in points:
                    samples = _footprint_samples(point.x_map, point.y_map, point.yaw_map, config)
                    values, inside = map_field.sample(samples)
                    if not np.all(inside):
                        rejection = RejectionReason.MAP_BOUNDARY
                        minimum_point = (point.x_map, point.y_map)
                        break
                    local_min = float(np.min(values))
                    map_clearances.append(local_min)
                    if local_min < minimum_clearance:
                        minimum_clearance = local_min
                        minimum_point = (point.x_map, point.y_map)
                if rejection == RejectionReason.NONE and map_clearances:
                    initial = map_clearances[0]
                    recovery_floor = (
                        self.required_clearance
                        if initial >= self.required_clearance
                        else max(hard_clearance, initial - 0.02)
                    )
                    if (
                        initial < hard_clearance
                        or min(map_clearances) < recovery_floor
                        or map_clearances[-1] < self.required_clearance
                    ):
                        rejection = RejectionReason.MAP_CLEARANCE

        closest_obstacle = None
        if rejection == RejectionReason.NONE:
            scan_points = np.asarray(scan_points, dtype=float).reshape((-1, 2))
            scan_clearances = []
            for point in points:
                scan_clearance, obstacle = _scan_clearance(point, scan_points, config)
                scan_clearances.append(scan_clearance)
                if scan_clearance < minimum_clearance:
                    minimum_clearance = scan_clearance
                    minimum_point = (point.x_map, point.y_map)
                    closest_obstacle = obstacle
            if scan_clearances:
                initial = scan_clearances[0]
                recovery_floor = (
                    self.required_clearance
                    if initial >= self.required_clearance
                    else max(hard_clearance, initial - 0.02)
                )
                if (
                    initial < hard_clearance
                    or min(scan_clearances) < recovery_floor
                    or scan_clearances[-1] < self.required_clearance
                ):
                    rejection = RejectionReason.SCAN_COLLISION

        feasible = rejection == RejectionReason.NONE
        if feasible:
            clearance_penalty = 1.0 / max(minimum_clearance - self.required_clearance + 0.05, 0.05)
            curvature_cost = _trapezoid(curvature ** 2, s_local)
            curvature_rate_cost = _trapezoid(curvature_rate ** 2, s_local[1:])
            switch_penalty = 0.0
            if self.commit_manager.current is not None and self.commit_manager.current.candidate_id != candidate_id:
                switch_penalty = 1.0
            cost = (
                float(config.cost_reference_weight) * abs(float(offset))
                + float(config.cost_heading_weight) * terminal_heading_error
                + float(config.cost_curvature_weight) * curvature_cost
                + float(config.cost_curvature_rate_weight) * curvature_rate_cost
                + float(config.cost_clearance_weight) * clearance_penalty
                - float(config.cost_progress_weight) * float(lookahead)
                + float(config.cost_switch_weight) * switch_penalty
            )
        else:
            cost = math.inf
        return LocalTrajectoryCandidate(
            candidate_id=int(candidate_id),
            lookahead_m=float(lookahead),
            lateral_offset_m=float(offset),
            points=tuple(points),
            min_clearance_m=float(minimum_clearance),
            max_curvature=max_curvature,
            max_curvature_rate=max_curvature_rate,
            terminal_heading_error=terminal_heading_error,
            progress_m=float(lookahead),
            cost=float(cost),
            feasible=feasible,
            rejection_reason=rejection.value,
            min_clearance_point=minimum_point,
            closest_obstacle_point=closest_obstacle,
        )

    def generate_candidates(self, projection, pose, speed, current_steering, map_field, scan_points_vehicle):
        candidates = []
        component_cache = {}
        for lookahead_index, lookahead in enumerate(self.config.lookaheads):
            count = max(
                3,
                int(
                    math.ceil(
                        float(lookahead)
                        / max(float(self.config.trajectory_ds), 0.02)
                    )
                ) + 1,
            )
            distance = np.linspace(0.0, float(lookahead), count)
            for offset_index, offset in enumerate(self.config.offsets):
                candidate_id = lookahead_index * 100 + offset_index
                lower, upper = self._safe_corridor_for_path(
                    projection,
                    distance,
                    offset,
                    map_field,
                    component_cache,
                )
                offset_profile = self._smooth_offset_in_corridor(
                    lower,
                    upper,
                    projection.cross_track_error,
                    offset,
                    initial_heading_error=projection.heading_error,
                    sample_spacing=float(distance[1] - distance[0]),
                )
                target = self.target_state(
                    projection,
                    lookahead,
                    float(offset_profile[-1]),
                )
                points = self._generate_raceline_path(
                    projection,
                    pose,
                    target,
                    lookahead,
                    offset_profile,
                )
                candidates.append(
                    self._evaluate(
                        candidate_id,
                        lookahead,
                        target.lateral_offset,
                        points,
                        target,
                        speed,
                        current_steering,
                        map_field,
                        scan_points_vehicle,
                    )
                )
        return candidates

    def _candidate_relative_to_pose(self, candidate, pose):
        if candidate is None or not candidate.points:
            return None
        x, y, yaw = (float(value) for value in pose)
        map_xy = np.asarray(
            [(point.x_map, point.y_map) for point in candidate.points],
            dtype=float,
        )
        nearest = int(np.argmin(np.sum((map_xy - np.asarray([x, y])) ** 2, axis=1)))
        source_points = candidate.points[nearest:]
        if len(source_points) < 2:
            return None
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        relative_points = []
        previous_map = np.asarray([x, y], dtype=float)
        progress = 0.0
        for source in source_points:
            delta_x = float(source.x_map) - x
            delta_y = float(source.y_map) - y
            progress += float(
                np.linalg.norm(np.asarray([source.x_map, source.y_map]) - previous_map)
            )
            previous_map = np.asarray([source.x_map, source.y_map], dtype=float)
            relative_points.append(
                LocalTrajectoryPoint(
                    s_local=progress,
                    x_vehicle=cosine * delta_x + sine * delta_y,
                    y_vehicle=-sine * delta_x + cosine * delta_y,
                    yaw_vehicle=wrap_angle(source.yaw_map - yaw),
                    x_map=source.x_map,
                    y_map=source.y_map,
                    yaw_map=source.yaw_map,
                    curvature=source.curvature,
                    left_clearance=source.left_clearance,
                    right_clearance=source.right_clearance,
                    footprint_clearance=source.footprint_clearance,
                )
            )
        return LocalTrajectoryCandidate(
            candidate_id=candidate.candidate_id,
            lookahead_m=candidate.lookahead_m,
            lateral_offset_m=candidate.lateral_offset_m,
            points=tuple(relative_points),
            min_clearance_m=candidate.min_clearance_m,
            max_curvature=candidate.max_curvature,
            max_curvature_rate=candidate.max_curvature_rate,
            terminal_heading_error=candidate.terminal_heading_error,
            progress_m=progress,
            cost=candidate.cost,
            feasible=candidate.feasible,
            rejection_reason=candidate.rejection_reason,
            min_clearance_point=candidate.min_clearance_point,
            closest_obstacle_point=candidate.closest_obstacle_point,
        )

    def _committed_candidate_valid(self, candidate, pose, map_field, scan_points_vehicle):
        relative = self._candidate_relative_to_pose(candidate, pose)
        if relative is None or map_field is None:
            return relative, False
        scan_points = np.asarray(scan_points_vehicle, dtype=float).reshape((-1, 2))
        current_samples = _footprint_samples(pose[0], pose[1], pose[2], self.config)
        current_values, current_inside = map_field.sample(current_samples)
        if (
            not np.all(current_inside)
            or not np.all(np.isfinite(current_values))
            or float(np.min(current_values)) < float(self.config.min_footprint_clearance)
        ):
            return relative, False
        for point in relative.points:
            samples = _footprint_samples(point.x_map, point.y_map, point.yaw_map, self.config)
            values, inside = map_field.sample(samples)
            if (
                not np.all(inside)
                or not np.all(np.isfinite(values))
                or float(np.min(values)) < self.required_clearance
            ):
                return relative, False
            scan_clearance, _obstacle = _scan_clearance(point, scan_points, self.config)
            if scan_clearance < self.required_clearance:
                return relative, False
        return relative, True

    def plan(
        self,
        pose,
        speed,
        current_steering,
        previous_steering,
        previous_steering_rate,
        dt,
        now_s,
        odom_age_s,
        reference_age_s,
        map_field,
        scan_points_vehicle,
    ):
        if not self.config.enabled:
            return PlanResult(False, True, "DISABLED")
        if float(odom_age_s) > float(self.config.odom_timeout_s):
            return PlanResult(False, True, "ODOM_TIMEOUT")
        if float(reference_age_s) > float(self.config.reference_timeout_s):
            return PlanResult(False, True, "RACELINE_TIMEOUT")
        projection = self.project_pose(*pose)
        if not projection.valid:
            return PlanResult(False, True, projection.failure_reason or "PROJECTION_FAILED", projection=projection)
        candidates = self.generate_candidates(
            projection,
            pose,
            speed,
            current_steering,
            map_field,
            scan_points_vehicle,
        )
        feasible = [candidate for candidate in candidates if candidate.feasible]
        if not feasible:
            return PlanResult(
                False,
                True,
                "NO_FEASIBLE_TRAJECTORY",
                projection=projection,
                candidates=tuple(candidates),
            )
        selected = min(feasible, key=lambda item: (item.cost, item.candidate_id))
        current_relative, current_valid = self._committed_candidate_valid(
            self.commit_manager.current,
            pose,
            map_field,
            scan_points_vehicle,
        )
        current_lateral_error = 0.0
        current_heading_error = 0.0
        remaining_length = math.inf
        if current_relative is not None:
            current_lateral_error = current_relative.points[0].y_vehicle
            current_heading_error = current_relative.points[0].yaw_vehicle
            remaining_length = current_relative.points[-1].s_local
        commit = self.commit_manager.update(
            candidates,
            now_s,
            lateral_error=current_lateral_error,
            heading_error=current_heading_error,
            current_valid=current_valid if self.commit_manager.current is not None else None,
            remaining_length=remaining_length,
        )
        if commit.candidate is None:
            return PlanResult(False, True, "COMMIT_FAILED", projection, tuple(candidates), selected)
        committed_relative = self._candidate_relative_to_pose(commit.candidate, pose)
        if committed_relative is None:
            return PlanResult(False, True, "COMMIT_EXHAUSTED", projection, tuple(candidates), selected)
        tracking = track_candidate(
            committed_relative,
            speed,
            previous_steering,
            previous_steering_rate,
            dt,
            self.config,
        )
        return PlanResult(
            True,
            False,
            "",
            projection=projection,
            candidates=tuple(candidates),
            selected_candidate=selected,
            committed_candidate=committed_relative,
            commit=commit,
            tracking=tracking,
        )
