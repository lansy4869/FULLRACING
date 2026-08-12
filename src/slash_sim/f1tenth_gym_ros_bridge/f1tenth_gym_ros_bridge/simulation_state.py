"""Deterministic, ROS-free state helpers for the F1TENTH gym bridge."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real
from typing import Optional

import numpy as np
from vda_rhp_core.vehicle_contract import (
    VehicleContract,
    load_vehicle_contract,
    make_vehicle_contract,
    validate_vehicle_contract,
)


__all__ = (
    "BenchmarkRunGate",
    "EpisodeEndWarningLatch",
    "drive_command_is_finite",
    "ScanContract",
    "ScanView",
    "VehicleContract",
    "load_vehicle_contract",
    "make_vehicle_contract",
    "resolve_bridge_vehicle_contract",
    "create_f110_environment",
    "full_scan_view",
    "racing_scan_view",
    "scan_contract_from_environment",
)


class BenchmarkRunGate:
    """Hold paper-benchmark physics at the reset pose until an armed command."""

    def __init__(self, hold_until_command):
        if not isinstance(hold_until_command, bool):
            raise TypeError("hold_until_command must be bool")
        self.started = not hold_until_command

    def start(self):
        """Start once and report whether this call opened the run."""

        if self.started:
            return False
        self.started = True
        return True

    def wall_elapsed_s(self, now_s, start_s):
        """Return zero while held, then a finite non-negative elapsed time."""

        now = float(now_s)
        start = float(start_s)
        if not math.isfinite(now) or not math.isfinite(start):
            raise ValueError("wall clock inputs must be finite")
        if not self.started:
            return 0.0
        return max(0.0, now - start)


class EpisodeEndWarningLatch:
    """Report one warning for each continuous episode-ended interval."""

    def __init__(self):
        self._reported = False

    def should_report(self, episode_ended):
        ended = bool(episode_ended)
        if not ended:
            self._reported = False
            return False
        if self._reported:
            return False
        self._reported = True
        return True

    def reset(self):
        """Re-arm the latch after an explicit simulator reset."""

        self._reported = False


def drive_command_is_finite(drive):
    """Validate every Ackermann command field used by the evidence contract."""

    try:
        values = tuple(
            getattr(drive, name)
            for name in (
                "steering_angle",
                "steering_angle_velocity",
                "speed",
                "acceleration",
                "jerk",
            )
        )
    except AttributeError:
        return False
    return all(
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for value in values
    )


def resolve_bridge_vehicle_contract(
    *,
    benchmark_mode,
    vehicle_contract_path,
    vehicle_contract_sha256,
    legacy_geometry
):
    """Resolve bridge authority and treat legacy ROS parameters as an audit."""

    if not isinstance(benchmark_mode, bool):
        raise TypeError("benchmark_mode must be bool")
    path_present = bool(vehicle_contract_path)
    digest_present = bool(vehicle_contract_sha256)
    if path_present != digest_present:
        missing = (
            "vehicle_contract_sha256"
            if path_present
            else "vehicle_contract_path"
        )
        raise ValueError(
            "{} is required with the vehicle binding".format(missing)
        )
    if benchmark_mode and not path_present:
        raise ValueError(
            "vehicle_contract_path and vehicle_contract_sha256 are required "
            "in benchmark_mode"
        )

    if path_present:
        contract = load_vehicle_contract(
            vehicle_contract_path,
            expected_sha256=vehicle_contract_sha256,
        )
    else:
        if not isinstance(legacy_geometry, Mapping):
            raise ValueError("legacy vehicle parameters must be a mapping")
        required = {
            "length_m",
            "width_m",
            "wheelbase_m",
            "lf_m",
            "lr_m",
            "laser_x_offset_m",
        }
        if set(legacy_geometry) != required:
            raise ValueError("legacy vehicle parameter keys are incomplete")
        contract = make_vehicle_contract(
            length_m=legacy_geometry["length_m"],
            width_m=legacy_geometry["width_m"],
            wheelbase_m=legacy_geometry["wheelbase_m"],
            lf_m=legacy_geometry["lf_m"],
            lr_m=legacy_geometry["lr_m"],
            lidar_dist_m=legacy_geometry["laser_x_offset_m"],
        )

    _validate_resolved_parameters(
        legacy_geometry,
        contract.planner_geometry,
        "legacy vehicle parameters",
    )
    return contract


@dataclass(frozen=True)
class ScanContract:
    """Immutable LiDAR geometry read from the active simulator instance."""

    beam_count: int
    fov_rad: float
    angle_increment_rad: float
    max_range_m: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.beam_count, bool)
            or not isinstance(self.beam_count, int)
            or self.beam_count < 2
        ):
            raise ValueError("beam_count must be an integer of at least two")
        for name in ("fov_rad", "angle_increment_rad", "max_range_m"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError("{} must be finite and positive".format(name))
        expected_increment = float(self.fov_rad) / (self.beam_count - 1)
        if not math.isclose(
            float(self.angle_increment_rad),
            expected_increment,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ):
            raise ValueError("angle_increment_rad disagrees with fov and beam_count")

    @property
    def angle_min_rad(self) -> float:
        return -0.5 * float(self.fov_rad)

    @property
    def angle_max_rad(self) -> float:
        return self.angle_min_rad + (
            (self.beam_count - 1) * float(self.angle_increment_rad)
        )

    def validate_racing_window(self, half_angle_rad, racing_beams) -> None:
        if (
            isinstance(half_angle_rad, bool)
            or not isinstance(half_angle_rad, (int, float))
            or not math.isfinite(float(half_angle_rad))
            or float(half_angle_rad) <= 0.0
            or float(half_angle_rad) > 0.5 * float(self.fov_rad)
        ):
            raise ValueError("half_angle_rad must be inside the simulator FOV")
        if (
            isinstance(racing_beams, bool)
            or not isinstance(racing_beams, int)
            or racing_beams < 2
        ):
            raise ValueError("racing_beams must be an integer of at least two")


@dataclass(frozen=True)
class ScanView:
    """Immutable ranges and ROS LaserScan geometry for one output view."""

    ranges: tuple
    angle_min_rad: float
    angle_increment_rad: float
    angle_max_rad: float
    max_range_m: float


def _resolved_environment_parts(environment):
    try:
        unwrapped = environment.unwrapped
        simulator = unwrapped.sim
        agents = tuple(simulator.agents)
    except (AttributeError, TypeError) as exc:
        raise ValueError("resolved F110 environment is unavailable") from exc
    if not agents:
        raise ValueError("resolved F110 environment has no agents")
    return unwrapped, simulator, agents


def _validate_resolved_parameters(parameters, expected, surface):
    if not isinstance(parameters, Mapping):
        raise ValueError("{} must be a parameter mapping".format(surface))
    if set(parameters) != set(expected):
        raise ValueError("{} keys disagree with vehicle contract".format(surface))
    for name, expected_value in expected.items():
        value = parameters[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or not math.isclose(
                float(value),
                float(expected_value),
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        ):
            raise ValueError(
                "{} field {} disagrees with vehicle contract".format(
                    surface,
                    name,
                )
            )


def _validate_resolved_lidar(value, expected, surface):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not math.isclose(
            float(value),
            float(expected),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        raise ValueError("{} disagrees with vehicle contract".format(surface))


def _validate_resolved_vehicle_contract(environment, vehicle_contract):
    unwrapped, simulator, agents = _resolved_environment_parts(environment)
    expected_parameters = vehicle_contract.gym_params()
    try:
        environment_parameters = unwrapped.params
    except AttributeError as exc:
        raise ValueError("environment params are unavailable") from exc
    try:
        simulator_parameters = simulator.params
    except AttributeError as exc:
        raise ValueError("simulator params are unavailable") from exc
    _validate_resolved_parameters(
        environment_parameters,
        expected_parameters,
        "environment params",
    )
    _validate_resolved_parameters(
        simulator_parameters,
        expected_parameters,
        "simulator params",
    )

    try:
        environment_lidar = unwrapped.lidar_dist
    except AttributeError as exc:
        raise ValueError("environment lidar_dist is unavailable") from exc
    _validate_resolved_lidar(
        environment_lidar,
        vehicle_contract.lidar_dist_m,
        "environment lidar_dist",
    )

    for index, agent in enumerate(agents):
        try:
            agent_parameters = agent.params
        except AttributeError as exc:
            raise ValueError(
                "agent {} params are unavailable".format(index)
            ) from exc
        _validate_resolved_parameters(
            agent_parameters,
            expected_parameters,
            "agent {} params".format(index),
        )
        try:
            agent_lidar = agent.lidar_dist
        except AttributeError as exc:
            raise ValueError(
                "agent {} lidar_dist is unavailable".format(index)
            ) from exc
        _validate_resolved_lidar(
            agent_lidar,
            vehicle_contract.lidar_dist_m,
            "agent {} lidar_dist".format(index),
        )
    return unwrapped, simulator, agents


def _canonical_body_ray_distances(scan_contract, vehicle_contract):
    half_length = 0.5 * float(vehicle_contract.length_m)
    forward_extent = half_length - float(vehicle_contract.lidar_dist_m)
    rear_extent = half_length + float(vehicle_contract.lidar_dist_m)
    side_extent = 0.5 * float(vehicle_contract.width_m)
    if min(forward_extent, rear_extent, side_extent) <= 0.0:
        raise ValueError("LiDAR origin must be inside the vehicle rectangle")

    angles = scan_contract.angle_min_rad + np.arange(
        scan_contract.beam_count,
        dtype=np.float64,
    ) * float(scan_contract.angle_increment_rad)
    directions_x = np.cos(angles)
    directions_y = np.sin(angles)
    axial_extents = np.where(
        directions_x >= 0.0,
        forward_extent,
        rear_extent,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        axial_intersections = axial_extents / np.abs(directions_x)
        side_intersections = side_extent / np.abs(directions_y)
    distances = np.minimum(axial_intersections, side_intersections)
    if (
        distances.shape != (scan_contract.beam_count,)
        or not np.all(np.isfinite(distances))
        or not np.all(distances > 0.0)
    ):
        raise ValueError("canonical wall-TTC ray distances are invalid")
    return angles, distances


def _install_canonical_wall_ttc(environment, vehicle_contract):
    _, _, agents = _resolved_environment_parts(environment)
    scan_contract = scan_contract_from_environment(environment)
    expected_angles, expected_distances = _canonical_body_ray_distances(
        scan_contract,
        vehicle_contract,
    )
    installed = []
    for index, agent in enumerate(agents):
        if agent.num_beams != scan_contract.beam_count or not math.isclose(
            float(agent.fov),
            float(scan_contract.fov_rad),
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "agent {} scan geometry disagrees with wall-TTC".format(index)
            )
        try:
            scan_angles = np.asarray(agent.scan_angles, dtype=np.float64)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "agent {} scan_angles are unavailable".format(index)
            ) from exc
        if scan_angles.shape != expected_angles.shape or not np.allclose(
            scan_angles,
            expected_angles,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError(
                "agent {} scan_angles disagree with scan contract".format(index)
            )

        distances = expected_distances.copy()
        distances.setflags(write=False)
        agent.side_distances = distances
        installed_distances = np.asarray(agent.side_distances)
        if (
            installed_distances.flags.writeable
            or installed_distances.shape != expected_distances.shape
            or not np.allclose(
                installed_distances,
                expected_distances,
                rtol=0.0,
                atol=1.0e-12,
            )
            or any(
                np.shares_memory(installed_distances, other)
                for other in installed
            )
        ):
            raise ValueError(
                "agent {} wall-TTC distances failed verification".format(index)
            )
        installed.append(installed_distances)


def scan_contract_from_environment(environment):
    """Read and cross-check the ego RaceCar and ScanSimulator2D contract."""

    try:
        unwrapped = environment.unwrapped
        simulator = unwrapped.sim
        environment_ego_index = unwrapped.ego_idx
        simulator_ego_index = simulator.ego_idx
        agents = simulator.agents
    except (AttributeError, TypeError) as exc:
        raise ValueError("environment scan contract is unavailable") from exc

    if (
        isinstance(environment_ego_index, bool)
        or not isinstance(environment_ego_index, int)
        or environment_ego_index != simulator_ego_index
    ):
        raise ValueError("environment and simulator ego indices disagree")
    if not 0 <= environment_ego_index < len(agents):
        raise ValueError("ego index is outside simulator agents")

    agent = agents[environment_ego_index]
    try:
        scanner = agent.scan_simulator
        contract = ScanContract(
            beam_count=scanner.num_beams,
            fov_rad=scanner.fov,
            angle_increment_rad=scanner.angle_increment,
            max_range_m=scanner.max_range,
        )
    except AttributeError as exc:
        raise ValueError("ego scan simulator contract is unavailable") from exc

    if agent.num_beams != contract.beam_count:
        raise ValueError("agent beam_count disagrees with scan simulator")
    if not math.isclose(
        float(agent.fov),
        float(contract.fov_rad),
        rel_tol=1.0e-9,
        abs_tol=1.0e-12,
    ):
        raise ValueError("agent fov disagrees with scan simulator")
    return contract


def full_scan_view(contract, ranges):
    """Bind one range vector to its validated simulator scan geometry."""

    if not isinstance(contract, ScanContract):
        raise TypeError("contract must be a ScanContract")
    values = np.asarray(ranges, dtype=np.float64)
    if values.ndim != 1 or values.size != contract.beam_count:
        raise ValueError("range count must equal scan contract beam_count")
    if not np.all(np.isfinite(values)):
        raise ValueError("simulator scan ranges must be finite")
    # F110 adds Gaussian noise after ray tracing has saturated at max_range.
    # Keep the published LaserScan internally consistent with its immutable
    # sensor contract instead of leaking finite values outside [min, max].
    values = np.clip(values, 0.0, float(contract.max_range_m))
    return ScanView(
        ranges=tuple(float(value) for value in values),
        angle_min_rad=contract.angle_min_rad,
        angle_increment_rad=float(contract.angle_increment_rad),
        angle_max_rad=contract.angle_max_rad,
        max_range_m=float(contract.max_range_m),
    )


def racing_scan_view(
    contract, ranges, *, half_angle_rad, racing_beams
):
    """Resample a centered racing view without exceeding the true FOV."""

    full_view = full_scan_view(contract, ranges)
    contract.validate_racing_window(half_angle_rad, racing_beams)
    full_angles = contract.angle_min_rad + np.arange(
        contract.beam_count, dtype=np.float64
    ) * float(contract.angle_increment_rad)
    target_angles = np.linspace(
        -float(half_angle_rad),
        float(half_angle_rad),
        racing_beams,
    )
    racing_ranges = np.interp(
        target_angles,
        full_angles,
        np.asarray(full_view.ranges, dtype=np.float64),
    )
    angle_increment = (2.0 * float(half_angle_rad)) / (racing_beams - 1)
    return ScanView(
        ranges=tuple(float(value) for value in racing_ranges),
        angle_min_rad=-float(half_angle_rad),
        angle_increment_rad=angle_increment,
        angle_max_rad=float(half_angle_rad),
        max_range_m=float(contract.max_range_m),
    )


def create_f110_environment(
    make_environment,
    *,
    map_base,
    map_ext,
    num_agents,
    timestep,
    vehicle_contract,
    scan_seed=12345,
):
    """Create ``f110-v0`` with explicit geometry, LiDAR placement and RNG.

    ``f110_gym`` otherwise silently falls back to scan seed ``12345``.  Keep
    that value as the compatibility default, but pass it explicitly so formal
    benchmark manifests can bind a real, reproducible scan-noise treatment.
    """

    vehicle_contract = validate_vehicle_contract(vehicle_contract)
    if (
        isinstance(scan_seed, bool)
        or not isinstance(scan_seed, (int, np.integer))
        or int(scan_seed) < 0
        or int(scan_seed) > 0xFFFFFFFF
    ):
        raise ValueError("scan_seed must be an integer in 0..4294967295")
    environment = make_environment(
        "f110-v0",
        map=map_base,
        map_ext=map_ext,
        num_agents=num_agents,
        timestep=timestep,
        params=vehicle_contract.gym_params(),
        lidar_dist=float(vehicle_contract.lidar_dist_m),
        seed=int(scan_seed),
    )
    _validate_resolved_vehicle_contract(environment, vehicle_contract)
    _install_canonical_wall_ttc(environment, vehicle_contract)
    return environment


@dataclass(frozen=True)
class DriveCommand:
    """A simulator command expressed in the bridge's native units."""

    steering_rad: float
    speed_mps: float


class CommandWatchdog:
    """Return a fail-safe zero command when bridge receipt data is stale."""

    def __init__(self, timeout_s: float):
        timeout_s = float(timeout_s)
        if not math.isfinite(timeout_s) or timeout_s < 0.0:
            raise ValueError("timeout_s must be finite and non-negative")
        self.timeout_s = timeout_s
        self._command = DriveCommand(0.0, 0.0)
        self._stamp_s: Optional[float] = None

    def update(self, steering_rad: float, speed_mps: float, stamp_s: float) -> None:
        values = (float(steering_rad), float(speed_mps), float(stamp_s))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("command values and stamp_s must be finite")
        self._command = DriveCommand(values[0], values[1])
        self._stamp_s = values[2]

    def command_at(self, now_s: float) -> DriveCommand:
        now_s = float(now_s)
        if not math.isfinite(now_s) or self._stamp_s is None:
            return DriveCommand(0.0, 0.0)
        age_s = now_s - self._stamp_s
        if age_s < 0.0 or age_s > self.timeout_s:
            return DriveCommand(0.0, 0.0)
        return self._command


@dataclass(frozen=True)
class RelativeOdomPose:
    """Pose after applying the inverse reset-origin transform."""

    x_m: float
    y_m: float
    yaw_rad: float


@dataclass(frozen=True)
class RelativeOdomOrigin:
    """The absolute simulator pose used as the benchmark odometry origin."""

    x_m: float
    y_m: float
    yaw_rad: float

    def to_relative(self, x_m: float, y_m: float, yaw_rad: float) -> RelativeOdomPose:
        dx_m = float(x_m) - float(self.x_m)
        dy_m = float(y_m) - float(self.y_m)
        cosine = math.cos(float(self.yaw_rad))
        sine = math.sin(float(self.yaw_rad))
        relative_x_m = cosine * dx_m + sine * dy_m
        relative_y_m = -sine * dx_m + cosine * dy_m
        relative_yaw_rad = _wrap_angle(float(yaw_rad) - float(self.yaw_rad))
        return RelativeOdomPose(relative_x_m, relative_y_m, relative_yaw_rad)


class ExperimentAccumulator:
    """Accumulate directed track progress and run-level safety events."""

    def __init__(
        self,
        centerline: np.ndarray,
        minimum_lap_fraction: float = 0.90,
        maximum_step_fraction: float = 0.30,
    ):
        points = np.asarray(centerline, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
            raise ValueError("centerline must contain at least two x,y points")
        points = points[:, :2]
        if not np.all(np.isfinite(points)):
            raise ValueError("centerline coordinates must be finite")

        starts = points
        vectors = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(vectors, axis=1)
        valid = lengths > np.finfo(np.float64).eps
        if not np.any(valid):
            raise ValueError("centerline must have non-zero length")

        self._segment_starts = starts[valid]
        self._segment_vectors = vectors[valid]
        self._segment_lengths = lengths[valid]
        self._segment_length_squared = self._segment_lengths ** 2
        self._segment_start_s = np.concatenate(
            (np.array([0.0]), np.cumsum(self._segment_lengths[:-1]))
        )
        self.track_length_m = float(np.sum(self._segment_lengths))

        self.minimum_lap_fraction = float(minimum_lap_fraction)
        self.maximum_step_fraction = float(maximum_step_fraction)
        if not 0.0 < self.minimum_lap_fraction <= 1.0:
            raise ValueError("minimum_lap_fraction must be in (0, 1]")
        if not 0.0 < self.maximum_step_fraction <= 0.5:
            raise ValueError("maximum_step_fraction must be in (0, 0.5]")

        self.collision = False
        self.collision_count = 0
        self.reset_count = 0
        self.progress_m = 0.0
        self.lap_count = 0
        self.rejected_progress_jump_count = 0
        self.current_lap_time_s = 0.0
        self.last_lap_time_s = 0.0

        self._collision_active = False
        self._seam_s_m = 0.0
        self._previous_phase_m = 0.0
        self._signed_run_progress_m = 0.0
        self._lap_directed_progress_m = 0.0
        self._lap_start_s: Optional[float] = None

    def initialize(self, x_m: float, y_m: float, now_s: float) -> None:
        """Set the initial reset pose as the progress and lap-time baseline."""

        self._seam_s_m = self._project(float(x_m), float(y_m))
        self._previous_phase_m = 0.0
        self._signed_run_progress_m = 0.0
        self.progress_m = 0.0
        self._lap_directed_progress_m = 0.0
        self._lap_start_s = float(now_s)
        self.current_lap_time_s = 0.0

    def update(
        self,
        x_m: float,
        y_m: float,
        collision: bool,
        reset_happened: bool,
        now_s: float,
    ) -> None:
        """Record one observed simulator state."""

        now_s = float(now_s)
        projected_s_m = self._project(float(x_m), float(y_m))

        collision = bool(collision)
        if collision and not self._collision_active:
            self.collision_count += 1
            self.collision = True
        self._collision_active = collision

        if reset_happened:
            self.reset_count += 1
            self._seam_s_m = projected_s_m
            self._previous_phase_m = 0.0
            self._lap_directed_progress_m = 0.0
            self._lap_start_s = now_s
            self.current_lap_time_s = 0.0
            return

        if self._lap_start_s is None:
            self._lap_start_s = now_s

        phase_m = (projected_s_m - self._seam_s_m) % self.track_length_m
        raw_delta_m = phase_m - self._previous_phase_m
        crossed_forward_seam = raw_delta_m < -0.5 * self.track_length_m
        crossed_reverse_seam = raw_delta_m > 0.5 * self.track_length_m
        if crossed_forward_seam:
            directed_delta_m = raw_delta_m + self.track_length_m
        elif crossed_reverse_seam:
            directed_delta_m = raw_delta_m - self.track_length_m
        else:
            directed_delta_m = raw_delta_m

        maximum_step_m = self.maximum_step_fraction * self.track_length_m
        if crossed_reverse_seam or abs(directed_delta_m) > maximum_step_m:
            self.rejected_progress_jump_count += 1
            if crossed_reverse_seam and abs(directed_delta_m) <= maximum_step_m:
                self._signed_run_progress_m += directed_delta_m
                self.progress_m = max(0.0, self._signed_run_progress_m)
            self._previous_phase_m = phase_m
            self._lap_directed_progress_m = 0.0
            self._lap_start_s = now_s
            self.current_lap_time_s = 0.0
            return

        self._previous_phase_m = phase_m
        self._signed_run_progress_m += directed_delta_m
        self.progress_m = max(0.0, self._signed_run_progress_m)
        self._lap_directed_progress_m = max(
            0.0,
            self._lap_directed_progress_m + directed_delta_m,
        )

        minimum_lap_m = self.minimum_lap_fraction * self.track_length_m
        if crossed_forward_seam:
            if self._lap_directed_progress_m >= minimum_lap_m:
                self.lap_count += 1
                self.last_lap_time_s = max(0.0, now_s - self._lap_start_s)
            self._lap_start_s = now_s
            self._lap_directed_progress_m = phase_m

        self._update_lap_time(now_s)

    def _project(self, x_m: float, y_m: float) -> float:
        point = np.array([x_m, y_m], dtype=np.float64)
        offsets = point - self._segment_starts
        fractions = np.sum(offsets * self._segment_vectors, axis=1) / self._segment_length_squared
        fractions = np.clip(fractions, 0.0, 1.0)
        projections = self._segment_starts + fractions[:, None] * self._segment_vectors
        distances_squared = np.sum((point - projections) ** 2, axis=1)
        segment_index = int(np.argmin(distances_squared))
        return float(
            self._segment_start_s[segment_index]
            + fractions[segment_index] * self._segment_lengths[segment_index]
        )

    def _update_lap_time(self, now_s: float) -> None:
        if self._lap_start_s is None:
            self.current_lap_time_s = 0.0
        else:
            self.current_lap_time_s = max(0.0, now_s - self._lap_start_s)


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))
