"""Pure front-corridor stop evidence for the FULLRACING hardware guard."""

from dataclasses import dataclass
import math
from typing import Iterable


def scan_acquisition_end_stamp_ns(
    stamp_sec,
    stamp_nanosec,
    scan_time_s,
    minimum_scan_time_s=0.08,
    maximum_scan_time_s=0.12,
):
    """Return the scan acquisition-end timestamp, or ``None`` if invalid.

    ``sensor_msgs/LaserScan`` timestamps the first ray.  Source freshness must
    therefore use ``header.stamp + scan_time``.  A narrow scan-time interval
    prevents malformed metadata from manufacturing fresh obstacle evidence.
    """

    try:
        seconds = int(stamp_sec)
        nanoseconds = int(stamp_nanosec)
        duration_s = float(scan_time_s)
        minimum_s = float(minimum_scan_time_s)
        maximum_s = float(maximum_scan_time_s)
    except (TypeError, ValueError, OverflowError):
        return None
    if seconds < 0 or not 0 <= nanoseconds < 1_000_000_000:
        return None
    start_ns = seconds * 1_000_000_000 + nanoseconds
    if start_ns <= 0:
        return None
    if not all(
        math.isfinite(value) for value in (duration_s, minimum_s, maximum_s)
    ):
        return None
    if minimum_s <= 0.0 or maximum_s < minimum_s:
        return None
    if not minimum_s <= duration_s <= maximum_s:
        return None
    return start_ns + int(round(duration_s * 1.0e9))


@dataclass(frozen=True)
class FrontStopConfig:
    """Vehicle geometry and LiDAR-forward hysteresis thresholds."""

    vehicle_width_m: float = 0.293
    vehicle_length_m: float = 0.55
    laser_x_offset_m: float = 0.095
    lateral_margin_m: float = 0.05
    stop_forward_distance_m: float = 0.40
    release_forward_distance_m: float = 0.42
    required_forward_half_angle_rad: float = 0.5 * math.pi
    minimum_forward_valid_fraction: float = 1.0
    maximum_angle_increment_rad: float = 0.0045
    minimum_finite_return_count: int = 20

    def __post_init__(self):
        values = (
            self.vehicle_width_m,
            self.vehicle_length_m,
            self.laser_x_offset_m,
            self.lateral_margin_m,
            self.stop_forward_distance_m,
            self.release_forward_distance_m,
            self.required_forward_half_angle_rad,
            self.minimum_forward_valid_fraction,
            self.maximum_angle_increment_rad,
            self.minimum_finite_return_count,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("front-stop geometry and thresholds must be finite")
        if self.vehicle_width_m <= 0.0 or self.vehicle_length_m <= 0.0:
            raise ValueError("vehicle dimensions must be positive")
        if self.lateral_margin_m < 0.0:
            raise ValueError("lateral margin cannot be negative")
        if self.stop_forward_distance_m < 0.0:
            raise ValueError("forward stop distance cannot be negative")
        if self.release_forward_distance_m <= self.stop_forward_distance_m:
            raise ValueError("forward release distance must exceed stop distance")
        if not 0.0 < self.required_forward_half_angle_rad <= 0.5 * math.pi:
            raise ValueError("required forward half-angle must be in (0, pi/2]")
        if not 0.0 < self.minimum_forward_valid_fraction <= 1.0:
            raise ValueError("minimum forward valid fraction must be in (0, 1]")
        if self.maximum_angle_increment_rad <= 0.0:
            raise ValueError("maximum angle increment must be positive")
        if (
            isinstance(self.minimum_finite_return_count, bool)
            or int(self.minimum_finite_return_count)
            != self.minimum_finite_return_count
            or self.minimum_finite_return_count < 1
        ):
            raise ValueError("minimum finite return count must be positive")
        half_length = 0.5 * float(self.vehicle_length_m)
        if not -half_length < float(self.laser_x_offset_m) < half_length:
            raise ValueError("laser x offset must lie inside the vehicle length")
        if self.stop_forward_distance_m <= self.laser_to_front_bumper_m:
            raise ValueError(
                "forward stop distance must extend beyond the front bumper"
            )

    @property
    def protected_half_width_m(self):
        return 0.5 * float(self.vehicle_width_m) + float(self.lateral_margin_m)

    @property
    def laser_to_front_bumper_m(self):
        return 0.5 * float(self.vehicle_length_m) - float(self.laser_x_offset_m)

    @property
    def stop_clearance_m(self):
        """Derived stop threshold measured from the front bumper."""
        return float(self.stop_forward_distance_m) - float(
            self.laser_to_front_bumper_m
        )

    @property
    def release_clearance_m(self):
        """Derived release threshold measured from the front bumper."""
        return float(self.release_forward_distance_m) - float(
            self.laser_to_front_bumper_m
        )


@dataclass(frozen=True)
class FrontStopEvidence:
    evidence_valid: bool
    minimum_bumper_clearance_m: float
    obstacle_point_count: int
    reason: str
    finite_return_count: int = 0


@dataclass(frozen=True)
class FrontStopState:
    evidence_valid: bool
    active: bool
    minimum_bumper_clearance_m: float
    reason: str


def _invalid(reason):
    return FrontStopEvidence(False, math.nan, 0, str(reason))


def evaluate_scan(
    angle_min,
    angle_max,
    angle_increment,
    range_min,
    range_max,
    ranges: Iterable[float],
    config=None,
):
    """Project one current LaserScan into the vehicle-footprint corridor.

    Positive infinity is a valid no-return beam.  NaN and negative infinity
    are unusable.  Missing angular coverage, insufficient valid coverage or a
    sparse scene fails closed.  Reported distances are measured from the front
    bumper, while stop/release inputs are forward projections from the LiDAR.
    """

    cfg = config or FrontStopConfig()
    try:
        lower_angle = float(angle_min)
        declared_upper_angle = float(angle_max)
        increment = float(angle_increment)
        minimum_range = float(range_min)
        maximum_range = float(range_max)
        scan_ranges = tuple(ranges)
    except (TypeError, ValueError, OverflowError):
        return _invalid("scan_metadata_invalid")

    metadata = (
        lower_angle,
        declared_upper_angle,
        increment,
        minimum_range,
        maximum_range,
    )
    if not all(math.isfinite(value) for value in metadata):
        return _invalid("scan_metadata_non_finite")
    if increment <= 0.0 or minimum_range < 0.0:
        return _invalid("scan_metadata_invalid")
    if increment > float(cfg.maximum_angle_increment_rad):
        return _invalid("scan_angular_resolution_too_coarse")
    if maximum_range <= minimum_range or not scan_ranges:
        return _invalid("scan_metadata_invalid")

    upper_angle = lower_angle + float(len(scan_ranges) - 1) * increment
    if abs(declared_upper_angle - upper_angle) > 0.5 * increment + 1.0e-9:
        return _invalid("scan_angle_max_inconsistent")
    required_half_angle = float(cfg.required_forward_half_angle_rad)
    angular_tolerance = 0.5 * increment + 1.0e-9
    if (
        lower_angle > -required_half_angle + angular_tolerance
        or upper_angle < required_half_angle - angular_tolerance
    ):
        return _invalid("forward_sector_not_covered")

    minimum_clearance = math.inf
    obstacle_points = 0
    finite_return_count = 0
    forward_beams = 0
    usable_forward_beams = 0
    half_width = float(cfg.protected_half_width_m)
    laser_to_front = float(cfg.laser_to_front_bumper_m)
    for index, raw_range in enumerate(scan_ranges):
        try:
            distance = float(raw_range)
        except (TypeError, ValueError, OverflowError):
            continue
        angle = lower_angle + float(index) * increment
        in_required_forward_sector = abs(angle) <= required_half_angle
        if in_required_forward_sector:
            forward_beams += 1
        if math.isinf(distance):
            if distance > 0.0 and in_required_forward_sector:
                usable_forward_beams += 1
            continue
        if math.isnan(distance):
            continue
        if distance < minimum_range or distance > maximum_range:
            continue
        finite_return_count += 1
        if in_required_forward_sector:
            usable_forward_beams += 1
        forward = distance * math.cos(angle)
        lateral = distance * math.sin(angle)
        if forward <= 0.0 or abs(lateral) > half_width:
            continue
        obstacle_points += 1
        minimum_clearance = min(minimum_clearance, forward - laser_to_front)

    if forward_beams == 0:
        return _invalid("forward_sector_not_sampled")
    valid_fraction = usable_forward_beams / float(forward_beams)
    if valid_fraction < float(cfg.minimum_forward_valid_fraction):
        return _invalid("scan_ranges_unusable")
    if finite_return_count < int(cfg.minimum_finite_return_count):
        return _invalid("insufficient_finite_returns")

    reason = "front_corridor_clear" if obstacle_points == 0 else "measured"
    return FrontStopEvidence(
        True,
        float(minimum_clearance),
        int(obstacle_points),
        reason,
        int(finite_return_count),
    )


class FrontStopMonitor:
    """Apply stop/release hysteresis to successive current-scan evidence."""

    def __init__(self, config=None):
        self.config = config or FrontStopConfig()
        self.reset()

    @property
    def state(self):
        return self._state

    def reset(self):
        self._state = FrontStopState(
            evidence_valid=False,
            active=True,
            minimum_bumper_clearance_m=math.nan,
            reason="front_stop_evidence_missing",
        )
        return self._state

    def update(self, evidence):
        if not isinstance(evidence, FrontStopEvidence):
            raise TypeError("front-stop monitor requires FrontStopEvidence")
        if not evidence.evidence_valid:
            self._state = FrontStopState(
                evidence_valid=False,
                active=True,
                minimum_bumper_clearance_m=float(
                    evidence.minimum_bumper_clearance_m
                ),
                reason=str(evidence.reason),
            )
            return self._state

        clearance = float(evidence.minimum_bumper_clearance_m)
        if math.isnan(clearance):
            self._state = FrontStopState(
                evidence_valid=False,
                active=True,
                minimum_bumper_clearance_m=clearance,
                reason="front_stop_clearance_invalid",
            )
            return self._state

        if clearance <= float(self.config.stop_clearance_m):
            active = True
            reason = "front_obstacle_stop"
        elif clearance >= float(self.config.release_clearance_m):
            active = False
            reason = "front_stop_clear"
        else:
            active = bool(self._state.active)
            reason = (
                "front_stop_hysteresis_hold"
                if active
                else "front_clear_hysteresis_hold"
            )

        self._state = FrontStopState(
            evidence_valid=True,
            active=active,
            minimum_bumper_clearance_m=clearance,
            reason=reason,
        )
        return self._state
