"""Alternative-steering recovery for the mapless high-speed controller.

The adaptive speed scheduler certifies the currently selected steering arc.
If that single arc is invalid, repeatedly commanding zero speed leaves the
vehicle and scan unchanged and can form an absorbing deadlock.  This module
searches the already available constant-curvature reachability set, rate
limits the selected steering command, and authorizes only a bounded recovery
speed.  It is ROS independent so the handoff policy can be tested directly.
"""

from dataclasses import dataclass
import math

import numpy as np

from .reachability_core import ReachabilityConfig, select_reachable_gap


@dataclass(frozen=True)
class HybridRecoveryConfig:
    enabled: bool = False
    maximum_speed_mps: float = 1.20
    minimum_predicted_clearance_m: float = 0.05
    maximum_steering_rate_radps: float = 1.40
    steering_ready_tolerance_rad: float = 0.03
    primary_fallback_enabled: bool = True
    primary_fallback_maximum_speed_mps: float = 1.20
    primary_fallback_minimum_clearance_m: float = 0.05
    primary_fallback_minimum_front_clearance_m: float = 0.45
    alternative_clearance_improvement_m: float = 0.05
    scan_stride: int = 1

    def __post_init__(self):
        finite_nonnegative = (
            self.maximum_speed_mps,
            self.minimum_predicted_clearance_m,
            self.maximum_steering_rate_radps,
            self.steering_ready_tolerance_rad,
            self.primary_fallback_maximum_speed_mps,
            self.primary_fallback_minimum_clearance_m,
            self.primary_fallback_minimum_front_clearance_m,
            self.alternative_clearance_improvement_m,
        )
        if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in finite_nonnegative):
            raise ValueError("hybrid recovery limits must be finite and non-negative")
        if self.enabled and (
            self.maximum_speed_mps <= 0.0
            or self.maximum_steering_rate_radps <= 0.0
        ):
            raise ValueError("enabled hybrid recovery requires positive speed and steering rate")
        if self.enabled and self.primary_fallback_enabled:
            if self.primary_fallback_maximum_speed_mps <= 0.0:
                raise ValueError(
                    "enabled primary fallback requires a positive speed"
                )
        if (
            isinstance(self.scan_stride, bool)
            or int(self.scan_stride) != self.scan_stride
            or int(self.scan_stride) < 1
        ):
            raise ValueError("hybrid recovery scan_stride must be a positive integer")


@dataclass(frozen=True)
class HybridRecoveryDecision:
    active: bool
    steering_rad: float
    speed_mps: float
    free_distance_m: float
    minimum_clearance_m: float
    score: float
    reason: str


def select_hybrid_recovery(
    ranges,
    angle_min_rad,
    angle_increment_rad,
    current_speed_mps,
    previous_steering_rad,
    dt_s,
    reachability_config,
    recovery_config,
    primary_steering_rad=None,
    primary_speed_mps=0.0,
    primary_minimum_clearance_m=-math.inf,
    primary_front_clearance_m=0.0,
):
    """Choose a bounded viable arc after nominal certification fails.

    The frozen Battle command remains a candidate.  An alternative arc can
    replace it only when it clears an independent floor and improves the
    predicted clearance by a configured margin.  This prevents a numerically
    valid but wall-hugging recovery primitive from degrading a proven primary
    controller.
    """

    if not isinstance(reachability_config, ReachabilityConfig):
        raise TypeError("reachability_config must be ReachabilityConfig")
    if not isinstance(recovery_config, HybridRecoveryConfig):
        raise TypeError("recovery_config must be HybridRecoveryConfig")
    values = (
        angle_min_rad,
        angle_increment_rad,
        current_speed_mps,
        previous_steering_rad,
        dt_s,
    )
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("hybrid recovery inputs must be finite")
    if float(dt_s) <= 0.0:
        raise ValueError("hybrid recovery dt must be positive")

    if not recovery_config.enabled:
        return HybridRecoveryDecision(
            False,
            float(previous_steering_rad),
            0.0,
            0.0,
            0.0,
            -math.inf,
            "disabled",
        )

    primary_available = bool(
        recovery_config.primary_fallback_enabled
        and primary_steering_rad is not None
        and math.isfinite(float(primary_steering_rad))
        and math.isfinite(float(primary_speed_mps))
        and math.isfinite(float(primary_minimum_clearance_m))
        and math.isfinite(float(primary_front_clearance_m))
        and float(primary_speed_mps) > 0.0
        and float(primary_minimum_clearance_m)
        >= recovery_config.primary_fallback_minimum_clearance_m
        and float(primary_front_clearance_m)
        >= recovery_config.primary_fallback_minimum_front_clearance_m
    )

    scan = np.asarray(list(ranges), dtype=float)
    scan_stride = int(recovery_config.scan_stride)
    recovery_scan = scan[::scan_stride]
    result = select_reachable_gap(
        ranges=recovery_scan,
        angle_min=float(angle_min_rad),
        angle_increment=float(angle_increment_rad) * scan_stride,
        current_speed=max(float(current_speed_mps), 0.0),
        last_steer=float(previous_steering_rad),
        config=reachability_config,
    )
    alternative_available = bool(
        result.valid
        and result.min_clearance
        >= recovery_config.minimum_predicted_clearance_m
        and (
            not primary_available
            or result.min_clearance
            >= float(primary_minimum_clearance_m)
            + recovery_config.alternative_clearance_improvement_m
        )
    )

    if alternative_available:
        primary_selected = False
        desired_steering = float(result.steer)
        desired_speed = min(
            float(result.speed), recovery_config.maximum_speed_mps
        )
        free_distance = float(result.free_distance)
        minimum_clearance = float(result.min_clearance)
        score = float(result.score)
        ready_reason = "recovery_arc"
        presteer_reason = "recovery_presteer"
    elif primary_available:
        primary_selected = True
        desired_steering = float(primary_steering_rad)
        desired_speed = min(
            max(float(primary_speed_mps), 0.0),
            recovery_config.primary_fallback_maximum_speed_mps,
        )
        free_distance = float(primary_front_clearance_m)
        minimum_clearance = float(primary_minimum_clearance_m)
        score = float(result.score)
        ready_reason = "primary_fallback"
        presteer_reason = "primary_fallback_presteer"
    else:
        if not result.valid:
            reason = "no_reachable_arc:" + str(result.reason)
        elif result.min_clearance < recovery_config.minimum_predicted_clearance_m:
            reason = "recovery_clearance_below_minimum"
        else:
            reason = "alternative_clearance_gain_too_small"
        return HybridRecoveryDecision(
            False,
            float(previous_steering_rad),
            0.0,
            float(result.free_distance),
            float(result.min_clearance),
            float(result.score),
            reason,
        )

    if primary_selected:
        # The primary steering is the already-selected frozen Battle command.
        # Re-rate-limiting it only on invalid frames distorts the proven path;
        # steering slew is reserved for a genuine source/arc switch.
        steering = desired_steering
        steering_ready = True
    else:
        maximum_step = (
            recovery_config.maximum_steering_rate_radps * float(dt_s)
        )
        steering = float(
            np.clip(
                desired_steering,
                float(previous_steering_rad) - maximum_step,
                float(previous_steering_rad) + maximum_step,
            )
        )
        steering_error = abs(desired_steering - steering)
        steering_ready = (
            steering_error <= recovery_config.steering_ready_tolerance_rad
        )
    speed = (
        desired_speed
        if steering_ready
        else 0.0
    )
    return HybridRecoveryDecision(
        True,
        steering,
        max(speed, 0.0),
        free_distance,
        minimum_clearance,
        score,
        ready_reason if steering_ready else presteer_reason,
    )


__all__ = (
    "HybridRecoveryConfig",
    "HybridRecoveryDecision",
    "select_hybrid_recovery",
)
