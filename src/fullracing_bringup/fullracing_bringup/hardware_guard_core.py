"""Pure decision logic for the FULLRACING fail-closed hardware guard."""

from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class GuardConfig:
    candidate_timeout_s: float = 0.30
    scan_timeout_s: float = 0.25
    odom_timeout_s: float = 0.20
    joy_timeout_s: float = 0.20
    max_speed_mps: float = 1.20
    max_steering_rad: float = 0.22


@dataclass(frozen=True)
class Candidate:
    speed_mps: float
    steering_rad: float


@dataclass(frozen=True)
class GuardInputs:
    now_s: float
    candidate: Optional[Candidate]
    candidate_received_s: Optional[float]
    scan_received_s: Optional[float]
    odom_received_s: Optional[float]
    joy_received_s: Optional[float]
    deadman_pressed: bool


@dataclass(frozen=True)
class GuardDecision:
    allow: bool
    speed_mps: float
    steering_rad: float
    reason: str


@dataclass(frozen=True)
class SteeringOutputConfig:
    """Hardware-only interpolation limits applied after guard authorization."""

    max_rate_radps: float = 1.20
    max_dt_s: float = 0.025
    max_steering_rad: float = 0.22

    def __post_init__(self):
        values = (
            float(self.max_rate_radps),
            float(self.max_dt_s),
            float(self.max_steering_rad),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("steering output limits must be finite")
        if self.max_rate_radps <= 0.0:
            raise ValueError("steering output rate must be positive")
        if self.max_dt_s <= 0.0:
            raise ValueError("steering output dt limit must be positive")
        if self.max_steering_rad <= 0.0:
            raise ValueError("steering output bound must be positive")


class SteeringOutputLimiter:
    """Interpolate authorized steering without extending evidence lifetime."""

    def __init__(self, config=None):
        self.config = config or SteeringOutputConfig()
        self._steering_rad = 0.0
        self._last_time_s = None

    @property
    def steering_rad(self):
        return float(self._steering_rad)

    def reset(self, now_s=None):
        if now_s is not None and not math.isfinite(float(now_s)):
            raise ValueError("steering output reset time must be finite")
        self._steering_rad = 0.0
        self._last_time_s = None if now_s is None else float(now_s)

    def apply(self, decision, now_s):
        """Return one fail-closed, rate-limited hardware output decision."""
        now = float(now_s)
        if not decision.allow:
            # A guard trip must publish exact zero on this same tick.
            self.reset(now if math.isfinite(now) else None)
            return decision
        if not math.isfinite(now):
            self.reset()
            return _stop("steering_shaper_time_non_finite")

        target = float(decision.steering_rad)
        if not math.isfinite(target):
            self.reset(now)
            return _stop("steering_shaper_target_non_finite")
        limit = float(self.config.max_steering_rad)
        target = min(max(target, -limit), limit)

        if self._last_time_s is None:
            self._last_time_s = now
            shaped = self._steering_rad
        else:
            dt_s = now - self._last_time_s
            if not math.isfinite(dt_s) or dt_s < 0.0:
                self.reset(now)
                return _stop("steering_shaper_time_moved_backwards")
            self._last_time_s = now
            bounded_dt_s = min(dt_s, float(self.config.max_dt_s))
            maximum_step = float(self.config.max_rate_radps) * bounded_dt_s
            error = target - self._steering_rad
            step = min(max(error, -maximum_step), maximum_step)
            shaped = self._steering_rad + step
            shaped = min(max(shaped, -limit), limit)
            self._steering_rad = shaped

        return GuardDecision(
            allow=True,
            speed_mps=float(decision.speed_mps),
            steering_rad=float(shaped),
            reason=str(decision.reason),
        )


def _stop(reason):
    return GuardDecision(False, 0.0, 0.0, reason)


def _fresh(now_s, received_s, timeout_s):
    if received_s is None:
        return False
    age_s = now_s - received_s
    return -0.01 <= age_s <= timeout_s


def evaluate_guard(armed, inputs, config):
    """Return a fail-closed, hard-limited decision for one guard tick."""
    if not armed:
        return _stop("disarmed")
    if not _fresh(inputs.now_s, inputs.joy_received_s, config.joy_timeout_s):
        return _stop("joy_stale")
    if not inputs.deadman_pressed:
        return _stop("deadman_released")
    if not _fresh(
        inputs.now_s,
        inputs.candidate_received_s,
        config.candidate_timeout_s,
    ):
        return _stop("candidate_stale")
    if not _fresh(inputs.now_s, inputs.scan_received_s, config.scan_timeout_s):
        return _stop("scan_stale")
    if not _fresh(inputs.now_s, inputs.odom_received_s, config.odom_timeout_s):
        return _stop("odom_stale")
    if inputs.candidate is None:
        return _stop("candidate_missing")

    speed = float(inputs.candidate.speed_mps)
    steering = float(inputs.candidate.steering_rad)
    if not math.isfinite(speed) or not math.isfinite(steering):
        return _stop("candidate_non_finite")
    if speed < 0.0:
        return _stop("reverse_rejected")

    max_speed = max(0.0, float(config.max_speed_mps))
    max_steering = max(0.0, abs(float(config.max_steering_rad)))
    return GuardDecision(
        True,
        min(speed, max_speed),
        min(max(steering, -max_steering), max_steering),
        "authorized",
    )
