"""Cross-frame yaw-exposure budget for the additive SN-LPTG residual.

The frozen parent controller is not modified.  This module only accounts for
the differential yaw that an SN-LPTG steering residual would add relative to
that parent's same-frame command.  The state is deliberately small and
deterministic so every transition can be reconstructed from the published
audit stream.
"""

from dataclasses import dataclass
import math


EXPOSURE_REASON_CODES = {
    "inactive": 0.0,
    "pass": 1.0,
    "absolute_limit": 2.0,
    "latched_same_sign": 3.0,
    "invalid_time": 4.0,
    "invalid_state": 5.0,
}


@dataclass(frozen=True)
class SnLptgExposureResult:
    """One complete, finite transition of the yaw-exposure state machine."""

    evaluated: bool
    state_valid: bool
    dt_s: float
    decay_tau_s: float
    speed_mps: float
    exposure_pre_rad: float
    yaw_rate_delta_radps: float
    exposure_increment_rad: float
    exposure_trial_rad: float
    exposure_post_rad: float
    exposure_limit_rad: float
    exposure_release_rad: float
    latch_before: int
    latch_after: int
    gate_passed: bool
    reason: str


class LeakyResidualYawExposureGate:
    """Bound a leaky integral of residual-induced differential yaw.

    A rejected or otherwise unapplied residual never contributes to the
    stored exposure.  Existing exposure decays only across a valid, bounded
    time interval; clock discontinuities therefore cannot erase evidence.
    """

    def __init__(
        self,
        *,
        wheelbase_m=0.25,
        decay_tau_s=0.65,
        exposure_limit_rad=0.035,
        exposure_release_rad=0.021,
        maximum_dt_s=0.10,
    ):
        values = tuple(
            float(value)
            for value in (
                wheelbase_m,
                decay_tau_s,
                exposure_limit_rad,
                exposure_release_rad,
                maximum_dt_s,
            )
        )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("SN-LPTG exposure parameters must be finite and positive")
        if values[3] >= values[2]:
            raise ValueError("SN-LPTG exposure release must be below its limit")
        (
            self.wheelbase_m,
            self.decay_tau_s,
            self.exposure_limit_rad,
            self.exposure_release_rad,
            self.maximum_dt_s,
        ) = values
        self.reset()

    def reset(self):
        """Reset only at process construction or an explicit experiment reset."""

        self.last_timestamp_ns = None
        self.exposure_post_rad = 0.0
        self.latch_sign = 0

    @staticmethod
    def _sign(value):
        value = float(value)
        return 0 if abs(value) <= 1.0e-15 else int(math.copysign(1, value))

    def _preserved_internal_state(self):
        exposure = float(self.exposure_post_rad)
        latch = int(self.latch_sign) if self.latch_sign in (-1, 0, 1) else 0
        if not math.isfinite(exposure):
            # A corrupt accumulator must not become a free reset.  Preserve a
            # conservative saturated state, using the known latch direction
            # when available.
            direction = latch if latch else 1
            exposure = direction * self.exposure_limit_rad
            latch = direction
        return exposure, latch

    def update(
        self,
        *,
        timestamp_ns,
        candidate_requested,
        base_steering_rad,
        candidate_steering_rad,
        speed_mps,
    ):
        """Advance once and return the evidence needed for schema-13 audit."""

        previous_post, latch_before = self._preserved_internal_state()
        try:
            now_ns = int(timestamp_ns)
        except (TypeError, ValueError, OverflowError):
            now_ns = 0

        dt_s = -1.0
        time_valid = False
        if now_ns > 0 and self.last_timestamp_ns is not None:
            dt_s = (now_ns - int(self.last_timestamp_ns)) * 1.0e-9
            time_valid = bool(
                math.isfinite(dt_s)
                and dt_s > 0.0
                and dt_s <= self.maximum_dt_s
            )
        if now_ns > 0:
            # Rebase after a discontinuity, but never decay the stored state
            # over the untrusted interval.
            self.last_timestamp_ns = now_ns

        try:
            base = float(base_steering_rad)
            candidate = float(candidate_steering_rad)
            speed = float(speed_mps)
        except (TypeError, ValueError, OverflowError):
            base = math.nan
            candidate = math.nan
            speed = math.nan
        numeric_valid = bool(
            math.isfinite(base)
            and math.isfinite(candidate)
            and math.isfinite(speed)
            and speed >= 0.0
            and math.isfinite(previous_post)
            and latch_before in (-1, 0, 1)
        )
        state_valid = bool(time_valid and numeric_valid)

        exposure_pre = (
            math.exp(-dt_s / self.decay_tau_s) * previous_post
            if state_valid
            else previous_post
        )
        active_latch = latch_before
        if (
            state_valid
            and active_latch != 0
            and active_latch * exposure_pre
            <= self.exposure_release_rad + 1.0e-15
        ):
            active_latch = 0

        evaluated = bool(candidate_requested and state_valid)
        yaw_rate_delta = 0.0
        increment = 0.0
        trial = exposure_pre
        post = exposure_pre
        latch_after = active_latch
        gate_passed = False

        if candidate_requested and not state_valid:
            reason = "invalid_time" if not time_valid else "invalid_state"
            # Preserve the pre-existing latch on invalid evidence.  In
            # particular, an invalid timestamp cannot release hysteresis.
            latch_after = latch_before
        elif not candidate_requested:
            reason = "inactive"
        else:
            yaw_rate_delta = speed / self.wheelbase_m * (
                math.tan(candidate) - math.tan(base)
            )
            increment = yaw_rate_delta * dt_s
            trial = exposure_pre + increment
            increment_sign = self._sign(increment)
            same_sign_latched = bool(
                active_latch != 0
                and increment_sign == active_latch
                and active_latch * exposure_pre
                > self.exposure_release_rad + 1.0e-15
            )
            if same_sign_latched:
                reason = "latched_same_sign"
            elif abs(trial) > self.exposure_limit_rad + 1.0e-15:
                reason = "absolute_limit"
                latch_after = increment_sign or self._sign(trial) or active_latch
            else:
                reason = "pass"
                gate_passed = True
                post = trial
                if (
                    active_latch != 0
                    and active_latch * post
                    <= self.exposure_release_rad + 1.0e-15
                ):
                    latch_after = 0

        if latch_after not in (-1, 0, 1):
            raise RuntimeError("SN-LPTG exposure latch left its finite alphabet")
        finite_values = (
            dt_s,
            self.decay_tau_s,
            speed if math.isfinite(speed) else -1.0,
            exposure_pre,
            yaw_rate_delta,
            increment,
            trial,
            post,
            self.exposure_limit_rad,
            self.exposure_release_rad,
        )
        if not all(math.isfinite(value) for value in finite_values):
            # Numeric-invalid requests reach this point only with zero derived
            # dynamics; expose a finite sentinel without granting authority.
            speed = -1.0
            yaw_rate_delta = 0.0
            increment = 0.0
            trial = exposure_pre
            post = exposure_pre
            evaluated = False
            state_valid = False
            gate_passed = False
            reason = "invalid_state"
            latch_after = latch_before

        self.exposure_post_rad = float(post)
        self.latch_sign = int(latch_after)
        return SnLptgExposureResult(
            evaluated=evaluated,
            state_valid=state_valid,
            dt_s=float(dt_s),
            decay_tau_s=self.decay_tau_s,
            speed_mps=float(speed) if math.isfinite(speed) else -1.0,
            exposure_pre_rad=float(exposure_pre),
            yaw_rate_delta_radps=float(yaw_rate_delta),
            exposure_increment_rad=float(increment),
            exposure_trial_rad=float(trial),
            exposure_post_rad=float(post),
            exposure_limit_rad=self.exposure_limit_rad,
            exposure_release_rad=self.exposure_release_rad,
            latch_before=int(latch_before),
            latch_after=int(latch_after),
            gate_passed=gate_passed,
            reason=reason,
        )
