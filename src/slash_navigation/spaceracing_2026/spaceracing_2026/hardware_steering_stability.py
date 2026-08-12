"""ROS-independent steering continuity guard for raised-wheel testing.

The guard is intentionally downstream of the planner.  It never increases
the requested steering magnitude and exposes a separate ``speed_permitted``
decision so that a ROS adapter can publish zero speed while a strong steering
reversal is still ambiguous.

A material steering innovation needs two consecutive, distinct evidence
identifiers.  This applies to sign reversals, strong-to-neutral transitions,
and same-direction magnitude jumps; the latter two are important because a
``strong -> neutral -> strong`` sequence can visibly chatter without ever
being classified as a sign reversal.  A Schmitt deadband removes small
near-zero scan-to-scan target changes before that confirmation gate.

On the first material innovation, motion is inhibited and the previously
accepted target is held (a true sign reversal may slew toward zero).  After
confirmation, steering approaches the new target with a bounded slew rate and
motion remains inhibited until the confirmed target is reached to within
tolerance.  Repeated evidence may continue an already-authorized slew, but
cannot confirm, cancel, or replace a pending innovation.
"""

from dataclasses import dataclass
import math
from typing import Hashable, Optional


MODE_TRACKING = "tracking"
MODE_REVERSAL_PENDING = "reversal_pending"
MODE_REVERSAL_SETTLING = "reversal_settling"
MODE_REVERSAL_SETTLED = "reversal_settled"
MODE_FAIL_CLOSED = "fail_closed"


@dataclass(frozen=True)
class HardwareSteeringStabilityConfig:
    """Limits for the hardware-only steering continuity guard."""

    max_steering_rad: float = 0.22
    reversal_threshold_rad: float = 0.04
    max_slew_rate_rad_s: float = 1.4
    settled_tolerance_rad: float = 0.03
    reversal_confirmation_count: int = 2
    zero_deadband_enter_rad: float = 0.025
    zero_deadband_exit_rad: float = 0.045
    innovation_threshold_rad: float = 0.06
    innovation_consistency_rad: float = 0.03

    def __post_init__(self):
        numeric = (
            self.max_steering_rad,
            self.reversal_threshold_rad,
            self.max_slew_rate_rad_s,
            self.settled_tolerance_rad,
            self.zero_deadband_enter_rad,
            self.zero_deadband_exit_rad,
            self.innovation_threshold_rad,
            self.innovation_consistency_rad,
        )
        if any(not math.isfinite(float(value)) for value in numeric):
            raise ValueError("steering stability limits must be finite")
        if self.max_steering_rad <= 0.0:
            raise ValueError("max_steering_rad must be positive")
        if not 0.0 < self.reversal_threshold_rad <= self.max_steering_rad:
            raise ValueError(
                "reversal_threshold_rad must be positive and within the "
                "hard limit"
            )
        if self.max_slew_rate_rad_s <= 0.0:
            raise ValueError("max_slew_rate_rad_s must be positive")
        if not 0.0 <= self.settled_tolerance_rad < self.reversal_threshold_rad:
            raise ValueError(
                "settled_tolerance_rad must be non-negative and below the "
                "reversal threshold"
            )
        if not (
            0.0 <= self.zero_deadband_enter_rad
            < self.zero_deadband_exit_rad
            < self.innovation_threshold_rad
            <= self.max_steering_rad
        ):
            raise ValueError(
                "zero deadband and innovation threshold must satisfy "
                "0 <= enter < exit < innovation <= hard limit"
            )
        if not (
            0.0 < self.innovation_consistency_rad
            < self.innovation_threshold_rad
        ):
            raise ValueError(
                "innovation_consistency_rad must be positive and below the "
                "innovation threshold"
            )
        if (
            isinstance(self.reversal_confirmation_count, bool)
            or self.reversal_confirmation_count != 2
        ):
            raise ValueError(
                "a steering reversal must require exactly two observations"
            )


@dataclass(frozen=True)
class HardwareSteeringDecision:
    """One finite command and the evidence used to authorize it."""

    steering_angle_rad: float
    requested_steering_rad: float
    bounded_request_rad: float
    applied_target_rad: float
    target_error_rad: float
    speed_permitted: bool
    mode: str
    reason: str
    input_valid: bool
    input_was_clamped: bool
    slew_limited: bool
    dt_s: float
    evidence_id: Optional[Hashable]
    evidence_is_new: bool
    requested_direction: int
    active_direction: int
    pending_direction: int
    reversal_confirmation_count: int
    filtered_request_rad: float = 0.0
    zero_deadband_latched: bool = False
    innovation_pending: bool = False
    pending_target_rad: float = 0.0
    innovation_was_reversal: bool = False


def _clamp(value, lower, upper):
    return min(max(value, lower), upper)


def _strong_direction(value, threshold):
    if value >= threshold:
        return 1
    if value <= -threshold:
        return -1
    return 0


def _same_evidence(left, right):
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


class HardwareSteeringStabilizer:
    """Stateful, evidence-bound steering stabilizer with fail-closed faults."""

    def __init__(self, config=None, initial_steering_rad=0.0):
        self.config = config or HardwareSteeringStabilityConfig()
        try:
            initial = float(initial_steering_rad)
        except (TypeError, ValueError):
            raise ValueError("initial_steering_rad must be finite")
        if not math.isfinite(initial):
            raise ValueError("initial_steering_rad must be finite")

        limit = self.config.max_steering_rad
        self._steering_rad = _clamp(initial, -limit, limit)
        self._accepted_target_rad = self._steering_rad
        self._active_direction = _strong_direction(
            self._steering_rad,
            self.config.reversal_threshold_rad,
        )
        self._pending_direction = 0
        self._pending_confirmation_count = 0
        self._pending_target_rad = None
        self._pending_was_reversal = False
        self._settling_reversal = False
        self._settling_was_reversal = False
        self._zero_deadband_latched = bool(
            abs(self._steering_rad)
            <= self.config.zero_deadband_enter_rad
        )
        self._last_filtered_request_rad = self._steering_rad
        self._last_time_s = None
        self._last_evidence_id = None
        self._has_last_evidence = False

    @property
    def steering_angle_rad(self):
        """Return the last finite steering output."""

        return self._steering_rad

    def _clear_pending(self):
        self._pending_direction = 0
        self._pending_confirmation_count = 0
        self._pending_target_rad = None
        self._pending_was_reversal = False

    def _filter_near_zero(self, bounded_request_rad):
        """Apply a stateful zero deadband without erasing real turn onset."""

        magnitude = abs(float(bounded_request_rad))
        if self._zero_deadband_latched:
            if magnitude <= self.config.zero_deadband_exit_rad:
                return 0.0
            self._zero_deadband_latched = False
            return float(bounded_request_rad)
        if magnitude <= self.config.zero_deadband_enter_rad:
            self._zero_deadband_latched = True
            return 0.0
        return float(bounded_request_rad)

    def _fail_closed(self, reason, evidence_id=None):
        self._clear_pending()
        self._settling_reversal = False
        self._settling_was_reversal = False
        if not math.isfinite(self._steering_rad):
            self._steering_rad = 0.0
        limit = self.config.max_steering_rad
        self._steering_rad = _clamp(self._steering_rad, -limit, limit)
        target = self._accepted_target_rad
        if not math.isfinite(target):
            target = self._steering_rad
            self._accepted_target_rad = target
        return HardwareSteeringDecision(
            steering_angle_rad=self._steering_rad,
            requested_steering_rad=0.0,
            bounded_request_rad=0.0,
            applied_target_rad=target,
            target_error_rad=abs(target - self._steering_rad),
            speed_permitted=False,
            mode=MODE_FAIL_CLOSED,
            reason=reason,
            input_valid=False,
            input_was_clamped=False,
            slew_limited=False,
            dt_s=0.0,
            evidence_id=evidence_id,
            evidence_is_new=False,
            requested_direction=0,
            active_direction=self._active_direction,
            pending_direction=0,
            reversal_confirmation_count=0,
            filtered_request_rad=0.0,
            zero_deadband_latched=self._zero_deadband_latched,
            innovation_pending=False,
            pending_target_rad=0.0,
            innovation_was_reversal=False,
        )

    def _apply_slew(self, target_rad, dt_s):
        maximum_delta = self.config.max_slew_rate_rad_s * dt_s
        requested_delta = target_rad - self._steering_rad
        applied_delta = _clamp(
            requested_delta,
            -maximum_delta,
            maximum_delta,
        )
        self._steering_rad += applied_delta
        self._steering_rad = _clamp(
            self._steering_rad,
            -self.config.max_steering_rad,
            self.config.max_steering_rad,
        )
        slew_limited = abs(applied_delta - requested_delta) > 1.0e-12
        return slew_limited

    def update(self, now_s, requested_steering_rad, evidence_id):
        """Filter one steering request and return a fully observable decision.

        ``evidence_id`` should identify the scan (or equivalent perception
        evidence) from which the request was derived.  Equal identifiers are
        treated as re-publication of the same evidence, not a new vote.
        """

        try:
            now = float(now_s)
        except (TypeError, ValueError):
            return self._fail_closed("non_finite_time", evidence_id)
        try:
            requested = float(requested_steering_rad)
        except (TypeError, ValueError):
            return self._fail_closed(
                "non_finite_steering_request",
                evidence_id,
            )
        if not math.isfinite(now):
            return self._fail_closed("non_finite_time", evidence_id)
        if not math.isfinite(requested):
            if self._last_time_s is None or now >= self._last_time_s:
                self._last_time_s = now
            return self._fail_closed(
                "non_finite_steering_request",
                evidence_id,
            )
        if self._last_time_s is not None and now < self._last_time_s:
            return self._fail_closed("time_moved_backwards", evidence_id)

        if self._last_time_s is None:
            dt_s = 0.0
        else:
            dt_s = now - self._last_time_s
        self._last_time_s = now

        if self._has_last_evidence:
            evidence_is_new = not _same_evidence(
                evidence_id,
                self._last_evidence_id,
            )
        else:
            evidence_is_new = True
        self._last_evidence_id = evidence_id
        self._has_last_evidence = True

        limit = self.config.max_steering_rad
        bounded = _clamp(requested, -limit, limit)
        input_was_clamped = bounded != requested
        if evidence_is_new:
            filtered = self._filter_near_zero(bounded)
            self._last_filtered_request_rad = filtered
        else:
            # A re-publication of one scan cannot mutate hysteresis state or
            # smuggle a different target into a pending confirmation.
            filtered = self._last_filtered_request_rad
        requested_direction = _strong_direction(
            filtered,
            self.config.reversal_threshold_rad,
        )

        mode = MODE_TRACKING
        reason = "tracking_request"
        applied_target = self._accepted_target_rad
        confirmed_this_update = False

        is_opposite = (
            self._active_direction != 0
            and requested_direction != 0
            and requested_direction != self._active_direction
        )

        innovation_size = abs(filtered - self._accepted_target_rad)
        innovation_is_material = bool(
            innovation_size >= self.config.innovation_threshold_rad
        )
        pending_exists = self._pending_target_rad is not None

        if pending_exists and not evidence_is_new:
            mode = MODE_REVERSAL_PENDING
            reason = "repeated_evidence_does_not_confirm_innovation"
            applied_target = (
                0.0
                if self._pending_was_reversal
                else self._accepted_target_rad
            )
        elif pending_exists:
            consistent = bool(
                abs(filtered - self._pending_target_rad)
                <= self.config.innovation_consistency_rad
            )
            returned_to_accepted = bool(
                abs(filtered - self._accepted_target_rad)
                < self.config.innovation_threshold_rad
            )
            if consistent:
                self._pending_confirmation_count += 1
            elif returned_to_accepted:
                self._clear_pending()
                self._settling_reversal = False
                self._settling_was_reversal = False
                self._accepted_target_rad = filtered
                self._active_direction = requested_direction
                applied_target = self._accepted_target_rad
                mode = MODE_TRACKING
                reason = "innovation_cancelled_by_return_to_accepted_target"
            else:
                self._pending_target_rad = filtered
                self._pending_direction = requested_direction
                self._pending_confirmation_count = 1
                self._pending_was_reversal = is_opposite
                applied_target = (
                    0.0
                    if self._pending_was_reversal
                    else self._accepted_target_rad
                )
                mode = MODE_REVERSAL_PENDING
                reason = "innovation_replaced_by_new_distinct_target"

            if (
                self._pending_target_rad is not None
                and self._pending_confirmation_count
                >= self.config.reversal_confirmation_count
            ):
                confirmed_reversal = self._pending_was_reversal
                self._active_direction = requested_direction
                self._accepted_target_rad = filtered
                self._clear_pending()
                self._settling_reversal = True
                self._settling_was_reversal = confirmed_reversal
                applied_target = self._accepted_target_rad
                confirmed_this_update = True
                mode = MODE_REVERSAL_SETTLING
                reason = (
                    "reversal_confirmed_by_distinct_evidence"
                    if confirmed_reversal
                    else "innovation_confirmed_by_distinct_evidence"
                )
        elif innovation_is_material and evidence_is_new:
            self._pending_target_rad = filtered
            self._pending_direction = requested_direction
            self._pending_confirmation_count = 1
            self._pending_was_reversal = is_opposite
            self._settling_reversal = False
            self._settling_was_reversal = False
            applied_target = (
                0.0 if is_opposite else self._accepted_target_rad
            )
            mode = MODE_REVERSAL_PENDING
            reason = (
                "waiting_for_second_distinct_reversal_evidence"
                if is_opposite
                else "waiting_for_second_distinct_innovation_evidence"
            )
        elif evidence_is_new:
            self._clear_pending()
            self._accepted_target_rad = filtered
            self._active_direction = requested_direction
            applied_target = self._accepted_target_rad
        else:
            reason = "repeated_evidence_target_held"

        slew_limited = self._apply_slew(applied_target, dt_s)
        target_error = abs(applied_target - self._steering_rad)

        if mode == MODE_REVERSAL_PENDING:
            speed_permitted = False
        elif self._settling_reversal:
            if target_error <= self.config.settled_tolerance_rad:
                self._settling_reversal = False
                speed_permitted = True
                mode = MODE_REVERSAL_SETTLED
                reason = (
                    "confirmed_reversal_target_settled"
                    if self._settling_was_reversal
                    else "confirmed_innovation_target_settled"
                )
                self._settling_was_reversal = False
            else:
                speed_permitted = False
                mode = MODE_REVERSAL_SETTLING
                if not confirmed_this_update:
                    reason = (
                        "confirmed_reversal_target_not_settled"
                        if self._settling_was_reversal
                        else "confirmed_innovation_target_not_settled"
                    )
        else:
            speed_permitted = True

        return HardwareSteeringDecision(
            steering_angle_rad=self._steering_rad,
            requested_steering_rad=requested,
            bounded_request_rad=bounded,
            applied_target_rad=applied_target,
            target_error_rad=target_error,
            speed_permitted=speed_permitted,
            mode=mode,
            reason=reason,
            input_valid=True,
            input_was_clamped=input_was_clamped,
            slew_limited=slew_limited,
            dt_s=dt_s,
            evidence_id=evidence_id,
            evidence_is_new=evidence_is_new,
            requested_direction=requested_direction,
            active_direction=self._active_direction,
            pending_direction=self._pending_direction,
            reversal_confirmation_count=self._pending_confirmation_count,
            filtered_request_rad=filtered,
            zero_deadband_latched=self._zero_deadband_latched,
            innovation_pending=self._pending_target_rad is not None,
            pending_target_rad=(
                float(self._pending_target_rad)
                if self._pending_target_rad is not None
                else 0.0
            ),
            innovation_was_reversal=self._pending_was_reversal,
        )
