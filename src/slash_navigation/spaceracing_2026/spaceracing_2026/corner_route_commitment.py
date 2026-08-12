"""ROS-independent phased commitment for bounded local corner routing.

The state machine separates phase observation from candidate certification:

1. ``observe(...)`` consumes the current inherited steering and returns the
   residual that should be evaluated for this frame.
2. The caller evaluates exactly that candidate against the current scan.
3. ``commit(...)`` receives the observation and certification result, then
   returns the residual that may actually be applied.

This split prevents a phase transition from granting clearance credit to a
different candidate.  An uncertified candidate clears the applied residual in
the same frame but preserves the observed corner phase.  Explicit negative,
recovery, invalid, stale, or out-of-order evidence clears both the residual
and the complete phase state.

The phase order is monotonic within one turn:

    idle -> entry -> apex -> exit -> idle

A shallow corner may skip apex and move directly from entry to exit.  The
default holds are derived from the 0.0175 rad/frame slew: two entry frames
reach the -0.035 rad outside-line residual, then three apex frames cross
continuously to the +0.0175 rad same-turn residual.  Current-scan evidence
may retain that residual for at most seven apex frames.  A continuation
rejection returns directly to exit in the same frame.  Exit returns
continuously to the inherited base steering by default.  Callers may
configure a bounded opposite-turn EXIT residual to open the steering before
corner release; that candidate remains subject to the caller's current-frame
certification on every commit.

``SameTurnRecoveryReentryLockout`` is deliberately independent from this
phase state.  A recovery reset may clear a route immediately without making
the remaining, same-sign part of that physical corner a new corner.  The
lockout therefore survives phase resets and releases only after confirmed
low-magnitude steering or strong opposite-sign evidence.
"""

from dataclasses import dataclass
import math


PHASE_IDLE = "idle"
PHASE_ENTRY = "entry"
PHASE_APEX = "apex"
PHASE_EXIT = "exit"
PHASES = (
    PHASE_IDLE,
    PHASE_ENTRY,
    PHASE_APEX,
    PHASE_EXIT,
)


@dataclass(frozen=True)
class CornerRouteCommitmentConfig:
    """Thresholds and temporal limits for one corner commitment."""

    turn_confirmation_frames: int = 2
    entry_threshold_rad: float = 0.060
    apex_threshold_rad: float = 0.140
    exit_threshold_rad: float = 0.100
    release_threshold_rad: float = 0.045
    minimum_entry_frames: int = 2
    minimum_apex_frames: int = 3
    maximum_apex_frames: int = 7
    apex_continuation_start_frame: int = 5
    minimum_exit_frames: int = 2
    residual_target_rad: float = 0.035
    apex_residual_target_rad: float = 0.0175
    exit_residual_target_rad: float = 0.0
    residual_slew_per_frame_rad: float = 0.0175
    clearance_credit_cap_m: float = 0.035
    clearance_credit_confirmation_frames: int = 2

    def __post_init__(self):
        integers = (
            ("turn_confirmation_frames", self.turn_confirmation_frames),
            ("minimum_entry_frames", self.minimum_entry_frames),
            ("minimum_apex_frames", self.minimum_apex_frames),
            ("maximum_apex_frames", self.maximum_apex_frames),
            (
                "apex_continuation_start_frame",
                self.apex_continuation_start_frame,
            ),
            ("minimum_exit_frames", self.minimum_exit_frames),
            (
                "clearance_credit_confirmation_frames",
                self.clearance_credit_confirmation_frames,
            ),
        )
        for name, value in integers:
            if (
                isinstance(value, bool)
                or int(value) != value
                or int(value) < 1
            ):
                raise ValueError("{} must be a positive integer".format(name))
        if int(self.turn_confirmation_frames) != 2:
            raise ValueError("turn sign must require exactly two frames")
        if int(self.minimum_apex_frames) < 3:
            raise ValueError("minimum_apex_frames must be at least three")
        if int(self.maximum_apex_frames) < int(self.minimum_apex_frames):
            raise ValueError(
                "maximum_apex_frames cannot be below minimum_apex_frames"
            )
        if not (
            int(self.minimum_apex_frames)
            < int(self.apex_continuation_start_frame)
            <= int(self.maximum_apex_frames)
        ):
            raise ValueError(
                "apex continuation must start after the minimum hold "
                "and within the maximum hold"
            )
        if int(self.clearance_credit_confirmation_frames) < 2:
            raise ValueError(
                "clearance credit must require at least two frames"
            )

        positive_numeric = (
            self.entry_threshold_rad,
            self.apex_threshold_rad,
            self.exit_threshold_rad,
            self.release_threshold_rad,
            self.residual_target_rad,
            self.apex_residual_target_rad,
            self.residual_slew_per_frame_rad,
            self.clearance_credit_cap_m,
        )
        if any(
            not math.isfinite(float(value)) or float(value) <= 0.0
            for value in positive_numeric
        ):
            raise ValueError("corner commitment limits must be positive")
        if (
            not math.isfinite(float(self.exit_residual_target_rad))
            or float(self.exit_residual_target_rad) < 0.0
        ):
            raise ValueError(
                "exit_residual_target_rad must be finite and non-negative"
            )
        if not (
            self.release_threshold_rad
            < self.entry_threshold_rad
            <= self.exit_threshold_rad
            < self.apex_threshold_rad
        ):
            raise ValueError(
                "threshold order must be release < entry <= exit < apex"
            )
        if (
            self.residual_slew_per_frame_rad
            > self.residual_target_rad
        ):
            raise ValueError(
                "residual slew cannot exceed the residual target"
            )
        if self.apex_residual_target_rad > self.residual_target_rad:
            raise ValueError(
                "apex residual target cannot exceed the entry target"
            )
        if self.exit_residual_target_rad > self.residual_target_rad:
            raise ValueError(
                "exit residual target cannot exceed the entry target"
            )


class SameTurnRecoveryReentryLockout:
    """Block re-entry into a recovery-interrupted turn until true release.

    ``engage`` records the sign of the interrupted turn.  While engaged,
    strong steering with that sign remains blocked.  Three consecutive
    low-magnitude observations confirm that the original turn has ended,
    while strong opposite-sign steering releases immediately so a genuinely
    new corner is not suppressed.

    Invalid steering evidence is fail-closed: it preserves the block and
    clears any partial release confirmation.  This object is intentionally
    separate from ``CornerRouteCommitment`` so a phase reset cannot erase it.
    Only an explicit ``reset`` clears it unconditionally.
    """

    def __init__(
        self,
        release_threshold_rad=0.055,
        release_confirmation_frames=3,
    ):
        try:
            threshold = float(release_threshold_rad)
            confirmation_frames = int(release_confirmation_frames)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("re-entry lockout limits are invalid") from error
        if (
            isinstance(release_threshold_rad, bool)
            or not math.isfinite(threshold)
            or threshold <= 0.0
        ):
            raise ValueError(
                "release_threshold_rad must be finite and positive"
            )
        if (
            isinstance(release_confirmation_frames, bool)
            or confirmation_frames != release_confirmation_frames
            or confirmation_frames < 1
        ):
            raise ValueError(
                "release_confirmation_frames must be a positive integer"
            )
        self.release_threshold_rad = threshold
        self.release_confirmation_frames = confirmation_frames
        self.reset()

    @property
    def blocked(self):
        """Whether entry into the recorded turn is currently blocked."""

        return self._blocked_turn_sign != 0

    @property
    def blocked_turn_sign(self):
        """Return the recovery-interrupted turn sign, or zero if unblocked."""

        return self._blocked_turn_sign

    @property
    def release_confirmation_count(self):
        """Number of consecutive low-magnitude release observations."""

        return self._release_confirmation_count

    def engage(self, turn_sign):
        """Block the supplied turn sign until release is confirmed."""

        try:
            sign = int(turn_sign)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("turn_sign must be exactly -1 or +1") from error
        if (
            isinstance(turn_sign, bool)
            or sign != turn_sign
            or sign not in (-1, 1)
        ):
            raise ValueError("turn_sign must be exactly -1 or +1")
        self._blocked_turn_sign = sign
        self._release_confirmation_count = 0

    def observe(self, base_steering_rad):
        """Update release evidence and return whether entry remains blocked."""

        if not self.blocked:
            return False
        try:
            steering = float(base_steering_rad)
        except (TypeError, ValueError, OverflowError):
            self._release_confirmation_count = 0
            return True
        if not math.isfinite(steering):
            self._release_confirmation_count = 0
            return True

        magnitude = abs(steering)
        sign = 1 if steering > 0.0 else (-1 if steering < 0.0 else 0)
        if (
            magnitude > self.release_threshold_rad
            and sign == -self._blocked_turn_sign
        ):
            self.reset()
            return False
        if magnitude <= self.release_threshold_rad:
            self._release_confirmation_count += 1
            if (
                self._release_confirmation_count
                >= self.release_confirmation_frames
            ):
                self.reset()
                return False
            return True

        self._release_confirmation_count = 0
        return True

    def reset(self):
        """Clear the block and all accumulated release evidence."""

        self._blocked_turn_sign = 0
        self._release_confirmation_count = 0


@dataclass(frozen=True)
class CornerPhaseObservation:
    """Phase snapshot and exact residual candidate requested this frame."""

    frame_sequence: int
    observation_token: int
    phase: str
    turn_sign: int
    phase_frame_count: int
    turn_confirmation_count: int
    target_residual_rad: float
    candidate_required: bool
    applied_residual_before_commit_rad: float
    clearance_credit_m: float
    clearance_credit_confirmation_count: int
    clearance_credit_valid: bool
    clearance_credit_source_frame: int
    reset_occurred: bool
    reason: str


@dataclass(frozen=True)
class CornerRouteDecision:
    """Result after certifying or rejecting the observed phase candidate."""

    frame_sequence: int
    observation_token: int
    phase: str
    turn_sign: int
    phase_frame_count: int
    target_residual_rad: float
    applied_residual_rad: float
    candidate_certified: bool
    committed: bool
    residual_active: bool
    slew_limited: bool
    phase_retained: bool
    clearance_credit_m: float
    clearance_credit_confirmation_count: int
    clearance_credit_valid: bool
    clearance_credit_source_frame: int
    reset_occurred: bool
    reason: str


class CornerRouteCommitment:
    """Maintain one deterministic entry/apex/exit route commitment."""

    def __init__(self, config=None):
        self.config = config or CornerRouteCommitmentConfig()
        self._observation_token = 0
        self._last_frame_sequence = None
        self._last_observation = None
        self._last_decision = None
        self._last_commit_identity = None
        self._clear_route_state()

    @property
    def phase(self):
        """Current phase string."""

        return self._phase

    @property
    def turn_sign(self):
        """Confirmed turn sign: -1, 0, or +1."""

        return self._turn_sign

    @property
    def applied_residual_rad(self):
        """Residual issued by the most recent successful commit."""

        return self._applied_residual_rad

    @property
    def phase_frame_count(self):
        """Number of distinct observations held in the current phase."""

        return self._phase_frame_count

    @property
    def clearance_credit_m(self):
        """Entry clearance gain retained for the current apex."""

        return self._effective_clearance_credit_m()

    @property
    def clearance_credit_confirmation_count(self):
        """Consecutive certified entry commits backing the current credit."""

        return self._clearance_credit_confirmation_count

    @property
    def clearance_credit_valid(self):
        """Whether enough consecutive entry commits confirm the credit."""

        return self._clearance_credit_valid

    @property
    def clearance_credit_source_frame(self):
        """Frame that supplied the retained single-frame clearance maximum."""

        return self._clearance_credit_source_frame

    def reset(self):
        """Clear all route, confirmation, credit, and residual state."""

        self._clear_route_state()
        self._last_observation = None
        self._last_decision = None
        self._last_commit_identity = None

    def _clear_route_state(self):
        self._phase = PHASE_IDLE
        self._turn_sign = 0
        self._phase_frame_count = 0
        self._pending_turn_sign = 0
        self._pending_turn_count = 0
        self._pending_turn_last_frame = None
        self._applied_residual_rad = 0.0
        self._clear_clearance_credit()

    def _clear_clearance_credit(self):
        self._clearance_credit_m = 0.0
        self._clearance_credit_confirmation_count = 0
        self._clearance_credit_valid = False
        self._clearance_credit_source_frame = -1

    def _effective_clearance_credit_m(self):
        if not self._clearance_credit_valid:
            return 0.0
        return float(self._clearance_credit_m)

    @staticmethod
    def _sign(value):
        return 1 if value > 0.0 else (-1 if value < 0.0 else 0)

    def _target_residual(self):
        if self._phase == PHASE_ENTRY:
            return (
                -float(self._turn_sign)
                * self.config.residual_target_rad
            )
        if self._phase == PHASE_APEX:
            return (
                float(self._turn_sign)
                * self.config.apex_residual_target_rad
            )
        if self._phase == PHASE_EXIT:
            return (
                -float(self._turn_sign)
                * self.config.exit_residual_target_rad
            )
        return 0.0

    def _begin_phase(self, phase):
        if phase not in PHASES:
            raise ValueError("unknown corner phase")
        self._phase = phase
        self._phase_frame_count = 0 if phase == PHASE_IDLE else 1
        if phase in (PHASE_IDLE, PHASE_EXIT):
            self._clear_clearance_credit()
        if phase == PHASE_IDLE:
            self._turn_sign = 0

    def _start_turn_confirmation(self, sign, frame_sequence):
        self._pending_turn_sign = int(sign)
        self._pending_turn_count = 1
        self._pending_turn_last_frame = int(frame_sequence)

    def _observe_idle(self, frame_sequence, steering, entry_allowed):
        magnitude = abs(steering)
        if (
            entry_allowed is False
            or magnitude < self.config.entry_threshold_rad
        ):
            self._pending_turn_sign = 0
            self._pending_turn_count = 0
            self._pending_turn_last_frame = None
            return (
                "entry_not_allowed"
                if entry_allowed is False
                else "idle_below_entry"
            )

        sign = self._sign(steering)
        if sign != self._pending_turn_sign:
            self._start_turn_confirmation(sign, frame_sequence)
            return "awaiting_turn_confirmation"
        if self._pending_turn_last_frame != frame_sequence:
            self._pending_turn_count += 1
            self._pending_turn_last_frame = int(frame_sequence)
        if self._pending_turn_count < self.config.turn_confirmation_frames:
            return "awaiting_turn_confirmation"

        self._turn_sign = int(sign)
        self._pending_turn_sign = 0
        self._pending_turn_count = 0
        self._pending_turn_last_frame = None
        self._begin_phase(PHASE_ENTRY)
        return "turn_confirmed_entry"

    def _observe_active(
        self,
        steering,
        apex_detected,
        exit_detected,
    ):
        magnitude = abs(steering)
        held_before = self._phase_frame_count
        if self._phase == PHASE_ENTRY:
            if (
                held_before >= self.config.minimum_entry_frames
                and (
                    apex_detected is True
                    or (
                        apex_detected is None
                        and magnitude >= self.config.apex_threshold_rad
                    )
                )
            ):
                self._begin_phase(PHASE_APEX)
                return "entry_to_apex"
            if (
                held_before >= self.config.minimum_entry_frames
                and (
                    exit_detected is True
                    or (
                        exit_detected is None
                        and magnitude <= self.config.release_threshold_rad
                    )
                )
            ):
                self._begin_phase(PHASE_EXIT)
                return "entry_to_exit"
            self._phase_frame_count += 1
            return "entry_hold"

        if self._phase == PHASE_APEX:
            if (
                held_before >= self.config.minimum_apex_frames
                and (
                    exit_detected is True
                    or (
                        exit_detected is None
                        and magnitude <= self.config.exit_threshold_rad
                    )
                )
            ):
                self._begin_phase(PHASE_EXIT)
                return "apex_to_exit"
            if held_before >= self.config.maximum_apex_frames:
                self._begin_phase(PHASE_EXIT)
                return "apex_frame_limit_exit"
            self._phase_frame_count += 1
            return "apex_hold"

        if self._phase == PHASE_EXIT:
            if (
                held_before >= self.config.minimum_exit_frames
                and magnitude <= self.config.release_threshold_rad
            ):
                self._begin_phase(PHASE_IDLE)
                self._pending_turn_sign = 0
                self._pending_turn_count = 0
                self._pending_turn_last_frame = None
                self._applied_residual_rad = 0.0
                return "released_idle"
            self._phase_frame_count += 1
            return "exit_hold"

        raise RuntimeError("active observation has invalid phase")

    def _make_observation(
        self,
        frame_sequence,
        reason,
        reset_occurred,
    ):
        observation = CornerPhaseObservation(
            frame_sequence=int(frame_sequence),
            observation_token=int(self._observation_token),
            phase=self._phase,
            turn_sign=int(self._turn_sign),
            phase_frame_count=int(self._phase_frame_count),
            turn_confirmation_count=int(self._pending_turn_count),
            target_residual_rad=float(self._target_residual()),
            candidate_required=self._phase != PHASE_IDLE,
            applied_residual_before_commit_rad=float(
                self._applied_residual_rad
            ),
            clearance_credit_m=self._effective_clearance_credit_m(),
            clearance_credit_confirmation_count=int(
                self._clearance_credit_confirmation_count
            ),
            clearance_credit_valid=bool(self._clearance_credit_valid),
            clearance_credit_source_frame=int(
                self._clearance_credit_source_frame
            ),
            reset_occurred=bool(reset_occurred),
            reason=str(reason),
        )
        self._last_observation = observation
        return observation

    def observe(
        self,
        frame_sequence,
        base_steering_rad,
        *,
        evidence_valid=True,
        negative_evidence=False,
        recovery_active=False,
        entry_allowed=None,
        apex_detected=None,
        exit_detected=None,
    ):
        """Observe phase and return the candidate residual for this frame.

        Repeated calls with the same frame sequence are idempotent.  A
        decreasing or malformed sequence is invalid evidence and resets the
        commitment.
        """

        try:
            frame = int(frame_sequence)
            steering = float(base_steering_rad)
        except (TypeError, ValueError, OverflowError):
            self._clear_route_state()
            self._observation_token += 1
            self._last_frame_sequence = None
            self._last_decision = None
            self._last_commit_identity = None
            return self._make_observation(
                -1,
                "invalid_evidence_reset",
                True,
            )
        valid_frame = (
            not isinstance(frame_sequence, bool)
            and frame == frame_sequence
            and frame >= 0
        )
        if (
            self._last_frame_sequence is not None
            and frame == self._last_frame_sequence
            and self._last_observation is not None
        ):
            return self._last_observation

        self._observation_token += 1
        self._last_decision = None
        self._last_commit_identity = None
        reset_reason = None
        if (
            not valid_frame
            or not math.isfinite(steering)
            or not isinstance(evidence_valid, bool)
            or not evidence_valid
        ):
            reset_reason = "invalid_evidence_reset"
        elif (
            self._last_frame_sequence is not None
            and frame < self._last_frame_sequence
        ):
            reset_reason = "out_of_order_frame_reset"
        elif not isinstance(negative_evidence, bool):
            reset_reason = "invalid_evidence_reset"
        elif negative_evidence:
            reset_reason = "negative_evidence_reset"
        elif not isinstance(recovery_active, bool):
            reset_reason = "invalid_evidence_reset"
        elif recovery_active:
            reset_reason = "recovery_reset"
        elif any(
            value is not None and not isinstance(value, bool)
            for value in (
                entry_allowed,
                apex_detected,
                exit_detected,
            )
        ):
            reset_reason = "invalid_evidence_reset"

        if reset_reason is not None:
            self._clear_route_state()
            self._last_frame_sequence = frame if valid_frame else None
            return self._make_observation(
                frame if valid_frame else -1,
                reset_reason,
                True,
            )

        self._last_frame_sequence = frame
        if self._phase != PHASE_IDLE:
            strong_sign = (
                self._sign(steering)
                if abs(steering) >= self.config.entry_threshold_rad
                else 0
            )
            if strong_sign and strong_sign != self._turn_sign:
                self._clear_route_state()
                self._start_turn_confirmation(strong_sign, frame)
                return self._make_observation(
                    frame,
                    "turn_sign_change_reset",
                    True,
                )

        if self._phase == PHASE_IDLE:
            reason = self._observe_idle(
                frame,
                steering,
                entry_allowed,
            )
        else:
            reason = self._observe_active(
                steering,
                apex_detected,
                exit_detected,
            )
        return self._make_observation(frame, reason, False)

    @staticmethod
    def _move_toward(current, target, maximum_step):
        delta = target - current
        if abs(delta) <= maximum_step:
            return float(target)
        return float(current + math.copysign(maximum_step, delta))

    def _make_decision(
        self,
        observation,
        *,
        candidate_certified,
        committed,
        slew_limited,
        phase_retained,
        reset_occurred,
        reason,
    ):
        decision = CornerRouteDecision(
            frame_sequence=int(observation.frame_sequence),
            observation_token=int(observation.observation_token),
            phase=self._phase,
            turn_sign=int(self._turn_sign),
            phase_frame_count=int(self._phase_frame_count),
            target_residual_rad=float(self._target_residual()),
            applied_residual_rad=float(self._applied_residual_rad),
            candidate_certified=bool(candidate_certified),
            committed=bool(committed),
            residual_active=abs(self._applied_residual_rad) > 1.0e-12,
            slew_limited=bool(slew_limited),
            phase_retained=bool(phase_retained),
            clearance_credit_m=self._effective_clearance_credit_m(),
            clearance_credit_confirmation_count=int(
                self._clearance_credit_confirmation_count
            ),
            clearance_credit_valid=bool(self._clearance_credit_valid),
            clearance_credit_source_frame=int(
                self._clearance_credit_source_frame
            ),
            reset_occurred=bool(reset_occurred),
            reason=str(reason),
        )
        self._last_decision = decision
        return decision

    def _invalid_commit_decision(self, observation, reason):
        self._clear_route_state()
        self._last_commit_identity = None
        if not isinstance(observation, CornerPhaseObservation):
            observation = CornerPhaseObservation(
                frame_sequence=-1,
                observation_token=-1,
                phase=PHASE_IDLE,
                turn_sign=0,
                phase_frame_count=0,
                turn_confirmation_count=0,
                target_residual_rad=0.0,
                candidate_required=False,
                applied_residual_before_commit_rad=0.0,
                clearance_credit_m=0.0,
                clearance_credit_confirmation_count=0,
                clearance_credit_valid=False,
                clearance_credit_source_frame=-1,
                reset_occurred=True,
                reason=reason,
            )
        return self._make_decision(
            observation,
            candidate_certified=False,
            committed=False,
            slew_limited=False,
            phase_retained=False,
            reset_occurred=True,
            reason=reason,
        )

    def commit(
        self,
        observation,
        candidate_certified,
        *,
        candidate_clearance_gain_m=0.0,
        apex_continuation_certified=False,
        evidence_valid=True,
        negative_evidence=False,
        recovery_active=False,
    ):
        """Commit the candidate evaluated for ``observation``.

        A false certification clears the residual immediately while retaining
        the phase.  Invalid or stale certification evidence clears and resets
        the whole commitment.  Repeating the same commit is idempotent only
        when both candidate certification and clearance gain exactly match
        the first commit for that observation.
        """

        if (
            not isinstance(observation, CornerPhaseObservation)
            or self._last_observation is None
            or observation.observation_token
            != self._last_observation.observation_token
            or observation.frame_sequence
            != self._last_observation.frame_sequence
        ):
            return self._invalid_commit_decision(
                observation,
                "stale_observation_reset",
            )
        if (
            not isinstance(evidence_valid, bool)
            or not isinstance(negative_evidence, bool)
            or not isinstance(recovery_active, bool)
            or not isinstance(apex_continuation_certified, bool)
        ):
            return self._invalid_commit_decision(
                observation,
                "invalid_evidence_reset",
            )
        if not evidence_valid:
            return self._invalid_commit_decision(
                observation,
                "invalid_evidence_reset",
            )
        if negative_evidence:
            return self._invalid_commit_decision(
                observation,
                "negative_evidence_reset",
            )
        if recovery_active:
            return self._invalid_commit_decision(
                observation,
                "recovery_reset",
            )
        if not isinstance(candidate_certified, bool):
            return self._invalid_commit_decision(
                observation,
                "invalid_candidate_evidence_reset",
            )
        try:
            clearance_gain = float(candidate_clearance_gain_m)
        except (TypeError, ValueError, OverflowError):
            return self._invalid_commit_decision(
                observation,
                "invalid_candidate_evidence_reset",
            )
        if not math.isfinite(clearance_gain):
            return self._invalid_commit_decision(
                observation,
                "invalid_candidate_evidence_reset",
            )
        continuation_required = bool(
            observation.phase == PHASE_APEX
            and observation.phase_frame_count
            >= self.config.apex_continuation_start_frame
        )

        commit_identity = (
            candidate_certified,
            clearance_gain,
            apex_continuation_certified,
        )
        if self._last_decision is not None:
            if commit_identity == self._last_commit_identity:
                return self._last_decision
            return self._invalid_commit_decision(
                observation,
                "inconsistent_repeated_commit_reset",
            )
        self._last_commit_identity = commit_identity
        if apex_continuation_certified and (
            not continuation_required or not candidate_certified
        ):
            return self._invalid_commit_decision(
                observation,
                "invalid_apex_continuation_reset",
            )
        effective_candidate_certified = bool(
            candidate_certified
            and (
                not continuation_required
                or apex_continuation_certified
            )
        )

        if self._phase == PHASE_IDLE:
            self._applied_residual_rad = 0.0
            self._clear_clearance_credit()
            return self._make_decision(
                observation,
                candidate_certified=False,
                committed=False,
                slew_limited=False,
                phase_retained=True,
                reset_occurred=observation.reset_occurred,
                reason=observation.reason,
            )

        if not effective_candidate_certified:
            self._applied_residual_rad = 0.0
            self._clear_clearance_credit()
            if continuation_required:
                self._begin_phase(PHASE_EXIT)
                return self._make_decision(
                    observation,
                    candidate_certified=False,
                    committed=False,
                    slew_limited=False,
                    phase_retained=False,
                    reset_occurred=False,
                    reason="apex_continuation_rejected",
                )
            return self._make_decision(
                observation,
                candidate_certified=False,
                committed=False,
                slew_limited=False,
                phase_retained=True,
                reset_occurred=False,
                reason="candidate_uncertified",
            )

        target = self._target_residual()
        previous = self._applied_residual_rad
        applied = self._move_toward(
            previous,
            target,
            self.config.residual_slew_per_frame_rad,
        )
        self._applied_residual_rad = applied
        if self._phase == PHASE_ENTRY:
            single_frame_credit = min(
                self.config.clearance_credit_cap_m,
                max(clearance_gain, 0.0),
            )
            if (
                self._clearance_credit_confirmation_count == 0
                or single_frame_credit > self._clearance_credit_m
            ):
                self._clearance_credit_m = single_frame_credit
                self._clearance_credit_source_frame = int(
                    observation.frame_sequence
                )
            self._clearance_credit_confirmation_count += 1
            self._clearance_credit_valid = (
                self._clearance_credit_confirmation_count
                >= self.config.clearance_credit_confirmation_frames
            )
        elif self._phase in (PHASE_EXIT, PHASE_IDLE):
            self._clear_clearance_credit()

        return self._make_decision(
            observation,
            candidate_certified=True,
            committed=True,
            slew_limited=abs(target - previous)
            > self.config.residual_slew_per_frame_rad + 1.0e-12,
            phase_retained=True,
            reset_occurred=False,
            reason="candidate_committed",
        )


__all__ = (
    "CornerPhaseObservation",
    "CornerRouteCommitment",
    "CornerRouteCommitmentConfig",
    "CornerRouteDecision",
    "PHASE_APEX",
    "PHASE_ENTRY",
    "PHASE_EXIT",
    "PHASE_IDLE",
    "PHASES",
    "SameTurnRecoveryReentryLockout",
)
