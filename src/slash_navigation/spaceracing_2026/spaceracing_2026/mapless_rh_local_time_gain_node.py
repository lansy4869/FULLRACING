"""Mapless bounded local time-gain steering around the 79 s MCO baseline.

This node is a separately named performance experiment.  It inherits the
``curve_fast_div2`` controller unchanged, then evaluates five steering arcs
from the *current* raw scan before the inherited speed-schedule divider can
return.  The inherited steering is always candidate zero.

The selector has no map, centreline, global pose, or persistent racing line.
The turn direction must persist across two distinct control frames, and every
non-zero residual must pass a current-scan rollout.  Any obstacle/recovery
mode, invalid evidence, candidate change, or missed compute budget revokes
the residual in the same frame.

The earlier ENTRY-slope latch remains diagnostic shadow evidence only.  A
separate bounded onset latch identifies one narrow, repeatable compound corner
from distinct parent scans: a positive-slope sample below the inherited exit
threshold must be followed by the first outside-gap crossing above it with
stable turn/gap identity, a bounded magnitude jump, and a positive
arm-to-cross secant.  The positive source may survive at most one intervening
sub-threshold, non-decreasing weak-trend frame whose slope stays above a
strict negative floor, but is never moved to that weaker evidence.  A missed
or over-age crossing is sticky for that ENTRY epoch.  This timing latch grants
no steering credit by itself.

The exact-zero straight stitch remains implemented as a default-off
experimental ablation.  A formal 60-second run satisfied every per-frame
certificate but fragmented 145 applied frames into 108 chains and lost
closed-loop progress, so it must not alter the current formal controller.

Recovery also latches the interrupted turn sign outside the phase state.  A
same-sign ENTRY cannot restart until steering either changes direction or
stays below the existing release threshold for three consecutive frames.
This prevents recovery from splitting one compound corner into two unrelated
route commitments without imposing a time-based lockout.

The configurable three-phase EXIT residual remains default-off after a
formal 60-second ablation made the route wider but reduced progress.  The
current experiment instead pulls the existing APEX handoff forward only after
that measured onset and the full minimum ENTRY hold.  Independently, two
distinct latest-only scans must certify a bounded 0.012 rad preview bridge;
candidate steering may change only within the configured slew bound, current
gap width may vary by one bin around the latched identity, and the first
certificate must place the inherited rollout in the strict confined-corner
band.  Each certificate also requires a currently rising steering-magnitude
slope, rejecting a locally similar but already flattening corner later in the
lap.  A second consecutive certificate may use a separately reported, bounded
continuation band, but still has to pass the unchanged fixed and relative
clearance gates.  The exact phase-transition command is certified again at the
full APEX residual.  The original steering-trend trigger remains a fallback.

``/mapless_rh/local_time_gain_state`` is a Float32MultiArray with fields:

0 schema version, 1 control frame sequence, 2 context allowed,
3 selector evaluated, 4 reason code, 5 base steering,
6 proposed steering, 7 schedule-output steering, 8 final published steering,
9 candidate id, 10 residual, 11 gap id, 12 turn-sign confirmation count,
13 residual active, 14 revoked, 15 selectable candidate count,
16 base clearance, 17 selected clearance, 18 base terminal progress,
19 selected terminal progress, 20 previous published steering,
21 scan age ms, 22 selector compute ms, 23 command speed,
24 parent candidate valid, 25 parent recovery active,
26 phase id, 27 turn sign, 28 filtered base-steering magnitude,
29 magnitude slope rad/s, 30 target residual, 31 exact candidate residual,
32 committed residual, 33 phase-frame count, 34 candidate certified,
35 phase-transition reason, 36 retained entry-clearance credit,
37 certified entry-credit sample count, 38 entry credit valid,
39 entry-credit source frame, 40 required candidate clearance,
41 fixed-clearance gate passed, 42 relative-clearance gate passed,
43 phase-benefit gate passed, 44 candidate clearance delta,
45 candidate terminal-progress delta, 46 candidate terminal-yaw delta,
47 predicted inward gain, 48 same-turn re-entry locked,
49 locked turn sign, 50 phase-benefit mode, 51 steering presented to the
parent speed supervisor, 52 APEX speed-evidence decoupling active,
53 strict APEX continuation required, 54 continuation certificate passed,
55 predicted inward/progress ratio, 56 predicted clearance debit,
57 pre-commit APEX phase-frame count, 58 base candidate admissible,
59 filtered-magnitude turn-persistence gate passed,
60 direct ENTRY slope evidence, 61 shadow-only bounded ENTRY slope reuse,
62 ENTRY slope evidence age in distinct frames, 63 source frame,
64 straight-stitch context passed, 65 current certificate passed,
66 consecutive current-certificate count, 67 straight stitch applied,
68 selected underlying scan-evidence sequence, 69 exact parent-gap start bin,
70 exact parent-gap end bin, 71 selected scan is latest-only evidence,
72 source timestamp millisecond high part, 73 source timestamp millisecond
low part, 74 receipt timestamp millisecond high part, 75 receipt timestamp
millisecond low part, 76 distinct open-straight scan count, 77 current scan
passes the open-straight predicate, 78 APEX preview context, 79 current APEX
rollout certificate, 80 certified rising-onset count, 81 preview
authorized the phase handoff all the way to the final command, 82 preview
candidate evaluated, 83 preview candidate residual, 84 preview coarse gap id,
85 preview scan-evidence sequence, 86 preview coarse gap side, 87 preview
coarse gap centre bin, 88 preview coarse gap width bin, 89 preview source
timestamp millisecond high part, 90 source timestamp millisecond low part,
91 preview receipt timestamp millisecond high part, 92 receipt timestamp
millisecond low part, 93 preview selected latest-only evidence, 94 preview
fixed-clearance gate passed, 95 preview relative-clearance gate passed,
96 preview benefit gate passed, 97 onset armed, 98 onset latched,
99 onset source frame, 100 onset crossing frame, 101 onset latch frame,
102 onset age frames, 103 latched gap centre bin, 104 confined-corner gate
passed, 105 absolute preview candidate steering, 106 onset epoch missed,
107 latched gap width bin, 108 current onset gap side, 109 arm-to-cross
secant slope, 110 arm parent-evidence sequence, 111-112 arm source timestamp,
113-114 arm receipt timestamp, 115 crossing parent-evidence sequence,
116-117 crossing source timestamp, 118-119 crossing receipt timestamp,
120 preview-scan handoff age in milliseconds, 121 preview base clearance,
122 preview candidate clearance, 123 preview required clearance,
124 continuation-confined admission.  Timestamp milliseconds are split at
1,000,000 so every published component remains exactly representable in
Float32.

This diagnostic is evidence for the experiment, not a safety certificate.
"""

from collections import deque
import math
import time

import rclpy
from std_msgs.msg import Float32MultiArray

from . import battle_fast2_node as _implementation
from .corner_route_commitment import (
    CornerRouteCommitment,
    CornerRouteCommitmentConfig,
    PHASE_APEX,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_IDLE,
    SameTurnRecoveryReentryLockout,
)
from .local_time_gain import (
    LocalTimeGainConfig,
    evaluate_phase_residual,
    prepare_local_scan,
)
from .mapless_rh_continuous_node import ContinuousMaplessRhNode, _finite_or
from .mapless_rh_highspeed_fresh_node import (
    ConsecutiveEvidenceGate,
    _discard_legacy_print,
    is_proven_open_straight,
    scan_stamp_ns,
)


METHOD_ID = "mapless_rh_local_time_gain_v9"
STATE_TOPIC = "/mapless_rh/local_time_gain_state"
STATE_SCHEMA_VERSION = 16.0

_REASON_CODES = {
    "disabled": 0.0,
    "first_parent_evidence": 1.0,
    "obstacle_mode": 2.0,
    "other_steering_owner": 3.0,
    "recovery_context": 4.0,
    "straight_deadband": 5.0,
    "no_current_gap": 6.0,
    "invalid_scan": 7.0,
    "no_admissible_gain": 8.0,
    "awaiting_confirmation": 9.0,
    "candidate_change": 10.0,
    "applied": 11.0,
    "compute_deadline": 12.0,
    "parent_negative": 13.0,
    "parent_recovery": 14.0,
    "nonfinite_command": 15.0,
    "entry_not_allowed": 16.0,
    "idle_below_entry": 17.0,
    "awaiting_turn_confirmation": 18.0,
    "phase_candidate_uncertified": 19.0,
    "phase_committed": 20.0,
    "phase_base": 21.0,
    "same_turn_reentry_locked": 22.0,
    "apex_continuation_rejected": 23.0,
    "straight_stitch_rejected": 24.0,
    "straight_stitch_awaiting_confirmation": 25.0,
    "straight_stitch_committed": 26.0,
    "scan_stale_at_handoff": 27.0,
    "final_steering_mismatch": 28.0,
}

_PHASE_CODES = {
    PHASE_IDLE: 0.0,
    PHASE_ENTRY: 1.0,
    PHASE_APEX: 2.0,
    PHASE_EXIT: 3.0,
}

_PHASE_REASON_CODES = {
    "idle": 0.0,
    "entry_not_allowed": 1.0,
    "idle_below_entry": 2.0,
    "awaiting_turn_confirmation": 3.0,
    "turn_confirmed_entry": 4.0,
    "entry_hold": 5.0,
    "entry_to_apex": 6.0,
    "entry_to_exit": 7.0,
    "apex_hold": 8.0,
    "apex_to_exit": 9.0,
    "apex_frame_limit_exit": 16.0,
    "exit_hold": 10.0,
    "released_idle": 11.0,
    "turn_sign_change_reset": 12.0,
    "negative_evidence_reset": 13.0,
    "recovery_reset": 14.0,
    "invalid_evidence_reset": 15.0,
    "apex_continuation_rejected": 17.0,
}

_BENEFIT_MODE_CODES = {
    "base": 0.0,
    "entry": 1.0,
    "apex": 2.0,
}


def _parse_residuals_csv(value):
    try:
        return tuple(float(item.strip()) for item in str(value).split(","))
    except (TypeError, ValueError):
        raise ValueError("local_time_gain_residuals_csv is invalid")


class SteeringTrendWindow:
    """Five-frame current-command trend used only to identify corner phase."""

    def __init__(self, window_frames=5, sign_frames=3):
        if (
            isinstance(window_frames, bool)
            or int(window_frames) != window_frames
            or int(window_frames) < 3
        ):
            raise ValueError("window_frames must be an integer >= 3")
        if (
            isinstance(sign_frames, bool)
            or int(sign_frames) != sign_frames
            or int(sign_frames) < 2
            or int(sign_frames) > int(window_frames)
        ):
            raise ValueError("sign_frames is invalid")
        self.window_frames = int(window_frames)
        self.sign_frames = int(sign_frames)
        self._samples = deque(maxlen=self.window_frames)

    def reset(self):
        self._samples.clear()

    @staticmethod
    def _sign(value):
        return 1 if value > 0.0 else (-1 if value < 0.0 else 0)

    def update(self, stamp_ns, steering_rad):
        stamp = int(stamp_ns)
        steering = float(steering_rad)
        if stamp < 0 or not math.isfinite(steering):
            self.reset()
            return 0.0, 0.0, 0, False
        if self._samples and stamp <= self._samples[-1][0]:
            self.reset()
        self._samples.append((stamp, abs(steering), self._sign(steering)))
        filtered = sum(item[1] for item in self._samples) / len(
            self._samples
        )
        ready = len(self._samples) == self.window_frames
        slope = 0.0
        if ready:
            split = max(self.window_frames // 2, 1)
            early = tuple(self._samples)[:split]
            late = tuple(self._samples)[-split:]
            early_value = sum(item[1] for item in early) / len(early)
            late_value = sum(item[1] for item in late) / len(late)
            early_stamp = sum(item[0] for item in early) / len(early)
            late_stamp = sum(item[0] for item in late) / len(late)
            dt_s = (late_stamp - early_stamp) * 1.0e-9
            if dt_s > 1.0e-6:
                slope = (late_value - early_value) / dt_s
        signs = tuple(item[2] for item in self._samples)[
            -self.sign_frames:
        ]
        stable_sign = (
            signs[0]
            if len(signs) == self.sign_frames
            and signs[0] != 0
            and all(value == signs[0] for value in signs)
            else 0
        )
        return float(filtered), float(slope), int(stable_sign), ready


class BoundedEntryApproachLatch:
    """Reuse only recent positive turn-approach evidence.

    This latch never certifies a route candidate.  It only bridges the
    one- or two-frame offset between a rising-steering slope and the current
    magnitude crossing the ENTRY threshold.  Current context, steering sign,
    threshold magnitude, scan rollout, and route commitment remain mandatory.
    """

    def __init__(self, hold_frames=2):
        if (
            isinstance(hold_frames, bool)
            or int(hold_frames) != hold_frames
            or int(hold_frames) < 1
        ):
            raise ValueError("hold_frames must be a positive integer")
        self.hold_frames = int(hold_frames)
        self.reset()

    def reset(self):
        self._evidence_frame = None
        self._turn_sign = 0
        self._last_frame = None

    def update(
        self,
        frame_sequence,
        turn_sign,
        *,
        direct_evidence,
        negative_evidence=False,
    ):
        try:
            frame = int(frame_sequence)
            sign = int(turn_sign)
        except (TypeError, ValueError, OverflowError):
            self.reset()
            return False, False, 0
        valid = bool(
            not isinstance(frame_sequence, bool)
            and frame == frame_sequence
            and frame >= 0
            and not isinstance(turn_sign, bool)
            and sign == turn_sign
            and sign in (-1, 1)
            and isinstance(direct_evidence, bool)
            and isinstance(negative_evidence, bool)
        )
        if (
            not valid
            or negative_evidence
            or (
                self._last_frame is not None
                and frame != self._last_frame + 1
            )
        ):
            self.reset()
            return False, False, 0
        self._last_frame = frame
        if self._evidence_frame is not None and sign != self._turn_sign:
            self.reset()
            return False, False, 0
        if direct_evidence:
            self._evidence_frame = frame
            self._turn_sign = sign
            return True, False, 0
        if self._evidence_frame is None or sign != self._turn_sign:
            self.reset()
            return False, False, 0
        age = frame - self._evidence_frame
        if age < 1 or age > self.hold_frames:
            self.reset()
            return False, False, 0
        return True, True, int(age)


class BoundedApexOnsetLatch:
    """Latch steering onset without turning it into rollout credit.

    The latch observes the inherited command trend on distinct parent scan
    evidence.  A positive-slope sample below ``threshold_rad`` arms it.  The
    first later sample at or above the threshold must keep a configured
    positive window slope, cross into the outside gap, and have a bounded
    positive secant slope.  An invalid first crossing marks the ENTRY epoch
    missed, so later evidence cannot manufacture a replacement onset.  The
    timing hint never certifies a steering command.
    """

    def __init__(
        self,
        threshold_rad,
        minimum_slope_radps,
        maximum_weak_frames=2,
        maximum_latch_age_frames=8,
        maximum_arm_age_frames=1,
        minimum_arm_hold_slope_radps=0.0,
        minimum_crossing_window_slope_radps=0.0,
        maximum_crossing_jump_rad=None,
    ):
        try:
            threshold = float(threshold_rad)
            minimum_slope = float(minimum_slope_radps)
            weak_frames = int(maximum_weak_frames)
            maximum_age = int(maximum_latch_age_frames)
            maximum_arm_age = int(maximum_arm_age_frames)
            minimum_arm_hold_slope = float(
                minimum_arm_hold_slope_radps
            )
            minimum_crossing_window_slope = float(
                minimum_crossing_window_slope_radps
            )
            crossing_jump = (
                float(maximum_crossing_jump_rad)
                if maximum_crossing_jump_rad is not None
                else math.inf
            )
        except (TypeError, ValueError, OverflowError):
            raise ValueError("APEX-onset latch limits are invalid")
        if (
            isinstance(maximum_weak_frames, bool)
            or weak_frames != maximum_weak_frames
            or weak_frames < 0
            or isinstance(maximum_latch_age_frames, bool)
            or maximum_age != maximum_latch_age_frames
            or maximum_age < 1
            or isinstance(maximum_arm_age_frames, bool)
            or maximum_arm_age != maximum_arm_age_frames
            or maximum_arm_age < 1
            or not math.isfinite(minimum_arm_hold_slope)
            or minimum_arm_hold_slope > 0.0
            or not math.isfinite(minimum_crossing_window_slope)
            or minimum_crossing_window_slope < 0.0
            or not math.isfinite(threshold)
            or threshold <= 0.0
            or not math.isfinite(minimum_slope)
            or minimum_slope <= 0.0
            or crossing_jump <= 0.0
            or (
                maximum_crossing_jump_rad is not None
                and not math.isfinite(crossing_jump)
            )
        ):
            raise ValueError("APEX-onset latch limits are invalid")
        self.threshold_rad = threshold
        self.minimum_slope_radps = minimum_slope
        self.maximum_weak_frames = weak_frames
        self.maximum_latch_age_frames = maximum_age
        self.maximum_arm_age_frames = maximum_arm_age
        self.minimum_arm_hold_slope_radps = minimum_arm_hold_slope
        self.minimum_crossing_window_slope_radps = (
            minimum_crossing_window_slope
        )
        self.maximum_crossing_jump_rad = crossing_jump
        self.reset()

    @property
    def armed(self):
        return self._arm_frame is not None

    @property
    def active(self):
        return self._latch_frame is not None

    @property
    def missed(self):
        return self._missed

    @property
    def source_frame(self):
        return -1 if self._arm_frame is None else int(self._arm_frame)

    @property
    def latch_frame(self):
        return -1 if self._latch_frame is None else int(self._latch_frame)

    @property
    def crossing_frame(self):
        return (
            -1
            if self._crossing_frame is None
            else int(self._crossing_frame)
        )

    @property
    def age_frames(self):
        if self._latch_frame is None or self._last_frame is None:
            return 0
        return max(int(self._last_frame - self._latch_frame), 0)

    @property
    def identity(self):
        return self._identity

    @property
    def crossing_slope_radps(self):
        return float(self._crossing_slope_radps)

    @property
    def source_evidence(self):
        return self._arm_evidence

    @property
    def crossing_evidence(self):
        return self._crossing_evidence

    def reset(self):
        was_active = bool(getattr(self, "_latch_frame", None) is not None)
        self._identity = None
        self._arm_frame = None
        self._arm_magnitude = None
        self._arm_stamp_ns = None
        self._arm_evidence = None
        self._crossing_frame = None
        self._crossing_slope_radps = 0.0
        self._crossing_evidence = None
        self._latch_frame = None
        self._last_frame = None
        self._last_evidence = None
        self._weak_frames = 0
        self._missed = False
        return was_active

    def miss(self):
        was_active = self.active
        self._arm_frame = None
        self._arm_magnitude = None
        self._arm_stamp_ns = None
        self._arm_evidence = None
        self._crossing_frame = None
        self._crossing_slope_radps = 0.0
        self._crossing_evidence = None
        self._latch_frame = None
        self._weak_frames = 0
        self._missed = True
        return was_active

    def update(
        self,
        frame_sequence,
        identity,
        evidence_identity,
        magnitude_rad,
        slope_radps,
        *,
        evidence_valid=True,
        negative_evidence=False,
        crossing_allowed=True,
    ):
        try:
            frame = int(frame_sequence)
            resolved_identity = tuple(identity)
            raw_evidence = tuple(evidence_identity)
            evidence = tuple(int(value) for value in raw_evidence)
            magnitude = float(magnitude_rad)
            slope = float(slope_radps)
        except (TypeError, ValueError, OverflowError):
            self.miss()
            return False
        valid = bool(
            not isinstance(frame_sequence, bool)
            and frame == frame_sequence
            and frame >= 0
            and resolved_identity
            and len(evidence) == 3
            and all(
                not isinstance(raw, bool) and integer == raw
                for raw, integer in zip(raw_evidence, evidence)
            )
            and all(value > 0 for value in evidence)
            and math.isfinite(magnitude)
            and magnitude >= 0.0
            and math.isfinite(slope)
            and isinstance(evidence_valid, bool)
            and isinstance(negative_evidence, bool)
            and isinstance(crossing_allowed, bool)
            and evidence_valid
            and not negative_evidence
        )
        if (
            not valid
            or (
                self._last_frame is not None
                and frame != self._last_frame + 1
            )
        ):
            self.miss()
            return False
        if self.missed:
            self._last_frame = frame
            return False
        if (
            self._identity is not None
            and resolved_identity != self._identity
        ):
            if self.armed or self.active:
                self.miss()
                self._last_frame = frame
                return False
            self._last_evidence = None
            self._weak_frames = 0

        self._last_frame = frame
        self._identity = resolved_identity
        if (
            self.armed
            and not self.active
            and frame - self._arm_frame > self.maximum_arm_age_frames
        ):
            self.miss()
            return False
        if self.active:
            if (
                frame - self._latch_frame
                > self.maximum_latch_age_frames
                or magnitude < self.threshold_rad
                or slope < 0.0
                or not crossing_allowed
            ):
                self.miss()
                return False
            if evidence == self._last_evidence:
                if self._weak_frames >= self.maximum_weak_frames:
                    self.miss()
                    return False
                self._weak_frames += 1
                return True
            if not all(
                current > previous
                for current, previous in zip(
                    evidence,
                    self._last_evidence,
                )
            ):
                self.miss()
                return False
            self._last_evidence = evidence
            self._weak_frames = 0
            return True

        if self._last_evidence is not None:
            if evidence == self._last_evidence:
                if self._weak_frames >= self.maximum_weak_frames:
                    self.miss()
                    return False
                self._weak_frames += 1
                return False
            if not all(
                current > previous
                for current, previous in zip(
                    evidence,
                    self._last_evidence,
                )
            ):
                self.miss()
                return False
        self._last_evidence = evidence
        self._weak_frames = 0

        if magnitude < self.threshold_rad:
            if slope > 0.0:
                self._arm_frame = frame
                self._arm_magnitude = magnitude
                self._arm_stamp_ns = evidence[2]
                self._arm_evidence = evidence
                self._crossing_frame = None
                self._crossing_evidence = None
                self._weak_frames = 0
                return False
            if self.armed:
                # Keep the last positive, distinct source for one tightly
                # bounded sub-threshold trend wobble.  The weak frame cannot
                # become timing evidence and the source-to-cross secant still
                # spans its full delay.
                if (
                    frame - self._arm_frame
                    < self.maximum_arm_age_frames
                    and slope >= self.minimum_arm_hold_slope_radps
                    and magnitude >= self._arm_magnitude
                ):
                    return False
                self.miss()
                return False
            self._arm_frame = None
            self._arm_magnitude = None
            self._arm_stamp_ns = None
            self._arm_evidence = None
            self._crossing_frame = None
            self._crossing_slope_radps = 0.0
            self._crossing_evidence = None
            self._weak_frames = 0
            return False

        if (
            not self.armed
            or not crossing_allowed
            or slope <= 0.0
            or (
                slope + 1.0e-12
                < self.minimum_crossing_window_slope_radps
            )
            or self._arm_magnitude is None
            or self._arm_stamp_ns is None
        ):
            self.miss()
            return False
        jump = magnitude - self._arm_magnitude
        dt_s = (evidence[2] - self._arm_stamp_ns) * 1.0e-9
        secant_slope = jump / dt_s if dt_s > 0.0 else math.inf
        if (
            jump <= 0.0
            or jump > self.maximum_crossing_jump_rad + 1.0e-12
            or not math.isfinite(secant_slope)
            or secant_slope < self.minimum_slope_radps
        ):
            self.miss()
            return False
        self._crossing_frame = frame
        self._crossing_slope_radps = secant_slope
        self._crossing_evidence = evidence
        self._latch_frame = frame
        self._weak_frames = 0
        return True


class ConsecutiveCurrentCertificateGate:
    """Confirm one fixed candidate using consecutive current certificates.

    ``rising_threshold`` is optional.  When configured, the two-certificate
    chain is an onset certificate: its first distinct scan must be below the
    threshold and its second distinct scan must be at or above it.  A bounded
    duplicate control frame may retain, but never advance, the first scan.
    Additional below-threshold scans roll the first certificate forward.
    """

    def __init__(
        self,
        required=2,
        max_duplicate_holds=0,
        *,
        rising_threshold=None,
        minimum_rising_slope=None,
        maximum_candidate_delta=None,
    ):
        if (
            isinstance(required, bool)
            or int(required) != required
            or int(required) < 2
        ):
            raise ValueError("required must be an integer >= 2")
        if (
            isinstance(max_duplicate_holds, bool)
            or int(max_duplicate_holds) != max_duplicate_holds
            or int(max_duplicate_holds) < 0
        ):
            raise ValueError(
                "max_duplicate_holds must be a nonnegative integer"
            )
        rising_enabled = bool(
            rising_threshold is not None
            or minimum_rising_slope is not None
        )
        if rising_enabled:
            try:
                threshold = float(rising_threshold)
                minimum_slope = float(minimum_rising_slope)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("rising-certificate limits are invalid")
            if (
                int(required) != 2
                or not math.isfinite(threshold)
                or threshold <= 0.0
                or not math.isfinite(minimum_slope)
                or minimum_slope < 0.0
            ):
                raise ValueError("rising-certificate limits are invalid")
        else:
            threshold = None
            minimum_slope = None
        if maximum_candidate_delta is None:
            candidate_delta = None
        else:
            try:
                candidate_delta = float(maximum_candidate_delta)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("maximum_candidate_delta is invalid")
            if (
                not math.isfinite(candidate_delta)
                or candidate_delta <= 0.0
            ):
                raise ValueError("maximum_candidate_delta is invalid")
        self.required = int(required)
        self.max_duplicate_holds = int(max_duplicate_holds)
        self.rising_threshold = threshold
        self.minimum_rising_slope = minimum_slope
        self.maximum_candidate_delta = candidate_delta
        self.reset()

    @property
    def active(self):
        return self._active

    @property
    def count(self):
        return self._count

    def _clear_credit(self):
        was_active = bool(getattr(self, "_active", False))
        self._identity = None
        self._last_evidence = None
        self._last_frame = None
        self._count = 0
        self._active = False
        self._duplicate_hold_count = 0
        self._candidate_value = None
        return was_active

    def reset(self):
        was_active = self._clear_credit()
        self._negative_evidence_floor = None
        return was_active

    def _raise_negative_evidence_floor(self, *identities):
        candidates = [
            tuple(identity)
            for identity in identities
            if identity is not None and len(tuple(identity)) == 3
        ]
        if not candidates:
            return
        if self._negative_evidence_floor is not None:
            candidates.append(self._negative_evidence_floor)
        self._negative_evidence_floor = tuple(
            max(values)
            for values in zip(*candidates)
        )

    def update(
        self,
        frame_sequence,
        identity,
        evidence_identity,
        certified,
        *,
        rising_value=None,
        rising_slope=None,
        candidate_value=None,
    ):
        try:
            frame = int(frame_sequence)
            resolved_identity = tuple(identity)
            raw_evidence = tuple(evidence_identity)
            evidence = tuple(int(value) for value in raw_evidence)
        except (TypeError, ValueError, OverflowError):
            # Malformed scheduling/input data is not positive evidence and
            # must not erase the quarantine raised by an earlier completed
            # negative rollout.
            return False, 0, self._clear_credit()
        valid = bool(
            not isinstance(frame_sequence, bool)
            and frame == frame_sequence
            and frame >= 0
            and resolved_identity
            and len(evidence) == 3
            and all(
                not isinstance(raw, bool) and integer == raw
                for raw, integer in zip(raw_evidence, evidence)
            )
            and all(value > 0 for value in evidence)
            and isinstance(certified, bool)
        )
        rising_enabled = self.rising_threshold is not None
        if rising_enabled:
            try:
                resolved_rising_value = float(rising_value)
                resolved_rising_slope = float(rising_slope)
            except (TypeError, ValueError, OverflowError):
                valid = False
                resolved_rising_value = math.nan
                resolved_rising_slope = math.nan
            valid = bool(
                valid
                and math.isfinite(resolved_rising_value)
                and math.isfinite(resolved_rising_slope)
                and resolved_rising_slope
                >= self.minimum_rising_slope
            )
        else:
            resolved_rising_value = math.nan
            resolved_rising_slope = math.nan
        if self.maximum_candidate_delta is not None:
            try:
                resolved_candidate_value = float(candidate_value)
            except (TypeError, ValueError, OverflowError):
                valid = False
                resolved_candidate_value = math.nan
            valid = bool(
                valid and math.isfinite(resolved_candidate_value)
            )
        else:
            resolved_candidate_value = math.nan
        if not valid:
            return False, 0, self._clear_credit()
        if not certified:
            self._raise_negative_evidence_floor(
                self._last_evidence,
                evidence,
            )
            revoked = self._clear_credit()
            # A completed negative rollout is explicit evidence, not missing
            # scheduling data.  Quarantine it until a strictly newer scan
            # arrives so the same scan cannot later become positive merely
            # because the commanded candidate moved.
            return False, 0, revoked
        if self._negative_evidence_floor is not None:
            if not all(
                current > rejected_floor
                for current, rejected_floor in zip(
                    evidence,
                    self._negative_evidence_floor,
                )
            ):
                return False, 0, self._clear_credit()
            self._negative_evidence_floor = None

        below_rising_threshold = bool(
            not rising_enabled
            or resolved_rising_value < self.rising_threshold
        )
        revoked = False
        if (
            self._last_evidence is not None
            and resolved_identity != self._identity
        ):
            revoked = self.reset()
            if not below_rising_threshold:
                return False, 0, revoked
            self._identity = resolved_identity
            self._last_evidence = evidence
            self._last_frame = frame
            self._count = 1
            self._candidate_value = resolved_candidate_value
            return False, 1, revoked
        if self._last_evidence is not None:
            candidate_continuous = bool(
                self.maximum_candidate_delta is None
                or (
                    self._candidate_value is not None
                    and abs(
                        resolved_candidate_value
                        - self._candidate_value
                    )
                    <= self.maximum_candidate_delta + 1.0e-12
                )
            )
            if not candidate_continuous:
                revoked = self.reset()
                if not below_rising_threshold:
                    return False, 0, revoked
                self._identity = resolved_identity
                self._last_evidence = evidence
                self._last_frame = frame
                self._count = 1
                self._candidate_value = resolved_candidate_value
                return False, 1, revoked
            if evidence == self._last_evidence:
                neutral_hold = bool(
                    not self._active
                    and 0 < self._count < self.required
                    and self._last_frame is not None
                    and frame == self._last_frame + 1
                    and self._duplicate_hold_count
                    < self.max_duplicate_holds
                )
                if neutral_hold:
                    self._last_frame = frame
                    self._duplicate_hold_count += 1
                    # A duplicate scan is scheduling slack, not a new
                    # certificate.  Keep the absolute-steering anchor from
                    # the last distinct scan so duplicates cannot ratchet a
                    # candidate across the continuity bound.
                    return False, self._count, False
                self._raise_negative_evidence_floor(
                    self._last_evidence,
                    evidence,
                )
                return False, 0, self._clear_credit()
            if not all(
                current > previous
                for current, previous in zip(
                    evidence,
                    self._last_evidence,
                )
            ):
                self._raise_negative_evidence_floor(
                    self._last_evidence,
                    evidence,
                )
                return False, 0, self._clear_credit()

        consecutive = bool(
            self._last_frame is not None
            and frame == self._last_frame + 1
            and resolved_identity == self._identity
        )
        if not consecutive:
            revoked = self.reset()
            if not below_rising_threshold:
                return False, 0, revoked
            self._identity = resolved_identity
            self._last_evidence = evidence
            self._last_frame = frame
            self._count = 1
            self._candidate_value = resolved_candidate_value
            return False, 1, revoked

        self._last_frame = frame
        self._last_evidence = evidence
        self._duplicate_hold_count = 0
        self._candidate_value = resolved_candidate_value
        if rising_enabled and below_rising_threshold:
            # Keep exactly one latest pre-onset certificate.  A sequence of
            # open, rising scans below the threshold is not itself an onset.
            self._count = 1
            self._active = False
            return False, 1, revoked
        self._count = min(self._count + 1, self.required)
        self._active = self._count >= self.required
        return self._active, self._count, revoked


class ConsecutiveRouteGate:
    """Confirm one candidate/gap identity on distinct control frames."""

    def __init__(self, required=2):
        if isinstance(required, bool) or int(required) != required:
            raise ValueError("required must be an integer")
        if int(required) < 1:
            raise ValueError("required must be positive")
        self.required = int(required)
        self.pending_identity = None
        self.pending_count = 0
        self.last_frame_sequence = None
        self.active_identity = None

    def reset(self):
        was_active = self.active_identity is not None
        self.pending_identity = None
        self.pending_count = 0
        self.last_frame_sequence = None
        self.active_identity = None
        return was_active

    def update(self, identity, frame_sequence):
        frame = int(frame_sequence)
        resolved = tuple(identity)
        if self.active_identity == resolved:
            return True, "active"
        if self.active_identity is not None:
            self.reset()
            self.pending_identity = resolved
            self.pending_count = 1
            self.last_frame_sequence = frame
            return False, "candidate_change"
        if self.pending_identity != resolved:
            self.pending_identity = resolved
            self.pending_count = 1
            self.last_frame_sequence = frame
            return False, "candidate_change"
        if self.last_frame_sequence != frame:
            self.pending_count += 1
            self.last_frame_sequence = frame
        if self.pending_count >= self.required:
            self.active_identity = resolved
            return True, "confirmed"
        return False, "awaiting_confirmation"


class LocalTimeGainMaplessRhNode(ContinuousMaplessRhNode):
    """Apply a confirmed residual before the v8 speed schedule."""

    def __init__(self):
        self._route_frame_sequence = 0
        self._route_callback_receipt_ns = 0
        self._route_gap_snapshot = None
        self._route_pending_state = None
        self._last_route_published_steering = None
        self._last_route_published_stamp_ns = None
        self._last_parent_candidate_valid = False
        self._last_parent_recovery_active = False
        self._route_commitment = None
        self._route_trend = None
        self._entry_approach_latch = None
        self._apex_onset_latch = None
        self._apex_preview_gate = None
        self._apex_preview_evidence_identity = None
        self._apex_preview_evidence_sequence = 0
        self._straight_stitch_gate = None
        self._straight_stitch_open_gate = None
        self._reentry_lockout = None
        self.local_time_gain_applied_count = 0
        self.local_time_gain_revoked_count = 0
        self.local_time_gain_apex_preview_count = 0
        super().__init__()

        self.declare_parameter("local_time_gain_enabled", True)
        self.declare_parameter(
            "local_time_gain_apex_speed_decoupling_enabled",
            True,
        )
        self.declare_parameter(
            "local_time_gain_residuals_csv",
            "0.0,0.035,-0.035,0.070,-0.070",
        )
        self.declare_parameter("local_time_gain_prediction_horizon_s", 0.90)
        self.declare_parameter("local_time_gain_prediction_dt_s", 0.05)
        self.declare_parameter("local_time_gain_control_delay_s", 0.10)
        self.declare_parameter("local_time_gain_maximum_scan_age_s", 0.05)
        self.declare_parameter("local_time_gain_compute_budget_ms", 5.0)
        self.declare_parameter("local_time_gain_confirm_scans", 2)
        self.declare_parameter(
            "local_time_gain_straight_stitch_enabled",
            False,
        )
        self.declare_parameter(
            "local_time_gain_straight_stitch_admission_rad",
            0.0175,
        )
        self.declare_parameter(
            "local_time_gain_straight_stitch_hold_rad",
            0.0175,
        )
        self.declare_parameter(
            "local_time_gain_straight_stitch_filtered_rad",
            0.020,
        )
        self.declare_parameter(
            "local_time_gain_straight_stitch_maximum_slope_radps",
            0.25,
        )
        self.declare_parameter(
            "local_time_gain_straight_stitch_confirm_frames",
            2,
        )
        self.declare_parameter(
            "local_time_gain_straight_stitch_open_confirm_frames",
            3,
        )
        self.declare_parameter(
            "local_time_gain_minimum_abs_base_steering_rad",
            0.060,
        )
        self.declare_parameter("local_time_gain_wheelbase_m", 0.25)
        self.declare_parameter("local_time_gain_vehicle_length_m", 0.55)
        self.declare_parameter("local_time_gain_vehicle_width_m", 0.293)
        self.declare_parameter("local_time_gain_laser_x_offset_m", 0.12)
        self.declare_parameter("local_time_gain_minimum_clearance_m", 0.05)
        self.declare_parameter(
            "local_time_gain_clearance_comparison_tolerance_m",
            1.0e-9,
        )
        self.declare_parameter(
            "local_time_gain_minimum_forward_progress_gain_m",
            0.002,
        )
        self.declare_parameter(
            "local_time_gain_minimum_curvature_continuity_gain_inv_m",
            0.02,
        )
        self.declare_parameter(
            "local_time_gain_minimum_time_gain_score_s",
            0.001,
        )
        self.declare_parameter(
            "local_time_gain_curvature_time_weight_s_m",
            0.010,
        )
        self.declare_parameter(
            "local_time_gain_residual_penalty_s_per_rad",
            0.020,
        )
        self.declare_parameter(
            "local_time_gain_curvature_transition_weight",
            0.50,
        )
        self.declare_parameter("local_time_gain_minimum_speed_mps", 0.10)
        self.declare_parameter("local_time_gain_range_roi_m", 6.0)
        self.declare_parameter("local_time_gain_roi_half_angle_rad", 2.40)
        self.declare_parameter("local_time_gain_minimum_informed_beams", 20)
        self.declare_parameter("local_time_gain_maximum_scan_points", 360)
        self.declare_parameter("local_time_gain_phase_entry_rad", 0.080)
        self.declare_parameter("local_time_gain_phase_apex_rad", 0.140)
        self.declare_parameter("local_time_gain_phase_exit_rad", 0.100)
        self.declare_parameter("local_time_gain_phase_release_rad", 0.055)
        self.declare_parameter(
            "local_time_gain_phase_entry_slope_radps",
            0.120,
        )
        self.declare_parameter(
            "local_time_gain_phase_entry_slope_latch_frames",
            2,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_slope_radps",
            0.080,
        )
        self.declare_parameter(
            "local_time_gain_phase_exit_slope_radps",
            -0.120,
        )
        self.declare_parameter(
            "local_time_gain_phase_minimum_entry_frames",
            6,
        )
        self.declare_parameter(
            "local_time_gain_phase_minimum_apex_frames",
            3,
        )
        self.declare_parameter(
            "local_time_gain_phase_maximum_apex_frames",
            7,
        )
        self.declare_parameter(
            "local_time_gain_phase_minimum_exit_frames",
            2,
        )
        self.declare_parameter(
            "local_time_gain_phase_residual_target_rad",
            0.035,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_residual_target_rad",
            0.0175,
        )
        self.declare_parameter(
            "local_time_gain_phase_exit_residual_target_rad",
            0.0,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_enabled",
            True,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_residual_target_rad",
            0.012,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_confirm_scans",
            2,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "minimum_certificate_slope_radps",
            0.08,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "minimum_crossing_window_slope_radps",
            0.10,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "maximum_arm_age_frames",
            2,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "minimum_arm_hold_slope_radps",
            -0.030,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "maximum_gap_width_bin",
            4,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "maximum_base_clearance_m",
            0.32,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "maximum_continuation_base_clearance_m",
            0.34,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "maximum_crossing_jump_rad",
            0.006,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_preview_"
            "maximum_entry_phase_frame",
            9,
        )
        self.declare_parameter(
            "local_time_gain_phase_residual_slew_per_frame_rad",
            0.0175,
        )
        self.declare_parameter(
            "local_time_gain_phase_clearance_credit_cap_m",
            0.035,
        )
        self.declare_parameter(
            "local_time_gain_phase_clearance_credit_"
            "confirmation_frames",
            2,
        )
        self.declare_parameter(
            "local_time_gain_phase_trend_window_frames",
            5,
        )
        self.declare_parameter(
            "local_time_gain_phase_sign_frames",
            3,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_continuation_start_frame",
            5,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_continuation_"
            "minimum_inward_progress_ratio",
            0.94,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_continuation_"
            "maximum_clearance_debit_m",
            0.018,
        )
        self.declare_parameter(
            "local_time_gain_phase_apex_continuation_"
            "minimum_filtered_magnitude_ratio",
            0.90,
        )
        self.declare_parameter("local_time_gain_state_topic", STATE_TOPIC)

        self.local_time_gain_enabled = bool(
            self.get_parameter("local_time_gain_enabled").value
        )
        self.local_time_gain_apex_speed_decoupling_enabled = bool(
            self.get_parameter(
                "local_time_gain_apex_speed_decoupling_enabled"
            ).value
        )
        self.local_time_gain_compute_budget_ms = float(
            self.get_parameter("local_time_gain_compute_budget_ms").value
        )
        if (
            not math.isfinite(self.local_time_gain_compute_budget_ms)
            or self.local_time_gain_compute_budget_ms <= 0.0
        ):
            raise ValueError(
                "local_time_gain_compute_budget_ms must be positive"
            )
        self.local_time_gain_phase_apex_preview_enabled = bool(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_enabled"
            ).value
        )
        self.local_time_gain_apex_preview_residual_target_rad = float(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_residual_target_rad"
            ).value
        )
        apex_preview_confirm_scans = int(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_confirm_scans"
            ).value
        )
        self.local_time_gain_apex_preview_min_certificate_slope_radps = (
            float(
                self.get_parameter(
                    "local_time_gain_phase_apex_preview_"
                    "minimum_certificate_slope_radps"
                ).value
            )
        )
        apex_preview_minimum_crossing_window_slope_radps = float(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_"
                "minimum_crossing_window_slope_radps"
            ).value
        )
        apex_preview_maximum_arm_age_frames = int(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_"
                "maximum_arm_age_frames"
            ).value
        )
        apex_preview_minimum_arm_hold_slope_radps = float(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_"
                "minimum_arm_hold_slope_radps"
            ).value
        )
        self.local_time_gain_apex_preview_max_gap_width_bin = int(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_"
                "maximum_gap_width_bin"
            ).value
        )
        self.local_time_gain_apex_preview_max_base_clearance_m = (
            float(
                self.get_parameter(
                    "local_time_gain_phase_apex_preview_"
                    "maximum_base_clearance_m"
                ).value
            )
        )
        self.local_time_gain_apex_preview_max_continuation_clearance_m = (
            float(
                self.get_parameter(
                    "local_time_gain_phase_apex_preview_"
                    "maximum_continuation_base_clearance_m"
                ).value
            )
        )
        self.local_time_gain_apex_preview_max_crossing_jump_rad = (
            float(
                self.get_parameter(
                    "local_time_gain_phase_apex_preview_"
                    "maximum_crossing_jump_rad"
                ).value
            )
        )
        self.local_time_gain_apex_preview_max_entry_phase_frame = int(
            self.get_parameter(
                "local_time_gain_phase_apex_preview_"
                "maximum_entry_phase_frame"
            ).value
        )
        if (
            apex_preview_confirm_scans != 2
            or apex_preview_maximum_arm_age_frames != 2
            or not math.isfinite(
                self.local_time_gain_apex_preview_min_certificate_slope_radps
            )
            or (
                self.local_time_gain_apex_preview_min_certificate_slope_radps
                < 0.0
            )
            or not math.isfinite(
                apex_preview_minimum_crossing_window_slope_radps
            )
            or apex_preview_minimum_crossing_window_slope_radps < 0.0
            or not math.isfinite(
                apex_preview_minimum_arm_hold_slope_radps
            )
            or abs(
                apex_preview_minimum_arm_hold_slope_radps + 0.030
            )
            > 1.0e-12
            or self.local_time_gain_apex_preview_max_gap_width_bin < 1
            or self.local_time_gain_apex_preview_max_entry_phase_frame < 1
            or not math.isfinite(
                self.local_time_gain_apex_preview_residual_target_rad
            )
            or self.local_time_gain_apex_preview_residual_target_rad <= 0.0
            or not math.isfinite(
                self.local_time_gain_apex_preview_max_base_clearance_m
            )
            or (
                self.local_time_gain_apex_preview_max_base_clearance_m
                <= 0.0
            )
            or not math.isfinite(
                self.local_time_gain_apex_preview_max_continuation_clearance_m
            )
            or (
                self.local_time_gain_apex_preview_max_continuation_clearance_m
                < self.local_time_gain_apex_preview_max_base_clearance_m
            )
            or not math.isfinite(
                self.local_time_gain_apex_preview_max_crossing_jump_rad
            )
            or (
                self.local_time_gain_apex_preview_max_crossing_jump_rad
                <= 0.0
            )
        ):
            raise ValueError("local time-gain APEX preview limits are invalid")
        self._apex_preview_gate = None
        self.local_time_gain_straight_stitch_enabled = bool(
            self.get_parameter(
                "local_time_gain_straight_stitch_enabled"
            ).value
        )
        self.local_time_gain_straight_stitch_admission_rad = float(
            self.get_parameter(
                "local_time_gain_straight_stitch_admission_rad"
            ).value
        )
        self.local_time_gain_straight_stitch_hold_rad = float(
            self.get_parameter(
                "local_time_gain_straight_stitch_hold_rad"
            ).value
        )
        self.local_time_gain_straight_stitch_filtered_rad = float(
            self.get_parameter(
                "local_time_gain_straight_stitch_filtered_rad"
            ).value
        )
        self.local_time_gain_straight_stitch_maximum_slope_radps = float(
            self.get_parameter(
                "local_time_gain_straight_stitch_maximum_slope_radps"
            ).value
        )
        straight_stitch_limits = (
            self.local_time_gain_straight_stitch_admission_rad,
            self.local_time_gain_straight_stitch_hold_rad,
            self.local_time_gain_straight_stitch_filtered_rad,
            self.local_time_gain_straight_stitch_maximum_slope_radps,
        )
        if (
            any(
                not math.isfinite(value) or value <= 0.0
                for value in straight_stitch_limits
            )
            or self.local_time_gain_straight_stitch_admission_rad
            > self.local_time_gain_straight_stitch_hold_rad
        ):
            raise ValueError(
                "local time-gain straight-stitch limits are invalid"
            )
        self._straight_stitch_gate = ConsecutiveCurrentCertificateGate(
            int(
                self.get_parameter(
                    "local_time_gain_straight_stitch_confirm_frames"
                ).value
            )
        )
        self._straight_stitch_open_gate = ConsecutiveEvidenceGate(
            int(
                self.get_parameter(
                    "local_time_gain_straight_stitch_open_confirm_frames"
                ).value
            )
        )
        self.local_time_gain_minimum_abs_base_steering_rad = float(
            self.get_parameter(
                "local_time_gain_minimum_abs_base_steering_rad"
            ).value
        )
        if (
            not math.isfinite(
                self.local_time_gain_minimum_abs_base_steering_rad
            )
            or self.local_time_gain_minimum_abs_base_steering_rad < 0.0
        ):
            raise ValueError(
                "local_time_gain_minimum_abs_base_steering_rad is invalid"
            )

        maximum_steering = (
            self.command_steering_limit
            if self.command_steering_limit > 0.0
            else math.pi / 4.0
        )
        self.local_time_gain_config = LocalTimeGainConfig(
            wheelbase_m=float(
                self.get_parameter("local_time_gain_wheelbase_m").value
            ),
            vehicle_length_m=float(
                self.get_parameter("local_time_gain_vehicle_length_m").value
            ),
            vehicle_width_m=float(
                self.get_parameter("local_time_gain_vehicle_width_m").value
            ),
            laser_x_offset_m=float(
                self.get_parameter("local_time_gain_laser_x_offset_m").value
            ),
            prediction_horizon_s=float(
                self.get_parameter(
                    "local_time_gain_prediction_horizon_s"
                ).value
            ),
            prediction_dt_s=float(
                self.get_parameter("local_time_gain_prediction_dt_s").value
            ),
            control_delay_s=float(
                self.get_parameter("local_time_gain_control_delay_s").value
            ),
            maximum_scan_age_s=float(
                self.get_parameter(
                    "local_time_gain_maximum_scan_age_s"
                ).value
            ),
            maximum_steering_rad=float(maximum_steering),
            minimum_clearance_m=float(
                self.get_parameter(
                    "local_time_gain_minimum_clearance_m"
                ).value
            ),
            clearance_comparison_tolerance_m=float(
                self.get_parameter(
                    "local_time_gain_clearance_comparison_tolerance_m"
                ).value
            ),
            minimum_forward_progress_gain_m=float(
                self.get_parameter(
                    "local_time_gain_minimum_forward_progress_gain_m"
                ).value
            ),
            minimum_curvature_continuity_gain_inv_m=float(
                self.get_parameter(
                    "local_time_gain_minimum_curvature_continuity_gain_inv_m"
                ).value
            ),
            minimum_time_gain_score_s=float(
                self.get_parameter(
                    "local_time_gain_minimum_time_gain_score_s"
                ).value
            ),
            curvature_time_weight_s_m=float(
                self.get_parameter(
                    "local_time_gain_curvature_time_weight_s_m"
                ).value
            ),
            residual_penalty_s_per_rad=float(
                self.get_parameter(
                    "local_time_gain_residual_penalty_s_per_rad"
                ).value
            ),
            curvature_transition_weight=float(
                self.get_parameter(
                    "local_time_gain_curvature_transition_weight"
                ).value
            ),
            minimum_speed_mps=float(
                self.get_parameter("local_time_gain_minimum_speed_mps").value
            ),
            range_roi_m=float(
                self.get_parameter("local_time_gain_range_roi_m").value
            ),
            roi_half_angle_rad=float(
                self.get_parameter(
                    "local_time_gain_roi_half_angle_rad"
                ).value
            ),
            minimum_informed_beams=int(
                self.get_parameter(
                    "local_time_gain_minimum_informed_beams"
                ).value
            ),
            maximum_scan_points=int(
                self.get_parameter(
                    "local_time_gain_maximum_scan_points"
                ).value
            ),
            residuals_rad=_parse_residuals_csv(
                self.get_parameter(
                    "local_time_gain_residuals_csv"
                ).value
            ),
        )
        turn_confirmation_frames = int(
            self.get_parameter(
                "local_time_gain_confirm_scans"
            ).value
        )
        self.local_time_gain_phase_entry_slope_radps = float(
            self.get_parameter(
                "local_time_gain_phase_entry_slope_radps"
            ).value
        )
        self.local_time_gain_phase_apex_slope_radps = float(
            self.get_parameter(
                "local_time_gain_phase_apex_slope_radps"
            ).value
        )
        self.local_time_gain_phase_exit_slope_radps = float(
            self.get_parameter(
                "local_time_gain_phase_exit_slope_radps"
            ).value
        )
        slopes = (
            self.local_time_gain_phase_entry_slope_radps,
            self.local_time_gain_phase_apex_slope_radps,
            self.local_time_gain_phase_exit_slope_radps,
        )
        if (
            any(not math.isfinite(value) for value in slopes)
            or self.local_time_gain_phase_entry_slope_radps <= 0.0
            or self.local_time_gain_phase_apex_slope_radps < 0.0
            or self.local_time_gain_phase_exit_slope_radps >= 0.0
        ):
            raise ValueError("local time-gain phase slopes are invalid")
        entry_slope_latch_frames = int(
            self.get_parameter(
                "local_time_gain_phase_entry_slope_latch_frames"
            ).value
        )
        if entry_slope_latch_frames != 2:
            raise ValueError(
                "local time-gain ENTRY slope latch must hold exactly 2 frames"
            )
        self._entry_approach_latch = BoundedEntryApproachLatch(
            entry_slope_latch_frames
        )
        phase_config = CornerRouteCommitmentConfig(
            turn_confirmation_frames=turn_confirmation_frames,
            entry_threshold_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_entry_rad"
                ).value
            ),
            apex_threshold_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_apex_rad"
                ).value
            ),
            exit_threshold_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_exit_rad"
                ).value
            ),
            release_threshold_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_release_rad"
                ).value
            ),
            minimum_entry_frames=int(
                self.get_parameter(
                    "local_time_gain_phase_minimum_entry_frames"
                ).value
            ),
            minimum_apex_frames=int(
                self.get_parameter(
                    "local_time_gain_phase_minimum_apex_frames"
                ).value
            ),
            maximum_apex_frames=int(
                self.get_parameter(
                    "local_time_gain_phase_maximum_apex_frames"
                ).value
            ),
            apex_continuation_start_frame=int(
                self.get_parameter(
                    "local_time_gain_phase_apex_continuation_start_frame"
                ).value
            ),
            minimum_exit_frames=int(
                self.get_parameter(
                    "local_time_gain_phase_minimum_exit_frames"
                ).value
            ),
            residual_target_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_residual_target_rad"
                ).value
            ),
            apex_residual_target_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_apex_residual_target_rad"
                ).value
            ),
            exit_residual_target_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_exit_residual_target_rad"
                ).value
            ),
            residual_slew_per_frame_rad=float(
                self.get_parameter(
                    "local_time_gain_phase_residual_slew_per_frame_rad"
                ).value
            ),
            clearance_credit_cap_m=float(
                self.get_parameter(
                    "local_time_gain_phase_clearance_credit_cap_m"
                ).value
            ),
            clearance_credit_confirmation_frames=int(
                self.get_parameter(
                    "local_time_gain_phase_clearance_credit_"
                    "confirmation_frames"
                ).value
            ),
        )
        if (
            phase_config.apex_threshold_rad
            - phase_config.exit_threshold_rad
            + 1.0e-12
            < phase_config.residual_target_rad
        ):
            raise ValueError(
                "APEX preview onset needs apex-to-exit threshold runway "
                "at least as large as the ENTRY residual target"
            )
        if (
            self.local_time_gain_apex_preview_residual_target_rad
            > phase_config.apex_residual_target_rad
        ):
            raise ValueError(
                "APEX preview bridge cannot exceed the exact APEX residual"
            )
        if (
            self.local_time_gain_apex_preview_max_entry_phase_frame
            < phase_config.minimum_entry_frames
        ):
            raise ValueError(
                "APEX preview timing window must include the minimum "
                "ENTRY hold"
            )
        self._apex_onset_latch = BoundedApexOnsetLatch(
            phase_config.exit_threshold_rad,
            self.local_time_gain_phase_entry_slope_radps,
            maximum_weak_frames=entry_slope_latch_frames,
            maximum_latch_age_frames=(
                phase_config.minimum_entry_frames
                + apex_preview_confirm_scans
            ),
            maximum_arm_age_frames=(
                apex_preview_maximum_arm_age_frames
            ),
            minimum_arm_hold_slope_radps=(
                apex_preview_minimum_arm_hold_slope_radps
            ),
            minimum_crossing_window_slope_radps=(
                apex_preview_minimum_crossing_window_slope_radps
            ),
            maximum_crossing_jump_rad=(
                self.local_time_gain_apex_preview_max_crossing_jump_rad
            ),
        )
        self._apex_preview_gate = ConsecutiveCurrentCertificateGate(
            apex_preview_confirm_scans,
            max_duplicate_holds=1,
            maximum_candidate_delta=(
                phase_config.residual_slew_per_frame_rad
            ),
        )
        self.local_time_gain_phase_apex_continuation_start_frame = (
            phase_config.apex_continuation_start_frame
        )
        self.local_time_gain_phase_apex_continuation_minimum_ratio = float(
            self.get_parameter(
                "local_time_gain_phase_apex_continuation_"
                "minimum_inward_progress_ratio"
            ).value
        )
        self.local_time_gain_phase_apex_continuation_maximum_debit_m = float(
            self.get_parameter(
                "local_time_gain_phase_apex_continuation_"
                "maximum_clearance_debit_m"
            ).value
        )
        self.local_time_gain_apex_minimum_magnitude_ratio = (
            float(
                self.get_parameter(
                    "local_time_gain_phase_apex_continuation_"
                    "minimum_filtered_magnitude_ratio"
                ).value
            )
        )
        if (
            not math.isfinite(
                self.local_time_gain_phase_apex_continuation_minimum_ratio
            )
            or self.local_time_gain_phase_apex_continuation_minimum_ratio
            <= 0.0
            or not math.isfinite(
                self.local_time_gain_phase_apex_continuation_maximum_debit_m
            )
            or self.local_time_gain_phase_apex_continuation_maximum_debit_m
            < 0.0
            or not math.isfinite(
                self.local_time_gain_apex_minimum_magnitude_ratio
            )
            or (
                self.local_time_gain_apex_minimum_magnitude_ratio <= 0.0
            )
            or (
                self.local_time_gain_apex_minimum_magnitude_ratio > 1.0
            )
        ):
            raise ValueError(
                "local time-gain APEX continuation limits are invalid"
            )
        self._route_commitment = CornerRouteCommitment(phase_config)
        sign_frames = int(
            self.get_parameter(
                "local_time_gain_phase_sign_frames"
            ).value
        )
        self._route_trend = SteeringTrendWindow(
            int(
                self.get_parameter(
                    "local_time_gain_phase_trend_window_frames"
                ).value
            ),
            sign_frames,
        )
        self._reentry_lockout = SameTurnRecoveryReentryLockout(
            release_threshold_rad=phase_config.release_threshold_rad,
            release_confirmation_frames=sign_frames,
        )
        state_topic = str(
            self.get_parameter("local_time_gain_state_topic").value
        )
        self.local_time_gain_state_pub = self.create_publisher(
            Float32MultiArray,
            state_topic,
            10,
        )

    def middle_line_callback(self, data):
        self._route_frame_sequence += 1
        self._route_callback_receipt_ns = (
            self.get_clock().now().nanoseconds
        )
        self._route_gap_snapshot = None
        return super().middle_line_callback(data)

    def apply_advisor_candidate_scoring(
        self,
        angle,
        max_dir_index,
        max_dir_num,
        dis_90,
        max_dis,
    ):
        resolved_angle, resolved_index = (
            super().apply_advisor_candidate_scoring(
                angle,
                max_dir_index,
                max_dir_num,
                dis_90,
                max_dis,
            )
        )
        self._route_gap_snapshot = (
            int(self._route_frame_sequence),
            tuple(int(value) for value in max_dir_num),
            int(round(float(resolved_index))),
        )
        return resolved_angle, resolved_index

    @staticmethod
    def _gap_identity(snapshot):
        if snapshot is None:
            return None
        frame, markers, selected_index = snapshot
        if len(markers) == 1:
            boundary = int(markers[0])
            interval = (
                (0, boundary)
                if boundary < 90
                else (boundary, 178)
            )
        elif len(markers) >= 2 and len(markers) % 2 == 0:
            intervals = tuple(
                (int(markers[index]), int(markers[index + 1]))
                for index in range(0, len(markers), 2)
            )
            containing = tuple(
                interval
                for interval in intervals
                if interval[0] <= selected_index <= interval[1]
            )
            if not containing:
                return None
            interval = max(
                containing,
                key=lambda item: item[1] - item[0],
            )
        else:
            return None
        start, end = interval
        if end <= start:
            return None
        centre_bin = int(round((start + end) / 24.0))
        width_bin = int(round((end - start) / 12.0))
        side = (
            -1
            if selected_index < 75
            else (1 if selected_index > 105 else 0)
        )
        signature = (side, centre_bin, width_bin)
        numeric_id = float(
            (side + 1) * 10000 + centre_bin * 100 + width_bin
        )
        return int(frame), signature, numeric_id

    @staticmethod
    def _selected_gap_contains_index(snapshot, target_index):
        """Whether the parent's selected gap contains one target scan bin."""

        selected = LocalTimeGainMaplessRhNode._selected_gap_interval(
            snapshot
        )
        if selected is None:
            return False
        target = int(target_index)
        return bool(selected[0] <= target <= selected[1])

    @staticmethod
    def _selected_gap_interval(snapshot):
        """Return the exact selected parent-gap boundaries."""

        if snapshot is None:
            return None
        _frame, markers, selected_index = snapshot
        if len(markers) == 1:
            boundary = int(markers[0])
            intervals = (
                ((0, boundary),)
                if boundary < 90
                else ((boundary, 178),)
            )
        elif len(markers) >= 2 and len(markers) % 2 == 0:
            intervals = tuple(
                (int(markers[index]), int(markers[index + 1]))
                for index in range(0, len(markers), 2)
            )
        else:
            return None
        containing = tuple(
            interval
            for interval in intervals
            if interval[0] <= int(selected_index) <= interval[1]
        )
        if not containing:
            return None
        return max(
            containing,
            key=lambda item: item[1] - item[0],
        )

    def _other_steering_owner_enabled(self):
        return bool(
            getattr(self, "use_reachability_core", False)
            or getattr(self, "racing_line_enabled", False)
            or getattr(self, "raceline_local_planner_enabled", False)
            or getattr(self, "global_raceline_advisor_enabled", False)
            or getattr(self, "advisor_candidate_scoring_enabled", False)
            or getattr(self, "mpc_advisor_enabled", False)
            or getattr(self, "racing_global_enabled", False)
            or getattr(self, "predictive_shield", None) is not None
            or self.continuous_config.continuity_enabled
        )

    def _revoke_route(self):
        legacy_gate = getattr(self, "local_time_gain_gate", None)
        gate_revoked = (
            legacy_gate.reset() if legacy_gate is not None else False
        )
        phase_revoked = bool(
            self._route_commitment is not None
            and (
                self._route_commitment.phase != PHASE_IDLE
                or abs(self._route_commitment.applied_residual_rad) > 1.0e-12
            )
        )
        if self._route_commitment is not None:
            self._route_commitment.reset()
        if self._route_trend is not None:
            self._route_trend.reset()
        entry_latch = getattr(self, "_entry_approach_latch", None)
        if entry_latch is not None:
            entry_latch.reset()
        onset_latch = getattr(self, "_apex_onset_latch", None)
        if onset_latch is not None:
            onset_latch.reset()
        apex_preview_gate = getattr(self, "_apex_preview_gate", None)
        if apex_preview_gate is not None:
            apex_preview_gate.reset()
        straight_gate = getattr(self, "_straight_stitch_gate", None)
        if straight_gate is not None:
            gate_revoked = straight_gate.reset() or gate_revoked
        straight_open_gate = getattr(
            self,
            "_straight_stitch_open_gate",
            None,
        )
        if straight_open_gate is not None:
            straight_open_gate.reset()
        revoked = bool(gate_revoked or phase_revoked)
        if revoked:
            self.local_time_gain_revoked_count += 1
        return revoked

    def _base_state(self, base_steering, speed, reason, context_allowed):
        return {
            "context_allowed": bool(context_allowed),
            "evaluated": False,
            "reason": str(reason),
            "base_steering": float(base_steering),
            "proposed_steering": float(base_steering),
            "schedule_steering": float(base_steering),
            "candidate_id": 0,
            "residual_rad": 0.0,
            "gap_id": -1.0,
            "confirmation_count": 0,
            "active": False,
            "revoked": False,
            "selectable_count": 0,
            "base_clearance": math.nan,
            "selected_clearance": math.nan,
            "base_progress": math.nan,
            "selected_progress": math.nan,
            "previous_steering": (
                float(self._last_route_published_steering)
                if self._last_route_published_steering is not None
                else float(base_steering)
            ),
            "scan_age_s": math.nan,
            "compute_time_ms": 0.0,
            "speed": float(speed),
            "parent_candidate_valid": self._last_parent_candidate_valid,
            "parent_recovery_active": self._last_parent_recovery_active,
            "phase": PHASE_IDLE,
            "turn_sign": 0,
            "filtered_magnitude": 0.0,
            "magnitude_slope": 0.0,
            "target_residual": 0.0,
            "candidate_residual": 0.0,
            "applied_residual": 0.0,
            "phase_frame_count": 0,
            "candidate_certified": False,
            "clearance_credit": 0.0,
            "clearance_credit_confirmation_count": 0,
            "clearance_credit_valid": False,
            "clearance_credit_source_frame": -1,
            "required_clearance": math.nan,
            "fixed_clearance_gate_passed": False,
            "relative_clearance_gate_passed": False,
            "benefit_gate_passed": False,
            "clearance_delta": math.nan,
            "progress_delta": math.nan,
            "yaw_delta": math.nan,
            "inward_gain": math.nan,
            "benefit_mode": "base",
            "supervisor_steering": float(base_steering),
            "apex_speed_decoupled": False,
            "apex_continuation_required": False,
            "apex_continuation_passed": False,
            "inward_progress_ratio": 0.0,
            "clearance_debit": 0.0,
            "apex_continuation_observation_frame": 0,
            "base_candidate_admissible": False,
            "apex_turn_persistence_passed": False,
            "entry_slope_direct": False,
            "entry_slope_reused": False,
            "entry_slope_evidence_age_frames": 0,
            "entry_slope_evidence_source_frame": -1,
            "straight_stitch_context": False,
            "straight_stitch_candidate_certified": False,
            "straight_stitch_confirmation_count": 0,
            "straight_stitch_active": False,
            "straight_stitch_evidence_sequence": -1,
            "straight_stitch_gap_start": -1,
            "straight_stitch_gap_end": -1,
            "straight_stitch_selected_latest": False,
            "straight_stitch_source_stamp_ns": -1,
            "straight_stitch_receipt_stamp_ns": -1,
            "straight_stitch_open_count": 0,
            "straight_stitch_open_current": False,
            "apex_preview_context": False,
            "apex_preview_current_certified": False,
            "apex_preview_confirmation_count": 0,
            "apex_preview_authorized": False,
            "apex_preview_evaluated": False,
            "apex_preview_residual": 0.0,
            "apex_preview_gap_id": -1.0,
            "apex_preview_evidence_sequence": -1,
            "apex_preview_gap_side": -2,
            "apex_preview_gap_centre": -1,
            "apex_preview_gap_width": -1,
            "apex_preview_source_stamp_ns": -1,
            "apex_preview_receipt_stamp_ns": -1,
            "apex_preview_selected_latest": False,
            "apex_preview_fixed_gate_passed": False,
            "apex_preview_relative_gate_passed": False,
            "apex_preview_benefit_gate_passed": False,
            "apex_onset_armed": False,
            "apex_onset_latched": False,
            "apex_onset_source_frame": -1,
            "apex_onset_crossing_frame": -1,
            "apex_onset_latch_frame": -1,
            "apex_onset_age_frames": 0,
            "apex_onset_identity_centre": -1,
            "apex_preview_confined_gate_passed": False,
            "apex_preview_candidate_steering": float(base_steering),
            "apex_preview_handoff_age_s": -1.0,
            "apex_preview_base_clearance": math.nan,
            "apex_preview_selected_clearance": math.nan,
            "apex_preview_required_clearance": math.nan,
            "apex_preview_continuation_confined": False,
            "apex_onset_missed": False,
            "apex_onset_identity_width": -1,
            "apex_onset_gap_side": -2,
            "apex_onset_crossing_slope": 0.0,
            "apex_onset_source_evidence_sequence": -1,
            "apex_onset_source_stamp_ns": -1,
            "apex_onset_source_receipt_stamp_ns": -1,
            "apex_onset_crossing_evidence_sequence": -1,
            "apex_onset_crossing_source_stamp_ns": -1,
            "apex_onset_crossing_receipt_stamp_ns": -1,
            # Internal lifecycle flags.  They are deliberately not published:
            # field 81 is true only after the exact slew candidate survives
            # the parent and final steering-command handoff.
            "apex_preview_triggered": False,
            "apex_preview_commit_pending": False,
            "phase_reason": "idle",
            "phase_observation": None,
            "reentry_locked": False,
            "reentry_locked_sign": 0,
        }

    @staticmethod
    def _record_clearance_credit_state(state, phase_result):
        state["clearance_credit"] = phase_result.clearance_credit_m
        state["clearance_credit_confirmation_count"] = (
            phase_result.clearance_credit_confirmation_count
        )
        state["clearance_credit_valid"] = (
            phase_result.clearance_credit_valid
        )
        state["clearance_credit_source_frame"] = (
            phase_result.clearance_credit_source_frame
        )

    @staticmethod
    def _clear_entry_slope_state(state):
        state["entry_slope_direct"] = False
        state["entry_slope_reused"] = False
        state["entry_slope_evidence_age_frames"] = 0
        state["entry_slope_evidence_source_frame"] = -1

    @staticmethod
    def _clear_apex_preview_authorization(state):
        """Erase a provisional handoff without hiding attempted evidence."""

        state["apex_preview_confirmation_count"] = 0
        state["apex_preview_authorized"] = False
        state["apex_preview_triggered"] = False
        state["apex_preview_commit_pending"] = False

    def _revoke_apex_preview_evidence(self, state):
        """Atomically revoke timing and rollout credit.

        Parent, phase, deadline, and handoff failures must not leave a timing
        crossing alive after the phase machine or rollout gate has reset.
        The recorded source/crossing fields remain as diagnostic history on
        the failing frame, while all live flags and certificate credit are
        cleared.
        """

        onset_latch = getattr(self, "_apex_onset_latch", None)
        had_onset = bool(
            state["apex_onset_armed"]
            or state["apex_onset_latched"]
            or state["apex_onset_missed"]
            or (
                onset_latch is not None
                and (
                    onset_latch.armed
                    or onset_latch.active
                    or onset_latch.missed
                )
            )
        )
        if onset_latch is not None:
            onset_latch.miss()
        preview_gate = getattr(self, "_apex_preview_gate", None)
        if preview_gate is not None:
            preview_gate.reset()
        self._clear_apex_preview_authorization(state)
        state["apex_onset_armed"] = False
        state["apex_onset_latched"] = False
        state["apex_onset_missed"] = bool(
            had_onset
            or (
                onset_latch is not None
                and onset_latch.missed
            )
        )

    @staticmethod
    def _clear_straight_stitch_state(
        state,
        *,
        preserve_current_evidence=False,
    ):
        if not preserve_current_evidence:
            state["straight_stitch_context"] = False
            state["straight_stitch_candidate_certified"] = False
            state["straight_stitch_evidence_sequence"] = -1
            state["straight_stitch_gap_start"] = -1
            state["straight_stitch_gap_end"] = -1
            state["straight_stitch_selected_latest"] = False
            state["straight_stitch_source_stamp_ns"] = -1
            state["straight_stitch_receipt_stamp_ns"] = -1
            state["straight_stitch_open_count"] = 0
            state["straight_stitch_open_current"] = False
        state["straight_stitch_confirmation_count"] = 0
        state["straight_stitch_active"] = False

    def _record_straight_stitch_revocation(self, state, revoked):
        if not revoked:
            return
        state["revoked"] = True
        self.local_time_gain_revoked_count += 1

    def _rebind_parent_steering_history(
        self,
        actual_steering,
        prior_stamp_ns,
        prior_actual_steering,
    ):
        """Keep parent stability history bound to the command we publish."""

        actual = float(actual_steering)
        current_stamp_ns = self.last_adaptive_stamp_ns
        if prior_stamp_ns is None or current_stamp_ns is None:
            dt_s = 0.01
        else:
            dt_s = float(
                max(
                    0.001,
                    min(
                        (
                            int(current_stamp_ns)
                            - int(prior_stamp_ns)
                        )
                        * 1.0e-9,
                        0.10,
                    ),
                )
            )
        self.last_adaptive_steering = actual
        self.last_adaptive_steering_rate = (
            actual - float(prior_actual_steering)
        ) / dt_s
        self.last_adaptive_target_angle = actual
        self.previous_continuous_steering = actual

    @staticmethod
    def _clear_clearance_credit_state(state):
        state["clearance_credit"] = 0.0
        state["clearance_credit_confirmation_count"] = 0
        state["clearance_credit_valid"] = False
        state["clearance_credit_source_frame"] = -1

    def _prepare_current_scan(
        self,
        data,
        raw_ranges,
        receipt_ns,
    ):
        source_stamp_ns = int(
            getattr(
                self,
                "selected_control_scan_source_stamp_ns",
                scan_stamp_ns(data),
            )
        )
        evidence_receipt_ns = int(
            getattr(
                self,
                "selected_control_scan_receipt_stamp_ns",
                receipt_ns,
            )
        )
        if source_stamp_ns <= 0:
            source_stamp_ns = scan_stamp_ns(data)
        if evidence_receipt_ns <= 0:
            evidence_receipt_ns = int(receipt_ns)
        now_ns = self.get_clock().now().nanoseconds
        scan_age_s = (
            max(
                (int(now_ns) - evidence_receipt_ns) * 1.0e-9,
                0.0,
            )
            if evidence_receipt_ns > 0
            else math.inf
        )
        prepared = prepare_local_scan(
            ranges=raw_ranges,
            angle_min_rad=float(data.angle_min),
            angle_increment_rad=float(data.angle_increment),
            range_min_m=float(data.range_min),
            range_max_m=float(data.range_max),
            source_stamp_ns=source_stamp_ns,
            receipt_age_s=scan_age_s,
            receipt_stamp_ns=evidence_receipt_ns,
            config=self.local_time_gain_config,
        )
        return prepared, float(scan_age_s)

    def _prepare_apex_preview_scan(self):
        """Prepare one immutable sample from the independent latest channel."""

        snapshot = getattr(self, "latest_evidence_snapshot", None)
        if snapshot is None:
            return None, math.inf, 0, 0, 0
        latest, receipt_ns = snapshot
        source_stamp_ns = scan_stamp_ns(latest)
        receipt_ns = int(receipt_ns)
        if source_stamp_ns <= 0 or receipt_ns <= 0:
            return None, math.inf, 0, source_stamp_ns, receipt_ns

        identity = (int(source_stamp_ns), int(receipt_ns))
        if identity != getattr(
            self,
            "_apex_preview_evidence_identity",
            None,
        ):
            self._apex_preview_evidence_sequence = int(
                getattr(
                    self,
                    "_apex_preview_evidence_sequence",
                    0,
                )
            ) + 1
            self._apex_preview_evidence_identity = identity

        now_ns = int(self.get_clock().now().nanoseconds)
        scan_age_s = max(
            (now_ns - receipt_ns) * 1.0e-9,
            0.0,
        )
        prepared = prepare_local_scan(
            # The independent subscription owns the message, but copy the
            # ranges so this proof path cannot observe a later mutation.
            ranges=list(latest.ranges),
            angle_min_rad=float(latest.angle_min),
            angle_increment_rad=float(latest.angle_increment),
            range_min_m=float(latest.range_min),
            range_max_m=float(latest.range_max),
            source_stamp_ns=int(source_stamp_ns),
            receipt_age_s=float(scan_age_s),
            receipt_stamp_ns=receipt_ns,
            config=self.local_time_gain_config,
        )
        return (
            prepared,
            float(scan_age_s),
            int(self._apex_preview_evidence_sequence),
            int(source_stamp_ns),
            int(receipt_ns),
        )

    @staticmethod
    def _record_candidate_evaluation(state, evaluation):
        state["evaluated"] = True
        state["selectable_count"] = 1 if evaluation.admissible else 0
        state["base_clearance"] = evaluation.base_minimum_clearance_m
        state["selected_clearance"] = evaluation.minimum_clearance_m
        state["base_progress"] = evaluation.base_terminal_progress_m
        state["selected_progress"] = evaluation.terminal_progress_m
        state["required_clearance"] = evaluation.required_clearance_m
        state["fixed_clearance_gate_passed"] = (
            evaluation.fixed_clearance_gate_passed
        )
        state["relative_clearance_gate_passed"] = (
            evaluation.relative_clearance_gate_passed
        )
        state["benefit_gate_passed"] = (
            evaluation.benefit_gate_passed
        )
        state["clearance_delta"] = (
            evaluation.minimum_clearance_m
            - evaluation.base_minimum_clearance_m
        )
        state["progress_delta"] = (
            evaluation.terminal_progress_m
            - evaluation.base_terminal_progress_m
        )
        state["yaw_delta"] = (
            evaluation.terminal_yaw_rad
            - evaluation.base_terminal_yaw_rad
        )
        state["inward_gain"] = evaluation.inward_lateral_gain_m
        state["inward_progress_ratio"] = (
            evaluation.inward_progress_ratio
        )
        state["clearance_debit"] = max(
            evaluation.base_minimum_clearance_m
            - evaluation.minimum_clearance_m,
            0.0,
        )
        state["benefit_mode"] = evaluation.benefit_mode
        state["compute_time_ms"] = evaluation.compute_time_ms

    def _try_straight_stitch(
        self,
        data,
        raw_ranges,
        drive_msg,
        state,
        receipt_ns,
        filtered_magnitude,
        magnitude_slope,
        reentry_locked,
    ):
        started_at = time.perf_counter()
        gate = self._straight_stitch_gate
        open_gate = getattr(
            self,
            "_straight_stitch_open_gate",
            None,
        )
        if gate is None or open_gate is None:
            return False
        gap_interval = self._selected_gap_interval(
            self._route_gap_snapshot
        )
        evidence_sequence = int(
            getattr(
                self,
                "selected_control_scan_evidence_sequence",
                0,
            )
        )
        evidence_source_stamp = int(
            getattr(
                self,
                "selected_control_scan_source_stamp_ns",
                0,
            )
        )
        evidence_receipt_stamp = int(
            getattr(
                self,
                "selected_control_scan_receipt_stamp_ns",
                0,
            )
        )
        state["straight_stitch_gap_start"] = (
            int(gap_interval[0]) if gap_interval is not None else -1
        )
        state["straight_stitch_gap_end"] = (
            int(gap_interval[1]) if gap_interval is not None else -1
        )
        state["straight_stitch_selected_latest"] = bool(
            getattr(self, "selected_control_scan_is_latest", False)
        )
        state["straight_stitch_source_stamp_ns"] = evidence_source_stamp
        state["straight_stitch_receipt_stamp_ns"] = evidence_receipt_stamp
        parent_straight_context = bool(
            self.local_time_gain_straight_stitch_enabled
            and self._route_commitment.phase == PHASE_IDLE
            and getattr(self, "GO_STARIGHT", 0) == 1
            and getattr(self, "last_in_straight", False)
            and gap_interval is not None
            and gap_interval[0] <= 90 <= gap_interval[1]
            and evidence_sequence > 0
            and evidence_source_stamp > 0
            and evidence_receipt_stamp > 0
            and not reentry_locked
        )
        open_current = bool(
            parent_straight_context
            and is_proven_open_straight(data)
        )
        open_confirmed = open_gate.update(
            open_current,
            evidence_source_stamp,
        )
        state["straight_stitch_open_count"] = open_gate.count
        state["straight_stitch_open_current"] = open_current
        active_before = gate.active
        steering_limit = (
            self.local_time_gain_straight_stitch_hold_rad
            if active_before
            else self.local_time_gain_straight_stitch_admission_rad
        )
        filtered_limit = (
            self.local_time_gain_straight_stitch_hold_rad
            if active_before
            else self.local_time_gain_straight_stitch_filtered_rad
        )
        context = bool(
            parent_straight_context
            and open_confirmed
            and math.isfinite(float(state["base_steering"]))
            and abs(float(state["base_steering"])) <= steering_limit
            and math.isfinite(float(filtered_magnitude))
            and float(filtered_magnitude) <= filtered_limit
            and math.isfinite(float(magnitude_slope))
            and abs(float(magnitude_slope))
            <= self.local_time_gain_straight_stitch_maximum_slope_radps
            and not reentry_locked
        )
        state["straight_stitch_context"] = context
        if not context:
            self._record_straight_stitch_revocation(
                state,
                gate.reset(),
            )
            return False

        base_steering = float(state["base_steering"])
        exact_residual = -base_steering
        state["candidate_id"] = 3
        state["target_residual"] = exact_residual
        state["candidate_residual"] = exact_residual
        state["proposed_steering"] = 0.0
        prepared, scan_age_s = self._prepare_current_scan(
            data,
            raw_ranges,
            receipt_ns,
        )
        state["scan_age_s"] = scan_age_s
        if prepared is None:
            state["reason"] = "invalid_scan"
            self._record_straight_stitch_revocation(
                state,
                gate.reset(),
            )
            return True

        measured = float(self.current_measured_speed() or 0.0)
        evaluation_speed = max(float(state["speed"]), measured, 0.0)
        previous = (
            float(self._last_route_published_steering)
            if self._last_route_published_steering is not None
            else base_steering
        )
        benefit_mode = (
            "base" if abs(exact_residual) <= 1.0e-12 else "entry"
        )
        evaluation = evaluate_phase_residual(
            prepared,
            base_steering,
            exact_residual,
            evaluation_speed,
            previous_steering_rad=previous,
            require_progress_benefit=benefit_mode == "entry",
            benefit_mode=benefit_mode,
            turn_sign=0,
            relative_clearance_credit_m=0.0,
            config=self.local_time_gain_config,
        )
        self._record_candidate_evaluation(state, evaluation)
        pre_gate_compute_ms = max(
            (time.perf_counter() - started_at) * 1.0e3,
            0.0,
        )
        pre_gate_age_s = max(
            float(prepared.receipt_age_s)
            + pre_gate_compute_ms * 1.0e-3,
            0.0,
        )
        pre_gate_certified = bool(
            evaluation.admissible
            and pre_gate_compute_ms
            <= self.local_time_gain_compute_budget_ms
            and pre_gate_age_s
            <= self.local_time_gain_config.maximum_scan_age_s
        )
        state["straight_stitch_evidence_sequence"] = evidence_sequence
        identity = tuple(gap_interval) + (0,)
        authorized, count, revoked = gate.update(
            self._route_frame_sequence,
            identity,
            (
                evidence_sequence,
                evidence_source_stamp,
                evidence_receipt_stamp,
            ),
            pre_gate_certified,
        )
        total_compute_ms = max(
            (time.perf_counter() - started_at) * 1.0e3,
            0.0,
        )
        handoff_age_s = max(
            float(prepared.receipt_age_s)
            + total_compute_ms * 1.0e-3,
            0.0,
        )
        within_budget = bool(
            total_compute_ms
            <= self.local_time_gain_compute_budget_ms
        )
        fresh_at_handoff = bool(
            handoff_age_s
            <= self.local_time_gain_config.maximum_scan_age_s
        )
        current_certified = bool(
            evaluation.admissible
            and within_budget
            and fresh_at_handoff
        )
        if not current_certified:
            revoked = gate.reset() or revoked
            authorized = False
            count = 0
        state["compute_time_ms"] = total_compute_ms
        state["scan_age_s"] = handoff_age_s
        state["straight_stitch_candidate_certified"] = current_certified
        state["straight_stitch_confirmation_count"] = count
        state["confirmation_count"] = count
        state["candidate_certified"] = current_certified
        self._record_straight_stitch_revocation(state, revoked)
        if not within_budget:
            state["reason"] = "compute_deadline"
            return True
        if not fresh_at_handoff:
            state["reason"] = "scan_stale_at_handoff"
            return True
        if not current_certified:
            state["reason"] = "straight_stitch_rejected"
            return True
        if not authorized:
            state["reason"] = "straight_stitch_awaiting_confirmation"
            return True

        drive_msg.drive.steering_angle = 0.0
        state["reason"] = "straight_stitch_committed"
        state["applied_residual"] = exact_residual
        state["residual_rad"] = exact_residual
        state["active"] = True
        state["straight_stitch_active"] = True
        self.local_time_gain_applied_count += 1
        return True

    def _next_phase_residual(self, observation):
        current = float(
            observation.applied_residual_before_commit_rad
        )
        target = float(observation.target_residual_rad)
        maximum_step = float(
            self._route_commitment.config.residual_slew_per_frame_rad
        )
        delta = target - current
        if abs(delta) <= maximum_step:
            return target
        return current + math.copysign(maximum_step, delta)

    def _select_local_route(self, data, raw_ranges, drive_msg):
        base_steering = float(drive_msg.drive.steering_angle)
        base_speed = float(drive_msg.drive.speed)
        state = self._base_state(
            base_steering,
            base_speed,
            "disabled",
            False,
        )
        if not math.isfinite(base_steering) or not math.isfinite(base_speed):
            state["reason"] = "nonfinite_command"
            state["revoked"] = self._revoke_route()
            return state
        receipt_ns = int(self._route_callback_receipt_ns)
        if receipt_ns <= 0:
            receipt_ns = int(self.get_clock().now().nanoseconds)
        (
            filtered_magnitude,
            magnitude_slope,
            stable_sign,
            trend_ready,
        ) = self._route_trend.update(receipt_ns, base_steering)
        state["filtered_magnitude"] = filtered_magnitude
        state["magnitude_slope"] = magnitude_slope
        reentry_locked = bool(
            self._reentry_lockout is not None
            and self._reentry_lockout.observe(base_steering)
        )
        state["reentry_locked"] = reentry_locked
        state["reentry_locked_sign"] = (
            self._reentry_lockout.blocked_turn_sign
            if self._reentry_lockout is not None
            else 0
        )
        if not self.local_time_gain_enabled:
            state["revoked"] = self._revoke_route()
            return state
        if not self._last_parent_candidate_valid:
            state["reason"] = "first_parent_evidence"
            state["revoked"] = self._revoke_route()
            return state
        obstacle_mode = bool(
            getattr(self, "Follow", False)
            or getattr(self, "chaoche", False)
            or getattr(self, "dynamic_obs", False)
        )
        if obstacle_mode:
            state["reason"] = "obstacle_mode"
            state["revoked"] = self._revoke_route()
            return state
        if self._other_steering_owner_enabled():
            state["reason"] = "other_steering_owner"
            state["revoked"] = self._revoke_route()
            return state
        if self._last_parent_recovery_active:
            state["reason"] = "recovery_context"
            state["revoked"] = self._revoke_route()
            return state

        gap = self._gap_identity(self._route_gap_snapshot)
        if gap is None or gap[0] != self._route_frame_sequence:
            state["reason"] = "no_current_gap"
            state["revoked"] = self._revoke_route()
            return state
        _gap_frame, _gap_signature, gap_id = gap
        selected_gap_interval = self._selected_gap_interval(
            self._route_gap_snapshot
        )
        if selected_gap_interval is None:
            state["reason"] = "no_current_gap"
            state["revoked"] = self._revoke_route()
            return state
        state["context_allowed"] = True
        state["gap_id"] = gap_id
        preview_strict_clearance_ceiling = (
            self.local_time_gain_apex_preview_max_base_clearance_m
        )
        preview_continuation_clearance_ceiling = (
            self.local_time_gain_apex_preview_max_continuation_clearance_m
        )
        base_sign = (
            1 if base_steering > 0.0
            else (-1 if base_steering < 0.0 else 0)
        )
        phase_config = self._route_commitment.config
        direct_entry_slope = bool(
            self._route_commitment.phase == PHASE_IDLE
            and trend_ready
            and magnitude_slope
            >= self.local_time_gain_phase_entry_slope_radps
            and stable_sign == base_sign
            and base_sign != 0
            and not reentry_locked
        )
        negative_entry_slope = bool(
            self._route_commitment.phase != PHASE_IDLE
            or not trend_ready
            or stable_sign != base_sign
            or base_sign == 0
            or reentry_locked
            or not math.isfinite(filtered_magnitude)
            or not math.isfinite(magnitude_slope)
            or magnitude_slope < 0.0
        )
        (
            entry_slope_available,
            entry_slope_reused,
            entry_slope_latch_age,
        ) = self._entry_approach_latch.update(
            self._route_frame_sequence,
            base_sign,
            direct_evidence=direct_entry_slope,
            negative_evidence=negative_entry_slope,
        )
        state["entry_slope_direct"] = bool(
            entry_slope_available and not entry_slope_reused
        )
        state["entry_slope_reused"] = entry_slope_reused
        state["entry_slope_evidence_age_frames"] = entry_slope_latch_age
        state["entry_slope_evidence_source_frame"] = (
            self._route_frame_sequence - entry_slope_latch_age
            if entry_slope_available
            else -1
        )
        if self._try_straight_stitch(
            data,
            raw_ranges,
            drive_msg,
            state,
            receipt_ns,
            filtered_magnitude,
            magnitude_slope,
            reentry_locked,
        ):
            self._route_commitment.reset()
            self._entry_approach_latch.reset()
            onset_latch = getattr(self, "_apex_onset_latch", None)
            if onset_latch is not None:
                onset_latch.reset()
            apex_preview_gate = getattr(
                self,
                "_apex_preview_gate",
                None,
            )
            if apex_preview_gate is not None:
                apex_preview_gate.reset()
            return state
        entry_allowed = bool(
            trend_ready
            and filtered_magnitude >= phase_config.entry_threshold_rad
            and direct_entry_slope
            and stable_sign == base_sign
            and base_sign != 0
            and not reentry_locked
        )
        onset_latch = getattr(self, "_apex_onset_latch", None)
        onset_turn_sign = (
            int(self._route_commitment.turn_sign)
            if self._route_commitment.phase == PHASE_ENTRY
            else int(base_sign)
        )
        current_onset_identity = (
            onset_turn_sign,
            int(_gap_signature[1]),
            int(_gap_signature[2]),
        )
        onset_identity = current_onset_identity
        if onset_latch is not None and onset_latch.active:
            latched_identity = onset_latch.identity
            if (
                latched_identity is not None
                and onset_turn_sign == int(latched_identity[0])
                and int(_gap_signature[1]) == int(latched_identity[1])
                and abs(
                    int(_gap_signature[2])
                    - int(latched_identity[2])
                )
                <= 1
            ):
                onset_identity = latched_identity
        onset_evidence_identity = (
            int(
                getattr(
                    self,
                    "selected_control_scan_evidence_sequence",
                    0,
                )
            ),
            int(
                getattr(
                    self,
                    "selected_control_scan_source_stamp_ns",
                    0,
                )
            ),
            int(
                getattr(
                    self,
                    "selected_control_scan_receipt_stamp_ns",
                    0,
                )
            ),
        )
        onset_context = bool(
            self.local_time_gain_phase_apex_preview_enabled
            and onset_latch is not None
            and trend_ready
            and not reentry_locked
            and onset_turn_sign in (-1, 1)
            and base_sign == onset_turn_sign
            and stable_sign == onset_turn_sign
            and int(_gap_signature[0]) in (0, -onset_turn_sign)
            and int(_gap_signature[2])
            <= self.local_time_gain_apex_preview_max_gap_width_bin
            and self._route_commitment.phase == PHASE_ENTRY
        )
        if onset_context:
            onset_latch.update(
                self._route_frame_sequence,
                onset_identity,
                onset_evidence_identity,
                filtered_magnitude,
                magnitude_slope,
                crossing_allowed=(
                    int(_gap_signature[0]) == -onset_turn_sign
                ),
            )
        elif onset_latch is not None:
            if self._route_commitment.phase == PHASE_ENTRY:
                onset_latch.miss()
            else:
                onset_latch.reset()
        if onset_latch is not None:
            state["apex_onset_armed"] = onset_latch.armed
            state["apex_onset_latched"] = onset_latch.active
            state["apex_onset_missed"] = onset_latch.missed
            state["apex_onset_source_frame"] = onset_latch.source_frame
            state["apex_onset_crossing_frame"] = (
                onset_latch.crossing_frame
            )
            state["apex_onset_latch_frame"] = onset_latch.latch_frame
            state["apex_onset_age_frames"] = onset_latch.age_frames
            if onset_latch.identity is not None:
                state["apex_onset_identity_centre"] = int(
                    onset_latch.identity[1]
                )
                state["apex_onset_identity_width"] = int(
                    onset_latch.identity[2]
                )
            state["apex_onset_gap_side"] = int(_gap_signature[0])
            state["apex_onset_crossing_slope"] = (
                onset_latch.crossing_slope_radps
            )
            if onset_latch.source_evidence is not None:
                (
                    state["apex_onset_source_evidence_sequence"],
                    state["apex_onset_source_stamp_ns"],
                    state["apex_onset_source_receipt_stamp_ns"],
                ) = onset_latch.source_evidence
            if onset_latch.crossing_evidence is not None:
                (
                    state["apex_onset_crossing_evidence_sequence"],
                    state["apex_onset_crossing_source_stamp_ns"],
                    state["apex_onset_crossing_receipt_stamp_ns"],
                ) = onset_latch.crossing_evidence
        phase_compute_started_at = time.perf_counter()
        prepared_preview = None
        preview_triggered = False
        # This is an apex-approach trigger, not a geometric apex estimate.
        # Its job is to start slewing the entry outside-line residual back to
        # the inherited steering before that residual lengthens the corner.
        trend_apex_approach_detected = bool(
            trend_ready
            and filtered_magnitude >= phase_config.exit_threshold_rad
            and (
                filtered_magnitude >= phase_config.apex_threshold_rad
                or magnitude_slope
                <= self.local_time_gain_phase_apex_slope_radps
            )
        )
        preview_gate = getattr(self, "_apex_preview_gate", None)
        preview_turn_sign = int(self._route_commitment.turn_sign)
        preview_residual = float(
            preview_turn_sign
            * self.local_time_gain_apex_preview_residual_target_rad
        )
        preview_context = bool(
            self.local_time_gain_phase_apex_preview_enabled
            and preview_gate is not None
            and not trend_apex_approach_detected
            and self._route_commitment.phase == PHASE_ENTRY
            and self._route_commitment.phase_frame_count
            >= max(phase_config.minimum_entry_frames - 1, 1)
            and self._route_commitment.phase_frame_count
            <= self.local_time_gain_apex_preview_max_entry_phase_frame
            and (
                self._route_commitment.phase_frame_count
                < self.local_time_gain_apex_preview_max_entry_phase_frame
                or preview_gate.count > 0
            )
            and preview_turn_sign in (-1, 1)
            and base_sign == preview_turn_sign
            and stable_sign == preview_turn_sign
            and int(_gap_signature[0]) == -preview_turn_sign
            and int(_gap_signature[2])
            <= self.local_time_gain_apex_preview_max_gap_width_bin
            and trend_ready
            and not reentry_locked
            and onset_latch is not None
            and (onset_latch.armed or onset_latch.active)
        )
        state["apex_preview_context"] = preview_context
        state["apex_preview_residual"] = (
            preview_residual if preview_context else 0.0
        )
        state["apex_preview_gap_id"] = (
            gap_id if preview_context else -1.0
        )
        if preview_context:
            (
                prepared_preview,
                preview_scan_age_s,
                evidence_sequence,
                evidence_source_stamp,
                evidence_receipt_stamp,
            ) = (
                self._prepare_apex_preview_scan()
            )
            state["scan_age_s"] = preview_scan_age_s
            evidence_identity = (
                evidence_sequence,
                evidence_source_stamp,
                evidence_receipt_stamp,
            )
            preview_selected_latest = bool(
                prepared_preview is not None
                and evidence_sequence > 0
                and evidence_source_stamp > 0
                and evidence_receipt_stamp > 0
            )
            state["apex_preview_evidence_sequence"] = evidence_sequence
            state["apex_preview_gap_side"] = int(_gap_signature[0])
            state["apex_preview_gap_centre"] = int(_gap_signature[1])
            state["apex_preview_gap_width"] = int(_gap_signature[2])
            state["apex_preview_source_stamp_ns"] = (
                evidence_source_stamp
            )
            state["apex_preview_receipt_stamp_ns"] = (
                evidence_receipt_stamp
            )
            state["apex_preview_selected_latest"] = (
                preview_selected_latest
            )
            preview_evaluation = None
            if (
                prepared_preview is not None
                and all(value > 0 for value in evidence_identity)
                and preview_selected_latest
            ):
                measured = float(self.current_measured_speed() or 0.0)
                preview_speed = max(base_speed, measured, 0.0)
                previous = (
                    float(self._last_route_published_steering)
                    if self._last_route_published_steering is not None
                    else base_steering
                )
                preview_evaluation = evaluate_phase_residual(
                    prepared_preview,
                    base_steering,
                    preview_residual,
                    preview_speed,
                    previous_steering_rad=previous,
                    require_progress_benefit=False,
                    benefit_mode="apex",
                    turn_sign=preview_turn_sign,
                    relative_clearance_credit_m=(
                        self._route_commitment.clearance_credit_m
                        if self._route_commitment.clearance_credit_valid
                        else 0.0
                    ),
                    config=self.local_time_gain_config,
                )
                state["apex_preview_evaluated"] = True
                state["apex_preview_fixed_gate_passed"] = bool(
                    preview_evaluation.fixed_clearance_gate_passed
                )
                state["apex_preview_relative_gate_passed"] = bool(
                    preview_evaluation.relative_clearance_gate_passed
                )
                state["apex_preview_benefit_gate_passed"] = bool(
                    preview_evaluation.benefit_gate_passed
                )
                state["apex_preview_base_clearance"] = float(
                    preview_evaluation.base_minimum_clearance_m
                )
                state["apex_preview_selected_clearance"] = float(
                    preview_evaluation.minimum_clearance_m
                )
                state["apex_preview_required_clearance"] = float(
                    preview_evaluation.required_clearance_m
                )
                strict_confined = bool(
                    math.isfinite(
                        preview_evaluation.base_minimum_clearance_m
                    )
                    and (
                        preview_evaluation.base_minimum_clearance_m
                        <= preview_strict_clearance_ceiling
                    )
                )
                continuation_confined = bool(
                    not strict_confined
                    and preview_gate.count > 0
                    and math.isfinite(
                        preview_evaluation.base_minimum_clearance_m
                    )
                    and (
                        preview_evaluation.base_minimum_clearance_m
                        <= preview_continuation_clearance_ceiling
                    )
                )
                state["apex_preview_continuation_confined"] = (
                    continuation_confined
                )
                state["apex_preview_confined_gate_passed"] = bool(
                    strict_confined or continuation_confined
                )
            preview_elapsed_ms = (
                time.perf_counter() - phase_compute_started_at
            ) * 1000.0
            handoff_age_s = (
                max(
                    (
                        int(self.get_clock().now().nanoseconds)
                        - evidence_receipt_stamp
                    )
                    * 1.0e-9,
                    0.0,
                )
                if evidence_receipt_stamp > 0
                else math.inf
            )
            state["apex_preview_handoff_age_s"] = (
                handoff_age_s
                if math.isfinite(handoff_age_s)
                else -1.0
            )
            preview_current_certified = bool(
                preview_evaluation is not None
                and preview_evaluation.admissible
                and state["apex_preview_confined_gate_passed"]
                and magnitude_slope
                >= (
                    self.local_time_gain_apex_preview_min_certificate_slope_radps
                )
                and preview_elapsed_ms
                <= self.local_time_gain_compute_budget_ms
                and handoff_age_s
                <= self.local_time_gain_config.maximum_scan_age_s
            )
            candidate_identity = (
                int(onset_latch.source_frame),
                int(_gap_signature[0]),
                int(_gap_signature[1]),
                int(onset_latch.identity[2]),
                preview_turn_sign,
                int(round(preview_residual * 1.0e6)),
            )
            preview_candidate_steering = float(
                base_steering + preview_residual
            )
            state["apex_preview_candidate_steering"] = (
                preview_candidate_steering
            )
            (
                preview_gate_authorized,
                preview_confirmation_count,
                _preview_revoked,
            ) = preview_gate.update(
                self._route_frame_sequence,
                candidate_identity,
                evidence_identity,
                preview_current_certified,
                candidate_value=preview_candidate_steering,
            )
            if (
                state["apex_preview_continuation_confined"]
                and not preview_gate_authorized
            ):
                # A continuation-only rollout may complete one already
                # bound strict certificate, but it may never become a new
                # first certificate after a frame, identity, or steering
                # continuity failure.  Mark the current evidence negative
                # so the gate also quarantines this scan against replay.
                (
                    _ignored_authorization,
                    preview_confirmation_count,
                    _ignored_revocation,
                ) = preview_gate.update(
                    self._route_frame_sequence,
                    candidate_identity,
                    evidence_identity,
                    False,
                    candidate_value=preview_candidate_steering,
                )
                preview_current_certified = False
            preview_triggered = bool(
                preview_gate_authorized
                and onset_latch is not None
                and onset_latch.active
                and self._route_commitment.phase_frame_count
                >= phase_config.minimum_entry_frames
            )
            if preview_gate_authorized and not preview_triggered:
                # Safety credit may become ready while timing evidence is
                # still only armed.  Keep one current certificate, never an
                # authorization, so a later true crossing still needs a new
                # independent scan.
                preview_gate.reset()
                (
                    _ignored_authorization,
                    preview_confirmation_count,
                    _ignored_revocation,
                ) = preview_gate.update(
                    self._route_frame_sequence,
                    candidate_identity,
                    evidence_identity,
                    (
                        preview_current_certified
                        and not state[
                            "apex_preview_continuation_confined"
                        ]
                    ),
                    candidate_value=preview_candidate_steering,
                )
                if state["apex_preview_continuation_confined"]:
                    preview_current_certified = False
            state["apex_preview_current_certified"] = (
                preview_current_certified
            )
            state["apex_preview_confirmation_count"] = (
                preview_confirmation_count
            )
            state["apex_preview_triggered"] = preview_triggered
        elif preview_gate is not None:
            preview_gate.reset()
        apex_approach_detected = bool(
            trend_apex_approach_detected or preview_triggered
        )
        exit_detected = bool(
            trend_ready
            and (
                magnitude_slope
                <= self.local_time_gain_phase_exit_slope_radps
                or filtered_magnitude
                <= phase_config.release_threshold_rad
            )
        )
        observation = self._route_commitment.observe(
            self._route_frame_sequence,
            base_steering,
            evidence_valid=True,
            negative_evidence=False,
            recovery_active=False,
            entry_allowed=entry_allowed,
            apex_detected=apex_approach_detected,
            exit_detected=exit_detected,
        )
        state["phase_observation"] = observation
        state["phase"] = observation.phase
        state["turn_sign"] = observation.turn_sign
        state["target_residual"] = observation.target_residual_rad
        self._record_clearance_credit_state(state, observation)
        state["phase_frame_count"] = observation.phase_frame_count
        state["confirmation_count"] = (
            observation.turn_confirmation_count
        )
        state["phase_reason"] = observation.reason
        if (
            preview_context
            and not preview_triggered
            and observation.phase == PHASE_ENTRY
            and observation.phase_frame_count
            > self.local_time_gain_apex_preview_max_entry_phase_frame
            and state["apex_preview_confirmation_count"] > 0
        ):
            # The rollout began at the final admissible pre-observation
            # ENTRY count, but produced only one certificate.  No later
            # frame can complete the pair inside this timing window, so do
            # not publish or retain unreachable credit.
            self._revoke_apex_preview_evidence(state)
        if preview_triggered and observation.phase != PHASE_APEX:
            self._revoke_apex_preview_evidence(state)
            preview_triggered = False
        if observation.phase != PHASE_IDLE:
            self._entry_approach_latch.reset()
        if not observation.candidate_required:
            self._route_commitment.commit(observation, False)
            if reentry_locked:
                state["reason"] = "same_turn_reentry_locked"
            elif observation.reason in (
                "entry_not_allowed",
                "idle_below_entry",
                "awaiting_turn_confirmation",
            ):
                state["reason"] = observation.reason
            else:
                state["reason"] = "phase_base"
            return state

        candidate_residual = self._next_phase_residual(observation)
        state["candidate_residual"] = candidate_residual
        state["proposed_steering"] = base_steering + candidate_residual
        if preview_triggered:
            prepared = prepared_preview
            scan_age_s = (
                float(prepared.receipt_age_s)
                if prepared is not None
                else float(state["scan_age_s"])
            )
        else:
            prepared, scan_age_s = self._prepare_current_scan(
                data,
                raw_ranges,
                receipt_ns,
            )
        if prepared is None:
            state["reason"] = "invalid_scan"
            state["scan_age_s"] = scan_age_s
            self._revoke_apex_preview_evidence(state)
            late = self._route_commitment.commit(
                observation,
                False,
                evidence_valid=False,
            )
            self._record_clearance_credit_state(state, late)
            state["revoked"] = late.reset_occurred
            return state

        measured = float(self.current_measured_speed() or 0.0)
        evaluation_speed = max(base_speed, measured, 0.0)
        previous = (
            float(self._last_route_published_steering)
            if self._last_route_published_steering is not None
            else base_steering
        )
        residual_polarity = candidate_residual * observation.turn_sign
        if residual_polarity < -1.0e-12:
            benefit_mode = "entry"
        elif residual_polarity > 1.0e-12:
            benefit_mode = "apex"
        else:
            benefit_mode = "base"
        relative_clearance_credit = (
            observation.clearance_credit_m
            if (
                benefit_mode == "apex"
                and observation.clearance_credit_valid
            )
            else 0.0
        )
        evaluation = evaluate_phase_residual(
            prepared,
            base_steering,
            candidate_residual,
            evaluation_speed,
            previous_steering_rad=previous,
            require_progress_benefit=benefit_mode == "entry",
            benefit_mode=benefit_mode,
            turn_sign=observation.turn_sign,
            relative_clearance_credit_m=relative_clearance_credit,
            config=self.local_time_gain_config,
        )
        state["evaluated"] = True
        state["candidate_id"] = (
            1 if candidate_residual > 0.0
            else (2 if candidate_residual < 0.0 else 0)
        )
        state["selectable_count"] = 1 if evaluation.admissible else 0
        state["base_clearance"] = evaluation.base_minimum_clearance_m
        state["selected_clearance"] = evaluation.minimum_clearance_m
        state["base_progress"] = evaluation.base_terminal_progress_m
        state["selected_progress"] = evaluation.terminal_progress_m
        state["required_clearance"] = evaluation.required_clearance_m
        state["fixed_clearance_gate_passed"] = (
            evaluation.fixed_clearance_gate_passed
        )
        state["relative_clearance_gate_passed"] = (
            evaluation.relative_clearance_gate_passed
        )
        state["benefit_gate_passed"] = (
            evaluation.benefit_gate_passed
        )
        state["clearance_delta"] = (
            evaluation.minimum_clearance_m
            - evaluation.base_minimum_clearance_m
        )
        state["progress_delta"] = (
            evaluation.terminal_progress_m
            - evaluation.base_terminal_progress_m
        )
        state["yaw_delta"] = (
            evaluation.terminal_yaw_rad
            - evaluation.base_terminal_yaw_rad
        )
        state["inward_gain"] = evaluation.inward_lateral_gain_m
        state["inward_progress_ratio"] = (
            evaluation.inward_progress_ratio
        )
        state["clearance_debit"] = max(
            evaluation.base_minimum_clearance_m
            - evaluation.minimum_clearance_m,
            0.0,
        )
        state["benefit_mode"] = evaluation.benefit_mode
        total_compute_ms = (
            time.perf_counter() - phase_compute_started_at
        ) * 1000.0
        handoff_scan_age_s = (
            max(
                (
                    int(self.get_clock().now().nanoseconds)
                    - int(prepared.receipt_stamp_ns)
                )
                * 1.0e-9,
                0.0,
            )
            if int(prepared.receipt_stamp_ns) > 0
            else math.inf
        )
        state["scan_age_s"] = handoff_scan_age_s
        state["compute_time_ms"] = total_compute_ms
        state["base_candidate_admissible"] = evaluation.admissible
        continuation_required = bool(
            observation.phase == PHASE_APEX
            and observation.phase_frame_count
            >= self.local_time_gain_phase_apex_continuation_start_frame
        )
        turn_persistence_passed = bool(
            continuation_required
            and math.isfinite(state["filtered_magnitude"])
            and state["filtered_magnitude"]
            >= (
                self._route_commitment.config.apex_threshold_rad
                * self.local_time_gain_apex_minimum_magnitude_ratio
            )
        )
        continuation_passed = bool(
            continuation_required
            and evaluation.admissible
            and math.isfinite(evaluation.inward_progress_ratio)
            and evaluation.inward_progress_ratio
            >= self.local_time_gain_phase_apex_continuation_minimum_ratio
            and state["clearance_debit"]
            <= self.local_time_gain_phase_apex_continuation_maximum_debit_m
            and turn_persistence_passed
        )
        candidate_certified = bool(
            evaluation.admissible
            and (not continuation_required or continuation_passed)
        )
        state["apex_continuation_required"] = continuation_required
        state["apex_continuation_passed"] = continuation_passed
        state["apex_turn_persistence_passed"] = turn_persistence_passed
        state["apex_continuation_observation_frame"] = (
            observation.phase_frame_count
            if continuation_required
            else 0
        )
        state["candidate_certified"] = candidate_certified

        if total_compute_ms > self.local_time_gain_compute_budget_ms:
            state["reason"] = "compute_deadline"
            self._revoke_apex_preview_evidence(state)
            late = self._route_commitment.commit(
                observation,
                False,
                evidence_valid=False,
            )
            self._record_clearance_credit_state(state, late)
            state["revoked"] = late.reset_occurred
            return state
        if (
            handoff_scan_age_s
            > self.local_time_gain_config.maximum_scan_age_s
        ):
            state["reason"] = "scan_stale_at_handoff"
            self._revoke_apex_preview_evidence(state)
            late = self._route_commitment.commit(
                observation,
                False,
                evidence_valid=False,
            )
            self._record_clearance_credit_state(state, late)
            state["revoked"] = late.reset_occurred
            return state
        if preview_triggered and not candidate_certified:
            # The fixed APEX target may be admissible while the exact
            # transition-frame slew candidate is not.  In that non-monotonic
            # case the preview must not leave the phase machine sitting in
            # APEX for a retry on the next frame.
            state["reason"] = "phase_candidate_uncertified"
            self._revoke_apex_preview_evidence(state)
            late = self._route_commitment.commit(
                observation,
                False,
                evidence_valid=False,
            )
            state["phase"] = late.phase
            state["turn_sign"] = late.turn_sign
            state["phase_frame_count"] = late.phase_frame_count
            self._record_clearance_credit_state(state, late)
            state["revoked"] = late.reset_occurred
            if state["revoked"]:
                self.local_time_gain_revoked_count += 1
            return state
        phase_decision = self._route_commitment.commit(
            observation,
            bool(evaluation.admissible),
            candidate_clearance_gain_m=(
                evaluation.minimum_clearance_m
                - evaluation.base_minimum_clearance_m
            ),
            apex_continuation_certified=continuation_passed,
        )
        state["phase"] = phase_decision.phase
        state["turn_sign"] = phase_decision.turn_sign
        state["phase_frame_count"] = phase_decision.phase_frame_count
        self._record_clearance_credit_state(state, phase_decision)
        state["applied_residual"] = phase_decision.applied_residual_rad
        state["residual_rad"] = phase_decision.applied_residual_rad
        state["active"] = phase_decision.residual_active
        if not phase_decision.committed:
            self._revoke_apex_preview_evidence(state)
            if preview_triggered:
                reset_decision = self._route_commitment.commit(
                    observation,
                    False,
                    evidence_valid=False,
                )
                state["phase"] = reset_decision.phase
                state["turn_sign"] = reset_decision.turn_sign
                state["phase_frame_count"] = (
                    reset_decision.phase_frame_count
                )
                self._record_clearance_credit_state(
                    state,
                    reset_decision,
                )
            if phase_decision.reason == "apex_continuation_rejected":
                state["reason"] = "apex_continuation_rejected"
                state["phase_reason"] = "apex_continuation_rejected"
            else:
                state["reason"] = "phase_candidate_uncertified"
            state["revoked"] = bool(
                abs(observation.applied_residual_before_commit_rad) > 1.0e-12
            )
            if state["revoked"]:
                self.local_time_gain_revoked_count += 1
            return state

        drive_msg.drive.steering_angle = float(
            base_steering + phase_decision.applied_residual_rad
        )
        state["reason"] = (
            "phase_committed"
            if phase_decision.residual_active
            else "phase_base"
        )
        if phase_decision.residual_active:
            self.local_time_gain_applied_count += 1
        if preview_triggered:
            state["apex_preview_commit_pending"] = True
        return state

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        prior_parent_stamp = self.last_adaptive_stamp_ns
        prior_parent_steering = float(self.last_adaptive_steering)
        prior_actual_steering = self._last_route_published_steering
        if (
            prior_actual_steering is None
            or not math.isfinite(float(prior_actual_steering))
        ):
            prior_actual_steering = prior_parent_steering
        state = self._select_local_route(data, raw_ranges, drive_msg)
        exact_route_steering = float(drive_msg.drive.steering_angle)
        # The current-scan APEX rollout already certifies the exact route
        # steering.  Let the parent assess speed on its inherited steering so
        # the deliberate inward residual is not charged again as a curvature
        # or stability transient.  ENTRY remains coupled to the parent.
        apex_speed_decoupled = bool(
            self.local_time_gain_apex_speed_decoupling_enabled
            and state["phase"] == PHASE_APEX
            and state["candidate_certified"]
            and state["active"]
            and state["benefit_mode"] == "apex"
            and float(state["applied_residual"])
            * int(state["turn_sign"])
            > 1.0e-12
        )
        supervisor_steering = (
            float(state["base_steering"])
            if apex_speed_decoupled
            else exact_route_steering
        )
        state["supervisor_steering"] = supervisor_steering
        state["apex_speed_decoupled"] = apex_speed_decoupled
        drive_msg.drive.steering_angle = supervisor_steering
        drive_msg = super().apply_adaptive_speed_schedule(
            data,
            raw_ranges,
            drive_msg,
        )
        state["schedule_steering"] = float(
            drive_msg.drive.steering_angle
        )
        state["speed"] = float(drive_msg.drive.speed)

        parent_evaluated = (
            self.last_adaptive_stamp_ns is not None
            and self.last_adaptive_stamp_ns != prior_parent_stamp
        )
        if parent_evaluated:
            result = self._captured_adaptive_result
            recovery = self._captured_recovery
            self._last_parent_candidate_valid = bool(
                result is not None and result.candidate_valid
            )
            self._last_parent_recovery_active = bool(
                recovery is not None and recovery.active
            )
            state["parent_candidate_valid"] = (
                self._last_parent_candidate_valid
            )
            state["parent_recovery_active"] = (
                self._last_parent_recovery_active
            )
            if self._last_parent_recovery_active:
                state["reason"] = "parent_recovery"
                interrupted_turn_sign = int(state["turn_sign"])
                if (
                    interrupted_turn_sign == 0
                    and abs(float(state["base_steering"]))
                    >= self._route_commitment.config.release_threshold_rad
                ):
                    interrupted_turn_sign = (
                        1 if state["base_steering"] > 0.0 else -1
                    )
                if (
                    self._reentry_lockout is not None
                    and not self._reentry_lockout.blocked
                    and interrupted_turn_sign in (-1, 1)
                ):
                    self._reentry_lockout.engage(interrupted_turn_sign)
                if self._reentry_lockout is not None:
                    state["reentry_locked"] = self._reentry_lockout.blocked
                    state["reentry_locked_sign"] = (
                        self._reentry_lockout.blocked_turn_sign
                    )
                observation = state["phase_observation"]
                if observation is not None:
                    late = self._route_commitment.commit(
                        observation,
                        bool(state["candidate_certified"]),
                        recovery_active=True,
                    )
                    self._record_clearance_credit_state(state, late)
                    state["revoked"] = (
                        late.reset_occurred or state["revoked"]
                    )
                else:
                    state["revoked"] = (
                        self._revoke_route() or state["revoked"]
                    )
                self._route_trend.reset()
                self._entry_approach_latch.reset()
                self._clear_entry_slope_state(state)
                self._revoke_apex_preview_evidence(state)
                straight_gate = getattr(
                    self,
                    "_straight_stitch_gate",
                    None,
                )
                self._record_straight_stitch_revocation(
                    state,
                    (
                        straight_gate.reset()
                        if straight_gate is not None
                        else False
                    ),
                )
                straight_open_gate = getattr(
                    self,
                    "_straight_stitch_open_gate",
                    None,
                )
                if straight_open_gate is not None:
                    straight_open_gate.reset()
                self._clear_straight_stitch_state(
                    state,
                    preserve_current_evidence=bool(
                        state["candidate_id"] == 3
                        and state["straight_stitch_context"]
                    ),
                )
                drive_msg.drive.steering_angle = float(
                    state["base_steering"]
                )
                state["active"] = False
                state["confirmation_count"] = 0
                state["residual_rad"] = 0.0
                state["applied_residual"] = 0.0
                state["phase"] = PHASE_IDLE
                self._clear_clearance_credit_state(state)
                self._rebind_parent_steering_history(
                    state["base_steering"],
                    prior_parent_stamp,
                    prior_actual_steering,
                )
            elif not self._last_parent_candidate_valid:
                state["reason"] = "parent_negative"
                observation = state["phase_observation"]
                if observation is not None:
                    late = self._route_commitment.commit(
                        observation,
                        bool(state["candidate_certified"]),
                        negative_evidence=True,
                    )
                    self._record_clearance_credit_state(state, late)
                    state["revoked"] = (
                        late.reset_occurred or state["revoked"]
                    )
                else:
                    state["revoked"] = (
                        self._revoke_route() or state["revoked"]
                    )
                self._route_trend.reset()
                self._entry_approach_latch.reset()
                self._clear_entry_slope_state(state)
                self._revoke_apex_preview_evidence(state)
                straight_gate = getattr(
                    self,
                    "_straight_stitch_gate",
                    None,
                )
                self._record_straight_stitch_revocation(
                    state,
                    (
                        straight_gate.reset()
                        if straight_gate is not None
                        else False
                    ),
                )
                straight_open_gate = getattr(
                    self,
                    "_straight_stitch_open_gate",
                    None,
                )
                if straight_open_gate is not None:
                    straight_open_gate.reset()
                self._clear_straight_stitch_state(
                    state,
                    preserve_current_evidence=bool(
                        state["candidate_id"] == 3
                        and state["straight_stitch_context"]
                    ),
                )
                drive_msg.drive.steering_angle = float(
                    state["base_steering"]
                )
                state["active"] = False
                state["confirmation_count"] = 0
                state["residual_rad"] = 0.0
                state["applied_residual"] = 0.0
                state["phase"] = PHASE_IDLE
                self._clear_clearance_credit_state(state)
                self._rebind_parent_steering_history(
                    state["base_steering"],
                    prior_parent_stamp,
                    prior_actual_steering,
                )

        if (
            apex_speed_decoupled
            and self._last_parent_candidate_valid
            and not self._last_parent_recovery_active
            and state["active"]
        ):
            drive_msg.drive.steering_angle = exact_route_steering

        state["schedule_steering"] = float(
            drive_msg.drive.steering_angle
        )

        self._route_pending_state = state
        return drive_msg

    def _finalize_apex_preview_handoff(self, state, final_steering):
        """Authorize preview only for an exact surviving command."""

        if not state["apex_preview_commit_pending"]:
            return
        receipt_stamp_ns = int(
            state["apex_preview_receipt_stamp_ns"]
        )
        final_handoff_age_s = (
            max(
                (
                    int(self.get_clock().now().nanoseconds)
                    - receipt_stamp_ns
                )
                * 1.0e-9,
                0.0,
            )
            if receipt_stamp_ns > 0
            else math.inf
        )
        state["scan_age_s"] = max(
            _finite_or(state["scan_age_s"], 0.0),
            final_handoff_age_s,
        )
        expected_steering = (
            float(state["base_steering"])
            + float(state["applied_residual"])
        )
        exact_final = bool(
            math.isfinite(float(final_steering))
            and math.isfinite(expected_steering)
            and abs(float(final_steering) - expected_steering) <= 1.0e-6
        )
        survived = bool(
            state["phase"] == PHASE_APEX
            and state["candidate_certified"]
            and state["active"]
            and state["parent_candidate_valid"]
            and not state["parent_recovery_active"]
            and state["compute_time_ms"]
            <= self.local_time_gain_compute_budget_ms
            and final_handoff_age_s
            <= self.local_time_gain_config.maximum_scan_age_s
            and exact_final
        )
        state["apex_preview_commit_pending"] = False
        if survived:
            state["apex_preview_authorized"] = True
            self.local_time_gain_apex_preview_count += 1
            return

        self._revoke_apex_preview_evidence(state)
        if state["phase"] != PHASE_IDLE:
            if (
                final_handoff_age_s
                > self.local_time_gain_config.maximum_scan_age_s
            ):
                state["reason"] = "scan_stale_at_handoff"
            elif not state["parent_candidate_valid"]:
                state["reason"] = "parent_negative"
            elif state["parent_recovery_active"]:
                state["reason"] = "parent_recovery"
            else:
                state["reason"] = "final_steering_mismatch"
            state["revoked"] = self._revoke_route() or state["revoked"]
            state["active"] = False
            state["residual_rad"] = 0.0
            state["applied_residual"] = 0.0
            state["phase"] = PHASE_IDLE
            state["turn_sign"] = 0
            state["phase_frame_count"] = 0
            self._clear_clearance_credit_state(state)

    def _publish_local_time_gain_state(self, state, final_steering):
        def split_stamp_ms(stamp_ns):
            resolved = int(stamp_ns)
            if resolved <= 0:
                return -1.0, -1.0
            stamp_ms = resolved // 1_000_000
            return (
                float(stamp_ms // 1_000_000),
                float(stamp_ms % 1_000_000),
            )

        source_stamp_high, source_stamp_low = split_stamp_ms(
            state["straight_stitch_source_stamp_ns"]
        )
        receipt_stamp_high, receipt_stamp_low = split_stamp_ms(
            state["straight_stitch_receipt_stamp_ns"]
        )
        preview_source_high, preview_source_low = split_stamp_ms(
            state["apex_preview_source_stamp_ns"]
        )
        preview_receipt_high, preview_receipt_low = split_stamp_ms(
            state["apex_preview_receipt_stamp_ns"]
        )
        onset_source_high, onset_source_low = split_stamp_ms(
            state["apex_onset_source_stamp_ns"]
        )
        (
            onset_source_receipt_high,
            onset_source_receipt_low,
        ) = split_stamp_ms(
            state["apex_onset_source_receipt_stamp_ns"]
        )
        onset_crossing_high, onset_crossing_low = split_stamp_ms(
            state["apex_onset_crossing_source_stamp_ns"]
        )
        (
            onset_crossing_receipt_high,
            onset_crossing_receipt_low,
        ) = split_stamp_ms(
            state["apex_onset_crossing_receipt_stamp_ns"]
        )
        message = Float32MultiArray()
        message.data = [
            STATE_SCHEMA_VERSION,
            float(self._route_frame_sequence),
            1.0 if state["context_allowed"] else 0.0,
            1.0 if state["evaluated"] else 0.0,
            _REASON_CODES.get(state["reason"], -1.0),
            _finite_or(state["base_steering"]),
            _finite_or(state["proposed_steering"]),
            _finite_or(state["schedule_steering"]),
            _finite_or(final_steering),
            float(state["candidate_id"]),
            _finite_or(state["residual_rad"], 0.0),
            _finite_or(state["gap_id"]),
            float(state["confirmation_count"]),
            1.0 if state["active"] else 0.0,
            1.0 if state["revoked"] else 0.0,
            float(state["selectable_count"]),
            _finite_or(state["base_clearance"]),
            _finite_or(state["selected_clearance"]),
            _finite_or(state["base_progress"]),
            _finite_or(state["selected_progress"]),
            _finite_or(state["previous_steering"]),
            max(_finite_or(state["scan_age_s"], 0.0) * 1.0e3, 0.0),
            max(_finite_or(state["compute_time_ms"], 0.0), 0.0),
            _finite_or(state["speed"]),
            1.0 if state["parent_candidate_valid"] else 0.0,
            1.0 if state["parent_recovery_active"] else 0.0,
            _PHASE_CODES.get(state["phase"], -1.0),
            float(state["turn_sign"]),
            max(_finite_or(state["filtered_magnitude"]), 0.0),
            _finite_or(state["magnitude_slope"]),
            _finite_or(state["target_residual"]),
            _finite_or(state["candidate_residual"]),
            _finite_or(state["applied_residual"]),
            float(state["phase_frame_count"]),
            1.0 if state["candidate_certified"] else 0.0,
            _PHASE_REASON_CODES.get(state["phase_reason"], -1.0),
            max(_finite_or(state["clearance_credit"], 0.0), 0.0),
            float(state["clearance_credit_confirmation_count"]),
            1.0 if state["clearance_credit_valid"] else 0.0,
            float(state["clearance_credit_source_frame"]),
            _finite_or(state["required_clearance"]),
            1.0 if state["fixed_clearance_gate_passed"] else 0.0,
            1.0 if state["relative_clearance_gate_passed"] else 0.0,
            1.0 if state["benefit_gate_passed"] else 0.0,
            _finite_or(state["clearance_delta"]),
            _finite_or(state["progress_delta"]),
            _finite_or(state["yaw_delta"]),
            _finite_or(state["inward_gain"]),
            1.0 if state["reentry_locked"] else 0.0,
            float(state["reentry_locked_sign"]),
            _BENEFIT_MODE_CODES.get(state["benefit_mode"], -1.0),
            _finite_or(state["supervisor_steering"]),
            1.0 if state["apex_speed_decoupled"] else 0.0,
            1.0 if state["apex_continuation_required"] else 0.0,
            1.0 if state["apex_continuation_passed"] else 0.0,
            _finite_or(state["inward_progress_ratio"], 0.0),
            max(_finite_or(state["clearance_debit"], 0.0), 0.0),
            float(state["apex_continuation_observation_frame"]),
            1.0 if state["base_candidate_admissible"] else 0.0,
            1.0 if state["apex_turn_persistence_passed"] else 0.0,
            1.0 if state["entry_slope_direct"] else 0.0,
            1.0 if state["entry_slope_reused"] else 0.0,
            float(state["entry_slope_evidence_age_frames"]),
            float(state["entry_slope_evidence_source_frame"]),
            1.0 if state["straight_stitch_context"] else 0.0,
            (
                1.0
                if state["straight_stitch_candidate_certified"]
                else 0.0
            ),
            float(state["straight_stitch_confirmation_count"]),
            1.0 if state["straight_stitch_active"] else 0.0,
            float(state["straight_stitch_evidence_sequence"]),
            float(state["straight_stitch_gap_start"]),
            float(state["straight_stitch_gap_end"]),
            (
                1.0
                if state["straight_stitch_selected_latest"]
                else 0.0
            ),
            source_stamp_high,
            source_stamp_low,
            receipt_stamp_high,
            receipt_stamp_low,
            float(state["straight_stitch_open_count"]),
            (
                1.0
                if state["straight_stitch_open_current"]
                else 0.0
            ),
            1.0 if state["apex_preview_context"] else 0.0,
            (
                1.0
                if state["apex_preview_current_certified"]
                else 0.0
            ),
            float(state["apex_preview_confirmation_count"]),
            1.0 if state["apex_preview_authorized"] else 0.0,
            1.0 if state["apex_preview_evaluated"] else 0.0,
            _finite_or(state["apex_preview_residual"], 0.0),
            _finite_or(state["apex_preview_gap_id"], -1.0),
            float(state["apex_preview_evidence_sequence"]),
            float(state["apex_preview_gap_side"]),
            float(state["apex_preview_gap_centre"]),
            float(state["apex_preview_gap_width"]),
            preview_source_high,
            preview_source_low,
            preview_receipt_high,
            preview_receipt_low,
            1.0 if state["apex_preview_selected_latest"] else 0.0,
            (
                1.0
                if state["apex_preview_fixed_gate_passed"]
                else 0.0
            ),
            (
                1.0
                if state["apex_preview_relative_gate_passed"]
                else 0.0
            ),
            (
                1.0
                if state["apex_preview_benefit_gate_passed"]
                else 0.0
            ),
            1.0 if state["apex_onset_armed"] else 0.0,
            1.0 if state["apex_onset_latched"] else 0.0,
            float(state["apex_onset_source_frame"]),
            float(state["apex_onset_crossing_frame"]),
            float(state["apex_onset_latch_frame"]),
            float(state["apex_onset_age_frames"]),
            float(state["apex_onset_identity_centre"]),
            (
                1.0
                if state["apex_preview_confined_gate_passed"]
                else 0.0
            ),
            _finite_or(
                state["apex_preview_candidate_steering"],
                state["base_steering"],
            ),
            1.0 if state["apex_onset_missed"] else 0.0,
            float(state["apex_onset_identity_width"]),
            float(state["apex_onset_gap_side"]),
            _finite_or(state["apex_onset_crossing_slope"], 0.0),
            float(state["apex_onset_source_evidence_sequence"]),
            onset_source_high,
            onset_source_low,
            onset_source_receipt_high,
            onset_source_receipt_low,
            float(state["apex_onset_crossing_evidence_sequence"]),
            onset_crossing_high,
            onset_crossing_low,
            onset_crossing_receipt_high,
            onset_crossing_receipt_low,
            (
                max(
                    _finite_or(
                        state["apex_preview_handoff_age_s"],
                        -1.0,
                    )
                    * 1.0e3,
                    0.0,
                )
                if state["apex_preview_handoff_age_s"] >= 0.0
                else -1.0
            ),
            _finite_or(state["apex_preview_base_clearance"], -1.0),
            _finite_or(state["apex_preview_selected_clearance"], -1.0),
            _finite_or(state["apex_preview_required_clearance"], -1.0),
            (
                1.0
                if state["apex_preview_continuation_confined"]
                else 0.0
            ),
        ]
        self.local_time_gain_state_pub.publish(message)

    def apply_predictive_shield(self, data, raw_ranges, drive_msg):
        drive_msg = super().apply_predictive_shield(
            data,
            raw_ranges,
            drive_msg,
        )
        drive_msg = self.apply_command_steering_limit(drive_msg)
        final_steering = float(drive_msg.drive.steering_angle)
        state = self._route_pending_state
        if state is not None:
            self._finalize_apex_preview_handoff(
                state,
                final_steering,
            )
            self._publish_local_time_gain_state(state, final_steering)
        self._last_route_published_steering = final_steering
        self._last_route_published_stamp_ns = (
            self.get_clock().now().nanoseconds
        )
        return drive_msg

    def destroy_node(self):
        self.get_logger().info(
            "local_time_gain_v9 applied=%d revoked=%d "
            "apex_preview=%d frames=%d"
            % (
                self.local_time_gain_applied_count,
                self.local_time_gain_revoked_count,
                self.local_time_gain_apex_preview_count,
                self._route_frame_sequence,
            )
        )
        return super().destroy_node()


def main(args=None):
    """Run the bounded local time-gain performance experiment."""
    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = LocalTimeGainMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
