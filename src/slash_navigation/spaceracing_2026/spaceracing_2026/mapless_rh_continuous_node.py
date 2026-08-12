"""Current-scan, rate-separated curve-fast ablation derived from frozen v5.

The inherited v5 target-selection and steering path remains authoritative,
but this explicitly performance-only MCO mode differs from the registered v8
certificate experiment in three ways:

* the primary LaserScan subscription is BestEffort KeepLast(1), removing the
  measured roughly 0.21 s depth-10 queue from curve steering;
* current-scan steering runs on every callback while the expensive inherited
  speed supervisor runs every second callback and holds its last finite speed
  between evaluations; and
* an already-active, valid ``primary_fallback`` or ``recovery_arc`` cluster is
  commanded at a fixed ``1.9 m/s`` instead of the inherited ``1.2 m/s``.

That ``1.9 m/s`` uplift is not produced by ``certify_tail`` and must not be
reported as certificate-backed.  ``METHOD_ID`` is retained as
``mapless_rh_continuous_v8`` only for compatibility with the existing
benchmark topic/manifest registration; papers and result summaries must call
this configuration ``curve_fast_div2 performance ablation``.

``/mapless_rh/continuous_state`` is a Float32MultiArray with fields:

0 schema version, 1 evidence lead over control scan ms, 2 receipt age ms,
3 scan prepared,
4 base steering, 5 continuity candidate, 6 continuity applied,
7 base tail clearance, 8 candidate tail clearance, 9 continuity threshold,
10 parent recovery active, 11 parent recovery reason code,
12 recovery certificate positive, 13 recovery certificate clearance,
14 recovery commitment state, 15 parent speed, 16 final speed,
17 evidence compute ms, 18 parent candidate valid, 19 release pending.
"""

import math
import time

import rclpy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray

from . import battle_fast2_node as _implementation
from .continuous_safety import (
    ContinuousSafetyConfig,
    PreparedScan,
    RECOVERY_LATCH_1P2,
    RECOVERY_NORMAL,
    RecoveryClusterCommitter,
    certify_tail,
    continuity_context_allowed,
    continuity_steering_candidate,
    prepare_scan_points,
)
from .mapless_rh_highspeed_fresh_node import (
    FreshScanBattleVehicleNode,
    _discard_legacy_print,
    latest_shield_qos,
    scan_stamp_ns,
)


METHOD_ID = "mapless_rh_continuous_v8"
STATE_TOPIC = "/mapless_rh/continuous_state"
STATE_SCHEMA_VERSION = 8.0
STATE_HEARTBEAT_PERIOD_NS = 100_000_000

_RECOVERY_REASON_CODES = {
    "not_requested": 0.0,
    "disabled": 1.0,
    "recovery_presteer": 2.0,
    "recovery_arc": 3.0,
    "recovery_clearance_below_minimum": 4.0,
    "primary_fallback_presteer": 5.0,
    "primary_fallback": 6.0,
    "alternative_clearance_gain_too_small": 7.0,
}
_CERTIFIABLE_RECOVERY_REASONS = frozenset(
    ("recovery_arc", "primary_fallback")
)


def _finite_or(value, fallback=-1.0):
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return converted if math.isfinite(converted) else float(fallback)


class ContinuousMaplessRhNode(FreshScanBattleVehicleNode):
    """Run the current-scan curve-speed ablation around the frozen v5."""

    def __init__(self):
        self.latest_evidence_snapshot = None
        self.continuous_config = ContinuousSafetyConfig(
            curve_fast_experiment_enabled=True,
        )
        self.recovery_committer = RecoveryClusterCommitter(
            self.continuous_config
        )
        self.previous_continuous_steering = 0.0
        self.continuity_active = False
        self.continuity_applied_count = 0
        self.recovery_uplift_count = 0
        self.curve_fast_control_count = 0
        self.curve_fast_speed_hold_count = 0
        self._captured_adaptive_result = None
        self._captured_recovery = None
        self._last_continuous_state_signature = None
        self._last_continuous_state_publish_ns = None
        super().__init__()
        self.continuous_state_pub = self.create_publisher(
            Float32MultiArray,
            STATE_TOPIC,
            10,
        )

    def create_subscription(
        self,
        msg_type,
        topic,
        callback,
        qos_profile,
        *,
        callback_group=None,
        event_callbacks=None,
        raw=False
    ):
        # This explicit performance ablation removes the observed 0.21 s
        # depth-10 queue from the primary curve-control path.
        if (
            msg_type is LaserScan
            and getattr(callback, "__name__", "") == "middle_line_callback"
        ):
            qos_profile = latest_shield_qos()
        return super().create_subscription(
            msg_type,
            topic,
            callback,
            qos_profile,
            callback_group=callback_group,
            event_callbacks=event_callbacks,
            raw=raw,
        )

    def shield_scan_callback(self, msg):
        receipt_ns = self.get_clock().now().nanoseconds
        # Publish the immutable pair last so scan and receipt identity stay
        # bound if this callback is reused by a future execution environment.
        self.last_shield_scan = msg
        self.last_shield_scan_stamp_ns = receipt_ns
        self.latest_evidence_snapshot = (msg, int(receipt_ns))

    def publish_adaptive_speed_debug(
        self,
        result,
        stability,
        target_angle,
        previous_target_angle,
        target_angle_delta,
        target_angle_rate,
        dynamic_half_angle_deg,
        raw_direction_clearance,
        recovery,
    ):
        self._captured_adaptive_result = result
        self._captured_recovery = recovery
        return super().publish_adaptive_speed_debug(
            result,
            stability,
            target_angle,
            previous_target_angle,
            target_angle_delta,
            target_angle_rate,
            dynamic_half_angle_deg,
            raw_direction_clearance,
            recovery,
        )

    def _prepare_latest_evidence(self, data, now_ns):
        snapshot = self.latest_evidence_snapshot
        if snapshot is None:
            return None
        latest, receipt_ns = snapshot
        # Charge the full registered computation budget to the braking tail.
        # This keeps the evidence age conservative through handoff to publish.
        age_s = (
            (int(now_ns) - int(receipt_ns)) * 1.0e-9
            + self.continuous_config.compute_budget_s
        )
        latest_stamp_ns = scan_stamp_ns(latest)
        primary_stamp_ns = scan_stamp_ns(data)
        if latest_stamp_ns <= primary_stamp_ns:
            return None
        return prepare_scan_points(
            ranges=latest.ranges,
            angle_min_rad=latest.angle_min,
            angle_increment_rad=latest.angle_increment,
            range_max_m=latest.range_max,
            source_stamp_ns=latest_stamp_ns,
            receipt_age_s=age_s,
            config=self.continuous_config,
            receipt_stamp_ns=receipt_ns,
        )

    def _refresh_prepared_age(self, prepared, now_ns):
        if not isinstance(prepared, PreparedScan):
            return None
        receipt_ns = int(prepared.receipt_stamp_ns)
        if receipt_ns <= 0:
            return None
        age_s = (
            (int(now_ns) - int(receipt_ns)) * 1.0e-9
            + self.continuous_config.compute_budget_s
        )
        if (
            age_s < 0.0
            or age_s > self.continuous_config.maximum_scan_age_s
        ):
            return None
        return PreparedScan(
            points_vehicle_m=prepared.points_vehicle_m,
            source_stamp_ns=prepared.source_stamp_ns,
            receipt_age_s=float(age_s),
            receipt_stamp_ns=receipt_ns,
        )

    def _publish_continuous_state(
        self,
        prepared,
        evidence_lead_ms,
        base_steering,
        candidate_steering,
        continuity_applied,
        base_clearance,
        candidate_clearance,
        continuity_threshold,
        recovery_active,
        recovery_reason,
        recovery_certificate_positive,
        recovery_clearance,
        commitment,
        parent_speed,
        final_speed,
        evidence_compute_s,
        parent_candidate_valid,
    ):
        msg = Float32MultiArray()
        msg.data = [
            STATE_SCHEMA_VERSION,
            _finite_or(evidence_lead_ms),
            (
                float(prepared.receipt_age_s) * 1.0e3
                if isinstance(prepared, PreparedScan)
                else -1.0
            ),
            1.0 if isinstance(prepared, PreparedScan) else 0.0,
            _finite_or(base_steering),
            _finite_or(candidate_steering),
            1.0 if continuity_applied else 0.0,
            _finite_or(base_clearance),
            _finite_or(candidate_clearance),
            _finite_or(continuity_threshold),
            1.0 if recovery_active else 0.0,
            _RECOVERY_REASON_CODES.get(str(recovery_reason), -1.0),
            1.0 if recovery_certificate_positive else 0.0,
            _finite_or(recovery_clearance),
            float(commitment.state),
            _finite_or(parent_speed),
            _finite_or(final_speed),
            max(_finite_or(evidence_compute_s, 0.0) * 1.0e3, 0.0),
            1.0 if parent_candidate_valid else 0.0,
            1.0 if commitment.reason == "release_pending" else 0.0,
        ]
        self.continuous_state_pub.publish(msg)

    def _maybe_publish_continuous_state(
        self,
        now_ns,
        signature,
        *args,
    ):
        """Publish state transitions immediately and otherwise at 10 Hz."""

        now = int(now_ns)
        resolved_signature = tuple(signature)
        transition = (
            resolved_signature != self._last_continuous_state_signature
        )
        heartbeat_due = bool(
            self._last_continuous_state_publish_ns is None
            or now - int(self._last_continuous_state_publish_ns)
            >= STATE_HEARTBEAT_PERIOD_NS
        )
        if not transition and not heartbeat_due:
            return False
        self._publish_continuous_state(*args)
        self._last_continuous_state_signature = resolved_signature
        self._last_continuous_state_publish_ns = now
        return True

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        self.curve_fast_control_count += 1
        schedule_divider = int(
            self.continuous_config.curve_fast_speed_schedule_divider
        )
        held_speed = self.last_adaptive_command_speed
        speed_schedule_due = bool(
            not self.continuous_config.curve_fast_experiment_enabled
            or (self.curve_fast_control_count - 1) % schedule_divider == 0
            or held_speed is None
            or not math.isfinite(float(held_speed))
        )
        if not speed_schedule_due:
            # Steering still comes from this current scan.  Only the expensive
            # speed supervisor is zero-order held for one 20 ms sensor period.
            drive_msg = self.apply_command_steering_limit(drive_msg)
            drive_msg.drive.speed = float(held_speed)
            self.curve_fast_speed_hold_count += 1
            return drive_msg

        prior_stamp_ns = self.last_adaptive_stamp_ns
        prior_steering = float(self.last_adaptive_steering)
        self._captured_adaptive_result = None
        self._captured_recovery = None
        drive_msg = super().apply_adaptive_speed_schedule(
            data,
            raw_ranges,
            drive_msg,
        )

        result = self._captured_adaptive_result
        recovery = self._captured_recovery
        parent_stamp_ns = self.last_adaptive_stamp_ns
        if prior_stamp_ns is None or parent_stamp_ns is None:
            parent_dt_s = 0.01
            continuity_permitted = False
        else:
            parent_dt_s = float(
                max(
                    0.001,
                    min(
                        (int(parent_stamp_ns) - int(prior_stamp_ns)) * 1.0e-9,
                        0.10,
                    ),
                )
            )
            continuity_permitted = True

        base_steering = float(drive_msg.drive.steering_angle)
        candidate_steering = base_steering
        base_clearance = -1.0
        candidate_clearance = -1.0
        base_certificate = None
        candidate_certificate = None
        continuity_applied = False
        continuity_threshold = (
            self.continuous_config.continuity_hold_clearance_m
            if self.continuity_active
            else self.continuous_config.continuity_admission_clearance_m
        )
        obstacle_mode = bool(
            getattr(self, "Follow", False)
            or getattr(self, "chaoche", False)
            or getattr(self, "dynamic_obs", False)
        )
        parent_speed = float(drive_msg.drive.speed)
        parent_candidate_valid = bool(
            result is not None and result.candidate_valid
        )
        recovery_active = bool(recovery is not None and recovery.active)
        recovery_reason = (
            recovery.reason if recovery is not None else "not_requested"
        )
        recovery_cluster_active = bool(
            result is not None
            and self.adaptive_speed_config.enabled
            and not result.candidate_valid
        )
        v5_straight = bool(
            getattr(self, "GO_STARIGHT", 0) == 1
            and getattr(self, "last_in_straight", False)
        )
        latest_gate = getattr(self, "latest_straight_gate", None)
        fresh_straight_confirmed = bool(
            latest_gate is not None
            and latest_gate.count >= latest_gate.required
        )
        continuity_context = bool(
            continuity_permitted
            and continuity_context_allowed(
                base_steering,
                prior_steering,
                v5_straight=v5_straight,
                fresh_straight_confirmed=fresh_straight_confirmed,
                parent_candidate_valid=parent_candidate_valid,
                recovery_cluster_active=recovery_cluster_active,
                obstacle_mode=obstacle_mode,
                config=self.continuous_config,
            )
        )
        needs_recovery_evidence = bool(
            recovery_cluster_active
            and self.recovery_committer.state != RECOVERY_LATCH_1P2
        )
        needs_release_evidence = bool(
            not recovery_cluster_active
            and self.recovery_committer.state != RECOVERY_NORMAL
        )
        needs_evidence = bool(
            continuity_context
            or needs_recovery_evidence
            or needs_release_evidence
        )
        evidence_compute_s = 0.0
        evidence_start = time.perf_counter()
        prepared = (
            self._prepare_latest_evidence(
                data,
                self.get_clock().now().nanoseconds,
            )
            if needs_evidence
            else None
        )

        candidate = (
            continuity_steering_candidate(
                base_steering,
                prior_steering,
                self.continuous_config,
            )
            if continuity_context
            else None
        )
        if (
            continuity_context
            and parent_speed > 0.0
            and prepared is not None
            and candidate is not None
            and abs(candidate - base_steering) > 1.0e-6
        ):
            certification_speed = max(
                float(self.current_measured_speed() or 0.0),
                parent_speed,
                (
                    self.continuous_config.recovery_speed_mps
                    if recovery_cluster_active
                    else 0.0
                ),
            )
            base_certificate = certify_tail(
                prepared,
                base_steering,
                certification_speed,
                continuity_threshold,
                self.continuous_config,
            )
            candidate_certificate = certify_tail(
                prepared,
                candidate,
                certification_speed,
                continuity_threshold,
                self.continuous_config,
            )
            base_clearance = base_certificate.minimum_clearance_m
            candidate_clearance = candidate_certificate.minimum_clearance_m
            continuity_compute_s = time.perf_counter() - evidence_start
            evidence_compute_s += continuity_compute_s
            continuity_applied = bool(
                base_certificate.valid
                and candidate_certificate.valid
                and candidate_clearance + 1.0e-9 >= base_clearance
                and continuity_compute_s
                <= self.continuous_config.compute_budget_s
            )
            if continuity_applied:
                candidate_steering = float(candidate)
                drive_msg.drive.steering_angle = candidate_steering
                self.last_adaptive_steering = candidate_steering
                self.last_adaptive_steering_rate = (
                    candidate_steering - prior_steering
                ) / parent_dt_s
                self.last_adaptive_target_angle = candidate_steering
                self.continuity_applied_count += 1
        self.continuity_active = continuity_applied

        recovery_certificate_positive = False
        recovery_clearance = -1.0

        refreshed = (
            self._refresh_prepared_age(
                prepared,
                self.get_clock().now().nanoseconds,
            )
            if prepared is not None
            else None
        )
        certifiable_recovery = bool(
            recovery_cluster_active
            and self.recovery_committer.state != RECOVERY_LATCH_1P2
            and recovery_active
            and recovery_reason in _CERTIFIABLE_RECOVERY_REASONS
            and 0.0 < parent_speed
            <= self.continuous_config.recovery_fallback_speed_mps + 1.0e-6
            and refreshed is not None
        )
        if certifiable_recovery:
            recovery_threshold = (
                self.continuous_config.recovery_hold_clearance_m
                if self.recovery_committer.state != RECOVERY_NORMAL
                else self.continuous_config.recovery_admission_clearance_m
            )
            if (
                continuity_applied
                and candidate_certificate is not None
            ):
                recovery_certificate = candidate_certificate
            elif (
                not continuity_applied
                and base_certificate is not None
            ):
                recovery_certificate = base_certificate
            else:
                recovery_certificate = certify_tail(
                    prepared,
                    float(drive_msg.drive.steering_angle),
                    self.continuous_config.recovery_speed_mps,
                    recovery_threshold,
                    self.continuous_config,
                )
            recovery_clearance = recovery_certificate.minimum_clearance_m
            evidence_compute_s = time.perf_counter() - evidence_start
            recovery_certificate_positive = bool(
                recovery_clearance >= recovery_threshold
                and evidence_compute_s
                <= self.continuous_config.compute_budget_s
            )

        release_positive = bool(
            not recovery_active
            and parent_candidate_valid
            and refreshed is not None
        )
        commitment = self.recovery_committer.update(
            recovery_active=recovery_cluster_active,
            parent_speed_mps=parent_speed,
            certificate_positive=(
                recovery_certificate_positive
                if recovery_cluster_active
                else release_positive
            ),
            scan_stamp_ns=(
                refreshed.source_stamp_ns if refreshed is not None else 0
            ),
        )
        curve_fast_uplift = bool(
            self.continuous_config.curve_fast_experiment_enabled
            and recovery_cluster_active
            and recovery_active
            and recovery_reason in _CERTIFIABLE_RECOVERY_REASONS
            and parent_speed > 0.0
        )
        if curve_fast_uplift:
            final_speed = (
                self.continuous_config.curve_fast_recovery_speed_mps
            )
        elif (
            self.continuous_config.curve_fast_experiment_enabled
            and not recovery_cluster_active
        ):
            # The certificate committer may still be waiting for distinct
            # release evidence.  With a KeepLast(1) primary scan, the sibling
            # shield sample is not guaranteed to be newer, so that wait must
            # not pin an already-valid parent command to 1.2 m/s.
            final_speed = parent_speed
        else:
            final_speed = commitment.speed_mps
        drive_msg.drive.speed = float(final_speed)
        if (
            recovery_cluster_active
            and commitment.reason == "committed_1p4"
            and commitment.speed_mps > parent_speed + 1.0e-9
        ):
            self.recovery_uplift_count += 1
        if curve_fast_uplift:
            self.recovery_uplift_count += 1
        if abs(drive_msg.drive.speed - parent_speed) > 1.0e-12:
            self.last_adaptive_command_speed = float(
                drive_msg.drive.speed
            )

        self.previous_continuous_steering = float(
            drive_msg.drive.steering_angle
        )
        state_prepared = (
            refreshed if refreshed is not None else prepared
        )
        state_now_ns = self.get_clock().now().nanoseconds
        self._maybe_publish_continuous_state(
            state_now_ns,
            (
                isinstance(state_prepared, PreparedScan),
                continuity_applied,
                recovery_cluster_active,
                recovery_active,
                recovery_reason,
                recovery_certificate_positive,
                int(commitment.state),
                commitment.reason,
                curve_fast_uplift,
                parent_candidate_valid,
                abs(drive_msg.drive.speed - parent_speed) > 1.0e-12,
            ),
            state_prepared,
            (
                (prepared.source_stamp_ns - scan_stamp_ns(data)) * 1.0e-6
                if isinstance(prepared, PreparedScan)
                else -1.0
            ),
            base_steering,
            candidate_steering,
            continuity_applied,
            base_clearance,
            candidate_clearance,
            continuity_threshold,
            recovery_active,
            recovery_reason,
            recovery_certificate_positive,
            recovery_clearance,
            commitment,
            parent_speed,
            drive_msg.drive.speed,
            evidence_compute_s,
            parent_candidate_valid,
        )
        return drive_msg

    def destroy_node(self):
        self.get_logger().info(
            "continuous_v8 final_continuity=%d recovery_uplifts=%d "
            "speed_holds=%d/%d"
            % (
                self.continuity_applied_count,
                self.recovery_uplift_count,
                self.curve_fast_speed_hold_count,
                self.curve_fast_control_count,
            )
        )
        return super().destroy_node()


def main(args=None):
    """Run the evidence-gated continuous Mapless-RH candidate."""
    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = ContinuousMaplessRhNode()
    try:
        # Match the accepted Fresh parent callback ordering exactly.  A
        # separate executor changed which queued depth-10 scan the inherited
        # controller consumed and produced cross-lap path divergence.
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
