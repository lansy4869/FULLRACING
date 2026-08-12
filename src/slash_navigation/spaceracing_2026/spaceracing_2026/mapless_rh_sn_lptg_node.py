"""ROS integration for scan-native local passage-time gradient (SN-LPTG).

This is an additive experiment beside the frozen v9 controller.  It inherits
the current-scan Continuous Mapless-RH parent, evaluates one small steering
residual from the exact scan consumed by that parent, and always lets the
inherited speed supervisor and predictive shield retain final authority.

The residual is admitted only after two distinct, direction-consistent scan
observations.  Current parent recovery/negative evidence, a late handoff, or a
final steering mismatch revokes the provisional residual in the same frame.

``/mapless_rh/sn_lptg_state`` schema 14 is a finite ``Float32MultiArray``:

0 schema, 1 frame, 2 evaluated, 3 core reason, 4 node reason,
5 base steering, 6 minus steering, 7 plus steering, 8 proposed steering,
9 steering after parent, 10 final steering, 11 proposed residual,
12 common gate, 13 target heading,
14 base time, 15 minus time, 16 plus time, 17 candidate time,
18 time gradient, 19 predicted gain, 20 required gain,
21..24 base/minus/plus/candidate feasible,
25..28 base/minus/plus/candidate minimum clearance,
29 compute ms, 30 budget ms, 31 deadline miss,
32 scan age at evaluation ms, 33 handoff age ms,
34 evidence sequence, 35 latest-selection flag, 36 confirmation count,
37 core admitted, 38 confirmation authorized,
39 parent evaluated this frame, 40 parent candidate valid,
41 parent recovery active, 42 survived parent,
43 applied at final handoff, 44 revoked, 45 shadow mode,
46 input parent speed, 47 final speed, 48 selected gap index,
49 informed beam count, 50 rollout evaluation count,
51 terminal lateral delta, 52 terminal heading delta,
53 target-heading degradation, 54 analytic rejoin budget,
55 residual scale, 56 analytic refinement rollout count,
57 terminal/re-entry gate pass,
58 exposure evaluated, 59 exposure state valid, 60 exposure dt,
61 exposure decay time constant, 62 conservative exposure speed,
63 pre-exposure, 64 differential yaw rate, 65 exposure increment,
66 trial exposure, 67 committed post-exposure, 68 exposure limit,
69 hysteresis release, 70 prior latch, 71 resulting latch,
72 exposure gate pass, 73 exposure reason.

All unavailable/non-finite physical quantities use ``-1`` with separate
feasibility flags.  Error-bound parameters default to zero and therefore make
this an exploratory, uncalibrated selector until same-state counterfactual
experiments establish non-zero prediction bounds.
"""

import math

import rclpy
from std_msgs.msg import Float32MultiArray

from . import battle_fast2_node as _implementation
from .mapless_rh_continuous_node import ContinuousMaplessRhNode
from .mapless_rh_highspeed_fresh_node import _discard_legacy_print
from .sn_lptg import (
    SN_LPTG_FOOTPRINT_BACKEND,
    SN_LPTG_NUMBA_FASTMATH,
    SN_LPTG_NUMBA_PARALLEL,
    SN_LPTG_NUMBA_THREADS,
    SN_LPTG_NUMBA_VERSION,
    SnLptgArcEvaluation,
    SnLptgConfig,
    SnLptgDecision,
    evaluate_sn_lptg,
    prepare_sn_lptg_scan,
    warm_sn_lptg_kernels,
)
from .sn_lptg_residual_exposure import (
    EXPOSURE_REASON_CODES,
    LeakyResidualYawExposureGate,
)


METHOD_ID = "mapless_rh_sn_lptg_v10"
STATE_TOPIC = "/mapless_rh/sn_lptg_state"
STATE_SCHEMA_VERSION = 14.0
STATE_FIELD_COUNT = 74


CORE_REASON_CODES = {
    "selected_sn_lptg": 0.0,
    "nonfinite_parent": 1.0,
    "invalid_parent": 2.0,
    "negative_evidence": 3.0,
    "no_valid_scan": 4.0,
    "stale_scan": 5.0,
    "insufficient_scan_evidence": 6.0,
    "invalid_steering_interval": 7.0,
    "probe_out_of_bounds": 8.0,
    "no_common_gate": 9.0,
    "base_infeasible": 10.0,
    "probe_infeasible": 11.0,
    "nonfinite_probe_time": 12.0,
    "no_probe_descent": 13.0,
    "gradient_deadband": 14.0,
    "candidate_out_of_bounds": 15.0,
    "candidate_infeasible": 16.0,
    "candidate_clearance_below_base": 17.0,
    "robust_time_gate": 18.0,
    "compute_deadline": 19.0,
    "selected_sn_lptg_shrunk": 20.0,
    "terminal_reentry_gate": 21.0,
    "shrink_no_robust_gain": 22.0,
}

NODE_REASON_CODES = {
    "core_fallback": 0.0,
    "disabled": 1.0,
    "shadow": 2.0,
    "awaiting_confirmation": 3.0,
    "candidate_change": 4.0,
    "authorized": 5.0,
    "parent_negative": 6.0,
    "parent_steering_mismatch": 7.0,
    "stale_handoff": 8.0,
    "final_match": 9.0,
    "final_mismatch": 10.0,
    "residual_exposure_limit": 11.0,
}


def _finite_or(value, fallback=-1.0):
    try:
        resolved = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(fallback)
    return resolved if math.isfinite(resolved) else float(fallback)


def _bounded_bool(value):
    return 1.0 if bool(value) else 0.0


def _evaluation_at(decision, index):
    evaluations = tuple(getattr(decision, "evaluations", ()))
    if index < 0 or index >= len(evaluations):
        return None
    value = evaluations[index]
    return value if isinstance(value, SnLptgArcEvaluation) else None


def _final_candidate_evaluation(decision):
    """Resolve the unique valid exact rollout bound to the final proposal.

    The first three evaluations are the base and symmetric probes.  An
    unshrunk proposal is normally index 3, while bounded analytic refinement
    may place the selected rollout at either later index.  Equality is intentionally
    exact: a nearby rollout is different evidence and must not be relabelled.
    """

    proposed = float(decision.proposed_steering_rad)
    matches = tuple(
        evaluation
        for evaluation in tuple(getattr(decision, "evaluations", ()))[3:]
        if isinstance(evaluation, SnLptgArcEvaluation)
        and bool(evaluation.valid)
        and math.isfinite(float(evaluation.steering_rad))
        and float(evaluation.steering_rad) == proposed
    )
    if len(matches) > 1:
        raise RuntimeError(
            "SN-LPTG proposal has multiple matching valid exact rollouts"
        )
    if not matches:
        if bool(decision.admitted):
            raise RuntimeError(
                "admitted SN-LPTG proposal lacks one matching valid exact rollout"
            )
        return None
    return matches[0]


class ConsecutiveSnLptgGate:
    """Require distinct scans and a locally consistent residual direction."""

    def __init__(self, required=2, maximum_candidate_delta_rad=0.0175):
        self.required = int(required)
        self.maximum_candidate_delta_rad = float(maximum_candidate_delta_rad)
        if self.required < 1:
            raise ValueError("SN-LPTG confirmation count must be positive")
        if (
            not math.isfinite(self.maximum_candidate_delta_rad)
            or self.maximum_candidate_delta_rad < 0.0
        ):
            raise ValueError("SN-LPTG candidate tolerance is invalid")
        self.reset()

    def reset(self):
        self.count = 0
        self.last_evidence_sequence = None
        self.last_candidate_rad = None
        self.residual_sign = 0

    @staticmethod
    def _sign(value):
        return 0 if abs(float(value)) <= 1.0e-12 else int(math.copysign(1, value))

    def update(self, admitted, evidence_sequence, candidate_rad, residual_rad):
        try:
            evidence = int(evidence_sequence)
            candidate = float(candidate_rad)
            residual = float(residual_rad)
        except (TypeError, ValueError, OverflowError):
            self.reset()
            return False, "candidate_change"
        sign = self._sign(residual)
        valid = bool(
            admitted
            and evidence > 0
            and sign != 0
            and math.isfinite(candidate)
            and math.isfinite(residual)
        )
        if not valid:
            self.reset()
            return False, "candidate_change"
        if self.last_evidence_sequence == evidence:
            return self.count >= self.required, "duplicate_evidence"
        consistent = bool(
            self.last_candidate_rad is None
            or (
                sign == self.residual_sign
                and abs(candidate - self.last_candidate_rad)
                <= self.maximum_candidate_delta_rad + 1.0e-12
            )
        )
        if not consistent:
            self.count = 1
            reason = "candidate_change"
        else:
            self.count += 1
            reason = (
                "confirmed"
                if self.count >= self.required
                else "awaiting_confirmation"
            )
        self.last_evidence_sequence = evidence
        self.last_candidate_rad = candidate
        self.residual_sign = sign
        return self.count >= self.required, reason


class SnLptgMaplessRhNode(ContinuousMaplessRhNode):
    """Apply a confirmed SN-LPTG residual before inherited speed supervision."""

    def __init__(self):
        self._sn_frame_sequence = 0
        self._sn_callback_receipt_ns = 0
        self._sn_target_heading_rad = None
        self._sn_selected_gap_index = -1
        self._sn_pending_state = None
        self._sn_last_final_steering = 0.0
        self._sn_exposure_gate = None
        self.sn_lptg_evaluated_count = 0
        self.sn_lptg_admitted_count = 0
        self.sn_lptg_applied_count = 0
        self.sn_lptg_revoked_count = 0
        super().__init__()

        self.declare_parameter("sn_lptg_enabled", True)
        self.declare_parameter("sn_lptg_shadow_mode", False)
        self.declare_parameter("sn_lptg_gate_horizon_s", 0.90)
        self.declare_parameter("sn_lptg_gate_min_distance_m", 0.80)
        self.declare_parameter("sn_lptg_gate_max_distance_m", 2.50)
        self.declare_parameter("sn_lptg_neighbor_step_rad", 0.0175)
        self.declare_parameter("sn_lptg_gradient_gain_rad2_per_s", 0.015)
        self.declare_parameter("sn_lptg_maximum_residual_rad", 0.035)
        self.declare_parameter("sn_lptg_rollout_step_m", 0.05)
        self.declare_parameter("sn_lptg_maximum_path_length_m", 4.0)
        self.declare_parameter("sn_lptg_wheelbase_m", 0.25)
        self.declare_parameter("sn_lptg_vehicle_length_m", 0.55)
        self.declare_parameter("sn_lptg_vehicle_width_m", 0.293)
        self.declare_parameter("sn_lptg_laser_x_offset_m", 0.12)
        self.declare_parameter("sn_lptg_minimum_clearance_m", 0.05)
        self.declare_parameter("sn_lptg_hardware_max_speed_mps", 3.2)
        self.declare_parameter("sn_lptg_maximum_lateral_accel_mps2", 4.5)
        self.declare_parameter("sn_lptg_braking_deceleration_mps2", 5.0)
        self.declare_parameter("sn_lptg_longitudinal_acceleration_mps2", 3.0)
        self.declare_parameter("sn_lptg_minimum_speed_mps", 0.10)
        self.declare_parameter("sn_lptg_control_delay_s", 0.10)
        self.declare_parameter("sn_lptg_maximum_scan_age_s", 0.05)
        self.declare_parameter("sn_lptg_base_error_bound_s", 0.0)
        self.declare_parameter("sn_lptg_candidate_error_bound_s", 0.0)
        self.declare_parameter("sn_lptg_minimum_robust_time_gain_s", 0.002)
        self.declare_parameter("sn_lptg_minimum_informed_beams", 20)
        self.declare_parameter("sn_lptg_maximum_scan_points", 360)
        # A dense 358-point, 0.05 m four-rollout decision measures about
        # 12--13 ms on this Jetson.  Fifteen milliseconds is a truthful bound
        # below the 20 ms control period; 5 ms would reject every candidate.
        self.declare_parameter("sn_lptg_compute_budget_ms", 15.0)
        self.declare_parameter("sn_lptg_terminal_lateral_limit_m", 0.045)
        self.declare_parameter("sn_lptg_terminal_heading_limit_rad", 0.06)
        self.declare_parameter(
            "sn_lptg_terminal_heading_degradation_limit_rad", 0.02
        )
        self.declare_parameter("sn_lptg_terminal_rejoin_time_limit_s", 0.65)
        self.declare_parameter("sn_lptg_terminal_scale_safety_factor", 0.98)
        self.declare_parameter("sn_lptg_terminal_refinement_rollouts", 2)
        self.declare_parameter("sn_lptg_confirm_scans", 2)
        self.declare_parameter("sn_lptg_exposure_decay_tau_s", 0.65)
        self.declare_parameter("sn_lptg_exposure_limit_rad", 0.035)
        self.declare_parameter("sn_lptg_exposure_release_rad", 0.021)
        self.declare_parameter("sn_lptg_exposure_maximum_dt_s", 0.10)
        self.declare_parameter("sn_lptg_state_topic", STATE_TOPIC)

        command_limit = float(getattr(self, "command_steering_limit", 0.0))
        maximum_steering = command_limit if command_limit > 0.0 else 0.4189
        self.sn_lptg_config = SnLptgConfig(
            gate_horizon_s=float(self.get_parameter("sn_lptg_gate_horizon_s").value),
            gate_min_distance_m=float(self.get_parameter("sn_lptg_gate_min_distance_m").value),
            gate_max_distance_m=float(self.get_parameter("sn_lptg_gate_max_distance_m").value),
            neighbor_step_rad=float(self.get_parameter("sn_lptg_neighbor_step_rad").value),
            gradient_gain_rad2_per_s=float(self.get_parameter("sn_lptg_gradient_gain_rad2_per_s").value),
            maximum_residual_rad=float(self.get_parameter("sn_lptg_maximum_residual_rad").value),
            rollout_step_m=float(self.get_parameter("sn_lptg_rollout_step_m").value),
            maximum_path_length_m=float(self.get_parameter("sn_lptg_maximum_path_length_m").value),
            wheelbase_m=float(self.get_parameter("sn_lptg_wheelbase_m").value),
            vehicle_length_m=float(self.get_parameter("sn_lptg_vehicle_length_m").value),
            vehicle_width_m=float(self.get_parameter("sn_lptg_vehicle_width_m").value),
            laser_x_offset_m=float(self.get_parameter("sn_lptg_laser_x_offset_m").value),
            maximum_steering_rad=maximum_steering,
            minimum_clearance_m=float(self.get_parameter("sn_lptg_minimum_clearance_m").value),
            hardware_max_speed_mps=float(self.get_parameter("sn_lptg_hardware_max_speed_mps").value),
            lateral_accel_mps2=float(self.get_parameter("sn_lptg_maximum_lateral_accel_mps2").value),
            braking_decel_mps2=float(self.get_parameter("sn_lptg_braking_deceleration_mps2").value),
            longitudinal_accel_mps2=float(self.get_parameter("sn_lptg_longitudinal_acceleration_mps2").value),
            minimum_speed_mps=float(self.get_parameter("sn_lptg_minimum_speed_mps").value),
            control_delay_s=float(self.get_parameter("sn_lptg_control_delay_s").value),
            maximum_scan_age_s=float(self.get_parameter("sn_lptg_maximum_scan_age_s").value),
            base_error_bound_s=float(self.get_parameter("sn_lptg_base_error_bound_s").value),
            candidate_error_bound_s=float(self.get_parameter("sn_lptg_candidate_error_bound_s").value),
            minimum_robust_time_gain_s=float(self.get_parameter("sn_lptg_minimum_robust_time_gain_s").value),
            minimum_informed_beams=int(self.get_parameter("sn_lptg_minimum_informed_beams").value),
            maximum_scan_points=int(self.get_parameter("sn_lptg_maximum_scan_points").value),
            compute_budget_ms=float(self.get_parameter("sn_lptg_compute_budget_ms").value),
            maximum_terminal_lateral_delta_m=float(
                self.get_parameter("sn_lptg_terminal_lateral_limit_m").value
            ),
            maximum_terminal_heading_delta_rad=float(
                self.get_parameter("sn_lptg_terminal_heading_limit_rad").value
            ),
            maximum_terminal_heading_degradation_rad=float(
                self.get_parameter(
                    "sn_lptg_terminal_heading_degradation_limit_rad"
                ).value
            ),
            maximum_terminal_rejoin_time_s=float(
                self.get_parameter("sn_lptg_terminal_rejoin_time_limit_s").value
            ),
            terminal_scale_safety_factor=float(
                self.get_parameter(
                    "sn_lptg_terminal_scale_safety_factor"
                ).value
            ),
            maximum_refinement_rollouts=int(
                self.get_parameter(
                    "sn_lptg_terminal_refinement_rollouts"
                ).value
            ),
        )
        self.sn_lptg_enabled = bool(self.get_parameter("sn_lptg_enabled").value)
        self.sn_lptg_shadow_mode = bool(self.get_parameter("sn_lptg_shadow_mode").value)
        self._sn_confirmation_gate = ConsecutiveSnLptgGate(
            required=int(self.get_parameter("sn_lptg_confirm_scans").value),
            maximum_candidate_delta_rad=self.sn_lptg_config.neighbor_step_rad,
        )
        self._sn_exposure_gate = LeakyResidualYawExposureGate(
            wheelbase_m=self.sn_lptg_config.wheelbase_m,
            decay_tau_s=float(
                self.get_parameter("sn_lptg_exposure_decay_tau_s").value
            ),
            exposure_limit_rad=float(
                self.get_parameter("sn_lptg_exposure_limit_rad").value
            ),
            exposure_release_rad=float(
                self.get_parameter("sn_lptg_exposure_release_rad").value
            ),
            maximum_dt_s=float(
                self.get_parameter("sn_lptg_exposure_maximum_dt_s").value
            ),
        )
        self.sn_lptg_state_pub = self.create_publisher(
            Float32MultiArray,
            str(self.get_parameter("sn_lptg_state_topic").value),
            10,
        )
        # Numba distinguishes readonly and mutable array signatures.  Compile
        # the real readonly signature now, never on the first control frame.
        warm_sn_lptg_kernels()
        self.get_logger().info(
            "SN-LPTG footprint backend=%s numba=%s fastmath=%s parallel=%s threads=%d warmed=true"
            % (
                SN_LPTG_FOOTPRINT_BACKEND,
                SN_LPTG_NUMBA_VERSION,
                str(SN_LPTG_NUMBA_FASTMATH).lower(),
                str(SN_LPTG_NUMBA_PARALLEL).lower(),
                SN_LPTG_NUMBA_THREADS,
            )
        )

    def middle_line_callback(self, data):
        self._sn_frame_sequence += 1
        self._sn_callback_receipt_ns = self.get_clock().now().nanoseconds
        # FreshScanBattleVehicleNode uses this name to bind the selected
        # primary scan to its real callback receipt time.
        self._route_callback_receipt_ns = self._sn_callback_receipt_ns
        self._sn_target_heading_rad = None
        self._sn_selected_gap_index = -1
        return super().middle_line_callback(data)

    def apply_advisor_candidate_scoring(
        self,
        angle,
        max_dir_index,
        max_dir_num,
        dis_90,
        max_dis,
    ):
        resolved_angle, resolved_index = super().apply_advisor_candidate_scoring(
            angle,
            max_dir_index,
            max_dir_num,
            dis_90,
            max_dis,
        )
        self._sn_target_heading_rad = float(resolved_angle)
        self._sn_selected_gap_index = int(round(float(resolved_index)))
        return resolved_angle, resolved_index

    def _selected_scan_age_s(self, now_ns):
        receipt = int(getattr(self, "selected_control_scan_receipt_stamp_ns", 0))
        if receipt <= 0:
            receipt = int(self._sn_callback_receipt_ns)
        age = (int(now_ns) - receipt) * 1.0e-9
        return max(age, 0.0), receipt

    def _prepare_sn_scan(self, data, raw_ranges, now_ns):
        age_s, receipt_ns = self._selected_scan_age_s(now_ns)
        source_ns = int(getattr(self, "selected_control_scan_source_stamp_ns", 0))
        return prepare_sn_lptg_scan(
            raw_ranges,
            float(data.angle_min),
            float(data.angle_increment),
            float(data.range_min),
            float(data.range_max),
            source_ns,
            age_s,
            receipt_stamp_ns=receipt_ns,
            config=self.sn_lptg_config,
        )

    def _negative_parent_context(self):
        return bool(
            getattr(self, "Follow", False)
            or getattr(self, "chaoche", False)
            or getattr(self, "dynamic_obs", False)
        )

    def _rebind_parent_steering_history(
        self,
        actual_steering,
        prior_stamp_ns,
        prior_actual_steering,
    ):
        """Bind inherited steering history to the command that survives."""

        current_stamp_ns = self.last_adaptive_stamp_ns
        if current_stamp_ns is None or current_stamp_ns == prior_stamp_ns:
            return
        if prior_stamp_ns is None:
            dt_s = 0.01
        else:
            dt_s = max(
                0.001,
                min(
                    (int(current_stamp_ns) - int(prior_stamp_ns)) * 1.0e-9,
                    0.10,
                ),
            )
        actual = float(actual_steering)
        self.last_adaptive_steering = actual
        self.last_adaptive_steering_rate = (
            actual - float(prior_actual_steering)
        ) / dt_s
        self.last_adaptive_target_angle = actual
        self.previous_continuous_steering = actual

    def _evaluate_current_sn_lptg(self, data, raw_ranges, drive_msg):
        base = float(drive_msg.drive.steering_angle)
        parent_speed = float(drive_msg.drive.speed)
        now_ns = self.get_clock().now().nanoseconds
        prepared = self._prepare_sn_scan(data, raw_ranges, now_ns)
        measured = self.current_measured_speed()
        if measured is None or not math.isfinite(float(measured)):
            measured = max(parent_speed, 0.0)
        target = self._sn_target_heading_rad
        if target is None or not math.isfinite(float(target)):
            target = base
        steering_limit = float(getattr(self, "command_steering_limit", 0.0))
        interval = (
            (-steering_limit, steering_limit)
            if steering_limit > 0.0 and math.isfinite(steering_limit)
            else None
        )
        decision = evaluate_sn_lptg(
            prepared,
            base,
            parent_speed,
            max(float(measured), 0.0),
            float(target),
            previous_steering_rad=float(self._sn_last_final_steering),
            negative_evidence=self._negative_parent_context(),
            allowed_steering_interval_rad=interval,
            config=self.sn_lptg_config,
        )
        self.sn_lptg_evaluated_count += 1
        return decision, prepared

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        base_steering = float(drive_msg.drive.steering_angle)
        input_speed = float(drive_msg.drive.speed)
        prior_parent_stamp = self.last_adaptive_stamp_ns
        prior_parent_steering = float(self.last_adaptive_steering)
        decision, prepared = self._evaluate_current_sn_lptg(
            data,
            raw_ranges,
            drive_msg,
        )
        # Validate evidence identity before a core-admitted residual can enter
        # the inherited parent path.  A malformed decision therefore fails
        # closed without handing off a new steering command.
        if decision.admitted:
            _final_candidate_evaluation(decision)
        evidence_sequence = int(
            getattr(self, "selected_control_scan_evidence_sequence", 0)
        )
        core_admitted = bool(self.sn_lptg_enabled and decision.admitted)
        confirmed, confirmation_reason = self._sn_confirmation_gate.update(
            core_admitted,
            evidence_sequence,
            decision.proposed_steering_rad,
            decision.proposed_residual_rad,
        )
        confirmation_authorized = bool(
            core_admitted and confirmed and not self.sn_lptg_shadow_mode
        )
        if decision.admitted:
            self.sn_lptg_admitted_count += 1
        if not self.sn_lptg_enabled:
            node_reason = "disabled"
        elif not decision.admitted:
            node_reason = "core_fallback"
        elif self.sn_lptg_shadow_mode:
            node_reason = "shadow"
        elif not confirmed:
            node_reason = (
                "candidate_change"
                if confirmation_reason == "candidate_change"
                else "awaiting_confirmation"
            )
        else:
            node_reason = "authorized"
        if confirmation_authorized:
            drive_msg.drive.steering_angle = float(decision.selected_steering_rad)

        # The inherited Continuous parent retains speed/recovery authority.
        drive_msg = super().apply_adaptive_speed_schedule(
            data,
            raw_ranges,
            drive_msg,
        )
        parent_evaluated = bool(
            self.last_adaptive_stamp_ns is not None
            and self.last_adaptive_stamp_ns != prior_parent_stamp
        )
        parent_candidate_valid = False
        parent_recovery = False
        if parent_evaluated:
            result = self._captured_adaptive_result
            recovery = self._captured_recovery
            parent_candidate_valid = bool(
                result is not None and result.candidate_valid
            )
            parent_recovery = bool(recovery is not None and recovery.active)

        survived_parent = bool(confirmation_authorized)
        if confirmation_authorized and parent_evaluated and (
            not parent_candidate_valid or parent_recovery
        ):
            drive_msg.drive.steering_angle = base_steering
            survived_parent = False
            node_reason = "parent_negative"
            self._sn_confirmation_gate.reset()
        elif confirmation_authorized and abs(
            float(drive_msg.drive.steering_angle)
            - float(decision.selected_steering_rad)
        ) > 1.0e-6:
            drive_msg.drive.steering_angle = base_steering
            survived_parent = False
            node_reason = "parent_steering_mismatch"
            self._sn_confirmation_gate.reset()

        handoff_age_s, _ = self._selected_scan_age_s(
            self.get_clock().now().nanoseconds
        )
        if survived_parent and (
            handoff_age_s > self.sn_lptg_config.maximum_scan_age_s
            or decision.compute_time_ms > self.sn_lptg_config.compute_budget_ms
        ):
            drive_msg.drive.steering_angle = base_steering
            survived_parent = False
            node_reason = "stale_handoff"
            self._sn_confirmation_gate.reset()

        revoked = bool(confirmation_authorized and not survived_parent)
        # Parent/deadline/stale negative evidence clears the authority before
        # final handoff.  ``revoked`` preserves the transition for audit; a
        # later final-command mismatch separately retains pre-final authority
        # while publishing revoked=true and applied=false.
        authorized = bool(confirmation_authorized and survived_parent)
        if revoked:
            self._rebind_parent_steering_history(
                base_steering,
                prior_parent_stamp,
                prior_parent_steering,
            )
            self.sn_lptg_revoked_count += 1
        self._sn_pending_state = {
            "decision": decision,
            "prepared": prepared,
            "base_steering": base_steering,
            "input_speed": input_speed,
            "node_reason": node_reason,
            "evidence_sequence": evidence_sequence,
            "confirmation_count": int(self._sn_confirmation_gate.count),
            "core_admitted": core_admitted,
            "authorized": authorized,
            "parent_evaluated": parent_evaluated,
            "parent_candidate_valid": parent_candidate_valid,
            "parent_recovery": parent_recovery,
            "survived_parent": survived_parent,
            "steering_after_parent": float(drive_msg.drive.steering_angle),
            "speed_after_parent": float(drive_msg.drive.speed),
            "handoff_age_s": handoff_age_s,
            "revoked": revoked,
            "prior_parent_stamp": prior_parent_stamp,
            "prior_parent_steering": prior_parent_steering,
        }
        return drive_msg

    def _publish_sn_lptg_state(self, state, final_steering, final_speed):
        decision = state["decision"]
        evaluations = tuple(decision.evaluations)
        base, minus, plus = (
            _evaluation_at(decision, index) for index in range(3)
        )
        candidate = _final_candidate_evaluation(decision)
        exposure = state["exposure"]

        def steering(evaluation, fallback=-1.0):
            return (
                _finite_or(evaluation.steering_rad, fallback)
                if evaluation is not None
                else float(fallback)
            )

        def passage(evaluation):
            return (
                _finite_or(evaluation.passage_time_s)
                if evaluation is not None and evaluation.valid
                else -1.0
            )

        def clearance(evaluation):
            return (
                _finite_or(evaluation.minimum_clearance_m)
                if evaluation is not None and evaluation.valid
                else -1.0
            )

        final_match = bool(
            state["survived_parent"]
            and abs(float(final_steering) - decision.selected_steering_rad)
            <= 1.0e-6
        )
        applied = bool(state["authorized"] and final_match)
        revoked = bool(state["revoked"] or (state["authorized"] and not applied))
        node_reason = state["node_reason"]
        if applied:
            node_reason = "final_match"
            self.sn_lptg_applied_count += 1
        elif state["survived_parent"] and state["authorized"]:
            node_reason = "final_mismatch"
            self._sn_confirmation_gate.reset()
            if not state["revoked"]:
                self.sn_lptg_revoked_count += 1

        message = Float32MultiArray()
        message.data = [
            STATE_SCHEMA_VERSION,
            float(self._sn_frame_sequence),
            1.0,
            CORE_REASON_CODES.get(str(decision.reason), -1.0),
            NODE_REASON_CODES.get(str(node_reason), -1.0),
            _finite_or(state["base_steering"]),
            steering(minus, state["base_steering"] - self.sn_lptg_config.neighbor_step_rad),
            steering(plus, state["base_steering"] + self.sn_lptg_config.neighbor_step_rad),
            _finite_or(decision.proposed_steering_rad),
            _finite_or(state["steering_after_parent"]),
            _finite_or(final_steering),
            _finite_or(decision.proposed_residual_rad, 0.0),
            _finite_or(decision.common_gate_distance_m),
            _finite_or(decision.target_heading_rad),
            passage(base),
            passage(minus),
            passage(plus),
            passage(candidate),
            _finite_or(decision.time_gradient_s_per_rad),
            _finite_or(decision.predicted_time_gain_s),
            _finite_or(decision.required_time_gain_s),
            _bounded_bool(base is not None and base.valid),
            _bounded_bool(minus is not None and minus.valid),
            _bounded_bool(plus is not None and plus.valid),
            _bounded_bool(candidate is not None and candidate.valid),
            clearance(base),
            clearance(minus),
            clearance(plus),
            clearance(candidate),
            max(_finite_or(decision.compute_time_ms, 0.0), 0.0),
            float(self.sn_lptg_config.compute_budget_ms),
            _bounded_bool(
                decision.compute_time_ms > self.sn_lptg_config.compute_budget_ms
            ),
            max(_finite_or(decision.scan_age_s, 0.0) * 1.0e3, 0.0),
            max(_finite_or(state["handoff_age_s"], 0.0) * 1.0e3, 0.0),
            float(state["evidence_sequence"]),
            _bounded_bool(getattr(self, "selected_control_scan_is_latest", False)),
            float(state["confirmation_count"]),
            _bounded_bool(state["core_admitted"]),
            _bounded_bool(state["authorized"]),
            _bounded_bool(state["parent_evaluated"]),
            _bounded_bool(state["parent_candidate_valid"]),
            _bounded_bool(state["parent_recovery"]),
            _bounded_bool(state["survived_parent"]),
            _bounded_bool(applied),
            _bounded_bool(revoked),
            _bounded_bool(self.sn_lptg_shadow_mode),
            _finite_or(state["input_speed"]),
            _finite_or(final_speed),
            float(self._sn_selected_gap_index),
            float(getattr(state["prepared"], "informed_beam_count", 0)),
            float(decision.rollout_evaluation_count),
            _finite_or(decision.terminal_lateral_delta_m),
            _finite_or(decision.terminal_heading_delta_rad),
            _finite_or(decision.terminal_heading_degradation_rad),
            _finite_or(decision.terminal_rejoin_time_s),
            _finite_or(decision.residual_scale, 0.0),
            float(decision.residual_refinement_rollouts),
            _bounded_bool(decision.terminal_reentry_gate_passed),
            _bounded_bool(exposure.evaluated),
            _bounded_bool(exposure.state_valid),
            _finite_or(exposure.dt_s),
            _finite_or(exposure.decay_tau_s),
            _finite_or(exposure.speed_mps),
            _finite_or(exposure.exposure_pre_rad),
            _finite_or(exposure.yaw_rate_delta_radps),
            _finite_or(exposure.exposure_increment_rad),
            _finite_or(exposure.exposure_trial_rad),
            _finite_or(exposure.exposure_post_rad),
            _finite_or(exposure.exposure_limit_rad),
            _finite_or(exposure.exposure_release_rad),
            float(exposure.latch_before),
            float(exposure.latch_after),
            _bounded_bool(exposure.gate_passed),
            EXPOSURE_REASON_CODES.get(str(exposure.reason), -1.0),
        ]
        if len(message.data) != STATE_FIELD_COUNT:
            raise RuntimeError("SN-LPTG state schema length changed")
        if not all(math.isfinite(float(value)) for value in message.data):
            raise RuntimeError("SN-LPTG state contains a non-finite value")
        self.sn_lptg_state_pub.publish(message)

    def apply_predictive_shield(self, data, raw_ranges, drive_msg):
        drive_msg = super().apply_predictive_shield(data, raw_ranges, drive_msg)
        drive_msg = self.apply_command_steering_limit(drive_msg)
        state = self._sn_pending_state
        if state is not None:
            final_now_ns = self.get_clock().now().nanoseconds
            final_age_s, _ = self._selected_scan_age_s(
                final_now_ns
            )
            state["handoff_age_s"] = final_age_s
            if (
                state["survived_parent"]
                and final_age_s > self.sn_lptg_config.maximum_scan_age_s
            ):
                # Preserve any speed reduction already requested by the
                # predictive shield, but never hand off an aged residual.
                drive_msg.drive.steering_angle = float(state["base_steering"])
                state["survived_parent"] = False
                state["revoked"] = True
                state["authorized"] = False
                state["node_reason"] = "stale_handoff"
                self._sn_confirmation_gate.reset()
                self._rebind_parent_steering_history(
                    state["base_steering"],
                    state["prior_parent_stamp"],
                    state["prior_parent_steering"],
                )
                self.sn_lptg_revoked_count += 1
            final_steering = float(drive_msg.drive.steering_angle)
            final_speed = float(drive_msg.drive.speed)
            candidate_requested = bool(
                state["authorized"]
                and state["survived_parent"]
                and math.isfinite(final_steering)
                and abs(
                    final_steering
                    - float(state["decision"].selected_steering_rad)
                )
                <= 1.0e-6
            )
            speed_evidence = (
                float(state["input_speed"]),
                float(state["speed_after_parent"]),
                final_speed,
            )
            exposure_speed = (
                max(speed_evidence)
                if all(
                    math.isfinite(value) and value >= 0.0
                    for value in speed_evidence
                )
                else math.nan
            )
            exposure = self._sn_exposure_gate.update(
                timestamp_ns=final_now_ns,
                candidate_requested=candidate_requested,
                base_steering_rad=state["base_steering"],
                candidate_steering_rad=state["decision"].selected_steering_rad,
                speed_mps=exposure_speed,
            )
            state["exposure"] = exposure
            if candidate_requested and not exposure.gate_passed:
                # The exposure layer is last in the steering authority chain.
                # Preserve all inherited speed reductions but revoke this
                # residual in the same control frame.
                drive_msg.drive.steering_angle = float(state["base_steering"])
                final_steering = float(state["base_steering"])
                state["survived_parent"] = False
                state["revoked"] = True
                state["authorized"] = False
                state["node_reason"] = "residual_exposure_limit"
                self._sn_confirmation_gate.reset()
                self._rebind_parent_steering_history(
                    state["base_steering"],
                    state["prior_parent_stamp"],
                    state["prior_parent_steering"],
                )
                self.sn_lptg_revoked_count += 1
            self._publish_sn_lptg_state(state, final_steering, final_speed)
            self._sn_pending_state = None
        else:
            final_steering = float(drive_msg.drive.steering_angle)
        self._sn_last_final_steering = final_steering
        return drive_msg

    def destroy_node(self):
        self.get_logger().info(
            "sn_lptg_v10 evaluated=%d admitted=%d applied=%d revoked=%d"
            % (
                self.sn_lptg_evaluated_count,
                self.sn_lptg_admitted_count,
                self.sn_lptg_applied_count,
                self.sn_lptg_revoked_count,
            )
        )
        return super().destroy_node()


def main(args=None):
    """Run the independent SN-LPTG experiment."""

    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = SnLptgMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
