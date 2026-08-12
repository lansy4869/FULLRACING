"""Asynchronous process-shadow SN-LPTG beside the unchanged v8 controller.

This v11 experiment never writes an SN-LPTG candidate into a drive message.
Every command follows :class:`ContinuousMaplessRhNode` exactly.  At most one
immutable scan job runs in a spawn-process worker; a busy worker drops the new
shadow job instead of forming a queue.  Completed results are published later
as schema-14 shadow evidence bound to the frame that submitted the job.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import multiprocessing

import rclpy
from std_msgs.msg import Float32MultiArray

from . import battle_fast2_node as _implementation
from .mapless_rh_continuous_node import ContinuousMaplessRhNode
from .mapless_rh_highspeed_fresh_node import _discard_legacy_print
from .mapless_rh_sn_lptg_node import (
    CORE_REASON_CODES,
    NODE_REASON_CODES,
    STATE_FIELD_COUNT,
    STATE_SCHEMA_VERSION,
    STATE_TOPIC,
    ConsecutiveSnLptgGate,
    _bounded_bool,
    _evaluation_at,
    _final_candidate_evaluation,
    _finite_or,
)
from .sn_lptg import SnLptgConfig
from .sn_lptg_async_shadow import SnLptgSingleFlightWorker
from .sn_lptg_residual_exposure import (
    EXPOSURE_REASON_CODES,
    LeakyResidualYawExposureGate,
)
from .sn_lptg_shadow import (
    SnLptgShadowJob,
    initialize_sn_lptg_shadow_worker,
)


METHOD_ID = "mapless_rh_sn_lptg_async_shadow_v11"
WORKER_COUNT = 1
WORKER_START_METHOD = "spawn"


@dataclass(frozen=True)
class AsyncShadowFrameContext:
    """Immutable v8 evidence belonging to one submitted shadow job."""

    frame_sequence: int
    base_steering_rad: float
    input_speed_mps: float
    evidence_sequence: int
    selected_gap_index: int
    selected_is_latest: bool
    parent_evaluated: bool
    parent_candidate_valid: bool
    parent_recovery: bool
    steering_after_parent_rad: float
    speed_after_parent_mps: float
    final_steering_rad: float
    final_speed_mps: float


_CONFIG_PARAMETERS = (
    ("sn_lptg_gate_horizon_s", "gate_horizon_s", 0.90, float),
    ("sn_lptg_gate_min_distance_m", "gate_min_distance_m", 0.80, float),
    ("sn_lptg_gate_max_distance_m", "gate_max_distance_m", 2.50, float),
    ("sn_lptg_neighbor_step_rad", "neighbor_step_rad", 0.0175, float),
    (
        "sn_lptg_gradient_gain_rad2_per_s",
        "gradient_gain_rad2_per_s",
        0.015,
        float,
    ),
    ("sn_lptg_maximum_residual_rad", "maximum_residual_rad", 0.035, float),
    ("sn_lptg_rollout_step_m", "rollout_step_m", 0.05, float),
    ("sn_lptg_maximum_path_length_m", "maximum_path_length_m", 4.0, float),
    ("sn_lptg_wheelbase_m", "wheelbase_m", 0.25, float),
    ("sn_lptg_vehicle_length_m", "vehicle_length_m", 0.55, float),
    ("sn_lptg_vehicle_width_m", "vehicle_width_m", 0.293, float),
    ("sn_lptg_laser_x_offset_m", "laser_x_offset_m", 0.12, float),
    ("sn_lptg_minimum_clearance_m", "minimum_clearance_m", 0.05, float),
    ("sn_lptg_hardware_max_speed_mps", "hardware_max_speed_mps", 3.2, float),
    (
        "sn_lptg_maximum_lateral_accel_mps2",
        "lateral_accel_mps2",
        4.5,
        float,
    ),
    (
        "sn_lptg_braking_deceleration_mps2",
        "braking_decel_mps2",
        5.0,
        float,
    ),
    (
        "sn_lptg_longitudinal_acceleration_mps2",
        "longitudinal_accel_mps2",
        3.0,
        float,
    ),
    ("sn_lptg_minimum_speed_mps", "minimum_speed_mps", 0.10, float),
    ("sn_lptg_control_delay_s", "control_delay_s", 0.10, float),
    ("sn_lptg_maximum_scan_age_s", "maximum_scan_age_s", 0.05, float),
    ("sn_lptg_base_error_bound_s", "base_error_bound_s", 0.0, float),
    (
        "sn_lptg_candidate_error_bound_s",
        "candidate_error_bound_s",
        0.0,
        float,
    ),
    (
        "sn_lptg_minimum_robust_time_gain_s",
        "minimum_robust_time_gain_s",
        0.002,
        float,
    ),
    ("sn_lptg_minimum_informed_beams", "minimum_informed_beams", 20, int),
    ("sn_lptg_maximum_scan_points", "maximum_scan_points", 360, int),
    ("sn_lptg_compute_budget_ms", "compute_budget_ms", 15.0, float),
    (
        "sn_lptg_terminal_lateral_limit_m",
        "maximum_terminal_lateral_delta_m",
        0.045,
        float,
    ),
    (
        "sn_lptg_terminal_heading_limit_rad",
        "maximum_terminal_heading_delta_rad",
        0.06,
        float,
    ),
    (
        "sn_lptg_terminal_heading_degradation_limit_rad",
        "maximum_terminal_heading_degradation_rad",
        0.02,
        float,
    ),
    (
        "sn_lptg_terminal_rejoin_time_limit_s",
        "maximum_terminal_rejoin_time_s",
        0.65,
        float,
    ),
    (
        "sn_lptg_terminal_scale_safety_factor",
        "terminal_scale_safety_factor",
        0.98,
        float,
    ),
    (
        "sn_lptg_terminal_refinement_rollouts",
        "maximum_refinement_rollouts",
        2,
        int,
    ),
)


class AsyncShadowSnLptgMaplessRhNode(ContinuousMaplessRhNode):
    """Run v8 commands while evaluating SN-LPTG only in one worker process."""

    def __init__(self):
        self._sn_frame_sequence = 0
        self._sn_callback_receipt_ns = 0
        self._sn_target_heading_rad = None
        self._sn_selected_gap_index = -1
        self._sn_last_final_steering = 0.0
        self._sn_current_submission = None
        self._sn_authorization_epoch = 0
        self._sn_executor = None
        self._sn_worker_ready_future = None
        self._sn_worker = None
        self.sn_lptg_published_count = 0
        self.sn_lptg_invalid_result_count = 0
        super().__init__()

        self.declare_parameter("sn_lptg_enabled", True)
        self.declare_parameter("sn_lptg_shadow_mode", True)
        for ros_name, _config_name, default, _converter in _CONFIG_PARAMETERS:
            self.declare_parameter(ros_name, default)
        self.declare_parameter("sn_lptg_confirm_scans", 2)
        self.declare_parameter("sn_lptg_exposure_decay_tau_s", 0.65)
        self.declare_parameter("sn_lptg_exposure_limit_rad", 0.035)
        self.declare_parameter("sn_lptg_exposure_release_rad", 0.021)
        self.declare_parameter("sn_lptg_exposure_maximum_dt_s", 0.10)
        self.declare_parameter("sn_lptg_state_topic", STATE_TOPIC)

        config_values = {
            config_name: converter(self.get_parameter(ros_name).value)
            for ros_name, config_name, _default, converter in _CONFIG_PARAMETERS
        }
        command_limit = float(getattr(self, "command_steering_limit", 0.0))
        config_values["maximum_steering_rad"] = (
            command_limit
            if command_limit > 0.0 and math.isfinite(command_limit)
            else 0.4189
        )
        self.sn_lptg_config = SnLptgConfig(**config_values)
        self.sn_lptg_enabled = bool(self.get_parameter("sn_lptg_enabled").value)
        requested_shadow = bool(
            self.get_parameter("sn_lptg_shadow_mode").value
        )
        if not requested_shadow:
            self.get_logger().warning(
                "v11 is shadow-only; sn_lptg_shadow_mode=false is ignored"
            )
        self.sn_lptg_shadow_mode = True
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
        if self.sn_lptg_enabled:
            self._start_shadow_worker()

    def _start_shadow_worker(self):
        """Begin worker warm-up without delaying the first v8 command."""

        executor = None
        try:
            executor = ProcessPoolExecutor(
                max_workers=WORKER_COUNT,
                mp_context=multiprocessing.get_context(WORKER_START_METHOD),
                initializer=initialize_sn_lptg_shadow_worker,
            )
            self._sn_executor = executor
            # Force spawn and JIT warm-up, but do not wait in construction.
            # Until this future completes, callbacks publish ordinary v8
            # commands and submit no scan jobs.  The initializer is idempotent.
            self._sn_worker_ready_future = executor.submit(
                initialize_sn_lptg_shadow_worker
            )
            self.get_logger().info(
                "SN-LPTG v11 async shadow worker=1 start=spawn warming=true"
            )
        except Exception as error:
            if executor is not None:
                executor.shutdown(wait=True)
            self._sn_executor = None
            self._sn_worker_ready_future = None
            self._sn_worker = None
            self.get_logger().error(
                "SN-LPTG v11 worker unavailable; v8 remains authoritative: %s"
                % error
            )

    def _poll_worker_ready(self):
        if self._sn_worker is not None:
            return True
        future = self._sn_worker_ready_future
        if future is None or not bool(future.done()):
            return False
        self._sn_worker_ready_future = None
        try:
            future.result()
        except Exception as error:
            executor = self._sn_executor
            self._sn_executor = None
            if executor is not None:
                executor.shutdown(wait=True)
            self.get_logger().error(
                "SN-LPTG v11 warm-up failed; v8 remains authoritative: %s"
                % error
            )
            return False
        self._sn_worker = SnLptgSingleFlightWorker(self._sn_executor)
        self.get_logger().info(
            "SN-LPTG v11 async shadow worker=1 start=spawn warmed=true"
        )
        return True

    def middle_line_callback(self, data):
        self._sn_frame_sequence += 1
        self._sn_callback_receipt_ns = self.get_clock().now().nanoseconds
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
        receipt = int(
            getattr(self, "selected_control_scan_receipt_stamp_ns", 0)
        )
        if receipt <= 0:
            receipt = int(self._sn_callback_receipt_ns)
        return max((int(now_ns) - receipt) * 1.0e-9, 0.0), receipt

    def _negative_parent_context(self):
        return bool(
            getattr(self, "Follow", False)
            or getattr(self, "chaoche", False)
            or getattr(self, "dynamic_obs", False)
        )

    def _make_shadow_job(self, data, raw_ranges, drive_msg):
        now_ns = self.get_clock().now().nanoseconds
        receipt_age_s, receipt_ns = self._selected_scan_age_s(now_ns)
        measured = self.current_measured_speed()
        parent_speed = float(drive_msg.drive.speed)
        if measured is None or not math.isfinite(float(measured)):
            measured = max(parent_speed, 0.0)
        base = float(drive_msg.drive.steering_angle)
        target = self._sn_target_heading_rad
        if target is None or not math.isfinite(float(target)):
            target = base
        steering_limit = float(getattr(self, "command_steering_limit", 0.0))
        interval = (
            (-steering_limit, steering_limit)
            if steering_limit > 0.0 and math.isfinite(steering_limit)
            else None
        )
        return SnLptgShadowJob(
            authorization_epoch=int(self._sn_authorization_epoch),
            evidence_sequence=int(
                getattr(self, "selected_control_scan_evidence_sequence", 0)
            ),
            selected_gap_index=int(self._sn_selected_gap_index),
            selected_is_latest=bool(
                getattr(self, "selected_control_scan_is_latest", False)
            ),
            source_stamp_ns=int(
                getattr(self, "selected_control_scan_source_stamp_ns", 0)
            ),
            receipt_stamp_ns=int(receipt_ns),
            submit_stamp_ns=int(now_ns),
            ranges=tuple(raw_ranges),
            angle_min_rad=float(data.angle_min),
            angle_increment_rad=float(data.angle_increment),
            range_min_m=float(data.range_min),
            range_max_m=float(data.range_max),
            receipt_age_s=float(receipt_age_s),
            base_steering_rad=base,
            target_heading_rad=float(target),
            previous_steering_rad=float(
                self._sn_last_final_steering
            ),
            parent_speed_mps=parent_speed,
            measured_speed_mps=max(float(measured), 0.0),
            negative_evidence=self._negative_parent_context(),
            allowed_steering_interval_rad=interval,
            config=self.sn_lptg_config,
        )

    def _harvest_completed(self):
        worker = self._sn_worker
        if worker is None:
            return False
        harvested = worker.harvest()
        if harvested is None:
            return False
        if not harvested.valid:
            self.sn_lptg_invalid_result_count += 1
            self.get_logger().error(
                "SN-LPTG v11 shadow result rejected: %s"
                % harvested.fault_reason
            )
            return False
        try:
            self._publish_shadow_result(
                harvested.job,
                harvested.result,
                harvested.context,
            )
        except Exception as error:
            # Publishing evidence is observational.  A malformed result must
            # never escape into the unchanged v8 command callback.
            self.sn_lptg_invalid_result_count += 1
            self.get_logger().error(
                "SN-LPTG v11 shadow evidence rejected: %s" % error
            )
            return False
        self.sn_lptg_published_count += 1
        return True

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        # Free a completed single-flight slot before attempting this frame.
        self._poll_worker_ready()
        self._harvest_completed()
        self._sn_current_submission = None
        base_steering = float(drive_msg.drive.steering_angle)
        input_speed = float(drive_msg.drive.speed)
        prior_parent_stamp = self.last_adaptive_stamp_ns
        worker = self._sn_worker
        if worker is not None and not worker.disabled:
            job = self._make_shadow_job(data, raw_ranges, drive_msg)
            submitted, _reason = worker.submit(job)
            if submitted:
                self._sn_current_submission = {
                    "job": job,
                    "frame_sequence": int(self._sn_frame_sequence),
                    "base_steering": base_steering,
                    "input_speed": input_speed,
                }

        # This is the sole command path.  No shadow steering is inserted.
        drive_msg = super().apply_adaptive_speed_schedule(
            data,
            raw_ranges,
            drive_msg,
        )
        pending = self._sn_current_submission
        if pending is not None:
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
                parent_recovery = bool(
                    recovery is not None and recovery.active
                )
            pending.update(
                parent_evaluated=parent_evaluated,
                parent_candidate_valid=parent_candidate_valid,
                parent_recovery=parent_recovery,
                steering_after_parent=float(drive_msg.drive.steering_angle),
                speed_after_parent=float(drive_msg.drive.speed),
            )
        return drive_msg

    def _command_limited_steering(self, steering):
        value = float(steering)
        limit = float(getattr(self, "command_steering_limit", 0.0))
        if limit > 0.0 and math.isfinite(limit):
            value = max(-limit, min(value, limit))
        return value

    def apply_predictive_shield(self, data, raw_ranges, drive_msg):
        # The inherited shield sees and returns the exact v8 command.
        drive_msg = super().apply_predictive_shield(data, raw_ranges, drive_msg)
        observed_final_steering = self._command_limited_steering(
            drive_msg.drive.steering_angle
        )
        pending = self._sn_current_submission
        if pending is not None:
            job = pending["job"]
            context = AsyncShadowFrameContext(
                frame_sequence=int(pending["frame_sequence"]),
                base_steering_rad=float(pending["base_steering"]),
                input_speed_mps=float(pending["input_speed"]),
                evidence_sequence=int(job.evidence_sequence),
                selected_gap_index=int(job.selected_gap_index),
                selected_is_latest=bool(job.selected_is_latest),
                parent_evaluated=bool(pending["parent_evaluated"]),
                parent_candidate_valid=bool(
                    pending["parent_candidate_valid"]
                ),
                parent_recovery=bool(pending["parent_recovery"]),
                steering_after_parent_rad=float(
                    pending["steering_after_parent"]
                ),
                speed_after_parent_mps=float(pending["speed_after_parent"]),
                final_steering_rad=observed_final_steering,
                final_speed_mps=float(drive_msg.drive.speed),
            )
            if self._sn_worker is not None:
                self._sn_worker.bind_context(job, context)
            self._sn_current_submission = None
            self._harvest_completed()
        self._sn_last_final_steering = observed_final_steering
        return drive_msg

    def _publish_shadow_result(self, job, result, context):
        decision = result.decision
        if decision.admitted:
            _final_candidate_evaluation(decision)
        base, minus, plus = (
            _evaluation_at(decision, index) for index in range(3)
        )
        candidate = _final_candidate_evaluation(decision)
        core_admitted = bool(self.sn_lptg_enabled and decision.admitted)
        self._sn_confirmation_gate.update(
            core_admitted,
            int(job.evidence_sequence),
            decision.proposed_steering_rad,
            decision.proposed_residual_rad,
        )
        if not self.sn_lptg_enabled:
            node_reason = "disabled"
        elif not decision.admitted:
            node_reason = "core_fallback"
        else:
            node_reason = "shadow"
        core_code = CORE_REASON_CODES.get(str(decision.reason))
        node_code = NODE_REASON_CODES.get(node_reason)
        if core_code is None or node_code is None:
            raise RuntimeError("unregistered SN-LPTG shadow reason")

        publish_ns = self.get_clock().now().nanoseconds
        handoff_age_s = max(
            (int(publish_ns) - int(job.receipt_stamp_ns)) * 1.0e-9,
            0.0,
        )
        speed_evidence = (
            context.input_speed_mps,
            context.speed_after_parent_mps,
            context.final_speed_mps,
        )
        exposure_speed = (
            max(speed_evidence)
            if all(
                math.isfinite(value) and value >= 0.0
                for value in speed_evidence
            )
            else -1.0
        )
        exposure = self._sn_exposure_gate.update(
            timestamp_ns=publish_ns,
            candidate_requested=False,
            base_steering_rad=context.base_steering_rad,
            candidate_steering_rad=decision.selected_steering_rad,
            speed_mps=exposure_speed,
        )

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

        worker_runtime_ms = max(
            _finite_or(result.worker_runtime_ms, 0.0),
            0.0,
        )
        message = Float32MultiArray()
        message.data = [
            STATE_SCHEMA_VERSION,
            float(context.frame_sequence),
            1.0,
            float(core_code),
            float(node_code),
            _finite_or(context.base_steering_rad),
            steering(
                minus,
                context.base_steering_rad
                - self.sn_lptg_config.neighbor_step_rad,
            ),
            steering(
                plus,
                context.base_steering_rad
                + self.sn_lptg_config.neighbor_step_rad,
            ),
            _finite_or(decision.proposed_steering_rad),
            _finite_or(context.steering_after_parent_rad),
            _finite_or(context.final_steering_rad),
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
            worker_runtime_ms,
            float(self.sn_lptg_config.compute_budget_ms),
            _bounded_bool(
                worker_runtime_ms > self.sn_lptg_config.compute_budget_ms
            ),
            max(_finite_or(decision.scan_age_s, 0.0) * 1.0e3, 0.0),
            max(_finite_or(handoff_age_s, 0.0) * 1.0e3, 0.0),
            float(job.evidence_sequence),
            _bounded_bool(job.selected_is_latest),
            float(self._sn_confirmation_gate.count),
            _bounded_bool(core_admitted),
            0.0,
            _bounded_bool(context.parent_evaluated),
            _bounded_bool(context.parent_candidate_valid),
            _bounded_bool(context.parent_recovery),
            0.0,
            0.0,
            0.0,
            1.0,
            _finite_or(context.input_speed_mps),
            _finite_or(context.final_speed_mps),
            float(context.selected_gap_index),
            float(result.informed_beam_count),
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
            raise RuntimeError("SN-LPTG async shadow schema length changed")
        if not all(math.isfinite(float(value)) for value in message.data):
            raise RuntimeError("SN-LPTG async shadow state is non-finite")
        self.sn_lptg_state_pub.publish(message)

    def destroy_node(self):
        worker = self._sn_worker
        self.get_logger().info(
            "sn_lptg_async_shadow_v11 submitted=%d busy_drops=%d "
            "completed=%d published=%d faults=%d invalid_results=%d"
            % (
                worker.submitted_count if worker is not None else 0,
                worker.busy_drop_count if worker is not None else 0,
                worker.completed_count if worker is not None else 0,
                self.sn_lptg_published_count,
                worker.fault_count if worker is not None else 0,
                self.sn_lptg_invalid_result_count,
            )
        )
        executor = self._sn_executor
        self._sn_worker = None
        self._sn_executor = None
        self._sn_worker_ready_future = None
        if executor is not None:
            # Normal jobs have a 15 ms total compute contract.  Waiting here
            # prevents a graceful CaseRunner shutdown from leaving a process
            # behind; abnormal process-group termination remains external.
            executor.shutdown(wait=True)
        return super().destroy_node()


def main(args=None):
    """Run the v8-authoritative asynchronous SN-LPTG shadow."""

    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = AsyncShadowSnLptgMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
