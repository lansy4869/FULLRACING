"""Audited frame-to-next-frame active asynchronous SN-LPTG (v12).

The inherited :class:`ContinuousMaplessRhNode` runs to completion first on
every scan.  A completed worker result may then replace that frame's steering
with the *absolute* candidate certified on the immediately preceding frame;
the inherited predictive shield remains the final authority.  After the
shield, the immutable final command identity is submitted for the next frame.

Two independent evidence streams are published.  Every completed mathematical
evaluation retains the existing schema-14 ``/mapless_rh/sn_lptg_state`` audit.
Every control frame publishes exactly one schema-15
``/mapless_rh/sn_lptg_handoff_state`` record describing both job and live
identities, all tolerances, timing, parent evidence, exposure and final fate.
"""

import math
import multiprocessing
import os
import time

import rclpy
from std_msgs.msg import Float32MultiArray

from . import battle_fast2_node as _implementation
from .mapless_rh_continuous_node import ContinuousMaplessRhNode
from .mapless_rh_highspeed_fresh_node import _discard_legacy_print
from .mapless_rh_sn_lptg_async_shadow_node import (
    AsyncShadowFrameContext,
    AsyncShadowSnLptgMaplessRhNode,
    _CONFIG_PARAMETERS,
)
from .mapless_rh_sn_lptg_node import (
    ConsecutiveSnLptgGate,
    STATE_TOPIC,
)
from .sn_lptg import SnLptgConfig
from .sn_lptg_async_active import (
    ASYNC_ACTIVE_REASON_CODES,
    AsyncActiveReason,
    SnLptgAsyncActiveDirectWorker,
    SnLptgAsyncActiveGate,
    SnLptgAsyncActiveLimits,
    SnLptgDueFrameContext,
    SnLptgHeldFrameContext,
    charged_receipt_age_s,
)
from .sn_lptg_residual_exposure import LeakyResidualYawExposureGate
from .sn_lptg_shadow import (
    SnLptgShadowJob,
)


METHOD_ID = "mapless_rh_sn_lptg_async_active_v12"
HANDOFF_STATE_TOPIC = "/mapless_rh/sn_lptg_handoff_state"
HANDOFF_STATE_SCHEMA_VERSION = 15.0
WORKER_COUNT = 1
WORKER_START_METHOD = "spawn"
DIAGNOSTIC_NO_APPLY_PROCESS_TAG = "sn_async_active_noapply_diagnostic"
ONE_SHOT_DIAGNOSTIC_PROCESS_TAG = "sn_async_active_one_shot_diagnostic"


def _diagnostic_no_apply_requested(parameter_value, process_tag):
    """Return the explicit v12 A/B mode without widening formal manifests."""

    if not isinstance(parameter_value, bool):
        raise TypeError("diagnostic no-apply ROS parameter must be boolean")
    if not isinstance(process_tag, str):
        raise TypeError("diagnostic no-apply process tag must be a string")
    return parameter_value or process_tag == DIAGNOSTIC_NO_APPLY_PROCESS_TAG


def _one_shot_diagnostic_requested(process_tag):
    """Select the explicit one-application/one-v8-frame A/B state machine."""

    if not isinstance(process_tag, str):
        raise TypeError("one-shot diagnostic process tag must be a string")
    return process_tag == ONE_SHOT_DIAGNOSTIC_PROCESS_TAG

# Stable schema-15 indices shared with the independent offline auditor.  Every
# nanosecond identity uses four exact base-65536 limbs because Float32 cannot
# represent a Unix/monotonic nanosecond integer directly.
HANDOFF_FIELD = {
    name: index
    for index, name in enumerate((
        "schema", "live_frame", "command_sequence", "handoff_status",
        "invalidation_reason", "epoch_before", "epoch_after",
        "epoch_incremented", "enabled", "worker_ready", "worker_inflight",
        "worker_disabled", "result_present", "result_identity_match",
        "result_core_admitted", "job_epoch", "job_frame", "job_evidence",
        "job_gap", "job_latest", "live_epoch", "live_evidence", "live_gap",
        "live_latest", "frame_delta", "evidence_delta",
        "job_source_w3", "job_source_w2", "job_source_w1", "job_source_w0",
        "live_source_w3", "live_source_w2", "live_source_w1", "live_source_w0",
        "job_receipt_w3", "job_receipt_w2", "job_receipt_w1", "job_receipt_w0",
        "live_receipt_w3", "live_receipt_w2", "live_receipt_w1", "live_receipt_w0",
        "job_submit_w3", "job_submit_w2", "job_submit_w1", "job_submit_w0",
        "live_handoff_w3", "live_handoff_w2", "live_handoff_w1", "live_handoff_w0",
        "source_identity_valid", "receipt_time_monotonic",
        "observed_submit_age_ms", "charged_age_ms", "live_scan_age_ms",
        "compute_ms", "compute_limit_ms", "handoff_age_ms",
        "handoff_limit_ms", "certified_latency_ms", "tail_covered",
        "queue_delay_ms", "result_wait_ms", "submit_parent_raw",
        "submit_parent_after_adaptive_raw", "submit_measured_raw",
        "submit_final_speed_raw",
        "certified_speed_upper", "longitudinal_accel_bound",
        "speed_horizon_s", "certified_upper_formula_match",
        "live_parent_input", "live_measured", "live_parent_final",
        "live_parent_input_covered", "live_measured_covered",
        "live_parent_final_covered", "job_base", "live_base", "base_delta",
        "base_tolerance", "base_match", "job_target", "live_target",
        "target_delta", "target_tolerance", "target_match", "job_previous",
        "live_previous", "previous_delta", "previous_tolerance",
        "previous_match", "selector_match", "gap_match", "interval_lo",
        "interval_hi", "absolute_candidate", "candidate_in_interval",
        "candidate_residual", "candidate_residual_sign", "current_negative",
        "no_negative_since_cert", "parent_evaluated", "parent_valid",
        "parent_recovery", "confirmation_count", "cert1_evidence",
        "cert1_candidate", "cert1_residual_sign", "cert1_handoff_w3",
        "cert1_handoff_w2", "cert1_handoff_w1", "cert1_handoff_w0",
        "cert2_evidence", "cert2_candidate", "cert2_residual_sign",
        "cert2_handoff_w3", "cert2_handoff_w2", "cert2_handoff_w1",
        "cert2_handoff_w0", "confirmation_span_ms",
        "confirmation_consistent", "authorized", "candidate_after_parent",
        "survived_parent", "exposure_evaluated", "exposure_state_valid",
        "exposure_pass", "exposure_reason", "final_steering", "final_speed",
        "final_candidate_match", "applied", "revoked", "submitted_next_job",
        "result_epoch", "result_evidence", "result_gap", "result_latest",
        "result_source_w3", "result_source_w2", "result_source_w1",
        "result_source_w0", "result_receipt_w3", "result_receipt_w2",
        "result_receipt_w1", "result_receipt_w0", "result_submit_w3",
        "result_submit_w2", "result_submit_w1", "result_submit_w0",
        "result_base", "result_target", "result_previous", "result_parent_speed",
        "result_measured_speed", "held_submit_mono_w3", "held_submit_mono_w2",
        "held_submit_mono_w1", "held_submit_mono_w0", "worker_started_w3",
        "worker_started_w2", "worker_started_w1", "worker_started_w0",
        "worker_finished_w3", "worker_finished_w2", "worker_finished_w1",
        "worker_finished_w0", "live_handoff_mono_w3", "live_handoff_mono_w2",
        "live_handoff_mono_w1", "live_handoff_mono_w0", "job_parent_speed",
        "job_measured_speed", "hardware_max_speed", "job_negative",
        "post_submit_fault", "post_submit_reason", "post_submit_epoch_before",
        "post_submit_epoch_after", "post_submit_epoch_incremented",
        "gate_epoch_after_frame",
        "drive_stamp_sec_hi", "drive_stamp_sec_lo", "drive_stamp_nsec_hi",
        "drive_stamp_nsec_lo",
    ))
}
HANDOFF_FIELDS = HANDOFF_FIELD
HANDOFF_STATE_FIELD_COUNT = len(HANDOFF_FIELD)

HANDOFF_STATUS = {
    "disabled": 0.0,
    "warming": 1.0,
    "no_cert": 2.0,
    "awaiting": 3.0,
    "no_uplift": 4.0,
    "invalidated": 5.0,
    "worker_fault": 6.0,
    "applied_new": 7.0,
    "revoked_parent": 8.0,
    "revoked_exposure": 9.0,
    "revoked_final": 10.0,
}
HANDOFF_STATUS_CODES = HANDOFF_STATUS
HANDOFF_INVALIDATION = ASYNC_ACTIVE_REASON_CODES
POST_SUBMIT_REASON = {
    "none": 0.0,
    "worker_busy": 1.0,
    "submit_fault": 2.0,
    "invalid_future": 3.0,
    "bind_fault": 4.0,
}


def _finite(value, fallback=-1.0):
    try:
        resolved = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(fallback)
    return resolved if math.isfinite(resolved) else float(fallback)


def _flag(value):
    return 1.0 if bool(value) else 0.0


def _u64_limbs(value):
    """Encode one non-negative integer exactly in four Float32-safe words."""

    try:
        resolved = max(int(value), 0)
    except (TypeError, ValueError, OverflowError):
        resolved = 0
    return tuple(
        float((resolved >> shift) & 0xFFFF)
        for shift in (48, 32, 16, 0)
    )


def _residual_sign(value):
    value = _finite(value, 0.0)
    return 0.0 if abs(value) <= 1.0e-12 else math.copysign(1.0, value)


def _attempted_absolute_candidate(harvest, decision, base_steering):
    """Return the immutable worker selection even when a live veto wins first.

    A current parent-negative or stale observation must revoke before the
    worker result can gain authority.  That priority must not erase its raw
    selected steering from schema-15, otherwise an admitted mathematical
    result cannot be independently reconstructed.  A core fallback continues
    to expose its selected base steering here; its rejected proposal remains
    independently available in schema-14 and ``candidate_residual``.  Missing,
    invalid or non-finite worker evidence falls back to the finite base
    command; an authorized synthetic decision fallback is retained for
    unit-level glue compatibility.
    """

    base = _finite(base_steering, 0.0)
    if harvest is not None and bool(getattr(harvest, "valid", False)):
        result_decision = getattr(getattr(harvest, "result", None), "decision", None)
        selected = getattr(result_decision, "selected_steering_rad", math.nan)
        resolved_selected = _finite(selected, math.nan)
        if math.isfinite(resolved_selected):
            return resolved_selected
        # Production results always carry a finite selection.  This admitted-
        # only compatibility path keeps deliberately minimal glue fixtures
        # auditable without allowing a rejected fallback proposal to masquerade
        # as the selected absolute candidate.
        if bool(getattr(result_decision, "admitted", False)):
            proposal = getattr(
                result_decision, "proposed_steering_rad", math.nan
            )
            resolved_proposal = _finite(proposal, math.nan)
            if math.isfinite(resolved_proposal):
                return resolved_proposal
    if bool(getattr(decision, "authorized", False)):
        candidate = getattr(decision, "candidate_steering_rad", math.nan)
        resolved_candidate = _finite(candidate, math.nan)
        if math.isfinite(resolved_candidate):
            return resolved_candidate
    return base


class _SingleMessageCapturePublisher:
    """Capture exactly one ROS message while reusing the frozen schema builder."""

    def __init__(self):
        self.message = None

    def publish(self, message):
        if self.message is not None:
            raise RuntimeError("schema14 builder published more than one message")
        self.message = message


class _EvidenceDrivePublisher:
    """Publish one staged evidence batch immediately before its exact drive.

    The frozen parent owns the final ``drive_pub.publish`` call.  Replacing
    only the v12 instance attribute with this transparent shim preserves that
    control path while making the three actual DDS writes consecutive.  All
    validation happens before the first write and pending state is consumed
    once, so a missing, duplicate or mismatched schema record cannot leak a
    drive command.
    """

    def __init__(self, schema14_publisher, schema15_publisher, drive_publisher):
        publishers = (
            schema14_publisher, schema15_publisher, drive_publisher
        )
        if any(
            publisher is None
            or not callable(getattr(publisher, "publish", None))
            for publisher in publishers
        ):
            raise TypeError("paired evidence drive publisher needs publishers")
        self._schema14_publisher = schema14_publisher
        self._schema15_publisher = schema15_publisher
        self._drive_publisher = drive_publisher
        self._schema14_message = None
        self._schema15_message = None

    @property
    def pending(self):
        return self._schema14_message is not None or self._schema15_message is not None

    def clear_pending(self):
        self._schema14_message = None
        self._schema15_message = None

    def stage_schema14(self, message):
        if message is None or self._schema14_message is not None:
            raise RuntimeError("schema14 evidence must be staged exactly once")
        self._schema14_message = message

    def stage_schema15(self, message):
        if message is None or self._schema15_message is not None:
            raise RuntimeError("schema15 evidence must be staged exactly once")
        self._schema15_message = message

    @staticmethod
    def _schema15_drive_stamp(message):
        data = getattr(message, "data", ())

        def word(name):
            try:
                value = float(data[HANDOFF_FIELD[name]])
            except (IndexError, TypeError, ValueError, OverflowError) as error:
                raise RuntimeError("schema15 drive stamp is unavailable") from error
            integer = int(value)
            if not math.isfinite(value) or value != integer or not 0 <= integer <= 0xFFFF:
                raise RuntimeError("schema15 drive stamp word is invalid")
            return integer

        sec = (word("drive_stamp_sec_hi") << 16) | word("drive_stamp_sec_lo")
        nanosec = (
            (word("drive_stamp_nsec_hi") << 16)
            | word("drive_stamp_nsec_lo")
        )
        if nanosec >= 1_000_000_000:
            raise RuntimeError("schema15 drive nanoseconds are invalid")
        return sec, nanosec

    @staticmethod
    def _drive_stamp(message):
        stamp = getattr(getattr(message, "header", None), "stamp", None)
        try:
            sec = int(stamp.sec)
            nanosec = int(stamp.nanosec)
        except (AttributeError, TypeError, ValueError, OverflowError) as error:
            raise RuntimeError("drive header stamp is unavailable") from error
        if sec < 0 or not 0 <= nanosec < 1_000_000_000:
            raise RuntimeError("drive header stamp is invalid")
        return sec, nanosec

    def publish(self, drive_message):
        schema14 = self._schema14_message
        schema15 = self._schema15_message
        if schema15 is None:
            self.clear_pending()
            raise RuntimeError("v12 drive rejected without schema15 evidence")
        try:
            if self._schema15_drive_stamp(schema15) != self._drive_stamp(
                drive_message
            ):
                raise RuntimeError("schema15 and drive header identities differ")
        except Exception:
            self.clear_pending()
            raise

        # Consume before any external call.  A publisher exception therefore
        # cannot make stale evidence attach to a later command.
        self.clear_pending()
        if schema14 is not None:
            self._schema14_publisher.publish(schema14)
        self._schema15_publisher.publish(schema15)
        self._drive_publisher.publish(drive_message)


class _Schema15StagePublisher:
    """Publisher-shaped adapter used by the locked schema15 source call."""

    def __init__(self, paired_publisher):
        if not isinstance(paired_publisher, _EvidenceDrivePublisher):
            raise TypeError("schema15 staging requires paired drive publisher")
        self._paired_publisher = paired_publisher

    def publish(self, message):
        self._paired_publisher.stage_schema15(message)


class AsyncActiveSnLptgMaplessRhNode(ContinuousMaplessRhNode):
    """Apply only next-frame, identity-bound, two-certificate SN candidates."""

    def __init__(self):
        self._sn_frame_sequence = 0
        self._sn_callback_receipt_ns = 0
        self._sn_target_heading_rad = None
        self._sn_selected_gap_index = -1
        self._sn_last_final_steering = 0.0
        self._sn_executor = None
        self._sn_worker_ready_future = None
        self._sn_worker_bootstrap = None
        self._sn_worker = None
        self._sn_worker_start_fault = False
        self._sn_worker_fault_observed = False
        self._sn_harvest = None
        self._sn_pending_state = None
        self._sn_submission_parent_speed = None
        self._sn_harvest_parent_speed = None
        self._sn_submission_input_speed = None
        self._sn_harvest_input_speed = None
        self._sn_submission_math_context = None
        self._sn_harvest_math_context = None
        self._sn_one_shot_cooldown_pending = False
        self.sn_lptg_published_count = 0
        self.sn_lptg_invalid_result_count = 0
        self.sn_lptg_applied_count = 0
        self.sn_lptg_revoked_count = 0
        super().__init__()

        self.declare_parameter("sn_lptg_enabled", True)
        self.declare_parameter("sn_lptg_shadow_mode", False)
        self.declare_parameter("sn_lptg_diagnostic_no_apply", False)
        for ros_name, _config_name, default, _converter in _CONFIG_PARAMETERS:
            self.declare_parameter(ros_name, default)
        self.declare_parameter("sn_lptg_confirm_scans", 2)
        self.declare_parameter("sn_lptg_exposure_decay_tau_s", 0.65)
        self.declare_parameter("sn_lptg_exposure_limit_rad", 0.035)
        self.declare_parameter("sn_lptg_exposure_release_rad", 0.021)
        self.declare_parameter("sn_lptg_exposure_maximum_dt_s", 0.10)
        self.declare_parameter("sn_lptg_state_topic", STATE_TOPIC)
        self.declare_parameter("sn_lptg_handoff_state_topic", HANDOFF_STATE_TOPIC)

        config_values = {
            config_name: converter(self.get_parameter(ros_name).value)
            for ros_name, config_name, _default, converter in _CONFIG_PARAMETERS
        }
        steering_limit = float(getattr(self, "command_steering_limit", 0.0))
        config_values["maximum_steering_rad"] = (
            steering_limit
            if steering_limit > 0.0 and math.isfinite(steering_limit)
            else 0.4189
        )
        self.sn_lptg_config = SnLptgConfig(**config_values)
        self.sn_lptg_enabled = bool(self.get_parameter("sn_lptg_enabled").value)
        process_tag = os.environ.get("PROCESS_TAG", "")
        self._sn_diagnostic_no_apply = _diagnostic_no_apply_requested(
            self.get_parameter("sn_lptg_diagnostic_no_apply").value,
            process_tag,
        )
        self._sn_one_shot_enabled = _one_shot_diagnostic_requested(
            process_tag
        )
        if self._sn_diagnostic_no_apply and self._sn_one_shot_enabled:
            raise ValueError("v12 diagnostic modes are mutually exclusive")
        if bool(self.get_parameter("sn_lptg_shadow_mode").value):
            raise ValueError("v12 active identity requires sn_lptg_shadow_mode=false")
        if bool(getattr(self, "use_reachability_core", False)):
            raise ValueError(
                "v12 active identity requires use_reachability_core=false"
            )
        self._sn_limits = SnLptgAsyncActiveLimits()
        if self.sn_lptg_config.compute_budget_ms != self._sn_limits.compute_budget_ms:
            raise ValueError("v12 worker compute budget must remain frozen at 15 ms")
        self._sn_active_gate = SnLptgAsyncActiveGate(self._sn_limits)

        exposure_parameters = dict(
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
        self._sn_active_exposure_gate = LeakyResidualYawExposureGate(
            **exposure_parameters
        )
        # Schema-14 remains observational and therefore owns separate state.
        self._sn_exposure_gate = LeakyResidualYawExposureGate(
            **exposure_parameters
        )
        self._sn_confirmation_gate = ConsecutiveSnLptgGate(
            required=int(self.get_parameter("sn_lptg_confirm_scans").value),
            maximum_candidate_delta_rad=self.sn_lptg_config.neighbor_step_rad,
        )
        self.sn_lptg_state_pub = self.create_publisher(
            Float32MultiArray,
            str(self.get_parameter("sn_lptg_state_topic").value),
            10,
        )
        self.sn_lptg_handoff_state_pub = self.create_publisher(
            Float32MultiArray,
            str(self.get_parameter("sn_lptg_handoff_state_topic").value),
            10,
        )
        self._sn_evidence_drive_publisher = _EvidenceDrivePublisher(
            self.sn_lptg_state_pub,
            self.sn_lptg_handoff_state_pub,
            self.drive_pub,
        )
        self.drive_pub = self._sn_evidence_drive_publisher
        self.sn_lptg_handoff_state_pub = _Schema15StagePublisher(
            self._sn_evidence_drive_publisher
        )
        if self.sn_lptg_enabled:
            self._start_worker()

    def _start_worker(self):
        worker = None
        try:
            worker = SnLptgAsyncActiveDirectWorker.start(
                multiprocessing.get_context(WORKER_START_METHOD)
            )
            self._sn_worker_bootstrap = worker
        except Exception as error:
            if worker is not None:
                worker.shutdown()
            self._sn_executor = None
            self._sn_worker_ready_future = None
            self._sn_worker_bootstrap = None
            self._sn_worker_start_fault = True
            self.get_logger().error(
                "SN-LPTG v12 worker unavailable; v8 remains authoritative: %s"
                % error
            )

    def _poll_worker_ready(self):
        if self._sn_worker is not None:
            return True
        worker = self._sn_worker_bootstrap
        if worker is None:
            return False
        if not worker.poll_ready():
            if not worker.disabled:
                return False
            worker.shutdown()
            self._sn_worker_bootstrap = None
            self._sn_worker_start_fault = True
            self.get_logger().error(
                "SN-LPTG v12 direct worker warm-up failed; "
                "v8 remains authoritative"
            )
            return False
        self._sn_worker_bootstrap = None
        self._sn_worker = worker
        return True

    def middle_line_callback(self, data):
        paired_publisher = getattr(
            self, "_sn_evidence_drive_publisher", None
        )
        if paired_publisher is not None:
            # Normally empty after the preceding synchronous drive publish.
            # Clearing here only discards evidence left by an aborted callback.
            paired_publisher.clear_pending()
        self._sn_frame_sequence += 1
        self._sn_callback_receipt_ns = self.get_clock().now().nanoseconds
        self._route_callback_receipt_ns = self._sn_callback_receipt_ns
        self._sn_target_heading_rad = None
        self._sn_selected_gap_index = -1
        return super().middle_line_callback(data)

    def apply_advisor_candidate_scoring(
        self, angle, max_dir_index, max_dir_num, dis_90, max_dis
    ):
        angle, index = super().apply_advisor_candidate_scoring(
            angle, max_dir_index, max_dir_num, dis_90, max_dis
        )
        self._sn_target_heading_rad = float(angle)
        self._sn_selected_gap_index = int(round(float(index)))
        return angle, index

    def _selected_receipt(self, now_ns):
        receipt_ns = int(
            getattr(self, "selected_control_scan_receipt_stamp_ns", 0)
        )
        if receipt_ns <= 0:
            receipt_ns = int(self._sn_callback_receipt_ns)
        # Keep the sign: a future receipt stamp is invalid evidence, not a
        # zero-age sample.  Eligibility is checked before job construction.
        age_s = (int(now_ns) - receipt_ns) * 1.0e-9
        return receipt_ns, age_s

    def _negative_parent_context(self):
        return bool(
            getattr(self, "Follow", False)
            or getattr(self, "chaoche", False)
            or getattr(self, "dynamic_obs", False)
        )

    def _steering_interval(self):
        limit = float(getattr(self, "command_steering_limit", 0.0))
        return (
            (-limit, limit)
            if limit > 0.0 and math.isfinite(limit)
            else None
        )

    def _measured_speed(self, fallback):
        # ``current_measured_speed`` is an EWMA used by the frozen parent; it
        # is not an upper bound during acceleration.  The raw odometry speed
        # remains available in ``last_odom_pose``.  Inflate that observation
        # by its age and the frozen acceleration bound, while retaining a
        # higher EWMA during deceleration.  If raw odometry is absent, future
        # dated, or older than the 50 ms active handoff contract, fail closed
        # to the hardware ceiling.
        hardware_max = float(self.sn_lptg_config.hardware_max_speed_mps)
        pose = getattr(self, "last_odom_pose", None)
        stamp_ns = getattr(self, "last_odom_stamp_ns", None)
        if pose is not None and stamp_ns is not None and len(pose) >= 4:
            now_ns = int(self.get_clock().now().nanoseconds)
            age_s = (now_ns - int(stamp_ns)) * 1.0e-9
            raw_speed = float(pose[3])
            maximum_age_s = (
                self._sn_limits.maximum_current_scan_age_ms * 1.0e-3
            )
            if (
                math.isfinite(raw_speed)
                and raw_speed >= 0.0
                and 0.0 <= age_s <= maximum_age_s
            ):
                filtered = self.current_measured_speed()
                if filtered is None or not math.isfinite(float(filtered)):
                    filtered = 0.0
                observed_upper = max(raw_speed, float(filtered), 0.0)
                return observed_upper + (
                    float(self.sn_lptg_config.longitudinal_accel_mps2)
                    * age_s
                )
        return max(float(fallback), hardware_max, 0.0)

    def _target_or(self, fallback):
        target = self._sn_target_heading_rad
        return (
            float(target)
            if target is not None and math.isfinite(float(target))
            else float(fallback)
        )

    def _rebind_parent_steering_history(
        self, actual_steering, prior_stamp_ns, prior_steering
    ):
        current_stamp_ns = self.last_adaptive_stamp_ns
        if current_stamp_ns is None or current_stamp_ns == prior_stamp_ns:
            # A v8 div2 hold has no new adaptive derivative state, but its
            # continuity history must still describe the command that survived.
            self.previous_continuous_steering = float(actual_steering)
            return
        dt_s = 0.01 if prior_stamp_ns is None else max(
            0.001,
            min((int(current_stamp_ns) - int(prior_stamp_ns)) * 1.0e-9, 0.10),
        )
        actual = float(actual_steering)
        self.last_adaptive_steering = actual
        self.last_adaptive_steering_rate = (
            actual - float(prior_steering)
        ) / dt_s
        self.last_adaptive_target_angle = actual
        self.previous_continuous_steering = actual

    def _harvest_worker(self):
        # These are evidence for this callback only.  Never let a completed
        # job's submission speeds leak into a later no-result frame.
        self._sn_harvest_parent_speed = None
        self._sn_harvest_input_speed = None
        self._sn_harvest_math_context = None
        worker = self._sn_worker
        if worker is None or worker.disabled:
            return None
        harvested = worker.harvest()
        if harvested is not None:
            self._sn_harvest_parent_speed = self._sn_submission_parent_speed
            self._sn_submission_parent_speed = None
            self._sn_harvest_input_speed = self._sn_submission_input_speed
            self._sn_submission_input_speed = None
            self._sn_harvest_math_context = self._sn_submission_math_context
            self._sn_submission_math_context = None
        return harvested

    def _apply_gate_transition(self, transition, *args):
        """Run one gate transition and account every real epoch increment.

        The pure gate may revoke inside ``evaluate`` as well as through an
        explicit ``revoke``/``observe_fault`` call.  Counting at this single
        boundary keeps shutdown aggregation equal to the gate's actual epoch
        history without duplicating control-decision logic.
        """

        epoch_before = int(self._sn_active_gate.authorization_epoch)
        decision = transition(*args)
        epoch_after = int(self._sn_active_gate.authorization_epoch)
        if epoch_after < epoch_before:
            raise RuntimeError("SN-LPTG authorization epoch moved backwards")
        self.sn_lptg_revoked_count += epoch_after - epoch_before
        return decision

    def _build_schema14_message(self, harvest):
        """Build frozen schema-14 evidence without publishing it early.

        The schema-14 implementation and all of its mathematical checks stay
        frozen.  A one-message capture publisher only postpones the DDS write
        until schema 15 has also been constructed, allowing both records to be
        emitted adjacently at the end of the same control callback.
        """

        context = self._sn_harvest_math_context
        if not isinstance(context, AsyncShadowFrameContext):
            raise RuntimeError("missing immutable schema14 submission context")
        publisher = self.sn_lptg_state_pub
        capture = _SingleMessageCapturePublisher()
        self.sn_lptg_state_pub = capture
        try:
            AsyncShadowSnLptgMaplessRhNode._publish_shadow_result(
                self, harvest.job, harvest.result, context
            )
        finally:
            self.sn_lptg_state_pub = publisher
        if capture.message is None:
            raise RuntimeError("schema14 builder did not publish one message")
        return capture.message

    def _publish_schema14_message(self, message):
        paired_publisher = getattr(
            self, "_sn_evidence_drive_publisher", None
        )
        if paired_publisher is None:
            self.sn_lptg_state_pub.publish(message)
        else:
            paired_publisher.stage_schema14(message)
        self.sn_lptg_published_count += 1

    def apply_adaptive_speed_schedule(self, data, raw_ranges, drive_msg):
        self._poll_worker_ready()
        # These values belong only to a result harvested in this callback.
        # Clearing them here prevents a two-poll miss from exposing evidence
        # belonging to an earlier completed job.
        self._sn_harvest_parent_speed = None
        self._sn_harvest_input_speed = None
        self._sn_harvest_math_context = None
        harvest = self._harvest_worker()
        prior_stamp = self.last_adaptive_stamp_ns
        prior_steering = float(self.last_adaptive_steering)
        input_speed = float(drive_msg.drive.speed)

        # The complete v8 parent runs before any asynchronous candidate enters.
        drive_msg = super().apply_adaptive_speed_schedule(
            data, raw_ranges, drive_msg
        )
        if harvest is None:
            # A worker commonly finishes while the inherited parent computes.
            # Poll its already-completed future once more without waiting.  A
            # first-poll hit is never consumed a second time.
            harvest = self._harvest_worker()
        base_steering = float(drive_msg.drive.steering_angle)
        parent_speed = float(drive_msg.drive.speed)
        parent_evaluated = bool(
            self.last_adaptive_stamp_ns is not None
            and self.last_adaptive_stamp_ns != prior_stamp
        )
        parent_valid = bool(
            not parent_evaluated
            or (
                self._captured_adaptive_result is not None
                and self._captured_adaptive_result.candidate_valid
            )
        )
        parent_recovery = bool(
            parent_evaluated
            and self._captured_recovery is not None
            and self._captured_recovery.active
        )
        now_ns = self.get_clock().now().nanoseconds
        measured = self._measured_speed(parent_speed)
        target = self._target_or(base_steering)
        live = SnLptgDueFrameContext(
            authorization_epoch=int(self._sn_active_gate.authorization_epoch),
            frame_sequence=int(self._sn_frame_sequence),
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
            receipt_stamp_ns=int(self._selected_receipt(now_ns)[0]),
            handoff_stamp_ns=int(now_ns),
            handoff_monotonic_ns=int(time.perf_counter_ns()),
            base_steering_rad=base_steering,
            target_heading_rad=target,
            previous_final_steering_rad=float(self._sn_last_final_steering),
            # This is the pre-adaptive parent command.  Together with
            # ``parent_final_speed_mps`` it exposes both sides of the frozen
            # v8 speed schedule and lets the next-frame auditor bind the exact
            # submission snapshot.
            input_parent_speed_mps=max(input_speed, 0.0),
            measured_speed_mps=measured,
            parent_evaluated=parent_evaluated,
            parent_candidate_valid=parent_valid,
            parent_recovery=parent_recovery,
            steering_after_parent_rad=base_steering,
            parent_final_speed_mps=max(parent_speed, 0.0),
            negative_evidence=self._negative_parent_context(),
            allowed_steering_interval_rad=self._steering_interval(),
        )

        live_scan_age_ms = (
            live.handoff_stamp_ns - live.receipt_stamp_ns
        ) * 1.0e-6
        live_negative = bool(
            live.negative_evidence
            or (
                live.parent_evaluated
                and (not live.parent_candidate_valid or live.parent_recovery)
            )
        )
        one_shot_cooldown = bool(
            self._sn_one_shot_enabled
            and self._sn_one_shot_cooldown_pending
        )
        # A cooldown token is single-use.  Every current negative condition
        # below has higher priority and also consumes it, so it can never be
        # replayed after a stale/unsafe frame.
        self._sn_one_shot_cooldown_pending = False
        worker_fault = bool(
            (harvest is not None and not harvest.valid)
            or (
                self._sn_worker_start_fault
                and not self._sn_worker_fault_observed
            )
        )
        if worker_fault:
            if harvest is not None and not harvest.valid:
                self.sn_lptg_invalid_result_count += 1
            decision = self._apply_gate_transition(
                self._sn_active_gate.observe_fault
            )
            self._sn_worker_fault_observed = True
        elif live_negative:
            decision = self._apply_gate_transition(
                self._sn_active_gate.revoke,
                AsyncActiveReason.PARENT_NEGATIVE,
            )
        elif (
            live_scan_age_ms < 0.0
            or live_scan_age_ms > self._sn_limits.maximum_current_scan_age_ms
        ):
            decision = self._apply_gate_transition(
                self._sn_active_gate.revoke,
                AsyncActiveReason.CURRENT_SCAN_STALE,
            )
        elif one_shot_cooldown:
            # The complete inherited v8 parent has already run above.  Clear
            # both certificates and retain that exact command for this frame.
            decision = self._apply_gate_transition(
                self._sn_active_gate.revoke,
                AsyncActiveReason.PULSE_COOLDOWN,
            )
        elif harvest is None:
            absence = (
                AsyncActiveReason.WORKER_WARMING
                if self._sn_worker is None
                else (
                    AsyncActiveReason.WORKER_BUSY
                    if self._sn_worker.in_flight
                    else AsyncActiveReason.NO_RESULT
                )
            )
            decision = self._apply_gate_transition(
                self._sn_active_gate.observe_no_result, absence
            )
        else:
            decision = self._apply_gate_transition(
                self._sn_active_gate.evaluate,
                harvest.job,
                harvest.result,
                harvest.context,
                live,
            )

        authorized = bool(decision.authorized)
        handoff_candidate = _attempted_absolute_candidate(
            harvest, decision, base_steering
        )
        exposure = None
        if authorized:
            exposure_speed = max(
                max(input_speed, 0.0), parent_speed, measured
            )
            exposure = self._sn_active_exposure_gate.update(
                timestamp_ns=int(now_ns),
                candidate_requested=True,
                base_steering_rad=base_steering,
                candidate_steering_rad=decision.candidate_steering_rad,
                speed_mps=exposure_speed,
            )
            if not exposure.gate_passed:
                decision = self._apply_gate_transition(
                    self._sn_active_gate.revoke,
                    AsyncActiveReason.EXPOSURE_REVOKED,
                )
                authorized = False
        else:
            exposure = self._sn_active_exposure_gate.update(
                timestamp_ns=int(now_ns),
                candidate_requested=False,
                base_steering_rad=base_steering,
                candidate_steering_rad=base_steering,
                speed_mps=max(max(input_speed, 0.0), parent_speed, measured),
            )

        if authorized and not bool(
            getattr(self, "_sn_diagnostic_no_apply", False)
        ):
            drive_msg.drive.steering_angle = float(
                decision.candidate_steering_rad
            )
            self._rebind_parent_steering_history(
                decision.candidate_steering_rad, prior_stamp, prior_steering
            )

        self._sn_pending_state = {
            "data": data,
            "raw_ranges": tuple(raw_ranges),
            "live": live,
            "harvest": harvest,
            "math_published": False,
            "decision": decision,
            "base": base_steering,
            "target": target,
            "input_speed": input_speed,
            "parent_speed": parent_speed,
            "measured": measured,
            "harvest_parent_speed": self._sn_harvest_parent_speed,
            "harvest_input_speed": self._sn_harvest_input_speed,
            "prior_stamp": prior_stamp,
            "prior_steering": prior_steering,
            "authorized": authorized,
            # Preserve the attempted absolute candidate for audit even when
            # a later exposure revoke returns a zero-candidate decision.
            "candidate": handoff_candidate,
            "exposure": exposure,
            "submission_eligible": bool(
                not live_negative
                and 0.0 <= live_scan_age_ms
                <= self._sn_limits.maximum_current_scan_age_ms
            ),
            "drive_msg": drive_msg,
            "post_submit_fault": False,
            "post_submit_reason": POST_SUBMIT_REASON["none"],
            "post_submit_decision": None,
            "one_shot_cooldown": one_shot_cooldown,
        }
        return drive_msg

    def _make_next_job(self, state, final_steering, final_speed, final_ns):
        live = state["live"]
        receipt_ns, actual_age_s = self._selected_receipt(final_ns)
        # Freeze one measured-speed upper per control frame.  Re-sampling here
        # would age-inflate it a second time and break the job/result ↔ prior
        # schema-frame identity.
        raw_measured = max(float(state["measured"]), 0.0)
        horizon_s = self._sn_limits.maximum_handoff_age_ms * 1.0e-3
        certified_upper = min(
            float(self.sn_lptg_config.hardware_max_speed_mps),
            max(
                raw_measured,
                max(float(final_speed), 0.0),
                max(float(state["parent_speed"]), 0.0),
                max(float(state["input_speed"]), 0.0),
            )
            + float(self.sn_lptg_config.longitudinal_accel_mps2) * horizon_s,
        )
        held = SnLptgHeldFrameContext(
            frame_sequence=int(self._sn_frame_sequence),
            evidence_sequence=int(live.evidence_sequence),
            selected_gap_index=int(live.selected_gap_index),
            selected_is_latest=bool(live.selected_is_latest),
            source_stamp_ns=int(live.source_stamp_ns),
            receipt_stamp_ns=int(receipt_ns),
            submit_stamp_ns=int(final_ns),
            submit_monotonic_ns=int(time.perf_counter_ns()),
            actual_receipt_age_s=float(actual_age_s),
            base_steering_rad=float(state["base"]),
            final_steering_rad=float(final_steering),
            target_heading_rad=float(state["target"]),
            final_speed_mps=max(float(final_speed), 0.0),
            measured_speed_mps=raw_measured,
            certified_speed_upper_mps=certified_upper,
            negative_evidence=self._negative_parent_context(),
        )
        job = SnLptgShadowJob(
            authorization_epoch=int(self._sn_active_gate.authorization_epoch),
            evidence_sequence=int(held.evidence_sequence),
            selected_gap_index=int(held.selected_gap_index),
            selected_is_latest=bool(held.selected_is_latest),
            source_stamp_ns=int(held.source_stamp_ns),
            receipt_stamp_ns=int(held.receipt_stamp_ns),
            submit_stamp_ns=int(held.submit_stamp_ns),
            ranges=tuple(state["raw_ranges"]),
            angle_min_rad=float(state["data"].angle_min),
            angle_increment_rad=float(state["data"].angle_increment),
            range_min_m=float(state["data"].range_min),
            range_max_m=float(state["data"].range_max),
            receipt_age_s=charged_receipt_age_s(actual_age_s, self._sn_limits),
            base_steering_rad=float(held.base_steering_rad),
            target_heading_rad=float(held.target_heading_rad),
            previous_steering_rad=float(held.final_steering_rad),
            parent_speed_mps=float(certified_upper),
            measured_speed_mps=float(certified_upper),
            negative_evidence=bool(held.negative_evidence),
            allowed_steering_interval_rad=self._steering_interval(),
            config=self.sn_lptg_config,
        )
        return job, held

    def _build_handoff_state_message(
        self, state, final_steering, final_speed, applied, revoked, submitted
    ):
        live = state["live"]
        harvest = state["harvest"]
        decision = state["decision"]
        job = harvest.job if harvest is not None else None
        held = harvest.context if harvest is not None else None
        result = harvest.result if harvest is not None else None
        limits = self._sn_limits
        reason = decision.reason
        if applied:
            status = "applied_new"
        elif reason == AsyncActiveReason.EXPOSURE_REVOKED:
            status = "revoked_exposure"
        elif reason == AsyncActiveReason.FINAL_MISMATCH:
            status = "revoked_final"
        elif reason == AsyncActiveReason.PARENT_NEGATIVE:
            status = "revoked_parent"
        elif reason == AsyncActiveReason.WORKER_FAULT:
            status = "worker_fault"
        elif reason == AsyncActiveReason.AWAITING_CONFIRMATION:
            status = "awaiting"
        elif reason == AsyncActiveReason.CORE_FALLBACK:
            status = "no_uplift"
        elif reason in (
            AsyncActiveReason.NO_RESULT,
            AsyncActiveReason.WORKER_BUSY,
            AsyncActiveReason.WORKER_WARMING,
        ):
            status = "warming" if self._sn_worker is None else "no_cert"
        elif decision.authorized:
            status = "no_uplift"
        else:
            status = "invalidated"

        candidate = _finite(state["candidate"], state["base"])
        interval = live.allowed_steering_interval_rad or (-1.0, -1.0)
        source_valid = bool(
            held is not None
            and live.source_stamp_ns > held.source_stamp_ns
        )
        receipt_monotonic = bool(
            held is not None
            and live.receipt_stamp_ns > held.receipt_stamp_ns
        )
        gap_match = bool(
            held is not None
            and live.selected_gap_index == held.selected_gap_index
        )
        selector_match = bool(
            held is not None
            and live.selected_is_latest is held.selected_is_latest
        )
        base_delta = (
            float(live.base_steering_rad) - float(job.base_steering_rad)
            if job is not None else -1.0
        )
        target_delta = (
            float(live.target_heading_rad) - float(job.target_heading_rad)
            if job is not None else -1.0
        )
        previous_delta = (
            float(live.previous_final_steering_rad)
            - float(job.previous_steering_rad)
            if job is not None else -1.0
        )
        worker_runtime_ms = _finite(
            getattr(result, "worker_runtime_ms", -1.0)
        )
        handoff_age_ms = (
            (int(live.handoff_stamp_ns) - int(job.receipt_stamp_ns)) * 1.0e-6
            if job is not None else -1.0
        )
        queue_delay_ms = (
            (
                int(result.worker_started_ns)
                - int(held.submit_monotonic_ns)
            ) * 1.0e-6
            if result is not None and held is not None else -1.0
        )
        result_wait_ms = (
            (
                int(live.handoff_monotonic_ns)
                - int(result.worker_finished_ns)
            ) * 1.0e-6
            if result is not None else -1.0
        )
        job_upper = _finite(
            getattr(held, "certified_speed_upper_mps", -1.0)
        )
        core_admitted = bool(
            result is not None and result.decision.admitted
        )
        final_match = bool(
            state["authorized"]
            and abs(final_steering - candidate) <= 1.0e-6
        )
        worker = self._sn_worker
        post_decision = state.get("post_submit_decision")
        # HANDOFF_FIELD is a locked insertion-ordered schema.  Pre-seeding the
        # same keys with ``fromkeys`` and reading ``values`` directly avoids a
        # second 186-entry name/index loop on every 50 Hz control frame.
        record = dict.fromkeys(HANDOFF_FIELD, -1.0)
        record.update({
            "schema": HANDOFF_STATE_SCHEMA_VERSION,
            "live_frame": float(self._sn_frame_sequence),
            "command_sequence": float(self._sn_frame_sequence),
            "handoff_status": HANDOFF_STATUS[status],
            "invalidation_reason": ASYNC_ACTIVE_REASON_CODES.get(reason, -1.0),
            "epoch_before": float(decision.epoch_before),
            "epoch_after": float(decision.epoch_after),
            "epoch_incremented": _flag(decision.epoch_after > decision.epoch_before),
            "enabled": _flag(self.sn_lptg_enabled),
            "worker_ready": _flag(worker is not None),
            "worker_inflight": _flag(worker is not None and worker.in_flight),
            "worker_disabled": _flag(worker is not None and worker.disabled),
            "result_present": _flag(harvest is not None),
            "result_identity_match": _flag(
                harvest is not None
                and harvest.valid
                and state["math_published"]
            ),
            "result_core_admitted": _flag(core_admitted),
            "job_epoch": float(getattr(job, "authorization_epoch", -1)),
            "job_frame": float(getattr(held, "frame_sequence", -1)),
            "job_evidence": float(getattr(job, "evidence_sequence", -1)),
            "job_gap": float(getattr(job, "selected_gap_index", -1)),
            "job_latest": _flag(getattr(job, "selected_is_latest", False)),
            "live_epoch": float(live.authorization_epoch),
            "live_evidence": float(live.evidence_sequence),
            "live_gap": float(live.selected_gap_index),
            "live_latest": _flag(live.selected_is_latest),
            "frame_delta": float(
                live.frame_sequence - getattr(held, "frame_sequence", live.frame_sequence)
            ) if held is not None else -1.0,
            "evidence_delta": float(
                live.evidence_sequence - getattr(held, "evidence_sequence", live.evidence_sequence)
            ) if held is not None else -1.0,
            "source_identity_valid": _flag(source_valid),
            "receipt_time_monotonic": _flag(receipt_monotonic),
            "observed_submit_age_ms": (
                _finite(getattr(held, "actual_receipt_age_s", -0.001)) * 1.0e3
            ),
            "charged_age_ms": (
                _finite(getattr(job, "receipt_age_s", -0.001)) * 1.0e3
            ),
            "live_scan_age_ms": (
                live.handoff_stamp_ns - live.receipt_stamp_ns
            ) * 1.0e-6,
            "compute_ms": worker_runtime_ms,
            "compute_limit_ms": float(limits.compute_budget_ms),
            "handoff_age_ms": handoff_age_ms,
            "handoff_limit_ms": float(limits.maximum_handoff_age_ms),
            "certified_latency_ms": (
                _finite(getattr(job, "receipt_age_s", -0.001)) * 1.0e3
                + float(limits.compute_budget_ms)
            ),
            "tail_covered": _flag(
                job is not None
                and job.receipt_age_s * 1.0e3 + limits.compute_budget_ms
                >= limits.maximum_handoff_age_ms
            ),
            "queue_delay_ms": queue_delay_ms,
            "result_wait_ms": result_wait_ms,
            "submit_parent_raw": _finite(state["harvest_input_speed"]),
            "submit_parent_after_adaptive_raw": _finite(
                state["harvest_parent_speed"]
            ),
            "submit_measured_raw": _finite(
                getattr(held, "measured_speed_mps", -1.0)
            ),
            "submit_final_speed_raw": _finite(
                getattr(held, "final_speed_mps", -1.0)
            ),
            "certified_speed_upper": job_upper,
            "longitudinal_accel_bound": float(
                self.sn_lptg_config.longitudinal_accel_mps2
            ),
            "speed_horizon_s": limits.maximum_handoff_age_ms * 1.0e-3,
            "live_parent_input": _finite(live.input_parent_speed_mps),
            "live_measured": _finite(live.measured_speed_mps),
            "live_parent_final": _finite(live.parent_final_speed_mps),
            "live_parent_input_covered": _flag(
                job_upper >= 0.0 and live.input_parent_speed_mps
                <= job_upper + limits.parent_speed_upper_tolerance_mps
            ),
            "live_measured_covered": _flag(
                job_upper >= 0.0 and live.measured_speed_mps
                <= job_upper + limits.parent_speed_upper_tolerance_mps
            ),
            "live_parent_final_covered": _flag(
                job_upper >= 0.0 and live.parent_final_speed_mps
                <= job_upper + limits.final_speed_upper_tolerance_mps
            ),
            "job_base": _finite(getattr(job, "base_steering_rad", -1.0)),
            "live_base": _finite(live.base_steering_rad),
            "base_delta": base_delta,
            "base_tolerance": float(limits.base_handoff_tolerance_rad),
            "base_match": _flag(
                held is not None and abs(base_delta) <= limits.base_handoff_tolerance_rad
            ),
            "job_target": _finite(getattr(job, "target_heading_rad", -1.0)),
            "live_target": _finite(live.target_heading_rad),
            "target_delta": target_delta,
            "target_tolerance": float(limits.target_handoff_tolerance_rad),
            "target_match": _flag(
                held is not None and abs(target_delta) <= limits.target_handoff_tolerance_rad
            ),
            "job_previous": _finite(getattr(job, "previous_steering_rad", -1.0)),
            "live_previous": _finite(live.previous_final_steering_rad),
            "previous_delta": previous_delta,
            "previous_tolerance": float(limits.previous_steering_tolerance_rad),
            "previous_match": _flag(
                held is not None
                and abs(previous_delta) <= limits.previous_steering_tolerance_rad
            ),
            "selector_match": _flag(selector_match),
            "gap_match": _flag(gap_match),
            "interval_lo": _finite(interval[0]),
            "interval_hi": _finite(interval[1]),
            "absolute_candidate": candidate,
            "candidate_in_interval": _flag(interval[0] <= candidate <= interval[1]),
            "candidate_residual": _finite(
                getattr(getattr(result, "decision", None), "proposed_residual_rad", 0.0),
                0.0,
            ),
            "candidate_residual_sign": _residual_sign(
                getattr(getattr(result, "decision", None), "proposed_residual_rad", 0.0)
            ),
            "current_negative": _flag(live.negative_evidence),
            "no_negative_since_cert": _flag(
                bool(decision.certificate_snapshot)
                and not live.negative_evidence
                and not (
                    live.parent_evaluated
                    and (
                        not live.parent_candidate_valid
                        or live.parent_recovery
                    )
                )
            ),
            "parent_evaluated": _flag(live.parent_evaluated),
            "parent_valid": _flag(live.parent_candidate_valid),
            "parent_recovery": _flag(live.parent_recovery),
            "confirmation_count": float(decision.confirmation_count),
            "authorized": _flag(state["authorized"]),
            "candidate_after_parent": (
                candidate if state["authorized"] else float(state["base"])
            ),
            "survived_parent": _flag(state["authorized"]),
            "exposure_evaluated": _flag(
                state["exposure"] is not None and state["exposure"].evaluated
            ),
            "exposure_state_valid": _flag(
                state["exposure"] is not None and state["exposure"].state_valid
            ),
            "exposure_pass": _flag(
                state["exposure"] is not None and state["exposure"].gate_passed
            ),
            "exposure_reason": float(
                {
                    "inactive": 0, "pass": 1, "absolute_limit": 2,
                    "latched_same_sign": 3, "invalid_time": 4,
                    "invalid_state": 5,
                }.get(getattr(state["exposure"], "reason", "invalid_state"), -1)
            ),
            "final_steering": _finite(final_steering),
            "final_speed": _finite(final_speed),
            "final_candidate_match": _flag(final_match),
            "applied": _flag(applied),
            "revoked": _flag(revoked),
            "submitted_next_job": _flag(submitted),
            "result_epoch": float(getattr(result, "authorization_epoch", -1)),
            "result_evidence": float(getattr(result, "evidence_sequence", -1)),
            "result_gap": float(getattr(result, "selected_gap_index", -1)),
            "result_latest": _flag(getattr(result, "selected_is_latest", False)),
            "result_base": _finite(getattr(result, "base_steering_rad", -1.0)),
            "result_target": _finite(getattr(result, "target_heading_rad", -1.0)),
            "result_previous": _finite(
                getattr(result, "previous_steering_rad", -1.0)
            ),
            "result_parent_speed": _finite(
                getattr(result, "parent_speed_mps", -1.0)
            ),
            "result_measured_speed": _finite(
                getattr(result, "measured_speed_mps", -1.0)
            ),
            "job_parent_speed": _finite(
                getattr(job, "parent_speed_mps", -1.0)
            ),
            "job_measured_speed": _finite(
                getattr(job, "measured_speed_mps", -1.0)
            ),
            "hardware_max_speed": float(
                self.sn_lptg_config.hardware_max_speed_mps
            ),
            "job_negative": _flag(getattr(job, "negative_evidence", False)),
            "post_submit_fault": _flag(state.get("post_submit_fault", False)),
            "post_submit_reason": _finite(
                state.get("post_submit_reason", 0.0), 0.0
            ),
            "post_submit_epoch_before": float(
                getattr(
                    post_decision,
                    "epoch_before",
                    self._sn_active_gate.authorization_epoch,
                )
            ),
            "post_submit_epoch_after": float(
                getattr(
                    post_decision,
                    "epoch_after",
                    self._sn_active_gate.authorization_epoch,
                )
            ),
            "post_submit_epoch_incremented": _flag(
                post_decision is not None
                and post_decision.epoch_after > post_decision.epoch_before
            ),
            "gate_epoch_after_frame": float(
                self._sn_active_gate.authorization_epoch
            ),
        })

        formula_upper = -1.0
        if held is not None:
            formula_upper = min(
                float(self.sn_lptg_config.hardware_max_speed_mps),
                max(
                    held.final_speed_mps,
                    held.measured_speed_mps,
                    _finite(state["harvest_parent_speed"], 0.0),
                    _finite(state["harvest_input_speed"], 0.0),
                )
                + self.sn_lptg_config.longitudinal_accel_mps2
                * limits.maximum_handoff_age_ms * 1.0e-3,
            )
        record["certified_upper_formula_match"] = _flag(
            held is not None and abs(job_upper - formula_upper) <= 1.0e-12
        )

        for prefix, timestamp in (
            ("job_source", getattr(job, "source_stamp_ns", 0)),
            ("live_source", live.source_stamp_ns),
            ("job_receipt", getattr(job, "receipt_stamp_ns", 0)),
            ("live_receipt", live.receipt_stamp_ns),
            ("job_submit", getattr(job, "submit_stamp_ns", 0)),
            ("live_handoff", live.handoff_stamp_ns),
            ("result_source", getattr(result, "source_stamp_ns", 0)),
            ("result_receipt", getattr(result, "receipt_stamp_ns", 0)),
            ("result_submit", getattr(result, "submit_stamp_ns", 0)),
            ("held_submit_mono", getattr(held, "submit_monotonic_ns", 0)),
            ("worker_started", getattr(result, "worker_started_ns", 0)),
            ("worker_finished", getattr(result, "worker_finished_ns", 0)),
            ("live_handoff_mono", live.handoff_monotonic_ns),
        ):
            for suffix, limb in zip(("w3", "w2", "w1", "w0"), _u64_limbs(timestamp)):
                record[f"{prefix}_{suffix}"] = limb

        certificates = list(
            getattr(decision, "certificate_snapshot", ())
        )[-2:]
        certificates = [
            (
                int(certificate.evidence_sequence),
                float(certificate.candidate_steering_rad),
                float(certificate.residual_sign),
                int(certificate.handoff_stamp_ns),
            )
            for certificate in certificates
        ]
        while len(certificates) < 2:
            certificates.append((-1, -1.0, 0.0, 0))
        for number, certificate in enumerate(certificates, start=1):
            evidence, cert_candidate, sign, handoff_ns = certificate
            record[f"cert{number}_evidence"] = float(evidence)
            record[f"cert{number}_candidate"] = _finite(cert_candidate)
            record[f"cert{number}_residual_sign"] = _finite(sign, 0.0)
            for suffix, limb in zip(
                ("w3", "w2", "w1", "w0"),
                _u64_limbs(handoff_ns),
            ):
                record[f"cert{number}_handoff_{suffix}"] = limb
        valid_certificates = [cert for cert in certificates if cert[0] >= 0]
        record["cert1_evidence"] = float(decision.cert1_seq)
        record["cert2_evidence"] = float(decision.cert2_seq)
        record["confirmation_span_ms"] = _finite(
            decision.confirmation_span_ms
        )
        if len(valid_certificates) == 2:
            record["confirmation_consistent"] = _flag(
                valid_certificates[0][2] == valid_certificates[1][2]
                and abs(valid_certificates[1][1] - valid_certificates[0][1])
                <= limits.confirmation_candidate_tolerance_rad
            )
        else:
            record["confirmation_consistent"] = 0.0

        header = getattr(state.get("drive_msg"), "header", None)
        stamp = getattr(header, "stamp", None)
        sec = int(getattr(stamp, "sec", 0))
        nanosec = int(getattr(stamp, "nanosec", 0))
        record["drive_stamp_sec_hi"] = float((max(sec, 0) >> 16) & 0xFFFF)
        record["drive_stamp_sec_lo"] = float(max(sec, 0) & 0xFFFF)
        record["drive_stamp_nsec_hi"] = float((max(nanosec, 0) >> 16) & 0xFFFF)
        record["drive_stamp_nsec_lo"] = float(max(nanosec, 0) & 0xFFFF)

        values = list(record.values())
        if len(values) != HANDOFF_STATE_FIELD_COUNT:
            raise RuntimeError("SN-LPTG handoff schema length changed")
        if not all(map(math.isfinite, map(float, values))):
            raise RuntimeError("SN-LPTG handoff schema contains non-finite data")
        message = Float32MultiArray()
        message.data = values
        return message

    def _publish_handoff_state(
        self, state, final_steering, final_speed, applied, revoked, submitted,
        prepared_message=None,
    ):
        message = prepared_message
        if message is None:
            message = self._build_handoff_state_message(
                state, final_steering, final_speed, applied, revoked, submitted
            )
        self.sn_lptg_handoff_state_pub.publish(message)

    def apply_predictive_shield(self, data, raw_ranges, drive_msg):
        # Final authority belongs to the unchanged inherited shield.
        drive_msg = super().apply_predictive_shield(data, raw_ranges, drive_msg)
        drive_msg = self.apply_command_steering_limit(drive_msg)
        state = self._sn_pending_state
        if state is None:
            self._sn_last_final_steering = float(drive_msg.drive.steering_angle)
            return drive_msg

        final_steering = float(drive_msg.drive.steering_angle)
        final_speed = float(drive_msg.drive.speed)
        candidate = _finite(state["candidate"], state["base"])
        applied = bool(
            state["authorized"]
            and abs(final_steering - candidate) <= 1.0e-6
        )
        revoked = bool(
            state["decision"].epoch_after > state["decision"].epoch_before
        )
        if state["authorized"] and not applied:
            state["decision"] = self._apply_gate_transition(
                self._sn_active_gate.revoke,
                AsyncActiveReason.FINAL_MISMATCH,
            )
            revoked = True
            # Keep the shield output; only inherited history is rebound.
            self._rebind_parent_steering_history(
                final_steering, state["prior_stamp"], state["prior_steering"]
            )

        if applied and self._sn_one_shot_enabled:
            # A certified residual is executed for one controller frame only.
            # Do not create a job from the perturbed frame.  The next callback
            # must run full v8, revoke all old credit as PULSE_COOLDOWN, and
            # only then may seed a fresh epoch.
            state["submission_eligible"] = False
            self._sn_one_shot_cooldown_pending = True

        submitted = False
        worker = self._sn_worker
        if (
            self.sn_lptg_enabled
            and worker is not None
            and not worker.disabled
            and state["submission_eligible"]
        ):
            job, held = self._make_next_job(
                state, final_steering, final_speed,
                self.get_clock().now().nanoseconds,
            )
            submitted, submit_reason = worker.submit(job)
            if submitted:
                if not worker.bind_context(job, held):
                    worker.disabled = True
                    state["post_submit_fault"] = True
                    state["post_submit_reason"] = POST_SUBMIT_REASON[
                        "bind_fault"
                    ]
                    if (
                        state["decision"].epoch_after
                        == state["decision"].epoch_before
                    ):
                        state["post_submit_decision"] = (
                            self._apply_gate_transition(
                                self._sn_active_gate.observe_fault
                            )
                        )
                    self.sn_lptg_invalid_result_count += 1
                    self._sn_worker_fault_observed = True
                    submitted = False
                else:
                    self._sn_submission_parent_speed = float(
                        state["parent_speed"]
                    )
                    self._sn_submission_input_speed = float(
                        state["input_speed"]
                    )
                    live = state["live"]
                    self._sn_submission_math_context = AsyncShadowFrameContext(
                        frame_sequence=int(held.frame_sequence),
                        base_steering_rad=float(held.base_steering_rad),
                        input_speed_mps=float(state["parent_speed"]),
                        evidence_sequence=int(held.evidence_sequence),
                        selected_gap_index=int(held.selected_gap_index),
                        selected_is_latest=bool(held.selected_is_latest),
                        parent_evaluated=bool(live.parent_evaluated),
                        parent_candidate_valid=bool(
                            live.parent_candidate_valid
                        ),
                        parent_recovery=bool(live.parent_recovery),
                        steering_after_parent_rad=float(state["base"]),
                        speed_after_parent_mps=float(state["parent_speed"]),
                        final_steering_rad=float(final_steering),
                        final_speed_mps=float(final_speed),
                    )
            elif submit_reason in ("submit_fault", "invalid_future"):
                worker.disabled = True
                state["post_submit_fault"] = True
                state["post_submit_reason"] = (
                    POST_SUBMIT_REASON[submit_reason]
                )
                if (
                    state["decision"].epoch_after
                    == state["decision"].epoch_before
                ):
                    state["post_submit_decision"] = (
                        self._apply_gate_transition(
                            self._sn_active_gate.observe_fault
                        )
                    )
                self._sn_worker_fault_observed = True
                self.sn_lptg_invalid_result_count += 1
            elif submit_reason == "worker_busy":
                state["post_submit_reason"] = POST_SUBMIT_REASON[
                    "worker_busy"
                ]

        # Construct both evidence records before either DDS write.  Their
        # actual publisher calls can then be adjacent, which makes recorder
        # receipt order reflect the causal schema14 -> schema15 -> drive order
        # even under normal executor jitter.  A malformed mathematical result
        # is fail-closed in this same frame and can never reach the drive topic.
        schema14_message = None
        harvest = state.get("harvest")
        if harvest is not None and harvest.valid:
            try:
                schema14_message = self._build_schema14_message(harvest)
                state["math_published"] = True
            except Exception as error:
                self.sn_lptg_invalid_result_count += 1
                if worker is not None:
                    worker.disabled = True
                state["decision"] = self._apply_gate_transition(
                    self._sn_active_gate.observe_fault
                )
                state["authorized"] = False
                state["math_published"] = False
                self._sn_worker_fault_observed = True
                self._sn_submission_parent_speed = None
                self._sn_submission_input_speed = None
                self._sn_submission_math_context = None
                self._sn_one_shot_cooldown_pending = False
                submitted = False
                applied = False
                revoked = True
                final_steering = 0.0
                final_speed = 0.0
                drive_msg.drive.steering_angle = 0.0
                drive_msg.drive.speed = 0.0
                self._rebind_parent_steering_history(
                    0.0, state["prior_stamp"], state["prior_steering"]
                )
                self.get_logger().error(
                    "SN-LPTG v12 schema14 result rejected; command stopped: %s"
                    % error
                )

        handoff_message = None
        if schema14_message is not None:
            handoff_message = self._build_handoff_state_message(
                state, final_steering, final_speed, applied, revoked, submitted
            )

        self._sn_last_final_steering = final_steering
        if schema14_message is not None:
            self._publish_schema14_message(schema14_message)
        self._publish_handoff_state(
            state, final_steering, final_speed, applied, revoked, submitted,
            handoff_message,
        )
        if applied:
            self.sn_lptg_applied_count += 1
        self._sn_pending_state = None
        return drive_msg

    def destroy_node(self):
        worker = self._sn_worker or self._sn_worker_bootstrap
        self.get_logger().info(
            "sn_lptg_async_active_v12 applied=%d revoked=%d schema14=%d "
            "faults=%d"
            % (
                self.sn_lptg_applied_count,
                self.sn_lptg_revoked_count,
                self.sn_lptg_published_count,
                worker.fault_count if worker is not None else 0,
            )
        )
        executor = self._sn_executor
        self._sn_worker = None
        self._sn_worker_bootstrap = None
        self._sn_executor = None
        self._sn_worker_ready_future = None
        self._sn_one_shot_cooldown_pending = False
        paired_publisher = getattr(
            self, "_sn_evidence_drive_publisher", None
        )
        if paired_publisher is not None:
            paired_publisher.clear_pending()
        if worker is not None:
            worker.shutdown()
        elif executor is not None:
            executor.shutdown(wait=True)
        return super().destroy_node()


def main(args=None):
    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = AsyncActiveSnLptgMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
