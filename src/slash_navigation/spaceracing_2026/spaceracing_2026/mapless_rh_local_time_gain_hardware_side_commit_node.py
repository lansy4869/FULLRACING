"""Hardware v9 adapter with current-scan side-obstacle commitment.

This entry point composes, without modifying them:

* the frozen fastest local-time-gain v9 controller;
* the 2026-08-03 evidence-bound steering stabilizer;
* the non-reversal motion-hold speed adapter; and
* a current-scan, vehicle-geometry side-obstacle direction commitment.

The side layer shapes the planner request before the existing stabilizer.  A
post-route check may block speed, but never overwrites a trajectory after the
adaptive/recovery layer has certified it.  RB, freshness, front-stop and final
actuator authority remain in the downstream hardware guard.

``SIDE_STATE_TOPIC`` is a Float32MultiArray with fields:

0 schema, 1 planner steering, 2 side-shaped steering, 3 active, 4 valid,
5 observed avoid direction, 6 enforced direction, 7 committed direction,
8 pending direction, 9 confirmation count, 10 release count, 11 target
magnitude, 12-13 left/right body clearance, 14-15 left/right body sample
count, 16 reason code, 17 evidence is new, 18 positive scan angle is
vehicle-left, 19 observed evidence priority, 20 committed priority, 21
pending priority, 22-23 left/right sector q10 range, 24-25 left/right sector
median range, 26-27 left/right sector sample count, 28 sector layer enabled.
29 selected-control evidence sequence, 30-31 selected source stamp in split
milliseconds, 32-33 selected receipt stamp in split milliseconds, and 34
whether the selected scan came from the latest-only evidence channel.
35-36 are the left/right nearest stable five-degree sector-cluster forward
longitudinal distances;
37 is the geometry-derived minimum enter range; 38-42 record LiDAR-to-front,
vehicle length/width, design speed and response-time budget respectively.
43 is the raw current-scan observation reason code; 44 is the independent
geometry-preview lateral influence half-width; 45 is the protected vehicle
half-width; 46 is the configured pending-neutral grace limit; and 47 is the
currently consumed pending-neutral grace count.
"""

import math

import rclpy
from std_msgs.msg import Bool, Float32MultiArray

from . import battle_fast2_node as _implementation
from .hardware_side_obstacle_commitment import (
    SideObstacleCommitmentConfig,
    SideObstacleCommitter,
    observe_side_obstacles,
)
from .mapless_rh_highspeed_fresh_node import _discard_legacy_print
from .mapless_rh_local_time_gain_hardware_motion_hold_node import (
    MotionHoldHardwareLocalTimeGainMaplessRhNode,
)


METHOD_ID = "mapless_rh_local_time_gain_v9_hardware_side_commit"
SIDE_STATE_TOPIC = "/vda_rhp/v9_shadow/side_obstacle_commitment_state"
SIDE_FINAL_BLOCK_TOPIC = "/vda_rhp/v9_shadow/side_obstacle_final_block"
SIDE_STATE_SCHEMA_VERSION = 5.0

_REASON_CODES = {
    "no_one_sided_near_obstacle": 0.0,
    "right_obstacle_request_left": 1.0,
    "left_obstacle_request_right": 2.0,
    "bilateral_obstacle_ambiguous": 3.0,
    "waiting_for_second_side_obstacle_scan": 4.0,
    "side_obstacle_direction_committed": 5.0,
    "committed_side_obstacle_target": 6.0,
    "waiting_for_opposite_side_confirmation": 7.0,
    "opposite_side_obstacle_committed": 8.0,
    "side_obstacle_release_hysteresis": 9.0,
    "side_obstacle_commitment_released": 10.0,
    "repeated_scan_target_held": 11.0,
    "scan_metadata_invalid": 12.0,
    "non_finite_steering_request": 13.0,
    "right_sector_request_left": 14.0,
    "left_sector_request_right": 15.0,
    "lower_priority_opposite_suppressed": 16.0,
    "side_observation_protocol_invalid": 17.0,
    "right_geometry_preview_request_left": 18.0,
    "left_geometry_preview_request_right": 19.0,
    "pending_side_obstacle_dropout_grace": 20.0,
    "pending_side_obstacle_dropout_expired": 21.0,
    "pending_side_obstacle_replaced_by_opposite": 22.0,
    "noncompact_preview_support_rejected": 23.0,
}


def side_commit_final_command_valid(decision, steering_angle_rad):
    """Return whether a final route command satisfies an active commitment."""

    try:
        steering = float(steering_angle_rad)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(steering):
        return False
    if decision is None or not bool(getattr(decision, "input_valid", False)):
        return False
    if not bool(getattr(decision, "active", False)):
        return True
    direction = int(getattr(decision, "enforced_direction", 0))
    magnitude = float(getattr(decision, "target_magnitude_rad", 0.0))
    if direction not in (-1, 1) or not math.isfinite(magnitude):
        return False
    # The upstream target remains 0.14--0.22 rad.  The post-route gate only
    # prevents motion in the wrong direction or while still effectively
    # neutral; waiting for the full target here would reintroduce motor pulses
    # during the existing bounded steering slew.
    required = min(0.06, magnitude)
    return bool(steering * float(direction) >= required)


def _finite_debug(value, missing=-1.0):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(missing)
    return result if math.isfinite(result) else float(missing)


class SideCommitHardwareLocalTimeGainMaplessRhNode(
    MotionHoldHardwareLocalTimeGainMaplessRhNode
):
    """Run v9 with a stable away-from-side-obstacle hardware target."""

    def __init__(self):
        self._side_observation = None
        self._side_commit_decision = None
        self._side_committer = None
        self._side_scan_evidence_id = None
        self._side_final_block_count = 0
        super().__init__()

        self.declare_parameter(
            "hardware_side_obstacle_commitment_enabled", True
        )
        self.declare_parameter("hardware_side_vehicle_length_m", 0.55)
        self.declare_parameter("hardware_side_vehicle_width_m", 0.293)
        self.declare_parameter("hardware_side_vehicle_height_m", 0.26)
        self.declare_parameter("hardware_side_wheelbase_m", 0.25)
        self.declare_parameter(
            "hardware_side_laser_to_front_bumper_m", 0.18
        )
        self.declare_parameter(
            "hardware_side_geometry_lateral_margin_m", 0.05
        )
        self.declare_parameter("hardware_side_design_speed_mps", 1.20)
        self.declare_parameter(
            "hardware_side_response_time_budget_s", 0.30
        )
        self.declare_parameter("hardware_side_longitudinal_min_m", -0.10)
        self.declare_parameter("hardware_side_longitudinal_max_m", 0.80)
        self.declare_parameter(
            "hardware_side_minimum_angle_rad", math.radians(12.0)
        )
        self.declare_parameter(
            "hardware_side_maximum_angle_rad", math.radians(80.0)
        )
        self.declare_parameter("hardware_side_minimum_samples", 5)
        self.declare_parameter("hardware_side_robust_quantile", 0.10)
        self.declare_parameter("hardware_side_enter_clearance_m", 0.16)
        self.declare_parameter("hardware_side_release_clearance_m", 0.26)
        self.declare_parameter("hardware_side_dominance_margin_m", 0.10)
        self.declare_parameter("hardware_side_confirmation_scans", 2)
        self.declare_parameter(
            "hardware_side_pending_neutral_grace_scans", 1
        )
        self.declare_parameter("hardware_side_release_scans", 5)
        self.declare_parameter("hardware_side_minimum_steering_rad", 0.14)
        self.declare_parameter("hardware_side_close_clearance_m", 0.08)
        self.declare_parameter("hardware_side_close_steering_rad", 0.18)
        self.declare_parameter("hardware_side_critical_clearance_m", 0.00)
        self.declare_parameter("hardware_side_critical_steering_rad", 0.22)
        self.declare_parameter("hardware_side_maximum_steering_rad", 0.22)
        self.declare_parameter("hardware_side_target_step_rad", 0.025)
        self.declare_parameter(
            "hardware_side_positive_scan_angle_is_vehicle_left", False
        )
        self.declare_parameter(
            "hardware_side_sector_commitment_enabled", True
        )
        self.declare_parameter(
            "hardware_side_sector_minimum_angle_rad",
            math.radians(10.0),
        )
        self.declare_parameter(
            "hardware_side_sector_maximum_angle_rad",
            math.radians(85.0),
        )
        self.declare_parameter("hardware_side_sector_minimum_samples", 5)
        self.declare_parameter(
            "hardware_side_sector_robust_quantile", 0.10
        )
        self.declare_parameter(
            "hardware_side_sector_enter_range_m", 0.95
        )
        self.declare_parameter(
            "hardware_side_sector_release_range_m", 1.15
        )
        self.declare_parameter(
            "hardware_side_sector_range_dominance_m", 0.10
        )
        self.declare_parameter(
            "hardware_side_sector_median_dominance_m", 0.15
        )
        self.declare_parameter(
            "hardware_side_sector_minimum_steering_rad", 0.12
        )
        self.declare_parameter(
            "hardware_side_sector_close_range_m", 0.85
        )
        self.declare_parameter(
            "hardware_side_sector_close_steering_rad", 0.16
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_enabled", True
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_lateral_influence_m", 0.30
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_minimum_angle_rad",
            math.radians(3.0),
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_maximum_angle_rad",
            math.radians(85.0),
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_local_window_rad",
            math.radians(5.0),
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_compact_support_enabled",
            False,
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_enter_range_m", 1.50
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_release_range_m", 1.70
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_range_dominance_m", 0.15
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_median_dominance_m", 0.20
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_minimum_steering_rad", 0.12
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_close_range_m", 1.25
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_close_steering_rad", 0.18
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_critical_range_m", 1.12
        )
        self.declare_parameter(
            "hardware_side_geometry_preview_critical_steering_rad", 0.22
        )
        self.declare_parameter(
            "hardware_side_state_topic", SIDE_STATE_TOPIC
        )
        self.declare_parameter(
            "hardware_side_final_block_topic", SIDE_FINAL_BLOCK_TOPIC
        )

        self.hardware_side_obstacle_commitment_enabled = bool(
            self.get_parameter(
                "hardware_side_obstacle_commitment_enabled"
            ).value
        )
        config = SideObstacleCommitmentConfig(
            vehicle_length_m=float(
                self.get_parameter("hardware_side_vehicle_length_m").value
            ),
            vehicle_width_m=float(
                self.get_parameter("hardware_side_vehicle_width_m").value
            ),
            vehicle_height_m=float(
                self.get_parameter("hardware_side_vehicle_height_m").value
            ),
            wheelbase_m=float(
                self.get_parameter("hardware_side_wheelbase_m").value
            ),
            laser_to_front_bumper_m=float(
                self.get_parameter(
                    "hardware_side_laser_to_front_bumper_m"
                ).value
            ),
            geometry_lateral_margin_m=float(
                self.get_parameter(
                    "hardware_side_geometry_lateral_margin_m"
                ).value
            ),
            design_speed_mps=float(
                self.get_parameter("hardware_side_design_speed_mps").value
            ),
            response_time_budget_s=float(
                self.get_parameter(
                    "hardware_side_response_time_budget_s"
                ).value
            ),
            longitudinal_min_m=float(
                self.get_parameter(
                    "hardware_side_longitudinal_min_m"
                ).value
            ),
            longitudinal_max_m=float(
                self.get_parameter(
                    "hardware_side_longitudinal_max_m"
                ).value
            ),
            minimum_side_angle_rad=float(
                self.get_parameter("hardware_side_minimum_angle_rad").value
            ),
            maximum_side_angle_rad=float(
                self.get_parameter("hardware_side_maximum_angle_rad").value
            ),
            minimum_side_samples=int(
                self.get_parameter("hardware_side_minimum_samples").value
            ),
            robust_quantile=float(
                self.get_parameter("hardware_side_robust_quantile").value
            ),
            enter_body_clearance_m=float(
                self.get_parameter("hardware_side_enter_clearance_m").value
            ),
            release_body_clearance_m=float(
                self.get_parameter(
                    "hardware_side_release_clearance_m"
                ).value
            ),
            dominance_margin_m=float(
                self.get_parameter(
                    "hardware_side_dominance_margin_m"
                ).value
            ),
            confirmation_scans=int(
                self.get_parameter("hardware_side_confirmation_scans").value
            ),
            pending_neutral_grace_scans=int(
                self.get_parameter(
                    "hardware_side_pending_neutral_grace_scans"
                ).value
            ),
            release_scans=int(
                self.get_parameter("hardware_side_release_scans").value
            ),
            minimum_evasive_steering_rad=float(
                self.get_parameter(
                    "hardware_side_minimum_steering_rad"
                ).value
            ),
            close_body_clearance_m=float(
                self.get_parameter("hardware_side_close_clearance_m").value
            ),
            close_evasive_steering_rad=float(
                self.get_parameter("hardware_side_close_steering_rad").value
            ),
            critical_body_clearance_m=float(
                self.get_parameter(
                    "hardware_side_critical_clearance_m"
                ).value
            ),
            critical_evasive_steering_rad=float(
                self.get_parameter(
                    "hardware_side_critical_steering_rad"
                ).value
            ),
            maximum_steering_rad=float(
                self.get_parameter("hardware_side_maximum_steering_rad").value
            ),
            committed_target_step_rad=float(
                self.get_parameter("hardware_side_target_step_rad").value
            ),
            positive_scan_angle_is_vehicle_left=bool(
                self.get_parameter(
                    "hardware_side_positive_scan_angle_is_vehicle_left"
                ).value
            ),
            sector_commitment_enabled=bool(
                self.get_parameter(
                    "hardware_side_sector_commitment_enabled"
                ).value
            ),
            sector_minimum_angle_rad=float(
                self.get_parameter(
                    "hardware_side_sector_minimum_angle_rad"
                ).value
            ),
            sector_maximum_angle_rad=float(
                self.get_parameter(
                    "hardware_side_sector_maximum_angle_rad"
                ).value
            ),
            sector_minimum_samples=int(
                self.get_parameter(
                    "hardware_side_sector_minimum_samples"
                ).value
            ),
            sector_robust_quantile=float(
                self.get_parameter(
                    "hardware_side_sector_robust_quantile"
                ).value
            ),
            sector_enter_range_m=float(
                self.get_parameter(
                    "hardware_side_sector_enter_range_m"
                ).value
            ),
            sector_release_range_m=float(
                self.get_parameter(
                    "hardware_side_sector_release_range_m"
                ).value
            ),
            sector_range_dominance_m=float(
                self.get_parameter(
                    "hardware_side_sector_range_dominance_m"
                ).value
            ),
            sector_median_dominance_m=float(
                self.get_parameter(
                    "hardware_side_sector_median_dominance_m"
                ).value
            ),
            sector_minimum_steering_rad=float(
                self.get_parameter(
                    "hardware_side_sector_minimum_steering_rad"
                ).value
            ),
            sector_close_range_m=float(
                self.get_parameter(
                    "hardware_side_sector_close_range_m"
                ).value
            ),
            sector_close_steering_rad=float(
                self.get_parameter(
                    "hardware_side_sector_close_steering_rad"
                ).value
            ),
            geometry_preview_enabled=bool(
                self.get_parameter(
                    "hardware_side_geometry_preview_enabled"
                ).value
            ),
            geometry_preview_lateral_influence_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_lateral_influence_m"
                ).value
            ),
            geometry_preview_minimum_angle_rad=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_minimum_angle_rad"
                ).value
            ),
            geometry_preview_maximum_angle_rad=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_maximum_angle_rad"
                ).value
            ),
            geometry_preview_local_window_rad=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_local_window_rad"
                ).value
            ),
            geometry_preview_compact_support_enabled=bool(
                self.get_parameter(
                    "hardware_side_geometry_preview_compact_support_enabled"
                ).value
            ),
            geometry_preview_enter_range_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_enter_range_m"
                ).value
            ),
            geometry_preview_release_range_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_release_range_m"
                ).value
            ),
            geometry_preview_range_dominance_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_range_dominance_m"
                ).value
            ),
            geometry_preview_median_dominance_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_median_dominance_m"
                ).value
            ),
            geometry_preview_minimum_steering_rad=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_minimum_steering_rad"
                ).value
            ),
            geometry_preview_close_range_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_close_range_m"
                ).value
            ),
            geometry_preview_close_steering_rad=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_close_steering_rad"
                ).value
            ),
            geometry_preview_critical_range_m=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_critical_range_m"
                ).value
            ),
            geometry_preview_critical_steering_rad=float(
                self.get_parameter(
                    "hardware_side_geometry_preview_critical_steering_rad"
                ).value
            ),
        )
        if (
            abs(
                float(config.maximum_steering_rad)
                - float(self.command_steering_limit)
            )
            > 1.0e-9
        ):
            raise ValueError(
                "side commitment and controller steering limits must match"
            )
        self._side_committer = SideObstacleCommitter(config)
        self.side_state_pub = self.create_publisher(
            Float32MultiArray,
            str(self.get_parameter("hardware_side_state_topic").value),
            10,
        )
        self.side_final_block_pub = self.create_publisher(
            Bool,
            str(
                self.get_parameter("hardware_side_final_block_topic").value
            ),
            10,
        )

    def _update_side_observation(self, data):
        if (
            self.hardware_side_obstacle_commitment_enabled
            and self._side_committer is not None
        ):
            self._side_observation = observe_side_obstacles(
                ranges=data.ranges,
                angle_min=data.angle_min,
                angle_increment=data.angle_increment,
                range_min=data.range_min,
                range_max=data.range_max,
                config=self._side_committer.config,
            )
        else:
            self._side_observation = None
            self._side_commit_decision = None
            self._side_scan_evidence_id = None

    def _selected_side_evidence_identity(self):
        """Identify the exact ranges selected for v9, not their outer callback."""

        sequence = int(
            getattr(self, "selected_control_scan_evidence_sequence", 0)
        )
        source_stamp_ns = int(
            getattr(self, "selected_control_scan_source_stamp_ns", 0)
        )
        receipt_stamp_ns = int(
            getattr(self, "selected_control_scan_receipt_stamp_ns", 0)
        )
        if sequence > 0 or source_stamp_ns > 0 or receipt_stamp_ns > 0:
            return (
                "selected_control_scan",
                sequence,
                source_stamp_ns,
                receipt_stamp_ns,
            )
        return getattr(self, "_hardware_scan_evidence_id", None)

    def _select_control_scan(self, primary):
        """Bind side evidence to the exact scan selected for v9 control."""

        selected = super()._select_control_scan(primary)
        self._update_side_observation(selected)
        self._side_scan_evidence_id = self._selected_side_evidence_identity()
        return selected

    def middle_line_callback(self, data):
        return super().middle_line_callback(data)

    def _publish_side_state(self, decision):
        observation = decision.observation
        source_high, source_low = self._split_stamp_ms(
            getattr(self, "selected_control_scan_source_stamp_ns", 0)
        )
        receipt_high, receipt_low = self._split_stamp_ms(
            getattr(self, "selected_control_scan_receipt_stamp_ns", 0)
        )
        message = Float32MultiArray()
        message.data = [
            SIDE_STATE_SCHEMA_VERSION,
            float(decision.requested_steering_rad),
            float(decision.steering_angle_rad),
            1.0 if decision.active else 0.0,
            1.0 if decision.input_valid else 0.0,
            float(observation.avoid_direction),
            float(decision.enforced_direction),
            float(decision.committed_direction),
            float(decision.pending_direction),
            float(decision.confirmation_count),
            float(decision.release_count),
            float(decision.target_magnitude_rad),
            _finite_debug(observation.left_body_clearance_m),
            _finite_debug(observation.right_body_clearance_m),
            float(observation.left_sample_count),
            float(observation.right_sample_count),
            _REASON_CODES.get(decision.reason, -1.0),
            1.0 if decision.evidence_is_new else 0.0,
            (
                1.0
                if self._side_committer.config.positive_scan_angle_is_vehicle_left
                else 0.0
            ),
            float(decision.evidence_priority),
            float(decision.committed_priority),
            float(decision.pending_priority),
            _finite_debug(observation.left_sector_range_m),
            _finite_debug(observation.right_sector_range_m),
            _finite_debug(observation.left_sector_median_m),
            _finite_debug(observation.right_sector_median_m),
            float(observation.left_sector_sample_count),
            float(observation.right_sector_sample_count),
            (
                1.0
                if self._side_committer.config.sector_commitment_enabled
                else 0.0
            ),
            float(
                getattr(self, "selected_control_scan_evidence_sequence", 0)
            ),
            source_high,
            source_low,
            receipt_high,
            receipt_low,
            (
                1.0
                if bool(
                    getattr(self, "selected_control_scan_is_latest", False)
                )
                else 0.0
            ),
            _finite_debug(observation.left_sector_stable_range_m),
            _finite_debug(observation.right_sector_stable_range_m),
            float(
                self._side_committer.config.minimum_geometry_sector_enter_range_m
            ),
            float(self._side_committer.config.laser_to_front_bumper_m),
            float(self._side_committer.config.vehicle_length_m),
            float(self._side_committer.config.vehicle_width_m),
            float(self._side_committer.config.design_speed_mps),
            float(self._side_committer.config.response_time_budget_s),
            _REASON_CODES.get(observation.reason, -1.0),
            float(
                self._side_committer.config.geometry_preview_lateral_influence_m
            ),
            float(self._side_committer.config.protected_half_width_m),
            float(self._side_committer.config.pending_neutral_grace_scans),
            float(decision.pending_neutral_count),
        ]
        self.side_state_pub.publish(message)

    def apply_advisor_steering_rate_limit(self, steering_angle):
        if (
            not self.hardware_side_obstacle_commitment_enabled
            or self._side_committer is None
            or self._side_observation is None
        ):
            return super().apply_advisor_steering_rate_limit(steering_angle)
        decision = self._side_committer.update(
            self._side_observation,
            steering_angle,
            (
                self._side_scan_evidence_id
                if self._side_scan_evidence_id is not None
                else self._hardware_scan_evidence_id
            ),
        )
        self._side_commit_decision = decision
        self._publish_side_state(decision)
        return super().apply_advisor_steering_rate_limit(
            decision.steering_angle_rad
        )

    def _publish_side_final_block(self, blocked):
        message = Bool()
        message.data = bool(blocked)
        self.side_final_block_pub.publish(message)

    def _apply_hardware_speed_gate(self, drive_msg):
        decision = self._side_commit_decision
        try:
            final_steering = float(drive_msg.drive.steering_angle)
        except (AttributeError, TypeError, ValueError, OverflowError):
            final_steering = math.nan
        blocked = bool(
            self.hardware_side_obstacle_commitment_enabled
            and not side_commit_final_command_valid(
                decision,
                final_steering,
            )
        )
        self._publish_side_final_block(blocked)
        if blocked:
            drive_msg.drive.speed = 0.0
            self.last_adaptive_command_speed = 0.0
            if self._route_pending_state is not None:
                self._route_pending_state["speed"] = 0.0
            self._side_final_block_count += 1
        # A zero imposed above makes non-reversal motion-hold ineligible, so
        # this side-direction block always has priority over motion continuity.
        return super()._apply_hardware_speed_gate(drive_msg)

    def destroy_node(self):
        self.get_logger().info(
            "v9 hardware side-commit final speed blocks=%d"
            % self._side_final_block_count
        )
        return super().destroy_node()


def main(args=None):
    """Run the side-committed hardware v9 adapter."""

    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = SideCommitHardwareLocalTimeGainMaplessRhNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
