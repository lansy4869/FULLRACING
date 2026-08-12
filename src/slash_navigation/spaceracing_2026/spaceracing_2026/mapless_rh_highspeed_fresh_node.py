"""Selective latest-scan straight path around frozen Mapless-RH v5.

The frozen ``battle_fast2_node.py`` authority, its depth-10 primary
subscription, all curve commands, and all parameters remain unchanged.  The
inherited shield subscription alone uses BestEffort KeepLast(1).  When the
previous v5 state already declares a straight and three distinct current
scans prove a centred, obstacle-free opening, the next v5 update consumes the
latest scan.  Every failed condition returns to the queued v5 path immediately.

The command header remains the older primary-callback header in both modes.
That timestamp is the oldest causal evidence because the authorization state
was produced by the preceding queued v5 update.  It is therefore conservative,
monotonic, and never claims that this multi-input decision is newer than it
really is.  The latest scan is copied before v5 mutates its ranges.
"""

import copy
import math

import numpy as np
import rclpy
from rclpy.qos import (
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import LaserScan

from . import battle_fast2_node as _implementation


METHOD_ID = "mapless_rh_highspeed_hybrid_fresh"
LATEST_SHIELD_QOS_DEPTH = 1
LATEST_SCAN_MAX_RECEIPT_AGE_S = 0.05
LATEST_SCAN_CONFIRMATIONS = 3
FORWARD_HALF_ANGLE_DEG = 10.0
FORWARD_MIN_CLEARANCE_M = 4.2
OPEN_RANGE_THRESHOLD_M = 2.5
OPEN_MIN_WIDTH_DEG = 42.0
OPEN_MAX_CENTER_ANGLE_DEG = 6.0
PREVIOUS_STEERING_MAX_RAD = 0.06


def _discard_legacy_print(*_args, **_kwargs):
    """Drop legacy per-frame terminal output without changing decisions."""


def latest_shield_qos():
    return QoSProfile(
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=LATEST_SHIELD_QOS_DEPTH,
    )


def is_latest_shield_subscription(msg_type, callback):
    return bool(
        msg_type is LaserScan
        and getattr(callback, "__name__", "") == "shield_scan_callback"
    )


def scan_stamp_ns(scan):
    return (
        int(scan.header.stamp.sec) * 1_000_000_000
        + int(scan.header.stamp.nanosec)
    )


def _longest_true_run(angles, mask):
    best = None
    start = None
    for index, value in enumerate(np.r_[mask, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            end = index - 1
            width = float(angles[end] - angles[start])
            center = float(0.5 * (angles[end] + angles[start]))
            candidate = (width, -abs(center), center)
            if best is None or candidate > best:
                best = candidate
            start = None
    return best


def is_proven_open_straight(scan):
    ranges = np.asarray(scan.ranges, dtype=float).ravel()
    if ranges.size < 5:
        return False
    angle_min = float(scan.angle_min)
    angle_increment = float(scan.angle_increment)
    range_max = float(scan.range_max)
    if (
        not math.isfinite(angle_min)
        or not math.isfinite(angle_increment)
        or angle_increment <= 0.0
        or not math.isfinite(range_max)
        or range_max <= 0.0
    ):
        return False
    angles = angle_min + np.arange(ranges.size, dtype=float) * angle_increment
    normalized = ranges.copy()
    normalized[np.isposinf(normalized)] = range_max
    valid = np.isfinite(normalized) & (normalized > 0.05)
    forward = np.abs(angles) <= math.radians(FORWARD_HALF_ANGLE_DEG)
    if np.count_nonzero(forward) < 3 or not np.all(valid[forward]):
        return False
    if float(np.min(normalized[forward])) < FORWARD_MIN_CLEARANCE_M:
        return False
    field = np.abs(angles) <= math.pi / 2.0
    opening = _longest_true_run(
        angles[field],
        valid[field] & (normalized[field] >= OPEN_RANGE_THRESHOLD_M),
    )
    if opening is None:
        return False
    width, _negative_abs_center, center = opening
    return bool(
        width >= math.radians(OPEN_MIN_WIDTH_DEG)
        and abs(center) <= math.radians(OPEN_MAX_CENTER_ANGLE_DEG)
    )


class ConsecutiveEvidenceGate:
    def __init__(self, required=LATEST_SCAN_CONFIRMATIONS):
        self.required = int(required)
        self.last_stamp_ns = None
        self.count = 0

    def reset(self):
        self.last_stamp_ns = None
        self.count = 0

    def update(self, valid, stamp_ns):
        if not valid or stamp_ns <= 0:
            self.reset()
            return False
        if self.last_stamp_ns is not None and stamp_ns < self.last_stamp_ns:
            self.reset()
            return False
        if stamp_ns != self.last_stamp_ns:
            self.count += 1
            self.last_stamp_ns = stamp_ns
        return self.count >= self.required


def latest_scan_with_conservative_header(latest, primary):
    selected = copy.deepcopy(latest)
    selected.header = copy.deepcopy(primary.header)
    return selected


class FreshScanBattleVehicleNode(_implementation.BattleVehicleNode):
    """Use latest ranges only inside a current, confirmed v5 straight."""

    def __init__(self):
        self.latest_straight_gate = ConsecutiveEvidenceGate()
        self.latest_straight_selection_count = 0
        self.selected_control_scan_source_stamp_ns = 0
        self.selected_control_scan_receipt_stamp_ns = 0
        self.selected_control_scan_evidence_sequence = 0
        self.selected_control_scan_is_latest = False
        self._selected_control_scan_identity = None
        super().__init__()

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
        if is_latest_shield_subscription(msg_type, callback):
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

    def _select_control_scan(self, primary):
        v5_straight = bool(
            getattr(self, "GO_STARIGHT", 0) == 1
            and getattr(self, "last_in_straight", False)
        )
        obstacle = bool(
            getattr(self, "Follow", False)
            or getattr(self, "chaoche", False)
            or getattr(self, "dynamic_obs", False)
        )
        previous_steering = float(
            getattr(self, "last_adaptive_steering", 0.0)
        )
        latest = getattr(self, "last_shield_scan", None)
        receipt_ns = getattr(self, "last_shield_scan_stamp_ns", None)
        now_ns = self.get_clock().now().nanoseconds
        valid = bool(
            v5_straight
            and not obstacle
            and math.isfinite(previous_steering)
            and abs(previous_steering) <= PREVIOUS_STEERING_MAX_RAD
            and latest is not None
            and receipt_ns is not None
            and 0
            <= now_ns - int(receipt_ns)
            <= int(LATEST_SCAN_MAX_RECEIPT_AGE_S * 1.0e9)
            and scan_stamp_ns(latest) > scan_stamp_ns(primary)
            and is_proven_open_straight(latest)
        )
        latest_stamp = scan_stamp_ns(latest) if latest is not None else 0
        if not self.latest_straight_gate.update(valid, latest_stamp):
            primary_receipt_ns = int(
                getattr(self, "_route_callback_receipt_ns", now_ns)
            )
            self._record_control_scan_provenance(
                scan_stamp_ns(primary),
                primary_receipt_ns,
                False,
            )
            return primary
        self._record_control_scan_provenance(
            latest_stamp,
            int(receipt_ns),
            True,
        )
        self.latest_straight_selection_count += 1
        if self.latest_straight_selection_count % 250 == 0:
            self.get_logger().info(
                "selective_latest_straight selections=%d"
                % self.latest_straight_selection_count
            )
        return latest_scan_with_conservative_header(latest, primary)

    def _record_control_scan_provenance(
        self,
        source_stamp_ns,
        receipt_stamp_ns,
        is_latest,
    ):
        source = int(source_stamp_ns)
        receipt = int(receipt_stamp_ns)
        identity = (source, receipt)
        if (
            source > 0
            and receipt > 0
            and identity != self._selected_control_scan_identity
        ):
            self.selected_control_scan_evidence_sequence += 1
            self._selected_control_scan_identity = identity
        self.selected_control_scan_source_stamp_ns = source
        self.selected_control_scan_receipt_stamp_ns = receipt
        self.selected_control_scan_is_latest = bool(is_latest)

    def middle_line_callback(self, data):
        return super().middle_line_callback(self._select_control_scan(data))

    def destroy_node(self):
        self.get_logger().info(
            "selective_latest_straight final_selections=%d"
            % self.latest_straight_selection_count
        )
        return super().destroy_node()


def main(args=None):
    """Run the selective fresh-straight candidate."""
    _implementation.print = _discard_legacy_print
    rclpy.init(args=args)
    node = FreshScanBattleVehicleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
