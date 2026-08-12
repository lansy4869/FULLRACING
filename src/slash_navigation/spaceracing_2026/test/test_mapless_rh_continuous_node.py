import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rclpy.qos import QoSHistoryPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.continuous_safety import (  # noqa: E402
    ContinuousSafetyConfig,
    PreparedScan,
    RECOVERY_LATCH_1P2,
    RECOVERY_NORMAL,
    RecoveryCommitDecision,
)
from spaceracing_2026.mapless_rh_continuous_node import (  # noqa: E402
    ContinuousMaplessRhNode,
    METHOD_ID,
    STATE_HEARTBEAT_PERIOD_NS,
    STATE_SCHEMA_VERSION,
    STATE_TOPIC,
)
from spaceracing_2026.mapless_rh_highspeed_fresh_node import (  # noqa: E402,E501
    FreshScanBattleVehicleNode,
)


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class _Clock:
    def __init__(self, nanoseconds=2_000_000_000):
        self.nanoseconds = nanoseconds

    def now(self):
        return SimpleNamespace(nanoseconds=self.nanoseconds)


class _RecordingCommitter:
    def __init__(self):
        self.state = RECOVERY_NORMAL
        self.calls = []

    def update(self, **kwargs):
        self.calls.append(dict(kwargs))
        return RecoveryCommitDecision(
            state=RECOVERY_NORMAL,
            speed_mps=float(kwargs["parent_speed_mps"]),
            reason="normal",
        )


def _drive():
    return SimpleNamespace(
        drive=SimpleNamespace(
            speed=0.0,
            steering_angle=0.0,
        )
    )


def _control_scan(stamp_ns=1_000_000_000):
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(
                sec=int(stamp_ns) // 1_000_000_000,
                nanosec=int(stamp_ns) % 1_000_000_000,
            )
        )
    )


def _prepared_scan():
    points = np.asarray([[5.0, 2.0]], dtype=float)
    points.setflags(write=False)
    return PreparedScan(
        points_vehicle_m=points,
        source_stamp_ns=1_500_000_000,
        receipt_age_s=0.01,
    )


def _bare_node(*, prior_stamp_ns=1_000_000_000):
    node = ContinuousMaplessRhNode.__new__(ContinuousMaplessRhNode)
    node.continuous_config = ContinuousSafetyConfig()
    node.recovery_committer = _RecordingCommitter()
    node.previous_continuous_steering = 0.0
    node.continuity_active = False
    node.continuity_applied_count = 0
    node.recovery_uplift_count = 0
    node.curve_fast_control_count = 0
    node.curve_fast_speed_hold_count = 0
    node._captured_adaptive_result = None
    node._captured_recovery = None
    node._last_continuous_state_signature = None
    node._last_continuous_state_publish_ns = None
    node.last_adaptive_stamp_ns = prior_stamp_ns
    node.last_adaptive_steering = 0.10
    node.last_adaptive_steering_rate = 0.0
    node.last_adaptive_target_angle = 0.10
    node.last_adaptive_command_speed = 0.0
    node.adaptive_speed_config = SimpleNamespace(enabled=True)
    node.GO_STARIGHT = 0
    node.last_in_straight = False
    node.latest_straight_gate = SimpleNamespace(count=0, required=3)
    node.continuous_state_pub = _Publisher()
    node.get_clock = lambda: _Clock()
    node.current_measured_speed = lambda: 1.0
    node._prepare_latest_evidence = lambda _data, _now_ns: None
    node._refresh_prepared_age = lambda _prepared, _now_ns: None
    return node


def test_candidate_has_independent_identity_and_entry_point():
    setup_source = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    node_source = (
        PACKAGE_ROOT
        / "spaceracing_2026"
        / "mapless_rh_continuous_node.py"
    ).read_text(encoding="utf-8")

    assert METHOD_ID == "mapless_rh_continuous_v8"
    assert STATE_SCHEMA_VERSION == 8.0
    assert STATE_TOPIC == "/mapless_rh/continuous_state"
    assert issubclass(ContinuousMaplessRhNode, FreshScanBattleVehicleNode)
    assert (
        "mapless_rh_continuous = "
        "spaceracing_2026.mapless_rh_continuous_node:main"
    ) in setup_source
    assert "MultiThreadedExecutor" not in node_source
    assert "rclpy.spin(node)" in node_source


def test_primary_control_subscription_is_latest_only(monkeypatch):
    node = ContinuousMaplessRhNode.__new__(ContinuousMaplessRhNode)
    captured = {}

    def parent_create(
        self,
        msg_type,
        topic,
        callback,
        qos_profile,
        **_kwargs
    ):
        captured["qos"] = qos_profile
        return object()

    def middle_line_callback(_message):
        pass

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "create_subscription",
        parent_create,
    )

    node.create_subscription(
        LaserScan,
        "/scan",
        middle_line_callback,
        10,
    )

    assert captured["qos"].depth == 1
    assert captured["qos"].history == QoSHistoryPolicy.KEEP_LAST
    assert captured["qos"].reliability == QoSReliabilityPolicy.BEST_EFFORT


def test_latest_evidence_snapshot_keeps_scan_and_receipt_identity_together():
    node = ContinuousMaplessRhNode.__new__(ContinuousMaplessRhNode)
    node.get_clock = lambda: _Clock(2_000_000_123)
    message = object()

    node.shield_scan_callback(message)

    assert node.last_shield_scan is message
    assert node.last_shield_scan_stamp_ns == 2_000_000_123
    assert node.latest_evidence_snapshot == (message, 2_000_000_123)


def test_prepared_evidence_age_stays_bound_to_original_receipt():
    node = ContinuousMaplessRhNode.__new__(ContinuousMaplessRhNode)
    node.continuous_config = ContinuousSafetyConfig()
    prepared = PreparedScan(
        points_vehicle_m=np.asarray([[2.0, 1.0]], dtype=float),
        source_stamp_ns=1_500_000_000,
        receipt_age_s=0.01,
        receipt_stamp_ns=1_980_000_000,
    )
    node.latest_evidence_snapshot = (object(), 1_999_000_000)

    refreshed = node._refresh_prepared_age(prepared, 2_000_000_000)

    assert refreshed is not None
    assert refreshed.receipt_stamp_ns == 1_980_000_000
    assert refreshed.receipt_age_s == pytest.approx(0.025)


def test_parent_schedule_runs_before_evidence_and_first_frame_is_not_smoothed(
    monkeypatch,
):
    events = []
    prepared = _prepared_scan()
    node = _bare_node(prior_stamp_ns=None)

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        events.append("parent")
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(
            active=False,
            reason="not_requested",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.30
        drive_msg.drive.speed = 2.0
        drive_msg.drive.steering_angle = 0.30
        return drive_msg

    def prepare_evidence(_data, _now_ns):
        events.append("evidence")
        return prepared

    def refresh_evidence(_prepared, _now_ns):
        events.append("refresh")
        return prepared

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_continuous_node."
        "continuity_steering_candidate",
        lambda *_args: 0.292,
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_continuous_node.certify_tail",
        lambda *_args, **_kwargs: pytest.fail(
            "first control frame must not attempt continuity certification"
        ),
    )
    node._prepare_latest_evidence = prepare_evidence
    node._refresh_prepared_age = refresh_evidence

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert events == ["parent"]
    assert result.drive.steering_angle == pytest.approx(0.30)
    assert node.last_adaptive_steering == pytest.approx(0.30)
    assert not node.continuity_active
    state = node.continuous_state_pub.messages[-1].data
    assert state[4] == pytest.approx(0.30)
    assert state[5] == pytest.approx(0.30)
    assert state[6] == 0.0


def test_curve_skips_scan_preparation_and_continuity_certification(
    monkeypatch,
):
    node = _bare_node()
    node.last_adaptive_steering = 0.10

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(
            active=False,
            reason="not_requested",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.12
        drive_msg.drive.speed = 2.0
        drive_msg.drive.steering_angle = 0.12
        return drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )
    node._prepare_latest_evidence = lambda *_args: pytest.fail(
        "ordinary curves must skip evidence preparation"
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_continuous_node.certify_tail",
        lambda *_args, **_kwargs: pytest.fail(
            "ordinary curves must skip continuity certification"
        ),
    )

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert result.drive.steering_angle == pytest.approx(0.12)
    assert not node.continuity_active
    state = node.continuous_state_pub.messages[-1].data
    assert state[3] == 0.0
    assert state[4] == pytest.approx(0.12)
    assert state[5] == pytest.approx(0.12)
    assert state[6] == 0.0


def test_latched_recovery_cluster_skips_useless_certificate_work(
    monkeypatch,
):
    node = _bare_node()
    node.recovery_committer.state = RECOVERY_LATCH_1P2

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=False
        )
        self._captured_recovery = SimpleNamespace(
            active=True,
            reason="primary_fallback",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.20
        drive_msg.drive.speed = 1.20
        drive_msg.drive.steering_angle = 0.20
        return drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )
    node._prepare_latest_evidence = lambda *_args: pytest.fail(
        "latched 1.2 cluster has no remaining uplift credit"
    )
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_continuous_node.certify_tail",
        lambda *_args, **_kwargs: pytest.fail(
            "latched 1.2 cluster must not recertify"
        ),
    )

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert result.drive.speed == pytest.approx(1.20)
    assert node.recovery_committer.calls[-1]["certificate_positive"] is False
    state = node.continuous_state_pub.messages[-1].data
    assert state[3] == 0.0
    assert state[12] == 0.0


def test_curve_fast_ablation_uses_explicit_1p9_recovery_platform(
    monkeypatch,
):
    node = _bare_node()
    node.continuous_config = ContinuousSafetyConfig(
        curve_fast_experiment_enabled=True,
    )

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=False
        )
        self._captured_recovery = SimpleNamespace(
            active=True,
            reason="primary_fallback",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.20
        drive_msg.drive.speed = 1.20
        drive_msg.drive.steering_angle = 0.20
        return drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert result.drive.speed == pytest.approx(1.90)
    assert node.last_adaptive_command_speed == pytest.approx(1.90)
    assert node.recovery_uplift_count == 1
    state = node.continuous_state_pub.messages[-1].data
    assert state[15] == pytest.approx(1.20)
    assert state[16] == pytest.approx(1.90)


def test_curve_fast_ablation_does_not_hold_a_valid_parent_at_1p2(
    monkeypatch,
):
    node = _bare_node()
    node.continuous_config = ContinuousSafetyConfig(
        curve_fast_experiment_enabled=True,
    )

    class LatchedCommitter(_RecordingCommitter):
        state = RECOVERY_LATCH_1P2

        def update(self, **kwargs):
            self.calls.append(dict(kwargs))
            return RecoveryCommitDecision(
                state=RECOVERY_LATCH_1P2,
                speed_mps=1.20,
                reason="release_pending",
            )

    node.recovery_committer = LatchedCommitter()
    node.recovery_committer.state = RECOVERY_LATCH_1P2

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(
            active=False,
            reason="not_requested",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.10
        self.last_adaptive_command_speed = 2.10
        drive_msg.drive.speed = 2.10
        drive_msg.drive.steering_angle = 0.10
        return drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert result.drive.speed == pytest.approx(2.10)
    assert node.last_adaptive_command_speed == pytest.approx(2.10)
    state = node.continuous_state_pub.messages[-1].data
    assert state[14] == RECOVERY_LATCH_1P2
    assert state[15] == pytest.approx(2.10)
    assert state[16] == pytest.approx(2.10)


def test_curve_fast_rate_separates_current_steering_from_held_speed(
    monkeypatch,
):
    node = _bare_node()
    node.continuous_config = ContinuousSafetyConfig(
        curve_fast_experiment_enabled=True,
        curve_fast_speed_schedule_divider=2,
    )
    node.curve_fast_control_count = 1
    node.last_adaptive_command_speed = 1.90
    node.apply_command_steering_limit = lambda drive_msg: drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        lambda *_args, **_kwargs: pytest.fail(
            "held-speed frame must skip the expensive speed supervisor"
        ),
    )
    drive = _drive()
    drive.drive.speed = 2.40
    drive.drive.steering_angle = 0.18

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        drive,
    )

    assert result.drive.speed == pytest.approx(1.90)
    assert result.drive.steering_angle == pytest.approx(0.18)
    assert node.curve_fast_speed_hold_count == 1
    assert node.curve_fast_control_count == 2


def test_latched_cluster_still_prepares_distinct_release_evidence(
    monkeypatch,
):
    node = _bare_node()
    node.recovery_committer.state = RECOVERY_LATCH_1P2
    prepared = _prepared_scan()
    events = []

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(
            active=False,
            reason="not_requested",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.02
        drive_msg.drive.speed = 2.0
        drive_msg.drive.steering_angle = 0.02
        return drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )
    node._prepare_latest_evidence = lambda *_args: (
        events.append("prepare") or prepared
    )
    node._refresh_prepared_age = lambda *_args: (
        events.append("refresh") or prepared
    )

    node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert events == ["prepare", "refresh"]
    update = node.recovery_committer.calls[-1]
    assert update["recovery_active"] is False
    assert update["certificate_positive"] is True
    assert update["scan_stamp_ns"] == prepared.source_stamp_ns


def test_confirmed_low_curvature_straight_can_certify_continuity(
    monkeypatch,
):
    node = _bare_node()
    node.continuous_config = ContinuousSafetyConfig(
        continuity_enabled=True,
    )
    node.GO_STARIGHT = 1
    node.last_in_straight = True
    node.latest_straight_gate = SimpleNamespace(count=3, required=3)
    node.last_adaptive_steering = 0.04
    prepared = _prepared_scan()

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        self._captured_recovery = SimpleNamespace(
            active=False,
            reason="not_requested",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        self.last_adaptive_steering = 0.048
        drive_msg.drive.speed = 2.0
        drive_msg.drive.steering_angle = 0.048
        return drive_msg

    certificate = SimpleNamespace(
        valid=True,
        minimum_clearance_m=1.0,
    )
    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )
    node._prepare_latest_evidence = lambda *_args: prepared
    node._refresh_prepared_age = lambda *_args: prepared
    monkeypatch.setattr(
        "spaceracing_2026.mapless_rh_continuous_node.certify_tail",
        lambda *_args, **_kwargs: certificate,
    )

    result = node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    assert result.drive.steering_angle == pytest.approx(0.04)
    assert node.continuity_active
    state = node.continuous_state_pub.messages[-1].data
    assert state[3] == 1.0
    assert state[4] == pytest.approx(0.048)
    assert state[5] == pytest.approx(0.04)
    assert state[6] == 1.0


@pytest.mark.parametrize(
    ("candidate_valid", "recovery_active"),
    (
        (False, False),
        (True, True),
    ),
)
def test_recovery_cluster_identity_comes_from_candidate_valid(
    monkeypatch,
    candidate_valid,
    recovery_active,
):
    node = _bare_node()

    def parent_schedule(self, _data, _raw_ranges, drive_msg):
        self._captured_adaptive_result = SimpleNamespace(
            candidate_valid=candidate_valid
        )
        self._captured_recovery = SimpleNamespace(
            active=recovery_active,
            reason="not_requested",
        )
        self.last_adaptive_stamp_ns = 2_000_000_000
        drive_msg.drive.speed = 1.20
        drive_msg.drive.steering_angle = 0.10
        return drive_msg

    monkeypatch.setattr(
        FreshScanBattleVehicleNode,
        "apply_adaptive_speed_schedule",
        parent_schedule,
    )

    node.apply_adaptive_speed_schedule(
        _control_scan(),
        np.asarray([1.0]),
        _drive(),
    )

    update = node.recovery_committer.calls[-1]
    assert update["recovery_active"] is (not candidate_valid)
    state = node.continuous_state_pub.messages[-1].data
    assert state[10] == (1.0 if recovery_active else 0.0)
    assert state[18] == (1.0 if candidate_valid else 0.0)


@pytest.mark.parametrize(
    "prepared",
    (
        None,
        _prepared_scan(),
    ),
)
def test_continuous_state_schema_has_twenty_finite_fields(prepared):
    node = _bare_node()
    commitment = RecoveryCommitDecision(
        state=RECOVERY_NORMAL,
        speed_mps=0.0,
        reason="release_pending",
    )

    node._publish_continuous_state(
        prepared=prepared,
        evidence_lead_ms=math.nan,
        base_steering=math.nan,
        candidate_steering=math.inf,
        continuity_applied=False,
        base_clearance=None,
        candidate_clearance=-math.inf,
        continuity_threshold=math.nan,
        recovery_active=False,
        recovery_reason="unknown_reason",
        recovery_certificate_positive=False,
        recovery_clearance=math.inf,
        commitment=commitment,
        parent_speed=math.nan,
        final_speed=math.inf,
        evidence_compute_s=math.nan,
        parent_candidate_valid=False,
    )

    state = node.continuous_state_pub.messages[-1].data
    assert len(state) == 20
    assert state[0] == STATE_SCHEMA_VERSION
    assert all(math.isfinite(float(value)) for value in state)
    assert state[19] == 1.0


def test_state_transitions_are_immediate_and_steady_state_is_rate_limited(
    monkeypatch,
):
    node = _bare_node()
    calls = []
    monkeypatch.setattr(
        node,
        "_publish_continuous_state",
        lambda *args: calls.append(args),
    )

    assert node._maybe_publish_continuous_state(
        1_000_000_000,
        ("normal",),
        "first",
    )
    assert not node._maybe_publish_continuous_state(
        1_000_000_000 + STATE_HEARTBEAT_PERIOD_NS - 1,
        ("normal",),
        "suppressed",
    )
    assert node._maybe_publish_continuous_state(
        1_000_000_001,
        ("latched",),
        "transition",
    )
    assert node._maybe_publish_continuous_state(
        1_000_000_001 + STATE_HEARTBEAT_PERIOD_NS,
        ("latched",),
        "heartbeat",
    )

    assert [call[0] for call in calls] == [
        "first",
        "transition",
        "heartbeat",
    ]
