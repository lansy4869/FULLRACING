"""Node-glue tests for the hardware-only stable v9 entry point."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.continuous_safety import (  # noqa: E402
    ContinuousSafetyConfig,
)
from spaceracing_2026.hardware_steering_stability import (  # noqa: E402
    HardwareSteeringDecision,
    HardwareSteeringStabilizer,
    MODE_REVERSAL_PENDING,
    MODE_REVERSAL_SETTLING,
    MODE_TRACKING,
)
from spaceracing_2026 import (  # noqa: E402
    mapless_rh_local_time_gain_hardware_node as hardware_node,
)
from spaceracing_2026 import (  # noqa: E402
    mapless_rh_local_time_gain_node as local_time_gain_node,
)


HardwareStableLocalTimeGainMaplessRhNode = (
    hardware_node.HardwareStableLocalTimeGainMaplessRhNode
)
STATE_SCHEMA_VERSION = hardware_node.STATE_SCHEMA_VERSION
LocalTimeGainMaplessRhNode = local_time_gain_node.LocalTimeGainMaplessRhNode


FORMAL_V9_SHA256 = (
    "28ede3c4665ad6d6122b3755c3f3b6e1"
    "f1c3409f1558bf77c8b8fa2437edc6d2"
)


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _decision(mode, speed_permitted):
    return HardwareSteeringDecision(
        steering_angle_rad=0.02,
        requested_steering_rad=-0.12,
        bounded_request_rad=-0.12,
        applied_target_rad=0.0,
        target_error_rad=0.02,
        speed_permitted=bool(speed_permitted),
        mode=mode,
        reason="tracking_request",
        input_valid=True,
        input_was_clamped=False,
        slew_limited=True,
        dt_s=0.01,
        evidence_id=1_234_567_890_000,
        evidence_is_new=True,
        requested_direction=-1,
        active_direction=1,
        pending_direction=-1,
        reversal_confirmation_count=1,
    )


def _state_node():
    node = HardwareStableLocalTimeGainMaplessRhNode.__new__(
        HardwareStableLocalTimeGainMaplessRhNode
    )
    node._route_frame_sequence = 23
    node._hardware_stabilizer = HardwareSteeringStabilizer()
    node.hardware_steering_state_pub = _Publisher()
    return node


def _drive(speed=1.2):
    return SimpleNamespace(drive=SimpleNamespace(speed=float(speed)))


class _InitHarness(HardwareStableLocalTimeGainMaplessRhNode):
    """Exercise hardware initialization without creating a ROS node."""

    def __init__(self, controller_limit, stabilizer_limit):
        self._test_controller_limit = float(controller_limit)
        self._test_overrides = {
            "hardware_steering_maximum_rad": float(stabilizer_limit),
        }
        self._test_parameters = {}
        super().__init__()

    def declare_parameter(self, name, default):
        value = self._test_overrides.get(name, default)
        self._test_parameters[name] = value
        return SimpleNamespace(value=value)

    def get_parameter(self, name):
        return SimpleNamespace(value=self._test_parameters[name])

    def create_publisher(self, *_args, **_kwargs):
        return _Publisher()


def _replace_ros_parent_initialization(self):
    self.command_steering_limit = self._test_controller_limit
    self.continuous_config = ContinuousSafetyConfig()


def test_hardware_state_schema_exposes_reversal_and_speed_gate_bits():
    node = _state_node()
    cases = (
        (MODE_REVERSAL_PENDING, False, (1.0, 0.0, 0.0)),
        (MODE_REVERSAL_SETTLING, False, (0.0, 1.0, 0.0)),
        (MODE_TRACKING, True, (0.0, 0.0, 1.0)),
    )

    for mode, speed_permitted, expected_bits in cases:
        node._publish_hardware_steering_state(
            _decision(mode, speed_permitted)
        )

    assert len(node.hardware_steering_state_pub.messages) == len(cases)
    for message, (_, _, expected_bits) in zip(
        node.hardware_steering_state_pub.messages,
        cases,
    ):
        assert len(message.data) == 32
        assert message.data[0] == STATE_SCHEMA_VERSION
        assert tuple(message.data[9:12]) == expected_bits


def test_speed_gate_zeros_command_scheduler_memory_and_pending_route():
    node = HardwareStableLocalTimeGainMaplessRhNode.__new__(
        HardwareStableLocalTimeGainMaplessRhNode
    )
    node._hardware_steering_decision = SimpleNamespace(
        speed_permitted=False
    )
    node.last_adaptive_command_speed = 1.2
    node._route_pending_state = {"speed": 1.2, "reason": "test"}
    node._hardware_speed_block_count = 4
    drive = _drive(1.2)

    returned = node._apply_hardware_speed_gate(drive)

    assert returned is drive
    assert drive.drive.speed == 0.0
    assert node.last_adaptive_command_speed == 0.0
    assert node._route_pending_state == {"speed": 0.0, "reason": "test"}
    assert node._hardware_speed_block_count == 5


def test_speed_gate_preserves_speed_when_current_decision_permits_motion():
    node = HardwareStableLocalTimeGainMaplessRhNode.__new__(
        HardwareStableLocalTimeGainMaplessRhNode
    )
    node._hardware_steering_decision = SimpleNamespace(
        speed_permitted=True
    )
    node.last_adaptive_command_speed = 1.2
    node._route_pending_state = {"speed": 1.2, "reason": "test"}
    node._hardware_speed_block_count = 4
    drive = _drive(1.2)

    returned = node._apply_hardware_speed_gate(drive)

    assert returned is drive
    assert drive.drive.speed == 1.2
    assert node.last_adaptive_command_speed == 1.2
    assert node._route_pending_state == {"speed": 1.2, "reason": "test"}
    assert node._hardware_speed_block_count == 4


def test_controller_and_stabilizer_steering_limits_must_be_identical(
    monkeypatch,
):
    monkeypatch.setattr(
        LocalTimeGainMaplessRhNode,
        "__init__",
        _replace_ros_parent_initialization,
    )

    node = _InitHarness(0.22, 0.22)
    assert node.command_steering_limit == pytest.approx(0.22)
    assert node._hardware_stabilizer.config.max_steering_rad == pytest.approx(
        0.22
    )

    with pytest.raises(
        ValueError,
        match="controller and hardware steering limits must be identical",
    ):
        _InitHarness(0.21, 0.22)


def test_hardware_console_entry_point_is_registered():
    setup_source = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert (
        "mapless_rh_local_time_gain_hardware = "
        "spaceracing_2026.mapless_rh_local_time_gain_hardware_node:main"
    ) in setup_source


def test_formal_v9_source_identity_remains_frozen():
    source = (
        PACKAGE_ROOT
        / "spaceracing_2026"
        / "mapless_rh_local_time_gain_node.py"
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == FORMAL_V9_SHA256
