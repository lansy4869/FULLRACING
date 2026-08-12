"""ROS boundary and packaging tests for global Pure Pursuit."""

import inspect
import math
from pathlib import Path
import sys

from nav_msgs.msg import Odometry


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.global_pure_pursuit_node import (  # noqa: E402
    DEFAULT_DRIVE_TOPIC,
    DEFAULT_ODOM_TOPIC,
    GlobalPurePursuitNode,
    NODE_NAME,
    _yaw_from_odometry,
)


def odometry():
    message = Odometry()
    message.header.stamp.sec = 12
    message.header.stamp.nanosec = 34
    message.child_frame_id = "base_link"
    return message


def test_node_and_private_topic_identity_are_explicit():
    assert NODE_NAME == "global_centerline_pure_pursuit"
    assert DEFAULT_ODOM_TOPIC == "/odom"
    assert DEFAULT_DRIVE_TOPIC == "/drive_vda_shadow"


def test_quaternion_yaw_and_valid_command_translation():
    message = odometry()
    message.pose.pose.orientation.z = math.sin(0.25)
    message.pose.pose.orientation.w = math.cos(0.25)

    assert _yaw_from_odometry(message) == 0.5
    command = GlobalPurePursuitNode._message(message, 0.2, 2.5)
    assert command.header.stamp == message.header.stamp
    assert command.header.frame_id == "base_link"
    assert command.drive.steering_angle == 0.2
    assert command.drive.speed == 2.5


def test_nonfinite_or_reverse_boundary_output_becomes_finite_zero():
    message = odometry()
    for steering, speed in ((math.nan, 2.0), (0.1, math.inf), (0.1, -1.0)):
        command = GlobalPurePursuitNode._message(message, steering, speed)
        assert command.drive.steering_angle == 0.0
        assert command.drive.speed == 0.0


def test_callback_has_catch_all_fail_closed_boundary_before_publish():
    source = inspect.getsource(GlobalPurePursuitNode._odom_callback)
    assert "evaluate_global_pure_pursuit" in source
    assert "except Exception" in source
    assert "self._message(odometry, 0.0, 0.0)" in source
    assert source.index("except Exception") < source.index("self._publisher.publish")


def test_package_installs_global_pure_pursuit_entrypoint():
    setup_text = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert (
        "global_centerline_pure_pursuit = "
        "spaceracing_2026.global_pure_pursuit_node:main"
    ) in setup_text
