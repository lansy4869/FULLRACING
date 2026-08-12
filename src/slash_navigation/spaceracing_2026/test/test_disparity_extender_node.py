"""ROS boundary and packaging tests for Disparity Extender."""

import inspect
import math
from pathlib import Path
import sys

from sensor_msgs.msg import LaserScan


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.disparity_extender_node import (  # noqa: E402
    DEFAULT_DRIVE_TOPIC,
    DEFAULT_SCAN_TOPIC,
    DisparityExtenderNode,
    NODE_NAME,
)


def scan():
    message = LaserScan()
    message.header.stamp.sec = 12
    message.header.stamp.nanosec = 34
    message.header.frame_id = "laser"
    return message


def test_node_and_private_topic_identity_are_explicit():
    assert NODE_NAME == "disparity_extender_functional"
    assert DEFAULT_SCAN_TOPIC == "/scan"
    assert DEFAULT_DRIVE_TOPIC == "/drive_vda_shadow"


def test_valid_command_translation_and_nonfinite_fail_closed():
    message = scan()
    command = DisparityExtenderNode._message(message, 0.2, 2.5)
    assert command.header.stamp == message.header.stamp
    assert command.header.frame_id == "laser"
    assert command.drive.steering_angle == 0.2
    assert command.drive.speed == 2.5

    for steering, speed in ((math.nan, 2.0), (0.1, math.inf), (0.1, -1.0)):
        command = DisparityExtenderNode._message(message, steering, speed)
        assert command.drive.steering_angle == 0.0
        assert command.drive.speed == 0.0


def test_callback_has_catch_all_fail_closed_boundary_before_publish():
    source = inspect.getsource(DisparityExtenderNode._scan_callback)
    assert "evaluate_disparity_extender" in source
    assert "except Exception" in source
    assert "self._message(scan, 0.0, 0.0)" in source
    assert source.index("except Exception") < source.index("self._publisher.publish")


def test_package_installs_disparity_extender_entrypoint():
    setup_text = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert (
        "disparity_extender_functional = "
        "spaceracing_2026.disparity_extender_node:main"
    ) in setup_text
