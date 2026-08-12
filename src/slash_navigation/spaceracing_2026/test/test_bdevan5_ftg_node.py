"""ROS glue and packaging tests for the independent FTG adapter."""

import hashlib
import inspect
from pathlib import Path
import sys

from sensor_msgs.msg import LaserScan


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.bdevan5_ftg_core import (  # noqa: E402
    Bdevan5FtgResult,
)
from spaceracing_2026.bdevan5_ftg_node import (  # noqa: E402
    Bdevan5FtgFunctionalNode,
    DEFAULT_DRIVE_TOPIC,
    DEFAULT_SCAN_TOPIC,
    METHOD_ID,
    NODE_NAME,
)


def _scan():
    message = LaserScan()
    message.header.frame_id = "laser"
    message.header.stamp.sec = 12
    message.header.stamp.nanosec = 34
    return message


def _result(valid=True, steering=0.2, speed=5.0):
    return Bdevan5FtgResult(
        valid=valid,
        reason=(
            "selected_rightmost_qualifying_gap" if valid else "test_failure"
        ),
        steering_angle_rad=steering,
        speed_mps=speed,
    )


def test_method_node_and_private_topic_identity_are_explicit():
    assert METHOD_ID == "bdevan5_ftg_functional"
    assert NODE_NAME == "bdevan5_ftg_functional"
    assert DEFAULT_SCAN_TOPIC == "/scan"
    assert DEFAULT_DRIVE_TOPIC == "/drive_vda_shadow"


def test_valid_pure_result_is_translated_without_speed_or_steering_rewrite():
    scan = _scan()
    message = Bdevan5FtgFunctionalNode._zero_or_result_message(
        scan, _result()
    )

    assert message.header.frame_id == "laser"
    assert message.header.stamp == scan.header.stamp
    assert message.drive.steering_angle == 0.2
    assert message.drive.speed == 5.0


def test_invalid_or_nonfinite_result_is_translated_to_finite_zero():
    scan = _scan()

    invalid = Bdevan5FtgFunctionalNode._zero_or_result_message(
        scan, _result(valid=False, steering=0.2, speed=5.0)
    )
    nonfinite = Bdevan5FtgFunctionalNode._zero_or_result_message(
        scan, _result(steering=float("nan"), speed=5.0)
    )
    reverse = Bdevan5FtgFunctionalNode._zero_or_result_message(
        scan, _result(steering=0.1, speed=-1.0)
    )

    for message in (invalid, nonfinite, reverse):
        assert message.drive.steering_angle == 0.0
        assert message.drive.speed == 0.0


def test_callback_has_a_catch_all_fail_closed_boundary_before_publish():
    source = inspect.getsource(Bdevan5FtgFunctionalNode._scan_callback)

    assert "evaluate_bdevan5_ftg" in source
    assert "except Exception" in source
    assert "message.drive.steering_angle = 0.0" in source
    assert "message.drive.speed = 0.0" in source
    assert source.index("except Exception") < source.index(
        "self._drive_publisher.publish(message)"
    )


def test_package_installs_entrypoint_and_byte_exact_upstream_license():
    setup_text = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    license_path = (
        PACKAGE_ROOT
        / "third_party/BDEvan5_f1tenth_benchmarks_LICENSE.md"
    )

    assert (
        "bdevan5_ftg_functional = spaceracing_2026.bdevan5_ftg_node:main"
        in setup_text
    )
    assert "BDEvan5_f1tenth_benchmarks_LICENSE.md" in setup_text
    assert hashlib.sha256(license_path.read_bytes()).hexdigest() == (
        "094bedda295c0702807d1027a00e1134f4cb71d523dc49f6d4b3caf589053068"
    )
