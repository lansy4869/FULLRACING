import math
from pathlib import Path

from vda_rhp_benchmark.zero_command_node import (
    AckermannDriveStamped,
    DEFAULT_OUTPUT_TOPIC,
    PUBLISH_FREQUENCY_HZ,
    ZeroCommandIO,
    make_zero_command,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FakeNode:
    def __init__(self):
        self.publishers = []
        self.timers = []
        self.subscriptions = []

    def create_publisher(self, message_type, topic, depth):
        publisher = FakePublisher()
        self.publishers.append((message_type, topic, depth, publisher))
        return publisher

    def create_timer(self, period_s, callback):
        timer = (period_s, callback)
        self.timers.append(timer)
        return timer

    def create_subscription(self, *args, **kwargs):
        self.subscriptions.append((args, kwargs))
        raise AssertionError("zero command must define no subscriptions")

    def get_clock(self):
        class FakeClock:
            @staticmethod
            def now():
                class FakeTime:
                    nanoseconds = 1_234_567_890

                return FakeTime()

        return FakeClock()


def test_zero_command_factory_returns_finite_zero_ackermann_command():
    message = make_zero_command()
    assert isinstance(message, AckermannDriveStamped)
    assert math.isfinite(message.drive.speed)
    assert math.isfinite(message.drive.steering_angle)
    assert message.drive.speed == 0.0
    assert message.drive.steering_angle == 0.0


def test_zero_command_io_defaults_to_private_topic_at_twenty_hz():
    assert DEFAULT_OUTPUT_TOPIC == "/drive_vda_shadow"
    assert PUBLISH_FREQUENCY_HZ == 20.0
    node = FakeNode()
    io = ZeroCommandIO(node)
    assert node.publishers[0][:3] == (
        AckermannDriveStamped,
        "/drive_vda_shadow",
        10,
    )
    assert node.timers[0][0] == 0.05
    node.timers[0][1]()
    message = node.publishers[0][3].messages[0]
    assert message.drive.speed == 0.0
    assert message.header.stamp.sec == 1
    assert message.header.stamp.nanosec == 234_567_890
    assert io.publisher is node.publishers[0][3]


def test_zero_command_io_accepts_output_override_and_never_subscribes_to_inputs():
    node = FakeNode()
    ZeroCommandIO(node, output_topic="/private_shadow")
    assert node.publishers[0][1] == "/private_shadow"
    assert node.subscriptions == []


def test_package_registers_three_console_scripts_and_installs_config():
    setup_text = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    for entrypoint in (
        "vda_rhp_run_case = vda_rhp_benchmark.case_runner:main",
        "vda_rhp_run_campaign = vda_rhp_benchmark.campaign_runner:main",
        "vda_rhp_zero_command = vda_rhp_benchmark.zero_command_node:main",
    ):
        assert entrypoint in setup_text
    assert 'Path("config/bag_topics.yaml")' in setup_text
    assert 'Path("config/gates.yaml")' in setup_text
    assert (PACKAGE_ROOT / "config/cases/spielberg_shadow.yaml").is_file()


def test_package_declares_required_runtime_and_test_dependencies():
    package_xml = (PACKAGE_ROOT / "package.xml").read_text(encoding="utf-8")
    for dependency in (
        "rclpy",
        "vda_rhp_core",
        "vda_rhp_msgs",
        "ackermann_msgs",
        "nav_msgs",
        "sensor_msgs",
        "rosidl_runtime_py",
        "python3-numpy",
        "python3-scipy",
    ):
        assert "<exec_depend>{}</exec_depend>".format(dependency) in package_xml
    assert "rosbag2_py" not in package_xml
    assert "<buildtool_depend>ament_python</buildtool_depend>" in package_xml
    assert "<test_depend>python3-pytest</test_depend>" in package_xml
    assert "<test_depend>python3-yaml</test_depend>" in package_xml
