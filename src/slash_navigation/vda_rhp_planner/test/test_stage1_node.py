import inspect
import math
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
import setuptools
import yaml

from vda_rhp_core.models import Point2D
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment
from vda_rhp_planner.stage1_node import (
    COMMAND_TOPIC,
    FORBIDDEN_CONTROLLER_INPUT_TOPICS,
    ODOM_TOPIC,
    OUTPUT_TOPICS,
    PATH_TOPIC,
    SCAN_QOS_DEPTH,
    SCAN_QOS_RELIABILITY,
    SCAN_TOPIC,
    SUBSCRIPTION_TOPICS,
    EXPECTED_SCAN_FRAME_ID,
    CommandSupervisor,
    OdomSpeedSample,
    SourceStamp,
    Stage1Settings,
    Stage1Node,
    local_map_to_path_message,
    odometry_message_to_sample,
    scan_message_to_frame,
    require_wall_time_parameter,
    validate_output_topic,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STAGE1_CONFIG = PACKAGE_ROOT / "config" / "stage1.yaml"


def _stamp(seconds=7, nanoseconds=42):
    return SimpleNamespace(sec=seconds, nanosec=nanoseconds)


def _header(seconds=7, nanoseconds=42, frame_id="laser"):
    return SimpleNamespace(
        stamp=_stamp(seconds, nanoseconds),
        frame_id=frame_id,
    )


def _local_map(source_time_s=7.0):
    segments = []
    for index in range(9):
        x_m = 0.25 * index
        centre = Point2D(x_m, 0.05 * x_m)
        segments.append(
            LocalMapSegment(
                s_m=0.25 * index,
                center=centre,
                left_boundary=Point2D(x_m, centre.y + 0.9),
                right_boundary=Point2D(x_m, centre.y - 0.9),
                left_width_m=0.9,
                right_width_m=0.9,
            )
        )
    return CurrentScanLocalMap(
        tuple(segments),
        left_directly_observed=True,
        right_directly_observed=True,
        stamp_s=source_time_s,
        frame_id="base_link",
    )


def _load_setup_arguments(monkeypatch):
    captured = {}

    def capture_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(setuptools, "setup", capture_setup)
    monkeypatch.chdir(PACKAGE_ROOT)
    runpy.run_path(str(PACKAGE_ROOT / "setup.py"), run_name="__main__")
    return captured


def test_stage1_graph_contract_has_only_scan_and_odom_inputs():
    assert SUBSCRIPTION_TOPICS == (SCAN_TOPIC, ODOM_TOPIC)
    assert SUBSCRIPTION_TOPICS == ("/scan", "/odom")
    assert set(SUBSCRIPTION_TOPICS).isdisjoint(
        FORBIDDEN_CONTROLLER_INPUT_TOPICS
    )
    assert OUTPUT_TOPICS == (COMMAND_TOPIC, PATH_TOPIC)
    assert COMMAND_TOPIC == "/drive_vda_shadow"
    assert PATH_TOPIC == "/vda_rhp/stage1_local_path"
    assert SCAN_QOS_RELIABILITY == "BEST_EFFORT"
    assert SCAN_QOS_DEPTH == 1


@pytest.mark.parametrize("topic", ["/drive", "/drive_sim", "drive"])
def test_stage1_rejects_non_shadow_command_output(topic):
    with pytest.raises(ValueError, match="shadow"):
        validate_output_topic(topic)


def test_stage1_defaults_match_low_speed_acceptance_contract():
    settings = Stage1Settings()

    assert settings.target_speed_mps == pytest.approx(0.9)
    assert settings.lookahead_m == pytest.approx(1.2)
    assert settings.minimum_horizon_m == pytest.approx(0.75)
    assert settings.minimum_lookahead_m == pytest.approx(0.55)
    assert settings.horizon_reserve_m == pytest.approx(0.10)
    assert settings.wheelbase_m == pytest.approx(0.25)
    assert settings.maximum_steering_rad == pytest.approx(0.42)
    assert settings.maximum_steering_rate_radps == pytest.approx(1.40)
    assert settings.expected_scan_frame_id == EXPECTED_SCAN_FRAME_ID == "laser"
    assert settings.scan_stale_timeout_s == pytest.approx(0.20)
    assert settings.odom_stale_timeout_s == pytest.approx(0.20)

    tracker = settings.pure_pursuit_config()
    assert tracker.target_speed_mps == pytest.approx(0.9)
    assert tracker.lookahead_m == pytest.approx(1.2)
    assert tracker.minimum_horizon_m == pytest.approx(0.75)
    assert tracker.minimum_lookahead_m == pytest.approx(0.55)
    assert tracker.horizon_reserve_m == pytest.approx(0.10)
    assert tracker.wheelbase_m == pytest.approx(0.25)
    assert tracker.maximum_steering_rad == pytest.approx(0.42)


def test_scan_conversion_uses_message_ranges_and_real_angular_metadata():
    message = SimpleNamespace(
        header=_header(),
        ranges=[1.0, math.nan, math.inf, 2.5],
        angle_min=-1.25,
        angle_increment=0.0061,
        range_min=0.05,
        range_max=30.0,
    )

    frame, source_stamp = scan_message_to_frame(message)

    assert frame.ranges == (1.0, math.nan, math.inf, 2.5)
    assert frame.angle_min_rad == pytest.approx(-1.25)
    assert frame.angle_increment_rad == pytest.approx(0.0061)
    assert frame.range_min_m == pytest.approx(0.05)
    assert frame.range_max_m == pytest.approx(30.0)
    assert frame.stamp_s == pytest.approx(7.000000042)
    assert frame.frame_id == "laser"
    assert source_stamp == SourceStamp(7, 42)


@pytest.mark.parametrize("frame_id", ["", "base_link", "lidar"])
def test_scan_conversion_rejects_every_unbound_sensor_frame(frame_id):
    message = SimpleNamespace(
        header=_header(frame_id=frame_id),
        ranges=[1.0, 1.1],
        angle_min=-0.1,
        angle_increment=0.1,
        range_min=0.05,
        range_max=30.0,
    )

    with pytest.raises(ValueError, match="frame_id must be laser"):
        scan_message_to_frame(message)

    with pytest.raises(ValueError, match="remain laser"):
        scan_message_to_frame(message, expected_frame_id="lidar")


def test_odometry_conversion_reads_only_stamp_and_forward_speed():
    message_without_pose = SimpleNamespace(
        header=_header(seconds=9, nanoseconds=5, frame_id="odom"),
        twist=SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=0.73),
            )
        ),
    )

    sample = odometry_message_to_sample(message_without_pose)

    assert sample == OdomSpeedSample(SourceStamp(9, 5), 0.73)
    assert not hasattr(sample, "pose")
    assert not hasattr(sample, "x_m")


def test_local_path_is_output_only_and_copies_scan_stamp_and_base_frame():
    source_stamp = SourceStamp(11, 123)
    local_map = _local_map(source_time_s=11.000000123)

    path = local_map_to_path_message(local_map, source_stamp)

    assert path.header.frame_id == "base_link"
    assert path.header.stamp.sec == 11
    assert path.header.stamp.nanosec == 123
    assert len(path.poses) == len(local_map.segments)
    assert path.poses[3].pose.position.x == pytest.approx(
        local_map.segments[3].center.x
    )
    assert path.poses[3].pose.position.y == pytest.approx(
        local_map.segments[3].center.y
    )


def test_supervisor_does_not_publish_before_first_scan_or_move_without_odom():
    supervisor = CommandSupervisor(Stage1Settings())
    assert supervisor.step(now_s=7.0) is None

    stamp = SourceStamp(7, 0)
    supervisor.accept_scan(0.9, 0.1, stamp, received_at_s=7.0)
    stopped = supervisor.step(now_s=7.0)

    assert stopped.speed_mps == 0.0
    assert stopped.steering_rad == 0.0
    assert stopped.mode == "STOPPED"
    assert stopped.source_stamp == stamp


def test_fresh_scan_and_odom_authorize_bounded_tracking_command():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    stamp = SourceStamp(7, 0)
    supervisor.observe_odom(
        OdomSpeedSample(stamp, 0.4), received_at_s=7.0
    )
    supervisor.accept_scan(0.9, 0.18, stamp, received_at_s=7.0)

    first = supervisor.step(now_s=7.0)
    held = supervisor.step(now_s=7.05)
    next_stamp = SourceStamp(7, 100_000_000)
    supervisor.accept_scan(0.9, 0.18, next_stamp, received_at_s=7.10)
    output = supervisor.step(now_s=7.10)

    assert first.steering_rad == 0.0
    assert first.steering_rate_radps == 0.0
    assert held is None
    assert output.speed_mps == pytest.approx(0.9)
    assert output.steering_rad == pytest.approx(0.14)
    assert output.steering_rate_radps == pytest.approx(1.40)
    assert output.mode == "TRACKING"
    assert output.source_stamp == next_stamp


def test_tracking_preview_is_pure_and_commit_publishes_exact_preview():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    stamp = SourceStamp(7, 0)
    supervisor.observe_odom(OdomSpeedSample(stamp, 0.9), 7.0)
    supervisor.accept_scan(0.9, 0.0, stamp, 7.0)
    assert supervisor.step(7.0).steering_rad == 0.0

    next_stamp = SourceStamp(7, 100_000_000)
    preview = supervisor.preview_tracking_command(
        0.9, 0.20, next_stamp, 7.10, 7.10
    )
    assert preview.steering_rad == pytest.approx(0.14)
    assert preview.steering_rate_radps == pytest.approx(1.40)

    # Merely computing a preview neither authorizes its stamp nor changes the
    # actual command; a fresh watchdog emits no redundant tracking command.
    held = supervisor.step(7.05)
    assert held is None
    committed = supervisor.commit_tracking_preview(preview, 7.10, 7.11)
    assert committed.speed_mps == preview.speed_mps
    assert committed.steering_rad == preview.steering_rad
    assert committed.source_stamp == preview.source_stamp
    assert supervisor.step(7.12) is None


def test_watchdog_phase_does_not_erase_next_scan_steering_budget():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    stamp = SourceStamp(7, 0)
    supervisor.observe_odom(OdomSpeedSample(stamp, 0.9), 7.0)
    supervisor.accept_scan(0.9, 0.0, stamp, 7.0)
    assert supervisor.step(7.0).steering_rad == 0.0

    # A watchdog callback immediately before the next scan repeats the exact
    # command, but must not reset the clock for actual steering changes.
    assert supervisor.step(7.099) is None
    preview = supervisor.preview_tracking_command(
        0.9,
        0.42,
        SourceStamp(7, 100_000_000),
        7.10,
        7.10,
    )
    assert preview.steering_rad == pytest.approx(0.14)
    assert preview.steering_rate_radps == pytest.approx(1.40)


def test_stale_scan_or_odom_produces_bounded_braking_then_finite_zero():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    stamp = SourceStamp(7, 0)
    supervisor.observe_odom(
        OdomSpeedSample(stamp, 0.9), received_at_s=7.0
    )
    supervisor.accept_scan(0.9, 0.2, stamp, received_at_s=7.0)

    outputs = [supervisor.step(now_s=7.0)]
    assert supervisor.step(now_s=7.19) is None
    for now_s in (7.21, 7.26, 7.31, 7.36, 7.41):
        outputs.append(supervisor.step(now_s=now_s))

    assert outputs[1].mode == "BRAKING"
    assert outputs[-1].mode == "STOPPED"
    assert outputs[-1].speed_mps == 0.0
    assert all(math.isfinite(output.speed_mps) for output in outputs)
    assert all(0.0 <= output.speed_mps <= 0.9 for output in outputs)
    assert all(abs(output.steering_rad) <= 0.42 for output in outputs)

    for previous, current in zip(outputs[1:], outputs[2:]):
        if current.mode != "TRACKING":
            elapsed_s = current.emitted_at_s - previous.emitted_at_s
            speed_drop_mps = previous.speed_mps - current.speed_mps
            maximum_drop_mps = (
                settings.brake_deceleration_mps2 * elapsed_s
            )
            assert speed_drop_mps <= maximum_drop_mps + 1.0e-12


def test_invalid_scan_immediately_revokes_tracking_and_uses_its_stamp():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    old_stamp = SourceStamp(7, 0)
    invalid_stamp = SourceStamp(7, 10_000_000)
    supervisor.observe_odom(
        OdomSpeedSample(old_stamp, 0.9), received_at_s=7.0
    )
    supervisor.accept_scan(0.9, -0.2, old_stamp, received_at_s=7.0)
    supervisor.step(now_s=7.0)
    supervisor.accept_scan(0.9, -0.2, old_stamp, received_at_s=7.0)
    tracking = supervisor.step(now_s=7.10)

    supervisor.reject_scan(invalid_stamp, received_at_s=7.11)
    braking = supervisor.step(now_s=7.11)
    braking_next = supervisor.step(now_s=7.16)

    assert tracking.mode == "TRACKING"
    assert braking.mode == "BRAKING"
    assert braking.source_stamp == invalid_stamp
    assert tracking.steering_rad == pytest.approx(-0.14)
    assert braking.steering_rad == tracking.steering_rad
    assert braking.steering_rate_radps == 0.0
    assert braking.speed_mps == tracking.speed_mps
    assert 0.0 < braking_next.speed_mps < braking.speed_mps
    assert braking_next.steering_rad == braking.steering_rad


def test_every_mode_uses_real_emission_dt_for_steering_slew_limit():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    stamp = SourceStamp(7, 0)
    supervisor.observe_odom(OdomSpeedSample(stamp, 0.9), 7.0)
    supervisor.accept_scan(0.9, 0.42, stamp, 7.0)

    first = supervisor.step(7.0)
    supervisor.accept_scan(0.9, 0.42, stamp, 7.0)
    tracking = supervisor.step(7.05)
    supervisor.reject_scan(SourceStamp(7, 60_000_000), 7.06)
    braking = supervisor.step(7.06)
    stopped = supervisor.step(7.30)

    assert first.steering_rad == 0.0
    assert tracking.steering_rad == pytest.approx(0.07)
    assert braking.steering_rad == tracking.steering_rad
    assert braking.steering_rate_radps == 0.0
    assert braking.mode == "BRAKING"
    assert stopped.mode == "STOPPED"
    assert stopped.steering_rad == tracking.steering_rad
    assert stopped.steering_rate_radps == 0.0
    assert all(
        output.steering_rate_radps
        <= settings.maximum_steering_rate_radps + 1.0e-12
        for output in (first, tracking, braking, stopped)
    )


def test_stopped_watchdog_preserves_certified_presteer_for_next_scan():
    settings = Stage1Settings()
    supervisor = CommandSupervisor(settings)
    first_stamp = SourceStamp(7, 0)
    supervisor.observe_odom(OdomSpeedSample(first_stamp, 0.0), 7.0)
    supervisor.accept_scan(0.0, -0.20, first_stamp, 7.0)
    assert supervisor.step(7.0).steering_rad == 0.0

    second_stamp = SourceStamp(7, 100_000_000)
    supervisor.observe_odom(OdomSpeedSample(second_stamp, 0.0), 7.10)
    supervisor.accept_scan(0.0, -0.20, second_stamp, 7.10)
    presteer = supervisor.step(7.10)
    assert presteer.steering_rad == pytest.approx(-0.14)

    supervisor.reject_scan(SourceStamp(7, 220_000_000), 7.22)
    stopped = supervisor.step(7.22)
    assert stopped.mode == "STOPPED"
    assert stopped.steering_rad == presteer.steering_rad

    third_stamp = SourceStamp(7, 300_000_000)
    supervisor.observe_odom(OdomSpeedSample(third_stamp, 0.0), 7.30)
    preview = supervisor.preview_tracking_command(
        0.15, -0.20, third_stamp, 7.30, 7.30
    )
    assert preview.speed_mps == pytest.approx(0.15)
    assert preview.steering_rad == pytest.approx(-0.20)


def test_nodes_reject_sim_time_before_building_their_graph():
    false_node = SimpleNamespace(
        get_parameter=lambda name: SimpleNamespace(value=False)
    )
    true_node = SimpleNamespace(
        get_parameter=lambda name: SimpleNamespace(value=True)
    )
    assert require_wall_time_parameter(false_node) is False
    with pytest.raises(ValueError, match="remain false"):
        require_wall_time_parameter(true_node)
    constructor = inspect.getsource(Stage1Node.__init__)
    assert "require_wall_time_parameter(self)" in constructor

    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    try:
        with pytest.raises(ValueError, match="remain false"):
            Stage1Node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def test_stage1_authorizes_with_callback_completion_time():
    callback = inspect.getsource(Stage1Node._scan_callback)
    assert "self._publish_supervised_command(self._now_s())" in callback


def test_stage1_entrypoint_and_yaml_are_installed(monkeypatch):
    setup_arguments = _load_setup_arguments(monkeypatch)

    assert setup_arguments["entry_points"]["console_scripts"] == [
        "vda_rhp_stage1 = vda_rhp_planner.stage1_node:main",
        "vda_rhp_stage2 = vda_rhp_planner.stage2_node:main",
        "vda_rhp_controller = vda_rhp_planner.rhp_node:main",
    ]
    installed_files = {
        Path(filename).as_posix()
        for _, filenames in setup_arguments["data_files"]
        for filename in filenames
    }
    assert "config/stage1.yaml" in installed_files
    assert "config/rhp_fixed.yaml" in installed_files
    assert "config/rhp_adaptive.yaml" in installed_files

    with STAGE1_CONFIG.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)["vda_rhp_stage1"]["ros__parameters"]
    assert config["output_topic"] == "/drive_vda_shadow"
    assert config["target_speed_mps"] == pytest.approx(0.9)
    assert config["lookahead_m"] == pytest.approx(1.2)
    assert config["minimum_horizon_m"] == pytest.approx(0.75)
    assert config["minimum_lookahead_m"] == pytest.approx(0.55)
    assert config["horizon_reserve_m"] == pytest.approx(0.10)
    assert config["wheelbase_m"] == pytest.approx(0.25)
    assert config["maximum_steering_rad"] == pytest.approx(0.42)
    assert config["maximum_steering_rate_radps"] == pytest.approx(1.40)
    assert config["expected_scan_frame_id"] == "laser"
    assert config["use_sim_time"] is False
