import hashlib
import inspect
import math
import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
import setuptools
import yaml

from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample
from vda_rhp_core.reference_pipeline import (
    CurrentScanReferencePipeline,
    ReferencePipelineConfig,
    ReferencePipelineDiagnostics,
    ReferencePipelineError,
    ReferencePipelineResult,
)
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment
from vda_rhp_planner.stage2_node import (
    COMMAND_TOPIC,
    EXPECTED_VEHICLE_CONTRACT_SHA256,
    FORBIDDEN_COMMAND_TOPICS,
    FORBIDDEN_CONTROLLER_INPUT_TOPICS,
    ODOM_TOPIC,
    OUTPUT_TOPICS,
    PATH_TOPIC,
    SCAN_QOS_DEPTH,
    SCAN_QOS_RELIABILITY,
    SCAN_TOPIC,
    SUBSCRIPTION_TOPICS,
    OdomSpeedSample,
    SourceStamp,
    Stage2Node,
    Stage2Settings,
    build_stage2_plan,
    load_hash_bound_vehicle_contract,
    odometry_message_to_sample,
    require_fresh_odom_forward_speed,
    resolve_vehicle_contract_path,
    scan_message_to_frame,
    trajectory_to_path_message,
    validate_output_topic,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STAGE2_CONFIG = PACKAGE_ROOT / "config" / "stage2.yaml"
VEHICLE_CONFIG = PACKAGE_ROOT / "config" / "vehicle.yaml"


def _stamp(seconds=7, nanoseconds=42):
    return SimpleNamespace(sec=seconds, nanosec=nanoseconds)


def _header(seconds=7, nanoseconds=42, frame_id="laser"):
    return SimpleNamespace(
        stamp=_stamp(seconds, nanoseconds),
        frame_id=frame_id,
    )


def _contract():
    return load_hash_bound_vehicle_contract(str(VEHICLE_CONFIG))


def _local_map(direct=True, count=9, width_m=0.9):
    segments = []
    for index in range(count):
        x_m = 0.25 * index
        center = Point2D(x_m, 0.02 * x_m)
        segments.append(
            LocalMapSegment(
                s_m=0.25 * index,
                center=center,
                left_boundary=Point2D(x_m, center.y + width_m),
                right_boundary=Point2D(x_m, center.y - width_m),
                left_width_m=width_m,
                right_width_m=width_m,
            )
        )
    return CurrentScanLocalMap(
        tuple(segments),
        left_directly_observed=direct,
        right_directly_observed=True,
        stamp_s=7.000000042,
        frame_id="base_link",
    )


def _trajectory(count=9, clearance_m=0.755, stamp=None):
    source_stamp = stamp or SourceStamp(7, 42)
    return Trajectory(
        samples=tuple(
            TrajectorySample(
                s_m=0.25 * index,
                x_m=0.25 * index,
                y_m=0.0,
                yaw_rad=0.0,
                curvature_inv_m=0.0,
                speed_mps=1.0,
            )
            for index in range(count)
        ),
        minimum_clearance_m=clearance_m,
        cost=0.0,
        reference_stamp_s=source_stamp.seconds,
        frame_id="base_link",
    )


def _pipeline_result(trajectory=None):
    candidate = trajectory or _trajectory()
    return ReferencePipelineResult(
        candidate,
        ReferencePipelineDiagnostics(
            section="turning",
            point_count=len(candidate.samples),
            reference_source="MINIMUM_CURVATURE_QP",
            optimizer_status="solved",
            optimizer_iterations=1,
            optimizer_workspace_reused=False,
            required_minimum_clearance_m=0.43,
            measured_minimum_clearance_m=candidate.minimum_clearance_m,
        ),
    )


class _PipelineStub:
    def __init__(self, result):
        self.result = result
        self.initial_speed_mps = None

    def build(self, local_map, initial_speed_mps):
        self.initial_speed_mps = initial_speed_mps
        return self.result


def _load_setup_arguments(monkeypatch):
    captured = {}

    def capture_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(setuptools, "setup", capture_setup)
    monkeypatch.chdir(PACKAGE_ROOT)
    runpy.run_path(str(PACKAGE_ROOT / "setup.py"), run_name="__main__")
    return captured


def test_stage2_graph_contract_is_scan_speed_odom_in_and_shadow_outputs_only():
    assert SUBSCRIPTION_TOPICS == (SCAN_TOPIC, ODOM_TOPIC) == (
        "/scan",
        "/odom",
    )
    assert OUTPUT_TOPICS == (COMMAND_TOPIC, PATH_TOPIC)
    assert COMMAND_TOPIC == "/drive_vda_shadow"
    assert PATH_TOPIC == "/vda_rhp/stage2_reference"
    assert set(SUBSCRIPTION_TOPICS).isdisjoint(OUTPUT_TOPICS)
    assert set(SUBSCRIPTION_TOPICS).isdisjoint(
        FORBIDDEN_CONTROLLER_INPUT_TOPICS
    )
    assert set(OUTPUT_TOPICS).isdisjoint(FORBIDDEN_COMMAND_TOPICS)
    assert SCAN_QOS_RELIABILITY == "BEST_EFFORT"
    assert SCAN_QOS_DEPTH == 1


@pytest.mark.parametrize("topic", ["/drive", "/drive_sim", "drive"])
def test_stage2_rejects_every_non_shadow_command_output(topic):
    with pytest.raises(ValueError, match="shadow"):
        validate_output_topic(topic)


def test_stage2_defaults_bind_all_vehicle_values_to_hashed_contract():
    settings = Stage2Settings()
    contract = _contract()
    controller = settings.controller_settings(contract)

    assert settings.maximum_speed_mps == pytest.approx(1.0)
    assert settings.optimizer_safety_margin_m == pytest.approx(0.05)
    assert controller.target_speed_mps == pytest.approx(1.0)
    assert controller.wheelbase_m == contract.wheelbase_m
    assert controller.maximum_steering_rad == contract.maximum_angle_rad
    assert controller.maximum_steering_rate_radps == (
        contract.maximum_rate_radps
    )
    assert controller.brake_deceleration_mps2 == (
        contract.conservative_brake_deceleration_mps2
    )
    assert controller.laser_x_offset_m == contract.laser_x_offset_m


def test_vehicle_contract_default_is_share_config_and_hash_bound(tmp_path):
    share = tmp_path / "share"
    config = share / "config"
    config.mkdir(parents=True)
    installed = config / "vehicle.yaml"
    installed.symlink_to(VEHICLE_CONFIG)

    resolved = resolve_vehicle_contract_path(
        "", share_resolver=lambda package: str(share)
    )
    contract = load_hash_bound_vehicle_contract(
        "", share_resolver=lambda package: str(share)
    )

    assert resolved == VEHICLE_CONFIG.resolve()
    assert contract.width_m == pytest.approx(0.29)
    assert hashlib.sha256(VEHICLE_CONFIG.read_bytes()).hexdigest() == (
        EXPECTED_VEHICLE_CONTRACT_SHA256
    )


def test_explicit_vehicle_path_cannot_replace_or_symlink_the_frozen_bytes(
    tmp_path,
):
    changed = tmp_path / "vehicle.yaml"
    changed.write_bytes(VEHICLE_CONFIG.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        load_hash_bound_vehicle_contract(str(changed))

    linked = tmp_path / "linked.yaml"
    linked.symlink_to(VEHICLE_CONFIG)
    with pytest.raises(ValueError, match="symlink"):
        load_hash_bound_vehicle_contract(str(linked))


def test_message_conversion_preserves_scan_metadata_and_reads_no_odom_pose():
    scan = SimpleNamespace(
        header=_header(),
        ranges=[1.0, math.nan, math.inf, 2.5],
        angle_min=-1.25,
        angle_increment=0.0061,
        range_min=0.05,
        range_max=30.0,
    )
    frame, source_stamp = scan_message_to_frame(scan)
    odom_without_pose = SimpleNamespace(
        header=_header(seconds=7, nanoseconds=42, frame_id="odom"),
        twist=SimpleNamespace(
            twist=SimpleNamespace(linear=SimpleNamespace(x=0.73))
        ),
    )

    sample = odometry_message_to_sample(odom_without_pose)

    assert frame.ranges == (1.0, math.nan, math.inf, 2.5)
    assert frame.angle_min_rad == pytest.approx(-1.25)
    assert frame.angle_increment_rad == pytest.approx(0.0061)
    assert source_stamp == SourceStamp(7, 42)
    assert sample == OdomSpeedSample(SourceStamp(7, 42), 0.73)
    assert not hasattr(sample, "pose")


def test_only_source_and_receipt_fresh_bounded_odom_speed_is_admitted():
    sample = OdomSpeedSample(SourceStamp(7, 0), 0.73)
    assert require_fresh_odom_forward_speed(
        sample, 7.0, 7.0, 0.20, 5.0
    ) == pytest.approx(0.73)

    stale_source = OdomSpeedSample(SourceStamp(6, 790_000_000), 0.73)
    with pytest.raises(ValueError, match="stale"):
        require_fresh_odom_forward_speed(
            stale_source, 7.0, 7.0, 0.20, 5.0
        )
    with pytest.raises(ValueError, match="stale"):
        require_fresh_odom_forward_speed(
            sample, 6.79, 7.0, 0.20, 5.0
        )
    with pytest.raises(ValueError, match="non-negative"):
        require_fresh_odom_forward_speed(
            OdomSpeedSample(SourceStamp(7, 0), -0.1),
            7.0,
            7.0,
            0.20,
            5.0,
        )
    with pytest.raises(ValueError, match="vehicle contract"):
        require_fresh_odom_forward_speed(
            OdomSpeedSample(SourceStamp(7, 0), 5.1),
            7.0,
            7.0,
            0.20,
            5.0,
        )


def test_safe_trajectory_path_preserves_exact_scan_stamp_pose_and_clearance():
    stamp = SourceStamp(7, 42)
    trajectory = _trajectory(stamp=stamp)

    path = trajectory_to_path_message(trajectory, stamp, 0.43)

    assert path.header.frame_id == "base_link"
    assert (path.header.stamp.sec, path.header.stamp.nanosec) == (7, 42)
    assert len(path.poses) == len(trajectory.samples)
    assert all(pose.header.frame_id == "base_link" for pose in path.poses)
    assert all(
        (pose.header.stamp.sec, pose.header.stamp.nanosec) == (7, 42)
        for pose in path.poses
    )
    assert path.poses[4].pose.position.x == pytest.approx(1.0)
    assert path.poses[4].pose.orientation.w == pytest.approx(1.0)


def test_reference_path_rejects_low_clearance_wrong_frame_or_stamp():
    stamp = SourceStamp(7, 42)
    with pytest.raises(ValueError, match="clearance"):
        trajectory_to_path_message(_trajectory(clearance_m=0.42), stamp, 0.43)
    with pytest.raises(ValueError, match="base_link"):
        trajectory_to_path_message(
            replace(_trajectory(), frame_id="map"), stamp, 0.43
        )
    with pytest.raises(ValueError, match="scan stamp"):
        trajectory_to_path_message(
            replace(_trajectory(), reference_stamp_s=7.1), stamp, 0.43
        )


def test_pipeline_profile_is_tracked_and_inferred_side_reduces_speed():
    settings = Stage2Settings()
    tracker = settings.controller_settings(_contract()).pure_pursuit_config()
    result = _pipeline_result()
    observed_pipeline = _PipelineStub(result)
    inferred_pipeline = _PipelineStub(result)

    observed = build_stage2_plan(
        _local_map(direct=True),
        0.4,
        observed_pipeline,
        tracker,
        0.43,
    )
    inferred = build_stage2_plan(
        _local_map(direct=False),
        0.4,
        inferred_pipeline,
        tracker,
        0.43,
    )

    assert observed_pipeline.initial_speed_mps == pytest.approx(0.4)
    assert observed.command.speed_mps == pytest.approx(1.0)
    assert inferred.command.speed_mps == pytest.approx(
        0.75 * observed.command.speed_mps
    )


def test_candidate_optimizer_and_tracking_errors_propagate_to_fail_closed_edge():
    settings = Stage2Settings()
    contract = _contract()
    tracker = settings.controller_settings(contract).pure_pursuit_config()

    class ExplodingPipeline:
        def build(self, local_map, initial_speed_mps):
            raise RuntimeError("optimizer failed")

    with pytest.raises(RuntimeError, match="optimizer failed"):
        build_stage2_plan(
            _local_map(), 0.2, ExplodingPipeline(), tracker, 0.43
        )

    real_pipeline = CurrentScanReferencePipeline(
        contract,
        ReferencePipelineConfig(maximum_speed_mps=1.0),
    )
    with pytest.raises(ReferencePipelineError, match="clearance"):
        build_stage2_plan(
            _local_map(count=20, width_m=0.50),
            0.2,
            real_pipeline,
            tracker,
            0.43,
        )

    short_result = _pipeline_result(_trajectory(count=3))
    with pytest.raises(ValueError, match="horizon"):
        build_stage2_plan(
            _local_map(count=3),
            0.2,
            _PipelineStub(short_result),
            tracker,
            0.43,
        )


def test_ros_callback_revokes_scan_on_any_error_and_throttles_warning():
    callback_source = inspect.getsource(Stage2Node._scan_callback)

    assert "except Exception" in callback_source
    assert "reject_scan" in callback_source
    assert "throttle_duration_sec=1.0" in callback_source
    assert "extract_current_scan_local_map" in callback_source
    assert "build_stage2_plan" in callback_source


def test_stage2_locks_wall_time_and_publishes_supervised_steering_rate():
    constructor = inspect.getsource(Stage2Node.__init__)
    publisher = inspect.getsource(Stage2Node._publish_supervised_command)

    assert "require_wall_time_parameter(self)" in constructor
    assert "output.steering_rate_radps" in publisher

    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    try:
        with pytest.raises(ValueError, match="remain false"):
            Stage2Node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    callback = inspect.getsource(Stage2Node._scan_callback)
    assert "self._publish_supervised_command(self._now_s())" in callback


def test_stage2_entrypoint_and_complete_config_are_installed(monkeypatch):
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
    assert "config/stage2.yaml" in installed_files
    assert "config/rhp_fixed.yaml" in installed_files
    assert "config/rhp_adaptive.yaml" in installed_files
    assert "config/vehicle.yaml" in installed_files

    with STAGE2_CONFIG.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    assert set(document) == {"vda_rhp_stage2"}
    config = document["vda_rhp_stage2"]["ros__parameters"]
    assert config == {
        "use_sim_time": False,
        "output_topic": "/drive_vda_shadow",
        "vehicle_contract_path": "",
        "maximum_speed_mps": 1.0,
        "lookahead_m": 1.2,
        "minimum_horizon_m": 0.75,
        "minimum_lookahead_m": 0.55,
        "horizon_reserve_m": 0.10,
        "scan_stale_timeout_s": 0.20,
        "odom_stale_timeout_s": 0.20,
        "watchdog_period_s": 0.05,
        "nominal_track_width_m": 1.8,
        "resample_step_m": 0.25,
        "minimum_segments": 3,
        "optimizer_safety_margin_m": 0.05,
        "expected_scan_frame_id": "laser",
    }
