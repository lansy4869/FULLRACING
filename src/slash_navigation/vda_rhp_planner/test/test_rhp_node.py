import ast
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
import vda_rhp_planner.rhp_node as rhp_node_module

from vda_rhp_core.ltv_mpc import MpcCommand, TrackingState
from vda_rhp_core.committed_reference import maximum_ackermann_yaw_rate_radps
from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample
from vda_rhp_core.reference_pipeline import ReferencePipelineError
from vda_rhp_core.rhp_controller import ADAPTIVE_MODE, FIXED_MODE, RhpController
from vda_rhp_core.scan_geometry import (
    CurrentScanLocalMap,
    LaserScanFrame,
    LocalMapSegment,
)
from vda_rhp_core.se2 import OdomPose2D
from vda_rhp_planner.rhp_node import (
    CONTROLLER_BACKEND_IDENTITY,
    FORBIDDEN_COMMAND_TOPICS,
    FORBIDDEN_CONTROLLER_INPUT_TOPICS,
    ODOM_TOPIC,
    OUTPUT_TOPICS,
    PAPER_HORIZON_STEPS,
    PAPER_SAMPLE_TIME_S,
    ODOM_PAIRING_BUFFER_CAPACITY,
    ODOM_QOS_DEPTH,
    PLANNER_DEBUG_TOPIC,
    PLANNER_PROFILING_TOPIC,
    SCAN_QOS_DEPTH,
    SCAN_QOS_RELIABILITY,
    SCAN_TOPIC,
    SUBSCRIPTION_TOPICS,
    ControlCadenceGate,
    OdomPairingBuffer,
    OdomStateSample,
    PendingScan,
    ReceivedOdomState,
    RhpNode,
    RhpSettings,
    committed_trajectory_to_path_message,
    controller_result_has_current_scan_validated_commit,
    odometry_message_to_state_sample,
    preview_and_certify_tracking_command,
    require_continuous_odom_sample,
    require_completed_control_authorization,
    require_fresh_scan_stamp,
    require_synchronized_fresh_odom,
    tracking_state_from_odom,
    validate_controller_result,
    validate_output_topic,
)
from vda_rhp_planner.message_conversions import (
    EvidenceCounters,
    METHOD_VARIANT,
    PlannerEvidenceFrame,
    planner_evidence_messages,
)
from vda_rhp_planner.stage1_node import CommandSupervisor, SourceStamp
from vda_rhp_planner.stage2_node import load_hash_bound_vehicle_contract


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PACKAGE_ROOT / "vda_rhp_planner" / "rhp_node.py"
VEHICLE_CONFIG = PACKAGE_ROOT / "config" / "vehicle.yaml"
FIXED_CONFIG = PACKAGE_ROOT / "config" / "rhp_fixed.yaml"
ADAPTIVE_CONFIG = PACKAGE_ROOT / "config" / "rhp_adaptive.yaml"


def _stamp(seconds=7, nanoseconds=0):
    return SimpleNamespace(sec=seconds, nanosec=nanoseconds)


def _odom_message(
    *,
    seconds=7,
    nanoseconds=0,
    frame_id="odom",
    child_frame_id="base_link",
    x_m=12.0,
    y_m=-4.0,
    yaw_rad=0.7,
    speed_mps=0.6
):
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=_stamp(seconds, nanoseconds), frame_id=frame_id
        ),
        child_frame_id=child_frame_id,
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x_m, y=y_m),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=math.sin(0.5 * yaw_rad),
                    w=math.cos(0.5 * yaw_rad),
                ),
            )
        ),
        twist=SimpleNamespace(
            twist=SimpleNamespace(linear=SimpleNamespace(x=speed_mps))
        ),
    )


def _contract():
    return load_hash_bound_vehicle_contract(str(VEHICLE_CONFIG))


def _odom_sample(
    seconds=7,
    nanoseconds=0,
    speed_mps=0.6,
    x_m=12.0,
    y_m=-4.0,
    yaw_rad=0.7,
):
    stamp = SourceStamp(seconds, nanoseconds)
    return OdomStateSample(
        stamp,
        OdomPose2D(x_m, y_m, yaw_rad, stamp.seconds),
        speed_mps,
    )


def _trajectory(stamp_s=7.0, count=30):
    return Trajectory(
        tuple(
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
        minimum_clearance_m=0.755,
        cost=0.0,
        reference_stamp_s=stamp_s,
        frame_id="base_link",
    )


def _terminal_stop_trajectory(trajectory):
    samples = list(trajectory.samples)
    samples[-1] = replace(samples[-1], speed_mps=0.0)
    return Trajectory(
        tuple(samples),
        trajectory.minimum_clearance_m,
        trajectory.cost,
        trajectory.reference_stamp_s,
        trajectory.frame_id,
    )


def _local_map(stamp_s=7.0, count=30):
    return CurrentScanLocalMap(
        tuple(
            LocalMapSegment(
                s_m=0.25 * index,
                center=Point2D(0.25 * index, 0.0),
                left_boundary=Point2D(0.25 * index, 1.0),
                right_boundary=Point2D(0.25 * index, -1.0),
                left_width_m=1.0,
                right_width_m=1.0,
            )
            for index in range(count)
        ),
        True,
        True,
        stamp_s,
        "base_link",
    )


def _successful_result(mode=FIXED_MODE):
    settings = RhpSettings(mode=mode)
    controller = RhpController(
        _contract(),
        settings.reference_config(),
        settings.mpc_config(),
        mode=mode,
        adaptive_config=settings.adaptive_config(),
        minimum_remaining_distance_m=settings.minimum_remaining_distance_m,
        maximum_candidate_age_s=settings.maximum_candidate_age_s,
        maximum_odom_step_distance_m=settings.maximum_odom_step_distance_m,
    )
    return controller.step(
        _local_map(),
        OdomPose2D(0.0, 0.0, 0.0, 7.0),
        TrackingState(0.0, 0.0, 0.0, 0.6, 0.0),
        7.0,
    )


def _load_setup_arguments(monkeypatch):
    captured = {}

    def capture_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(setuptools, "setup", capture_setup)
    monkeypatch.chdir(PACKAGE_ROOT)
    runpy.run_path(str(PACKAGE_ROOT / "setup.py"), run_name="__main__")
    return captured


def test_graph_contract_has_exactly_two_inputs_and_four_output_only_topics():
    assert SUBSCRIPTION_TOPICS == (SCAN_TOPIC, ODOM_TOPIC) == (
        "/scan",
        "/odom",
    )
    assert OUTPUT_TOPICS == (
        "/drive_vda_shadow",
        "/vda_rhp/committed_trajectory",
        "/vda_rhp/planner_debug",
        "/vda_rhp/planner_profiling",
    )
    assert PLANNER_DEBUG_TOPIC == "/vda_rhp/planner_debug"
    assert PLANNER_PROFILING_TOPIC == "/vda_rhp/planner_profiling"
    assert set(SUBSCRIPTION_TOPICS).isdisjoint(OUTPUT_TOPICS)
    assert set(SUBSCRIPTION_TOPICS).isdisjoint(
        FORBIDDEN_CONTROLLER_INPUT_TOPICS
    )
    assert set(OUTPUT_TOPICS).isdisjoint(FORBIDDEN_COMMAND_TOPICS)
    assert SCAN_QOS_RELIABILITY == "BEST_EFFORT"
    assert SCAN_QOS_DEPTH == 1


@pytest.mark.parametrize("topic", ["/drive", "/drive_sim", "drive", ""])
def test_no_vehicle_authority_can_be_configured(topic):
    with pytest.raises(ValueError, match="shadow"):
        validate_output_topic(topic)
    assert validate_output_topic("/drive_vda_shadow") == "/drive_vda_shadow"


def test_settings_freeze_paper_cadence_horizon_backend_and_low_speed():
    settings = RhpSettings()
    assert settings.mode == FIXED_MODE
    assert settings.maximum_speed_mps == pytest.approx(1.0)
    assert settings.turning_speed_ratio == pytest.approx(0.55)
    assert settings.near_turn_speed_ratio == pytest.approx(0.80)
    assert settings.curvature_turning_threshold_inv_m == pytest.approx(0.75)
    assert settings.control_period_s == pytest.approx(0.125)
    assert settings.mpc_horizon_steps == PAPER_HORIZON_STEPS == 5
    assert settings.mpc_sample_time_s == PAPER_SAMPLE_TIME_S == 0.125
    assert settings.tracker_backend_identity == CONTROLLER_BACKEND_IDENTITY
    assert CONTROLLER_BACKEND_IDENTITY == (
        "TRACKER_OSQP_LTV_SUBSTITUTION_FOR_PAPER_CASADI_IPOPT_NMPC"
    )
    assert settings.mpc_config().horizon_steps == 5
    assert settings.mpc_config().sample_time_s == pytest.approx(0.125)
    assert settings.mpc_config().maximum_speed_mps == pytest.approx(1.0)
    assert settings.reference_config().minimum_safe_prefix_length_m == (
        pytest.approx(settings.minimum_remaining_distance_m)
    )
    assert settings.reference_config().turning_speed_ratio == pytest.approx(
        0.55
    )
    assert settings.reference_config().near_turn_speed_ratio == pytest.approx(
        0.80
    )
    assert (
        settings.reference_config().curvature_turning_threshold_inv_m
        == pytest.approx(0.75)
    )
    assert settings.scan_geometry_config(
        _contract()
    ).maximum_local_horizon_m == pytest.approx(4.0)
    assert (
        settings.scan_geometry_config(
            _contract()
        ).boundary_position_half_window_points
        == 2
    )
    assert (
        settings.scan_geometry_config(
            _contract()
        ).boundary_tangent_half_window_points
        == 3
    )
    contract = _contract()
    assert settings.supervisor_settings(
        contract
    ).maximum_steering_rate_radps == pytest.approx(
        contract.maximum_rate_radps
    )

    with pytest.raises(ValueError, match="fixed or adaptive"):
        RhpSettings(mode="full")
    with pytest.raises(ValueError, match="0.125"):
        RhpSettings(control_period_s=0.10)
    with pytest.raises(ValueError, match="N=5"):
        RhpSettings(mpc_horizon_steps=6)
    with pytest.raises(ValueError, match="position half window"):
        RhpSettings(boundary_position_half_window_points=0)
    with pytest.raises(ValueError, match="LTV substitution"):
        RhpSettings(tracker_backend_identity="paper_exact_nmpc")
    with pytest.raises(ValueError, match="must not exceed near-turn"):
        RhpSettings(turning_speed_ratio=0.9, near_turn_speed_ratio=0.8)
    with pytest.raises(ValueError, match="must not exceed one"):
        RhpSettings(near_turn_speed_ratio=1.01)
    with pytest.raises(ValueError, match="curvature turning threshold"):
        RhpSettings(curvature_turning_threshold_inv_m=0.0)
    with pytest.raises(ValueError, match="committed progress"):
        RhpSettings(adaptive_minimum_committed_progress=0.325)


def test_adaptive_settings_are_explicit_eta_k_and_hold_values():
    settings = RhpSettings(mode=ADAPTIVE_MODE)
    adaptive = settings.adaptive_config()
    assert adaptive.eta == pytest.approx(0.35)
    assert adaptive.consecutive_scans == 3
    assert adaptive.minimum_hold_time_s == pytest.approx(0.50)
    assert adaptive.minimum_fresh_clearance_m == pytest.approx(0.53)
    assert adaptive.minimum_committed_progress == pytest.approx(0.30)


def test_odometry_parser_requires_relative_frames_and_finite_planar_state():
    sample = odometry_message_to_state_sample(_odom_message())
    assert sample.source_stamp == SourceStamp(7, 0)
    assert sample.pose_odom == OdomPose2D(12.0, -4.0, 0.7, 7.0)
    assert sample.forward_speed_mps == pytest.approx(0.6)

    with pytest.raises(ValueError, match="frame_id must be odom"):
        odometry_message_to_state_sample(_odom_message(frame_id="map"))
    with pytest.raises(ValueError, match="child_frame_id"):
        odometry_message_to_state_sample(
            _odom_message(child_frame_id="laser")
        )
    with pytest.raises(ValueError, match="non-negative"):
        odometry_message_to_state_sample(_odom_message(speed_mps=-0.01))
    with pytest.raises(ValueError, match="finite"):
        odometry_message_to_state_sample(_odom_message(x_m=math.nan))

    nonplanar = _odom_message()
    nonplanar.pose.pose.orientation.x = 0.1
    with pytest.raises(ValueError, match="normalized|planar"):
        odometry_message_to_state_sample(nonplanar)


def test_tracking_state_never_uses_global_relative_odom_pose():
    sample = _odom_sample()
    state = tracking_state_from_odom(sample, -0.12)
    assert state == TrackingState(0.0, 0.0, 0.0, 0.6, -0.12)
    assert (sample.pose_odom.x_m, sample.pose_odom.y_m) == (12.0, -4.0)


def test_scan_and_latest_odom_require_source_sync_and_dual_freshness():
    scan_stamp = SourceStamp(7, 0)
    sample = _odom_sample()
    assert require_fresh_scan_stamp(scan_stamp, 7.0, 7.0, 0.20) == scan_stamp
    assert require_synchronized_fresh_odom(
        sample, 7.0, scan_stamp, 7.0, 0.20, 0.05, 5.0
    ) is sample

    skewed = _odom_sample(seconds=6, nanoseconds=949_000_000)
    with pytest.raises(ValueError, match="synchronized"):
        require_synchronized_fresh_odom(
            skewed, 7.0, scan_stamp, 7.0, 0.20, 0.05, 5.0
        )
    with pytest.raises(ValueError, match="stale"):
        require_synchronized_fresh_odom(
            sample, 7.0, scan_stamp, 7.201, 0.20, 0.05, 5.0
        )
    with pytest.raises(ValueError, match="stale"):
        require_fresh_scan_stamp(scan_stamp, 7.0, 7.201, 0.20)

    scan_newer_than_pose = SourceStamp(7, 2)
    with pytest.raises(ValueError, match="newer than odometry pose"):
        require_synchronized_fresh_odom(
            sample,
            7.0,
            scan_newer_than_pose,
            7.01,
            0.20,
            0.05,
            5.0,
        )


def test_odom_pairing_buffer_waits_for_source_time_match_and_is_bounded():
    buffer = OdomPairingBuffer(capacity=2, maximum_skew_s=0.05)
    scan_stamp = SourceStamp(7, 0)
    old = _odom_sample(seconds=6, nanoseconds=900_000_000)

    buffer.observe(old, 6.90)
    assert buffer.select(scan_stamp) is None
    assert buffer.can_still_match(scan_stamp)

    exact = _odom_sample(seconds=7, nanoseconds=0)
    future = _odom_sample(seconds=7, nanoseconds=20_000_000)
    buffer.observe(exact, 7.00)
    buffer.observe(future, 7.02)
    selected = buffer.select(scan_stamp)

    assert selected.sample is exact
    assert selected.received_at_s == pytest.approx(7.00)
    assert buffer.size == 2


def test_odom_pairing_buffer_rejects_permanently_obsolete_scan():
    buffer = OdomPairingBuffer(capacity=1, maximum_skew_s=0.05)
    buffer.observe(_odom_sample(seconds=7, nanoseconds=100_000_000), 7.10)

    assert buffer.select(SourceStamp(7, 0)) is None
    assert not buffer.can_still_match(SourceStamp(7, 0))


def test_rhp_callbacks_defer_unpaired_scan_until_odom_callback():
    scan_source = inspect.getsource(RhpNode._scan_callback)
    odom_source = inspect.getsource(RhpNode._odom_callback)
    process_source = inspect.getsource(RhpNode._process_admitted_scan)

    assert ODOM_PAIRING_BUFFER_CAPACITY >= 2
    assert ODOM_QOS_DEPTH == 1
    assert "self._pending_scan" in scan_source
    assert "can_still_match" in scan_source
    assert "self._drain_pending_scan" in odom_source
    assert "require_synchronized_fresh_odom" in process_source
    assert "self._latest_odom" not in process_source


def test_odom_continuity_rejects_short_dt_jump_but_tolerates_dds_gap():
    maximum_yaw_rate_radps = maximum_ackermann_yaw_rate_radps(
        5.0, 0.42, 0.25
    )
    previous = _odom_sample(seconds=7, x_m=0.0, y_m=0.0, yaw_rad=0.0)
    dropped_samples = _odom_sample(
        seconds=7,
        nanoseconds=500_000_000,
        x_m=2.5,
        y_m=0.0,
        yaw_rad=0.0,
    )
    assert require_continuous_odom_sample(
        previous,
        dropped_samples,
        maximum_step_distance_m=3.0,
        maximum_step_yaw_rad=0.75,
        maximum_step_time_s=1.5,
        hardware_speed_limit_mps=5.0,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=0.10,
    ) is dropped_samples

    maximum_turn = _odom_sample(
        seconds=7,
        nanoseconds=50_000_000,
        x_m=0.25,
        y_m=0.0,
        yaw_rad=maximum_yaw_rate_radps * 0.05,
    )
    assert require_continuous_odom_sample(
        previous,
        maximum_turn,
        maximum_step_distance_m=3.0,
        maximum_step_yaw_rad=0.75,
        maximum_step_time_s=1.5,
        hardware_speed_limit_mps=5.0,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=0.10,
    ) is maximum_turn

    impossible_jump = _odom_sample(
        seconds=7,
        nanoseconds=10_000_000,
        x_m=2.9,
        y_m=0.0,
        yaw_rad=0.0,
    )
    with pytest.raises(ValueError, match="discontinuous"):
        require_continuous_odom_sample(
            previous,
            impossible_jump,
            maximum_step_distance_m=3.0,
            maximum_step_yaw_rad=0.75,
            maximum_step_time_s=1.5,
            hardware_speed_limit_mps=5.0,
            maximum_yaw_rate_radps=maximum_yaw_rate_radps,
            position_tolerance_m=0.10,
        )

    impossible_yaw_jump = _odom_sample(
        seconds=7,
        nanoseconds=10_000_000,
        x_m=0.0,
        y_m=0.0,
        yaw_rad=0.5,
    )
    with pytest.raises(ValueError, match="discontinuous"):
        require_continuous_odom_sample(
            previous,
            impossible_yaw_jump,
            maximum_step_distance_m=3.0,
            maximum_step_yaw_rad=0.75,
            maximum_step_time_s=1.5,
            hardware_speed_limit_mps=5.0,
            maximum_yaw_rate_radps=maximum_yaw_rate_radps,
            position_tolerance_m=0.10,
        )


def test_completion_gate_rejects_injected_slow_or_stale_control_chain():
    scan_stamp = SourceStamp(7, 0)
    odom = _odom_sample()
    common = dict(
        scan_maximum_age_s=0.20,
        odom_maximum_age_s=0.20,
        maximum_scan_odom_skew_s=0.05,
        hardware_speed_limit_mps=5.0,
        maximum_candidate_age_s=0.25,
        control_period_s=0.125,
    )
    assert require_completed_control_authorization(
        scan_stamp,
        7.0,
        odom,
        7.0,
        7.10,
        10.0,
        10.10,
        **common
    ) is odom

    with pytest.raises(ValueError, match="missed its deadline"):
        require_completed_control_authorization(
            scan_stamp,
            7.0,
            odom,
            7.0,
            7.126,
            10.0,
            10.126,
            **common
        )
    with pytest.raises(ValueError, match="missed its deadline"):
        require_completed_control_authorization(
            scan_stamp,
            7.0,
            odom,
            7.0,
            7.10,
            10.0,
            10.125,
            **common
        )
    with pytest.raises(ValueError, match="scan source or receipt time is stale"):
        require_completed_control_authorization(
            scan_stamp,
            7.0,
            odom,
            7.0,
            7.201,
            10.0,
            10.10,
            **common
        )


def test_cadence_gate_solves_only_each_0125_monotonic_seconds():
    gate = ControlCadenceGate()
    assert gate.admit(10.0)
    assert not gate.admit(10.01)
    assert not gate.admit(10.124)
    assert gate.admit(10.125)
    assert not gate.admit(10.249)
    assert gate.admit(10.250)
    with pytest.raises(ValueError, match="backwards"):
        gate.admit(10.0)


def test_successful_core_result_is_rechecked_against_method_and_contract():
    contract = _contract()
    result = _successful_result()
    assert result.success, result.reason
    command, trajectory = validate_controller_result(result, contract, 1.0)
    assert command is result.command
    assert trajectory is result.trajectory
    assert result.current_scan_clearance_m >= (
        contract.minimum_footprint_clearance_m
    )
    assert result.tracking_error_valid
    assert math.isfinite(result.tracking_lateral_error_m)
    assert math.isfinite(result.tracking_heading_error_rad)

    too_fast = replace(result, command=MpcCommand(1.01, 0.0))
    with pytest.raises(ValueError, match="method speed"):
        validate_controller_result(too_fast, contract, 1.0)
    too_much_steering = replace(result, command=MpcCommand(0.5, 0.43))
    with pytest.raises(ValueError, match="steering"):
        validate_controller_result(too_much_steering, contract, 1.0)


def test_committed_path_is_current_decision_trajectory_not_candidate_alias():
    stamp = SourceStamp(7, 50_000_000)
    trajectory = _trajectory(stamp_s=6.9)
    path = committed_trajectory_to_path_message(trajectory, stamp, 0.43)
    assert path.header.frame_id == "base_link"
    assert (path.header.stamp.sec, path.header.stamp.nanosec) == (
        7,
        50_000_000,
    )
    assert len(path.poses) == len(trajectory.samples)
    assert all(pose.header.frame_id == "base_link" for pose in path.poses)
    assert path.poses[-1].pose.position.x == pytest.approx(7.25)

    with pytest.raises(ValueError, match="future"):
        committed_trajectory_to_path_message(
            _trajectory(stamp_s=7.1), stamp, 0.43
        )


def test_any_failed_decision_drives_bounded_braking_then_zero():
    contract = _contract()
    supervisor = CommandSupervisor(
        RhpSettings().supervisor_settings(contract)
    )
    sample = _odom_sample(speed_mps=1.0)
    supervisor.observe_odom(sample.speed_sample, 7.0)
    supervisor.accept_scan(1.0, 0.2, SourceStamp(7, 0), 7.0)
    tracking = supervisor.step(7.0)
    assert tracking.mode == "TRACKING"
    assert tracking.speed_mps == pytest.approx(1.0)

    supervisor.reject_scan(SourceStamp(7, 50_000_000), 7.05)
    braking = supervisor.step(7.05)
    stopped = supervisor.step(7.25)
    assert braking.mode == "BRAKING"
    assert braking.speed_mps == tracking.speed_mps
    assert braking.steering_rad == 0.0
    assert stopped.mode == "STOPPED"
    assert stopped.speed_mps == 0.0


def test_stopped_vehicle_can_certify_stationary_steering_preparation(
    monkeypatch,
):
    settings = RhpSettings()
    contract = _contract()
    supervisor = CommandSupervisor(settings.supervisor_settings(contract))
    old_stamp = SourceStamp(7, 0)
    supervisor.observe_odom(_odom_sample(speed_mps=0.0).speed_sample, 7.0)
    supervisor.accept_scan(0.0, 0.0, old_stamp, 7.0)
    old_output = supervisor.step(7.0)
    calls = []

    def fake_certificate(state, command, *args, **kwargs):
        calls.append(command)
        if command.speed_mps > 0.0:
            raise ReferencePipelineError("moving backup touches current wall")
        return 0.51

    monkeypatch.setattr(
        rhp_node_module,
        "certify_supervised_command_against_current_scan",
        fake_certificate,
    )
    preview, command, clearance_m, preparation = (
        preview_and_certify_tracking_command(
            supervisor,
            MpcCommand(0.30, -0.30),
            _trajectory(),
            TrackingState(0.0, 0.0, 0.0, 0.0, 0.0),
            _local_map(),
            SourceStamp(7, 125_000_000),
            7.125,
            7.125,
            settings,
            contract,
        )
    )

    assert preparation
    assert command.speed_mps == 0.0
    assert command.steering_rad == pytest.approx(-0.175)
    assert preview.speed_mps == command.speed_mps
    assert preview.steering_rad == command.steering_rad
    assert clearance_m == pytest.approx(0.51)
    assert [call.speed_mps for call in calls] == [0.30, 0.0]
    # Both previews are pure.  Only the caller may commit the certified one.
    assert supervisor.last_output is old_output


def test_stationary_steering_preparation_cannot_mask_high_speed_conflict(
    monkeypatch,
):
    settings = RhpSettings()
    contract = _contract()
    supervisor = CommandSupervisor(settings.supervisor_settings(contract))
    stamp = SourceStamp(7, 0)
    supervisor.observe_odom(_odom_sample(speed_mps=0.8).speed_sample, 7.0)
    supervisor.accept_scan(0.8, 0.0, stamp, 7.0)
    supervisor.step(7.0)
    calls = []

    def reject_certificate(state, command, *args, **kwargs):
        calls.append(command)
        raise ReferencePipelineError("moving backup touches current wall")

    monkeypatch.setattr(
        rhp_node_module,
        "certify_supervised_command_against_current_scan",
        reject_certificate,
    )
    with pytest.raises(
        ReferencePipelineError, match="moving backup touches current wall"
    ):
        preview_and_certify_tracking_command(
            supervisor,
            MpcCommand(0.8, -0.30),
            _trajectory(),
            TrackingState(0.0, 0.0, 0.0, 0.8, 0.0),
            _local_map(),
            SourceStamp(7, 125_000_000),
            7.125,
            7.125,
            settings,
            contract,
        )

    assert len(calls) == 1


def test_stable_presteer_selects_largest_certified_halved_crawl(
    monkeypatch,
):
    settings = RhpSettings()
    contract = _contract()
    supervisor = CommandSupervisor(settings.supervisor_settings(contract))
    initial_stamp = SourceStamp(7, 0)
    supervisor.observe_odom(
        _odom_sample(speed_mps=0.0).speed_sample, 7.0
    )
    supervisor.accept_scan(0.0, 0.0, initial_stamp, 7.0)
    supervisor.step(7.0)
    presteer_stamp = SourceStamp(7, 250_000_000)
    supervisor.observe_odom(
        _odom_sample(
            nanoseconds=250_000_000, speed_mps=0.0
        ).speed_sample,
        7.25,
    )
    supervisor.accept_scan(0.0, -0.2735, presteer_stamp, 7.25)
    assert supervisor.step(7.25).steering_rad == pytest.approx(-0.2735)
    calls = []

    def crawl_certificate(state, command, *args, **kwargs):
        calls.append(command.speed_mps)
        if command.speed_mps > 0.08 + 1.0e-12:
            raise ReferencePipelineError("moving backup touches current wall")
        return 0.431

    monkeypatch.setattr(
        rhp_node_module,
        "certify_supervised_command_against_current_scan",
        crawl_certificate,
    )
    preview, command, clearance_m, recovery = (
        preview_and_certify_tracking_command(
            supervisor,
            MpcCommand(0.16, -0.2735),
            _trajectory(),
            TrackingState(0.0, 0.0, 0.0, 0.0, -0.2735),
            _local_map(),
            SourceStamp(7, 375_000_000),
            7.375,
            7.375,
            settings,
            contract,
        )
    )

    assert recovery
    assert preview.speed_mps == pytest.approx(0.08)
    assert command.speed_mps == pytest.approx(0.08)
    assert command.steering_rad == pytest.approx(-0.2735)
    assert clearance_m == pytest.approx(0.431)
    assert calls == pytest.approx([0.16, 0.0, 0.08])


def test_sub_milliradian_presteer_jitter_cannot_postpone_certified_crawl(
    monkeypatch,
):
    settings = RhpSettings()
    contract = _contract()
    supervisor = CommandSupervisor(settings.supervisor_settings(contract))
    initial_stamp = SourceStamp(7, 0)
    supervisor.observe_odom(
        _odom_sample(speed_mps=0.0).speed_sample, 7.0
    )
    supervisor.accept_scan(0.0, 0.0, initial_stamp, 7.0)
    assert supervisor.step(7.0).steering_rad == pytest.approx(0.0)
    second_stamp = SourceStamp(7, 125_000_000)
    supervisor.observe_odom(
        _odom_sample(
            nanoseconds=125_000_000, speed_mps=0.0
        ).speed_sample,
        7.125,
    )
    supervisor.accept_scan(0.0, -0.2735, second_stamp, 7.125)
    assert supervisor.step(7.125).steering_rad == pytest.approx(-0.175)
    third_stamp = SourceStamp(7, 250_000_000)
    supervisor.observe_odom(
        _odom_sample(
            nanoseconds=250_000_000, speed_mps=0.0
        ).speed_sample,
        7.25,
    )
    supervisor.accept_scan(0.0, -0.2735, third_stamp, 7.25)
    assert supervisor.step(7.25).steering_rad == pytest.approx(-0.2735)
    calls = []

    def crawl_certificate(state, command, *args, **kwargs):
        calls.append(command.speed_mps)
        if command.speed_mps > 0.08 + 1.0e-12:
            raise ReferencePipelineError("moving backup touches current wall")
        return 0.431

    monkeypatch.setattr(
        rhp_node_module,
        "certify_supervised_command_against_current_scan",
        crawl_certificate,
    )
    preview, command, clearance_m, recovery = (
        preview_and_certify_tracking_command(
            supervisor,
            MpcCommand(0.16, -0.2730),
            _trajectory(),
            TrackingState(0.0, 0.0, 0.0, 0.0, -0.2735),
            _local_map(),
            SourceStamp(7, 375_000_000),
            7.375,
            7.375,
            settings,
            contract,
        )
    )

    assert recovery
    assert preview.speed_mps == pytest.approx(0.08)
    assert command.speed_mps == pytest.approx(0.08)
    assert command.steering_rad == pytest.approx(-0.2730)
    assert clearance_m == pytest.approx(0.431)
    assert calls == pytest.approx([0.16, 0.0, 0.08])


def test_bridge_speed_only_semantics_match_discrete_supervisor_braking():
    bridge_source = (
        PACKAGE_ROOT.parents[1]
        / "slash_sim"
        / "f1tenth_gym_ros_bridge"
        / "f1tenth_gym_ros_bridge"
        / "gym_bridge_node.py"
    ).read_text(encoding="utf-8")
    callback_source = bridge_source.split("def _drive_callback", 1)[1].split(
        "def _step", 1
    )[0]
    assert "msg.drive.speed" in callback_source
    assert "msg.drive.steering_angle" in callback_source
    assert "msg.drive.acceleration" not in callback_source

    supervisor = CommandSupervisor(
        RhpSettings().supervisor_settings(_contract())
    )
    sample = _odom_sample(speed_mps=1.0)
    supervisor.observe_odom(sample.speed_sample, 7.0)
    supervisor.accept_scan(1.0, 0.0, SourceStamp(7, 0), 7.0)
    assert supervisor.step(7.0).speed_mps == pytest.approx(1.0)
    supervisor.reject_scan(SourceStamp(7, 50_000_000), 7.05)
    outputs = [supervisor.step(now_s) for now_s in (7.05, 7.10, 7.15, 7.20, 7.25)]

    assert [output.speed_mps for output in outputs] == pytest.approx(
        (1.0, 0.75, 0.50, 0.25, 0.0)
    )
    swept_distance_m = 0.05 * sum(
        output.speed_mps for output in outputs[:-1]
    )
    assert swept_distance_m == pytest.approx(0.125)
    assert swept_distance_m > 1.0**2 / (2.0 * 5.0)


def test_injected_slow_odom_callback_cannot_reuse_entry_time_authorization():
    supervisor = CommandSupervisor(
        RhpSettings().supervisor_settings(_contract())
    )
    sample = _odom_sample(speed_mps=1.0)
    supervisor.observe_odom(sample.speed_sample, 7.0)
    supervisor.accept_scan(1.0, 0.2, SourceStamp(7, 0), 7.0)
    assert supervisor.step(7.0).mode == "TRACKING"

    # Model an odometry callback received at 7.01 whose body blocks until
    # 7.211.  Publishing with the completion time must revoke stale inputs.
    supervisor.observe_odom(
        _odom_sample(
            seconds=7,
            nanoseconds=10_000_000,
            speed_mps=1.0,
        ).speed_sample,
        7.01,
    )
    completed = supervisor.step(7.211)

    assert completed.mode == "BRAKING"
    assert completed.speed_mps == pytest.approx(1.0)
    stopped = supervisor.step(7.412)
    assert stopped.mode == "STOPPED"
    assert stopped.speed_mps == 0.0


def test_callbacks_fail_closed_and_skipped_scans_do_not_refresh_supervisor():
    scan_source = inspect.getsource(RhpNode._scan_callback)
    odom_source = inspect.getsource(RhpNode._odom_callback)
    process_source = inspect.getsource(RhpNode._process_admitted_scan)
    certification_source = inspect.getsource(
        preview_and_certify_tracking_command
    )
    decision_rejection_source = inspect.getsource(
        RhpNode._reject_control_decision
    )
    rejection_source = inspect.getsource(RhpNode._finish_rejected_scan)
    publish_source = inspect.getsource(
        RhpNode._publish_supervised_command
    ) + inspect.getsource(RhpNode._publish_supervised_output)

    assert "except Exception" in scan_source
    assert "_finish_rejected_scan" in scan_source
    assert "reject_scan" in rejection_source
    assert "throttle_duration_sec=1.0" in rejection_source
    assert "if not self._cadence.admit" in process_source
    skipped_branch = process_source.split("if not self._cadence.admit", 1)[1]
    skipped_branch = skipped_branch.split("local_map =", 1)[0]
    assert "accept_scan" not in skipped_branch
    assert "except Exception" in odom_source
    assert "invalidate_odom" in odom_source
    assert "invalidate_commit" in odom_source
    assert "self._publish_supervised_command(self._now_s())" in odom_source
    assert "require_completed_control_authorization" in process_source
    assert "admitted_scan_stamp = require_fresh_scan_stamp" in process_source
    assert "admitted_odom = require_synchronized_fresh_odom" in process_source
    assert "source_stamp=admitted_scan_stamp" in process_source
    assert "odom=admitted_odom" in process_source
    assert "result.mpc.deadline_miss" not in process_source
    assert "completed_monotonic_s = time.monotonic()" in process_source
    assert "completed_at_s = self._now_s()" in process_source
    assert "controller_now_s = self._now_s()" in process_source
    controller_call = process_source.split(
        "result = self._controller.step(", 1
    )[1].split(")", 1)[0]
    assert "controller_now_s" in controller_call
    assert "pending.received_at_s" not in controller_call
    assert "preview_and_certify_tracking_command" in process_source
    assert "preview_tracking_command" in certification_source
    assert "certify_supervised_command_against_current_scan" in (
        certification_source
    )
    assert "prior_control_hold_s=settings.control_period_s" in (
        certification_source
    )
    assert "settings.scan_stale_timeout_s" in certification_source
    assert "settings.watchdog_period_s" in certification_source
    assert certification_source.index("preview_tracking_command") < (
        certification_source.index(
            "certify_supervised_command_against_current_scan"
        )
    )
    assert process_source.index("_path_publisher.publish") < (
        process_source.index("require_completed_control_authorization")
    )
    assert process_source.index("require_completed_control_authorization") < (
        process_source.index("commit_tracking_preview")
    )
    assert process_source.index("commit_tracking_preview") < (
        process_source.index("_publish_supervised_output")
    )
    assert "min(\n                    self._settings.scan_stale_timeout_s" in (
        process_source
    )
    assert "min(\n                    self._settings.odom_stale_timeout_s" in (
        process_source
    )
    assert "braking_control_period_s" in certification_source
    assert "result = replace(" in process_source
    assert "current_scan_clearance_m=min(" in process_source
    assert "accept_scan" not in process_source
    assert (
        "controller_result_has_current_scan_validated_commit"
        in process_source
    )
    assert process_source.index(
        "controller_result_has_current_scan_validated_commit"
    ) < process_source.index("validate_controller_result")
    assert "_reject_control_decision" in process_source
    assert "if not validated_commit_ready" in decision_rejection_source
    assert "self._controller.invalidate_commit()" in decision_rejection_source
    assert "self._controller.invalidate_commit()" in rejection_source
    assert "_last_commanded_steering_rad" in publish_source
    assert "output.steering_rate_radps" in publish_source
    assert "require_wall_time_parameter(self)" in inspect.getsource(
        RhpNode.__init__
    )

    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    try:
        with pytest.raises(ValueError, match="remain false"):
            RhpNode()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def _process_test_node(monkeypatch, path_publish, evidence_publish):
    settings = RhpSettings()
    contract = _contract()
    odom = _odom_sample(
        speed_mps=0.6,
        x_m=0.0,
        y_m=0.0,
        yaw_rad=0.0,
    )
    received_odom = ReceivedOdomState(odom, 7.0)
    pending = PendingScan(
        frame=LaserScanFrame(
            ranges=(2.0, 2.0, 2.0),
            angle_min_rad=-0.1,
            angle_increment_rad=0.1,
            range_min_m=0.05,
            range_max_m=10.0,
            stamp_s=7.0,
            frame_id="laser",
        ),
        source_stamp=SourceStamp(7, 0),
        received_at_s=7.0,
        received_monotonic_s=10.0,
        frame_sequence=17,
    )
    result = _successful_result()
    invalidations = []
    controller = SimpleNamespace(
        step=lambda *args: result,
        invalidate_commit=lambda: invalidations.append(True),
    )
    supervisor = CommandSupervisor(settings.supervisor_settings(contract))
    supervisor.observe_odom(odom.speed_sample, 7.0)
    outputs = []
    warnings = []
    rejections = []
    node = SimpleNamespace(
        _settings=settings,
        _vehicle_contract=contract,
        _scan_geometry_config=object(),
        _cadence=SimpleNamespace(admit=lambda received_s: True),
        _controller=controller,
        _supervisor=supervisor,
        _last_commanded_steering_rad=0.0,
        _path_publisher=SimpleNamespace(publish=path_publish),
        _dropped_scan_count=0,
        _dropped_odom_count=0,
        _invalid_scan_count=0,
        _invalid_odom_count=0,
        _trajectory_switch_count=0,
        _now_s=lambda: 7.01,
        _publish_supervised_output=lambda output: outputs.append(output),
        _publish_planner_evidence=evidence_publish,
        get_logger=lambda: SimpleNamespace(
            warning=lambda message, **kwargs: warnings.append(message)
        ),
    )

    def reject(stamp, received_at_s, *, validated_commit_ready):
        rejections.append(validated_commit_ready)
        return RhpNode._reject_control_decision(
            node,
            stamp,
            received_at_s,
            validated_commit_ready=validated_commit_ready,
        )

    node._reject_control_decision = reject
    node._publish_supervised_command = lambda now_s: (
        RhpNode._publish_supervised_command(node, now_s)
    )
    monkeypatch.setattr(
        rhp_node_module,
        "extract_current_scan_local_map",
        lambda frame, config: _local_map(),
    )
    monkeypatch.setattr(
        rhp_node_module,
        "certify_supervised_command_against_current_scan",
        lambda *args, **kwargs: 0.75,
    )
    monkeypatch.setattr(rhp_node_module.time, "monotonic", lambda: 10.01)
    return (
        node,
        pending,
        received_odom,
        outputs,
        warnings,
        rejections,
        invalidations,
    )


def test_path_publisher_failure_precedes_authorization_and_emits_only_braking(
    monkeypatch,
):
    evidence = []

    def fail_path(message):
        raise RuntimeError("path transport down")

    state = _process_test_node(
        monkeypatch,
        fail_path,
        lambda **kwargs: evidence.append(kwargs),
    )
    node, pending, received_odom, outputs, warnings, rejections, _ = state

    RhpNode._process_admitted_scan(node, pending, received_odom)

    assert [output.mode for output in outputs] == ["BRAKING"]
    assert evidence[0]["committed_valid"] is False
    assert evidence[0]["authorized"] is False
    assert evidence[0]["failure_reason"] == "path transport down"
    assert rejections == [True]
    assert any("path transport down" in warning for warning in warnings)


def test_command_certificate_failure_preserves_current_scan_validated_commit(
    monkeypatch,
):
    evidence = []
    paths = []
    state = _process_test_node(
        monkeypatch,
        lambda message: paths.append(message),
        lambda **kwargs: evidence.append(kwargs),
    )
    (
        node,
        pending,
        received_odom,
        outputs,
        warnings,
        rejections,
        invalidations,
    ) = state

    def reject_exact_command(*unused_arguments, **unused_keywords):
        raise ReferencePipelineError(
            "exact supervised command conflicts with current scan"
        )

    monkeypatch.setattr(
        rhp_node_module,
        "preview_and_certify_tracking_command",
        reject_exact_command,
    )

    RhpNode._process_admitted_scan(node, pending, received_odom)

    assert [output.mode for output in outputs] == ["BRAKING"]
    assert len(paths) == 1
    assert rejections == [True]
    assert invalidations == []
    assert evidence[0]["committed_valid"] is True
    assert evidence[0]["authorized"] is False
    assert "exact supervised command" in evidence[0]["failure_reason"]
    assert any("exact supervised command" in warning for warning in warnings)


def test_core_tracking_failure_preserves_current_scan_validated_commit(
    monkeypatch,
):
    evidence = []
    paths = []
    state = _process_test_node(
        monkeypatch,
        lambda message: paths.append(message),
        lambda **kwargs: evidence.append(kwargs),
    )
    (
        node,
        pending,
        received_odom,
        outputs,
        warnings,
        rejections,
        invalidations,
    ) = state
    safe_result = _successful_result()
    failed_tracking_result = replace(
        safe_result,
        success=False,
        command=None,
        reason="MPC prediction current-scan conflict",
    )
    assert controller_result_has_current_scan_validated_commit(
        failed_tracking_result, node._vehicle_contract
    )
    node._controller.step = lambda *args: failed_tracking_result

    RhpNode._process_admitted_scan(node, pending, received_odom)

    assert [output.mode for output in outputs] == ["BRAKING"]
    assert len(paths) == 1
    assert rejections == [True]
    assert invalidations == []
    assert evidence[0]["committed_valid"] is True
    assert evidence[0]["authorized"] is False
    assert "MPC prediction" in evidence[0]["failure_reason"]
    assert any("MPC prediction" in warning for warning in warnings)


def test_unvalidated_core_failure_cannot_retain_commit_geometry():
    safe_result = _successful_result()
    failed_tracking_result = replace(
        safe_result,
        success=False,
        command=None,
        current_scan_clearance_m=0.429,
        reason="forged unsafe tracking failure",
    )

    assert not controller_result_has_current_scan_validated_commit(
        failed_tracking_result, _contract()
    )


def test_evidence_publisher_failure_cannot_retract_published_tracking(
    monkeypatch,
):
    paths = []
    state = _process_test_node(
        monkeypatch,
        lambda message: paths.append(message),
        lambda **kwargs: None,
    )
    node, pending, received_odom, outputs, warnings, rejections, _ = state

    def fail_evidence_publish(message):
        raise RuntimeError("evidence transport down")

    node._debug_publisher = SimpleNamespace(publish=fail_evidence_publish)
    node._profiling_publisher = SimpleNamespace(publish=lambda message: None)
    node._publish_planner_evidence = lambda **kwargs: (
        RhpNode._publish_planner_evidence(node, **kwargs)
    )

    RhpNode._process_admitted_scan(node, pending, received_odom)

    assert len(paths) == 1
    assert [output.mode for output in outputs] == ["TRACKING"]
    assert node._supervisor.last_output.mode == "TRACKING"
    assert rejections == []
    assert any("evidence transport down" in warning for warning in warnings)


def test_rejected_frame_preserves_only_a_contract_validated_commit():
    invalidations = []
    rejections = []
    node = SimpleNamespace(
        _controller=SimpleNamespace(
            invalidate_commit=lambda: invalidations.append(True)
        ),
        _supervisor=SimpleNamespace(
            reject_scan=lambda stamp, received: rejections.append(
                (stamp, received)
            )
        ),
    )
    stamp = SourceStamp(7, 0)

    RhpNode._reject_control_decision(
        node, stamp, 7.0, validated_commit_ready=True
    )
    assert invalidations == []
    assert rejections == [(stamp, 7.0)]

    RhpNode._reject_control_decision(
        node, stamp, 7.1, validated_commit_ready=False
    )
    assert invalidations == [True]
    assert rejections[-1] == (stamp, 7.1)

    with pytest.raises(ValueError, match="must be bool"):
        RhpNode._reject_control_decision(
            node, stamp, 7.2, validated_commit_ready=1
        )


def test_fixed_and_adaptive_configs_differ_only_by_mode_and_are_installed(
    monkeypatch,
):
    with FIXED_CONFIG.open(encoding="utf-8") as stream:
        fixed = yaml.safe_load(stream)["vda_rhp_controller"]["ros__parameters"]
    with ADAPTIVE_CONFIG.open(encoding="utf-8") as stream:
        adaptive = yaml.safe_load(stream)["vda_rhp_controller"][
            "ros__parameters"
        ]
    assert fixed["mode"] == "fixed"
    assert adaptive["mode"] == "adaptive"
    assert {key: value for key, value in fixed.items() if key != "mode"} == {
        key: value for key, value in adaptive.items() if key != "mode"
    }
    assert fixed["maximum_speed_mps"] == 1.0
    assert fixed["turning_speed_ratio"] == pytest.approx(0.55)
    assert fixed["near_turn_speed_ratio"] == pytest.approx(0.80)
    assert fixed["curvature_turning_threshold_inv_m"] == pytest.approx(0.75)
    assert fixed["control_period_s"] == 0.125
    assert fixed["mpc_horizon_steps"] == 5
    assert fixed["maximum_local_horizon_m"] == pytest.approx(4.0)
    assert fixed["minimum_segments"] == 3
    assert fixed["minimum_remaining_distance_m"] == pytest.approx(0.35)
    assert fixed["boundary_position_half_window_points"] == 2
    assert fixed["boundary_tangent_half_window_points"] == 3
    assert fixed["mpc_sample_time_s"] == 0.125
    assert fixed["adaptive_eta"] == 0.35
    assert fixed["adaptive_consecutive_scans"] == 3
    assert fixed["adaptive_minimum_hold_time_s"] == 0.50
    assert fixed["adaptive_minimum_fresh_clearance_m"] == pytest.approx(0.53)
    assert fixed["adaptive_minimum_committed_progress"] == pytest.approx(0.30)
    assert fixed["maximum_odom_step_yaw_rad"] == 0.75
    assert fixed["maximum_odom_step_time_s"] == 1.5
    assert fixed["odom_position_tolerance_m"] == 0.10
    assert fixed["expected_scan_frame_id"] == "laser"
    assert fixed["use_sim_time"] is False
    # Runtime config cannot name a forbidden oracle dependency.  The node
    # declares this value from the canonical core constant and validates it
    # strictly before constructing the controller.
    assert "tracker_backend_identity" not in fixed

    setup_arguments = _load_setup_arguments(monkeypatch)
    assert (
        "vda_rhp_controller = vda_rhp_planner.rhp_node:main"
        in setup_arguments["entry_points"]["console_scripts"]
    )
    installed = {
        Path(filename).as_posix()
        for _, filenames in setup_arguments["data_files"]
        for filename in filenames
    }
    assert {"config/rhp_fixed.yaml", "config/rhp_adaptive.yaml"} <= installed


def test_adapter_is_python38_and_has_no_dynamic_subscription_or_drive_publish():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 8))
    constructor = inspect.getsource(RhpNode.__init__)

    assert constructor.count("create_subscription(") == 2
    assert "LaserScan, SCAN_TOPIC" in constructor
    assert "Odometry, ODOM_TOPIC" in constructor
    assert constructor.count("create_publisher(") == 4
    assert "AckermannDriveStamped, output_topic" in constructor
    assert "Path, COMMITTED_TRAJECTORY_TOPIC" in constructor
    assert "PlannerDebug, PLANNER_DEBUG_TOPIC" in constructor
    assert "PlannerProfiling, PLANNER_PROFILING_TOPIC" in constructor
    assert "create_client" not in source
    assert "message_filters" not in source
    assert isinstance(tree, ast.Module)


def _evidence_frame(
    result,
    *,
    authorized=True,
    deadline_missed=False,
    committed_valid=None,
):
    if committed_valid is None:
        committed_valid = authorized
    return PlannerEvidenceFrame(
        counters=EvidenceCounters(
            frame_sequence=17,
            dropped_scan_count=2,
            invalid_scan_count=1,
            invalid_odom_count=3,
            trajectory_switch_count=4,
        ),
        completed_at_s=7.05,
        started_monotonic_s=10.0,
        completed_monotonic_s=(10.125 if deadline_missed else 10.02),
        deadline_s=0.125,
        scan_stamp=SourceStamp(7, 0),
        odom_stamp=SourceStamp(7, 0),
        scan_received_at_s=7.01,
        odom_received_at_s=7.005,
        result=result,
        committed_valid=committed_valid,
        authorized=authorized,
        failure_reason="" if authorized else "forced rejection",
        deadline_missed=deadline_missed,
    )


def test_central_converter_publishes_complete_success_evidence():
    result = _successful_result(mode=ADAPTIVE_MODE)
    assert result.success, result.reason

    debug, profiling = planner_evidence_messages(
        _evidence_frame(result), _contract()
    )

    assert debug.method_variant == METHOD_VARIANT == "rhp_2025_functional"
    assert debug.tracker_backend == debug.TRACKER_OSQP_MPC
    assert debug.tracker_backend_identity == CONTROLLER_BACKEND_IDENTITY
    assert debug.candidate_total == debug.candidate_feasible == 1
    assert debug.committed_valid
    assert debug.trajectory_switched
    assert not debug.commit_reused
    assert debug.commit_reason == "initial"
    assert debug.minimum_clearance_m == pytest.approx(
        result.current_scan_clearance_m
    )
    assert debug.minimum_clearance_valid
    assert debug.tracking_error_valid
    assert debug.tracking_lateral_error_m == pytest.approx(
        result.tracking_lateral_error_m
    )
    assert debug.tracking_heading_error_rad == pytest.approx(
        result.tracking_heading_error_rad
    )
    assert debug.adaptive_enabled
    assert debug.mpc_attempted and debug.mpc_success
    assert debug.mpc_status == "solved"
    assert debug.command_speed_mps == pytest.approx(result.command.speed_mps)
    assert debug.trajectory_switch_count == 4
    assert (debug.header.stamp.sec, debug.header.stamp.nanosec) == (
        7,
        50_000_000,
    )

    assert profiling.frame_sequence == 17
    assert (profiling.scan_stamp.sec, profiling.scan_stamp.nanosec) == (7, 0)
    assert (profiling.odom_stamp.sec, profiling.odom_stamp.nanosec) == (7, 0)
    assert profiling.scan_age_ms == pytest.approx(50.0)
    assert profiling.odom_age_ms == pytest.approx(50.0)
    assert profiling.total_ms == pytest.approx(20.0)
    assert profiling.deadline_ms == pytest.approx(125.0)
    assert not profiling.deadline_missed
    assert profiling.dropped_scan_count == 2
    assert profiling.invalid_scan_count == 1
    assert profiling.invalid_odom_count == 3
    assert profiling.mpc_solve_ms == pytest.approx(
        1000.0 * result.mpc.solve_time_s
    )
    assert profiling.scan_stamp_valid
    assert profiling.odom_stamp_valid


def test_central_converter_marks_rejected_deadline_without_fake_measurements():
    debug, profiling = planner_evidence_messages(
        _evidence_frame(None, authorized=False, deadline_missed=True),
        _contract(),
    )

    assert debug.failure_reason == "forced rejection"
    assert debug.mode == debug.MODE_DEADLINE_FALLBACK
    assert debug.fallback and debug.emergency_brake
    assert not debug.committed_valid
    assert debug.candidate_total == debug.candidate_feasible == 0
    assert debug.command_speed_mps == 0.0
    assert not debug.minimum_clearance_valid
    assert not debug.tracking_error_valid
    assert debug.tracking_lateral_error_m == 0.0
    assert debug.tracking_heading_error_rad == 0.0
    assert not debug.mpc_attempted and not debug.mpc_success
    assert debug.mpc_status == "not_run"
    assert profiling.deadline_missed
    assert profiling.mpc_solve_ms == 0.0

    rejected_after_core = replace(
        _evidence_frame(
            _successful_result(),
            authorized=False,
            deadline_missed=True,
            committed_valid=True,
        ),
        failure_reason="completion deadline missed",
    )
    rejected_debug, _ = planner_evidence_messages(
        rejected_after_core, _contract()
    )
    assert rejected_debug.committed_valid
    assert rejected_debug.trajectory_switched
    assert rejected_debug.minimum_clearance_valid

    reused_result = replace(
        _successful_result(),
        commit=replace(
            _successful_result().commit,
            switched=False,
            reason="reused",
        ),
    )
    rejected_reuse_debug, _ = planner_evidence_messages(
        _evidence_frame(
            reused_result,
            authorized=False,
            committed_valid=True,
        ),
        _contract(),
    )
    assert rejected_reuse_debug.committed_valid
    assert rejected_reuse_debug.commit_reused


def test_mpc_internal_deadline_is_separate_from_whole_chain_deadline():
    successful = _successful_result()
    mpc_deadline_result = replace(
        successful,
        mpc=replace(successful.mpc, deadline_miss=True),
    )

    debug, profiling = planner_evidence_messages(
        _evidence_frame(mpc_deadline_result), _contract()
    )

    assert debug.mpc_deadline_missed
    assert not profiling.deadline_missed

    with pytest.raises(ValueError, match="deadline flag disagrees"):
        replace(
            _evidence_frame(successful),
            deadline_missed=True,
        )


def test_fresh_candidate_failure_with_safe_commit_reuse_is_not_fallback():
    successful = _successful_result()
    reused = replace(
        successful,
        candidate=replace(
            successful.candidate,
            feasible=False,
            reason="fresh QP infeasible",
        ),
        commit=replace(
            successful.commit,
            switched=False,
            reason="reused",
        ),
        reason="candidate_fallback",
    )

    debug, _ = planner_evidence_messages(_evidence_frame(reused), _contract())

    assert debug.candidate_total == 1
    assert debug.candidate_feasible == 0
    assert debug.committed_valid
    assert debug.commit_reused
    assert not debug.fallback
    assert not debug.emergency_brake


def test_safe_prefix_candidate_is_audited_as_visibility_limited():
    successful = _successful_result()
    visibility_limited = replace(
        successful,
        trajectory=_terminal_stop_trajectory(successful.trajectory),
        candidate=replace(
            successful.candidate,
            safe_prefix_applied=True,
        ),
    )

    debug, _ = planner_evidence_messages(
        _evidence_frame(visibility_limited), _contract()
    )

    assert debug.mode == debug.MODE_VISIBILITY_LIMITED
    assert debug.candidate_feasible == 1
    assert debug.committed_valid
    assert not debug.fallback
    assert not debug.emergency_brake


def test_visibility_mode_follows_authorized_commit_not_fresh_candidate():
    successful = _successful_result()
    reused_full = replace(
        successful,
        candidate=replace(
            successful.candidate,
            safe_prefix_applied=True,
        ),
        commit=replace(
            successful.commit,
            switched=False,
            reason="reused",
        ),
    )
    reused_terminal = replace(
        successful,
        trajectory=_terminal_stop_trajectory(successful.trajectory),
        candidate=replace(
            successful.candidate,
            safe_prefix_applied=False,
        ),
        commit=replace(
            successful.commit,
            switched=False,
            reason="reused",
        ),
    )

    full_debug, _ = planner_evidence_messages(
        _evidence_frame(reused_full), _contract()
    )
    terminal_debug, _ = planner_evidence_messages(
        _evidence_frame(reused_terminal), _contract()
    )

    assert full_debug.mode == full_debug.MODE_NORMAL
    assert terminal_debug.mode == terminal_debug.MODE_VISIBILITY_LIMITED


def test_switched_commit_remaining_uses_new_trajectory_projection():
    successful = _successful_result()
    switched = replace(
        successful,
        commit=replace(
            successful.commit,
            switched=True,
            reason="exhausted",
            progress=0.75,
        ),
    )

    debug, _ = planner_evidence_messages(
        _evidence_frame(switched), _contract()
    )

    expected_remaining_m = (
        switched.trajectory.samples[-1].s_m
        - switched.trajectory.samples[0].s_m
    )
    assert debug.committed_remaining_m == pytest.approx(
        expected_remaining_m
    )
    assert debug.trusted_horizon_m == pytest.approx(expected_remaining_m)


def test_converter_explicitly_invalidates_missing_source_stamps_and_ages():
    frame = replace(
        _evidence_frame(None, authorized=False),
        scan_stamp=None,
        odom_stamp=None,
        scan_received_at_s=None,
        odom_received_at_s=None,
    )
    _, profiling = planner_evidence_messages(frame, _contract())

    assert not profiling.scan_stamp_valid
    assert not profiling.odom_stamp_valid
    assert (profiling.scan_stamp.sec, profiling.scan_stamp.nanosec) == (0, 0)
    assert (profiling.odom_stamp.sec, profiling.odom_stamp.nanosec) == (0, 0)
    assert profiling.scan_age_ms == 0.0
    assert profiling.odom_age_ms == 0.0


def test_converter_source_assigns_every_serialized_payload_field():
    conversion_source = inspect.getsource(planner_evidence_messages)
    from vda_rhp_msgs.msg import PlannerDebug, PlannerProfiling

    for prefix, message_type in (
        ("debug", PlannerDebug),
        ("profiling", PlannerProfiling),
    ):
        for field_name in message_type.get_fields_and_field_types():
            if field_name == "header":
                continue
            assignment = "{}.{} =".format(prefix, field_name)
            stamped_assignment = "_assign_source_stamp({}.{}".format(
                prefix, field_name
            )
            assert (
                assignment in conversion_source
                or stamped_assignment in conversion_source
            )
