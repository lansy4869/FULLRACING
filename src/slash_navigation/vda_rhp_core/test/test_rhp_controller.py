import ast
import math
from pathlib import Path

import pytest

import vda_rhp_core.reference_pipeline as reference_pipeline_module
import vda_rhp_core.rhp_controller as rhp_controller_module
from vda_rhp_core.adaptive_handoff import AdaptiveHandoffConfig
from vda_rhp_core.ltv_mpc import (
    MpcCommand,
    MpcConfig,
    MpcPredictionState,
    MpcResult,
    TrackingState,
    ValidatedTrackingReference,
)
from vda_rhp_core.models import (
    Point2D,
    Trajectory,
    TrajectorySample,
    VehicleState,
)
from vda_rhp_core.reference_pipeline import ReferencePipelineConfig
from vda_rhp_core.rhp_controller import (
    ADAPTIVE_MODE,
    FIXED_MODE,
    RhpController,
    _certified_braking_backup_prediction,
    _low_speed_heading_recovery_steering,
    _tracking_errors_at_vehicle_origin,
    certify_supervised_command_against_current_scan,
)
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment
from vda_rhp_core.se2 import OdomPose2D
from vda_rhp_core.vehicle_contract import make_vehicle_contract


def _contract():
    return make_vehicle_contract(
        length_m=0.50,
        width_m=0.29,
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        lidar_dist_m=0.12,
    )


def _controller(mode=FIXED_MODE, adaptive_config=None, mpc_config=None):
    if adaptive_config is None:
        adaptive_config = AdaptiveHandoffConfig(
            eta=0.25,
            consecutive_scans=2,
            minimum_hold_time_s=0.0,
            sample_spacing_m=0.25,
            minimum_overlap_m=0.8,
            minimum_sample_count=4,
        )
    if mpc_config is None:
        mpc_config = MpcConfig()
    return RhpController(
        _contract(),
        ReferencePipelineConfig(maximum_speed_mps=1.0),
        mpc_config,
        mode=mode,
        adaptive_config=adaptive_config,
    )


def _local_map(
    stamp_s,
    *,
    count=30,
    center_y_m=0.0,
    half_width_m=1.0,
    frame_id="base_link",
    forward_obstacle_points=(),
):
    segments = []
    for index in range(count):
        center_y = (
            float(center_y_m(index))
            if callable(center_y_m)
            else float(center_y_m)
        )
        segments.append(
            LocalMapSegment(
                s_m=index * 0.25,
                center=Point2D(index * 0.25, center_y),
                left_boundary=Point2D(
                    index * 0.25, center_y + half_width_m
                ),
                right_boundary=Point2D(
                    index * 0.25, center_y - half_width_m
                ),
                left_width_m=half_width_m,
                right_width_m=half_width_m,
            )
        )
    return CurrentScanLocalMap(
        tuple(segments),
        True,
        True,
        stamp_s,
        frame_id,
        tuple(forward_obstacle_points),
    )


def _pose(stamp_s, x_m=0.0, y_m=0.0, yaw_rad=0.0):
    return OdomPose2D(x_m, y_m, yaw_rad, stamp_s)


def _vehicle(speed_mps=0.5):
    return VehicleState(speed_mps, 0.0, 0.0)


def _shifted_center(index):
    return 0.25 * min(1.0, index / 2.0)


def _short_straight_trajectory(length_m):
    return Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, 0.0, 0.2),
            TrajectorySample(
                0.5 * length_m,
                0.5 * length_m,
                0.0,
                0.0,
                0.0,
                0.2,
            ),
            TrajectorySample(
                length_m, length_m, 0.0, 0.0, 0.0, 0.0
            ),
        ),
        minimum_clearance_m=0.855,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )


def test_fixed_controller_initial_commit_returns_audited_mpc_command():
    result = _controller().step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )

    assert result.success, result.reason
    assert result.command is not None
    assert result.trajectory is not None
    assert result.trajectory.frame_id == "base_link"
    assert result.trajectory.reference_stamp_s == pytest.approx(1.0)
    assert result.trajectory.samples[-1].speed_mps > 0.0
    assert result.command.speed_mps <= 1.0
    assert result.candidate.feasible
    assert result.candidate.section == "long_straight"
    assert result.candidate.point_count == 30
    assert result.candidate.minimum_clearance_m >= 0.43
    assert result.commit.available
    assert result.commit.switched
    assert result.commit.reason == "initial"
    assert not result.adaptive.enabled
    assert result.adaptive.reason == "disabled"
    assert result.mpc.attempted and result.mpc.success
    assert result.mpc.section == "long_straight"
    assert result.solve_time_s == result.mpc.solve_time_s
    assert result.section == "long_straight"
    assert result.reason == "ok"
    assert result.current_scan_clearance_m >= 0.43
    assert result.tracking_error_valid
    assert math.isfinite(result.tracking_lateral_error_m)
    assert math.isfinite(result.tracking_heading_error_rad)


def test_tracking_error_is_a_signed_projection_in_current_base_link():
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, -1.0, 0.2, 0.0, 0.0, 0.5),
            TrajectorySample(2.0, 1.0, 0.2, 0.0, 0.0, 0.5),
            TrajectorySample(3.0, 2.0, 0.2, 0.0, 0.0, 0.5),
        ),
        minimum_clearance_m=0.5,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    lateral_m, heading_rad = _tracking_errors_at_vehicle_origin(trajectory)

    assert lateral_m == pytest.approx(-0.2)
    assert heading_rad == pytest.approx(0.0)


def test_low_speed_heading_recovery_uses_visible_path_bearing_and_limits():
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, 0.0, 0.15),
            TrajectorySample(0.36, 0.3, -0.2, -0.4, -0.9, 0.15),
            TrajectorySample(0.64, 0.5, -0.4, -0.7, -0.9, 0.0),
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    steering_rad = _low_speed_heading_recovery_steering(
        trajectory, _contract(), 0.75, 0.0, None
    )

    assert steering_rad == pytest.approx(_contract().s_min)


def test_low_speed_heading_recovery_ignores_small_visible_bearing():
    assert (
        _low_speed_heading_recovery_steering(
            _short_straight_trajectory(1.0),
            _contract(),
            0.75,
            0.0,
            None,
        )
        is None
    )


@pytest.mark.parametrize(
    "bearing_rad,expected",
    ((0.14, None), (0.16, "positive"), (-0.16, "negative")),
)
def test_low_speed_heading_recovery_has_reproducible_bearing_gate(
    bearing_rad, expected
):
    direction_x = math.cos(bearing_rad)
    direction_y = math.sin(bearing_rad)
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, bearing_rad, 0.0, 0.15),
            TrajectorySample(
                0.4,
                0.4 * direction_x,
                0.4 * direction_y,
                bearing_rad,
                0.9,
                0.15,
            ),
            TrajectorySample(
                0.8,
                0.8 * direction_x,
                0.8 * direction_y,
                bearing_rad,
                0.9,
                0.0,
            ),
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    steering_rad = _low_speed_heading_recovery_steering(
        trajectory, _contract(), 0.75, 0.0, None
    )

    if expected is None:
        assert steering_rad is None
    elif expected == "positive":
        assert steering_rad > 0.0
    else:
        assert steering_rad < 0.0


def test_low_speed_heading_recovery_ignores_broad_visible_bend():
    bearing_rad = 0.30
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, 0.74, 0.15),
            TrajectorySample(0.4, 0.38, 0.12, bearing_rad, 0.74, 0.15),
            TrajectorySample(0.8, 0.76, 0.24, bearing_rad, 0.74, 0.0),
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    assert (
        _low_speed_heading_recovery_steering(
            trajectory, _contract(), 0.75, 0.0, None
        )
        is None
    )

    steering_rad = _low_speed_heading_recovery_steering(
        trajectory, _contract(), 0.75, 0.31, None
    )
    assert steering_rad is not None
    assert steering_rad > 0.0

    continued_steering_rad = _low_speed_heading_recovery_steering(
        trajectory, _contract(), 0.75, 0.0, 0.20
    )
    assert continued_steering_rad is not None
    assert continued_steering_rad > 0.0


def test_heading_recovery_adds_same_direction_curvature_feedforward():
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, -0.2, 0.15),
            TrajectorySample(0.4, 0.39, -0.08, -0.2, -1.15, 0.15),
            TrajectorySample(0.8, 0.75, -0.25, -0.5, 1.4, 0.0),
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    steering_rad = _low_speed_heading_recovery_steering(
        trajectory, _contract(), 0.75, 0.0, None
    )

    # The stronger opposite-sign S-bend sample must be ignored.  The current
    # turn's -1.15 1/m curvature supplies the anticipatory feedforward.
    assert steering_rad == pytest.approx(
        math.atan(_contract().wheelbase_m * -1.15)
    )


def test_heading_recovery_rejects_opposed_bearing_and_target_heading():
    """Replay the ambiguous transition that displaced lap run v33."""

    points = (
        (-0.207, -0.001, 0.161),
        (0.470, 0.109, -0.203),
        (0.749, -0.069, -0.645),
        (0.965, -0.260, -0.790),
    )
    stations_m = [0.0]
    for start, end in zip(points, points[1:]):
        stations_m.append(
            stations_m[-1]
            + math.hypot(end[0] - start[0], end[1] - start[1])
        )
    trajectory = Trajectory(
        tuple(
            TrajectorySample(
                station_m,
                x_m,
                y_m,
                yaw_rad,
                -1.39,
                0.15,
            )
            for station_m, (x_m, y_m, yaw_rad) in zip(
                stations_m, points
            )
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    assert math.atan2(points[1][1], points[1][0]) > 0.15
    assert points[1][2] < -0.15
    assert (
        _low_speed_heading_recovery_steering(
            trajectory, _contract(), 0.75, 0.0, 0.322
        )
        is None
    )


def test_heading_recovery_latches_strongest_same_direction_target():
    controller = _controller()

    assert controller._select_heading_recovery_steering(-0.25) == -0.25
    assert controller._select_heading_recovery_steering(-0.15) == -0.25
    assert controller._select_heading_recovery_steering(-0.35) == -0.35
    assert controller._select_heading_recovery_steering(0.05) == -0.35
    assert controller._select_heading_recovery_steering(0.20) == 0.0
    assert controller._heading_recovery_direction_pending
    assert controller._select_heading_recovery_steering(0.20) == 0.0
    assert controller._heading_recovery_direction_pending
    assert controller._select_heading_recovery_steering(0.20) == 0.20
    assert not controller._heading_recovery_direction_pending
    assert controller._select_heading_recovery_steering(None) is None
    assert controller._heading_recovery_steering_rad is None
    assert controller._heading_recovery_opposite_count == 0
    assert not controller._heading_recovery_direction_pending


def test_pending_heading_reversal_stays_stopped_at_neutral(monkeypatch):
    controller = _controller()
    controller._heading_recovery_steering_rad = -0.35
    controller._tracker = _StaticTracker(_successful_mpc(0.16))
    monkeypatch.setattr(
        rhp_controller_module,
        "_low_speed_heading_recovery_steering",
        lambda unused_trajectory, unused_contract, unused_threshold,
        unused_error, unused_active: 0.20,
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.0, 0.0),
        1.0,
    )

    assert result.success, result.reason
    assert controller._heading_recovery_direction_pending
    assert result.command == MpcCommand(0.0, 0.0)
    assert result.mpc.status == "solved_heading_presteer_certified"


def test_active_heading_recovery_survives_too_short_terminal_prefix():
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            TrajectorySample(0.1, 0.1, -0.01, -0.1, -1.0, 0.0),
            TrajectorySample(0.18, 0.18, -0.02, -0.2, -1.0, 0.0),
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    assert (
        _low_speed_heading_recovery_steering(
            trajectory, _contract(), 0.75, 0.0, -0.30
        )
        == -0.30
    )
    assert (
        _low_speed_heading_recovery_steering(
            trajectory, _contract(), 0.75, 0.0, None
        )
        is None
    )


def test_active_heading_recovery_releases_target_behind_vehicle():
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            TrajectorySample(0.4, -0.1, 0.39, 1.8, 1.0, 0.0),
            TrajectorySample(0.8, -0.4, 0.4, 2.8, 1.0, 0.0),
        ),
        minimum_clearance_m=0.50,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )

    assert (
        _low_speed_heading_recovery_steering(
            trajectory, _contract(), 0.75, 0.4, 0.30
        )
        is None
    )


def test_fixed_controller_reuses_commit_and_validates_it_at_current_odom_stamp():
    controller = _controller()
    first = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )
    assert first.success
    real_tracker = controller._tracker

    class CapturingTracker:
        def __init__(self):
            self.reference = None

        def track(self, state, reference, now_s):
            self.reference = reference
            return real_tracker.track(state, reference, now_s)

    capturing = CapturingTracker()
    controller._tracker = capturing
    second = controller.step(
        _local_map(1.1), _pose(1.1, x_m=0.2), _vehicle(), 1.1
    )

    assert second.success, second.reason
    assert second.commit.reason == "reused"
    assert not second.commit.switched
    assert isinstance(capturing.reference, ValidatedTrackingReference)
    assert capturing.reference.validation_stamp_s == pytest.approx(1.1)
    assert capturing.reference.trajectory.reference_stamp_s == pytest.approx(1.0)


def test_visibility_limited_terminal_prefix_preempts_old_commit(monkeypatch):
    controller = _controller()
    original_measure_minimum_clearance = (
        reference_pipeline_module._measure_minimum_clearance
    )
    first = controller.step(
        _local_map(1.0, count=3), _pose(1.0), _vehicle(0.2), 1.0
    )
    assert first.success, first.reason
    assert first.trajectory.samples[-1].speed_mps > 0.0

    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        lambda trajectory, *unused_arguments: (
            0.42
            if trajectory.samples[-1].s_m >= 0.50 - 1.0e-9
            else 0.50
        ),
    )
    limited = controller.step(
        _local_map(1.1, count=3),
        _pose(1.1, x_m=0.08),
        _vehicle(0.2),
        1.1,
    )

    assert limited.success, limited.reason
    assert limited.candidate.safe_prefix_applied
    assert limited.commit.switched
    assert limited.commit.reason == "visibility"
    assert limited.trajectory.samples[-1].speed_mps == 0.0

    monkeypatch.setattr(
        reference_pipeline_module,
        "_measure_minimum_clearance",
        original_measure_minimum_clearance,
    )
    recovered = controller.step(
        _local_map(1.2, count=3),
        _pose(1.2, x_m=0.12),
        _vehicle(0.2),
        1.2,
    )

    assert recovered.success, recovered.reason
    assert recovered.commit.switched
    assert recovered.commit.reason == "recovery"
    assert recovered.trajectory.samples[-1].speed_mps > 0.0


@pytest.mark.parametrize(
    "x_m,y_m,expected_reason",
    (
        (2.36, 0.0, "progress"),
        (0.0, 2.5001, "displacement"),
    ),
)
def test_paper_progress_and_displacement_commits_remain_mandatory(
    x_m, y_m, expected_reason
):
    controller = _controller(mode=ADAPTIVE_MODE)
    assert controller.step(
        _local_map(1.0, center_y_m=_shifted_center),
        _pose(1.0),
        _vehicle(),
        1.0,
    ).success

    decision = controller.step(
        _local_map(2.0, center_y_m=0.0),
        _pose(2.0, x_m=x_m, y_m=y_m),
        _vehicle(),
        2.0,
    )

    assert decision.success, decision.reason
    assert decision.commit.switched
    assert decision.commit.reason == expected_reason
    assert decision.adaptive.enabled
    assert not decision.adaptive.evaluated
    assert decision.adaptive.reason == "baseline_{}".format(expected_reason)


def test_adaptive_gate_commits_early_only_after_k_consistent_scans():
    controller = _controller(mode=ADAPTIVE_MODE)
    initial = controller.step(
        _local_map(1.0, count=10, center_y_m=_shifted_center),
        _pose(1.0),
        _vehicle(),
        1.0,
    )
    pending = controller.step(
        _local_map(1.1, count=10, center_y_m=0.0),
        _pose(1.1, x_m=0.4),
        _vehicle(),
        1.1,
    )
    still_early = controller.step(
        _local_map(1.2, count=10, center_y_m=0.0),
        _pose(1.2, x_m=0.5),
        _vehicle(),
        1.2,
    )
    triggered = controller.step(
        _local_map(1.3, count=10, center_y_m=0.0),
        _pose(1.3, x_m=0.68),
        _vehicle(),
        1.3,
    )

    assert initial.commit.reason == "initial"
    assert pending.success, pending.reason
    assert pending.commit.reason == "reused"
    assert pending.adaptive.reason == "minimum_progress"
    assert pending.adaptive.consecutive == 1
    assert not pending.adaptive.triggered
    assert still_early.success, still_early.reason
    assert still_early.adaptive.reason == "minimum_progress"
    assert still_early.adaptive.consecutive == 1
    assert not still_early.commit.switched
    assert triggered.success, triggered.reason
    assert triggered.adaptive.triggered
    assert triggered.adaptive.reason == "triggered"
    assert triggered.adaptive.consecutive == 2
    assert triggered.commit.switched
    assert triggered.commit.reason == "adaptive"
    assert triggered.commit.progress < 0.325
    assert triggered.commit.displacement_m < 2.5
    assert triggered.adaptive.e_cons is not None
    assert triggered.adaptive.e_cons > 0.25
    assert triggered.commit.position_discontinuity_m > 0.0


def test_adaptive_minimum_hold_delays_otherwise_eligible_early_commit():
    config = AdaptiveHandoffConfig(
        eta=0.25,
        consecutive_scans=1,
        minimum_hold_time_s=0.5,
        sample_spacing_m=0.25,
        minimum_overlap_m=0.8,
        minimum_sample_count=4,
        minimum_committed_progress=0.0,
    )
    controller = _controller(ADAPTIVE_MODE, config)
    controller.step(
        _local_map(1.0, count=10, center_y_m=_shifted_center),
        _pose(1.0),
        _vehicle(),
        1.0,
    )

    held = controller.step(
        _local_map(1.4, count=10), _pose(1.4), _vehicle(), 1.4
    )
    released = controller.step(
        _local_map(1.5, count=10), _pose(1.5), _vehicle(), 1.5
    )

    assert held.success
    assert held.adaptive.reason == "minimum_hold"
    assert not held.adaptive.hold_satisfied
    assert not held.commit.switched
    assert released.success
    assert released.adaptive.triggered
    assert released.commit.reason == "adaptive"


def test_candidate_clearance_failure_revokes_conflicting_adaptive_commit():
    controller = _controller(mode=ADAPTIVE_MODE)
    controller.step(
        _local_map(1.0, count=10, center_y_m=_shifted_center),
        _pose(1.0),
        _vehicle(),
        1.0,
    )
    pending = controller.step(
        _local_map(1.1, count=10), _pose(1.1), _vehicle(), 1.1
    )
    failed_fresh = controller.step(
        _local_map(1.2, count=10, half_width_m=0.50),
        _pose(1.2),
        _vehicle(),
        1.2,
    )
    restarted = controller.step(
        _local_map(1.3, count=10), _pose(1.3), _vehicle(), 1.3
    )

    assert pending.adaptive.consecutive == 1
    assert not failed_fresh.success
    assert failed_fresh.command is None
    assert not failed_fresh.candidate.feasible
    assert "clearance" in failed_fresh.candidate.reason
    assert failed_fresh.commit.reason == "fallback"
    assert not failed_fresh.commit.available
    assert failed_fresh.adaptive.reason == "fresh_infeasible"
    assert failed_fresh.adaptive.consecutive == 0
    assert "current-scan conflict" in failed_fresh.reason
    assert restarted.commit.reason == "initial"
    assert restarted.adaptive.reason == "baseline_initial"
    assert restarted.adaptive.consecutive == 0


def test_initial_clearance_failure_has_no_commit_and_no_command():
    result = _controller().step(
        _local_map(1.0, half_width_m=0.50),
        _pose(1.0),
        _vehicle(),
        1.0,
    )

    assert not result.success
    assert result.command is None
    assert result.trajectory is None
    assert not result.candidate.feasible
    assert "clearance" in result.candidate.reason
    assert not result.commit.available
    assert not result.mpc.attempted
    assert result.reason == "no usable committed reference"


def test_new_raw_scan_obstacle_revokes_reused_commit_before_mpc():
    controller = _controller()
    initial = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )
    assert initial.success

    conflict = controller.step(
        _local_map(
            1.1,
            forward_obstacle_points=(Point2D(1.0, 0.0),),
        ),
        _pose(1.1),
        _vehicle(),
        1.1,
    )

    assert not conflict.success
    assert conflict.command is None
    assert conflict.trajectory is None
    assert not conflict.candidate.feasible
    assert not conflict.commit.available
    assert not conflict.mpc.attempted
    assert "current-scan conflict" in conflict.reason
    assert not controller.has_commit

    recovered = controller.step(
        _local_map(1.2), _pose(1.2), _vehicle(), 1.2
    )
    assert recovered.success, recovered.reason
    assert recovered.commit.switched
    assert recovered.commit.reason == "initial"


def test_stale_current_odom_validation_stamp_rejects_mpc_command():
    controller = _controller(
        mpc_config=MpcConfig(maximum_reference_age_s=0.5)
    )
    assert controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    ).success

    stale = controller.step(
        _local_map(1.1), _pose(1.1, x_m=0.1), _vehicle(), 2.0
    )

    assert not stale.success
    assert stale.command is None
    assert stale.commit.available
    assert stale.mpc.attempted
    assert not stale.mpc.success
    assert "stale" in stale.reason


def test_discontinuous_odometry_invalidates_commit_before_tracking():
    controller = _controller()
    assert controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    ).success

    discontinuous = controller.step(
        _local_map(2.0), _pose(2.0, x_m=3.1), _vehicle(), 2.0
    )

    assert not discontinuous.success
    assert discontinuous.command is None
    assert not discontinuous.commit.available
    assert discontinuous.commit.reason == "fallback"
    assert not discontinuous.mpc.attempted


def test_contract_speed_bound_rejects_short_dt_odom_jump_below_distance_cap():
    controller = _controller()
    assert controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    ).success

    jump = controller.step(
        _local_map(1.01),
        _pose(1.01, x_m=2.9),
        _vehicle(),
        1.01,
    )

    assert not jump.success
    assert jump.command is None
    assert not jump.commit.available
    assert not controller.has_commit


def test_contract_yaw_rate_bound_rejects_short_dt_jump_before_mpc():
    controller = _controller()
    assert controller.step(
        _local_map(1.0, count=5, half_width_m=1.3),
        _pose(1.0),
        _vehicle(),
        1.0,
    ).success

    jump = controller.step(
        _local_map(1.01, count=5, half_width_m=1.3),
        _pose(1.01, yaw_rad=0.5),
        _vehicle(),
        1.01,
    )

    assert not jump.success
    assert jump.command is None
    assert not jump.commit.available
    assert jump.commit.reason == "fallback"
    assert not jump.mpc.attempted
    assert not controller.has_commit


def test_external_invalidation_clears_commit_and_odom_transport_state():
    controller = _controller()
    assert controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    ).success
    assert controller.has_commit

    controller.invalidate_commit()

    assert not controller.has_commit
    recovered = controller.step(
        _local_map(1.01),
        _pose(1.01, x_m=20.0),
        _vehicle(),
        1.01,
    )
    assert recovered.success, recovered.reason
    assert recovered.commit.reason == "initial"


def test_tracking_state_input_is_supported():
    result = _controller().step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.5, 0.0),
        1.0,
    )

    assert result.success, result.reason
    assert result.command is not None


def test_tracking_state_cannot_relabel_an_odom_pose_as_base_link_error():
    result = _controller().step(
        _local_map(1.0),
        _pose(1.0, x_m=3.0),
        TrackingState(3.0, 0.0, 0.0, 0.5, 0.0),
        1.0,
    )

    assert not result.success
    assert result.command is None
    assert "base_link origin" in result.reason


class _StaticTracker:
    def __init__(self, result):
        self._result = result

    def track(self, state, reference, now_s):
        return self._result


class _RaisingTracker:
    def track(self, state, reference, now_s):
        raise RuntimeError("forced tracker exception")


def _failed_mpc(deadline_miss=False):
    return MpcResult(
        success=False,
        command=None,
        status="deadline_miss" if deadline_miss else "solver_error",
        failure_reason=(
            "MPC solver deadline missed" if deadline_miss else "forced failure"
        ),
        solve_time_s=0.101 if deadline_miss else 0.001,
        deadline_miss=deadline_miss,
        workspace_reused=False,
        section="long_straight",
        prediction=(),
    )


def _successful_mpc(speed_mps):
    prediction = tuple(MpcPredictionState(0.0, 0.0, 0.0) for _ in range(6))
    return MpcResult(
        success=True,
        command=MpcCommand(speed_mps, 0.0),
        status="solved",
        failure_reason="",
        solve_time_s=0.001,
        deadline_miss=False,
        workspace_reused=False,
        section="long_straight",
        prediction=prediction,
    )


@pytest.mark.parametrize("speed_mps", (0.0, 0.55))
def test_large_heading_error_first_returns_rate_bounded_certified_presteer(
    monkeypatch, speed_mps
):
    controller = _controller()
    controller._tracker = _StaticTracker(_successful_mpc(0.16))
    monkeypatch.setattr(
        rhp_controller_module,
        "_low_speed_heading_recovery_steering",
        lambda unused_trajectory, contract, unused_threshold, unused_error,
        unused_active: (
            contract.s_min
        ),
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, speed_mps, 0.0),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == MpcCommand(0.0, -0.175)
    assert result.current_scan_clearance_m >= 0.43
    assert result.mpc.status == "solved_heading_presteer_certified"
    assert result.reason == "clearance_filtered_heading_presteer"


def test_prepared_large_heading_error_returns_certified_crawl(monkeypatch):
    controller = _controller()
    forged = _successful_mpc(0.16)
    object.__setattr__(forged.command, "steering_rad", _contract().s_min)
    controller._tracker = _StaticTracker(forged)
    monkeypatch.setattr(
        rhp_controller_module,
        "_low_speed_heading_recovery_steering",
        lambda unused_trajectory, contract, unused_threshold, unused_error,
        unused_active: (
            contract.s_min
        ),
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.0, _contract().s_min),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == MpcCommand(0.15, _contract().s_min)
    assert result.current_scan_clearance_m >= 0.43
    assert result.mpc.status == "solved_heading_crawl_certified"
    assert result.reason == "clearance_filtered_heading_crawl"


def test_large_heading_error_selects_largest_halved_certified_crawl(
    monkeypatch,
):
    controller = _controller()
    forged = _successful_mpc(0.16)
    object.__setattr__(forged.command, "steering_rad", _contract().s_min)
    controller._tracker = _StaticTracker(forged)
    monkeypatch.setattr(
        rhp_controller_module,
        "_low_speed_heading_recovery_steering",
        lambda unused_trajectory, contract, unused_threshold, unused_error,
        unused_active: (
            contract.s_min
        ),
    )
    monkeypatch.setattr(
        rhp_controller_module,
        "validate_predicted_poses_against_current_scan",
        _reject_rollouts_longer_than(0.03),
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.0, _contract().s_min),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == MpcCommand(0.075, _contract().s_min)
    assert result.current_scan_clearance_m == pytest.approx(0.431)
    assert result.mpc.status == "solved_heading_crawl_certified"
    assert result.reason == "clearance_filtered_heading_crawl"


def test_mpc_steering_alone_cannot_trigger_heading_recovery():
    forged = _successful_mpc(0.55)
    object.__setattr__(forged.command, "steering_rad", 0.215)
    controller = _controller()
    controller._tracker = _StaticTracker(forged)

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.55, 0.05),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == forged.command
    assert result.current_scan_clearance_m >= 0.43
    assert result.mpc.status == "solved"
    assert result.reason == "ok"


def test_large_heading_error_does_not_override_above_recovery_speed(
    monkeypatch,
):
    controller = _controller()
    controller._tracker = _StaticTracker(_successful_mpc(0.61))
    monkeypatch.setattr(
        rhp_controller_module,
        "_low_speed_heading_recovery_steering",
        lambda unused_trajectory, contract, unused_threshold, unused_error,
        unused_active: (
            contract.s_min
        ),
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.61, 0.0),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == MpcCommand(0.61, 0.0)
    assert result.reason == "ok"


@pytest.mark.parametrize("mpc_result", (_failed_mpc(), _failed_mpc(True)))
def test_mpc_failure_or_timeout_never_exposes_a_command(mpc_result):
    controller = _controller()
    controller._tracker = _StaticTracker(mpc_result)

    result = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )

    assert not result.success
    assert result.command is None
    assert result.mpc.attempted
    assert result.trajectory is not None
    assert not result.mpc.success
    assert result.mpc.deadline_miss is mpc_result.deadline_miss
    assert result.solve_time_s == pytest.approx(mpc_result.solve_time_s)
    assert result.current_scan_clearance_m is not None
    assert result.tracking_error_valid


def test_unexpected_tracker_exception_is_also_fail_closed():
    controller = _controller()
    controller._tracker = _RaisingTracker()

    result = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )

    assert not result.success
    assert result.command is None
    assert not result.mpc.attempted
    assert "forced tracker exception" in result.reason


def test_nonfinite_tracker_command_is_rejected_even_if_result_claims_success():
    forged = _successful_mpc(0.5)
    object.__setattr__(forged.command, "speed_mps", math.nan)
    controller = _controller()
    controller._tracker = _StaticTracker(forged)

    result = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )

    assert not result.success
    assert result.command is None
    assert "finite" in result.reason


def test_prediction_conflict_uses_exactly_validated_braking_backup():
    forged = _successful_mpc(0.5)
    object.__setattr__(
        forged,
        "prediction",
        (
            MpcPredictionState(0.0, 0.0, 0.0),
            MpcPredictionState(0.0, 0.0, 0.20),
        ),
    )
    controller = _controller()
    controller._tracker = _StaticTracker(forged)

    result = controller.step(
        _local_map(1.0, count=8, half_width_m=0.575002),
        _pose(1.0),
        _vehicle(),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == forged.command
    assert result.mpc.attempted
    assert result.mpc.success
    assert result.mpc.status == "solved_backup_certified"
    assert result.trajectory is not None
    assert result.current_scan_clearance_m >= 0.43
    assert result.reason == "clearance_filtered_backup"


def test_prediction_conflict_without_safe_braking_backup_has_no_command():
    forged = _successful_mpc(0.5)
    object.__setattr__(forged.command, "steering_rad", 0.175)
    object.__setattr__(
        forged,
        "prediction",
        (
            MpcPredictionState(0.0, 0.0, 0.0),
            MpcPredictionState(0.0, 0.0, 0.20),
        ),
    )
    controller = _controller()
    controller._tracker = _StaticTracker(forged)

    result = controller.step(
        _local_map(1.0, count=8, half_width_m=0.575002),
        _pose(1.0),
        _vehicle(),
        1.0,
    )

    assert not result.success
    assert result.command is None
    assert result.mpc.attempted
    assert result.mpc.success
    assert result.mpc.status == "solved"
    assert result.trajectory is not None
    assert result.current_scan_clearance_m >= 0.43
    assert "MPC prediction current-scan conflict" in result.reason
    assert "braking backup unavailable" in result.reason


def _reject_rollouts_longer_than(maximum_extent_m):
    def validate(
        poses,
        unused_local_map,
        unused_contract,
        unused_clearance_context=None,
    ):
        maximum_extent = max(
            math.hypot(float(pose[0]), float(pose[1]))
            for pose in poses
        )
        if maximum_extent > maximum_extent_m + 1.0e-12:
            raise ValueError("forced current-scan rollout conflict")
        return 0.431

    return validate


def test_stationary_conflict_returns_rate_bounded_certified_presteer(
    monkeypatch,
):
    forged = _successful_mpc(0.16)
    object.__setattr__(forged.command, "steering_rad", 0.175)
    controller = _controller()
    controller._tracker = _StaticTracker(forged)
    monkeypatch.setattr(
        rhp_controller_module,
        "validate_predicted_poses_against_current_scan",
        _reject_rollouts_longer_than(0.03),
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.0, 0.0),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == MpcCommand(0.0, 0.175)
    assert result.current_scan_clearance_m == pytest.approx(0.431)
    assert result.mpc.status == "solved_stationary_presteer_certified"
    assert result.reason == "clearance_filtered_stationary_presteer"


def test_stable_presteer_returns_largest_halved_certified_crawl(
    monkeypatch,
):
    controller = _controller()
    controller._tracker = _StaticTracker(_successful_mpc(0.16))
    monkeypatch.setattr(
        rhp_controller_module,
        "validate_predicted_poses_against_current_scan",
        _reject_rollouts_longer_than(0.03),
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.0, 0.0),
        1.0,
    )

    assert result.success, result.reason
    assert result.command == MpcCommand(0.08, 0.0)
    assert result.current_scan_clearance_m == pytest.approx(0.431)
    assert result.mpc.status == "solved_crawl_certified"
    assert result.reason == "clearance_filtered_crawl"


def test_stationary_recovery_still_fails_when_zero_footprint_conflicts(
    monkeypatch,
):
    forged = _successful_mpc(0.16)
    object.__setattr__(forged.command, "steering_rad", 0.175)
    controller = _controller()
    controller._tracker = _StaticTracker(forged)

    def reject_every_prediction(*unused_arguments):
        raise ValueError("forced zero-footprint conflict")

    monkeypatch.setattr(
        rhp_controller_module,
        "validate_predicted_poses_against_current_scan",
        reject_every_prediction,
    )

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        TrackingState(0.0, 0.0, 0.0, 0.0, 0.0),
        1.0,
    )

    assert not result.success
    assert result.command is None
    assert "forced zero-footprint conflict" in result.reason


def test_supervised_certificate_covers_old_command_reaction_and_continuous_stop():
    state = TrackingState(0.0, 0.0, 0.0, 0.2, 0.0)
    prior = MpcCommand(0.6, 0.0)
    command = MpcCommand(0.2, 0.0)
    trajectory = _short_straight_trajectory(0.50)

    poses = _certified_braking_backup_prediction(
        state,
        command,
        trajectory,
        _contract(),
        0.125,
        1.0,
        prior_command=prior,
        prior_control_hold_s=0.125,
        fallback_activation_s=0.25,
        braking_control_period_s=0.05,
    )

    expected_stop_m = (
        0.6 * 0.125
        + 0.6 * 0.25
        + 0.05 * (0.6 + 0.35 + 0.10)
    )
    assert poses[-1][0] == pytest.approx(expected_stop_m)
    assert poses[-1][1] == pytest.approx(0.0)
    assert len(poses) > 2


def test_supervised_certificate_never_underestimates_faster_prior_output():
    state = TrackingState(0.0, 0.0, 0.0, 0.2, 0.0)
    command = MpcCommand(0.2, 0.0)
    trajectory = _short_straight_trajectory(0.10)

    # Measured speed alone would fit: .2*.125 + .2*.25 plus one 50 ms
    # zero-order-hold braking command is 0.085 m.  The actual old output was
    # 1 m/s, so both the source-to-emission hold and non-instantaneous speed
    # transition raise the conservative certificate far above 0.10 m.
    with pytest.raises(ValueError, match="cannot stop"):
        certify_supervised_command_against_current_scan(
            state,
            command,
            trajectory,
            _local_map(1.0, count=8),
            _contract(),
            control_period_s=0.125,
            maximum_method_speed_mps=1.0,
            prior_command=MpcCommand(1.0, 0.0),
            prior_control_hold_s=0.125,
            fallback_activation_s=0.25,
            braking_control_period_s=0.05,
        )


def test_backup_covers_zero_order_hold_braking_not_only_continuous_distance():
    state = TrackingState(0.0, 0.0, 0.0, 1.0, 0.0)
    poses = _certified_braking_backup_prediction(
        state,
        MpcCommand(1.0, 0.0),
        _short_straight_trajectory(0.50),
        _contract(),
        0.125,
        1.0,
        prior_control_hold_s=0.0,
        fallback_activation_s=0.0,
        braking_control_period_s=0.05,
    )

    # A speed-only consumer sees 1/.75/.5/.25 m/s held for 50 ms each.
    assert poses[-1][0] == pytest.approx(0.125)
    assert poses[-1][0] > 1.0**2 / (2.0 * 5.0)


def test_backup_uses_endpoint_chord_for_back_facing_terminal_segment():
    """Replay the certified-stop failure saved by lap run v34."""

    trajectory = Trajectory(
        (
            TrajectorySample(
                0.0,
                0.0,
                0.0,
                0.2841038123539158,
                0.920087685184356,
                0.0,
            ),
            TrajectorySample(
                0.29333318270938746,
                0.28157440495781816,
                0.0822204995792992,
                1.8019873728837246,
                0.920087685184356,
                0.55,
            ),
            TrajectorySample(
                0.35752111660389063,
                0.2184038194385414,
                0.07083770630186284,
                -2.963314373766052,
                0.920087685184356,
                0.0,
            ),
        ),
        minimum_clearance_m=0.49723662998317614,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id="base_link",
    )
    state = TrackingState(0.0, 0.0, 0.0, 0.0, 0.4189)
    command = MpcCommand(0.1303148635753444, 0.2439000007888827)

    poses = _certified_braking_backup_prediction(
        state, command, trajectory, _contract(), 0.125, 1.0
    )

    terminal_start, terminal_end = trajectory.samples[-2:]
    terminal_dx_m = terminal_end.x_m - terminal_start.x_m
    terminal_dy_m = terminal_end.y_m - terminal_start.y_m
    raw_projection_m = (
        terminal_dx_m * terminal_end.x_m
        + terminal_dy_m * terminal_end.y_m
    ) / math.hypot(terminal_dx_m, terminal_dy_m)
    chord_length_m = math.hypot(terminal_end.x_m, terminal_end.y_m)
    maximum_chord_projection_m = max(
        (
            terminal_end.x_m * x_m + terminal_end.y_m * y_m
        )
        / chord_length_m
        for x_m, y_m, unused_yaw_rad in poses
    )

    assert raw_projection_m < 0.0
    assert maximum_chord_projection_m <= chord_length_m + 1.0e-9
    assert poses[-1] != poses[0]


def test_backup_does_not_assume_a_lower_speed_target_is_instantaneous():
    state = TrackingState(0.0, 0.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="cannot stop"):
        _certified_braking_backup_prediction(
            state,
            MpcCommand(0.5, 0.0),
            _short_straight_trajectory(0.20),
            _contract(),
            0.125,
            1.0,
            prior_command=MpcCommand(1.0, 0.0),
            prior_control_hold_s=0.0,
            fallback_activation_s=0.25,
            braking_control_period_s=0.05,
        )


@pytest.mark.parametrize(
    "current_speed_mps, command_speed_mps, command_steering_rad",
    (
        (0.5, 0.5, 0.20),
        (0.5, 0.5, 0.50),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
)
def test_safe_prediction_cannot_authorize_an_inconsistent_first_command(
    current_speed_mps,
    command_speed_mps,
    command_steering_rad,
):
    forged = _successful_mpc(command_speed_mps)
    object.__setattr__(
        forged.command, "steering_rad", command_steering_rad
    )
    controller = _controller()
    controller._tracker = _StaticTracker(forged)

    result = controller.step(
        _local_map(1.0),
        _pose(1.0),
        _vehicle(speed_mps=current_speed_mps),
        1.0,
    )

    assert not result.success
    assert result.command is None
    assert result.mpc.attempted
    assert result.mpc.success
    assert "MPC command braking backup unavailable" in result.reason


def test_successful_command_cannot_exceed_reference_pipeline_method_limit():
    controller = _controller()
    controller._tracker = _StaticTracker(_successful_mpc(1.0001))

    result = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(), 1.0
    )

    assert not result.success
    assert result.command is None
    assert "method speed limit" in result.reason


def test_tiny_solver_speed_residual_is_clamped_at_method_limit():
    controller = _controller()
    controller._tracker = _StaticTracker(
        _successful_mpc(1.0 + 5.0e-9)
    )

    result = controller.step(
        _local_map(1.0), _pose(1.0), _vehicle(speed_mps=1.0), 1.0
    )

    assert result.success, result.reason
    assert result.command.speed_mps == pytest.approx(1.0, abs=0.0)


@pytest.mark.parametrize("now_s", (math.nan, math.inf, -0.1))
def test_invalid_tracking_time_fails_closed_before_candidate_generation(now_s):
    result = _controller().step(
        _local_map(1.0), _pose(1.0), _vehicle(), now_s
    )

    assert not result.success
    assert result.command is None
    assert not result.candidate.feasible
    assert not result.mpc.attempted


def test_controller_source_is_ros_free_and_parses_as_python_38():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "vda_rhp_core"
        / "rhp_controller.py"
    )
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path), feature_version=8)
    forbidden = {
        "ackermann_msgs",
        "geometry_msgs",
        "nav_msgs",
        "rclpy",
        "sensor_msgs",
        "tf2_ros",
        "vda_rhp_msgs",
    }
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(
                alias.name.split(".", 1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    assert not (imported_roots & forbidden)
