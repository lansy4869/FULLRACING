import ast
import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vda_rhp_core.ltv_mpc as ltv_mpc_module
from vda_rhp_core.ltv_mpc import (
    MpcConfig,
    PaperLtvTracker,
    TrackingState,
    ValidatedTrackingReference,
    select_section_weights,
)
from vda_rhp_core.models import Trajectory, TrajectorySample, VehicleState
from vda_rhp_core.reference_optimizer import classify_reference_section
from vda_rhp_core.vehicle_contract import make_vehicle_contract


def _vehicle_contract():
    return make_vehicle_contract(
        length_m=0.50,
        width_m=0.29,
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        lidar_dist_m=0.12,
    )


def _trajectory(
    samples,
    stamp_s=1.0,
    frame_id="base_link",
    minimum_clearance_m=0.43,
):
    return Trajectory(
        samples=tuple(samples),
        minimum_clearance_m=minimum_clearance_m,
        cost=0.0,
        reference_stamp_s=stamp_s,
        frame_id=frame_id,
    )


def _straight(count=30, spacing_m=0.25, speed_mps=2.0, stamp_s=1.0):
    return _trajectory(
        (
            TrajectorySample(
                s_m=index * spacing_m,
                x_m=index * spacing_m,
                y_m=0.0,
                yaw_rad=0.0,
                curvature_inv_m=0.0,
                speed_mps=speed_mps,
            )
            for index in range(count)
        ),
        stamp_s=stamp_s,
    )


def _arc(
    direction,
    count=9,
    radius_m=1.5,
    step_rad=0.12,
    speed_mps=2.0,
):
    samples = []
    for index in range(count):
        angle_rad = index * step_rad
        samples.append(
            TrajectorySample(
                s_m=radius_m * angle_rad,
                x_m=radius_m * math.sin(angle_rad),
                y_m=(
                    direction
                    * radius_m
                    * (1.0 - math.cos(angle_rad))
                ),
                yaw_rad=direction * angle_rad,
                curvature_inv_m=direction / radius_m,
                speed_mps=speed_mps,
            )
        )
    return _trajectory(samples)


def _accelerating_straight(count=30, spacing_m=0.25):
    return _trajectory(
        TrajectorySample(
            s_m=index * spacing_m,
            x_m=index * spacing_m,
            y_m=0.0,
            yaw_rad=0.0,
            curvature_inv_m=0.0,
            speed_mps=math.sqrt(2.0 * index * spacing_m),
        )
        for index in range(count)
    )


@pytest.mark.parametrize(
    "count,section,q_diagonal,r_diagonal",
    (
        (9, "turning", (2.75, 2.75, 0.5), (2.0, 1.5)),
        (10, "near_turn", (1.0, 1.0, 0.5), (2.0, 3.5)),
        (29, "near_turn", (1.0, 1.0, 0.5), (2.0, 3.5)),
        (30, "long_straight", (1.0, 1.0, 0.5), (3.0, 4.5)),
    ),
)
def test_point_count_selects_paper_qr(
    count, section, q_diagonal, r_diagonal
):
    weights = select_section_weights(count)

    assert weights.section == section
    assert weights.q_diagonal == q_diagonal
    assert weights.r_diagonal == r_diagonal


@pytest.mark.parametrize(
    "count,expected_section",
    ((10, "near_turn"), (30, "long_straight")),
)
def test_optimizer_and_tracker_share_section_boundary_ties(
    count, expected_section
):
    assert classify_reference_section(count) == expected_section
    assert select_section_weights(count).section == expected_section


def test_tracker_freezes_paper_horizon_and_sample_time():
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())

    assert tracker.horizon_steps == 5
    assert tracker.sample_time_s == pytest.approx(0.125)
    with pytest.raises(ValueError, match="horizon"):
        MpcConfig(horizon_steps=6)
    with pytest.raises(ValueError, match="sample time"):
        MpcConfig(sample_time_s=0.1)
    with pytest.raises(ValueError, match="maximum speed"):
        MpcConfig(maximum_speed_mps=0.0)


def test_configured_method_speed_is_a_hard_mpc_control_bound():
    tracker = PaperLtvTracker(
        _vehicle_contract(), MpcConfig(maximum_speed_mps=1.0)
    )

    result = tracker.track(
        TrackingState(0.0, 0.0, 0.0, 0.9, 0.0),
        _straight(speed_mps=1.0),
        now_s=1.0,
    )

    assert result.success, result.failure_reason
    assert result.command is not None
    assert result.speed_mps <= 1.0 + 2.0e-5


def test_straight_reference_returns_finite_forward_first_control():
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())

    result = tracker.track(
        VehicleState(speed_mps=1.0, steering_rad=0.0, yaw_rate_radps=0.0),
        _straight(),
        now_s=1.0,
    )

    assert result.success, result.failure_reason
    assert result.status in {"solved", "solved inaccurate"}
    assert result.command is not None
    assert math.isfinite(result.speed_mps)
    assert math.isfinite(result.steering_rad)
    assert 0.0 < result.speed_mps <= 5.0
    assert abs(result.steering_rad) <= 0.4189
    assert result.section == "long_straight"
    assert len(result.prediction) == 6
    assert result.prediction[0].x_m == pytest.approx(0.0, abs=2.0e-5)
    assert result.prediction[0].y_m == pytest.approx(0.0, abs=2.0e-5)
    assert result.prediction[0].yaw_rad == pytest.approx(0.0, abs=2.0e-5)
    assert result.solve_time_s >= 0.0
    assert not result.deadline_miss
    assert not result.workspace_reused


def test_zero_speed_first_sample_can_advance_into_acceleration_profile():
    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        VehicleState(speed_mps=0.0, steering_rad=0.0, yaw_rate_radps=0.0),
        _accelerating_straight(),
        now_s=1.0,
    )

    assert result.success, result.failure_reason
    assert result.speed_mps > 0.01
    assert result.prediction[-1].x_m > result.prediction[0].x_m


def test_safe_terminal_hold_uses_zero_speed_without_extrapolation():
    reference = _straight(count=4, spacing_m=0.20, speed_mps=2.0)
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())
    state = TrackingState(0.0, 0.0, 0.0, 1.0, 0.0)

    horizon = tracker._reference_horizon(state, reference, 1.0, 1.0)
    result = tracker.track(state, reference, 1.0)

    assert result.success, result.failure_reason
    assert len(horizon.states) == tracker.horizon_steps + 1
    assert horizon.states[-1].x_m == pytest.approx(
        reference.samples[-1].x_m
    )
    assert horizon.states[-1].y_m == pytest.approx(
        reference.samples[-1].y_m
    )
    assert horizon.states[-1].speed_mps == 0.0
    assert horizon.controls[-1][0] == 0.0


def test_terminal_hold_rejects_state_that_cannot_stop_in_visible_remainder():
    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        TrackingState(0.0, 0.0, 0.0, 5.0, 0.0),
        _straight(count=4, spacing_m=0.20, speed_mps=5.0),
        1.0,
    )

    assert not result.success
    assert result.command is None
    assert "safe terminal stop" in result.failure_reason


def test_explicit_terminal_stop_preserves_one_step_braking_invariant():
    remaining_m = 0.200001
    endpoint_x_m = remaining_m
    reference = _trajectory(
        (
            TrajectorySample(0.0, -0.150001, 0.0, 0.0, 0.0, 1.0),
            TrajectorySample(0.25, 0.099999, 0.0, 0.0, 0.0, 1.0),
            TrajectorySample(
                0.350002, endpoint_x_m, 0.0, 0.0, 0.0, 0.0
            ),
        )
    )
    contract = _vehicle_contract()
    tracker = PaperLtvTracker(contract, MpcConfig())

    result = tracker.track(
        TrackingState(0.0, 0.0, 0.0, 1.0, 0.0), reference, 1.0
    )

    assert result.success, result.failure_reason
    expected_limit_mps = (
        math.sqrt(
            (contract.conservative_brake_deceleration_mps2 * 0.125) ** 2
            + 2.0
            * contract.conservative_brake_deceleration_mps2
            * remaining_m
        )
        - contract.conservative_brake_deceleration_mps2 * 0.125
    )
    assert result.speed_mps <= expected_limit_mps + 1.0e-9
    required_stop_arc_m = (
        result.speed_mps * 0.125
        + result.speed_mps**2
        / (2.0 * contract.conservative_brake_deceleration_mps2)
    )
    assert required_stop_arc_m <= remaining_m + 1.0e-9
    assert all(
        predicted.x_m <= endpoint_x_m + 1.0e-9
        for predicted in result.prediction[1:]
    )


def test_synthetic_terminal_hold_preserves_same_braking_invariant():
    remaining_m = 0.200001
    reference = _trajectory(
        (
            TrajectorySample(0.0, -0.150001, 0.0, 0.0, 0.0, 1.0),
            TrajectorySample(0.25, 0.099999, 0.0, 0.0, 0.0, 1.0),
            TrajectorySample(0.350002, remaining_m, 0.0, 0.0, 0.0, 1.0),
        )
    )
    contract = _vehicle_contract()

    result = PaperLtvTracker(contract, MpcConfig()).track(
        TrackingState(0.0, 0.0, 0.0, 1.0, 0.0), reference, 1.0
    )

    assert result.success, result.failure_reason
    required_stop_arc_m = (
        result.speed_mps * 0.125
        + result.speed_mps**2
        / (2.0 * contract.conservative_brake_deceleration_mps2)
    )
    assert required_stop_arc_m <= remaining_m + 1.0e-9
    assert all(
        predicted.x_m <= remaining_m + 1.0e-9
        for predicted in result.prediction[1:]
    )


def test_low_speed_reference_cannot_hide_unsafe_finite_endpoint():
    reference = _trajectory(
        (
            TrajectorySample(0.0, -0.349999, 0.0, 0.0, 0.0, 0.1),
            TrajectorySample(0.25, -0.099999, 0.0, 0.0, 0.0, 0.1),
            TrajectorySample(0.50, 0.150001, 0.0, 0.0, 0.0, 0.1),
        )
    )

    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        TrackingState(0.0, 0.0, 0.0, 1.5, 0.0), reference, 1.0
    )

    assert not result.success
    assert result.command is None
    assert "safe terminal stop" in result.failure_reason


def test_terminal_halfspace_keeps_persistent_workspace_shape():
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())
    normal = tracker.track(
        TrackingState(0.0, 0.0, 0.0, 1.0, 0.0), _straight(), 1.0
    )
    terminal_reference = _trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            TrajectorySample(0.25, 0.25, 0.0, 0.0, 0.0, 1.0),
            TrajectorySample(0.50, 0.50, 0.0, 0.0, 0.0, 0.0),
        ),
        stamp_s=1.1,
    )
    terminal = tracker.track(
        TrackingState(0.0, 0.0, 0.0, 1.0, 0.0),
        terminal_reference,
        1.1,
    )

    assert normal.success, normal.failure_reason
    assert terminal.success, terminal.failure_reason
    assert terminal.workspace_reused
    assert tracker.workspace_setup_count == 1


def test_back_facing_terminal_tangent_uses_endpoint_separator():
    """Replay the back-facing three-point prefix saved by lap run v32."""

    reference = _trajectory(
        (
            TrajectorySample(
                0.0,
                0.0,
                0.0,
                0.020876862732486238,
                0.6937758411864056,
                0.0,
            ),
            TrajectorySample(
                0.3753072963656236,
                0.37522551173254254,
                0.007834669764937574,
                1.5375549587032242,
                0.6937758411864056,
                0.55,
            ),
            TrajectorySample(
                0.43965619717835824,
                0.31112200053639794,
                0.013449016399491559,
                3.0542330546739613,
                0.6937758411864056,
                0.0,
            ),
        ),
        minimum_clearance_m=0.6969057096419035,
    )
    state = TrackingState(0.0, 0.0, 0.0, 0.0, -0.026)
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())

    terminal_start, terminal_end = reference.samples[-2:]
    terminal_dx_m = terminal_end.x_m - terminal_start.x_m
    terminal_dy_m = terminal_end.y_m - terminal_start.y_m
    terminal_length_m = math.hypot(terminal_dx_m, terminal_dy_m)
    raw_terminal_projection_m = (
        terminal_dx_m * terminal_end.x_m
        + terminal_dy_m * terminal_end.y_m
    ) / terminal_length_m
    horizon = tracker._reference_horizon(state, reference, 1.0, 1.0)
    endpoint_remaining_projection_m = (
        horizon.terminal_tangent_x
        * (horizon.terminal_endpoint_x_m - state.x_m)
        + horizon.terminal_tangent_y
        * (horizon.terminal_endpoint_y_m - state.y_m)
    )
    result = tracker.track(state, reference, 1.0)

    assert raw_terminal_projection_m < 0.0
    assert endpoint_remaining_projection_m > 0.0
    assert result.success, result.failure_reason
    assert result.status in {"solved", "solved inaccurate"}


@pytest.mark.parametrize("direction", (-1, 1))
def test_left_and_right_arcs_produce_matching_steering_sign(direction):
    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        TrackingState(
            x_m=0.0,
            y_m=0.0,
            yaw_rad=0.0,
            speed_mps=1.0,
            steering_rad=0.0,
        ),
        _arc(direction),
        now_s=1.0,
    )

    assert result.success, result.failure_reason
    assert math.copysign(1.0, result.steering_rad) == direction
    assert abs(result.steering_rad) > 1.0e-4


def test_unsafe_current_lateral_state_fails_closed_before_solver():
    contract = _vehicle_contract()
    state = TrackingState(0.0, 0.0, 0.0, 4.0, 0.40)

    result = PaperLtvTracker(contract, MpcConfig()).track(
        state,
        _straight(speed_mps=5.0),
        now_s=1.0,
    )

    assert not result.success
    assert result.command is None
    assert "current state lateral acceleration" in result.failure_reason


def test_safe_state_and_reference_cannot_return_unsafe_first_control():
    contract = _vehicle_contract()
    state = TrackingState(0.0, 0.0, 0.0, 1.5, -0.40)
    reference = _arc(
        -1,
        count=30,
        radius_m=2.0 / 3.0,
        step_rad=0.12,
    )
    assert state.speed_mps**2 * abs(math.tan(state.steering_rad)) / (
        contract.wheelbase_m
    ) < contract.maximum_lateral_acceleration_mps2
    assert reference.samples[0].speed_mps**2 * abs(
        reference.samples[0].curvature_inv_m
    ) == pytest.approx(contract.maximum_lateral_acceleration_mps2)

    result = PaperLtvTracker(contract, MpcConfig()).track(
        state, reference, now_s=1.0
    )

    assert not result.success
    assert result.command is None
    assert "optimized control" in result.failure_reason
    assert "lateral acceleration" in result.failure_reason


def test_every_optimized_control_must_respect_lateral_acceleration_limit():
    contract = _vehicle_contract()
    reference = _arc(
        1,
        count=40,
        radius_m=4.0,
        step_rad=0.025,
        speed_mps=0.98 * math.sqrt(24.0),
    )
    state = TrackingState(0.0, 0.0, 0.0, 3.0, 0.0)

    result = PaperLtvTracker(contract, MpcConfig()).track(
        state, reference, now_s=1.0
    )

    assert not result.success
    assert result.command is None
    assert "optimized control 4 lateral acceleration" in result.failure_reason


def test_every_reference_sample_must_respect_lateral_acceleration_limit():
    samples = list(_straight(speed_mps=2.0).samples)
    samples[-1] = TrajectorySample(
        s_m=samples[-1].s_m,
        x_m=samples[-1].x_m,
        y_m=samples[-1].y_m,
        yaw_rad=samples[-1].yaw_rad,
        curvature_inv_m=1.7,
        speed_mps=samples[-1].speed_mps,
    )
    reference = _trajectory(samples)

    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        VehicleState(1.0, 0.0, 0.0), reference, now_s=1.0
    )

    assert not result.success
    assert result.command is None
    assert "reference sample 29 lateral acceleration" in result.failure_reason


@pytest.mark.parametrize(
    "current_speed_mps,reference_speed_mps,minimum,maximum",
    (
        (0.0, 5.0, 0.0, 3.0 * 0.125),
        (5.0, 0.0, 5.0 - 5.0 * 0.125, 5.0),
    ),
)
def test_first_and_future_controls_respect_longitudinal_rate_bounds(
    current_speed_mps,
    reference_speed_mps,
    minimum,
    maximum,
):
    contract = _vehicle_contract()
    tracker = PaperLtvTracker(contract, MpcConfig())
    result = tracker.track(
        VehicleState(current_speed_mps, 0.0, 0.0),
        _straight(speed_mps=reference_speed_mps),
        1.0,
    )

    assert result.success, result.failure_reason
    assert minimum - 2.0e-5 <= result.speed_mps <= maximum + 2.0e-5
    control_offset = 3 * (tracker.horizon_steps + 1)
    speeds_mps = tracker._last_solution[control_offset::2]
    assert len(speeds_mps) == tracker.horizon_steps
    assert speeds_mps[0] - current_speed_mps <= (
        contract.maximum_acceleration_mps2 * 0.125 + 2.0e-4
    )
    assert current_speed_mps - speeds_mps[0] <= (
        contract.conservative_brake_deceleration_mps2 * 0.125 + 2.0e-4
    )
    for previous, current in zip(speeds_mps, speeds_mps[1:]):
        assert current - previous <= (
            contract.maximum_acceleration_mps2 * 0.125 + 2.0e-4
        )
        assert previous - current <= (
            contract.conservative_brake_deceleration_mps2
            * 0.125
            + 2.0e-4
        )


def test_same_tracker_reuses_fixed_pattern_across_weight_sections():
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())

    first = tracker.track(VehicleState(1.0, 0.0, 0.0), _straight(), 1.0)
    identity = tracker.workspace_identity
    second = tracker.track(
        VehicleState(1.1, 0.01, 0.0), _arc(1), 1.1
    )

    assert first.success and second.success
    assert first.section == "long_straight"
    assert second.section == "turning"
    assert not first.workspace_reused
    assert second.workspace_reused
    assert tracker.workspace_identity == identity
    assert tracker.workspace_setup_count == 1


@pytest.mark.parametrize(
    "state,reference,now_s,reason",
    (
        (VehicleState(0.0, 0.0, 0.0), _straight(count=2), 1.0, "at least"),
        (VehicleState(0.0, 0.0, 0.0), _straight(stamp_s=1.0), 2.0, "stale"),
        (VehicleState(0.0, 0.0, 0.0), _straight(stamp_s=1.1), 1.0, "future"),
    ),
)
def test_short_stale_or_future_reference_fails_closed(
    state, reference, now_s, reason
):
    tracker = PaperLtvTracker(
        _vehicle_contract(), MpcConfig(maximum_reference_age_s=0.5)
    )

    result = tracker.track(state, reference, now_s)

    assert not result.success
    assert result.command is None
    assert reason in result.failure_reason


@pytest.mark.parametrize(
    "reference,reason",
    (
        (
            _trajectory(_straight().samples, frame_id="odom"),
            "frame",
        ),
        (
            _trajectory(
                _straight().samples,
                minimum_clearance_m=0.42,
            ),
            "clearance",
        ),
    ),
)
def test_wrong_frame_or_insufficient_clearance_fails_closed(reference, reason):
    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        VehicleState(1.0, 0.0, 0.0), reference, 1.0
    )

    assert not result.success
    assert result.command is None
    assert reason in result.failure_reason


def test_station_delta_must_match_open_polyline_geometry():
    reference = _trajectory(
        TrajectorySample(
            s_m=index * 0.50,
            x_m=index * 0.25,
            y_m=0.0,
            yaw_rad=0.0,
            curvature_inv_m=0.0,
            speed_mps=1.0,
        )
        for index in range(30)
    )

    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        VehicleState(1.0, 0.0, 0.0), reference, 1.0
    )

    assert not result.success
    assert result.command is None
    assert "station delta" in result.failure_reason


def test_committed_reference_uses_explicit_current_validation_stamp():
    tracker = PaperLtvTracker(
        _vehicle_contract(), MpcConfig(maximum_reference_age_s=0.5)
    )
    old_source = _straight(stamp_s=1.0)

    stale = tracker.track(VehicleState(1.0, 0.0, 0.0), old_source, 10.0)
    revalidated = tracker.track(
        VehicleState(1.0, 0.0, 0.0),
        ValidatedTrackingReference(old_source, validation_stamp_s=10.0),
        10.0,
    )
    stale_validation = tracker.track(
        VehicleState(1.0, 0.0, 0.0),
        ValidatedTrackingReference(old_source, validation_stamp_s=9.0),
        10.0,
    )

    assert not stale.success and "stale" in stale.failure_reason
    assert revalidated.success, revalidated.failure_reason
    assert not stale_validation.success
    assert "stale" in stale_validation.failure_reason


def test_nonfinite_forged_state_fails_closed_without_calling_solver():
    invalid = object.__new__(VehicleState)
    object.__setattr__(invalid, "speed_mps", math.nan)
    object.__setattr__(invalid, "steering_rad", 0.0)
    object.__setattr__(invalid, "yaw_rate_radps", 0.0)
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())

    result = tracker.track(invalid, _straight(), 1.0)

    assert not result.success
    assert result.command is None
    assert "finite" in result.failure_reason
    assert tracker.workspace_setup_count == 0


def test_nonfinite_forged_reference_sample_fails_closed():
    invalid = object.__new__(TrajectorySample)
    object.__setattr__(invalid, "s_m", 0.25)
    object.__setattr__(invalid, "x_m", math.nan)
    object.__setattr__(invalid, "y_m", 0.0)
    object.__setattr__(invalid, "yaw_rad", 0.0)
    object.__setattr__(invalid, "curvature_inv_m", 0.0)
    object.__setattr__(invalid, "speed_mps", 1.0)
    valid = _straight(count=3, speed_mps=1.0)
    reference = _trajectory(
        (valid.samples[0], invalid, valid.samples[2])
    )

    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        VehicleState(0.0, 0.0, 0.0), reference, 1.0
    )

    assert not result.success
    assert result.command is None
    assert "finite" in result.failure_reason


def test_geometrically_short_reference_fails_closed():
    reference = _straight(count=3, spacing_m=0.05, speed_mps=0.1)
    result = PaperLtvTracker(_vehicle_contract(), MpcConfig()).track(
        VehicleState(0.0, 0.0, 0.0), reference, 1.0
    )

    assert not result.success
    assert result.command is None
    assert "short" in result.failure_reason


@pytest.mark.parametrize(
    "status,solution,failure_text",
    (
        ("primal infeasible", None, "status"),
        ("solved", np.full(28, math.nan), "finite"),
        ("solved", np.zeros(27), "size"),
        ("solved", np.full(28, 1.0e9), "constraint"),
    ),
)
def test_unaccepted_or_malformed_solver_result_fails_closed(
    monkeypatch, status, solution, failure_text
):
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())
    initial = tracker.track(VehicleState(1.0, 0.0, 0.0), _straight(), 1.0)
    assert initial.success

    fake_result = SimpleNamespace(
        info=SimpleNamespace(status=status),
        x=solution,
    )
    monkeypatch.setattr(
        type(tracker._solver), "solve", lambda unused_self: fake_result
    )

    result = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.1
    )

    assert not result.success
    assert result.command is None
    assert failure_text in result.failure_reason
    assert tracker._solver is None


@pytest.mark.parametrize("failure_mode", ("unaccepted", "exception"))
def test_failed_reused_solve_discards_workspace_and_next_frame_rebuilds(
    monkeypatch, failure_mode
):
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())
    first = tracker.track(VehicleState(1.0, 0.0, 0.0), _straight(), 1.0)
    assert first.success
    assert tracker.workspace_setup_count == 1
    first_identity = tracker.workspace_identity

    solver_type = type(tracker._solver)
    original_solve = solver_type.solve
    call_count = [0]

    def fail_once(solver):
        call_count[0] += 1
        if call_count[0] == 1:
            if failure_mode == "exception":
                raise RuntimeError("injected solver failure")
            return SimpleNamespace(
                info=SimpleNamespace(status="primal infeasible"),
                x=None,
            )
        return original_solve(solver)

    monkeypatch.setattr(solver_type, "solve", fail_once)
    failed = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.1
    )

    assert not failed.success
    assert failed.workspace_reused
    assert tracker._solver is None

    recovered = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.2
    )

    assert recovered.success, recovered.failure_reason
    assert not recovered.workspace_reused
    assert tracker.workspace_setup_count == 2
    assert tracker.workspace_identity == first_identity + 1


def test_validation_failure_discards_workspace_and_next_frame_rebuilds():
    tracker = PaperLtvTracker(_vehicle_contract(), MpcConfig())
    first = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.0
    )
    assert first.success
    first_identity = tracker.workspace_identity

    invalid = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(count=2), 1.1
    )

    assert not invalid.success
    assert invalid.status == "validation_error"
    assert tracker._solver is None

    recovered = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.2
    )

    assert recovered.success, recovered.failure_reason
    assert not recovered.workspace_reused
    assert tracker.workspace_setup_count == 2
    assert tracker.workspace_identity == first_identity + 1


def test_qp_construction_deadline_discards_workspace_and_recovers_cold(
    monkeypatch,
):
    tracker = PaperLtvTracker(
        _vehicle_contract(), MpcConfig(solver_deadline_s=0.05)
    )
    first = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.0
    )
    assert first.success
    first_identity = tracker.workspace_identity

    original_build_qp = tracker._build_qp
    clock_s = [0.0]
    call_count = [0]

    def delay_once(state, reference):
        qp = original_build_qp(state, reference)
        call_count[0] += 1
        if call_count[0] == 1:
            clock_s[0] += 0.051
        return qp

    monkeypatch.setattr(ltv_mpc_module.time, "perf_counter", lambda: clock_s[0])
    monkeypatch.setattr(tracker, "_build_qp", delay_once)

    delayed = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.1
    )

    assert not delayed.success
    assert delayed.deadline_miss
    assert "QP construction" in delayed.failure_reason
    assert tracker._solver is None

    recovered = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.2
    )

    assert recovered.success, recovered.failure_reason
    assert not recovered.workspace_reused
    assert tracker.workspace_setup_count == 2
    assert tracker.workspace_identity == first_identity + 1


def test_post_solve_deadline_discards_workspace_and_recovers_cold(
    monkeypatch,
):
    tracker = PaperLtvTracker(
        _vehicle_contract(), MpcConfig(solver_deadline_s=0.05)
    )
    first = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.0
    )
    assert first.success
    first_identity = tracker.workspace_identity

    solver_type = type(tracker._solver)
    original_solve = solver_type.solve
    clock_s = [0.0]
    call_count = [0]

    def delay_once(solver):
        result = original_solve(solver)
        call_count[0] += 1
        if call_count[0] == 1:
            clock_s[0] += 0.051
        return result

    monkeypatch.setattr(ltv_mpc_module.time, "perf_counter", lambda: clock_s[0])
    monkeypatch.setattr(solver_type, "solve", delay_once)

    delayed = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.1
    )

    assert not delayed.success
    assert delayed.deadline_miss
    assert delayed.workspace_reused
    assert tracker._solver is None

    recovered = tracker.track(
        VehicleState(1.0, 0.0, 0.0), _straight(), 1.2
    )

    assert recovered.success, recovered.failure_reason
    assert not recovered.workspace_reused
    assert tracker.workspace_setup_count == 2
    assert tracker.workspace_identity == first_identity + 1


def test_solver_deadline_miss_discards_otherwise_valid_command():
    tracker = PaperLtvTracker(
        _vehicle_contract(),
        MpcConfig(solver_deadline_s=1.0e-12),
    )

    result = tracker.track(VehicleState(1.0, 0.0, 0.0), _straight(), 1.0)

    assert not result.success
    assert result.command is None
    assert result.deadline_miss
    assert "deadline" in result.failure_reason


def test_deadline_includes_qp_construction_before_workspace_setup(monkeypatch):
    tracker = PaperLtvTracker(
        _vehicle_contract(), MpcConfig(solver_deadline_s=0.05)
    )
    clock_s = [0.0]
    original_build_qp = tracker._build_qp

    def delayed_build_qp(state, reference):
        qp = original_build_qp(state, reference)
        clock_s[0] += 0.051
        return qp

    monkeypatch.setattr(
        ltv_mpc_module.time,
        "perf_counter",
        lambda: clock_s[0],
    )
    monkeypatch.setattr(tracker, "_build_qp", delayed_build_qp)

    result = tracker.track(VehicleState(1.0, 0.0, 0.0), _straight(), 1.0)

    assert not result.success
    assert result.deadline_miss
    assert "QP construction" in result.failure_reason
    assert result.solve_time_s == pytest.approx(0.051)
    assert tracker.workspace_setup_count == 0


def test_module_is_ros_free_python_38_and_names_solver_substitution():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "vda_rhp_core"
        / "ltv_mpc.py"
    )
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path), feature_version=8)
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(
                alias.name.split(".", 1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    assert not imported_roots.intersection(
        {"rclpy", "sensor_msgs", "nav_msgs", "ackermann_msgs", "tf2_ros"}
    )
    assert "TRACKER_OSQP_LTV_SUBSTITUTION_FOR_PAPER_CASADI_IPOPT_NMPC" in (
        PaperLtvTracker.backend_identity
    )
    assert "functional substitution" in ast.get_docstring(tree).lower()
    assert "not an exact reproduction" in ast.get_docstring(tree).lower()
    assert list(inspect.signature(PaperLtvTracker.track).parameters) == [
        "self",
        "state",
        "reference",
        "now_s",
    ]
