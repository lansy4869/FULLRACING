from dataclasses import replace
import math

import numpy as np
import pytest

from spaceracing_2026.sn_lptg import (
    SnLptgConfig,
    prepare_sn_lptg_scan,
    rollout_constant_steering_arcs,
)
from spaceracing_2026.sn_lptg_pulse_rollout_v12 import (
    PULSE_DURATION_S,
    PULSE_ROLLOUT_MODEL,
    evaluate_pulse_candidate_once,
    rollout_one_frame_pulse_arcs,
)


def _scan(*, obstacle_range=None, obstacle_index=90, config=None):
    cfg = config or SnLptgConfig()
    ranges = np.full(181, math.inf, dtype=np.float64)
    if obstacle_range is not None:
        ranges[int(obstacle_index)] = float(obstacle_range)
    prepared = prepare_sn_lptg_scan(
        ranges=ranges,
        angle_min_rad=-math.pi / 2.0,
        angle_increment_rad=math.pi / 180.0,
        range_min_m=0.05,
        range_max_m=10.0,
        source_stamp_ns=1_000_000_000,
        receipt_stamp_ns=1_010_000_000,
        receipt_age_s=0.010,
        config=cfg,
    )
    assert prepared is not None
    return prepared


def _evaluate(scan, candidate, *, base=0.0, previous=0.0,
              reference=1.0, initial=0.5, gate=0.8, config=None):
    return evaluate_pulse_candidate_once(
        scan,
        candidate_steering_rad=candidate,
        base_steering_rad=base,
        previous_steering_rad=previous,
        reference_speed_mps=reference,
        initial_speed_mps=initial,
        common_gate_distance_m=gate,
        target_heading_rad=0.0,
        allowed_steering_interval_rad=(-0.30, 0.30),
        config=config,
    )


def test_fixed_identity_and_zero_residual_matches_frozen_base_rollout():
    cfg = SnLptgConfig(rollout_step_m=0.01)
    previous = -0.03
    base = 0.08
    speed = 2.0
    pulse = rollout_one_frame_pulse_arcs(
        (base,), previous, base, speed, cfg
    )
    stations, frozen_poses, frozen_curvature = (
        rollout_constant_steering_arcs((base,), previous, speed, cfg)
    )

    assert PULSE_DURATION_S == 0.020
    assert PULSE_ROLLOUT_MODEL == (
        "previous_then_one_frame_candidate_then_v8_base"
    )
    assert np.array_equal(pulse.stations_m, stations)
    assert np.allclose(
        pulse.poses_vehicle_m, frozen_poses, rtol=0.0, atol=2.0e-15
    )
    assert np.array_equal(pulse.curvature_inv_m, frozen_curvature)


def test_curvature_has_exact_previous_pulse_and_base_segments():
    cfg = SnLptgConfig(rollout_step_m=0.01)
    previous = 0.10
    candidate = -0.15
    base = 0.05
    speed = 2.0
    rollout = rollout_one_frame_pulse_arcs(
        (candidate,), previous, base, speed, cfg
    )
    stations = rollout.stations_m
    curvature = rollout.curvature_inv_m[0]
    delay_end = speed * cfg.control_delay_s
    pulse_end = delay_end + speed * PULSE_DURATION_S

    previous_mask = stations < delay_end
    pulse_mask = (stations >= delay_end) & (stations < pulse_end)
    suffix_mask = stations > pulse_end
    assert np.any(previous_mask)
    assert np.any(pulse_mask)
    assert np.any(suffix_mask)
    assert np.all(curvature[previous_mask] == pytest.approx(
        math.tan(previous) / cfg.wheelbase_m
    ))
    assert np.all(curvature[pulse_mask] == pytest.approx(
        math.tan(candidate) / cfg.wheelbase_m
    ))
    assert np.all(curvature[suffix_mask] == pytest.approx(
        math.tan(base) / cfg.wheelbase_m
    ))
    pulse_end_index = int(np.argmin(np.abs(stations - pulse_end)))
    assert curvature[pulse_end_index] == pytest.approx(
        math.tan(candidate) / cfg.wheelbase_m
    )
    assert rollout.delay_distance_m == pytest.approx(0.20)
    assert rollout.pulse_distance_m == pytest.approx(0.04)


def test_candidate_curvature_never_leaks_into_base_suffix():
    cfg = SnLptgConfig(rollout_step_m=0.01)
    candidate = 0.21
    base = -0.04
    rollout = rollout_one_frame_pulse_arcs(
        np.asarray((candidate, -candidate)), 0.02, base, 1.5, cfg
    )
    suffix_start = rollout.delay_distance_m + rollout.pulse_distance_m
    suffix = rollout.stations_m > suffix_start
    expected = math.tan(base) / cfg.wheelbase_m
    assert np.all(rollout.curvature_inv_m[:, suffix] == pytest.approx(expected))
    assert not rollout.stations_m.flags.writeable
    assert not rollout.poses_vehicle_m.flags.writeable
    assert not rollout.curvature_inv_m.flags.writeable
    assert not rollout.candidate_steering_rad.flags.writeable


def test_non_aligned_short_pulse_boundaries_cannot_disappear_from_default_grid():
    cfg = SnLptgConfig()
    previous = 0.01
    candidate = -0.20
    base = 0.02
    # The frozen minimum-speed convention makes this pulse only 0.002 m long,
    # far shorter than the default 0.05 m rollout step.
    rollout = rollout_one_frame_pulse_arcs(
        (candidate,), previous, base, 0.0, cfg
    )
    delay_end = cfg.minimum_speed_mps * cfg.control_delay_s
    pulse_end = delay_end + cfg.minimum_speed_mps * PULSE_DURATION_S

    assert delay_end == pytest.approx(0.010)
    assert pulse_end == pytest.approx(0.012)
    assert np.any(rollout.stations_m == delay_end)
    assert np.any(rollout.stations_m == pulse_end)
    assert np.max(np.diff(rollout.stations_m)) <= cfg.rollout_step_m + 1.0e-12
    delay_index = int(np.argmin(np.abs(rollout.stations_m - delay_end)))
    pulse_end_index = int(np.argmin(np.abs(rollout.stations_m - pulse_end)))
    candidate_curvature = math.tan(candidate) / cfg.wheelbase_m
    assert rollout.curvature_inv_m[0, delay_index] == pytest.approx(
        candidate_curvature
    )
    assert rollout.curvature_inv_m[0, pulse_end_index] == pytest.approx(
        candidate_curvature
    )
    # The exact pose still contains the full short candidate arc.
    assert abs(rollout.poses_vehicle_m[0, pulse_end_index, 2]) > 1.0e-6


def test_non_aligned_switches_are_exact_and_endpoint_caps_are_conservative():
    cfg = SnLptgConfig(rollout_step_m=0.05)
    speed = 1.37
    previous = 0.18
    candidate = -0.07
    base = -0.21
    rollout = rollout_one_frame_pulse_arcs(
        (candidate,), previous, base, speed, cfg
    )
    delay_end = speed * cfg.control_delay_s
    pulse_end = delay_end + speed * PULSE_DURATION_S
    delay_index = int(np.argmin(np.abs(rollout.stations_m - delay_end)))
    pulse_end_index = int(np.argmin(np.abs(rollout.stations_m - pulse_end)))

    assert rollout.stations_m[delay_index] == delay_end
    assert rollout.stations_m[pulse_end_index] == pulse_end
    assert np.max(np.diff(rollout.stations_m)) <= cfg.rollout_step_m + 1.0e-12
    # Previous dominates at the first switch, base at the second switch.
    assert rollout.curvature_inv_m[0, delay_index] == pytest.approx(
        math.tan(previous) / cfg.wheelbase_m
    )
    assert rollout.curvature_inv_m[0, pulse_end_index] == pytest.approx(
        math.tan(base) / cfg.wheelbase_m
    )


@pytest.mark.parametrize("duration_s", (0.020, 0.043, 0.080, 0.160))
def test_explicit_pulse_duration_controls_exact_switch_and_evidence(duration_s):
    cfg = SnLptgConfig(rollout_step_m=0.05)
    speed = 1.23
    rollout = rollout_one_frame_pulse_arcs(
        (-0.12,), 0.03, 0.08, speed, cfg,
        pulse_duration_s=duration_s,
    )
    pulse_end = speed * cfg.control_delay_s + speed * duration_s
    pulse_end_index = int(np.argmin(np.abs(rollout.stations_m - pulse_end)))
    assert rollout.pulse_duration_s == pytest.approx(duration_s)
    assert rollout.pulse_distance_m == pytest.approx(speed * duration_s)
    assert rollout.stations_m[pulse_end_index] == pulse_end
    assert np.max(np.diff(rollout.stations_m)) <= cfg.rollout_step_m + 1.0e-12

    evidence = evaluate_pulse_candidate_once(
        _scan(config=cfg),
        candidate_steering_rad=0.0,
        base_steering_rad=0.0,
        previous_steering_rad=0.0,
        reference_speed_mps=speed,
        initial_speed_mps=0.5,
        common_gate_distance_m=0.8,
        target_heading_rad=0.0,
        allowed_steering_interval_rad=(-0.30, 0.30),
        config=cfg,
        pulse_duration_s=duration_s,
    )
    assert evidence.evaluated
    assert evidence.pulse_duration_s == pytest.approx(duration_s)
    assert evidence.pulse_distance_m == pytest.approx(speed * duration_s)


@pytest.mark.parametrize("duration_s", (0.0, -0.01, math.nan, math.inf))
def test_invalid_explicit_pulse_duration_fails_closed(duration_s):
    with pytest.raises(ValueError, match="pulse duration"):
        rollout_one_frame_pulse_arcs(
            (0.0,), 0.0, 0.0, 1.0,
            pulse_duration_s=duration_s,
        )
    evidence = evaluate_pulse_candidate_once(
        _scan(),
        candidate_steering_rad=0.0,
        base_steering_rad=0.0,
        previous_steering_rad=0.0,
        reference_speed_mps=1.0,
        initial_speed_mps=0.5,
        common_gate_distance_m=0.8,
        target_heading_rad=0.0,
        pulse_duration_s=duration_s,
    )
    assert not evidence.evaluated
    assert not evidence.admissible_geometry


def test_zero_residual_single_evaluation_is_finite_and_terminal_exact():
    cfg = SnLptgConfig()
    evidence = _evaluate(
        _scan(config=cfg), 0.06, base=0.06, previous=-0.02,
        reference=1.0, initial=0.5, config=cfg,
    )

    assert evidence.evaluated
    assert evidence.admissible_geometry
    assert evidence.reason == "valid"
    assert evidence.passage_time_gain_s == pytest.approx(0.0, abs=1e-15)
    assert evidence.terminal_lateral_delta_m == pytest.approx(0.0, abs=1e-15)
    assert evidence.terminal_heading_delta_rad == pytest.approx(0.0, abs=1e-15)
    assert evidence.terminal_heading_degradation_rad == pytest.approx(
        0.0, abs=1e-15
    )
    assert evidence.terminal_rejoin_time_s == pytest.approx(0.0, abs=1e-15)
    assert evidence.terminal_gate_passed
    for evaluation in (evidence.base_evaluation, evidence.candidate_evaluation):
        assert evaluation is not None and evaluation.valid
        assert not evaluation.trajectory_vehicle_m.flags.writeable
        assert not evaluation.clearance_profile_m.flags.writeable
        assert not evaluation.speed_profile_mps.flags.writeable
        assert np.all(np.isfinite(evaluation.trajectory_vehicle_m))
        assert np.all(np.isfinite(evaluation.clearance_profile_m))
        assert np.all(np.isfinite(evaluation.speed_profile_mps))


def test_future_collision_is_retained_by_braking_reachability_before_gate():
    cfg = SnLptgConfig()
    clear = _evaluate(
        _scan(config=cfg), 0.0, reference=1.0, initial=0.5, config=cfg
    )
    obstacle = _evaluate(
        _scan(obstacle_range=1.40, config=cfg), 0.0,
        reference=1.0, initial=0.5, config=cfg,
    )

    assert clear.evaluated and obstacle.evaluated
    assert obstacle.base_minimum_clearance_m >= cfg.minimum_clearance_m
    assert obstacle.candidate_minimum_braking_speed_mps < (
        clear.candidate_minimum_braking_speed_mps
    )
    assert obstacle.candidate_minimum_reachable_speed_mps <= (
        clear.candidate_minimum_reachable_speed_mps
    )


@pytest.mark.parametrize(
    "field,value",
    (
        ("candidate", math.nan),
        ("candidate", math.inf),
        ("reference", math.nan),
        ("initial", math.inf),
        ("gate", math.nan),
    ),
)
def test_nonfinite_candidate_evaluation_fails_closed(field, value):
    kwargs = dict(candidate=0.0, reference=1.0, initial=0.5, gate=0.8)
    kwargs[field] = value
    evidence = _evaluate(_scan(), **kwargs)
    assert not evidence.evaluated
    assert not evidence.admissible_geometry
    assert evidence.reason == "nonfinite_input"
    assert evidence.base_evaluation is None
    assert evidence.candidate_evaluation is None
    finite = (
        evidence.passage_time_gain_s,
        evidence.base_minimum_clearance_m,
        evidence.candidate_minimum_clearance_m,
        evidence.candidate_minimum_braking_speed_mps,
        evidence.candidate_minimum_reachable_speed_mps,
        evidence.terminal_lateral_delta_m,
        evidence.terminal_heading_delta_rad,
        evidence.terminal_heading_degradation_rad,
        evidence.terminal_rejoin_time_s,
        evidence.delay_distance_m,
        evidence.pulse_distance_m,
        evidence.pulse_duration_s,
    )
    assert all(math.isfinite(item) for item in finite)


def test_mutable_scan_is_rejected_without_entering_audit_kernels():
    immutable = _scan()
    writable_points = np.array(immutable.points_vehicle_m, copy=True)
    assert writable_points.flags.writeable
    mutable = replace(immutable, points_vehicle_m=writable_points)
    evidence = _evaluate(mutable, 0.0)
    assert not evidence.evaluated
    assert evidence.reason == "mutable_scan"


def test_rollout_programming_interface_strictly_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="finite"):
        rollout_one_frame_pulse_arcs((math.nan,), 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="hardware"):
        rollout_one_frame_pulse_arcs((0.0,), 0.0, 0.0, 3.3)
    with pytest.raises(ValueError, match="steering"):
        rollout_one_frame_pulse_arcs((0.5,), 0.0, 0.0, 1.0)


def test_candidate_input_is_detached_from_readonly_result():
    candidate = np.asarray((0.10, -0.10), dtype=np.float64)
    rollout = rollout_one_frame_pulse_arcs(candidate, 0.0, 0.02, 1.0)
    candidate[:] = 0.0
    assert np.array_equal(
        rollout.candidate_steering_rad, np.asarray((0.10, -0.10))
    )
    with pytest.raises(ValueError):
        rollout.poses_vehicle_m[0, 0, 0] = 1.0
