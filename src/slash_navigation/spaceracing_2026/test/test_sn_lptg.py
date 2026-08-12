"""Pure-function tests for the scan-native local passage-time gradient."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.sn_lptg import (  # noqa: E402
    SnLptgConfig,
    braking_speed_limit,
    central_difference_residual,
    compute_common_progress_gate,
    evaluate_sn_lptg,
    footprint_clearance_profiles,
    integrate_passage_time,
    lateral_speed_limit,
    prepare_sn_lptg_scan,
    reachable_speed_profile,
    robust_time_admission,
    rollout_constant_steering_arcs,
)
import spaceracing_2026.sn_lptg as sn_lptg_module  # noqa: E402


ANGLE_MIN = -math.pi / 2.0
ANGLE_INCREMENT = math.pi / 180.0
BEAM_COUNT = 181


def _scan(*, age=0.01, ranges=None, config=None):
    cfg = config or SnLptgConfig()
    values = np.full(BEAM_COUNT, math.inf) if ranges is None else ranges
    return prepare_sn_lptg_scan(
        values,
        ANGLE_MIN,
        ANGLE_INCREMENT,
        0.05,
        12.0,
        123,
        age,
        receipt_stamp_ns=456,
        config=cfg,
    )


def _selection_config(**overrides):
    values = dict(
        compute_budget_ms=100.0,
        base_error_bound_s=0.0,
        candidate_error_bound_s=0.0,
        minimum_robust_time_gain_s=0.0,
        minimum_residual_rad=1.0e-6,
    )
    values.update(overrides)
    return SnLptgConfig(**values)


def _numpy_footprint_reference(points, uncertainty, trajectory, config):
    """The former vectorized float64 implementation, retained for parity."""

    yaw = trajectory[:, :, 2]
    cosine, sine = np.cos(yaw), np.sin(yaw)
    centre_x = trajectory[:, :, 0] + 0.5 * config.wheelbase_m * cosine
    centre_y = trajectory[:, :, 1] + 0.5 * config.wheelbase_m * sine
    rel_x = points[None, None, :, 0] - centre_x[:, :, None]
    rel_y = points[None, None, :, 1] - centre_y[:, :, None]
    local_x = cosine[:, :, None] * rel_x + sine[:, :, None] * rel_y
    local_y = -sine[:, :, None] * rel_x + cosine[:, :, None] * rel_y
    outside_x = np.maximum(
        np.abs(local_x) - 0.5 * config.vehicle_length_m,
        0.0,
    )
    outside_y = np.maximum(
        np.abs(local_y) - 0.5 * config.vehicle_width_m,
        0.0,
    )
    distance = np.hypot(outside_x, outside_y) - uncertainty[None, None, :]
    return np.min(distance, axis=2)


def _loop_reachable_reference(stations, cap, initial, config):
    forward = np.empty_like(cap)
    forward[0] = initial
    for j, ds in enumerate(np.diff(stations)):
        reachable = math.sqrt(max(
            forward[j] ** 2
            + 2.0 * config.longitudinal_accel_mps2 * ds,
            0.0,
        ))
        forward[j + 1] = min(
            cap[j + 1],
            reachable,
            config.hardware_max_speed_mps,
        )
    profile = np.array(forward, copy=True)
    for j in range(profile.size - 2, -1, -1):
        ds = stations[j + 1] - stations[j]
        reachable = math.sqrt(max(
            profile[j + 1] ** 2
            + 2.0 * config.braking_decel_mps2 * ds,
            0.0,
        ))
        profile[j] = min(profile[j], reachable)
    return profile


def _loop_passage_time_reference(stations, speeds, gate):
    hi = int(np.searchsorted(stations, gate, side="left"))
    if hi == 0:
        return 0.0
    total = 0.0
    for j in range(hi - 1):
        denominator = speeds[j] + speeds[j + 1]
        if denominator <= 0.0:
            return math.inf
        total += 2.0 * (stations[j + 1] - stations[j]) / denominator
    lo = hi - 1
    segment = stations[hi] - stations[lo]
    fraction = (gate - stations[lo]) / segment
    gate_speed = math.sqrt(max(
        (1.0 - fraction) * speeds[lo] ** 2
        + fraction * speeds[hi] ** 2,
        0.0,
    ))
    denominator = speeds[lo] + gate_speed
    if gate > stations[lo] and denominator <= 0.0:
        return math.inf
    total += 2.0 * (gate - stations[lo]) / max(denominator, 1.0e-15)
    return float(total)


def _uncached_rollout_reference(
    steering_rad,
    previous_steering_rad,
    reference_speed_mps,
    config,
):
    """Former rollout implementation, retained for bitwise cache parity."""

    steering = np.asarray(steering_rad, dtype=np.float64).ravel()
    previous = float(previous_steering_rad)
    speed = float(reference_speed_mps)
    segment_count = int(math.ceil(
        config.maximum_path_length_m / config.rollout_step_m
    ))
    stations = np.linspace(
        0.0,
        config.maximum_path_length_m,
        segment_count + 1,
    )
    poses = np.zeros((steering.size, segment_count + 1, 3), dtype=np.float64)
    delay_distance = max(speed, config.minimum_speed_mps) * config.control_delay_s
    previous_curvature = math.tan(previous) / config.wheelbase_m
    candidate_curvature = np.tan(steering) / config.wheelbase_m
    prefix_s = np.minimum(stations, delay_distance)
    if abs(previous_curvature) <= config.curvature_epsilon_inv_m:
        prefix_x = prefix_s
        prefix_y = np.zeros_like(prefix_s)
    else:
        prefix_yaw = previous_curvature * prefix_s
        prefix_x = np.sin(prefix_yaw) / previous_curvature
        prefix_y = (1.0 - np.cos(prefix_yaw)) / previous_curvature
    prefix_yaw = previous_curvature * prefix_s
    suffix_s = np.maximum(stations - delay_distance, 0.0)[None, :]
    curvature = candidate_curvature[:, None]
    suffix_yaw = curvature * suffix_s
    straight = np.abs(curvature) <= config.curvature_epsilon_inv_m
    suffix_x = np.where(
        straight,
        suffix_s,
        np.sin(suffix_yaw) / np.where(straight, 1.0, curvature),
    )
    suffix_y = np.where(
        straight,
        0.0,
        (1.0 - np.cos(suffix_yaw))
        / np.where(straight, 1.0, curvature),
    )
    cosine = np.cos(prefix_yaw)[None, :]
    sine = np.sin(prefix_yaw)[None, :]
    poses[:, :, 0] = (
        prefix_x[None, :] + cosine * suffix_x - sine * suffix_y
    )
    poses[:, :, 1] = (
        prefix_y[None, :] + sine * suffix_x + cosine * suffix_y
    )
    poses[:, :, 2] = prefix_yaw[None, :] + suffix_yaw
    node_curvature = np.broadcast_to(
        candidate_curvature[:, None], poses.shape[:2]
    ).copy()
    node_curvature[:, stations < delay_distance] = previous_curvature
    return stations, poses, node_curvature


def _synthetic_gate_arc(
    candidate_id,
    pose,
    *,
    speed=3.2,
    steering=0.0,
    passage_time=0.5,
    clearance=1.0,
    valid=True,
    reason="valid",
):
    trajectory = np.asarray(
        (
            (0.0, 0.0, 0.0),
            tuple(float(value) for value in pose),
            tuple(float(value) for value in pose),
        ),
        dtype=np.float64,
    )
    clearance_profile = np.full(3, float(clearance), dtype=np.float64)
    speeds = np.full(3, float(speed), dtype=np.float64)
    for array in (trajectory, clearance_profile, speeds):
        array.setflags(write=False)
    return sn_lptg_module.SnLptgArcEvaluation(
        candidate_id=int(candidate_id),
        steering_rad=float(steering),
        valid=bool(valid),
        reason=str(reason),
        passage_time_s=float(passage_time),
        gate_arc_length_m=2.0,
        gate_progress_m=1.0,
        minimum_clearance_m=float(clearance),
        minimum_lateral_speed_mps=float(speed),
        minimum_braking_speed_mps=float(speed),
        minimum_reachable_speed_mps=float(speed),
        trajectory_vehicle_m=trajectory,
        clearance_profile_m=clearance_profile,
        speed_profile_mps=speeds,
    )


def _install_scripted_refinement(
    monkeypatch,
    terminal_metrics_by_candidate_id,
    *,
    passage_time_by_candidate_id=None,
    clearance_by_candidate_id=None,
    invalid_candidate_ids=(),
):
    """Replace expensive geometry with auditable exact-rollout fixtures."""

    passage_times = {
        0: 1.000,
        1: 0.900,
        2: 1.100,
        3: 0.950,
        4: 0.970,
        5: 0.980,
    }
    passage_times.update(passage_time_by_candidate_id or {})
    clearances = {candidate_id: 1.0 for candidate_id in range(6)}
    clearances.update(clearance_by_candidate_id or {})
    invalid = set(invalid_candidate_ids)
    exact_scales = []

    def scripted_evaluate(
        scan,
        steerings,
        ids,
        previous,
        reference_speed,
        initial_speed,
        gate,
        heading,
        cfg,
        rollout_context=None,
    ):
        del (
            scan,
            previous,
            reference_speed,
            initial_speed,
            heading,
            cfg,
            rollout_context,
        )
        results = []
        for steering, candidate_id in zip(steerings, ids):
            candidate_id = int(candidate_id)
            if candidate_id >= 4:
                exact_scales.append(
                    (float(steering) - 0.10) / -0.035
                )
            results.append(_synthetic_gate_arc(
                candidate_id,
                (float(gate), 0.0, 0.0),
                steering=float(steering),
                passage_time=passage_times[candidate_id],
                clearance=clearances[candidate_id],
                valid=candidate_id not in invalid,
                reason=(
                    "scripted_infeasible"
                    if candidate_id in invalid
                    else "valid"
                ),
            ))
        return tuple(results)

    def scripted_terminal(
        base_evaluation,
        candidate_evaluation,
        target_heading_rad,
        base_steering_rad,
        lower_steering_rad,
        upper_steering_rad,
        config,
        terminal_context=None,
    ):
        del (
            base_evaluation,
            target_heading_rad,
            base_steering_rad,
            lower_steering_rad,
            upper_steering_rad,
            config,
            terminal_context,
        )
        return terminal_metrics_by_candidate_id[candidate_evaluation.candidate_id]

    monkeypatch.setattr(sn_lptg_module, "_evaluate_arcs", scripted_evaluate)
    monkeypatch.setattr(
        sn_lptg_module,
        "_terminal_reentry_metrics",
        scripted_terminal,
    )
    monkeypatch.setattr(
        sn_lptg_module,
        "compute_common_progress_gate",
        lambda *args, **kwargs: 1.0,
    )
    return exact_scales


def _terminal_metrics(
    lateral,
    heading=0.0,
    degradation=0.0,
    rejoin=0.1,
    passed=False,
):
    return sn_lptg_module._TerminalReentryMetrics(
        lateral_delta_m=float(lateral),
        heading_delta_rad=float(heading),
        heading_degradation_rad=float(degradation),
        rejoin_time_s=float(rejoin),
        passed=bool(passed),
    )


@pytest.mark.parametrize(
    "overrides",
    (
        {"wheelbase_m": 0.0},
        {"vehicle_width_m": math.nan},
        {"control_delay_s": -0.1},
        {"gate_min_distance_m": 2.0, "gate_max_distance_m": 1.0},
        {"gate_max_distance_m": 4.0, "maximum_path_length_m": 4.0},
        {"minimum_informed_beams": 0},
        {"maximum_scan_points": True},
        {"gate_visibility_quantile": 1.1},
        {"maximum_terminal_lateral_delta_m": 0.0},
        {"maximum_terminal_heading_delta_rad": 0.0},
        {"maximum_terminal_heading_degradation_rad": -1.0e-9},
        {"maximum_terminal_rejoin_time_s": 0.0},
        {"terminal_scale_safety_factor": 0.0},
        {"terminal_scale_safety_factor": 1.000001},
        {"maximum_refinement_rollouts": 1},
        {"maximum_refinement_rollouts": True},
    ),
)
def test_configuration_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        SnLptgConfig(**overrides)


def test_requested_defaults_are_bound_to_real_vehicle_and_mco_limits():
    config = SnLptgConfig()

    assert config.gate_horizon_s == pytest.approx(0.90)
    assert config.gate_min_distance_m == pytest.approx(0.80)
    assert config.gate_max_distance_m == pytest.approx(2.50)
    assert config.neighbor_step_rad == pytest.approx(0.0175)
    assert config.gradient_gain_rad2_per_s == pytest.approx(0.015)
    assert config.maximum_residual_rad == pytest.approx(0.035)
    assert config.rollout_step_m == pytest.approx(0.05)
    assert config.maximum_path_length_m == pytest.approx(4.0)
    assert config.wheelbase_m == pytest.approx(0.25)
    assert config.vehicle_length_m == pytest.approx(0.55)
    assert config.vehicle_width_m == pytest.approx(0.293)
    assert config.hardware_max_speed_mps == pytest.approx(3.2)
    assert config.lateral_accel_mps2 == pytest.approx(4.5)
    assert config.braking_decel_mps2 == pytest.approx(5.0)
    assert config.longitudinal_accel_mps2 == pytest.approx(3.0)
    assert config.maximum_terminal_lateral_delta_m == pytest.approx(0.05)
    assert config.maximum_terminal_heading_delta_rad == pytest.approx(0.06)
    assert config.maximum_terminal_heading_degradation_rad == pytest.approx(0.02)
    assert config.maximum_terminal_rejoin_time_s == pytest.approx(0.65)
    assert config.terminal_scale_safety_factor == pytest.approx(0.98)
    assert config.maximum_refinement_rollouts == 2


def test_scan_preparation_preserves_current_evidence_semantics_and_is_immutable():
    ranges = np.full(BEAM_COUNT, math.inf)
    ranges[90] = 1.0
    ranges[0] = math.nan

    scan = _scan(ranges=ranges)

    assert scan is not None
    assert scan.informed_beam_count == BEAM_COUNT - 1
    assert scan.points_vehicle_m.shape == (1, 2)
    assert scan.points_vehicle_m[0] == pytest.approx((1.12, 0.0))
    assert not scan.points_vehicle_m.flags.writeable
    assert not scan.free_ranges_m.flags.writeable
    assert not scan.known_beam_mask.flags.writeable


def test_zero_source_stamp_is_valid_when_receipt_age_is_explicit():
    scan = prepare_sn_lptg_scan(
        np.full(BEAM_COUNT, math.inf),
        ANGLE_MIN,
        ANGLE_INCREMENT,
        0.05,
        12.0,
        0,
        0.01,
        receipt_stamp_ns=900,
    )

    assert scan is not None
    assert scan.source_stamp_ns == 0
    assert scan.receipt_stamp_ns == 900


def test_common_gate_is_computed_once_in_metres_from_speed_and_age():
    config = SnLptgConfig()
    scan = _scan(config=config)

    gate = compute_common_progress_gate(scan, 0.20, 2.0, config)

    assert gate == pytest.approx(2.0 * (0.90 + 0.01))


def test_common_gate_rejects_backward_or_unobserved_direction():
    scan = _scan()

    assert compute_common_progress_gate(scan, math.pi, 2.0) is None
    ranges = np.full(BEAM_COUNT, math.nan)
    unknown = _scan(ranges=ranges)
    assert compute_common_progress_gate(unknown, 0.0, 2.0) is None


def test_compiled_linear_quantile_matches_numpy_122_bit_for_bit():
    generator = np.random.default_rng(7020260804)
    for size in range(3, 100):
        values = generator.normal(size=size)
        for quantile in (0.0, 0.20, 0.50, 0.83, 1.0):
            expected = float(np.quantile(values, quantile))
            actual = float(
                sn_lptg_module._linear_quantile_kernel(values, quantile)
            )
            assert actual == expected


def test_exact_constant_curvature_rollout_matches_analytic_circle():
    config = SnLptgConfig(
        wheelbase_m=1.0,
        vehicle_length_m=1.2,
        control_delay_s=0.0,
        maximum_path_length_m=math.pi / 2.0,
        rollout_step_m=math.pi / 2.0,
        gate_min_distance_m=0.5,
        gate_max_distance_m=1.0,
    )

    stations, poses, curvature = rollout_constant_steering_arcs(
        (math.pi / 4.0,),
        0.0,
        1.0,
        config,
    )

    assert stations[-1] == pytest.approx(math.pi / 2.0)
    assert curvature[0, -1] == pytest.approx(1.0)
    assert poses[0, -1] == pytest.approx((1.0, 1.0, math.pi / 2.0))


def test_control_delay_keeps_all_candidates_identical_before_handoff():
    config = SnLptgConfig(control_delay_s=0.10)
    stations, poses, _ = rollout_constant_steering_arcs(
        (-0.1, 0.2),
        0.05,
        2.0,
        config,
    )
    before = np.flatnonzero(stations <= 0.20 + 1.0e-12)

    assert np.allclose(poses[0, before], poses[1, before])
    assert not np.allclose(poses[0, -1], poses[1, -1])


def test_scan_local_rollout_context_is_bitwise_equal_to_uncached_geometry():
    station_delay = 0.20
    delay_distances = (
        np.nextafter(station_delay, 0.0),
        station_delay,
        np.nextafter(station_delay, math.inf),
    )
    candidate_sets = (
        np.asarray((0.0,)),
        np.asarray((-0.22, 0.0, 0.31)),
        np.linspace(-0.4189, 0.4189, 6),
    )

    for delay_distance in delay_distances:
        config = SnLptgConfig(control_delay_s=delay_distance / 2.0)
        for previous in (-0.31, 0.0, 0.29):
            context = sn_lptg_module._make_rollout_context(
                previous,
                2.0,
                config,
            )
            for candidates in candidate_sets:
                expected = _uncached_rollout_reference(
                    candidates,
                    previous,
                    2.0,
                    config,
                )
                actual = (
                    sn_lptg_module
                    ._rollout_constant_steering_arcs_from_context(
                        candidates,
                        context,
                        config,
                    )
                )
                assert all(
                    np.array_equal(expected_value, actual_value)
                    for expected_value, actual_value in zip(expected, actual)
                )
                assert all(not value.flags.writeable for value in actual)


def test_terminal_context_is_exactly_equal_to_uncached_terminal_metrics():
    config = _selection_config()
    scan = _scan(config=config)
    previous = 0.04
    reference_speed = 2.0
    gate = compute_common_progress_gate(scan, 0.20, reference_speed, config)
    rollout_context = sn_lptg_module._make_rollout_context(
        previous,
        reference_speed,
        config,
    )
    base, candidate = sn_lptg_module._evaluate_arcs(
        scan,
        (0.10, 0.08),
        (0, 3),
        previous,
        reference_speed,
        reference_speed,
        gate,
        0.20,
        config,
        rollout_context=rollout_context,
    )
    uncached = sn_lptg_module._terminal_reentry_metrics(
        base,
        candidate,
        0.20,
        0.10,
        -config.maximum_steering_rad,
        config.maximum_steering_rad,
        config,
    )
    terminal_context = sn_lptg_module._make_terminal_reentry_context(
        base,
        0.20,
        0.10,
        -config.maximum_steering_rad,
        config.maximum_steering_rad,
        config,
        stations_m=rollout_context.stations_m,
    )
    cached = sn_lptg_module._terminal_reentry_metrics(
        base,
        candidate,
        0.20,
        0.10,
        -config.maximum_steering_rad,
        config.maximum_steering_rad,
        config,
        terminal_context=terminal_context,
    )

    assert cached == uncached


def test_footprint_clearance_is_to_full_oriented_rectangle():
    config = SnLptgConfig()
    poses = np.zeros((1, 1, 3))
    # At yaw zero the body spans x=[-0.15, 0.40], y=+/-0.1465.
    points = np.asarray(((0.60, 0.0),))

    clearance = footprint_clearance_profiles(points, np.zeros(1), poses, config)

    assert clearance.shape == (1, 1)
    assert clearance[0, 0] == pytest.approx(0.20)


def test_compiled_footprint_backend_is_float64_exact_and_prewarm_is_idempotent():
    assert sn_lptg_module.SN_LPTG_FOOTPRINT_BACKEND == "numba_float64_exact"
    assert sn_lptg_module.SN_LPTG_NUMBA_FASTMATH is False
    assert sn_lptg_module.SN_LPTG_NUMBA_PARALLEL is True
    assert sn_lptg_module.SN_LPTG_NUMBA_THREADS == 4

    sn_lptg_module.warm_sn_lptg_kernels()
    sn_lptg_module.warm_sn_lptg_kernels()

    assert sn_lptg_module._SN_LPTG_KERNEL_WARMED is True
    assert sn_lptg_module.numba.get_num_threads() == 4


def test_compiled_footprint_matches_previous_numpy_result_bit_for_bit():
    config = SnLptgConfig()
    generator = np.random.default_rng(20260804)
    points = generator.uniform((-0.5, -3.0), (6.0, 3.0), size=(137, 2))
    uncertainty = generator.uniform(0.0, 0.02, size=points.shape[0])
    trajectory = generator.uniform(
        (-0.2, -1.0, -0.8),
        (4.0, 1.0, 0.8),
        size=(4, 81, 3),
    )
    for array in (points, uncertainty, trajectory):
        array.setflags(write=False)

    expected = _numpy_footprint_reference(
        points,
        uncertainty,
        trajectory,
        config,
    )
    actual = footprint_clearance_profiles(
        points,
        uncertainty,
        trajectory,
        config,
    )

    assert actual.dtype == np.float64
    assert not actual.flags.writeable
    assert np.array_equal(actual, expected)


def test_lateral_speed_limit_has_correct_curvature_scaling():
    config = SnLptgConfig(hardware_max_speed_mps=10.0, curvature_epsilon_inv_m=1.0e-12)
    limits = lateral_speed_limit(np.asarray((0.5, 2.0)), config)

    assert limits[0] / limits[1] == pytest.approx(2.0)
    assert limits[0] == pytest.approx(math.sqrt(4.5 / 0.5))


def test_braking_speed_limit_solves_delayed_stopping_inequality():
    config = SnLptgConfig(stopping_buffer_m=0.0)
    speed = float(braking_speed_limit(np.asarray((1.0,)), 0.10, config)[0])

    assert speed == pytest.approx(-0.5 + math.sqrt(10.25))
    assert speed * 0.10 + speed * speed / 10.0 == pytest.approx(1.0)
    assert braking_speed_limit(np.asarray((0.0,)), 0.10, config)[0] == 0.0


def test_reachable_profile_obeys_forward_acceleration_limit():
    config = SnLptgConfig(hardware_max_speed_mps=10.0)
    stations = np.asarray((0.0, 0.5, 1.0))
    profile, feasible = reachable_speed_profile(
        stations,
        np.full(3, 10.0),
        1.0,
        config,
    )

    assert feasible
    assert profile[1] == pytest.approx(2.0)
    assert profile[2] == pytest.approx(math.sqrt(7.0))


def test_reachable_profile_rejects_initial_speed_above_current_cap():
    profile, feasible = reachable_speed_profile(
        np.asarray((0.0, 0.5)),
        np.asarray((1.0, 1.0)),
        2.0,
    )

    assert not feasible
    assert np.all(np.isfinite(profile))


def test_compiled_reachability_matches_previous_recurrence_bit_for_bit():
    config = SnLptgConfig()
    generator = np.random.default_rng(4020260804)
    stations = np.linspace(0.0, 4.0, 81)
    stations.setflags(write=False)
    for _ in range(100):
        cap = generator.uniform(0.15, config.hardware_max_speed_mps, 81)
        initial = float(generator.uniform(0.0, cap[0]))
        expected = _loop_reachable_reference(stations, cap, initial, config)

        actual, feasible = reachable_speed_profile(
            stations,
            cap,
            initial,
            config,
        )

        assert np.array_equal(actual, expected)
        assert feasible == bool(
            expected[0] + config.speed_feasibility_tolerance_mps >= initial
        )


def test_passage_time_integral_is_in_seconds_and_interpolates_gate():
    result = integrate_passage_time(
        np.asarray((0.0, 0.5, 1.0)),
        np.asarray((2.0, 2.0, 2.0)),
        0.75,
    )

    assert result == pytest.approx(0.375)


def test_compiled_passage_integral_matches_previous_recurrence_bit_for_bit():
    generator = np.random.default_rng(5020260804)
    stations = np.linspace(0.0, 4.0, 81)
    stations.setflags(write=False)
    for _ in range(100):
        speeds = generator.uniform(0.1, 3.2, stations.size)
        gate = float(generator.uniform(stations[0], stations[-1]))

        expected = _loop_passage_time_reference(stations, speeds, gate)
        actual = integrate_passage_time(stations, speeds, gate)

        assert actual == expected


def test_compiled_stopping_room_matches_previous_reverse_loop_bit_for_bit():
    generator = np.random.default_rng(6020260804)
    stations = np.linspace(0.0, 4.0, 81)
    clearance = generator.uniform(-0.01, 0.25, stations.size)
    collision = clearance <= 1.0e-6
    expected = np.empty_like(clearance)
    next_stop = clearance.size - 1
    for j in range(clearance.size - 1, -1, -1):
        if collision[j]:
            next_stop = j
        expected[j] = max(stations[next_stop] - stations[j], 0.0)
    for array in (stations, clearance):
        array.setflags(write=False)

    actual = sn_lptg_module._stopping_room_kernel(
        clearance,
        stations,
        1.0e-6,
    )

    assert np.array_equal(actual, expected)


def test_central_difference_sets_residual_opposite_time_gradient():
    config = SnLptgConfig(
        neighbor_step_rad=0.02,
        gradient_gain_rad2_per_s=0.10,
        maximum_residual_rad=0.035,
    )

    gradient, residual, reason = central_difference_residual(1.0, 0.98, 1.02, config)

    assert gradient == pytest.approx(1.0)
    assert residual == pytest.approx(-0.035)
    assert reason == "gradient_candidate"


def test_robust_admission_accepts_equality_and_rejects_uncertainty_overlap():
    accepted = SnLptgConfig(
        base_error_bound_s=0.003,
        candidate_error_bound_s=0.003,
        minimum_robust_time_gain_s=0.004,
    )
    rejected = SnLptgConfig(
        base_error_bound_s=0.006,
        candidate_error_bound_s=0.006,
        minimum_robust_time_gain_s=0.004,
    )

    assert robust_time_admission(1.0, 0.990, accepted)
    assert not robust_time_admission(1.0, 0.990, rejected)


def test_terminal_reentry_gate_accepts_all_four_limits_at_the_boundary():
    config = SnLptgConfig()
    # Both candidates reach the same target-heading progress.  The candidate
    # changes heading by exactly -0.06 rad while improving absolute target
    # heading error, so degradation remains within +0.02 rad.
    base = _synthetic_gate_arc(0, (1.0, 0.0, 0.04))
    candidate = _synthetic_gate_arc(3, (1.0, 0.05, -0.02))

    metrics = sn_lptg_module._terminal_reentry_metrics(
        base,
        candidate,
        0.0,
        0.0,
        -config.maximum_steering_rad,
        config.maximum_steering_rad,
        config,
    )
    correction_curvature = math.tan(config.maximum_residual_rad) / config.wheelbase_m
    expected_rejoin = (
        0.06 / (3.2 * correction_curvature)
        + math.sqrt(2.0 * 0.05 / (3.2 ** 2 * correction_curvature))
    )

    assert metrics.lateral_delta_m == pytest.approx(0.05)
    assert metrics.heading_delta_rad == pytest.approx(-0.06)
    assert metrics.heading_degradation_rad == pytest.approx(-0.02)
    assert metrics.rejoin_time_s == pytest.approx(expected_rejoin)
    assert metrics.passed


def test_terminal_reentry_metrics_are_mirror_symmetric():
    config = SnLptgConfig()
    left_base = _synthetic_gate_arc(0, (1.0, 0.02, 0.08), speed=2.4)
    left_candidate = _synthetic_gate_arc(3, (1.0, 0.06, 0.04), speed=2.2)
    right_base = _synthetic_gate_arc(0, (1.0, -0.02, -0.08), speed=2.4)
    right_candidate = _synthetic_gate_arc(3, (1.0, -0.06, -0.04), speed=2.2)

    left = sn_lptg_module._terminal_reentry_metrics(
        left_base, left_candidate, 0.03, 0.10, -0.30, 0.30, config,
    )
    right = sn_lptg_module._terminal_reentry_metrics(
        right_base, right_candidate, -0.03, -0.10, -0.30, 0.30, config,
    )

    assert right.lateral_delta_m == pytest.approx(-left.lateral_delta_m)
    assert right.heading_delta_rad == pytest.approx(-left.heading_delta_rad)
    assert right.heading_degradation_rad == pytest.approx(
        left.heading_degradation_rad
    )
    assert right.rejoin_time_s == pytest.approx(left.rejoin_time_s)
    assert right.passed == left.passed


def test_analytic_terminal_scale_is_mirror_symmetric_and_conservative():
    config = SnLptgConfig()
    left = _terminal_metrics(
        0.10,
        heading=0.12,
        degradation=0.04,
        rejoin=1.30,
    )
    right = _terminal_metrics(
        -0.10,
        heading=-0.12,
        degradation=0.04,
        rejoin=1.30,
    )

    left_scale = sn_lptg_module._analytic_terminal_scale(1.0, left, config)
    right_scale = sn_lptg_module._analytic_terminal_scale(1.0, right, config)

    # Every linear limit suggests 0.5, while the square-root re-entry term
    # requires (0.65 / 1.30)^2 = 0.25.  The fixed 0.98 safety factor is then
    # applied before an exact rollout is allowed to admit anything.
    assert left_scale == pytest.approx(0.98 * 0.25)
    assert right_scale == pytest.approx(left_scale)


def test_terminal_reentry_gate_rejects_a_lateral_boundary_violation():
    config = SnLptgConfig()
    base = _synthetic_gate_arc(0, (1.0, 0.0, 0.0))
    candidate = _synthetic_gate_arc(3, (1.0, 0.050001, 0.0))

    metrics = sn_lptg_module._terminal_reentry_metrics(
        base,
        candidate,
        0.0,
        0.0,
        -config.maximum_steering_rad,
        config.maximum_steering_rad,
        config,
    )

    assert not metrics.passed


def test_terminal_reentry_gate_reports_infinite_budget_without_correction_authority():
    config = SnLptgConfig(
        maximum_residual_rad=1.0e-7,
        minimum_residual_rad=0.0,
    )
    base = _synthetic_gate_arc(0, (1.0, 0.0, 0.0))
    candidate = _synthetic_gate_arc(3, (1.0, 0.01, 0.0))

    metrics = sn_lptg_module._terminal_reentry_metrics(
        base, candidate, 0.0, 0.0, 0.0, 0.0, config,
    )

    assert math.isinf(metrics.rejoin_time_s)
    assert not metrics.passed


def test_end_to_end_uses_one_gate_and_rolls_out_exact_gradient_candidate():
    config = _selection_config()
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(
        scan,
        base_steering_rad=0.10,
        parent_speed_mps=2.0,
        measured_speed_mps=2.0,
        target_heading_rad=0.20,
        previous_steering_rad=0.10,
        config=config,
    )

    assert decision.admitted
    assert decision.reason == "selected_sn_lptg_shrunk"
    assert len(decision.evaluations) in (5, 6)
    assert tuple(item.candidate_id for item in decision.evaluations) == tuple(
        range(len(decision.evaluations))
    )
    assert all(item.valid for item in decision.evaluations)
    assert all(
        item.gate_progress_m == pytest.approx(decision.common_gate_distance_m)
        for item in decision.evaluations
    )
    assert decision.selected_steering_rad == pytest.approx(
        0.10 + decision.proposed_residual_rad
    )
    assert decision.selected_speed_mps == pytest.approx(2.0)
    assert decision.predicted_time_gain_s >= decision.required_time_gain_s
    assert 0.0 < decision.residual_scale < 1.0
    assert decision.residual_refinement_rollouts in (1, 2)
    assert decision.terminal_reentry_gate_passed
    assert decision.rollout_evaluation_count == len(decision.evaluations)
    assert abs(decision.terminal_lateral_delta_m) <= 0.05
    assert abs(decision.terminal_heading_delta_rad) <= 0.06
    assert decision.terminal_heading_degradation_rad <= 0.02
    assert decision.terminal_rejoin_time_s <= 0.65


def test_terminal_pass_keeps_original_candidate_without_shrink():
    config = _selection_config(
        maximum_terminal_lateral_delta_m=0.20,
        maximum_terminal_heading_delta_rad=0.20,
        maximum_terminal_heading_degradation_rad=0.20,
        maximum_terminal_rejoin_time_s=2.0,
    )
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(
        scan, 0.10, 2.0, 2.0, 0.20,
        previous_steering_rad=0.10,
        config=config,
    )

    assert decision.admitted
    assert decision.reason == "selected_sn_lptg"
    assert decision.residual_scale == pytest.approx(1.0)
    assert decision.residual_refinement_rollouts == 0
    assert decision.rollout_evaluation_count == 4
    assert len(decision.evaluations) == 4


def test_first_analytic_refinement_passes_after_one_exact_rollout(monkeypatch):
    config = _selection_config()
    terminal = {
        3: _terminal_metrics(0.10),
        4: _terminal_metrics(0.049, passed=True),
    }
    exact_scales = _install_scripted_refinement(monkeypatch, terminal)

    decision = evaluate_sn_lptg(
        _scan(config=config),
        0.10,
        2.0,
        2.0,
        0.20,
        config=config,
    )

    assert decision.admitted
    assert decision.reason == "selected_sn_lptg_shrunk"
    assert decision.residual_scale == pytest.approx(0.49)
    assert exact_scales == pytest.approx([0.49])
    assert decision.residual_refinement_rollouts == 1
    assert decision.rollout_evaluation_count == 5
    assert decision.evaluations[-1].minimum_clearance_m >= (
        decision.evaluations[0].minimum_clearance_m
    )
    assert robust_time_admission(
        decision.evaluations[0].passage_time_s,
        decision.evaluations[-1].passage_time_s,
        config,
    )
    assert decision.terminal_reentry_gate_passed


def test_second_analytic_refinement_passes_after_fresh_exact_check(monkeypatch):
    config = _selection_config()
    terminal = {
        3: _terminal_metrics(0.10),
        4: _terminal_metrics(0.060),
        5: _terminal_metrics(0.049, passed=True),
    }
    exact_scales = _install_scripted_refinement(monkeypatch, terminal)

    decision = evaluate_sn_lptg(
        _scan(config=config), 0.10, 2.0, 2.0, 0.20, config=config,
    )

    expected_second = 0.49 * 0.98 * (0.05 / 0.060)
    assert decision.admitted
    assert decision.reason == "selected_sn_lptg_shrunk"
    assert exact_scales == pytest.approx([0.49, expected_second])
    assert decision.residual_scale == pytest.approx(expected_second)
    assert decision.residual_refinement_rollouts == 2
    assert decision.rollout_evaluation_count == 6
    assert decision.terminal_reentry_gate_passed


def test_only_robust_gain_failure_gets_one_midpoint_exact_retry(monkeypatch):
    config = _selection_config(minimum_robust_time_gain_s=0.020)
    terminal = {
        3: _terminal_metrics(0.10),
        4: _terminal_metrics(0.049, passed=True),
        5: _terminal_metrics(0.049, passed=True),
    }
    exact_scales = _install_scripted_refinement(
        monkeypatch,
        terminal,
        passage_time_by_candidate_id={4: 0.999, 5: 0.970},
    )

    decision = evaluate_sn_lptg(
        _scan(config=config), 0.10, 2.0, 2.0, 0.20, config=config,
    )

    assert decision.admitted
    assert exact_scales == pytest.approx([0.49, 0.745])
    assert decision.residual_scale == pytest.approx(0.745)
    assert decision.residual_refinement_rollouts == 2
    assert decision.rollout_evaluation_count == 6
    assert robust_time_admission(
        decision.evaluations[0].passage_time_s,
        decision.evaluations[-1].passage_time_s,
        config,
    )


@pytest.mark.parametrize(
    "script_overrides, expected_reason",
    (
        ({"invalid_candidate_ids": (4,)}, "candidate_infeasible"),
        (
            {"clearance_by_candidate_id": {4: 0.99}},
            "candidate_clearance_below_base",
        ),
    ),
)
def test_refinement_never_relaxes_legacy_feasibility_or_clearance_gate(
    monkeypatch,
    script_overrides,
    expected_reason,
):
    config = _selection_config()
    terminal = {3: _terminal_metrics(0.10), 4: _terminal_metrics(0.0, passed=True)}
    _install_scripted_refinement(
        monkeypatch,
        terminal,
        **script_overrides,
    )

    decision = evaluate_sn_lptg(
        _scan(config=config), 0.10, 2.13, 2.0, 0.20, config=config,
    )

    assert not decision.admitted
    assert decision.reason == expected_reason
    assert decision.selected_steering_rad == pytest.approx(0.10)
    assert decision.selected_speed_mps == pytest.approx(2.13)
    assert decision.residual_refinement_rollouts == 1
    assert decision.rollout_evaluation_count == 5


def test_second_terminal_failure_returns_exact_parent(monkeypatch):
    config = _selection_config()
    terminal = {
        3: _terminal_metrics(0.10),
        4: _terminal_metrics(0.060),
        5: _terminal_metrics(0.051),
    }
    _install_scripted_refinement(monkeypatch, terminal)

    decision = evaluate_sn_lptg(
        _scan(config=config), 0.10, 2.13, 2.0, 0.20, config=config,
    )

    assert not decision.admitted
    assert decision.reason == "terminal_reentry_gate"
    assert decision.selected_steering_rad == pytest.approx(0.10)
    assert decision.selected_speed_mps == pytest.approx(2.13)
    assert decision.residual_refinement_rollouts == 2
    assert decision.rollout_evaluation_count == 6


def test_deadline_after_refinement_revokes_without_second_rollout(monkeypatch):
    config = _selection_config(compute_budget_ms=15.0)
    terminal = {3: _terminal_metrics(0.10)}
    _install_scripted_refinement(monkeypatch, terminal)
    clock = iter((0.000, 0.001, 0.020, 0.021))
    monkeypatch.setattr(
        sn_lptg_module.time,
        "perf_counter",
        lambda: next(clock),
    )

    decision = evaluate_sn_lptg(
        _scan(config=config), 0.10, 2.13, 2.0, 0.20, config=config,
    )

    assert not decision.admitted
    assert decision.reason == "compute_deadline"
    assert decision.selected_steering_rad == pytest.approx(0.10)
    assert decision.selected_speed_mps == pytest.approx(2.13)
    assert decision.residual_refinement_rollouts == 1
    assert decision.rollout_evaluation_count == 5
    assert decision.predicted_time_gain_s == pytest.approx(
        decision.evaluations[0].passage_time_s
        - decision.evaluations[-1].passage_time_s
    )


def test_deadline_with_invalid_refinement_keeps_gain_unknown(monkeypatch):
    config = _selection_config(compute_budget_ms=15.0)
    terminal = {3: _terminal_metrics(0.10)}
    _install_scripted_refinement(
        monkeypatch,
        terminal,
        invalid_candidate_ids=(4,),
    )
    clock = iter((0.000, 0.001, 0.020, 0.021))
    monkeypatch.setattr(
        sn_lptg_module.time,
        "perf_counter",
        lambda: next(clock),
    )

    decision = evaluate_sn_lptg(
        _scan(config=config), 0.10, 2.13, 2.0, 0.20, config=config,
    )

    assert not decision.admitted
    assert decision.reason == "compute_deadline"
    assert not decision.evaluations[-1].valid
    assert math.isnan(decision.predicted_time_gain_s)
    assert decision.residual_refinement_rollouts == 1
    assert decision.rollout_evaluation_count == 5


def test_mirror_scan_and_parent_produce_mirrored_residual():
    config = _selection_config()
    scan = _scan(config=config)

    left = evaluate_sn_lptg(scan, 0.10, 2.0, 2.0, 0.20, config=config)
    right = evaluate_sn_lptg(scan, -0.10, 2.0, 2.0, -0.20, config=config)

    assert left.admitted and right.admitted
    assert right.proposed_residual_rad == pytest.approx(-left.proposed_residual_rad)
    assert right.predicted_time_gain_s == pytest.approx(left.predicted_time_gain_s)
    assert right.terminal_lateral_delta_m == pytest.approx(
        -left.terminal_lateral_delta_m
    )
    assert right.terminal_heading_delta_rad == pytest.approx(
        -left.terminal_heading_delta_rad
    )
    assert right.terminal_heading_degradation_rad == pytest.approx(
        left.terminal_heading_degradation_rad
    )
    assert right.terminal_rejoin_time_s == pytest.approx(
        left.terminal_rejoin_time_s
    )


def test_analytic_refinement_falls_back_when_scale_is_below_deadband():
    config = _selection_config(
        maximum_terminal_lateral_delta_m=1.0e-9,
        maximum_terminal_heading_delta_rad=1.0e-9,
    )
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(
        scan, 0.10, 2.13, 2.0, 0.20,
        previous_steering_rad=0.10,
        config=config,
    )

    assert not decision.admitted
    assert decision.reason == "shrink_no_robust_gain"
    assert decision.selected_steering_rad == 0.10
    assert decision.selected_speed_mps == 2.13
    assert decision.residual_scale == 0.0
    assert decision.residual_refinement_rollouts in (1, 2)
    assert decision.rollout_evaluation_count in (5, 6)
    assert not decision.terminal_reentry_gate_passed


def test_analytic_refinement_reports_when_terminal_fit_loses_robust_gain():
    config = _selection_config(minimum_robust_time_gain_s=0.006)
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(
        scan, 0.10, 2.13, 2.0, 0.20,
        previous_steering_rad=0.10,
        config=config,
    )

    assert not decision.admitted
    assert decision.reason == "shrink_no_robust_gain"
    assert decision.selected_steering_rad == 0.10
    assert decision.selected_speed_mps == 2.13
    assert decision.residual_scale == 0.0
    assert decision.residual_refinement_rollouts in (1, 2)
    assert decision.rollout_evaluation_count in (5, 6)


def test_shrunk_residual_below_minimum_returns_exact_parent():
    config = _selection_config(minimum_residual_rad=0.010)
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(
        scan, 0.10, 2.13, 2.0, 0.20,
        previous_steering_rad=0.10,
        config=config,
    )

    assert not decision.admitted
    assert decision.reason == "shrink_no_robust_gain"
    assert decision.selected_steering_rad == 0.10
    assert decision.selected_speed_mps == 2.13
    assert decision.residual_scale == 0.0
    assert decision.residual_refinement_rollouts in (1, 2)
    assert decision.rollout_evaluation_count in (5, 6)


@pytest.mark.parametrize(
    "factory, kwargs, reason",
    (
        (lambda cfg: _scan(config=cfg), {"negative_evidence": True}, "negative_evidence"),
        (lambda cfg: _scan(age=0.051, config=cfg), {}, "stale_scan"),
        (lambda cfg: _scan(config=cfg), {"target_heading_rad": math.pi}, "no_common_gate"),
        (
            lambda cfg: _scan(config=cfg),
            {"base_steering_rad": 0.41},
            "probe_out_of_bounds",
        ),
    ),
)
def test_every_failure_returns_parent_command_exactly(factory, kwargs, reason):
    config = _selection_config()
    scan = factory(config)
    arguments = dict(
        base_steering_rad=0.10,
        parent_speed_mps=2.13,
        measured_speed_mps=2.0,
        target_heading_rad=0.20,
        config=config,
    )
    arguments.update(kwargs)

    decision = evaluate_sn_lptg(scan, **arguments)

    assert not decision.admitted
    assert decision.reason == reason
    assert decision.selected_steering_rad == pytest.approx(arguments["base_steering_rad"])
    assert decision.selected_speed_mps == pytest.approx(2.13)


def test_obstacle_inside_parent_swept_footprint_makes_base_infeasible():
    config = _selection_config()
    ranges = np.full(BEAM_COUNT, math.inf)
    ranges[90] = 0.20  # endpoint x=0.32, inside the current body footprint
    scan = _scan(ranges=ranges, config=config)

    decision = evaluate_sn_lptg(scan, 0.10, 2.0, 2.0, 0.20, config=config)

    assert not decision.admitted
    assert decision.reason == "base_infeasible"
    assert decision.selected_steering_rad == pytest.approx(0.10)


def test_uncertainty_gate_can_reject_a_rawly_faster_candidate():
    config = _selection_config(
        base_error_bound_s=0.02,
        candidate_error_bound_s=0.02,
        minimum_robust_time_gain_s=0.02,
    )
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(scan, 0.10, 2.0, 2.0, 0.20, config=config)

    assert not decision.admitted
    assert decision.reason == "robust_time_gate"
    assert decision.predicted_time_gain_s > 0.0
    assert decision.selected_steering_rad == pytest.approx(0.10)


def test_missed_compute_deadline_revokes_otherwise_admissible_candidate():
    config = _selection_config(compute_budget_ms=1.0e-9)
    scan = _scan(config=config)

    decision = evaluate_sn_lptg(scan, 0.10, 2.0, 2.0, 0.20, config=config)

    assert not decision.admitted
    assert decision.reason == "compute_deadline"
    assert decision.selected_steering_rad == pytest.approx(0.10)
    assert decision.selected_speed_mps == pytest.approx(2.0)
    assert decision.residual_refinement_rollouts == 0
    assert decision.rollout_evaluation_count == 4
    assert decision.predicted_time_gain_s == pytest.approx(
        decision.evaluations[0].passage_time_s
        - decision.evaluations[-1].passage_time_s
    )


def test_decision_audit_defaults_keep_old_constructors_compatible():
    decision = sn_lptg_module.SnLptgDecision(
        selected_steering_rad=0.10,
        selected_speed_mps=2.0,
        proposed_steering_rad=0.10,
        proposed_residual_rad=0.0,
        admitted=False,
        reason="legacy_fixture",
        common_gate_distance_m=1.0,
        target_heading_rad=0.0,
        time_gradient_s_per_rad=0.0,
        predicted_time_gain_s=0.0,
        required_time_gain_s=0.0,
        compute_time_ms=1.0,
        source_stamp_ns=1,
        receipt_stamp_ns=2,
        scan_age_s=0.01,
        evaluations=(),
    )

    assert decision.terminal_lateral_delta_m == 0.0
    assert decision.terminal_heading_delta_rad == 0.0
    assert decision.terminal_heading_degradation_rad == 0.0
    assert decision.terminal_rejoin_time_s == 0.0
    assert decision.residual_scale == 0.0
    assert decision.residual_refinement_rollouts == 0
    assert not decision.terminal_reentry_gate_passed
    assert decision.rollout_evaluation_count == 0


def test_every_fallback_reports_the_configured_robust_gain_requirement():
    config = _selection_config(
        base_error_bound_s=0.003,
        candidate_error_bound_s=0.004,
        minimum_robust_time_gain_s=0.005,
    )
    scan = _scan(age=0.051, config=config)

    decision = evaluate_sn_lptg(
        scan,
        0.10,
        2.0,
        2.0,
        0.20,
        config=config,
    )

    assert not decision.admitted
    assert decision.reason == "stale_scan"
    assert decision.required_time_gain_s == pytest.approx(0.012)


def test_braking_latency_does_not_double_charge_rollout_control_delay(
    monkeypatch,
):
    config = _selection_config(
        control_delay_s=0.10,
        compute_budget_ms=15.0,
    )
    scan = _scan(age=0.020, config=config)
    observed_latency = []

    def capture_braking_limit(stopping_room_m, latency_s, config=None):
        observed_latency.append(float(latency_s))
        return np.full_like(
            np.asarray(stopping_room_m, dtype=np.float64),
            3.2,
        )

    monkeypatch.setattr(
        sn_lptg_module,
        "braking_speed_limit",
        capture_braking_limit,
    )

    evaluate_sn_lptg(
        scan,
        0.10,
        2.0,
        2.0,
        0.20,
        config=config,
    )

    assert observed_latency
    assert observed_latency == pytest.approx(
        [0.020 + 0.015] * len(observed_latency)
    )
