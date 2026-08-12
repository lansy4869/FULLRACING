from dataclasses import FrozenInstanceError
import math

import pytest

from vda_rhp_benchmark.metrics import (
    ClearanceGeometry,
    ClearanceMeasurement,
    MetricSamples,
    compute_case_metrics,
)


CANONICAL_CLEARANCE_GEOMETRY = ClearanceGeometry(
    vehicle_length_m=0.50,
    vehicle_width_m=0.29,
    laser_x_offset_m=0.12,
)


def clearance_measurements(values, geometry=CANONICAL_CLEARANCE_GEOMETRY):
    return [ClearanceMeasurement(value, geometry) for value in values]


def complete_samples():
    return {
        "sim_time_s": [10.0, 11.0, 12.0, 13.0],
        "wall_elapsed_s": [0.0, 2.0, 4.0, 6.0],
        "collision_count": [0, 0, 0, 0],
        "reset_count": [0, 0, 0, 0],
        "command_finite": [True, True, True, True],
        "command_speed_mps": [0.0, 1.0, 2.0, 3.0],
        "command_steering_rad": [-0.4, -0.2, 0.1, 0.3],
        "candidate_total": [4, 2, 3, 3],
        "candidate_feasible": [3, 2, 1, 3],
        "committed_valid": [True, True, True, False],
        "commit_reused": [False, False, True, False],
        "trajectory_switched": [True, True, False, False],
        "commit_progress": [0.10, 0.20, 0.50, 0.60],
        "commit_displacement_m": [0.0, 0.5, 1.0, 2.0],
        "commit_discontinuity_m": [0.02, 0.08, 0.0, 0.0],
        "fallback": [False, False, True, False],
        "emergency_brake": [False, False, False, True],
        "independent_map_clearance_m": clearance_measurements(
            [0.8, 0.7, 0.6, 0.5]
        ),
        "independent_scan_clearance_m": clearance_measurements(
            [0.9, 0.4, 0.7, 0.6]
        ),
        "planner_reported_clearance_m": [5.0, 5.0, 5.0, 5.0],
        "curvature_1pm": [-2.0, 1.0, 3.0, -4.0],
        "curvature_rate_1pm2": [0.0, -5.0, 2.0, 1.0],
        "lateral_error_m": [-0.1, 0.1, -0.1, 0.1],
        "heading_error_rad": [0.0, 0.2, -0.2, 0.0],
        "tracking_error_valid": [True, True, True, True],
        "adaptive_enabled": [True, True, True, True],
        "adaptive_evaluated": [True, True, True, False],
        "adaptive_consistency_valid": [True, True, False, False],
        "adaptive_consistency": [0.2, 0.4, 0.0, 0.0],
        "adaptive_triggered": [False, True, False, False],
        "adaptive_consecutive": [1, 3, 0, 0],
        "adaptive_hold_elapsed_s": [0.1, 0.6, 0.7, 0.0],
        "adaptive_hold_satisfied": [False, True, True, False],
        "mpc_attempted": [False, True, True, True],
        "mpc_success": [False, True, False, True],
        "mpc_solve_s": [0.0, 0.01, 0.20, 0.03],
        "mpc_deadline_missed": [False, False, True, False],
        "mpc_workspace_reused": [False, False, True, True],
        "planner_elapsed_s": [0.01, 0.02, 0.03, 0.08],
        "planner_deadline_s": [0.05, 0.05, 0.05, 0.05],
        "scan_stamp_s": [9.90, 10.88, 11.86, 12.84],
        "scan_observed_ros_s": [10.0, 11.0, 12.0, 13.0],
        "odom_stamp_s": [9.95, 10.94, 11.93, 12.92],
        "odom_observed_ros_s": [10.0, 11.0, 12.0, 13.0],
        "progress": [0.10, 0.20, 0.35, 0.60],
        "lap_count": [0, 0, 1, 1],
        "last_lap_time_s": [0.0, 0.0, 11.75, 11.75],
        "speed_mps": [0.0, 1.0, 2.0, 4.0],
    }


def test_compute_case_metrics_covers_all_available_design_metrics():
    metrics = compute_case_metrics(complete_samples())

    assert metrics.sample_count == 4
    assert metrics.collision_count == 0
    assert metrics.reset_count == 0
    assert metrics.command_finite_violations == 0
    assert metrics.maximum_command_speed_mps == 3.0
    assert metrics.maximum_absolute_steering_rad == 0.4
    assert metrics.candidate_feasible_rate == 0.75
    assert metrics.committed_coverage == 0.75
    assert metrics.commit_reuse_rate == 0.25
    assert metrics.commit_switch_rate == 0.50
    assert metrics.commit_progress_p50 == pytest.approx(0.35)
    assert metrics.commit_displacement_p95_m == pytest.approx(1.85)
    assert metrics.commit_handoff_discontinuity_p95_m == pytest.approx(0.077)
    assert metrics.maximum_commit_handoff_discontinuity_m == 0.08
    assert metrics.fallback_rate == 0.25
    assert metrics.emergency_brake_rate == 0.25
    assert metrics.minimum_clearance_m == 0.4
    assert metrics.planner_clearance_discrepancy_max_m == 4.6
    assert metrics.maximum_absolute_curvature_1pm == 4.0
    assert metrics.maximum_absolute_curvature_rate_1pm2 == 5.0
    assert metrics.lateral_error_rms_m == pytest.approx(0.1)
    assert metrics.heading_error_rms_rad == pytest.approx(math.sqrt(0.02))
    assert metrics.tracking_error_valid_rate == 1.0
    assert metrics.adaptive_enabled_rate == 1.0
    assert metrics.adaptive_evaluation_rate == 0.75
    assert metrics.adaptive_consistency_valid_rate == pytest.approx(2.0 / 3.0)
    assert metrics.adaptive_consistency_p50 == pytest.approx(0.3)
    assert metrics.adaptive_consistency_p95 == pytest.approx(0.39)
    assert metrics.adaptive_trigger_rate == pytest.approx(1.0 / 3.0)
    assert metrics.adaptive_trigger_to_switch_success_rate == 1.0
    assert metrics.adaptive_switch_rate == 0.25
    assert metrics.mpc_attempt_rate == 0.75
    assert metrics.mpc_success_rate == pytest.approx(2.0 / 3.0)
    assert metrics.mpc_solve_p95_s == pytest.approx(0.183)
    assert metrics.mpc_solve_p99_s == pytest.approx(0.1966)
    assert metrics.mpc_internal_deadline_miss_rate == pytest.approx(1.0 / 3.0)
    assert metrics.mpc_workspace_reuse_rate == pytest.approx(2.0 / 3.0)
    assert metrics.planner_latency_p50_s == pytest.approx(0.025)
    assert metrics.planner_latency_p95_s == pytest.approx(0.0725)
    assert metrics.planner_latency_p99_s == pytest.approx(0.0785)
    assert metrics.deadline_miss_rate == 0.25
    assert metrics.scan_age_p95_s == pytest.approx(0.157)
    assert metrics.scan_age_slope_s_per_s == pytest.approx(0.01)
    assert metrics.odom_age_p95_s == pytest.approx(0.0785)
    assert metrics.odom_age_slope_s_per_s == pytest.approx(0.005)
    assert metrics.progress_delta == pytest.approx(0.5)
    assert metrics.progress_final == 0.6
    assert metrics.lap_count == 1
    assert metrics.first_lap_time_s == 11.75
    assert metrics.speed_p50_mps == pytest.approx(1.5)
    assert metrics.speed_p90_mps == pytest.approx(3.4)
    assert metrics.speed_p99_mps == pytest.approx(3.94)
    assert metrics.real_time_factor == pytest.approx(0.5)
    with pytest.raises(FrozenInstanceError):
        metrics.sample_count = 0


def test_metric_samples_are_immutable_and_mapping_input_is_normalized():
    samples = MetricSamples.from_mapping(complete_samples())

    assert isinstance(samples.sim_time_s, tuple)
    assert samples.sim_time_s == (10.0, 11.0, 12.0, 13.0)
    with pytest.raises(FrozenInstanceError):
        samples.sim_time_s = ()
    assert compute_case_metrics(samples) == compute_case_metrics(complete_samples())


def test_direct_metric_samples_cannot_bypass_strict_normalization():
    samples = MetricSamples(
        sim_time_s=(0.0, 1.0),
        wall_elapsed_s=(0.0, 1.0),
        speed_mps=(1.0,),
    )

    with pytest.raises(ValueError, match="equal length"):
        compute_case_metrics(samples)


def test_direct_metric_samples_rejects_detached_clearance_geometry():
    with pytest.raises(TypeError, match="clearance_geometry"):
        MetricSamples(
            sim_time_s=(0.0, 1.0),
            wall_elapsed_s=(0.0, 1.0),
            clearance_geometry=CANONICAL_CLEARANCE_GEOMETRY,
        )


def test_method_specific_series_remain_explicitly_unavailable():
    metrics = compute_case_metrics(
        {
            "sim_time_s": [0.0, 1.0],
            "wall_elapsed_s": [0.0, 2.0],
            "collision_count": [0, 0],
            "reset_count": [0, 0],
            "command_finite": [True, True],
            "command_speed_mps": [0.0, 0.0],
            "command_steering_rad": [0.0, 0.0],
        }
    )

    assert metrics.candidate_feasible_rate is None
    assert metrics.committed_coverage is None
    assert metrics.minimum_clearance_m is None
    assert metrics.planner_latency_p99_s is None
    assert metrics.scan_age_p95_s is None
    assert metrics.progress_final is None
    assert metrics.speed_p99_mps is None
    assert metrics.real_time_factor == 0.5


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("speed_mps", [1.0], "equal length"),
        ("speed_mps", [1.0, float("nan"), 2.0, 3.0], "finite"),
        ("sim_time_s", [0.0, 2.0, 1.0, 3.0], "sim_time_s"),
        ("wall_elapsed_s", [0.0, 2.0, 2.0, 6.0], "wall_elapsed_s"),
        ("candidate_feasible", [1, 2.0, 0, 1], "integer"),
        ("collision_count", [0, -1, 0, 0], "collision_count"),
    ],
)
def test_metrics_reject_unequal_nonfinite_or_invalid_evidence(field, value, match):
    samples = complete_samples()
    samples[field] = value

    with pytest.raises((TypeError, ValueError), match=match):
        compute_case_metrics(samples)


def test_metrics_reject_unknown_fields_and_incomplete_age_pairs():
    samples = complete_samples()
    samples["typo_metric"] = [0.0] * 4
    with pytest.raises(ValueError, match="unknown metric sample"):
        compute_case_metrics(samples)

    samples = complete_samples()
    samples.pop("scan_observed_ros_s")
    with pytest.raises(ValueError, match="scan.*pair"):
        compute_case_metrics(samples)


def test_first_lap_time_uses_the_first_native_zero_to_one_transition():
    metrics = compute_case_metrics(
        {
            "sim_time_s": [0.0, 5.0, 12.5, 14.0, 24.0],
            "wall_elapsed_s": [0.0, 1.0, 2.0, 3.0, 4.0],
            "lap_count": [0, 0, 1, 1, 2],
            "last_lap_time_s": [0.0, 0.0, 12.5, 12.5, 11.5],
        }
    )

    assert metrics.lap_count == 2
    assert metrics.first_lap_time_s == 12.5


def test_first_lap_time_is_unavailable_until_a_lap_completes():
    metrics = compute_case_metrics(
        {
            "sim_time_s": [0.0, 1.0, 2.0],
            "wall_elapsed_s": [0.0, 1.0, 2.0],
            "lap_count": [0, 0, 0],
            "last_lap_time_s": [0.0, 0.0, 0.0],
        }
    )

    assert metrics.lap_count == 0
    assert metrics.first_lap_time_s is None


@pytest.mark.parametrize(
    "sim_time_s,lap_count,last_lap_time_s,match",
    [
        ([2.0, 3.0], [1, 1], [1.0, 1.0], "start at zero"),
        ([0.0, 1.0], [0, 0], [0.0, 0.5], "before.*completed lap"),
        ([0.0, 1.0], [0, 1], [0.0, 0.0], "positive"),
        ([0.0, 1.0], [0, 2], [0.0, 0.8], "increment.*one"),
        ([0.0, 1.0, 2.0], [0, 1, 1], [0.0, 0.8, 0.9], "latched"),
        ([0.0, 1.0], [0, 1], [0.0, 1.1], "sim_time_s"),
    ],
)
def test_first_lap_time_rejects_incoherent_native_status_evidence(
    sim_time_s, lap_count, last_lap_time_s, match
):
    with pytest.raises(ValueError, match=match):
        compute_case_metrics(
            {
                "sim_time_s": sim_time_s,
                "wall_elapsed_s": list(range(len(sim_time_s))),
                "lap_count": lap_count,
                "last_lap_time_s": last_lap_time_s,
            }
        )


def test_last_lap_time_requires_lap_count_evidence():
    with pytest.raises(ValueError, match="lap timing.*pair"):
        compute_case_metrics(
            {
                "sim_time_s": [0.0, 1.0],
                "wall_elapsed_s": [0.0, 1.0],
                "last_lap_time_s": [0.0, 0.5],
            }
        )


def test_command_finiteness_is_explicit_hard_failure_evidence():
    samples = complete_samples()
    samples["command_finite"] = [True, False, True, False]

    metrics = compute_case_metrics(samples)

    assert metrics.command_finite_violations == 2


def test_candidate_feasible_rate_uses_candidate_counts_not_frame_coverage():
    samples = complete_samples()
    samples["candidate_total"] = [10, 1, 1, 0]
    samples["candidate_feasible"] = [5, 1, 1, 0]

    metrics = compute_case_metrics(samples)

    assert metrics.candidate_feasible_rate == pytest.approx(7.0 / 12.0)
    assert metrics.candidate_feasible_rate != 0.75


def test_candidate_counts_validate_pairs_bounds_and_zero_denominator():
    samples = complete_samples()
    samples.pop("candidate_total")
    with pytest.raises(ValueError, match="candidate.*pair"):
        compute_case_metrics(samples)

    samples = complete_samples()
    samples["candidate_feasible"][1] = samples["candidate_total"][1] + 1
    with pytest.raises(ValueError, match="feasible.*total"):
        compute_case_metrics(samples)

    samples = complete_samples()
    samples["candidate_total"] = [0, 0, 0, 0]
    samples["candidate_feasible"] = [0, 0, 0, 0]
    assert compute_case_metrics(samples).candidate_feasible_rate is None


def test_tracking_rms_uses_only_explicitly_valid_frames():
    samples = complete_samples()
    samples["lateral_error_m"] = [0.1, 99.0, -0.1, 99.0]
    samples["heading_error_rad"] = [0.2, 99.0, -0.2, 99.0]
    samples["tracking_error_valid"] = [True, False, True, False]

    metrics = compute_case_metrics(samples)

    assert metrics.tracking_error_valid_rate == 0.5
    assert metrics.lateral_error_rms_m == pytest.approx(0.1)
    assert metrics.heading_error_rms_rad == pytest.approx(0.2)

    samples["tracking_error_valid"] = [False] * 4
    metrics = compute_case_metrics(samples)
    assert metrics.lateral_error_rms_m is None
    assert metrics.heading_error_rms_rad is None


def test_future_audit_series_fail_closed_on_missing_or_incoherent_fields():
    samples = complete_samples()
    samples.pop("mpc_solve_s")
    with pytest.raises(ValueError, match="MPC audit.*complete group"):
        compute_case_metrics(samples)

    samples = complete_samples()
    samples["mpc_attempted"][0] = False
    samples["mpc_success"][0] = True
    with pytest.raises(ValueError, match="outcome.*attempted"):
        compute_case_metrics(samples)

    samples = complete_samples()
    samples["adaptive_enabled"][1] = False
    with pytest.raises(ValueError, match="evaluation requires adaptive mode"):
        compute_case_metrics(samples)


def test_fixed_handoff_retains_ab_metrics_without_fake_adaptive_scores():
    samples = complete_samples()
    for name in (
        "adaptive_enabled",
        "adaptive_evaluated",
        "adaptive_consistency_valid",
        "adaptive_triggered",
        "adaptive_hold_satisfied",
    ):
        samples[name] = [False] * 4
    for name in (
        "adaptive_consistency",
        "adaptive_consecutive",
        "adaptive_hold_elapsed_s",
    ):
        samples[name] = [0] * 4

    metrics = compute_case_metrics(samples)

    assert metrics.adaptive_enabled_rate == 0.0
    assert metrics.adaptive_evaluation_rate is None
    assert metrics.adaptive_consistency_p95 is None
    assert metrics.adaptive_trigger_rate is None
    assert metrics.commit_handoff_discontinuity_p95_m == pytest.approx(0.077)


def test_clearance_uses_independent_minimum_and_not_planner_self_report():
    samples = complete_samples()
    samples["independent_map_clearance_m"] = clearance_measurements(
        [0.8, 0.8, 0.8, 0.8]
    )
    samples["independent_scan_clearance_m"] = clearance_measurements(
        [0.42, 0.7, 0.6, 0.5]
    )
    samples["planner_reported_clearance_m"] = [100.0] * 4

    metrics = compute_case_metrics(samples)

    assert metrics.minimum_clearance_m == 0.42
    assert metrics.planner_clearance_discrepancy_max_m == 99.58


def test_clearance_requires_both_independent_sources():
    samples = complete_samples()
    samples.pop("independent_scan_clearance_m")

    metrics = compute_case_metrics(samples)

    assert metrics.minimum_clearance_m is None
    assert metrics.planner_clearance_discrepancy_max_m is None


def test_independent_clearance_requires_immutable_geometry_provenance():
    samples = complete_samples()
    samples["independent_scan_clearance_m"] = clearance_measurements(
        [0.9, 0.4, 0.7, 0.6],
        geometry=ClearanceGeometry(
            vehicle_length_m=0.10,
            vehicle_width_m=0.10,
            laser_x_offset_m=0.12,
        ),
    )

    with pytest.raises(ValueError, match="clearance.*geometry|inconsistent"):
        compute_case_metrics(samples)


def test_independent_clearance_rejects_bare_scalars_and_detached_geometry():
    samples = complete_samples()
    samples["independent_map_clearance_m"] = [0.8, 0.7, 0.6, 0.5]
    samples["independent_scan_clearance_m"] = [0.9, 0.4, 0.7, 0.6]
    samples["clearance_geometry"] = {
        "vehicle_length_m": 0.50,
        "vehicle_width_m": 0.29,
        "laser_x_offset_m": 0.12,
    }

    with pytest.raises((TypeError, ValueError), match="measurement|unknown"):
        compute_case_metrics(samples)


@pytest.mark.parametrize(
    "stamp_field,observed_field",
    [
        ("scan_stamp_s", "scan_observed_ros_s"),
        ("odom_stamp_s", "odom_observed_ros_s"),
    ],
)
def test_transport_age_rejects_observation_before_ros_stamp(
    stamp_field, observed_field
):
    samples = complete_samples()
    samples[stamp_field][0] = samples[observed_field][0] + 0.1

    with pytest.raises(ValueError, match="negative.*age"):
        compute_case_metrics(samples)
