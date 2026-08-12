"""Formal identity tests for the bounded local time-gain v9 candidate."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.case_runner import (
    _expected_control_roles,
    build_production_runner,
)
from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters
from vda_rhp_benchmark.offline_evaluator import _expected_controller_mode
from vda_rhp_benchmark.runtime_config import (
    load_gate_set,
    load_method_topic_profile,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
CASES_ROOT = PACKAGE_ROOT / "config/cases"
LOCAL_STATE_TOPIC = "/mapless_rh/local_time_gain_state"
CASES = (
    (
        "mco_mapless_rh_continuous_60s.yaml",
        "mco_mapless_rh_local_time_gain_60s.yaml",
        "mco_mapless_rh_local_time_gain_60s",
        "mapless_rh_local_time_gain_mco_60s",
        60.0,
        161,
    ),
    (
        "mco_mapless_rh_continuous_lap.yaml",
        "mco_mapless_rh_local_time_gain_lap.yaml",
        "mco_mapless_rh_local_time_gain_lap",
        "mapless_rh_local_time_gain_mco_lap",
        120.0,
        162,
    ),
)


def raw_manifest(name):
    return yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))


def controller(raw):
    return next(
        process
        for process in raw["processes"]
        if process["role"] == "controller"
    )


@pytest.mark.parametrize(
    "v8_name,v9_name,case_id,run_id,duration_s,domain",
    CASES,
)
def test_v9_changes_only_identity_evidence_and_explicit_selector_parameters(
    v8_name,
    v9_name,
    case_id,
    run_id,
    duration_s,
    domain,
):
    v8 = raw_manifest(v8_name)
    v9 = raw_manifest(v9_name)
    parsed = CaseManifest.from_dict(v9)
    v8_controller = controller(v8)
    v9_controller = controller(v9)
    v8_parameters = ros_parameters(v8_controller["argv"])
    v9_parameters = ros_parameters(v9_controller["argv"])
    selector_parameters = {
        name: value
        for name, value in v9_parameters.items()
        if name.startswith("local_time_gain_")
    }

    assert parsed.case_id == case_id
    assert parsed.run_id == run_id
    assert parsed.method == "mapless_rh_local_time_gain_v9"
    assert parsed.duration_s == duration_s
    assert parsed.ros_domain_id == domain
    assert parsed.vehicle_ros_domain_id == 10
    assert parsed.topics[-1] == LOCAL_STATE_TOPIC
    assert tuple(parsed.topics[:-1]) == tuple(v8["topics"])
    assert v9_controller["argv"][1:4] == [
        "run",
        "spaceracing_2026",
        "mapless_rh_local_time_gain",
    ]
    assert {
        name: value
        for name, value in v9_parameters.items()
        if not name.startswith("local_time_gain_")
    } == v8_parameters
    assert selector_parameters == {
        "local_time_gain_enabled": "true",
        "local_time_gain_apex_speed_decoupling_enabled": "true",
        "local_time_gain_residuals_csv": (
            "0.0,0.035,-0.035,0.070,-0.070"
        ),
        "local_time_gain_prediction_horizon_s": "0.90",
        "local_time_gain_prediction_dt_s": "0.05",
        "local_time_gain_control_delay_s": "0.10",
        "local_time_gain_maximum_scan_age_s": "0.05",
        "local_time_gain_compute_budget_ms": "5.0",
        "local_time_gain_confirm_scans": "2",
        "local_time_gain_straight_stitch_enabled": "false",
        "local_time_gain_straight_stitch_admission_rad": "0.0175",
        "local_time_gain_straight_stitch_hold_rad": "0.0175",
        "local_time_gain_straight_stitch_filtered_rad": "0.020",
        "local_time_gain_straight_stitch_maximum_slope_radps": "0.25",
        "local_time_gain_straight_stitch_confirm_frames": "2",
        "local_time_gain_straight_stitch_open_confirm_frames": "3",
        "local_time_gain_minimum_abs_base_steering_rad": "0.060",
        "local_time_gain_wheelbase_m": "0.25",
        "local_time_gain_vehicle_length_m": "0.55",
        "local_time_gain_vehicle_width_m": "0.293",
        "local_time_gain_laser_x_offset_m": "0.12",
        "local_time_gain_minimum_clearance_m": "0.05",
        "local_time_gain_clearance_comparison_tolerance_m": "1e-9",
        "local_time_gain_minimum_forward_progress_gain_m": "0.002",
        (
            "local_time_gain_minimum_curvature_continuity_gain_inv_m"
        ): "0.02",
        "local_time_gain_minimum_time_gain_score_s": "0.001",
        "local_time_gain_curvature_time_weight_s_m": "0.010",
        "local_time_gain_residual_penalty_s_per_rad": "0.020",
        "local_time_gain_curvature_transition_weight": "0.50",
        "local_time_gain_minimum_speed_mps": "0.10",
        "local_time_gain_range_roi_m": "6.0",
        "local_time_gain_roi_half_angle_rad": "2.40",
        "local_time_gain_minimum_informed_beams": "20",
        "local_time_gain_maximum_scan_points": "360",
        "local_time_gain_phase_entry_rad": "0.080",
        "local_time_gain_phase_apex_rad": "0.140",
        "local_time_gain_phase_exit_rad": "0.100",
        "local_time_gain_phase_release_rad": "0.055",
        "local_time_gain_phase_entry_slope_radps": "0.120",
        "local_time_gain_phase_entry_slope_latch_frames": "2",
        "local_time_gain_phase_apex_slope_radps": "0.080",
        "local_time_gain_phase_exit_slope_radps": "-0.120",
        "local_time_gain_phase_minimum_entry_frames": "6",
        "local_time_gain_phase_minimum_apex_frames": "3",
        "local_time_gain_phase_maximum_apex_frames": "7",
        "local_time_gain_phase_minimum_exit_frames": "2",
        "local_time_gain_phase_residual_target_rad": "0.035",
        "local_time_gain_phase_apex_residual_target_rad": "0.0175",
        "local_time_gain_phase_exit_residual_target_rad": "0.0",
        "local_time_gain_phase_apex_preview_enabled": "true",
        "local_time_gain_phase_apex_preview_confirm_scans": "2",
        (
            "local_time_gain_phase_apex_preview_"
            "residual_target_rad"
        ): "0.012",
        (
            "local_time_gain_phase_apex_preview_"
            "maximum_arm_age_frames"
        ): "2",
        (
            "local_time_gain_phase_apex_preview_"
            "minimum_arm_hold_slope_radps"
        ): "-0.030",
        (
            "local_time_gain_phase_apex_preview_"
            "minimum_certificate_slope_radps"
        ): "0.08",
        (
            "local_time_gain_phase_apex_preview_"
            "minimum_crossing_window_slope_radps"
        ): "0.10",
        (
            "local_time_gain_phase_apex_preview_"
            "maximum_gap_width_bin"
        ): "4",
        (
            "local_time_gain_phase_apex_preview_"
            "maximum_base_clearance_m"
        ): "0.32",
        (
            "local_time_gain_phase_apex_preview_"
            "maximum_continuation_base_clearance_m"
        ): "0.34",
        (
            "local_time_gain_phase_apex_preview_"
            "maximum_crossing_jump_rad"
        ): "0.006",
        (
            "local_time_gain_phase_apex_preview_"
            "maximum_entry_phase_frame"
        ): "9",
        "local_time_gain_phase_residual_slew_per_frame_rad": "0.0175",
        "local_time_gain_phase_clearance_credit_cap_m": "0.035",
        (
            "local_time_gain_phase_clearance_credit_confirmation_frames"
        ): "2",
        "local_time_gain_phase_trend_window_frames": "5",
        "local_time_gain_phase_sign_frames": "3",
        "local_time_gain_phase_apex_continuation_start_frame": "5",
        (
            "local_time_gain_phase_apex_continuation_"
            "minimum_inward_progress_ratio"
        ): "0.94",
        (
            "local_time_gain_phase_apex_continuation_"
            "maximum_clearance_debit_m"
        ): "0.018",
        (
            "local_time_gain_phase_apex_continuation_"
            "minimum_filtered_magnitude_ratio"
        ): "0.90",
        "local_time_gain_state_topic": LOCAL_STATE_TOPIC,
    }
    assert v9_controller["environment"] == v8_controller["environment"]
    assert v9["processes"][0] == v8["processes"][0]
    assert v9["processes"][2] == v8["processes"][2]
    for key in set(v8) - {
        "case_id",
        "run_id",
        "method",
        "ros_domain_id",
        "topics",
        "processes",
    }:
        assert v9[key] == v8[key]
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }
    assert _expected_controller_mode(v9, parsed.method) is None


def test_v9_method_requires_both_parent_and_route_diagnostics():
    profile = load_method_topic_profile(
        "mapless_rh_local_time_gain_v9",
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )
    gates = load_gate_set(
        "mapless_rh_local_time_gain_v9",
        dict(profile),
        share_resolver=lambda _package: str(PACKAGE_ROOT),
    )

    assert tuple(profile)[-3:] == (
        "/battle_fast2/adaptive_speed_debug",
        "/mapless_rh/continuous_state",
        LOCAL_STATE_TOPIC,
    )
    assert gates.method == "mapless_rh_local_time_gain_v9"
    assert gates.required_topics == tuple(profile.items())
    assert tuple(gate.name for gate in gates.metric_gates) == (
        "minimum_clearance_m",
    )


def test_v9_manifest_builds_production_runner(tmp_path):
    parsed = CaseManifest.from_dict(
        raw_manifest("mco_mapless_rh_local_time_gain_60s.yaml")
    )

    runner = build_production_runner(
        parsed,
        tmp_path / "results",
        REPOSITORY_ROOT,
    )

    assert runner.manifest == parsed


def test_aut_v9_lap_changes_only_track_identity_and_bridge_assets():
    raw = raw_manifest("aut_mapless_rh_local_time_gain_lap.yaml")
    mco = raw_manifest("mco_mapless_rh_local_time_gain_lap.yaml")
    parsed = CaseManifest.from_dict(raw)
    bridge = next(
        process
        for process in parsed.processes
        if process.role == "simulator"
    )
    aut_controller = controller(raw)
    mco_controller = controller(mco)
    bridge_parameters = ros_parameters(bridge.argv)

    assert parsed.case_id == "aut_mapless_rh_local_time_gain_lap"
    assert parsed.run_id == "mapless_rh_local_time_gain_aut_lap"
    assert parsed.method == "mapless_rh_local_time_gain_v9"
    assert parsed.track == "aut"
    assert parsed.duration_s == 120.0
    assert parsed.ros_domain_id == 164
    assert parsed.vehicle_ros_domain_id == 10
    assert parsed.topics[-1] == LOCAL_STATE_TOPIC
    assert bridge_parameters["map_base"].endswith("/maps/aut")
    assert bridge_parameters["centerline_csv"].endswith(
        "/maps/aut_centerline.csv"
    )
    assert aut_controller == mco_controller
    assert raw["vehicle_contract_sha256"] == mco["vehicle_contract_sha256"]
    assert _expected_control_roles(parsed) == {
        "/wall_following2": "controller",
        "/vda_rhp_private_drive_relay": "relay",
    }


@pytest.mark.parametrize(
    "method,executable",
    (
        ("mapless_rh_local_time_gain_v9", "mapless_rh_continuous"),
        ("mapless_rh_continuous_v8", "mapless_rh_local_time_gain"),
        ("mapless_rh_highspeed_hybrid", "mapless_rh_local_time_gain"),
    ),
)
def test_v5_v8_v9_executable_identities_cannot_be_crossed(
    method,
    executable,
):
    raw = deepcopy(
        raw_manifest("mco_mapless_rh_local_time_gain_60s.yaml")
    )
    raw["method"] = method
    process = controller(raw)
    process["argv"][
        process["argv"].index("mapless_rh_local_time_gain")
    ] = executable
    if executable == "mapless_rh_continuous":
        stripped = []
        index = 0
        while index < len(process["argv"]):
            if (
                process["argv"][index] == "-p"
                and index + 1 < len(process["argv"])
                and process["argv"][index + 1].startswith(
                    "local_time_gain_"
                )
            ):
                index += 2
                continue
            stripped.append(process["argv"][index])
            index += 1
        process["argv"] = stripped

    with pytest.raises(ValueError, match="method.*controller executable"):
        CaseManifest.from_dict(raw)


def test_v9_console_entry_point_is_explicit():
    setup_source = (
        REPOSITORY_ROOT
        / "src/slash_navigation/spaceracing_2026/setup.py"
    ).read_text(encoding="utf-8")

    assert (
        "mapless_rh_local_time_gain = "
        "spaceracing_2026.mapless_rh_local_time_gain_node:main"
    ) in setup_source
