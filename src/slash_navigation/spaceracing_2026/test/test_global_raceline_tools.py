import math
import sys
from pathlib import Path

import numpy as np
import pytest


WS_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = WS_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
PACKAGE_SRC = WS_ROOT / "src" / "slash_navigation" / "spaceracing_2026"
if str(PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(PACKAGE_SRC))


def _oval_reftrack(n=96, rx=12.0, ry=6.0, width=2.8):
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack(
        (
            rx * np.cos(theta),
            ry * np.sin(theta),
            np.full(n, width),
            np.full(n, width),
        )
    )


def test_min_curvature_export_has_required_columns_and_safe_clearance():
    module = pytest.importorskip(
        "generate_min_curvature_raceline",
        reason="legacy offline raceline generator is not part of the runtime package",
    )
    build_min_curvature_raceline = module.build_min_curvature_raceline

    result = build_min_curvature_raceline(
        _oval_reftrack(),
        vehicle_width=0.31,
        vehicle_length=0.58,
        minimum_clearance=0.40,
        localization_margin=0.03,
        tracking_margin=0.05,
        map_error_margin=0.02,
        stepsize=0.5,
    )

    required = (
        "s",
        "x",
        "y",
        "yaw",
        "curvature",
        "left_clearance",
        "right_clearance",
    )
    assert all(name in result for name in required)
    assert len(result["s"]) > 100
    assert np.all(np.diff(result["s"]) > 0.0)
    assert float(np.min(result["left_clearance"])) >= 0.40
    assert float(np.min(result["right_clearance"])) >= 0.40


def test_speed_profile_respects_lateral_accel_and_longitudinal_limits():
    module = pytest.importorskip(
        "generate_min_time_speed_profile",
        reason="legacy offline speed-profile generator is not part of the runtime package",
    )
    build_speed_profile = module.build_speed_profile

    s = np.linspace(0.0, 50.0, 101)
    curvature = np.zeros_like(s)
    curvature[35:55] = 0.55
    profile = build_speed_profile(
        s=s,
        curvature=curvature,
        max_speed=5.0,
        min_speed=0.6,
        ay_max=3.5,
        ax_accel_max=1.8,
        ax_brake_max=2.4,
    )

    v = profile["v_ref"]
    ax = profile["ax_ref"]
    ds = np.diff(s)
    assert np.max(v) <= 5.0 + 1e-6
    assert np.min(v) >= 0.6 - 1e-6
    assert np.max(v[curvature > 0.0] ** 2 * curvature[curvature > 0.0]) <= 3.5 + 1e-6
    accel = (v[1:] ** 2 - v[:-1] ** 2) / np.maximum(2.0 * ds, 1e-9)
    assert np.max(accel) <= 1.8 + 1e-6
    assert np.min(accel) >= -2.4 - 1e-6
    assert np.count_nonzero(profile["braking_flag"]) > 0
    assert np.allclose(ax[1:], accel, atol=1e-6)


def test_vehicle_dynamics_config_uses_f1tenth_defaults():
    module = pytest.importorskip(
        "identify_vehicle_dynamics",
        reason="legacy offline identification tool is not part of the runtime package",
    )
    f1tenth_default_vehicle_config = module.f1tenth_default_vehicle_config

    cfg = f1tenth_default_vehicle_config()
    assert math.isclose(cfg["wheelbase_m"], 0.15875 + 0.17145)
    assert math.isclose(cfg["vehicle_width_m"], 0.31)
    assert math.isclose(cfg["vehicle_length_m"], 0.58)
    assert math.isclose(cfg["max_steering_angle_rad"], 0.4189)
    assert math.isclose(cfg["max_steering_rate_radps"], 3.2)
    assert math.isclose(cfg["max_accel_mps2"], 9.51)


def test_map_distance_field_checks_vehicle_footprint_clearance(tmp_path):
    from PIL import Image

    module = pytest.importorskip(
        "generate_min_curvature_raceline",
        reason="legacy offline raceline generator is not part of the runtime package",
    )
    footprint_clearance_from_map = module.footprint_clearance_from_map
    load_map_distance_field = module.load_map_distance_field

    img = np.full((100, 100), 255, dtype=np.uint8)
    img[0, :] = 0
    img[-1, :] = 0
    img[:, 0] = 0
    img[:, -1] = 0
    image_path = tmp_path / "map.png"
    Image.fromarray(img).save(image_path)
    yaml_path = tmp_path / "map.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "image: map.png",
                "resolution: 0.1",
                "origin: [0.0, 0.0, 0.0]",
                "occupied_thresh: 0.45",
                "free_thresh: 0.196",
            ]
        ),
        encoding="utf-8",
    )

    field = load_map_distance_field(yaml_path)
    clear = footprint_clearance_from_map(
        points=np.asarray([[5.0, 5.0], [0.7, 5.0]], dtype=float),
        yaw=np.asarray([0.0, 0.0], dtype=float),
        distance_field=field,
        vehicle_width=0.3,
        vehicle_length=0.5,
    )

    assert clear[0] > 4.0
    assert 0.2 < clear[1] < 0.7


def test_global_advisor_projects_pose_and_forward_reference(tmp_path):
    from spaceracing_2026.global_raceline_advisor import (
        load_global_trajectory,
        project_pose_to_reference,
    )

    csv_path = tmp_path / "traj.csv"
    csv_path.write_text(
        "\n".join(
            [
                "s,x,y,yaw,curvature,v_ref,ax_ref,braking_flag,left_clearance,right_clearance",
                "0,0,0,0,0.0,5.0,0,0,0.8,0.8",
                "1,1,0,0,0.0,5.0,0,0,0.8,0.8",
                "2,2,0,0,0.0,4.0,-1,1,0.8,0.8",
                "3,3,0,0,0.0,4.0,0,0,0.8,0.8",
            ]
        ),
        encoding="utf-8",
    )
    traj = load_global_trajectory(csv_path)
    state = project_pose_to_reference(traj, x=0.9, y=0.2, yaw=0.05, speed=3.0, lookahead_s=1.0)

    assert state.valid
    assert state.nearest_index == 1
    assert state.reference_index == 2
    assert state.current_s == 1.0
    assert state.current_d > 0.0
    assert state.reference_speed == 4.0
    assert state.braking_flag == 1.0
    assert not state.reference_behind_vehicle


def test_global_speed_advisor_uses_minimum_speed_in_preview_window(tmp_path):
    from spaceracing_2026.global_raceline_advisor import (
        load_global_trajectory,
        project_pose_to_reference,
    )

    csv_path = tmp_path / "traj.csv"
    csv_path.write_text(
        "\n".join(
            [
                "s,x,y,yaw,curvature,v_ref,ax_ref,braking_flag,left_clearance,right_clearance",
                "0,0,0,0,0.0,5.0,0,0,0.8,0.8",
                "1,1,0,0,0.0,5.0,0,0,0.8,0.8",
                "2,2,0,0,0.0,5.0,0,0,0.8,0.8",
                "3,3,0,0,0.8,2.4,-2,1,0.8,0.8",
                "4,4,0,0,0.8,2.4,0,0,0.8,0.8",
                "5,5,0,0,0.0,5.0,2,0,0.8,0.8",
            ]
        ),
        encoding="utf-8",
    )
    traj = load_global_trajectory(csv_path)
    short = project_pose_to_reference(
        traj, x=0.1, y=0.0, yaw=0.0, speed=5.0, lookahead_s=1.0, speed_preview_s=1.5
    )
    long = project_pose_to_reference(
        traj, x=0.1, y=0.0, yaw=0.0, speed=5.0, lookahead_s=1.0, speed_preview_s=4.0
    )

    assert short.reference_speed == 5.0
    assert short.braking_flag == 0.0
    assert long.reference_speed == 2.4
    assert long.braking_flag == 1.0
    assert math.isclose(long.reference_curvature, 0.8)


def test_global_preview_points_include_gain_metadata(tmp_path):
    from spaceracing_2026.global_raceline_advisor import (
        load_global_trajectory,
        preview_points_for_pose,
    )

    csv_path = tmp_path / "fixed5.csv"
    csv_path.write_text(
        "\n".join(
            [
                "s,x,y,yaw,curvature,v_ref,ax_ref,braking_flag,left_clearance,right_clearance,local_length_gain,advisor_gain_allowed",
                "0,0,0,0,0.0,5.0,0,0,0.8,0.8,0.00,0",
                "1,1,0,0,0.0,5.0,0,0,0.8,0.8,0.02,1",
                "2,2,0,0,0.0,5.0,0,0,0.8,0.8,0.03,1",
                "3,3,0,0,0.0,5.0,0,0,0.8,0.8,0.00,0",
                "4,4,0,0,0.0,5.0,0,0,0.8,0.8,0.00,0",
            ]
        ),
        encoding="utf-8",
    )
    traj = load_global_trajectory(csv_path)
    previews = preview_points_for_pose(
        traj,
        x=0.0,
        y=0.0,
        yaw=0.0,
        lookahead_distances=(1.0, 2.0, 3.0),
    )

    assert len(previews) == 3
    assert previews[0]["local_x"] > 0.0
    assert previews[0]["advisor_gain_allowed"] == 1.0
    assert previews[1]["local_length_gain"] > 0.0
    assert previews[2]["reference_index"] == 3
    assert previews[2]["advisor_gain_allowed"] == 1.0
    assert previews[2]["local_length_gain"] > 0.0


def test_advisor_candidate_lock_requires_meaningful_cost_improvement():
    from spaceracing_2026.advisor_candidate_scoring import (
        AdvisorSnapshot,
        Candidate,
        select_advisor_candidate,
    )

    advisor = AdvisorSnapshot(valid=True, target_heading_local=0.0, desired_d=0.0, reference_speed=5.0)
    previous = Candidate(candidate_id=1, gap_id=0, index=90, angle=0.0, predicted_d=0.0, predicted_progress=3.0)
    slightly_better = Candidate(candidate_id=2, gap_id=0, index=86, angle=0.04, predicted_d=0.02, predicted_progress=3.02)
    previous_cost = 0.0

    selected, debug = select_advisor_candidate(
        [previous, slightly_better],
        advisor,
        previous_candidate_id=1,
        previous_candidate_cost=previous_cost,
        hold_active=True,
        switch_hysteresis=0.2,
    )

    assert selected.candidate_id == 1
    assert debug["switch_reason"] == "hold_hysteresis"

    much_better = Candidate(candidate_id=3, gap_id=0, index=80, angle=0.10, predicted_d=0.0, predicted_progress=4.0)
    selected, debug = select_advisor_candidate(
        [previous, much_better],
        advisor,
        previous_candidate_id=1,
        previous_candidate_cost=previous_cost,
        hold_active=True,
        switch_hysteresis=0.2,
    )

    assert selected.candidate_id == 3
    assert debug["switch_reason"] == "cost_improved"


def test_advisor_candidate_scoring_rejects_corridor_violation():
    from spaceracing_2026.advisor_candidate_scoring import (
        AdvisorSnapshot,
        Candidate,
        select_advisor_candidate,
    )

    advisor = AdvisorSnapshot(
        valid=True,
        target_heading_local=0.0,
        desired_d=0.0,
        current_d=0.20,
        corridor_d_min=-0.30,
        corridor_d_max=0.30,
        reference_speed=5.0,
    )
    safe_recovery = Candidate(
        candidate_id=1,
        gap_id=0,
        index=86,
        angle=-0.06,
        predicted_d=0.05,
        predicted_progress=2.2,
        clearance=0.7,
    )
    fast_outside = Candidate(
        candidate_id=2,
        gap_id=0,
        index=94,
        angle=0.02,
        predicted_d=0.42,
        predicted_progress=3.0,
        clearance=0.7,
    )

    selected, _debug = select_advisor_candidate([safe_recovery, fast_outside], advisor)

    assert selected.candidate_id == 1


def test_guided_candidates_use_multiple_lookaheads_and_reject_unsafe():
    from spaceracing_2026.advisor_candidate_scoring import (
        GuidedCandidateConfig,
        generate_guided_candidates,
    )

    preview = [
        {"local_x": 1.0, "local_y": 0.0, "heading_error": 0.0, "reference_index": 10, "reference_speed": 5.0},
        {"local_x": 3.0, "local_y": 0.25, "heading_error": 0.04, "reference_index": 20, "reference_speed": 5.0},
        {"local_x": 5.0, "local_y": 0.35, "heading_error": 0.06, "reference_index": 30, "reference_speed": 4.0},
        {"local_x": -1.0, "local_y": 0.0, "heading_error": 0.0, "reference_index": 40, "reference_speed": 5.0},
    ]
    scan_ranges = np.full(181, 5.0)
    scan_ranges[90 + 2] = 0.30
    cfg = GuidedCandidateConfig(
        lateral_offsets=(-0.15, 0.0, 0.15),
        clearance_threshold=0.45,
        vehicle_width=0.29,
        wheelbase=0.33,
        rollout_horizon_s=0.8,
    )

    candidates, rejected = generate_guided_candidates(
        preview,
        scan_ranges,
        cfg,
        current_speed=5.0,
        current_steering=0.0,
        previous_reference_index=9,
    )

    assert len(candidates) >= 4
    assert len({round(c.predicted_progress, 1) for c in candidates}) >= 2
    assert any(reason == "behind_vehicle" for reason in rejected)
    assert all(c.minimum_predicted_footprint_clearance >= cfg.clearance_threshold for c in candidates)
    assert all(c.source.startswith("global") for c in candidates)


def test_guided_candidates_must_beat_base_before_selection():
    from spaceracing_2026.advisor_candidate_scoring import (
        AdvisorSnapshot,
        Candidate,
        filter_guided_candidates_against_base,
    )

    advisor = AdvisorSnapshot(valid=True, target_heading_local=0.0, desired_d=0.0, reference_speed=5.0)
    base = Candidate(
        candidate_id=1,
        gap_id=0,
        index=90,
        angle=0.03,
        predicted_d=0.05,
        predicted_progress=2.45,
        predicted_path_length=2.60,
        clearance=0.55,
        minimum_predicted_footprint_clearance=0.55,
        steering_rate_cost=0.20,
        steering_jerk_cost=2.0,
    )
    not_better = Candidate(
        candidate_id=500,
        gap_id=50,
        index=90,
        angle=0.00,
        predicted_d=0.0,
        predicted_progress=2.46,
        predicted_path_length=2.59,
        clearance=0.60,
        minimum_predicted_footprint_clearance=0.60,
        source="global_preview_0",
        advisor_gain_allowed=1.0,
        local_length_gain=0.02,
        steering_rate_cost=0.20,
        steering_jerk_cost=2.0,
    )
    unsafe = Candidate(
        candidate_id=501,
        gap_id=50,
        index=90,
        angle=0.00,
        predicted_d=0.0,
        predicted_progress=2.70,
        predicted_path_length=2.40,
        clearance=0.42,
        minimum_predicted_footprint_clearance=0.42,
        source="global_preview_0",
        advisor_gain_allowed=1.0,
        local_length_gain=0.04,
    )
    better = Candidate(
        candidate_id=502,
        gap_id=50,
        index=90,
        angle=0.00,
        predicted_d=0.0,
        predicted_progress=2.70,
        predicted_path_length=2.40,
        clearance=0.55,
        minimum_predicted_footprint_clearance=0.55,
        source="global_preview_0",
        advisor_gain_allowed=1.0,
        local_length_gain=0.04,
        steering_rate_cost=0.21,
        steering_jerk_cost=2.2,
    )

    accepted, rejected = filter_guided_candidates_against_base(
        base,
        [not_better, unsafe, better],
        advisor,
        progress_margin=0.05,
        length_margin=0.03,
        allowed_rate_margin=0.10,
        allowed_jerk_margin=0.50,
    )

    assert [c.candidate_id for c in accepted] == [502]
    assert rejected["no_predicted_gain"] == 1
    assert rejected["footprint_clearance"] == 1


def test_guided_candidates_reject_large_angle_delta_from_base():
    from spaceracing_2026.advisor_candidate_scoring import (
        AdvisorSnapshot,
        Candidate,
        filter_guided_candidates_against_base,
    )

    advisor = AdvisorSnapshot(valid=True, target_heading_local=0.0, desired_d=0.0, reference_speed=5.0)
    base = Candidate(
        candidate_id=1,
        gap_id=0,
        index=90,
        angle=0.0,
        predicted_d=0.0,
        predicted_progress=2.4,
        predicted_path_length=2.6,
        clearance=0.8,
        minimum_predicted_footprint_clearance=0.8,
    )
    abrupt = Candidate(
        candidate_id=500,
        gap_id=50,
        index=86,
        angle=0.20,
        predicted_d=0.2,
        predicted_progress=2.7,
        predicted_path_length=2.4,
        clearance=0.8,
        minimum_predicted_footprint_clearance=0.8,
        advisor_gain_allowed=1.0,
        local_length_gain=0.05,
    )

    accepted, rejected = filter_guided_candidates_against_base(
        base,
        [abrupt],
        advisor,
        progress_margin=0.05,
        length_margin=0.03,
        max_angle_delta_from_base=0.06,
    )

    assert accepted == []
    assert rejected["angle_delta_limit"] == 1


def test_guided_candidates_must_stay_inside_current_safe_gap():
    from spaceracing_2026.advisor_candidate_scoring import (
        Candidate,
        filter_candidates_by_safe_gap,
    )

    inside = Candidate(candidate_id=500, gap_id=50, index=92, angle=0.0, predicted_d=0.0, predicted_progress=2.5)
    outside = Candidate(candidate_id=501, gap_id=50, index=120, angle=0.2, predicted_d=0.1, predicted_progress=2.5)

    kept, rejected = filter_candidates_by_safe_gap([inside, outside], safe_index_ranges=[(80, 100)])

    assert [c.candidate_id for c in kept] == [500]
    assert rejected["outside_safe_gap"] == 1


def test_guided_candidate_clearance_uses_scan_window_not_single_ray():
    from spaceracing_2026.advisor_candidate_scoring import (
        GuidedCandidateConfig,
        generate_guided_candidates,
    )

    preview = [
        {
            "local_x": 3.0,
            "local_y": 0.0,
            "heading_error": 0.0,
            "reference_index": 10,
            "reference_speed": 5.0,
            "advisor_gain_allowed": 1.0,
            "local_length_gain": 0.05,
        }
    ]
    scan_ranges = np.full(181, 5.0)
    scan_ranges[88] = 0.30
    cfg = GuidedCandidateConfig(
        lateral_offsets=(0.0,),
        clearance_threshold=0.45,
        vehicle_width=0.29,
        scan_window_radius=3,
    )

    candidates, rejected = generate_guided_candidates(
        preview,
        scan_ranges,
        cfg,
        current_speed=5.0,
        current_steering=0.0,
    )

    assert candidates == []
    assert "outside_safe_gap" in rejected


def test_soft_deadzone_compresses_continuously_without_zero_step():
    from spaceracing_2026.advisor_candidate_scoring import soft_deadzone

    small = soft_deadzone(0.01, width=0.03)
    medium = soft_deadzone(0.02, width=0.03)
    outside = soft_deadzone(0.06, width=0.03)

    assert 0.0 < small < 0.01
    assert small < medium < 0.02
    assert math.isclose(outside, 0.06, rel_tol=1e-9)


def test_fixed5_reference_stays_near_a5_and_flags_only_length_gain():
    module = pytest.importorskip(
        "generate_fixed5_shortest_safe_reference",
        reason="legacy fixed-speed reference generator is not part of the runtime package",
    )
    build_shortest_safe_reference = module.build_shortest_safe_reference

    theta = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    radius = 10.0
    center_xy = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
    widths = np.full(theta.shape, 1.2)
    d_a5 = np.zeros_like(theta)

    result = build_shortest_safe_reference(
        center_xy=center_xy,
        width_right=widths,
        width_left=widths,
        d_a5=d_a5,
        vehicle_width=0.29,
        vehicle_length=0.50,
        minimum_clearance=0.43,
        max_deviation_from_a5=0.12,
        fixed_speed=5.0,
    )

    required = {
        "s",
        "x",
        "y",
        "yaw",
        "curvature",
        "footprint_clearance",
        "d_from_centerline",
        "d_from_A5",
        "local_length_gain",
        "advisor_gain_allowed",
        "v_ref",
        "ax_ref",
        "braking_flag",
        "left_clearance",
        "right_clearance",
    }
    assert required.issubset(result)
    assert float(np.max(np.abs(result["d_from_A5"]))) <= 0.120001
    assert float(np.min(result["footprint_clearance"])) >= 0.43
    assert np.allclose(result["v_ref"], 5.0)
    assert np.count_nonzero(result["advisor_gain_allowed"] > 0.5) > 0
    assert np.all(result["local_length_gain"][result["advisor_gain_allowed"] > 0.5] > 0.0)


def test_fixed5_reference_clips_to_safe_corridor_before_shortening():
    module = pytest.importorskip(
        "generate_fixed5_shortest_safe_reference",
        reason="legacy fixed-speed reference generator is not part of the runtime package",
    )
    build_shortest_safe_reference = module.build_shortest_safe_reference

    theta = np.linspace(0.0, 2.0 * math.pi, 80, endpoint=False)
    radius = 8.0
    center_xy = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
    widths = np.full(theta.shape, 0.62)
    d_a5 = np.full(theta.shape, 0.08)

    result = build_shortest_safe_reference(
        center_xy=center_xy,
        width_right=widths,
        width_left=widths,
        d_a5=d_a5,
        vehicle_width=0.29,
        vehicle_length=0.50,
        minimum_clearance=0.43,
        max_deviation_from_a5=0.15,
        fixed_speed=5.0,
    )

    assert float(np.min(result["left_clearance"])) >= 0.43 - 1e-9
    assert float(np.min(result["right_clearance"])) >= 0.43 - 1e-9
    assert float(np.min(result["footprint_clearance"])) >= 0.43 - 1e-9
