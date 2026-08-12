import math

import numpy as np

from spaceracing_2026.local_racing_line import (
    ACTIVE_CONTROLLER_PATH,
    ACTIVE_CONTROLLER_STRAIGHT_HOLD,
    PHASE_PREPARE_OUTSIDE,
    PHASE_STRAIGHT_HOLD,
    LocalRacingLineAdvisor,
)


ANGLE_MIN = -math.pi / 2
ANGLE_INC = math.radians(1.0)
N_BEAMS = 181


def _scan_from_boundaries(left_fn, right_fn, max_range=30.0):
    """Synthetic corridor scan for x-forward/y-left boundaries."""
    ranges = np.full(N_BEAMS, max_range, dtype=np.float64)
    angles = ANGLE_MIN + np.arange(N_BEAMS) * ANGLE_INC
    for i, angle in enumerate(angles):
        ca = math.cos(angle)
        sa = math.sin(angle)
        if ca <= 1e-6:
            continue
        hits = []
        for x in np.linspace(0.3, min(max_range, 12.5), 320):
            y = math.tan(angle) * x
            left = left_fn(x)
            right = right_fn(x)
            if y >= 0.0 and y >= left:
                hits.append(math.hypot(x, left))
                break
            if y < 0.0 and y <= right:
                hits.append(math.hypot(x, right))
                break
        if hits:
            ranges[i] = min(hits)
    return ranges


def test_left_turn_event_starts_with_outside_prepare_with_clearance_limit():
    # Centerline bends left; both boundaries curve left with constant width.
    left = lambda x: 1.0 + 0.08 * x * x
    right = lambda x: -1.0 + 0.08 * x * x
    scan = _scan_from_boundaries(left, right)
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        strength=1.0,
        min_confidence=0.2,
        min_wall_clearance=0.35,
        max_lateral_bias=0.45,
        preview_distance=3.0,
    )

    result = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0)

    assert result.enabled
    assert result.confidence > 0.2
    assert result.estimated_curvature > 0.0
    assert result.target_lateral_bias < -0.05
    assert result.left_clearance >= 0.35
    assert result.right_clearance >= 0.35
    assert result.final_target_angle < 0.0


def test_low_confidence_scan_falls_back_to_original_gap_angle():
    scan = np.full(N_BEAMS, np.inf)
    advisor = LocalRacingLineAdvisor(enabled=True, min_confidence=0.6)

    result = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=-0.2)

    assert not result.enabled
    assert result.confidence == 0.0
    assert result.final_target_angle == -0.2


def test_racing_target_is_smoothed_between_frames():
    left = lambda x: 1.0 + 0.08 * x * x
    right = lambda x: -1.0 + 0.08 * x * x
    scan = _scan_from_boundaries(left, right)
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        strength=1.0,
        min_confidence=0.2,
        smoothing=0.8,
    )

    first = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0)
    second = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0)

    assert abs(second.final_target_angle - first.final_target_angle) < abs(first.racing_target_angle)


def test_racing_line_generates_multi_point_outside_inside_out_path():
    left = lambda x: 1.05 + 0.07 * x * x
    right = lambda x: -1.05 + 0.07 * x * x
    scan = _scan_from_boundaries(left, right)
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        strength=1.0,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )

    result = advisor.compute(
        scan,
        ANGLE_MIN,
        ANGLE_INC,
        original_gap_angle=0.0,
        speed=3.5,
    )

    assert result.enabled
    assert len(result.path_points) >= 8
    offsets = np.asarray([p.centerline_offset for p in result.path_points])
    curvatures = np.asarray([p.curvature for p in result.path_points])
    phases = np.asarray([p.phase for p in result.path_points])
    # Left turn: generated path starts on the outside (right, negative),
    # clips inside (left, positive), then releases back outside.
    assert np.min(offsets[phases < -0.5]) < -0.20
    assert np.max(offsets[np.abs(phases) <= 0.5]) > 0.20
    assert offsets[-1] < -0.15
    assert np.max(curvatures) > 0.01
    assert abs(result.lookahead_target_y) > 0.05
    assert abs(result.final_target_angle) > 0.003


def test_far_right_corner_enters_prepare_outside_before_near_curvature():
    def center(x):
        return -0.055 * max(0.0, x - 4.0) ** 2

    scan = _scan_from_boundaries(
        lambda x: center(x) + 1.1,
        lambda x: center(x) - 1.1,
        max_range=35.0,
    )
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )

    result = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)

    assert result.enabled
    assert result.state_id == PHASE_PREPARE_OUTSIDE
    assert result.locked_corner_direction < 0.0
    # Right corner: prepare/entry must move to left outside before turning in.
    assert result.target_lateral_bias > 0.20
    assert result.final_target_angle > 0.02


def test_corner_direction_lock_rejects_short_opposite_curvature_noise():
    right = lambda x: -0.04 * max(0.0, x - 4.0) ** 2
    left_noise = lambda x: 0.025 * max(0.0, x - 4.0) ** 2
    scan_right = _scan_from_boundaries(lambda x: right(x) + 1.1, lambda x: right(x) - 1.1, max_range=35.0)
    scan_noise = _scan_from_boundaries(lambda x: left_noise(x) + 1.1, lambda x: left_noise(x) - 1.1, max_range=35.0)
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )

    first = advisor.compute(scan_right, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    second = advisor.compute(scan_noise, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)

    assert first.locked_corner_direction < 0.0
    assert second.locked_corner_direction < 0.0
    assert second.target_lateral_bias > 0.0


def test_straight_small_curvature_noise_keeps_lateral_target_deadband():
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )
    signs = []
    for amp in (0.002, -0.002, 0.0015, -0.0015, 0.0):
        center = lambda x, amp=amp: amp * x * x
        scan = _scan_from_boundaries(lambda x: center(x) + 1.1, lambda x: center(x) - 1.1, max_range=35.0)
        result = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
        assert result.state_id == PHASE_STRAIGHT_HOLD
        signs.append(np.sign(result.target_lateral_bias))

    assert np.count_nonzero(np.diff(signs)) == 0


def test_corner_event_reuses_locked_path_between_replans():
    def right_center(x):
        return -0.045 * max(0.0, x - 4.0) ** 2

    scan_a = _scan_from_boundaries(
        lambda x: right_center(x) + 1.1,
        lambda x: right_center(x) - 1.1,
        max_range=35.0,
    )
    scan_b = _scan_from_boundaries(
        lambda x: right_center(x) + 1.1 + 0.015 * math.sin(x),
        lambda x: right_center(x) - 1.1 + 0.015 * math.sin(x),
        max_range=35.0,
    )
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )
    advisor.min_path_replan_period_s = 999.0

    first = advisor.compute(scan_a, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    second = advisor.compute(scan_b, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)

    assert first.path_valid
    assert first.path_replanned == 1.0
    assert second.path_valid
    assert second.path_replanned == 0.0
    assert second.path_id == first.path_id
    assert second.corner_id == first.corner_id
    assert second.active_controller == ACTIVE_CONTROLLER_PATH


def test_transient_boundary_failure_tracks_locked_path_instead_of_gap_fallback():
    def right_center(x):
        return -0.045 * max(0.0, x - 4.0) ** 2

    scan = _scan_from_boundaries(
        lambda x: right_center(x) + 1.1,
        lambda x: right_center(x) - 1.1,
        max_range=35.0,
    )
    invalid_scan = np.full(N_BEAMS, np.inf)
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )

    first = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    held = advisor.compute(invalid_scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.45, speed=5.0)

    assert first.path_valid
    assert held.enabled
    assert held.path_valid
    assert held.active_controller == ACTIVE_CONTROLLER_PATH
    assert held.fallback_reason == 0.0
    assert held.path_id == first.path_id
    assert abs(held.final_target_angle) < 0.30


def test_straight_hold_reuses_reference_and_does_not_replan_on_small_noise():
    advisor = LocalRacingLineAdvisor(
        enabled=True,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
    )
    advisor.min_path_replan_period_s = 999.0
    results = []
    for amp in (0.0008, -0.0008, 0.0010, -0.0010, 0.0005, -0.0005):
        center = lambda x, amp=amp: amp * x * x
        scan = _scan_from_boundaries(lambda x: center(x) + 1.1, lambda x: center(x) - 1.1, max_range=35.0)
        results.append(advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0))

    assert all(r.state_id == PHASE_STRAIGHT_HOLD for r in results)
    assert all(r.active_controller == ACTIVE_CONTROLLER_STRAIGHT_HOLD for r in results)
    assert len({r.path_id for r in results}) == 1
    assert max(abs(r.target_lateral_bias) for r in results) < 0.03
    assert max(abs(r.final_target_angle) for r in results) < 0.025
