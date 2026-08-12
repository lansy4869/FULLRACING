import math

import pytest

from vda_rhp_core.committed_reference import (
    CommittedReferenceManager,
    maximum_ackermann_yaw_rate_radps,
    odom_transition_is_continuous,
    reference_stamp_is_admissible,
)
from vda_rhp_core.models import Trajectory, TrajectorySample
from vda_rhp_core.se2 import OdomPose2D


def _pose(x_m=0.0, y_m=0.0, yaw_rad=0.0, stamp_s=1.0):
    return OdomPose2D(x_m, y_m, yaw_rad, stamp_s)


def _trajectory(points=None, stamp_s=1.0, frame_id="base_link"):
    if points is None:
        points = tuple((0.5 * index, 0.0) for index in range(9))
    samples = []
    station_m = 0.0
    previous = None
    for x_m, y_m in points:
        if previous is not None:
            station_m += math.hypot(x_m - previous[0], y_m - previous[1])
        samples.append(
            TrajectorySample(station_m, x_m, y_m, 0.0, 0.1, 1.0)
        )
        previous = (x_m, y_m)
    return Trajectory(tuple(samples), 0.5, 2.0, stamp_s, frame_id)


def _terminal_stop(trajectory):
    samples = list(trajectory.samples)
    last = samples[-1]
    samples[-1] = TrajectorySample(
        last.s_m,
        last.x_m,
        last.y_m,
        last.yaw_rad,
        last.curvature_inv_m,
        0.0,
    )
    return Trajectory(
        tuple(samples),
        trajectory.minimum_clearance_m,
        trajectory.cost,
        trajectory.reference_stamp_s,
        trajectory.frame_id,
    )


def _manager():
    return CommittedReferenceManager(
        minimum_remaining_distance_m=0.5,
        maximum_candidate_age_s=0.25,
        maximum_odom_step_distance_m=3.0,
        maximum_odom_speed_mps=5.0,
        maximum_odom_yaw_rate_radps=maximum_ackermann_yaw_rate_radps(
            5.0, 0.42, 0.25
        ),
        odom_position_tolerance_m=0.10,
    )


def test_first_valid_candidate_is_committed_immediately():
    decision = _manager().update(_pose(), _trajectory())

    assert decision.trajectory == _trajectory()
    assert decision.switched is True
    assert decision.reason == "initial"
    assert decision.progress == pytest.approx(0.0)
    assert decision.displacement == pytest.approx(0.0)
    assert decision.position_discontinuity == pytest.approx(0.0)


@pytest.mark.parametrize(
    "x_m,expected_switched,expected_reason",
    (
        (1.2996, False, "reused"),
        (1.3000, True, "progress"),
    ),
)
def test_progress_threshold_switches_at_0325_not_just_below(
    x_m, expected_switched, expected_reason
):
    manager = _manager()
    manager.update(_pose(), _trajectory())

    decision = manager.update(
        _pose(x_m=x_m, stamp_s=2.0),
        _trajectory(stamp_s=2.0),
    )

    assert decision.progress == pytest.approx(x_m / 4.0, abs=1.0e-9)
    assert decision.switched is expected_switched
    assert decision.reason == expected_reason


def test_displacement_trigger_is_strictly_greater_than_25_metres():
    lateral_points = tuple((0.0, 0.5 * index) for index in range(9))
    manager = _manager()
    manager.update(_pose(), _trajectory(points=lateral_points))

    at_threshold = manager.update(
        _pose(x_m=2.5, stamp_s=2.0),
        _trajectory(points=lateral_points, stamp_s=2.0),
    )
    above_threshold = manager.update(
        _pose(x_m=2.5001, stamp_s=3.0),
        _trajectory(points=lateral_points, stamp_s=3.0),
    )

    assert at_threshold.switched is False
    assert at_threshold.reason == "reused"
    assert above_threshold.switched is True
    assert above_threshold.reason == "displacement"
    assert above_threshold.displacement == pytest.approx(2.5001)


def test_committed_trajectory_is_inverse_ego_transformed_and_metadata_is_kept():
    manager = _manager()
    original = _trajectory()
    manager.update(_pose(), original)

    decision = manager.update(_pose(x_m=0.5, stamp_s=2.0), _trajectory(stamp_s=2.0))

    assert decision.switched is False
    assert decision.reason == "reused"
    assert decision.trajectory.samples[0].x_m == pytest.approx(-0.5)
    assert decision.trajectory.minimum_clearance_m == original.minimum_clearance_m
    assert decision.trajectory.cost == original.cost
    assert decision.trajectory.reference_stamp_s == original.reference_stamp_s
    assert tuple(sample.s_m for sample in decision.trajectory.samples) == tuple(
        sample.s_m for sample in original.samples
    )
    assert tuple(sample.speed_mps for sample in decision.trajectory.samples) == tuple(
        sample.speed_mps for sample in original.samples
    )


def test_self_intersection_is_rejected_instead_of_jumping_to_later_branch():
    points = (
        (-1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (2.0, -1.0),
    )
    manager = _manager()
    decision = manager.update(_pose(), _trajectory(points=points))

    assert decision.trajectory is None
    assert decision.reason == "fallback"
    assert not manager.has_commit


def test_declared_stations_must_match_geometric_arc_length():
    trajectory = _trajectory()
    samples = list(trajectory.samples)
    samples[3] = TrajectorySample(
        samples[3].s_m + 0.1,
        samples[3].x_m,
        samples[3].y_m,
        samples[3].yaw_rad,
        samples[3].curvature_inv_m,
        samples[3].speed_mps,
    )
    malformed = Trajectory(
        tuple(samples),
        trajectory.minimum_clearance_m,
        trajectory.cost,
        trajectory.reference_stamp_s,
        trajectory.frame_id,
    )

    decision = _manager().update(_pose(), malformed)

    assert decision.trajectory is None
    assert decision.reason == "fallback"


def test_invalid_fresh_candidate_falls_back_to_still_usable_commit():
    manager = _manager()
    original = _trajectory()
    manager.update(_pose(), original)

    stale = _trajectory(stamp_s=1.0)
    decision = manager.update(_pose(x_m=0.2, stamp_s=2.0), stale)

    assert decision.trajectory is not None
    assert decision.switched is False
    assert decision.reason == "fallback"
    assert decision.trajectory.reference_stamp_s == original.reference_stamp_s


def test_missing_candidate_and_exhausted_commit_fail_closed():
    manager = _manager()
    manager.update(_pose(), _trajectory())
    manager.update(_pose(x_m=2.9, stamp_s=1.6), None)

    decision = manager.update(_pose(x_m=3.9, stamp_s=2.0), None)

    assert decision.trajectory is None
    assert decision.switched is False
    assert decision.reason == "fallback"
    assert decision.progress > 0.9


def test_nonterminal_commit_can_use_tracker_hold_floor_when_fresh_is_missing():
    manager = CommittedReferenceManager(
        minimum_remaining_distance_m=0.35,
        minimum_terminal_stop_remaining_distance_m=0.15,
    )
    short = _trajectory(
        points=((0.0, 0.0), (0.20, 0.0), (0.41, 0.0))
    )
    manager.update(_pose(), short)

    held = manager.update(_pose(x_m=0.25, stamp_s=1.25), None)

    assert held.trajectory is not None
    assert not held.switched
    assert held.reason == "fallback"
    assert held.progress == pytest.approx(0.25 / 0.41)

    exhausted = manager.update(
        _pose(x_m=0.27, stamp_s=1.27), None
    )
    assert exhausted.trajectory is None
    assert not manager.has_commit


def test_exhausted_short_commit_accepts_valid_fresh_replacement():
    manager = CommittedReferenceManager(
        minimum_remaining_distance_m=0.35,
        maximum_candidate_age_s=0.25,
    )
    short = _trajectory(
        points=((0.0, 0.0), (0.24, 0.0), (0.48, 0.0))
    )
    manager.update(_pose(), short)
    fresh = _trajectory(
        points=((0.0, 0.0), (0.30, 0.0), (0.60, 0.0)),
        stamp_s=1.13,
    )

    decision = manager.update(
        _pose(x_m=0.14, stamp_s=1.13), fresh
    )

    assert decision.progress == pytest.approx(0.14 / 0.48)
    assert decision.progress < 0.325
    assert decision.switched
    assert decision.reason == "exhausted"
    assert decision.trajectory == fresh


def test_terminal_stop_commit_uses_tracker_spatial_remaining_floor():
    manager = CommittedReferenceManager(
        minimum_remaining_distance_m=0.35,
        minimum_terminal_stop_remaining_distance_m=0.15,
    )
    terminal = _terminal_stop(
        _trajectory(
            points=((0.0, 0.0), (0.20, 0.0), (0.41, 0.0))
        )
    )
    manager.update(_pose(), terminal)

    reused = manager.update(_pose(x_m=0.13, stamp_s=1.13), None)

    assert reused.trajectory is not None
    assert not reused.switched
    assert reused.reason == "fallback"
    assert reused.progress == pytest.approx(0.13 / 0.41)

    final_segment = manager.update(
        _pose(x_m=0.25, stamp_s=1.25), None
    )
    assert final_segment.trajectory is not None
    assert final_segment.progress == pytest.approx(0.25 / 0.41)


def test_terminal_safety_prefix_preempts_usable_nonterminal_commit():
    manager = _manager()
    manager.update(
        _pose(),
        _trajectory(
            points=((0.0, 0.0), (0.2, 0.0), (0.4, 0.0), (0.625, 0.0))
        ),
    )
    terminal_prefix = _terminal_stop(
        _trajectory(
            points=((0.0, 0.0), (0.2, 0.0), (0.404, 0.0)),
            stamp_s=2.0,
        )
    )

    decision = manager.update(
        _pose(x_m=0.125, stamp_s=2.0),
        terminal_prefix,
        terminal_safety_handoff=True,
    )

    assert decision.switched
    assert decision.reason == "visibility"
    assert decision.progress == pytest.approx(0.2)
    assert decision.trajectory == terminal_prefix
    assert decision.trajectory.samples[-1].speed_mps == 0.0


def test_terminal_safety_prefix_does_not_preempt_distant_usable_commit():
    manager = _manager()
    original = _trajectory()
    manager.update(_pose(), original)
    terminal_prefix = _terminal_stop(
        _trajectory(
            points=((0.0, 0.0), (0.2, 0.0), (0.4, 0.0), (0.6, 0.0)),
            stamp_s=2.0,
        )
    )

    decision = manager.update(
        _pose(x_m=0.2, stamp_s=2.0),
        terminal_prefix,
        terminal_safety_handoff=True,
    )

    assert not decision.switched
    assert decision.reason == "reused"
    assert decision.trajectory.reference_stamp_s == original.reference_stamp_s


def test_full_candidate_immediately_recovers_from_terminal_safety_prefix():
    manager = _manager()
    terminal_prefix = _terminal_stop(
        _trajectory(
            points=((0.0, 0.0), (0.2, 0.0), (0.4, 0.0), (0.6, 0.0))
        )
    )
    manager.update(_pose(), terminal_prefix)
    continuation = _trajectory(stamp_s=2.0)

    decision = manager.update(
        _pose(x_m=0.1, stamp_s=2.0), continuation
    )

    assert decision.progress == pytest.approx(1.0 / 6.0)
    assert decision.progress < 0.325
    assert decision.switched
    assert decision.reason == "recovery"
    assert decision.trajectory == continuation
    assert decision.trajectory.samples[-1].speed_mps > 0.0


def test_terminal_safety_handoff_rejects_nonterminal_candidate():
    manager = _manager()
    manager.update(_pose(), _trajectory())

    with pytest.raises(ValueError, match="zero-speed endpoint"):
        manager.update(
            _pose(x_m=0.2, stamp_s=2.0),
            _trajectory(
                points=((0.0, 0.0), (0.2, 0.0), (0.4, 0.0), (0.6, 0.0)),
                stamp_s=2.0,
            ),
            terminal_safety_handoff=True,
        )


def test_terminal_stop_remaining_floor_cannot_exceed_normal_floor():
    with pytest.raises(ValueError, match="must not exceed"):
        CommittedReferenceManager(
            minimum_remaining_distance_m=0.35,
            minimum_terminal_stop_remaining_distance_m=0.36,
        )


@pytest.mark.parametrize(
    "candidate",
    (
        _trajectory(points=((0.0, 0.0), (0.2, 0.0))),
        _trajectory(frame_id="odom"),
    ),
)
def test_short_or_wrong_frame_initial_candidate_fails_closed(candidate):
    decision = _manager().update(_pose(), candidate)

    assert decision.trajectory is None
    assert decision.switched is False
    assert decision.reason == "fallback"


def test_position_discontinuity_compares_old_and_new_origin_projections():
    manager = _manager()
    manager.update(_pose(), _trajectory())
    shifted_fresh = _trajectory(
        points=tuple((0.5 * index, 0.08) for index in range(9)), stamp_s=2.0
    )

    decision = manager.update(_pose(x_m=1.3, stamp_s=2.0), shifted_fresh)

    assert decision.switched is True
    assert decision.reason == "progress"
    assert decision.position_discontinuity == pytest.approx(0.08)


def test_odom_rollback_or_large_step_invalidates_commit_and_fails_closed():
    manager = _manager()
    manager.update(_pose(), _trajectory())

    rollback = manager.update(_pose(x_m=0.1, stamp_s=0.9), _trajectory(stamp_s=0.9))
    assert rollback.trajectory is None
    assert rollback.reason == "fallback"

    manager.update(_pose(stamp_s=2.0), _trajectory(stamp_s=2.0))
    jump = manager.update(_pose(x_m=3.1, stamp_s=3.0), _trajectory(stamp_s=3.0))
    assert jump.trajectory is None
    assert jump.reason == "fallback"


def test_short_dt_hardware_impossible_pose_jump_invalidates_commit():
    manager = _manager()
    manager.update(_pose(), _trajectory())

    jump = manager.update(
        _pose(x_m=2.9, stamp_s=1.01),
        _trajectory(stamp_s=1.01),
    )

    assert jump.trajectory is None
    assert jump.reason == "fallback"
    assert not manager.has_commit


def test_short_dt_hardware_impossible_yaw_jump_invalidates_commit():
    manager = _manager()
    manager.update(_pose(), _trajectory())

    jump = manager.update(
        _pose(yaw_rad=0.5, stamp_s=1.01),
        _trajectory(stamp_s=1.01),
    )

    assert jump.trajectory is None
    assert jump.reason == "fallback"
    assert not manager.has_commit


def test_continuity_speed_envelope_tolerates_dropped_dds_samples():
    maximum_yaw_rate_radps = maximum_ackermann_yaw_rate_radps(
        5.0, 0.42, 0.25
    )
    assert odom_transition_is_continuous(
        _pose(stamp_s=1.0),
        _pose(x_m=2.5, stamp_s=1.5),
        maximum_step_distance_m=3.0,
        maximum_step_yaw_rad=0.75,
        maximum_step_time_s=1.5,
        maximum_speed_mps=5.0,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=0.10,
    )
    assert not odom_transition_is_continuous(
        _pose(stamp_s=1.0),
        _pose(x_m=2.9, stamp_s=1.01),
        maximum_step_distance_m=3.0,
        maximum_step_yaw_rad=0.75,
        maximum_step_time_s=1.5,
        maximum_speed_mps=5.0,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=0.10,
    )


def test_continuity_yaw_envelope_admits_hardware_limit_and_rejects_jump():
    maximum_yaw_rate_radps = maximum_ackermann_yaw_rate_radps(
        5.0, 0.42, 0.25
    )
    assert maximum_yaw_rate_radps == pytest.approx(
        5.0 * math.tan(0.42) / 0.25
    )
    assert odom_transition_is_continuous(
        _pose(stamp_s=1.0),
        _pose(
            x_m=0.25,
            yaw_rad=maximum_yaw_rate_radps * 0.05,
            stamp_s=1.05,
        ),
        maximum_step_distance_m=3.0,
        maximum_step_yaw_rad=0.75,
        maximum_step_time_s=1.5,
        maximum_speed_mps=5.0,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=0.10,
    )
    assert not odom_transition_is_continuous(
        _pose(stamp_s=1.0),
        _pose(yaw_rad=0.5, stamp_s=1.01),
        maximum_step_distance_m=3.0,
        maximum_step_yaw_rad=0.75,
        maximum_step_time_s=1.5,
        maximum_speed_mps=5.0,
        maximum_yaw_rate_radps=maximum_yaw_rate_radps,
        position_tolerance_m=0.10,
    )


def test_reference_time_helper_matches_candidate_future_tolerance():
    assert reference_stamp_is_admissible(1.0, 1.0, 0.25)
    assert reference_stamp_is_admissible(0.75, 1.0, 0.25)
    assert reference_stamp_is_admissible(1.0 + 5.0e-10, 1.0, 0.25)
    assert not reference_stamp_is_admissible(1.0 + 2.0e-9, 1.0, 0.25)
    assert not reference_stamp_is_admissible(0.74, 1.0, 0.25)


def test_explicit_invalidate_revokes_commit_and_odom_authorization():
    manager = _manager()
    manager.update(_pose(), _trajectory())
    assert manager.has_commit

    manager.invalidate()

    assert not manager.has_commit
    replacement = manager.update(
        _pose(x_m=20.0, stamp_s=1.01),
        _trajectory(stamp_s=1.01),
    )
    assert replacement.reason == "initial"
    assert replacement.trajectory is not None


@pytest.mark.parametrize(
    "pose",
    (
        _pose(yaw_rad=0.751, stamp_s=2.0),
        _pose(stamp_s=2.501),
    ),
)
def test_large_yaw_jump_or_stale_odom_gap_invalidates_commit(pose):
    manager = _manager()
    manager.update(_pose(), _trajectory())

    decision = manager.update(pose, None)

    assert decision.trajectory is None
    assert decision.reason == "fallback"
    assert not manager.has_commit


def test_explicit_adaptive_commit_replaces_at_same_processed_odom_atomically():
    manager = _manager()
    manager.update(_pose(), _trajectory())
    current_pose = _pose(x_m=0.4, stamp_s=2.0)
    fresh = _trajectory(
        points=tuple((0.5 * index, 0.08) for index in range(9)),
        stamp_s=2.0,
    )
    baseline = manager.update(current_pose, fresh)

    assert baseline.switched is False
    decision = manager.commit_fresh_for_adaptive(current_pose, fresh)

    assert decision.switched is True
    assert decision.reason == "adaptive"
    assert decision.progress == pytest.approx(0.1)
    assert decision.displacement == pytest.approx(0.4)
    assert decision.position_discontinuity == pytest.approx(0.08)
    assert decision.trajectory == fresh

    reused = manager.update(_pose(x_m=0.5, stamp_s=3.0), None)
    assert reused.trajectory.reference_stamp_s == pytest.approx(2.0)
    assert reused.trajectory.samples[0].x_m == pytest.approx(-0.1)


@pytest.mark.parametrize(
    "pose,candidate,error",
    (
        (_pose(x_m=0.4001, stamp_s=2.0), _trajectory(stamp_s=2.0), "current"),
        (_pose(x_m=0.4, stamp_s=2.0), _trajectory(stamp_s=1.0), "admissible"),
        (
            _pose(x_m=0.4, stamp_s=2.0),
            _trajectory(stamp_s=2.0, frame_id="odom"),
            "admissible",
        ),
    ),
)
def test_rejected_adaptive_commit_does_not_replace_existing_state(
    pose, candidate, error
):
    manager = _manager()
    original = _trajectory()
    manager.update(_pose(), original)
    current_pose = _pose(x_m=0.4, stamp_s=2.0)
    manager.update(current_pose, _trajectory(stamp_s=2.0))

    with pytest.raises(ValueError, match=error):
        manager.commit_fresh_for_adaptive(pose, candidate)

    reused = manager.update(_pose(x_m=0.5, stamp_s=3.0), None)
    assert reused.trajectory is not None
    assert reused.trajectory.reference_stamp_s == original.reference_stamp_s


def test_adaptive_commit_requires_an_existing_usable_commit():
    manager = _manager()
    pose = _pose()
    manager.update(pose, None)

    with pytest.raises(ValueError, match="existing"):
        manager.commit_fresh_for_adaptive(pose, _trajectory())
