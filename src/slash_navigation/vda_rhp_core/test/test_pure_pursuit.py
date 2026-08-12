import math
from dataclasses import replace

import pytest

from vda_rhp_core.pure_pursuit import (
    PurePursuitConfig,
    track_local_map,
    track_trajectory,
)
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment
from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample


def _local_map(offset_y_m=0.0, curve=0.0, count=30, step_m=0.25):
    segments = []
    for index in range(count):
        x_m = index * step_m
        y_m = offset_y_m + curve * x_m * x_m
        centre = Point2D(x_m, y_m)
        left = Point2D(x_m, y_m + 0.9)
        right = Point2D(x_m, y_m - 0.9)
        segments.append(
            LocalMapSegment(index * step_m, centre, left, right, 0.9, 0.9)
        )
    return CurrentScanLocalMap(
        tuple(segments),
        left_directly_observed=True,
        right_directly_observed=True,
        stamp_s=1.0,
        frame_id="base_link",
    )


def _config():
    return PurePursuitConfig(
        wheelbase_m=0.25,
        lookahead_m=1.2,
        target_speed_mps=0.9,
        maximum_steering_rad=0.42,
        minimum_horizon_m=1.5,
    )


def test_straight_corridor_commands_zero_steering_and_low_speed():
    command = track_local_map(_local_map(), _config())

    assert command.speed_mps == pytest.approx(0.9)
    assert command.steering_rad == pytest.approx(0.0, abs=1.0e-9)
    assert command.target.x > 1.0


@pytest.mark.parametrize("curve,sign", [(0.03, 1.0), (-0.03, -1.0)])
def test_bend_steering_has_expected_sign_and_is_bounded(curve, sign):
    command = track_local_map(_local_map(curve=curve), _config())

    assert math.copysign(1.0, command.steering_rad) == sign
    assert abs(command.steering_rad) <= 0.42
    assert 0.0 < command.speed_mps <= 0.9


def test_lateral_offset_is_corrected_toward_corridor():
    command = track_local_map(_local_map(offset_y_m=0.35), _config())
    assert command.steering_rad > 0.0


def test_short_or_nonfinite_geometry_fails_closed():
    short_map = _local_map(count=4)
    with pytest.raises(ValueError, match="horizon"):
        track_local_map(short_map, _config())

    with pytest.raises(ValueError, match="local map"):
        CurrentScanLocalMap((), True, True, 1.0, "base_link")


def test_current_map_rejects_corridor_below_frozen_footprint_clearance():
    narrow = _local_map()
    segments = tuple(
        LocalMapSegment(
            segment.s_m,
            segment.center,
            Point2D(segment.center.x, segment.center.y + 0.30),
            Point2D(segment.center.x, segment.center.y - 0.30),
            0.30,
            0.30,
        )
        for segment in narrow.segments
    )
    narrow = CurrentScanLocalMap(
        segments, True, True, narrow.stamp_s, narrow.frame_id
    )

    with pytest.raises(ValueError, match="footprint clearance"):
        track_local_map(narrow, _config())


def test_current_map_rejects_declared_width_that_disagrees_with_boundary():
    local_map = _local_map()
    first = local_map.segments[0]
    malformed = LocalMapSegment(
        first.s_m,
        first.center,
        first.left_boundary,
        first.right_boundary,
        0.80,
        first.right_width_m,
    )
    local_map = CurrentScanLocalMap(
        (malformed,) + local_map.segments[1:],
        True,
        True,
        local_map.stamp_s,
        local_map.frame_id,
    )

    with pytest.raises(ValueError, match="disagrees"):
        track_local_map(local_map, _config())


def test_inferred_side_reduces_stage_one_speed():
    local_map = _local_map()
    inferred = CurrentScanLocalMap(
        local_map.segments,
        left_directly_observed=True,
        right_directly_observed=False,
        stamp_s=local_map.stamp_s,
        frame_id=local_map.frame_id,
    )

    command = track_local_map(inferred, _config())
    assert command.speed_mps == pytest.approx(0.675)


def test_short_turning_horizon_uses_bounded_adaptive_lookahead():
    config = replace(
        _config(),
        minimum_horizon_m=0.75,
        minimum_lookahead_m=0.55,
        horizon_reserve_m=0.10,
    )

    command = track_local_map(
        _local_map(offset_y_m=-0.25, curve=-0.03, count=5),
        config,
    )

    target_distance_m = math.hypot(command.target.x, command.target.y)
    assert 0.55 <= target_distance_m < config.lookahead_m
    assert command.steering_rad < 0.0
    assert 0.0 < command.speed_mps <= config.target_speed_mps


def test_adaptive_lookahead_still_fails_below_trusted_short_horizon():
    config = replace(
        _config(),
        minimum_horizon_m=0.75,
        minimum_lookahead_m=0.55,
        horizon_reserve_m=0.10,
    )

    with pytest.raises(ValueError, match="horizon"):
        track_local_map(_local_map(count=3), config)


def test_adaptive_lookahead_configuration_requires_reserved_horizon():
    with pytest.raises(ValueError, match="minimum horizon"):
        replace(
            _config(),
            minimum_horizon_m=0.60,
            minimum_lookahead_m=0.55,
            horizon_reserve_m=0.10,
        )


def _trajectory(speed_mps=0.8, clearance_m=0.43, frame_id="base_link"):
    return Trajectory(
        samples=tuple(
            TrajectorySample(
                s_m=index * 0.25,
                x_m=index * 0.25,
                y_m=0.0,
                yaw_rad=0.0,
                curvature_inv_m=0.0,
                speed_mps=(0.0 if index == 0 else speed_mps),
            )
            for index in range(20)
        ),
        minimum_clearance_m=clearance_m,
        cost=0.0,
        reference_stamp_s=1.0,
        frame_id=frame_id,
    )


def test_speed_profiled_trajectory_starts_from_zero_without_self_locking():
    command = track_trajectory(_trajectory(speed_mps=0.8), _config())

    assert command.speed_mps == pytest.approx(0.8)
    assert command.steering_rad == pytest.approx(0.0)
    assert command.target.x == pytest.approx(1.2)


def test_trajectory_tracking_caps_profile_speed_at_stage_bound():
    command = track_trajectory(_trajectory(speed_mps=2.0), _config())
    assert command.speed_mps == pytest.approx(0.9)


@pytest.mark.parametrize(
    "trajectory,reason",
    [
        (_trajectory(clearance_m=0.42), "clearance"),
        (_trajectory(frame_id="odom"), "base_link"),
    ],
)
def test_trajectory_tracking_rejects_unsafe_evidence(trajectory, reason):
    with pytest.raises(ValueError, match=reason):
        track_trajectory(trajectory, _config())


def test_trajectory_tracking_rejects_station_geometry_mismatch():
    trajectory = _trajectory()
    samples = list(trajectory.samples)
    sample = samples[5]
    samples[5] = replace(sample, s_m=sample.s_m + 0.1)
    malformed = replace(trajectory, samples=tuple(samples))

    with pytest.raises(ValueError, match="station"):
        track_trajectory(malformed, _config())
