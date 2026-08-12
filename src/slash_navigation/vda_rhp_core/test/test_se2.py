import math

import pytest

from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample
from vda_rhp_core.se2 import (
    OdomPose2D,
    relative_pose_transform,
    transform_point_between_vehicle_frames,
    transform_trajectory_between_vehicle_frames,
)


def _pose(x_m=0.0, y_m=0.0, yaw_rad=0.0, stamp_s=1.0):
    return OdomPose2D(x_m, y_m, yaw_rad, stamp_s)


def test_point_transform_applies_inverse_ego_translation():
    point = transform_point_between_vehicle_frames(
        Point2D(2.0, 0.5),
        source_pose_odom=_pose(),
        target_pose_odom=_pose(x_m=1.0),
    )

    assert point.x == pytest.approx(1.0)
    assert point.y == pytest.approx(0.5)


def test_point_transform_applies_source_and_target_rotation():
    point = transform_point_between_vehicle_frames(
        Point2D(1.0, 0.0),
        source_pose_odom=_pose(x_m=1.0, yaw_rad=math.pi / 2.0),
        target_pose_odom=_pose(x_m=1.0, y_m=1.0, yaw_rad=math.pi),
    )

    assert point.x == pytest.approx(0.0, abs=1.0e-12)
    assert point.y == pytest.approx(0.0, abs=1.0e-12)


def test_relative_transform_inverse_and_round_trip_restore_a_point():
    source = _pose(1.4, -0.8, 1.1)
    target = _pose(-2.0, 0.7, -2.4, stamp_s=2.0)
    transform = relative_pose_transform(source, target)
    point = Point2D(-0.3, 2.2)

    in_target = transform.apply_point(point)
    restored = transform.inverse().apply_point(in_target)

    assert restored.x == pytest.approx(point.x, abs=1.0e-12)
    assert restored.y == pytest.approx(point.y, abs=1.0e-12)
    direct = transform_point_between_vehicle_frames(point, source, target)
    assert direct == in_target


def test_trajectory_transform_wraps_yaw_and_preserves_all_metadata():
    trajectory = Trajectory(
        (
            TrajectorySample(0.0, 0.0, 0.0, math.radians(170.0), 0.2, 1.3),
            TrajectorySample(0.7, 0.7, 0.1, math.radians(-179.0), -0.4, 0.8),
        ),
        minimum_clearance_m=0.43,
        cost=7.25,
        reference_stamp_s=4.0,
        frame_id="base_link",
    )

    transformed = transform_trajectory_between_vehicle_frames(
        trajectory,
        source_pose_odom=_pose(yaw_rad=math.radians(170.0), stamp_s=4.0),
        target_pose_odom=_pose(yaw_rad=math.radians(-170.0), stamp_s=5.0),
    )

    assert transformed.minimum_clearance_m == trajectory.minimum_clearance_m
    assert transformed.cost == trajectory.cost
    assert transformed.reference_stamp_s == trajectory.reference_stamp_s
    assert transformed.frame_id == trajectory.frame_id
    assert tuple(sample.s_m for sample in transformed.samples) == (0.0, 0.7)
    assert tuple(sample.curvature_inv_m for sample in transformed.samples) == (
        0.2,
        -0.4,
    )
    assert tuple(sample.speed_mps for sample in transformed.samples) == (1.3, 0.8)
    assert all(-math.pi <= sample.yaw_rad < math.pi for sample in transformed.samples)
    assert transformed.samples[0].yaw_rad == pytest.approx(math.radians(150.0))


@pytest.mark.parametrize(
    "field_name,value",
    (
        ("x_m", math.nan),
        ("y_m", math.inf),
        ("yaw_rad", -math.inf),
        ("stamp_s", math.nan),
        ("stamp_s", -0.1),
    ),
)
def test_odom_pose_rejects_nonfinite_or_negative_time(field_name, value):
    values = dict(x_m=0.0, y_m=0.0, yaw_rad=0.0, stamp_s=1.0)
    values[field_name] = value

    with pytest.raises(ValueError):
        OdomPose2D(**values)
