"""Small ROS-free SE(2) primitives for vehicle-frame reference transport.

An odometry pose describes ``T_odom_vehicle``.  Transporting geometry created
in a source vehicle frame into a target vehicle frame therefore uses
``T_odom_target^-1 * T_odom_source``.  This module intentionally has no TF,
map, or ground-truth dependency.
"""

import math
from dataclasses import dataclass
from numbers import Real

from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample


def _require_finite(description: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(description))
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("{} must be finite".format(description))


def wrap_yaw(yaw_rad: float) -> float:
    """Return a finite angle in the half-open interval ``[-pi, pi)``."""

    _require_finite("yaw", yaw_rad)
    wrapped = (yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
    # The modulo expression can produce positive pi through floating-point
    # rounding for inputs very close to the boundary.
    if wrapped >= math.pi:
        return -math.pi
    return wrapped


@dataclass(frozen=True)
class OdomPose2D:
    """Vehicle pose in a fixed, locally relative odometry frame."""

    x_m: float
    y_m: float
    yaw_rad: float
    stamp_s: float

    def __post_init__(self) -> None:
        _require_finite("odometry x", self.x_m)
        _require_finite("odometry y", self.y_m)
        _require_finite("odometry yaw", self.yaw_rad)
        _require_finite("odometry stamp", self.stamp_s)
        if self.stamp_s < 0.0:
            raise ValueError("odometry stamp must be non-negative")


@dataclass(frozen=True)
class SE2Transform:
    """A planar rigid transform represented in its destination frame."""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        _require_finite("transform x", self.x_m)
        _require_finite("transform y", self.y_m)
        _require_finite("transform yaw", self.yaw_rad)

    def apply_point(self, point: Point2D) -> Point2D:
        """Apply this transform to a point."""

        if not isinstance(point, Point2D):
            raise ValueError("transform point must be a Point2D")
        cosine = math.cos(self.yaw_rad)
        sine = math.sin(self.yaw_rad)
        return Point2D(
            self.x_m + cosine * point.x - sine * point.y,
            self.y_m + sine * point.x + cosine * point.y,
        )

    def apply_yaw(self, yaw_rad: float) -> float:
        """Rotate and wrap a heading with this transform."""

        return wrap_yaw(yaw_rad + self.yaw_rad)

    def inverse(self) -> "SE2Transform":
        """Return the exact inverse rigid transform."""

        cosine = math.cos(self.yaw_rad)
        sine = math.sin(self.yaw_rad)
        return SE2Transform(
            -cosine * self.x_m - sine * self.y_m,
            sine * self.x_m - cosine * self.y_m,
            wrap_yaw(-self.yaw_rad),
        )


def _validate_pose(pose: OdomPose2D, description: str) -> None:
    if not isinstance(pose, OdomPose2D):
        raise ValueError("{} must be an OdomPose2D".format(description))
    # Revalidate frozen instances so a forged object cannot bypass fail-closed
    # input handling at a process boundary.
    _require_finite("{} x".format(description), pose.x_m)
    _require_finite("{} y".format(description), pose.y_m)
    _require_finite("{} yaw".format(description), pose.yaw_rad)
    _require_finite("{} stamp".format(description), pose.stamp_s)
    if pose.stamp_s < 0.0:
        raise ValueError("{} stamp must be non-negative".format(description))


def relative_pose_transform(
    source_pose_odom: OdomPose2D, target_pose_odom: OdomPose2D
) -> SE2Transform:
    """Return ``T(target)^-1 T(source)`` for two odometry poses."""

    _validate_pose(source_pose_odom, "source odometry pose")
    _validate_pose(target_pose_odom, "target odometry pose")

    delta_x_odom_m = source_pose_odom.x_m - target_pose_odom.x_m
    delta_y_odom_m = source_pose_odom.y_m - target_pose_odom.y_m
    target_cosine = math.cos(target_pose_odom.yaw_rad)
    target_sine = math.sin(target_pose_odom.yaw_rad)
    return SE2Transform(
        target_cosine * delta_x_odom_m + target_sine * delta_y_odom_m,
        -target_sine * delta_x_odom_m + target_cosine * delta_y_odom_m,
        wrap_yaw(source_pose_odom.yaw_rad - target_pose_odom.yaw_rad),
    )


def transform_point_between_vehicle_frames(
    point: Point2D,
    source_pose_odom: OdomPose2D,
    target_pose_odom: OdomPose2D,
) -> Point2D:
    """Re-express a fixed point from a source to a target vehicle frame."""

    return relative_pose_transform(
        source_pose_odom, target_pose_odom
    ).apply_point(point)


def transform_trajectory_between_vehicle_frames(
    trajectory: Trajectory,
    source_pose_odom: OdomPose2D,
    target_pose_odom: OdomPose2D,
) -> Trajectory:
    """Re-express trajectory position/yaw while preserving planning metadata."""

    if not isinstance(trajectory, Trajectory):
        raise ValueError("trajectory must be a Trajectory")
    transform = relative_pose_transform(source_pose_odom, target_pose_odom)
    transformed_samples = []
    for sample in trajectory.samples:
        if not isinstance(sample, TrajectorySample):
            raise ValueError("trajectory samples must be TrajectorySample values")
        point = transform.apply_point(Point2D(sample.x_m, sample.y_m))
        transformed_samples.append(
            TrajectorySample(
                sample.s_m,
                point.x,
                point.y,
                transform.apply_yaw(sample.yaw_rad),
                sample.curvature_inv_m,
                sample.speed_mps,
            )
        )

    return Trajectory(
        tuple(transformed_samples),
        trajectory.minimum_clearance_m,
        trajectory.cost,
        trajectory.reference_stamp_s,
        trajectory.frame_id,
    )
