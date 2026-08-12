"""Independent map- and scan-based vehicle-footprint clearance."""

from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Any, Iterable, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .metrics import ClearanceGeometry, ClearanceMeasurement


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("{} must be a number".format(field_name))
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError("{} must be finite".format(field_name))
    return resolved


def _positive_number(value: Any, field_name: str) -> float:
    resolved = _finite_number(value, field_name)
    if resolved <= 0.0:
        raise ValueError("{} must be positive".format(field_name))
    return resolved


@dataclass(frozen=True)
class Pose2D:
    """Ground-truth planar pose used by the independent evaluator."""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_m", _finite_number(self.x_m, "x_m"))
        object.__setattr__(self, "y_m", _finite_number(self.y_m, "y_m"))
        object.__setattr__(
            self, "yaw_rad", _finite_number(self.yaw_rad, "yaw_rad")
        )


@dataclass(frozen=True, eq=False)
class MapClearanceEvaluator:
    """Euclidean-distance-field clearance for a physical rectangle."""

    occupied_mask: Any
    resolution_m: float
    origin_x_m: float
    origin_y_m: float
    vehicle_length_m: float
    vehicle_width_m: float
    laser_x_offset_m: float
    local_footprint_samples: Tuple[Tuple[float, float], ...] = field(
        init=False, repr=False
    )
    distance_field_m: np.ndarray = field(init=False, repr=False)
    unknown_mask: np.ndarray = field(init=False, repr=False)
    unknown_cell_count: int = field(init=False)
    geometry: ClearanceGeometry = field(init=False)

    def __post_init__(self) -> None:
        resolution = _positive_number(self.resolution_m, "resolution_m")
        origin_x = _finite_number(self.origin_x_m, "origin_x_m")
        origin_y = _finite_number(self.origin_y_m, "origin_y_m")
        length = _positive_number(self.vehicle_length_m, "vehicle_length_m")
        width = _positive_number(self.vehicle_width_m, "vehicle_width_m")
        laser_x_offset = _finite_number(
            self.laser_x_offset_m, "laser_x_offset_m"
        )
        occupied, unknown = _normalize_occupied_mask(self.occupied_mask)
        samples = _rectangle_samples(length, width, resolution)

        if np.any(occupied):
            center_distance_field = distance_transform_edt(
                np.logical_not(occupied), sampling=resolution
            ).astype(float, copy=False)
            # An occupied grid cell is an area, not a point at its center. The
            # half diagonal is a conservative bound for the nearest point in
            # that cell and prevents optimistic threshold decisions.
            distance_field = np.maximum(
                center_distance_field - resolution / math.sqrt(2.0), 0.0
            )
        else:
            distance_field = np.full(occupied.shape, np.inf, dtype=float)

        occupied.setflags(write=False)
        unknown.setflags(write=False)
        distance_field.setflags(write=False)
        object.__setattr__(self, "occupied_mask", occupied)
        object.__setattr__(self, "resolution_m", resolution)
        object.__setattr__(self, "origin_x_m", origin_x)
        object.__setattr__(self, "origin_y_m", origin_y)
        object.__setattr__(self, "vehicle_length_m", length)
        object.__setattr__(self, "vehicle_width_m", width)
        object.__setattr__(self, "laser_x_offset_m", laser_x_offset)
        object.__setattr__(
            self,
            "geometry",
            ClearanceGeometry(
                vehicle_length_m=length,
                vehicle_width_m=width,
                laser_x_offset_m=laser_x_offset,
            ),
        )
        object.__setattr__(self, "local_footprint_samples", samples)
        object.__setattr__(self, "distance_field_m", distance_field)
        object.__setattr__(self, "unknown_mask", unknown)
        object.__setattr__(
            self, "unknown_cell_count", int(np.count_nonzero(unknown))
        )

    def footprint_clearance(self, pose: Pose2D) -> ClearanceMeasurement:
        """Return map clearance bound to the evaluator's exact geometry."""

        if not isinstance(pose, Pose2D):
            raise TypeError("pose must be a Pose2D")

        samples = np.asarray(self.local_footprint_samples, dtype=float)
        cosine = math.cos(pose.yaw_rad)
        sine = math.sin(pose.yaw_rad)
        world_x = pose.x_m + cosine * samples[:, 0] - sine * samples[:, 1]
        world_y = pose.y_m + sine * samples[:, 0] + cosine * samples[:, 1]
        height, width = self.occupied_mask.shape
        maximum_x = self.origin_x_m + width * self.resolution_m
        maximum_y = self.origin_y_m + height * self.resolution_m

        if (
            np.any(world_x < self.origin_x_m)
            or np.any(world_x >= maximum_x)
            or np.any(world_y < self.origin_y_m)
            or np.any(world_y >= maximum_y)
        ):
            return ClearanceMeasurement(0.0, self.geometry)

        cell_columns = np.floor(
            (world_x - self.origin_x_m) / self.resolution_m
        ).astype(int)
        cell_rows = np.floor(
            (world_y - self.origin_y_m) / self.resolution_m
        ).astype(int)
        if np.any(self.occupied_mask[cell_rows, cell_columns]):
            return ClearanceMeasurement(0.0, self.geometry)

        if not np.any(self.occupied_mask):
            return ClearanceMeasurement(float("inf"), self.geometry)
        # OccupancyGrid/YAML origins locate the outer corner of cell (0, 0),
        # whereas the EDT sample at array index zero is that cell's center.
        columns = (world_x - self.origin_x_m) / self.resolution_m - 0.5
        rows = (world_y - self.origin_y_m) / self.resolution_m - 0.5
        clearances = map_coordinates(
            self.distance_field_m,
            np.vstack((rows, columns)),
            order=1,
            mode="nearest",
            prefilter=False,
        )
        return ClearanceMeasurement(
            float(np.min(clearances)), self.geometry
        )


def _normalize_occupied_mask(value: Any) -> Tuple[np.ndarray, np.ndarray]:
    masked_unknown = None
    if np.ma.isMaskedArray(value):
        masked_unknown = np.ma.getmaskarray(value)
        value = np.ma.getdata(value)
    try:
        mask = np.asarray(value)
    except Exception as error:
        raise TypeError("occupied_mask must be array-like") from error
    if mask.ndim != 2:
        raise ValueError("occupied_mask must be two-dimensional")
    if not mask.size or 0 in mask.shape:
        raise ValueError("occupied_mask must be non-empty")

    if mask.dtype == np.bool_:
        occupied = np.array(mask, dtype=bool, copy=True)
        unknown = np.zeros(mask.shape, dtype=bool)
    else:
        if not np.issubdtype(mask.dtype, np.number):
            raise TypeError("occupied_mask must contain binary numeric values")
        allowed = (mask == -1) | (mask == 0) | (mask == 1)
        if not np.all(np.isfinite(mask)) or not np.all(allowed):
            raise ValueError("occupied_mask must contain only -1, 0, or 1")
        unknown = np.array(mask == -1, dtype=bool, copy=True)
        occupied = np.array(mask == 1, dtype=bool, copy=True)
    if masked_unknown is not None:
        # Masked cells have no free-space evidence and are therefore occupied
        # for this fail-closed acceptance evaluator.
        unknown |= masked_unknown
    occupied |= unknown
    return occupied, unknown


def _rectangle_samples(
    length_m: float, width_m: float, spacing_m: float
) -> Tuple[Tuple[float, float], ...]:
    x_segments = max(1, int(math.ceil(length_m / spacing_m)))
    y_segments = max(1, int(math.ceil(width_m / spacing_m)))
    x_values = np.linspace(-length_m / 2.0, length_m / 2.0, x_segments + 1)
    y_values = np.linspace(-width_m / 2.0, width_m / 2.0, y_segments + 1)
    return tuple(
        (float(x_value), float(y_value))
        for x_value in x_values
        for y_value in y_values
    )


def scan_footprint_clearance(
    ranges_m: Iterable[float],
    angle_min_rad: float,
    angle_increment_rad: float,
    laser_x_offset_m: float,
    vehicle_length_m: float,
    vehicle_width_m: float,
) -> Optional[ClearanceMeasurement]:
    """Return minimum finite scan-endpoint distance to the vehicle body.

    Endpoints are transformed from the laser frame to the vehicle frame using
    the longitudinal laser extrinsic. Planner-reported clearance is deliberately
    absent from this interface.
    """

    if isinstance(ranges_m, (str, bytes)):
        raise TypeError("ranges_m must be an iterable of ranges")
    try:
        ranges = iter(ranges_m)
    except TypeError as error:
        raise TypeError("ranges_m must be an iterable of ranges") from error

    angle_min = _finite_number(angle_min_rad, "angle_min_rad")
    angle_increment = _finite_number(
        angle_increment_rad, "angle_increment_rad"
    )
    laser_x_offset = _finite_number(laser_x_offset_m, "laser_x_offset_m")
    vehicle_length = _positive_number(vehicle_length_m, "vehicle_length_m")
    vehicle_width = _positive_number(vehicle_width_m, "vehicle_width_m")
    geometry = ClearanceGeometry(
        vehicle_length_m=vehicle_length,
        vehicle_width_m=vehicle_width,
        laser_x_offset_m=laser_x_offset,
    )
    half_length = vehicle_length / 2.0
    half_width = vehicle_width / 2.0
    minimum = None

    for index, raw_range in enumerate(ranges):
        if isinstance(raw_range, bool) or not isinstance(raw_range, Real):
            raise TypeError("ranges_m must contain numbers")
        distance = float(raw_range)
        if not math.isfinite(distance):
            continue
        if distance < 0.0:
            continue
        angle = angle_min + index * angle_increment
        endpoint_x = laser_x_offset + distance * math.cos(angle)
        endpoint_y = distance * math.sin(angle)
        if not math.isfinite(endpoint_x) or not math.isfinite(endpoint_y):
            continue
        outside_x = max(abs(endpoint_x) - half_length, 0.0)
        outside_y = max(abs(endpoint_y) - half_width, 0.0)
        clearance = math.hypot(outside_x, outside_y)
        minimum = clearance if minimum is None else min(minimum, clearance)

    if minimum is None:
        return None
    return ClearanceMeasurement(minimum, geometry)


__all__ = [
    "ClearanceGeometry",
    "ClearanceMeasurement",
    "MapClearanceEvaluator",
    "Pose2D",
    "scan_footprint_clearance",
]
