from dataclasses import FrozenInstanceError
import math

import numpy as np
import pytest

from vda_rhp_benchmark.map_clearance import (
    MapClearanceEvaluator,
    Pose2D,
    scan_footprint_clearance,
)
from vda_rhp_benchmark.metrics import compute_case_metrics


def obstacle_map(size=61, resolution=0.05):
    occupied = np.zeros((size, size), dtype=bool)
    origin = -(size // 2) * resolution - resolution / 2.0
    return occupied, resolution, origin


def cell_for(value, origin, resolution):
    return int(round((value - origin) / resolution - 0.5))


def evaluator_with_point_obstacle(x, y):
    occupied, resolution, origin = obstacle_map()
    occupied[
        cell_for(y, origin, resolution),
        cell_for(x, origin, resolution),
    ] = True
    return MapClearanceEvaluator(
        occupied_mask=occupied,
        resolution_m=resolution,
        origin_x_m=origin,
        origin_y_m=origin,
        vehicle_length_m=0.50,
        vehicle_width_m=0.20,
        laser_x_offset_m=0.12,
    )


def test_axis_aligned_footprint_uses_physical_rectangle_not_center_distance():
    evaluator = evaluator_with_point_obstacle(0.50, 0.0)

    clearance = evaluator.footprint_clearance(Pose2D(0.0, 0.0, 0.0))

    assert clearance.clearance_m == pytest.approx(0.25, abs=0.06)
    with pytest.raises(FrozenInstanceError):
        evaluator.resolution_m = 1.0


def test_occupied_cell_area_is_conservatively_closer_than_its_center():
    evaluator = evaluator_with_point_obstacle(0.50, 0.0)

    clearance = evaluator.footprint_clearance(Pose2D(0.0, 0.0, 0.0))

    assert clearance.clearance_m == pytest.approx(
        0.25 - 0.05 / math.sqrt(2.0)
    )


def test_rotated_footprint_is_transformed_at_the_ground_truth_pose():
    evaluator = evaluator_with_point_obstacle(0.0, 0.30)

    axis_aligned = evaluator.footprint_clearance(Pose2D(0.0, 0.0, 0.0))
    rotated = evaluator.footprint_clearance(
        Pose2D(0.0, 0.0, math.pi / 2.0)
    )

    assert axis_aligned.clearance_m > rotated.clearance_m
    assert axis_aligned.clearance_m == pytest.approx(0.20, abs=0.06)
    assert rotated.clearance_m == pytest.approx(0.05, abs=0.06)


def test_footprint_interior_is_sampled_no_coarser_than_map_resolution():
    evaluator = evaluator_with_point_obstacle(0.0, 0.0)

    assert (
        evaluator.footprint_clearance(Pose2D(0.0, 0.0, 0.0)).clearance_m
        == 0.0
    )
    local_points = evaluator.local_footprint_samples
    assert any(np.allclose(point, (0.0, 0.0), atol=0.026) for point in local_points)
    unique_x = sorted(set(round(point[0], 9) for point in local_points))
    unique_y = sorted(set(round(point[1], 9) for point in local_points))
    assert max(np.diff(unique_x)) <= evaluator.resolution_m + 1e-12
    assert max(np.diff(unique_y)) <= evaluator.resolution_m + 1e-12


@pytest.mark.parametrize(
    "pose",
    [
        Pose2D(1.45, 0.0, 0.0),
        Pose2D(-1.45, 0.0, 0.0),
        Pose2D(0.0, 1.45, math.pi / 4.0),
    ],
)
def test_any_footprint_sample_outside_the_registered_map_is_zero(pose):
    evaluator = evaluator_with_point_obstacle(0.0, 0.0)

    assert evaluator.footprint_clearance(pose).clearance_m == 0.0


def test_nonzero_origin_is_the_outer_corner_of_occupancy_cell_zero():
    occupied = np.zeros((9, 9), dtype=bool)
    occupied[4, 6] = True
    evaluator = MapClearanceEvaluator(
        occupied_mask=occupied,
        resolution_m=0.10,
        origin_x_m=2.0,
        origin_y_m=-3.0,
        vehicle_length_m=0.20,
        vehicle_width_m=0.20,
        laser_x_offset_m=0.12,
    )

    clearance = evaluator.footprint_clearance(
        Pose2D(x_m=2.25, y_m=-2.55, yaw_rad=0.0)
    )

    assert clearance.clearance_m == pytest.approx(
        0.30 - 0.10 / math.sqrt(2.0)
    )


def test_unknown_occupancy_cells_are_fail_closed_and_auditable():
    occupancy = np.zeros((9, 9), dtype=np.int8)
    occupancy[4, 4] = -1
    evaluator = MapClearanceEvaluator(
        occupied_mask=occupancy,
        resolution_m=0.10,
        origin_x_m=2.0,
        origin_y_m=-3.0,
        vehicle_length_m=0.20,
        vehicle_width_m=0.20,
        laser_x_offset_m=0.12,
    )

    assert evaluator.unknown_cell_count == 1
    assert evaluator.unknown_mask[4, 4]
    assert evaluator.occupied_mask[4, 4]
    assert (
        evaluator.footprint_clearance(
            Pose2D(x_m=2.45, y_m=-2.55, yaw_rad=0.0)
        ).clearance_m
        == 0.0
    )


def test_scan_clearance_applies_laser_extrinsic_before_footprint_distance():
    clearance = scan_footprint_clearance(
        ranges_m=[0.30],
        angle_min_rad=0.0,
        angle_increment_rad=0.1,
        laser_x_offset_m=0.12,
        vehicle_length_m=0.50,
        vehicle_width_m=0.29,
    )

    assert clearance.clearance_m == pytest.approx(0.17)
    no_offset = scan_footprint_clearance(
        ranges_m=[0.30],
        angle_min_rad=0.0,
        angle_increment_rad=0.1,
        laser_x_offset_m=0.0,
        vehicle_length_m=0.50,
        vehicle_width_m=0.29,
    )
    assert no_offset.clearance_m == pytest.approx(0.05)


def test_map_and_scan_clearance_return_bound_immutable_measurements():
    evaluator = evaluator_with_point_obstacle(0.50, 0.0)

    map_measurement = evaluator.footprint_clearance(
        Pose2D(0.0, 0.0, 0.0)
    )
    scan_measurement = scan_footprint_clearance(
        ranges_m=[0.30],
        angle_min_rad=0.0,
        angle_increment_rad=0.1,
        laser_x_offset_m=0.12,
        vehicle_length_m=0.50,
        vehicle_width_m=0.29,
    )

    assert map_measurement.clearance_m == pytest.approx(0.25, abs=0.06)
    assert map_measurement.geometry.vehicle_length_m == 0.50
    assert map_measurement.geometry.vehicle_width_m == 0.20
    assert map_measurement.geometry.laser_x_offset_m == 0.12
    assert scan_measurement.clearance_m == pytest.approx(0.17)
    assert scan_measurement.geometry.vehicle_length_m == 0.50
    assert scan_measurement.geometry.vehicle_width_m == 0.29
    assert scan_measurement.geometry.laser_x_offset_m == 0.12
    with pytest.raises(FrozenInstanceError):
        map_measurement.clearance_m = 100.0


def test_map_evaluator_binds_its_physical_geometry_for_metric_evidence():
    evaluator = evaluator_with_point_obstacle(0.50, 0.0)

    geometry = evaluator.geometry

    assert geometry.vehicle_length_m == 0.50
    assert geometry.vehicle_width_m == 0.20
    assert geometry.laser_x_offset_m == 0.12
    with pytest.raises(FrozenInstanceError):
        geometry.vehicle_length_m = 0.10


def test_scan_clearance_ignores_nonfinite_endpoints_and_detects_inside_hits():
    assert scan_footprint_clearance(
        ranges_m=[float("nan"), float("inf")],
        angle_min_rad=0.0,
        angle_increment_rad=0.1,
        laser_x_offset_m=0.12,
        vehicle_length_m=0.50,
        vehicle_width_m=0.29,
    ) is None
    assert scan_footprint_clearance(
        ranges_m=[0.05],
        angle_min_rad=math.pi,
        angle_increment_rad=0.1,
        laser_x_offset_m=0.12,
        vehicle_length_m=0.50,
        vehicle_width_m=0.29,
    ).clearance_m == 0.0


def test_forged_planner_clearance_cannot_override_map_or_scan_truth():
    evaluator = evaluator_with_point_obstacle(0.50, 0.0)
    map_clearance = evaluator.footprint_clearance(Pose2D(0.0, 0.0, 0.0))
    metrics = compute_case_metrics(
        {
            "sim_time_s": [0.0, 1.0],
            "wall_elapsed_s": [0.0, 1.0],
            "collision_count": [0, 0],
            "reset_count": [0, 0],
            "command_finite": [True, True],
            "independent_map_clearance_m": [map_clearance, map_clearance],
            "independent_scan_clearance_m": [
                scan_footprint_clearance(
                    ranges_m=[0.37],
                    angle_min_rad=0.0,
                    angle_increment_rad=0.1,
                    laser_x_offset_m=0.12,
                    vehicle_length_m=0.50,
                    vehicle_width_m=0.20,
                ),
                scan_footprint_clearance(
                    ranges_m=[0.63],
                    angle_min_rad=0.0,
                    angle_increment_rad=0.1,
                    laser_x_offset_m=0.12,
                    vehicle_length_m=0.50,
                    vehicle_width_m=0.20,
                ),
            ],
            "planner_reported_clearance_m": [100.0, 100.0],
        }
    )

    assert metrics.minimum_clearance_m == pytest.approx(
        map_clearance.clearance_m
    )
    assert metrics.planner_clearance_discrepancy_max_m == pytest.approx(
        100.0 - map_clearance.clearance_m
    )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"resolution_m": 0.0}, "resolution"),
        ({"occupied_mask": np.zeros((2, 2, 2))}, "two-dimensional"),
        ({"vehicle_length_m": -1.0}, "vehicle_length"),
    ],
)
def test_map_clearance_rejects_invalid_geometry(kwargs, match):
    occupied = np.zeros((3, 3), dtype=bool)
    arguments = {
        "occupied_mask": occupied,
        "resolution_m": 0.1,
        "origin_x_m": 0.0,
        "origin_y_m": 0.0,
        "vehicle_length_m": 0.50,
        "vehicle_width_m": 0.29,
        "laser_x_offset_m": 0.12,
    }
    arguments.update(kwargs)
    with pytest.raises((TypeError, ValueError), match=match):
        MapClearanceEvaluator(**arguments)
