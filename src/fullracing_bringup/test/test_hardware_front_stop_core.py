import math

import pytest

from fullracing_bringup.hardware_front_stop_core import (
    FrontStopConfig,
    FrontStopEvidence,
    FrontStopMonitor,
    evaluate_scan,
    scan_acquisition_end_stamp_ns,
)


CONFIG = FrontStopConfig()


def full_scan(default=math.inf):
    return -math.pi, 0.0043, [default] * 1462


def healthy_scan():
    angle_min, increment, ranges = full_scan()
    for index in range(CONFIG.minimum_finite_return_count):
        ranges[index] = 2.0
    return angle_min, increment, ranges


def evaluate(angle_min, increment, ranges):
    return evaluate_scan(
        angle_min=angle_min,
        angle_max=angle_min + (len(ranges) - 1) * increment,
        angle_increment=increment,
        range_min=0.05,
        range_max=10.0,
        ranges=ranges,
        config=CONFIG,
    )


def closest_index(angle_min, increment, angle=0.0):
    return round((angle - angle_min) / increment)


def test_acquisition_end_uses_first_ray_stamp_plus_bounded_scan_time():
    assert scan_acquisition_end_stamp_ns(12, 900_000_000, 0.10) == 13_000_000_000
    for scan_time in (0.0, 0.079, 0.121, math.nan):
        assert scan_acquisition_end_stamp_ns(1, 0, scan_time) is None


def test_confirmed_vehicle_geometry_preserves_22cm_bumper_stop_clearance():
    assert math.isclose(CONFIG.protected_half_width_m, 0.1965)
    assert math.isclose(CONFIG.laser_to_front_bumper_m, 0.18)
    assert math.isclose(CONFIG.stop_clearance_m, 0.22)
    assert math.isclose(CONFIG.release_clearance_m, 0.24)


def test_one_metre_track_wall_is_outside_front_vehicle_corridor():
    angle_min, increment, ranges = healthy_scan()
    wall_angle = math.atan2(0.5, 0.5)
    ranges[closest_index(angle_min, increment, wall_angle)] = math.hypot(0.5, 0.5)
    evidence = evaluate(angle_min, increment, ranges)
    assert evidence.evidence_valid
    assert evidence.obstacle_point_count == 0
    assert not FrontStopMonitor(CONFIG).update(evidence).active


def test_central_obstacle_is_measured_from_front_bumper_and_stops():
    angle_min, increment, ranges = healthy_scan()
    ranges[closest_index(angle_min, increment)] = 0.39
    evidence = evaluate(angle_min, increment, ranges)
    assert evidence.evidence_valid
    assert evidence.obstacle_point_count == 1
    assert math.isclose(evidence.minimum_bumper_clearance_m, 0.21, abs_tol=1e-5)
    assert FrontStopMonitor(CONFIG).update(evidence).active


def test_missing_sparse_or_malformed_evidence_fails_closed():
    all_inf = evaluate(*full_scan())
    assert not all_inf.evidence_valid
    assert all_inf.reason == "insufficient_finite_returns"
    assert FrontStopMonitor(CONFIG).update(all_inf).active

    angle_min, increment, ranges = healthy_scan()
    ranges[closest_index(angle_min, increment)] = math.nan
    bad_front = evaluate(angle_min, increment, ranges)
    assert not bad_front.evidence_valid
    assert bad_front.reason == "scan_ranges_unusable"

    uncovered = evaluate(-math.pi, 0.0043, [math.inf] * 100)
    assert not uncovered.evidence_valid
    assert uncovered.reason == "forward_sector_not_covered"


def test_stop_release_hysteresis_does_not_chatter():
    monitor = FrontStopMonitor(CONFIG)

    def evidence(clearance):
        return FrontStopEvidence(True, clearance, 1, "measured")

    assert not monitor.update(evidence(0.30)).active
    assert not monitor.update(evidence(0.23)).active
    assert monitor.update(evidence(0.22)).active
    assert monitor.update(evidence(0.23)).active
    assert not monitor.update(evidence(0.24)).active


@pytest.mark.parametrize(
    "changes",
    (
        {"vehicle_width_m": 0.0},
        {"laser_x_offset_m": 0.30},
        {"lateral_margin_m": -0.01},
        {"stop_forward_distance_m": 0.17},
        {"release_forward_distance_m": 0.40},
        {"minimum_forward_valid_fraction": 0.0},
        {"maximum_angle_increment_rad": 0.0},
        {"minimum_finite_return_count": 0},
    ),
)
def test_invalid_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        FrontStopConfig(**changes)
