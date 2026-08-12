import math
from types import SimpleNamespace

import numpy as np
import pytest

from f1tenth_gym_ros_bridge.simulation_state import (
    BenchmarkRunGate,
    CommandWatchdog,
    EpisodeEndWarningLatch,
    ExperimentAccumulator,
    RelativeOdomOrigin,
    drive_command_is_finite,
)


def test_benchmark_run_gate_holds_until_exactly_the_first_start():
    gate = BenchmarkRunGate(True)

    assert gate.started is False
    assert gate.wall_elapsed_s(20.0, 10.0) == 0.0
    assert gate.start() is True
    assert gate.started is True
    assert gate.start() is False
    assert gate.wall_elapsed_s(20.0, 10.0) == 10.0


def test_nonbenchmark_run_gate_starts_immediately():
    gate = BenchmarkRunGate(False)

    assert gate.started is True
    assert gate.start() is False


@pytest.mark.parametrize(
    "now_s,start_s",
    (
        (float("nan"), 1.0),
        (float("inf"), 1.0),
        (1.0, float("nan")),
        (1.0, float("-inf")),
    ),
)
def test_run_gate_rejects_nonfinite_wall_clocks(now_s, start_s):
    gate = BenchmarkRunGate(True)

    with pytest.raises(ValueError, match="finite"):
        gate.wall_elapsed_s(now_s, start_s)


def test_run_gate_held_wall_time_is_zero_and_started_time_is_nonnegative():
    gate = BenchmarkRunGate(True)

    assert gate.wall_elapsed_s(1_000_000.0, -1_000_000.0) == 0.0
    assert gate.start() is True
    assert gate.wall_elapsed_s(9.0, 10.0) == 0.0
    assert math.isfinite(gate.wall_elapsed_s(12.5, 10.0))


def test_drive_command_finite_contract_covers_all_five_fields():
    fields = {
        "steering_angle": 0.1,
        "steering_angle_velocity": 0.0,
        "speed": 1.0,
        "acceleration": 0.0,
        "jerk": 0.0,
    }
    assert drive_command_is_finite(SimpleNamespace(**fields)) is True
    for name in fields:
        invalid = dict(fields)
        invalid[name] = float("nan")
        assert drive_command_is_finite(SimpleNamespace(**invalid)) is False


def test_episode_end_warning_is_edge_triggered_and_rearms_after_recovery():
    latch = EpisodeEndWarningLatch()

    assert latch.should_report(False) is False
    assert latch.should_report(True) is True
    assert latch.should_report(True) is False
    assert latch.should_report(False) is False
    assert latch.should_report(True) is True


def test_episode_end_warning_rearms_after_explicit_reset():
    latch = EpisodeEndWarningLatch()

    assert latch.should_report(True) is True
    latch.reset()
    assert latch.should_report(True) is True


def test_collision_is_latched_and_reset_count_stays_zero_without_auto_reset():
    acc = ExperimentAccumulator(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]))
    acc.update(0.5, 0.0, collision=True, reset_happened=False, now_s=2.0)
    acc.update(0.6, 0.0, collision=False, reset_happened=False, now_s=2.1)
    assert acc.collision_count == 1
    assert acc.collision
    assert acc.reset_count == 0


def test_crossing_start_after_forward_progress_increments_lap_once():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    for index, point in enumerate((centerline[1], centerline[2], centerline[3], centerline[0])):
        acc.update(float(point[0]), float(point[1]), False, False, float(index + 1))
    assert acc.lap_count == 1
    assert acc.last_lap_time_s > 0.0


def test_start_line_jitter_and_teleport_do_not_increment_lap():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(
        centerline,
        minimum_lap_fraction=0.90,
        maximum_step_fraction=0.30,
    )
    for point in (centerline[0], centerline[3], centerline[0], centerline[2]):
        acc.update(float(point[0]), float(point[1]), False, False, 1.0)
    assert acc.lap_count == 0
    assert acc.rejected_progress_jump_count >= 1


def test_relative_odom_starts_at_zero_and_never_uses_map_frame():
    origin = RelativeOdomOrigin(x_m=10.0, y_m=-3.0, yaw_rad=0.5)
    relative = origin.to_relative(x_m=10.0, y_m=-3.0, yaw_rad=0.5)
    assert np.allclose((relative.x_m, relative.y_m, relative.yaw_rad), (0.0, 0.0, 0.0))


def test_relative_odom_rotates_translation_into_zero_origin_frame():
    origin = RelativeOdomOrigin(x_m=10.0, y_m=-3.0, yaw_rad=np.pi / 2.0)
    relative = origin.to_relative(x_m=10.0, y_m=-2.0, yaw_rad=np.pi / 2.0)
    assert np.allclose((relative.x_m, relative.y_m, relative.yaw_rad), (1.0, 0.0, 0.0))


def test_command_watchdog_returns_zero_after_timeout():
    watchdog = CommandWatchdog(timeout_s=0.20)
    watchdog.update(steering_rad=0.1, speed_mps=2.0, stamp_s=1.0)
    assert watchdog.command_at(1.19).speed_mps == 2.0
    assert watchdog.command_at(1.21).speed_mps == 0.0


def test_initial_reset_pose_sets_progress_baseline_without_counting_a_reset():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=1.0, y_m=1.0, now_s=0.0)

    acc.update(0.0, 1.0, collision=False, reset_happened=False, now_s=1.0)

    assert acc.progress_m == 1.0
    assert acc.lap_count == 0
    assert acc.rejected_progress_jump_count == 0
    assert acc.reset_count == 0


def test_full_lap_uses_arbitrary_initialized_position_as_seam():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=1.0, y_m=1.0, now_s=0.0)

    for index, point in enumerate(
        (centerline[3], centerline[0], centerline[1], centerline[2]),
        start=1,
    ):
        acc.update(*point, collision=False, reset_happened=False, now_s=float(index))

    assert acc.lap_count == 1
    assert acc.progress_m == 4.0


def test_actual_reset_moves_lap_seam_without_crediting_reset_pose():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.update(
        *centerline[2],
        collision=False,
        reset_happened=True,
        now_s=0.0,
    )

    for index, point in enumerate(
        (centerline[3], centerline[0], centerline[1], centerline[2]),
        start=1,
    ):
        acc.update(*point, collision=False, reset_happened=False, now_s=float(index))

    assert acc.reset_count == 1
    assert acc.progress_m == 4.0
    assert acc.lap_count == 1


def test_rejected_forward_jump_rebases_and_next_normal_step_recovers():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=0.0, y_m=0.0, now_s=0.0)

    acc.update(*centerline[2], collision=False, reset_happened=False, now_s=1.0)
    acc.update(*centerline[3], collision=False, reset_happened=False, now_s=2.0)

    assert acc.rejected_progress_jump_count == 1
    assert acc.progress_m == 1.0


def test_rejected_reverse_wrap_rebases_and_forward_crossing_recovers():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=0.0, y_m=0.0, now_s=0.0)

    acc.update(*centerline[3], collision=False, reset_happened=False, now_s=1.0)
    acc.update(*centerline[0], collision=False, reset_happened=False, now_s=2.0)
    acc.update(*centerline[1], collision=False, reset_happened=False, now_s=3.0)

    assert acc.rejected_progress_jump_count == 1
    assert acc.progress_m == 1.0
    assert acc.lap_count == 0


def test_reverse_seam_jitter_does_not_inflate_public_progress():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=0.0, y_m=0.0, now_s=0.0)

    for index, point in enumerate(
        ((0.0, 0.1), (0.0, 0.0), (0.0, 0.1), (0.0, 0.0)),
        start=1,
    ):
        acc.update(*point, collision=False, reset_happened=False, now_s=float(index))

    assert acc.rejected_progress_jump_count == 2
    assert np.isclose(acc.progress_m, 0.0)
    assert acc.lap_count == 0


def test_disconnected_forward_arcs_cannot_be_stitched_into_a_lap():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=0.0, y_m=0.0, now_s=0.0)

    points = (
        centerline[1],
        centerline[2],
        centerline[3],
        centerline[1],
        centerline[2],
        centerline[3],
        centerline[0],
    )
    for index, point in enumerate(points, start=1):
        acc.update(*point, collision=False, reset_happened=False, now_s=float(index))

    assert acc.rejected_progress_jump_count == 1
    assert acc.lap_count == 0


def test_forward_reverse_oscillation_does_not_inflate_public_progress():
    centerline = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    acc = ExperimentAccumulator(centerline)
    acc.initialize(x_m=0.0, y_m=0.0, now_s=0.0)

    for index, point in enumerate(
        (centerline[1], centerline[0], centerline[1], centerline[0]),
        start=1,
    ):
        acc.update(*point, collision=False, reset_happened=False, now_s=float(index))

    assert acc.progress_m == 0.0
    assert acc.lap_count == 0
