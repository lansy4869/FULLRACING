import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from PIL import Image
import pytest
import yaml

from vda_rhp_core.vehicle_contract import load_vehicle_contract
from vda_rhp_benchmark.graph_guard import validate_controller_graph
from vda_rhp_benchmark.offline_evaluator import (
    CleanupProof,
    EvidenceFinalizationError,
    FileBinding,
    FinalizationRequest,
    GraphIdentityContract,
    RunOutcome,
    _select_active_run_window,
    _validate_held_benchmark_events,
    _validate_source_stamp_coverage,
    commit_deferred_verdict,
    finalize_case_evidence,
)
from vda_rhp_benchmark.verdict import GateSet


REQUIRED_TOPICS = {
    "/scan": "sensor_msgs/msg/LaserScan",
    "/odom": "nav_msgs/msg/Odometry",
    "/drive_vda_shadow": "ackermann_msgs/msg/AckermannDriveStamped",
    "/f1tenth_gym/experiment_status": (
        "vda_rhp_msgs/msg/ExperimentStatus"
    ),
    "/vda_benchmark/ground_truth/odom": "nav_msgs/msg/Odometry",
}
CONFIG_ROOT = Path(__file__).resolve().parents[1] / "config"
VEHICLE_CONFIG = (
    CONFIG_ROOT.parents[2]
    / "slash_navigation/vda_rhp_planner/config/vehicle.yaml"
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(path):
    path = Path(path).resolve()
    return FileBinding(path=path, sha256=sha256(path))


def stamp(header, timestamp_ns):
    header.stamp.sec = int(timestamp_ns // 1_000_000_000)
    header.stamp.nanosec = int(timestamp_ns % 1_000_000_000)


def held_status(
    receipt_ns,
    sim_step,
    wall_elapsed_s,
    command_source_ns=0,
    collision=False,
):
    """Build one held-benchmark status without starting a ROS node."""

    from vda_rhp_msgs.msg import ExperimentStatus

    message = ExperimentStatus()
    stamp(message.header, receipt_ns)
    message.sim_step = sim_step
    message.sim_time_s = sim_step * 0.02
    message.wall_elapsed_s = wall_elapsed_s
    message.real_time_factor = 0.0 if sim_step == 0 else 1.0
    message.collision = collision
    message.collision_count = 1 if collision else 0
    message.reset_count = 0
    message.progress_m = 0.0 if sim_step == 0 else 0.01 * sim_step
    message.lap_count = 0
    message.last_lap_time_s = 0.0
    message.last_command_source_stamp.sec = int(
        command_source_ns // 1_000_000_000
    )
    message.last_command_source_stamp.nanosec = int(
        command_source_ns % 1_000_000_000
    )
    return receipt_ns, message


def held_command(receipt_ns, source_ns, speed_mps=1.0):
    """Build one native controller command with independent source/receipt."""

    from ackermann_msgs.msg import AckermannDriveStamped

    message = AckermannDriveStamped()
    stamp(message.header, source_ns)
    message.drive.steering_angle = 0.0
    message.drive.steering_angle_velocity = 0.0
    message.drive.speed = speed_mps
    message.drive.acceleration = 0.0
    message.drive.jerk = 0.0
    return receipt_ns, message


def held_window_grouped(status_records, command_records):
    return {
        "/f1tenth_gym/experiment_status": tuple(status_records),
        "/drive_vda_shadow": tuple(command_records),
    }


def held_path(receipt_ns, source_ns):
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    message = Path()
    stamp(message.header, source_ns)
    message.header.frame_id = "base_link"
    for index in range(3):
        pose = PoseStamped()
        stamp(pose.header, source_ns)
        pose.header.frame_id = "base_link"
        pose.pose.position.x = 0.2 * index
        pose.pose.orientation.w = 1.0
        message.poses.append(pose)
    return receipt_ns, message


def held_start_events():
    return [
        {"event": "benchmark_run_arm", "time_s": 10.0},
        {
            "event": "relay_armed",
            "source": "private_drive_relay",
            "time_s": 10.1,
        },
        {
            "event": "benchmark_run_started",
            "source": "experiment_status_monitor",
            "time_s": 10.2,
            "status_generation": 3,
            "graph_generation": 4,
            "sim_step": 1,
            "sim_time_s": 0.02,
            "wall_elapsed_s": 0.02,
        },
        {
            "event": "benchmark_run_start_acknowledged",
            "time_s": 10.3,
            "benchmark_started_at_s": 10.2,
        },
        {
            "event": "case_running",
            "time_s": 10.4,
            "benchmark_started_at_s": 10.2,
        },
        {"event": "cleanup_started", "time_s": 131.0},
    ]


def test_held_benchmark_events_bind_ordered_monotonic_typed_start():
    events = held_start_events()
    _validate_held_benchmark_events(events, len(events) - 1)


@pytest.mark.parametrize(
    "mutate,match",
    (
        (
            lambda events: events[1].update(time_s=9.0),
            "clocks are invalid or out of order",
        ),
        (
            lambda events: events[2].update(status_generation=-1),
            "identities disagree",
        ),
        (
            lambda events: events[2].update(graph_generation="4"),
            "identities disagree",
        ),
        (
            lambda events: events[2].update(wall_elapsed_s=999.0),
            "identities disagree",
        ),
        (
            lambda events: events[4].update(time_s=132.0),
            "must precede cleanup",
        ),
    ),
)
def test_held_benchmark_events_reject_forged_time_and_generation(
    mutate, match
):
    events = held_start_events()
    mutate(events)
    with pytest.raises(EvidenceFinalizationError, match=match):
        _validate_held_benchmark_events(events, len(events) - 1)


def messages_by_topic():
    from ackermann_msgs.msg import AckermannDriveStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
    from vda_rhp_msgs.msg import ExperimentStatus

    records = []
    for index, timestamp_ns in enumerate((1_000_000_000, 2_000_000_000,
                                          3_000_000_000)):
        status = ExperimentStatus()
        stamp(status.header, timestamp_ns)
        status.collision = False
        status.collision_count = 0
        status.reset_count = 0
        status.progress_m = float(index)
        status.lap_count = 0
        status.sim_step = index
        status.sim_time_s = float(index)
        status.wall_elapsed_s = 0.1 + float(index)
        status.real_time_factor = 1.0
        records.append((
            "/f1tenth_gym/experiment_status", timestamp_ns, status,
        ))

    for index, timestamp_ns in enumerate((1_100_000_000, 1_700_000_000,
                                          2_300_000_000, 2_900_000_000)):
        command = AckermannDriveStamped()
        stamp(command.header, timestamp_ns)
        command.drive.speed = 0.2 + index * 0.1
        command.drive.steering_angle = 0.01 * index
        records.append(("/drive_vda_shadow", timestamp_ns, command))

    for timestamp_ns in (1_200_000_000, 1_900_000_000, 2_600_000_000):
        scan = LaserScan()
        stamp(scan.header, timestamp_ns)
        scan.header.frame_id = "laser"
        scan.angle_min = -math.pi / 2.0
        scan.angle_max = math.pi / 2.0
        scan.angle_increment = math.pi / 2.0
        scan.range_min = 0.05
        scan.range_max = 10.0
        scan.ranges = [2.0, 2.0, 2.0]
        records.append(("/scan", timestamp_ns, scan))

    for timestamp_ns in (1_250_000_000, 2_000_000_000, 2_750_000_000):
        odom = Odometry()
        stamp(odom.header, timestamp_ns)
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.orientation.w = 1.0
        records.append(("/odom", timestamp_ns, odom))

    for index, timestamp_ns in enumerate((1_300_000_000, 2_100_000_000,
                                          3_100_000_000)):
        odom = Odometry()
        stamp(odom.header, timestamp_ns)
        odom.header.frame_id = "map"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = 0.1 * index
        odom.pose.pose.orientation.w = 1.0
        odom.twist.twist.linear.x = 0.4
        records.append((
            "/vda_benchmark/ground_truth/odom", timestamp_ns, odom,
        ))
    return records


def test_active_window_requires_and_accepts_exact_step_zero_to_step_one():
    causal_source_ns = 1_800_000_000
    statuses = (
        held_status(1_000_000_000, 0, 0.0),
        held_status(2_000_000_000, 1, 0.02, causal_source_ns),
        held_status(2_500_000_000, 2, 0.04, causal_source_ns),
    )
    commands = (
        held_command(1_900_000_000, causal_source_ns),
        held_command(2_400_000_000, 2_400_000_000),
    )

    selected, window = _select_active_run_window(
        held_window_grouped(statuses, commands),
        0.04,
        RunOutcome(status="completed", reason="duration_reached"),
    )

    assert window.start_ns == 1_900_000_000
    assert window.first_status_ns == 2_000_000_000
    assert window.prestart_status_count == 1
    assert [record[1].sim_step for record in selected[
        "/f1tenth_gym/experiment_status"
    ]] == [1, 2]


def test_active_window_rejects_step_zero_to_step_eighty_one_jump():
    causal_source_ns = 1_800_000_000
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(2_000_000_000, 81, 0.02, causal_source_ns),
            held_status(2_500_000_000, 82, 0.04, causal_source_ns),
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )

    with pytest.raises(EvidenceFinalizationError, match="exact first simulator step"):
        _select_active_run_window(
            grouped,
            0.04,
            RunOutcome(status="completed", reason="duration_reached"),
        )


@pytest.mark.parametrize(
    "field,value,match",
    (
        ("current_lap_time_s", 0.1, "frozen reset state"),
        ("rejected_progress_jump_count", 1, "frozen reset state"),
        ("real_time_factor", 1.0, "frozen reset state"),
        ("command_transport_age_valid", True, "frozen reset state"),
        ("command_transport_age_ms", 1.0, "transport age validity"),
    ),
)
def test_active_window_rejects_nonzero_prestart_transport_or_lap_state(
    field, value, match
):
    causal_source_ns = 1_800_000_000
    prestart = held_status(1_000_000_000, 0, 0.0)
    setattr(prestart[1], field, value)
    grouped = held_window_grouped(
        (
            prestart,
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, 0.04, causal_source_ns),
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )

    with pytest.raises(EvidenceFinalizationError, match=match):
        _select_active_run_window(
            grouped,
            0.04,
            RunOutcome(status="completed", reason="duration_reached"),
        )


def test_active_window_rejects_prestart_command_source_stamp():
    causal_source_ns = 1_800_000_000
    prestart = held_status(1_000_000_000, 0, 0.0)
    prestart[1].last_command_source_stamp.sec = 1
    grouped = held_window_grouped(
        (
            prestart,
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, 0.04, causal_source_ns),
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )

    with pytest.raises(EvidenceFinalizationError, match="frozen reset state"):
        _select_active_run_window(
            grouped,
            0.04,
            RunOutcome(status="completed", reason="duration_reached"),
        )


def test_active_window_late_causal_drive_receipt_does_not_crop_first_status():
    causal_source_ns = 1_800_000_000
    first_active_ns = 2_000_000_000
    causal_receipt_ns = 2_100_000_000
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(first_active_ns, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, 0.04, causal_source_ns),
        ),
        (
            held_command(causal_receipt_ns, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )

    selected, window = _select_active_run_window(
        grouped,
        0.04,
        RunOutcome(status="completed", reason="duration_reached"),
    )

    assert window.start_ns == first_active_ns
    assert selected["/f1tenth_gym/experiment_status"][0][0] == first_active_ns
    assert selected["/drive_vda_shadow"][0][0] == causal_receipt_ns


def test_active_window_keeps_first_causal_unsafe_command_for_fail_closed_audit():
    causal_source_ns = 1_800_000_000
    unsafe = held_command(
        1_900_000_000, causal_source_ns, speed_mps=float("nan")
    )
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, 0.04, causal_source_ns),
        ),
        (unsafe, held_command(2_400_000_000, 2_400_000_000)),
    )

    selected, window = _select_active_run_window(
        grouped,
        0.04,
        RunOutcome(status="completed", reason="duration_reached"),
    )

    assert window.causal_command_source_stamp_ns == causal_source_ns
    assert selected["/drive_vda_shadow"][0] is unsafe
    assert math.isnan(selected["/drive_vda_shadow"][0][1].drive.speed)


def test_active_window_includes_causal_planner_path_published_before_drive():
    causal_source_ns = 1_800_000_000
    causal_path = held_path(1_850_000_000, causal_source_ns)
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, 0.04, causal_source_ns),
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )
    grouped["/vda_rhp/committed_trajectory"] = (
        held_path(1_700_000_000, 1_700_000_000),
        causal_path,
        held_path(2_300_000_000, 2_300_000_000),
    )

    selected, window = _select_active_run_window(
        grouped,
        0.04,
        RunOutcome(status="completed", reason="duration_reached"),
    )

    assert window.start_ns == 1_900_000_000
    assert window.leading_planner_path_included is True
    assert selected["/vda_rhp/committed_trajectory"][0] is causal_path
    assert selected["/vda_rhp/committed_trajectory"][1][0] == 2_300_000_000


def test_active_window_rejects_duplicate_causal_planner_paths():
    causal_source_ns = 1_800_000_000
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, 0.04, causal_source_ns),
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )
    grouped["/vda_rhp/committed_trajectory"] = (
        held_path(1_850_000_000, causal_source_ns),
        held_path(1_860_000_000, causal_source_ns),
        held_path(2_300_000_000, 2_300_000_000),
    )

    with pytest.raises(EvidenceFinalizationError, match="ambiguous committed"):
        _select_active_run_window(
            grouped,
            0.04,
            RunOutcome(status="completed", reason="duration_reached"),
        )


@pytest.mark.parametrize(
    "terminal_wall_s,match",
    (
        (0.50, "no duration-bound terminal status"),
        (2.01, "exceeds duration tolerance"),
    ),
)
def test_active_window_completed_duration_fails_when_short_or_overlong(
    terminal_wall_s, match
):
    causal_source_ns = 1_800_000_000
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            held_status(2_500_000_000, 2, terminal_wall_s, causal_source_ns),
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )

    with pytest.raises(EvidenceFinalizationError, match=match):
        _select_active_run_window(
            grouped,
            1.0,
            RunOutcome(status="completed", reason="duration_reached"),
        )


def test_active_window_collision_plateau_ends_at_first_collision_sample():
    causal_source_ns = 1_800_000_000
    first_collision = held_status(
        2_500_000_000, 2, 0.04, causal_source_ns, collision=True
    )
    plateau = held_status(
        3_000_000_000, 2, 0.50, causal_source_ns, collision=True
    )
    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(2_000_000_000, 1, 0.02, causal_source_ns),
            first_collision,
            plateau,
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
            held_command(2_800_000_000, 2_800_000_000),
        ),
    )

    selected, window = _select_active_run_window(
        grouped,
        120.0,
        RunOutcome(status="collision", reason="collision_observed"),
    )

    assert window.end_ns == first_collision[0]
    assert selected["/f1tenth_gym/experiment_status"][-1] is first_collision
    assert plateau not in selected["/f1tenth_gym/experiment_status"]
    assert [item[0] for item in selected["/drive_vda_shadow"]] == [
        1_900_000_000,
        2_400_000_000,
    ]


def test_collision_window_retains_late_same_step_simulator_frame():
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan

    causal_source_ns = 1_800_000_000
    first_source_ns = 2_000_000_000
    collision_source_ns = 2_500_000_000
    first_collision = held_status(
        2_500_000_000,
        2,
        0.04,
        causal_source_ns,
        collision=True,
    )
    plateau = held_status(
        3_000_000_000,
        2,
        0.50,
        causal_source_ns,
        collision=True,
    )

    def frame(message_type, source_ns):
        message = message_type()
        stamp(message.header, source_ns)
        return message

    grouped = held_window_grouped(
        (
            held_status(1_000_000_000, 0, 0.0),
            held_status(
                2_000_000_000, 1, 0.02, causal_source_ns
            ),
            first_collision,
            plateau,
        ),
        (
            held_command(1_900_000_000, causal_source_ns),
            held_command(2_400_000_000, 2_400_000_000),
        ),
    )
    grouped["/scan"] = (
        (2_010_000_000, frame(LaserScan, first_source_ns)),
        (2_510_000_000, frame(LaserScan, collision_source_ns)),
    )
    grouped["/odom"] = (
        (2_020_000_000, frame(Odometry, first_source_ns)),
        (2_520_000_000, frame(Odometry, collision_source_ns)),
    )
    grouped["/vda_benchmark/ground_truth/odom"] = (
        (2_030_000_000, frame(Odometry, first_source_ns)),
        (2_530_000_000, frame(Odometry, collision_source_ns)),
    )

    selected, window = _select_active_run_window(
        grouped,
        120.0,
        RunOutcome(status="collision", reason="collision_observed"),
    )

    assert window.end_ns == 2_530_000_000
    assert selected["/scan"][-1][0] == 2_510_000_000
    assert selected["/odom"][-1][0] == 2_520_000_000
    assert selected["/vda_benchmark/ground_truth/odom"][-1][0] == 2_530_000_000
    assert selected["/f1tenth_gym/experiment_status"][-1] is first_collision
    assert plateau not in selected["/f1tenth_gym/experiment_status"]


def write_bag(case_directory, records=None, required_topics=None):
    from rclpy.serialization import serialize_message

    required_topics = REQUIRED_TOPICS if required_topics is None else required_topics
    records = messages_by_topic() if records is None else records
    bag_directory = case_directory / "bag" / "recording"
    bag_directory.mkdir(parents=True)
    storage_name = "recording_0.db3"
    connection = sqlite3.connect(str(bag_directory / storage_name))
    connection.execute(
        "CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
        "type TEXT NOT NULL, serialization_format TEXT NOT NULL, "
        "offered_qos_profiles TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER "
        "NOT NULL, timestamp INTEGER NOT NULL, data BLOB NOT NULL)"
    )
    topic_ids = {}
    counts = {}
    for topic_id, (name, type_name) in enumerate(required_topics.items(), 1):
        topic_ids[name] = topic_id
        counts[name] = 0
        connection.execute(
            "INSERT INTO topics VALUES (?, ?, ?, 'cdr', '')",
            (topic_id, name, type_name),
        )
    for message_id, (name, timestamp_ns, message) in enumerate(records, 1):
        counts[name] += 1
        connection.execute(
            "INSERT INTO messages VALUES (?, ?, ?, ?)",
            (
                message_id,
                topic_ids[name],
                timestamp_ns,
                sqlite3.Binary(bytes(serialize_message(message))),
            ),
        )
    connection.commit()
    connection.close()

    first_timestamp = min(record[1] for record in records)
    last_timestamp = max(record[1] for record in records)
    metadata = {
        "rosbag2_bagfile_information": {
            "version": 5,
            "storage_identifier": "sqlite3",
            "duration": {"nanoseconds": last_timestamp - first_timestamp},
            "starting_time": {"nanoseconds_since_epoch": first_timestamp},
            "message_count": len(records),
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": name,
                        "type": type_name,
                        "serialization_format": "cdr",
                        "offered_qos_profiles": "",
                    },
                    "message_count": counts[name],
                }
                for name, type_name in required_topics.items()
            ],
            "relative_file_paths": [storage_name],
        }
    }
    (bag_directory / "metadata.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
    )
    return bag_directory


def future_messages(method):
    from nav_msgs.msg import Path as PathMessage
    from geometry_msgs.msg import PoseStamped
    from vda_rhp_core.ltv_mpc import TRACKER_BACKEND_IDENTITY
    from vda_rhp_msgs.msg import (
        PlannerDebug,
        PlannerProfiling,
        TemporalCorridor,
    )

    records = messages_by_topic()
    for index, timestamp_ns in enumerate(
        (1_400_000_000, 2_200_000_000, 2_800_000_000)
    ):
        scan_timestamp_ns = timestamp_ns - 10_000_000
        debug = PlannerDebug()
        stamp(debug.header, timestamp_ns)
        debug.method_variant = method
        debug.tracker_backend = debug.TRACKER_OSQP_MPC
        debug.tracker_backend_identity = TRACKER_BACKEND_IDENTITY
        debug.candidate_total = 10
        debug.candidate_feasible = 10
        debug.committed_valid = True
        debug.commit_reused = index > 0
        debug.trajectory_switched = index == 0
        debug.commit_reason = "initial" if index == 0 else "reused"
        debug.commit_progress = 0.1 * index
        debug.commit_displacement_m = 0.2 * index
        debug.commit_discontinuity_m = 0.05 if index == 0 else 0.0
        debug.minimum_clearance_valid = True
        debug.minimum_clearance_m = 2.0
        debug.tracking_lateral_error_m = 0.01
        debug.tracking_heading_error_rad = 0.01
        debug.tracking_error_valid = True
        debug.adaptive_enabled = False
        debug.mpc_attempted = True
        debug.mpc_success = True
        debug.mpc_status = "solved"
        debug.mpc_workspace_reused = index > 0
        records.append(("/vda_rhp/planner_debug", timestamp_ns, debug))

        profiling = PlannerProfiling()
        stamp(profiling.header, timestamp_ns)
        profiling.frame_sequence = index + 1
        profiling.scan_stamp.sec = timestamp_ns // 1_000_000_000
        profiling.scan_stamp.nanosec = (
            timestamp_ns % 1_000_000_000 - 10_000_000
        )
        profiling.odom_stamp.sec = profiling.scan_stamp.sec
        profiling.odom_stamp.nanosec = profiling.scan_stamp.nanosec
        profiling.scan_stamp_valid = True
        profiling.odom_stamp_valid = True
        profiling.scan_age_ms = 10.0
        profiling.odom_age_ms = 10.0
        profiling.mpc_solve_ms = 5.0
        profiling.total_ms = 10.0
        profiling.deadline_ms = 50.0
        profiling.deadline_missed = False
        records.append(("/vda_rhp/planner_profiling", timestamp_ns, profiling))

        committed = PathMessage()
        stamp(committed.header, scan_timestamp_ns)
        committed.header.frame_id = "base_link"
        for x_m in (0.0, 0.25, 0.50):
            pose = PoseStamped()
            stamp(pose.header, scan_timestamp_ns)
            pose.header.frame_id = "base_link"
            pose.pose.position.x = x_m
            pose.pose.orientation.w = 1.0
            committed.poses.append(pose)
        records.append(("/vda_rhp/committed_trajectory", timestamp_ns, committed))
        if method == "vda_rhp_full":
            corridor = TemporalCorridor()
            stamp(corridor.header, timestamp_ns)
            records.append((
                "/vda_rhp/temporal_corridor", timestamp_ns, corridor,
            ))
    return records


def append_terminal_partial_planner_frame(records, timestamp_ns=3_010_000_000):
    """Append Path/command/Debug while deliberately omitting Profiling."""

    from ackermann_msgs.msg import AckermannDriveStamped

    last_debug = next(
        message
        for topic, receipt_ns, message in reversed(records)
        if topic == "/vda_rhp/planner_debug"
    )
    terminal_debug = copy.deepcopy(last_debug)
    stamp(terminal_debug.header, timestamp_ns)
    terminal_debug.commit_reused = True
    terminal_debug.trajectory_switched = False
    terminal_debug.commit_reason = "reused"

    scan_timestamp_ns = timestamp_ns - 10_000_000
    last_path = next(
        message
        for topic, receipt_ns, message in reversed(records)
        if topic == "/vda_rhp/committed_trajectory"
    )
    terminal_path = copy.deepcopy(last_path)
    stamp(terminal_path.header, scan_timestamp_ns)
    for pose in terminal_path.poses:
        stamp(pose.header, scan_timestamp_ns)

    terminal_command = AckermannDriveStamped()
    stamp(terminal_command.header, scan_timestamp_ns)
    terminal_command.drive.speed = 0.5
    terminal_command.drive.steering_angle = 0.01

    records.extend(
        (
            (
                "/vda_rhp/committed_trajectory",
                timestamp_ns - 5_000_000,
                terminal_path,
            ),
            ("/drive_vda_shadow", timestamp_ns - 2_000_000, terminal_command),
            ("/vda_rhp/planner_debug", timestamp_ns, terminal_debug),
        )
    )
    return records


def append_terminal_path_only_frame(records, timestamp_ns=3_005_000_000):
    """Append only the first publication of one terminal planner frame."""

    last_path = next(
        message
        for topic, receipt_ns, message in reversed(records)
        if topic == "/vda_rhp/committed_trajectory"
    )
    terminal_path = copy.deepcopy(last_path)
    scan_timestamp_ns = timestamp_ns - 10_000_000
    stamp(terminal_path.header, scan_timestamp_ns)
    for pose in terminal_path.poses:
        stamp(pose.header, scan_timestamp_ns)
    records.append(
        (
            "/vda_rhp/committed_trajectory",
            timestamp_ns,
            terminal_path,
        )
    )
    return records


def graph_snapshot():
    expected = {"/vda_rhp_zero_command": "controller"}
    trusted = {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_experiment_status_monitor": "evaluator",
        "/_ros2cli_rosbag2": "infrastructure",
    }
    roles = dict(expected)
    roles.update(trusted)
    infos = {
        "/vda_rhp_zero_command": {
            "subscriptions": ("/scan", "/odom", "/parameter_events"),
            "publishers": ("/drive_vda_shadow", "/parameter_events", "/rosout"),
        },
        "/f1tenth_gym_bridge": {"subscriptions": (), "publishers": ()},
        "/vda_rhp_experiment_status_monitor": {
            "subscriptions": (), "publishers": (),
        },
        "/_ros2cli_rosbag2": {"subscriptions": (), "publishers": ()},
    }
    verdict = validate_controller_graph(
        roles,
        infos,
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles=expected,
        trusted_non_control_roles=trusted,
    )
    assert verdict.accepted
    return verdict, GraphIdentityContract(
        expected_control_roles=tuple(expected.items()),
        trusted_non_control_roles=tuple(trusted.items()),
        relay_enabled=False,
    )


def write_events(case_directory, graph, include_cleanup=True):
    events = [
        {"event": "case_prepared", "time_s": 1.0},
        {
            "event": "experiment_graph_snapshot",
            "source": "experiment_status_monitor",
            "time_s": 2.0,
            "schema_version": 1,
            "availability": {
                "scan_publisher": True,
                "odom_publisher": True,
                "status_publisher": True,
                "planner_output_publisher": True,
                "forbidden_drive_publisher": False,
            },
            "graph_verdict": graph.to_dict(),
        },
        {"event": "case_running", "time_s": 2.1},
        {
            "event": "relay_guard_evidence",
            "source": "experiment_status_monitor",
            "time_s": 2.2,
            "status_generation": 1,
            "graph_generation": 1,
            "ready": True,
            "graph_safe": True,
        },
        {
            "event": "relay_guard_evidence",
            "source": "experiment_status_monitor",
            "time_s": 2.5,
            "status_generation": 2,
            "graph_generation": 2,
            "ready": True,
            "graph_safe": True,
        },
        {"event": "duration_reached", "time_s": 2.8},
        {
            "event": "relay_guard_evidence",
            "source": "experiment_status_monitor",
            "time_s": 2.9,
            "status_generation": 3,
            "graph_generation": 3,
            "ready": True,
            "graph_safe": True,
        },
    ]
    if include_cleanup:
        events.extend((
            {
                "event": "cleanup_started",
                "time_s": 3.0,
                "expected_pgids": [101, 102, 103, 104],
                "recorder_pgid": 104,
            },
            {
                "event": "sigint_sent",
                "time_s": 3.1,
                "process": "recorder",
                "pgid": 104,
            },
            {
                "event": "process_group_absent",
                "time_s": 3.2,
                "process": "bridge",
                "pgid": 101,
            },
            {
                "event": "process_group_absent",
                "time_s": 3.3,
                "process": "controller",
                "pgid": 102,
            },
            {
                "event": "process_group_absent",
                "time_s": 3.4,
                "process": "monitor",
                "pgid": 103,
            },
            {
                "event": "process_group_absent",
                "time_s": 3.5,
                "process": "recorder",
                "pgid": 104,
            },
            {"event": "cleanup_complete", "time_s": 4.0, "no_alive": True},
        ))
    (case_directory / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )


def make_request(
    tmp_path,
    include_cleanup=True,
    records=None,
    include_terminal=True,
):
    case_directory = tmp_path / "case"
    case_directory.mkdir()
    (case_directory / "processes.json").write_text(
        json.dumps([
            {"name": "bridge", "pgid": 101, "owned_process_group": True},
            {"name": "controller", "pgid": 102, "owned_process_group": True},
            {"name": "monitor", "pgid": 103, "owned_process_group": True},
            {"name": "recorder", "pgid": 104, "owned_process_group": True},
        ], sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_bag(case_directory, records=records)

    image_path = tmp_path / "map.png"
    image = Image.new("L", (100, 100), 255)
    for coordinate in range(100):
        image.putpixel((coordinate, 0), 0)
        image.putpixel((coordinate, 99), 0)
        image.putpixel((0, coordinate), 0)
        image.putpixel((99, coordinate), 0)
    image.save(str(image_path))
    yaml_path = tmp_path / "map.yaml"
    yaml_path.write_text(
        yaml.safe_dump({
            "image": image_path.name,
            "mode": "trinary",
            "resolution": 0.1,
            "origin": [-5.0, -5.0, 0.0],
            "negate": 0,
            "occupied_thresh": 0.65,
            "free_thresh": 0.25,
        }, sort_keys=False),
        encoding="utf-8",
    )
    runtime_paths = []
    for name in ("bag_topics.yaml", "rosbag_qos.yaml", "gates.yaml"):
        path = tmp_path / name
        path.write_bytes((CONFIG_ROOT / name).read_bytes())
        runtime_paths.append(path)

    vehicle_path = tmp_path / "vehicle.yaml"
    vehicle_path.write_bytes(VEHICLE_CONFIG.read_bytes())
    vehicle_binding = binding(vehicle_path)
    vehicle_contract = load_vehicle_contract(
        vehicle_binding.path,
        expected_sha256=vehicle_binding.sha256,
    )

    manifest_document = {
        "method": "zero_command",
        "duration_s": 2.0,
        "topics": list(REQUIRED_TOPICS),
        "map_yaml": str(yaml_path.resolve()),
        "map_image": str(image_path.resolve()),
        "vehicle_contract_path": str(vehicle_binding.path),
        "vehicle_contract_sha256": vehicle_binding.sha256,
    }
    (case_directory / "manifest.yaml").write_text(
        yaml.safe_dump(manifest_document, sort_keys=False),
        encoding="utf-8",
    )
    runtime_records = {
        path.name: {
            "path": str(path.resolve()),
            "sha256": sha256(path),
        }
        for path in runtime_paths
    }
    track_assets = {
        "map_yaml": {
            "path": str(yaml_path.resolve()),
            "sha256": sha256(yaml_path),
        },
        "map_image": {
            "path": str(image_path.resolve()),
            "sha256": sha256(image_path),
        },
    }
    (case_directory / "params.yaml").write_text(
        yaml.safe_dump({
            "parameters": {
                "map_yaml": str(yaml_path.resolve()),
                "map_image": str(image_path.resolve()),
                "vehicle_contract_path": str(vehicle_binding.path),
                "vehicle_contract_sha256": vehicle_binding.sha256,
            },
            "evidence_config": {
                "method": "zero_command",
                "required_topics": REQUIRED_TOPICS,
                "runtime_configs": runtime_records,
                "track_assets": track_assets,
                "vehicle_contract": {
                    "path": str(vehicle_binding.path),
                    "sha256": vehicle_binding.sha256,
                    "contract": vehicle_contract.to_dict(),
                },
            },
        }, sort_keys=False),
        encoding="utf-8",
    )

    graph, identity = graph_snapshot()
    write_events(case_directory, graph, include_cleanup=include_cleanup)
    if include_terminal:
        _append_case_finished(case_directory / "events.jsonl")
    gates = GateSet.from_mapping(
        {"minimum_clearance_m": {"minimum": 0.43, "required": True}},
        method="zero_command",
        required_topics=REQUIRED_TOPICS,
    )
    request = FinalizationRequest(
        case_directory=case_directory.resolve(),
        method="zero_command",
        required_topics=REQUIRED_TOPICS,
        gates=gates,
        vehicle_contract=vehicle_contract,
        vehicle_contract_binding=vehicle_binding,
        map_yaml_binding=binding(yaml_path),
        map_image_binding=binding(image_path),
        runtime_bindings=tuple(binding(path) for path in runtime_paths),
        prepared_input_bindings=tuple(
            binding(case_directory / name)
            for name in ("manifest.yaml", "params.yaml")
        ),
        relay_enabled=False,
        graph_identity_contract=identity,
        cleanup=CleanupProof(
            recorder_pgid=104,
            expected_pgids=(101, 102, 103, 104),
            absent_pgids=(101, 102, 103, 104),
            recorder_sigint_sent=True,
            cleanup_complete=True,
            cleanup_evidence_failures=(),
        ),
        outcome=RunOutcome(status="completed", reason="duration_reached"),
    )
    return request


def make_future_request(tmp_path, records=None):
    from vda_rhp_benchmark.runtime_config import (
        load_gate_set,
        load_method_topic_profile,
    )

    request = make_request(tmp_path)
    method = "vda_rhp_full"
    bag_binding = next(
        item for item in request.runtime_bindings
        if item.path.name == "bag_topics.yaml"
    )
    gate_binding = next(
        item for item in request.runtime_bindings
        if item.path.name == "gates.yaml"
    )
    required_topics = dict(load_method_topic_profile(
        method,
        config_path=bag_binding.path,
        expected_sha256=bag_binding.sha256,
    ))
    gates = load_gate_set(
        method,
        required_topics,
        config_path=gate_binding.path,
        expected_sha256=gate_binding.sha256,
    )
    recording = request.case_directory / "bag" / "recording"
    for path in recording.iterdir():
        path.unlink()
    recording.rmdir()
    write_bag(
        request.case_directory,
        records=future_messages(method) if records is None else records,
        required_topics=required_topics,
    )
    manifest_path = request.case_directory / "manifest.yaml"
    manifest_document = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest_document["method"] = method
    manifest_document["topics"] = list(required_topics)
    manifest_document["processes"] = [
        {
            "name": "controller",
            "role": "controller",
            "argv": [
                "ros2",
                "run",
                "vda_rhp_planner",
                "vda_rhp_controller",
                "--ros-args",
                "-p",
                "mode:=fixed",
            ],
        }
    ]
    manifest_path.write_text(
        yaml.safe_dump(manifest_document, sort_keys=False), encoding="utf-8"
    )
    params_path = request.case_directory / "params.yaml"
    params_document = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    params_document["evidence_config"]["method"] = method
    params_document["evidence_config"]["required_topics"] = required_topics
    params_path.write_text(
        yaml.safe_dump(params_document, sort_keys=False), encoding="utf-8"
    )
    return FinalizationRequest(
        **{
            **request.__dict__,
            "method": method,
            "required_topics": required_topics,
            "gates": gates,
            "prepared_input_bindings": tuple(
                binding(request.case_directory / name)
                for name in ("manifest.yaml", "params.yaml")
            ),
        }
    )


def with_manifest_controller_mode(request, mode):
    manifest_path = request.case_directory / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    controller = next(
        process
        for process in manifest["processes"]
        if process["role"] == "controller"
    )
    controller["argv"] = [
        "mode:={}".format(mode) if item.startswith("mode:=") else item
        for item in controller["argv"]
    ]
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    return FinalizationRequest(
        **{
            **request.__dict__,
            "prepared_input_bindings": tuple(
                binding(request.case_directory / name)
                for name in ("manifest.yaml", "params.yaml")
            ),
        }
    )


def test_real_cdr_bag_at_native_unequal_rates_finalizes_typed_evidence(tmp_path):
    request = make_request(tmp_path)

    result = finalize_case_evidence(request)

    assert result.verdict.passed
    assert result.evidence.bag.valid
    assert len(result.native_samples.status) == 3
    assert len(result.native_samples.commands) == 4
    assert len(result.native_samples.scans) == 3
    assert len(result.native_samples.odometry) == 3
    assert len(result.native_samples.ground_truth) == 3
    assert result.evidence.metrics.minimum_clearance_m > 0.43
    assert set(result.artifact_paths) == {
        "graph_json",
        "vehicle_contract_json",
        "metrics_json",
        "metrics_csv",
        "verdict_markdown",
    }
    assert all(path.is_file() for path in result.artifact_paths.values())
    vehicle = json.loads(
        result.artifact_paths["vehicle_contract_json"].read_text(encoding="utf-8")
    )
    assert vehicle["schema_version"] == 2
    assert vehicle["binding"] == {
        "path": str(request.vehicle_contract_binding.path),
        "sha256": request.vehicle_contract_binding.sha256,
    }
    assert vehicle["contract"] == request.vehicle_contract.to_dict()
    assert vehicle["runtime_surfaces"]["planner_geometry"]["status"] == (
        "not_applicable"
    )
    assert vehicle["runtime_surfaces"]["base_to_laser_x_m"] == 0.12
    metrics_document = json.loads(
        result.artifact_paths["metrics_json"].read_text(encoding="utf-8")
    )
    assert metrics_document["evidence"]["native_sample_counts"] == {
        "status": 3,
        "commands": 4,
        "scans": 3,
        "odometry": 3,
        "ground_truth": 3,
        "committed_trajectories": 0,
        "planner_debug": 0,
        "planner_profiling": 0,
    }
    assert set(metrics_document["evidence"]["input_bindings"]["runtime"]) == {
        "bag_topics.yaml",
        "gates.yaml",
        "rosbag_qos.yaml",
    }
    assert metrics_document["evidence"]["input_bindings"][
        "vehicle_contract"
    ] == vehicle["binding"]
    assert metrics_document["evidence"]["vehicle_contract"] == vehicle
    assert set(metrics_document["evidence"]["case_input_bindings"]) == {
        "events.jsonl",
        "manifest.yaml",
        "params.yaml",
        "processes.json",
    }
    assert metrics_document["evidence"]["cleanup_proof"][
        "recorder_pgid"
    ] == 104
    assert metrics_document["evidence"]["selected_graph"]["event_index"] == 1
    assert metrics_document["evidence"]["coverage_contract"][
        "manifest_duration_s"
    ] == 2.0
    assert metrics_document["evidence"]["coverage_contract"][
        "native_source_receipt_max_skew_s"
    ] == 1.0


def test_native_first_lap_time_is_extracted_and_exported(tmp_path):
    records = messages_by_topic()
    statuses = [
        message
        for topic, _, message in records
        if topic == "/f1tenth_gym/experiment_status"
    ]
    for status, lap_count, last_lap_time_s in zip(
        statuses,
        (0, 0, 1),
        (0.0, 0.0, 1.75),
    ):
        status.lap_count = lap_count
        status.last_lap_time_s = last_lap_time_s

    result = finalize_case_evidence(make_request(tmp_path, records=records))

    assert result.native_samples.status[-1].last_lap_time_s == pytest.approx(
        1.75
    )
    assert result.evidence.metrics.first_lap_time_s == pytest.approx(1.75)
    metrics_document = json.loads(
        result.artifact_paths["metrics_json"].read_text(encoding="utf-8")
    )
    assert metrics_document["first_lap_time_s"] == pytest.approx(1.75)
    with result.artifact_paths["metrics_csv"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]["first_lap_time_s"]) == pytest.approx(1.75)


def test_native_lap_time_sequence_fails_closed_when_not_latched(tmp_path):
    records = messages_by_topic()
    statuses = [
        message
        for topic, _, message in records
        if topic == "/f1tenth_gym/experiment_status"
    ]
    for status, lap_count, last_lap_time_s in zip(
        statuses,
        (0, 1, 1),
        (0.0, 0.75, 0.80),
    ):
        status.lap_count = lap_count
        status.last_lap_time_s = last_lap_time_s

    with pytest.raises(EvidenceFinalizationError, match="last_lap_time_s.*latched"):
        finalize_case_evidence(make_request(tmp_path, records=records))


def test_full_method_real_cdr_profiles_stamps_and_all_exact_topics(tmp_path):
    request = make_future_request(tmp_path)

    result = finalize_case_evidence(request)

    assert result.verdict.passed
    assert len(result.native_samples.planner_debug) == 3
    assert len(result.native_samples.planner_profiling) == 3
    assert len(result.native_samples.committed_trajectories) == 3
    assert all(
        sample.point_count == 3
        and sample.arc_length_m == pytest.approx(0.50)
        for sample in result.native_samples.committed_trajectories
    )
    assert result.native_samples.planner_profiling[0].scan_age_s == pytest.approx(
        0.01
    )
    metrics = result.evidence.metrics
    assert metrics.candidate_feasible_rate == 1.0
    assert metrics.commit_handoff_discontinuity_p95_m == pytest.approx(0.05)
    assert metrics.tracking_error_valid_rate == 1.0
    assert metrics.mpc_success_rate == 1.0
    assert metrics.mpc_solve_p95_s == pytest.approx(0.005)
    assert metrics.mpc_solve_p99_s == pytest.approx(0.005)
    assert metrics.mpc_internal_deadline_miss_rate == 0.0
    assert metrics.deadline_miss_rate == 0.0
    assert metrics.adaptive_enabled_rate == 0.0
    metrics_document = json.loads(
        result.artifact_paths["metrics_json"].read_text(encoding="utf-8")
    )
    assert metrics_document["evidence"]["topic_sample_counts"] == {
        "/scan": 3,
        "/odom": 3,
        "/drive_vda_shadow": 4,
        "/f1tenth_gym/experiment_status": 3,
        "/vda_benchmark/ground_truth/odom": 3,
        "/vda_rhp/planner_debug": 3,
        "/vda_rhp/planner_profiling": 3,
        "/vda_rhp/committed_trajectory": 3,
        "/vda_rhp/temporal_corridor": 3,
    }
    planner_contract = metrics_document["evidence"][
        "planner_evidence_contract"
    ]
    assert metrics_document["evidence"]["controller_mode"] == "fixed"
    assert planner_contract["tracker_backend_identities"] == [
        result.native_samples.planner_debug[0].tracker_backend_identity
    ]
    assert planner_contract["mpc_attempted_frame_count"] == 3
    assert planner_contract["mpc_success_frame_count"] == 3
    assert planner_contract["valid_commit_frame_count"] == 3
    assert planner_contract["committed_trajectory_count"] == 3
    assert planner_contract["minimum_committed_path_arc_length_m"] == 0.35
    assert metrics_document["evidence"]["coverage_contract"][
        "sparse_event_evidence_topics"
    ] == ["/vda_rhp/committed_trajectory"]


@pytest.mark.parametrize(
    "mutation,match",
    (
        ("empty", "3..4096 poses"),
        ("path_frame", "frame_id"),
        ("pose_frame", "frame_id"),
        ("pose_stamp", "pose stamp"),
        ("nonfinite", "finite"),
        ("quaternion", "unit planar pose"),
        ("duplicate", "adjacent spacing"),
        ("short_arc", "arc length"),
        ("long_segment", "adjacent spacing"),
        ("decision_stamp", "valid commit decision scan stamp"),
    ),
)
def test_committed_path_geometry_and_stamp_contract_fails_closed(
    tmp_path, mutation, match
):
    records = future_messages("vda_rhp_full")
    path = next(
        message
        for topic, _, message in records
        if topic == "/vda_rhp/committed_trajectory"
    )
    if mutation == "empty":
        path.poses = []
    elif mutation == "path_frame":
        path.header.frame_id = "map"
    elif mutation == "pose_frame":
        path.poses[1].header.frame_id = "odom"
    elif mutation == "pose_stamp":
        path.poses[1].header.stamp.nanosec += 1
    elif mutation == "nonfinite":
        path.poses[1].pose.position.y = float("nan")
    elif mutation == "quaternion":
        path.poses[1].pose.orientation.w = 0.5
    elif mutation == "duplicate":
        path.poses[1].pose.position.x = path.poses[0].pose.position.x
    elif mutation == "short_arc":
        for pose, x_m in zip(path.poses, (0.0, 0.1, 0.2)):
            pose.pose.position.x = x_m
    elif mutation == "long_segment":
        for pose, x_m in zip(path.poses, (0.0, 3.0, 6.0)):
            pose.pose.position.x = x_m
    else:
        changed_stamp_ns = (
            path.header.stamp.sec * 1_000_000_000
            + path.header.stamp.nanosec
            + 1_000_000
        )
        stamp(path.header, changed_stamp_ns)
        for pose in path.poses:
            stamp(pose.header, changed_stamp_ns)

    with pytest.raises(EvidenceFinalizationError, match=match):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_missing_committed_path_cannot_be_replaced_by_debug_boolean(tmp_path):
    records = [
        record
        for record in future_messages("vda_rhp_full")
        if not (
            record[0] == "/vda_rhp/committed_trajectory"
            and record[1] == 2_800_000_000
        )
    ]

    with pytest.raises(
        EvidenceFinalizationError,
        match="count disagrees with valid commit decisions",
    ):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_committed_path_is_sparse_event_evidence_not_a_heartbeat(tmp_path):
    records = future_messages("vda_rhp_full")
    for topic, timestamp_ns, message in records:
        if topic == "/vda_rhp/planner_debug" and timestamp_ns == 2_200_000_000:
            message.committed_valid = False
            message.commit_reused = False
            message.trajectory_switched = False
    records = [
        record
        for record in records
        if not (
            record[0] == "/vda_rhp/committed_trajectory"
            and record[1] == 2_200_000_000
        )
    ]

    result = finalize_case_evidence(
        make_future_request(tmp_path, records=records)
    )

    # Finalization succeeds; the independent functional coverage gate is
    # expected to fail for this deliberately tiny 2/3-valid fixture.
    assert result.verdict.failed_gates == ("committed_coverage",)
    assert len(result.native_samples.committed_trajectories) == 2
    assert sum(
        sample.committed_valid for sample in result.native_samples.planner_debug
    ) == 2


def test_committed_safe_prefix_may_be_shorter_than_vehicle_length(tmp_path):
    records = future_messages("vda_rhp_full")
    for topic, _, message in records:
        if topic != "/vda_rhp/committed_trajectory":
            continue
        for pose, x_m in zip(message.poses, (0.0, 0.18, 0.36)):
            pose.pose.position.x = x_m

    result = finalize_case_evidence(
        make_future_request(tmp_path, records=records)
    )

    assert result.verdict.passed
    assert all(
        sample.arc_length_m == pytest.approx(0.36)
        for sample in result.native_samples.committed_trajectories
    )


def test_committed_paths_reject_repeated_admitted_scan_stamp(tmp_path):
    records = future_messages("vda_rhp_full")
    paths = [
        message
        for topic, _, message in records
        if topic == "/vda_rhp/committed_trajectory"
    ]
    repeated_stamp_ns = (
        paths[0].header.stamp.sec * 1_000_000_000
        + paths[0].header.stamp.nanosec
    )
    stamp(paths[1].header, repeated_stamp_ns)
    for pose in paths[1].poses:
        stamp(pose.header, repeated_stamp_ns)
    bounded_final_stamp_ns = repeated_stamp_ns + 900_000_000
    stamp(paths[2].header, bounded_final_stamp_ns)
    for pose in paths[2].poses:
        stamp(pose.header, bounded_final_stamp_ns)

    with pytest.raises(EvidenceFinalizationError, match="strictly increasing"):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


@pytest.mark.parametrize(
    "manifest_mode,evidence_adaptive",
    (("adaptive", False), ("fixed", True)),
)
def test_manifest_controller_mode_must_match_real_debug_decisions(
    tmp_path, manifest_mode, evidence_adaptive
):
    records = future_messages("vda_rhp_full")
    for topic, _, message in records:
        if topic == "/vda_rhp/planner_debug":
            message.adaptive_enabled = evidence_adaptive
    request = make_future_request(tmp_path, records=records)
    request = with_manifest_controller_mode(request, manifest_mode)

    with pytest.raises(EvidenceFinalizationError, match="adaptive_enabled"):
        finalize_case_evidence(request)


def test_adaptive_manifest_accepts_adaptive_real_decisions(tmp_path):
    records = future_messages("vda_rhp_full")
    for topic, _, message in records:
        if topic == "/vda_rhp/planner_debug":
            message.adaptive_enabled = True
            message.adaptive_evaluated = True
            message.adaptive_consistency_valid = True
            message.adaptive_consistency = 0.9
            message.adaptive_triggered = message.trajectory_switched
            message.adaptive_consecutive = 3
            message.adaptive_hold_elapsed_s = 0.5
            message.adaptive_hold_satisfied = True
    request = with_manifest_controller_mode(
        make_future_request(tmp_path, records=records), "adaptive"
    )

    result = finalize_case_evidence(request)

    assert result.verdict.passed
    metrics_document = json.loads(
        result.artifact_paths["metrics_json"].read_text(encoding="utf-8")
    )
    assert metrics_document["evidence"]["controller_mode"] == "adaptive"


def test_adaptive_mode_binding_ignores_only_explicit_startup_no_result_frame(
    tmp_path,
):
    records = future_messages("vda_rhp_full")
    debug_messages = [
        message
        for topic, _, message in records
        if topic == "/vda_rhp/planner_debug"
    ]
    for message in debug_messages[:2]:
        message.adaptive_enabled = True
    startup = debug_messages[2]
    startup.candidate_total = 0
    startup.candidate_feasible = 0
    startup.committed_valid = False
    startup.commit_reused = False
    startup.trajectory_switched = False
    startup.mpc_attempted = False
    startup.mpc_success = False
    startup.mpc_workspace_reused = False
    startup.tracking_error_valid = False
    startup.minimum_clearance_valid = False
    startup.minimum_clearance_m = 0.0
    profiling_messages = [
        message
        for topic, _, message in records
        if topic == "/vda_rhp/planner_profiling"
    ]
    profiling_messages[2].mpc_solve_ms = 0.0
    records = [
        record
        for record in records
        if not (
            record[0] == "/vda_rhp/committed_trajectory"
            and record[1] == 2_800_000_000
        )
    ]
    request = with_manifest_controller_mode(
        make_future_request(tmp_path, records=records), "adaptive"
    )

    result = finalize_case_evidence(request)

    assert not result.verdict.passed
    assert result.native_samples.planner_debug[-1].adaptive_enabled is False


def test_full_method_reported_age_must_match_real_cdr_stamps(tmp_path):
    records = future_messages("vda_rhp_full")
    profiling = next(
        message for topic, _, message in records
        if topic == "/vda_rhp/planner_profiling"
    )
    profiling.scan_age_ms = 25.0
    request = make_future_request(tmp_path, records=records)

    with pytest.raises(EvidenceFinalizationError, match="scan age disagrees"):
        finalize_case_evidence(request)


def test_planner_debug_and_profiling_counts_must_match_before_mpc_pairing(
    tmp_path,
):
    records = [
        record
        for record in future_messages("vda_rhp_full")
        if not (
            record[0] == "/vda_rhp/planner_profiling"
            and record[1] == 2_800_000_000
        )
    ]

    with pytest.raises(EvidenceFinalizationError, match="frame counts disagree"):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_exact_terminal_partial_planner_frame_is_excluded_and_audited(
    tmp_path,
):
    records = append_terminal_partial_planner_frame(
        future_messages("vda_rhp_full")
    )

    result = finalize_case_evidence(
        make_future_request(tmp_path, records=records)
    )

    assert result.verdict.passed
    assert len(result.native_samples.planner_debug) == 3
    assert len(result.native_samples.planner_profiling) == 3
    assert len(result.native_samples.committed_trajectories) == 3
    # The actual command remains native actuator evidence; only the unpaired
    # planner transaction records are excluded from paired planner metrics.
    assert len(result.native_samples.commands) == 5
    audit = result.native_samples.terminal_partial_planner_frame
    assert audit.raw_debug_frame_count == 4
    assert audit.raw_profiling_frame_count == 3
    assert audit.raw_committed_trajectory_count == 4
    assert audit.excluded_debug_frame_count == 1
    assert audit.excluded_committed_trajectory_count == 1
    assert audit.terminal_debug_after_status_s == pytest.approx(0.01)

    metrics_document = json.loads(
        result.artifact_paths["metrics_json"].read_text(encoding="utf-8")
    )
    evidence = metrics_document["evidence"]
    assert evidence["topic_sample_counts"]["/vda_rhp/planner_debug"] == 4
    assert evidence["topic_sample_counts"][
        "/vda_rhp/planner_profiling"
    ] == 3
    assert evidence["native_sample_counts"]["planner_debug"] == 3
    assert evidence["native_sample_counts"]["planner_profiling"] == 3
    assert evidence["terminal_partial_planner_frame"] == {
        "excluded_committed_trajectory_count": 1,
        "excluded_debug_frame_count": 1,
        "last_complete_profiling_timestamp_ns": 2_800_000_000,
        "last_status_timestamp_ns": 3_000_000_000,
        "raw_committed_trajectory_count": 4,
        "raw_debug_frame_count": 4,
        "raw_profiling_frame_count": 3,
        "terminal_committed_trajectory_after_status_s": pytest.approx(
            0.005
        ),
        "terminal_committed_trajectory_timestamp_ns": 3_005_000_000,
        "terminal_debug_after_status_s": pytest.approx(0.01),
        "terminal_debug_timestamp_ns": 3_010_000_000,
    }


def test_exact_terminal_path_only_frame_is_excluded_and_audited(tmp_path):
    records = append_terminal_path_only_frame(
        future_messages("vda_rhp_full")
    )

    result = finalize_case_evidence(
        make_future_request(tmp_path, records=records)
    )

    assert result.verdict.passed
    assert len(result.native_samples.planner_debug) == 3
    assert len(result.native_samples.planner_profiling) == 3
    assert len(result.native_samples.committed_trajectories) == 3
    audit = result.native_samples.terminal_partial_planner_frame
    assert audit.raw_debug_frame_count == 3
    assert audit.raw_profiling_frame_count == 3
    assert audit.raw_committed_trajectory_count == 4
    assert audit.excluded_debug_frame_count == 0
    assert audit.excluded_committed_trajectory_count == 1
    assert audit.terminal_debug_timestamp_ns is None
    assert audit.terminal_debug_after_status_s is None
    assert audit.terminal_committed_trajectory_timestamp_ns == 3_005_000_000
    assert audit.terminal_committed_trajectory_after_status_s == pytest.approx(
        0.005
    )


def test_terminal_path_only_frame_outside_shutdown_bound_fails_closed(
    tmp_path,
):
    records = append_terminal_path_only_frame(
        future_messages("vda_rhp_full"),
        timestamp_ns=3_300_000_000,
    )

    with pytest.raises(
        EvidenceFinalizationError,
        match="count disagrees with valid commit decisions",
    ):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_terminal_partial_planner_frame_outside_shutdown_bound_fails_closed(
    tmp_path,
):
    records = append_terminal_partial_planner_frame(
        future_messages("vda_rhp_full"),
        timestamp_ns=3_300_000_000,
    )

    with pytest.raises(EvidenceFinalizationError, match="frame counts disagree"):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_terminal_valid_debug_without_terminal_path_fails_closed(tmp_path):
    records = append_terminal_partial_planner_frame(
        future_messages("vda_rhp_full")
    )
    records = [
        record
        for record in records
        if not (
            record[0] == "/vda_rhp/committed_trajectory"
            and record[1] == 3_005_000_000
        )
    ]

    with pytest.raises(
        EvidenceFinalizationError,
        match="terminal partial planner frame path evidence disagrees",
    ):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_planner_debug_and_profiling_source_stamps_must_align(tmp_path):
    records = future_messages("vda_rhp_full")
    debug = next(
        message
        for topic, timestamp_ns, message in records
        if topic == "/vda_rhp/planner_debug"
        and timestamp_ns == 2_200_000_000
    )
    stamp(debug.header, 2_250_000_000)

    with pytest.raises(EvidenceFinalizationError, match="source stamps disagree"):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_planner_profiling_frame_sequence_must_strictly_increase(tmp_path):
    records = future_messages("vda_rhp_full")
    profiling = [
        message
        for topic, _, message in records
        if topic == "/vda_rhp/planner_profiling"
    ]
    profiling[1].frame_sequence = profiling[0].frame_sequence

    with pytest.raises(EvidenceFinalizationError, match="strictly increasing"):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_startup_invalid_odom_stamp_is_explicit_and_excluded_from_age_slope(
    tmp_path,
):
    records = future_messages("vda_rhp_full")
    profiling = next(
        message for topic, _, message in records
        if topic == "/vda_rhp/planner_profiling"
    )
    profiling.odom_stamp_valid = False
    profiling.odom_stamp.sec = 0
    profiling.odom_stamp.nanosec = 0
    profiling.odom_age_ms = 0.0

    result = finalize_case_evidence(make_future_request(tmp_path, records=records))

    assert result.verdict.passed
    assert result.native_samples.planner_profiling[0].odom_age_s is None
    assert result.evidence.metrics.odom_age_p95_s == pytest.approx(0.01)
    assert result.evidence.metrics.odom_age_slope_s_per_s == pytest.approx(0.0)


@pytest.mark.parametrize("corruption", ("stamp", "age"))
def test_invalid_sensor_stamp_cannot_carry_fabricated_age(tmp_path, corruption):
    records = future_messages("vda_rhp_full")
    profiling = next(
        message for topic, _, message in records
        if topic == "/vda_rhp/planner_profiling"
    )
    profiling.odom_stamp_valid = False
    profiling.odom_stamp.sec = 0
    profiling.odom_stamp.nanosec = 1 if corruption == "stamp" else 0
    profiling.odom_age_ms = 1.0 if corruption == "age" else 0.0

    with pytest.raises(EvidenceFinalizationError, match="zero stamp and zero age"):
        finalize_case_evidence(make_future_request(tmp_path, records=records))


def test_planner_clearance_validity_preserves_valid_zero_and_rejects_fake_invalid(
    tmp_path,
):
    records = future_messages("vda_rhp_full")
    debug = next(
        message for topic, _, message in records
        if topic == "/vda_rhp/planner_debug"
    )
    debug.minimum_clearance_valid = True
    debug.minimum_clearance_m = 0.0

    result = finalize_case_evidence(make_future_request(tmp_path, records=records))

    assert result.native_samples.planner_debug[0].reported_clearance_valid
    assert result.native_samples.planner_debug[0].reported_clearance_m == 0.0
    assert result.evidence.metrics.planner_clearance_discrepancy_max_m > 0.0

    records = future_messages("vda_rhp_full")
    debug = next(
        message for topic, _, message in records
        if topic == "/vda_rhp/planner_debug"
    )
    debug.minimum_clearance_valid = False
    debug.minimum_clearance_m = 1.0
    invalid_root = tmp_path / "invalid_clearance"
    invalid_root.mkdir()
    with pytest.raises(EvidenceFinalizationError, match="clearance validity"):
        finalize_case_evidence(
            make_future_request(invalid_root, records=records)
        )


def test_cleanup_proof_is_required_before_any_bag_read(tmp_path):
    request = make_request(tmp_path, include_cleanup=False)
    request = FinalizationRequest(
        **{
            **request.__dict__,
            "cleanup": CleanupProof(
                recorder_pgid=104,
                expected_pgids=(101, 102, 103, 104),
                absent_pgids=(101, 102, 103),
                recorder_sigint_sent=False,
                cleanup_complete=False,
                cleanup_evidence_failures=(("killpg", "OSError"),),
            ),
        }
    )
    for path in (request.case_directory / "bag").rglob("*.db3"):
        path.unlink()

    with pytest.raises(EvidenceFinalizationError, match="cleanup proof"):
        finalize_case_evidence(request)


@pytest.mark.parametrize(
    "sidecar",
    (
        "recording_0.db3-wal",
        "recording_0.db3-shm",
        "recording_0.db3-journal",
        ".recording.tmp",
    ),
)
def test_unclosed_or_temporary_sqlite_evidence_is_rejected(tmp_path, sidecar):
    request = make_request(tmp_path)
    (request.case_directory / "bag" / "recording" / sidecar).write_bytes(b"open")

    with pytest.raises(EvidenceFinalizationError, match="closed|sidecar|temporary"):
        finalize_case_evidence(request)


def test_recording_directory_symlink_is_rejected(tmp_path):
    request = make_request(tmp_path)
    recording = request.case_directory / "bag" / "recording"
    real_recording = request.case_directory / "real-recording"
    recording.rename(real_recording)
    recording.symlink_to(real_recording, target_is_directory=True)

    with pytest.raises(EvidenceFinalizationError, match="symlink|regular"):
        finalize_case_evidence(request)


def test_bound_file_mutation_is_rejected(tmp_path):
    request = make_request(tmp_path)
    request.runtime_bindings[0].path.write_text("mutated: true\n", encoding="utf-8")

    with pytest.raises(EvidenceFinalizationError, match="SHA256|binding"):
        finalize_case_evidence(request)


@pytest.mark.parametrize("name", ("manifest.yaml", "params.yaml"))
def test_prepare_bound_case_input_mutation_is_rejected(tmp_path, name):
    request = make_request(tmp_path)
    with (request.case_directory / name).open("a", encoding="utf-8") as stream:
        stream.write("mutated_after_prepare: true\n")

    with pytest.raises(EvidenceFinalizationError, match="SHA256|binding"):
        finalize_case_evidence(request)


@pytest.mark.parametrize("filename", ("manifest.yaml", "params.yaml"))
def test_self_rebound_prepared_inputs_are_semantically_rejected(
    tmp_path, filename
):
    request = make_request(tmp_path)
    target = request.case_directory / filename
    document = yaml.safe_load(target.read_text(encoding="utf-8"))
    if filename == "manifest.yaml":
        document["vehicle_contract_sha256"] = "0" * 64
    else:
        document["evidence_config"]["method"] = "forged_method"
    target.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    rebound = FinalizationRequest(
        **{
            **request.__dict__,
            "prepared_input_bindings": tuple(
                binding(request.case_directory / name)
                for name in ("manifest.yaml", "params.yaml")
            ),
        }
    )

    with pytest.raises(EvidenceFinalizationError, match="prepared"):
        finalize_case_evidence(rebound)


@pytest.mark.parametrize(
    "filename,match",
    (
        ("bag_topics.yaml", "bag_topics.yaml disagrees"),
        ("gates.yaml", "gates.yaml disagrees"),
        ("rosbag_qos.yaml", "scan QoS contract"),
    ),
)
def test_self_authorized_runtime_config_binding_is_semantically_rejected(
    tmp_path, filename, match
):
    request = make_request(tmp_path)
    target = next(
        item for item in request.runtime_bindings if item.path.name == filename
    )
    document = yaml.safe_load(target.path.read_text(encoding="utf-8"))
    if filename == "bag_topics.yaml":
        document["methods"]["zero_command"]["/scan"] = "std_msgs/msg/String"
    elif filename == "gates.yaml":
        document["foundation"]["metrics"]["minimum_clearance_m"][
            "minimum"
        ] = 0.99
    else:
        document["/scan"]["depth"] = 1
    target.path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    values = dict(request.__dict__)
    values["runtime_bindings"] = tuple(
        binding(target.path) if item.path == target.path else item
        for item in request.runtime_bindings
    )
    forged = FinalizationRequest(**values)

    with pytest.raises(EvidenceFinalizationError, match=match):
        finalize_case_evidence(forged)


def test_cleanup_marker_and_recorder_sigint_are_cross_checked(tmp_path):
    request = make_request(tmp_path)
    events_path = request.case_directory / "events.jsonl"
    text = events_path.read_text(encoding="utf-8")
    text = text.replace('"recorder_pgid": 104', '"recorder_pgid": 999')
    events_path.write_text(text, encoding="utf-8")

    with pytest.raises(EvidenceFinalizationError, match="cleanup_started"):
        finalize_case_evidence(request)


def test_cleanup_process_names_are_bound_to_the_process_registry(tmp_path):
    request = make_request(tmp_path)
    path = request.case_directory / "processes.json"
    processes = json.loads(path.read_text())
    processes[-1]["name"] = "renamed_recorder"
    path.write_text(json.dumps(processes) + "\n", encoding="utf-8")

    with pytest.raises(EvidenceFinalizationError, match="process registry"):
        finalize_case_evidence(request)


@pytest.mark.parametrize(
    "mutation,match",
    (
        ("truncate", "truncated"),
        ("duplicate_cleanup", "exactly one cleanup_started"),
        ("wrong_sigint_pgid", "recorder SIGINT|signal event"),
        ("signal_before_cleanup", "signal precedes|monotonically"),
        ("duplicate_json_key", "duplicate JSON"),
    ),
)
def test_malformed_or_contradictory_event_stream_is_rejected(
    tmp_path, mutation, match
):
    request = make_request(tmp_path)
    events_path = request.case_directory / "events.jsonl"
    lines = events_path.read_text(encoding="utf-8").splitlines()
    if mutation == "truncate":
        events_path.write_text("\n".join(lines), encoding="utf-8")
    elif mutation == "duplicate_cleanup":
        cleanup_index = next(
            index for index, line in enumerate(lines)
            if json.loads(line)["event"] == "cleanup_started"
        )
        lines.insert(cleanup_index + 1, lines[cleanup_index])
        events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif mutation == "wrong_sigint_pgid":
        signal_index = next(
            index for index, line in enumerate(lines)
            if json.loads(line)["event"] == "sigint_sent"
        )
        lines[signal_index] = lines[signal_index].replace(
            '"pgid": 104', '"pgid": 999'
        )
        events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif mutation == "signal_before_cleanup":
        cleanup_index = next(
            index for index, line in enumerate(lines)
            if json.loads(line)["event"] == "cleanup_started"
        )
        signal_index = next(
            index for index, line in enumerate(lines)
            if json.loads(line)["event"] == "sigint_sent"
        )
        lines[cleanup_index], lines[signal_index] = (
            lines[signal_index], lines[cleanup_index]
        )
        events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        lines[0] = '{"event":"case_prepared","event":"forged","time_s":1.0}'
        events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(EvidenceFinalizationError, match=match):
        finalize_case_evidence(request)


def test_last_precleanup_graph_is_revalidated_against_external_identity(tmp_path):
    request = make_request(tmp_path)
    trusted = dict(request.graph_identity_contract.trusted_non_control_roles)
    roles = {"/rogue_controller": "controller", **trusted}
    infos = {
        "/rogue_controller": {
            "subscriptions": ("/scan", "/odom", "/parameter_events"),
            "publishers": ("/drive_vda_shadow",),
        },
        **{
            node_name: {"subscriptions": (), "publishers": ()}
            for node_name in trusted
        },
    }
    rogue = validate_controller_graph(
        roles,
        infos,
        required_role_counts={"controller": 1, "relay": 0},
        expected_control_roles={"/rogue_controller": "controller"},
        trusted_non_control_roles=trusted,
    )
    assert rogue.accepted
    events_path = request.case_directory / "events.jsonl"
    events = [
        json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    forged = dict(events[1])
    forged["time_s"] = 2.95
    forged["graph_verdict"] = rogue.to_dict()
    cleanup_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "cleanup_started"
    )
    events.insert(cleanup_index, forged)
    events_path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceFinalizationError, match="external identity"):
        finalize_case_evidence(request)


def test_graph_snapshot_after_cleanup_cannot_authorize_finalization(tmp_path):
    request = make_request(tmp_path)
    events_path = request.case_directory / "events.jsonl"
    events = [
        json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    graph = events.pop(1)
    graph["time_s"] = 3.05
    cleanup_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "cleanup_started"
    )
    events.insert(cleanup_index + 1, graph)
    events_path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceFinalizationError, match="strictly before"):
        finalize_case_evidence(request)


def test_cleanup_proof_rejects_duplicate_process_groups():
    with pytest.raises(ValueError, match="duplicate"):
        CleanupProof(
            recorder_pgid=7,
            expected_pgids=(7, 7),
            absent_pgids=(7,),
            recorder_sigint_sent=True,
            cleanup_complete=True,
            cleanup_evidence_failures=(),
        )


@pytest.mark.parametrize(
    "mutation,match",
    (
        ("controller_first", "first signal"),
        ("recorder_term", "SIGTERM/SIGKILL"),
        ("recorder_timeout", "timeout"),
        ("missing_absence", "cover cleanup proof PGIDs"),
        ("duplicate_absence", "cover cleanup proof PGIDs"),
    ),
)
def test_recorder_closure_and_absent_group_events_are_not_self_asserted(
    tmp_path, mutation, match
):
    request = make_request(tmp_path)
    path = request.case_directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    signal_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "sigint_sent"
    )
    complete_index = next(
        index for index, event in enumerate(events)
        if event["event"] == "cleanup_complete"
    )
    if mutation == "controller_first":
        events.insert(signal_index, {
            "event": "sigint_sent",
            "time_s": 3.05,
            "process": "controller",
            "pgid": 102,
        })
    elif mutation == "recorder_term":
        events.insert(signal_index + 1, {
            "event": "sigterm_sent",
            "time_s": 3.15,
            "process": "recorder",
            "pgid": 104,
        })
    elif mutation == "recorder_timeout":
        events.insert(signal_index + 1, {
            "event": "recorder_sigint_timeout",
            "time_s": 3.15,
            "process": "recorder",
            "pgid": 104,
        })
    elif mutation == "missing_absence":
        events = [
            event for event in events
            if not (
                event["event"] == "process_group_absent"
                and event["pgid"] == 103
            )
        ]
    else:
        absent = next(
            event for event in events
            if event["event"] == "process_group_absent"
        )
        duplicate = dict(absent)
        duplicate["time_s"] = 3.6
        events.insert(complete_index, duplicate)
    path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceFinalizationError, match=match):
        finalize_case_evidence(request)


@pytest.mark.parametrize(
    "topic",
    (
        "/scan",
        "/odom",
        "/drive_vda_shadow",
        "/vda_benchmark/ground_truth/odom",
    ),
)
def test_native_safety_topics_must_cover_the_run_without_large_gaps(
    tmp_path, topic
):
    records = messages_by_topic()
    first = next(record for record in records if record[0] == topic)
    records = [record for record in records if record[0] != topic]
    records.append(first)
    request = make_request(tmp_path, records=records)

    with pytest.raises(EvidenceFinalizationError, match="native topic coverage"):
        finalize_case_evidence(request)


@pytest.mark.parametrize(
    "topic",
    (
        "/scan",
        "/odom",
        "/drive_vda_shadow",
        "/f1tenth_gym/experiment_status",
        "/vda_benchmark/ground_truth/odom",
        "/vda_rhp/planner_debug",
        "/vda_rhp/planner_profiling",
        "/vda_rhp/committed_trajectory",
        "/vda_rhp/temporal_corridor",
    ),
)
def test_every_required_topic_must_cover_status_source_stamp_envelope(
    tmp_path, topic
):
    records = future_messages("vda_rhp_full")
    for record_topic, _, message in records:
        if record_topic == topic:
            stamp(message.header, 0)
    request = make_future_request(tmp_path, records=records)

    with pytest.raises(EvidenceFinalizationError, match="source stamp coverage"):
        finalize_case_evidence(request)


def test_required_topic_source_stamp_gaps_are_independent_of_receipt_gaps(
    tmp_path
):
    records = future_messages("vda_rhp_full")
    commands = [
        message for topic, _, message in records
        if topic == "/drive_vda_shadow"
    ]
    for message, source_timestamp_ns in zip(
        commands,
        (1_100_000_000, 1_200_000_000, 2_800_000_000, 2_900_000_000),
    ):
        stamp(message.header, source_timestamp_ns)
    request = make_future_request(tmp_path, records=records)

    with pytest.raises(EvidenceFinalizationError, match="source stamp coverage"):
        finalize_case_evidence(request)


def test_registered_headerless_diagnostics_use_receipt_coverage():
    from std_msgs.msg import Float32MultiArray
    from vda_rhp_msgs.msg import ExperimentStatus

    status_records = []
    for timestamp_ns in (1_000_000_000, 2_000_000_000, 3_000_000_000):
        message = ExperimentStatus()
        stamp(message.header, timestamp_ns)
        status_records.append((timestamp_ns, message))
    diagnostics = [
        (timestamp_ns, Float32MultiArray())
        for timestamp_ns in (
            1_100_000_000,
            2_000_000_000,
            2_900_000_000,
        )
    ]
    required_topics = (
        (
            "/f1tenth_gym/experiment_status",
            "vda_rhp_msgs/msg/ExperimentStatus",
        ),
        (
            "/battle_fast2/adaptive_speed_debug",
            "std_msgs/msg/Float32MultiArray",
        ),
        (
            "/mapless_rh/continuous_state",
            "std_msgs/msg/Float32MultiArray",
        ),
    )
    grouped = {
        "/f1tenth_gym/experiment_status": status_records,
        "/battle_fast2/adaptive_speed_debug": diagnostics,
        "/mapless_rh/continuous_state": diagnostics,
    }

    _validate_source_stamp_coverage(grouped, required_topics)


def test_source_stamp_coverage_allows_continuous_controller_preroll(tmp_path):
    from ackermann_msgs.msg import AckermannDriveStamped

    records = []
    for topic, timestamp_ns, message in messages_by_topic():
        shifted_timestamp_ns = timestamp_ns + 2_000_000_000
        stamp(message.header, shifted_timestamp_ns)
        records.append((topic, shifted_timestamp_ns, message))
    for timestamp_ns in (
        500_000_000,
        1_100_000_000,
        1_700_000_000,
        2_300_000_000,
        2_900_000_000,
    ):
        command = AckermannDriveStamped()
        stamp(command.header, timestamp_ns)
        records.append(("/drive_vda_shadow", timestamp_ns, command))

    result = finalize_case_evidence(make_request(tmp_path, records=records))

    assert result.verdict.passed


def test_source_stamps_must_align_with_their_receipt_timestamps(tmp_path):
    records = messages_by_topic()
    for _, timestamp_ns, message in records:
        stamp(message.header, timestamp_ns + 100_000_000_000)
    request = make_request(tmp_path, records=records)

    with pytest.raises(
        EvidenceFinalizationError,
        match="source.*receipt|receipt.*source",
    ):
        finalize_case_evidence(request)


def test_manifest_duration_must_be_covered_by_status_and_bag(tmp_path):
    request = make_request(tmp_path)
    manifest_path = request.case_directory / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["duration_s"] = 100.0
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    request = FinalizationRequest(**{
        **request.__dict__,
        "prepared_input_bindings": tuple(
            binding(request.case_directory / name)
            for name in ("manifest.yaml", "params.yaml")
        ),
    })

    with pytest.raises(EvidenceFinalizationError, match="duration"):
        finalize_case_evidence(request)


@pytest.mark.parametrize("mutation", ("missing", "stale", "unsafe"))
def test_graph_monitor_heartbeat_must_remain_safe_and_fresh_until_cleanup(
    tmp_path, mutation
):
    request = make_request(tmp_path)
    path = request.case_directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    heartbeat_indices = [
        index for index, event in enumerate(events)
        if event["event"] == "relay_guard_evidence"
    ]
    if mutation == "missing":
        events = [
            event for event in events
            if event["event"] != "relay_guard_evidence"
        ]
    elif mutation == "stale":
        first_heartbeat = heartbeat_indices[0]
        events = [
            event for index, event in enumerate(events)
            if event["event"] != "relay_guard_evidence"
            or index == first_heartbeat
        ]
    else:
        events[heartbeat_indices[-1]]["graph_safe"] = False
    events.sort(key=lambda event: event["time_s"])
    path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceFinalizationError, match="graph heartbeat"):
        finalize_case_evidence(request)


def test_graph_monitor_heartbeat_times_must_be_strictly_increasing(tmp_path):
    request = make_request(tmp_path)
    path = request.case_directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    heartbeat_times = iter((2.2, 2.2, 2.6))
    for event in events:
        if event["event"] == "relay_guard_evidence":
            event["time_s"] = next(heartbeat_times)
    path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceFinalizationError, match="graph heartbeat"):
        finalize_case_evidence(request)


def test_graph_monitor_rejects_large_backward_time_jumps(tmp_path):
    request = make_request(tmp_path)
    path = request.case_directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    heartbeat_times = iter((2.2, 1.0, 1.1))
    for event in events:
        if event["event"] == "relay_guard_evidence":
            event["time_s"] = next(heartbeat_times)
        elif event["event"] == "cleanup_started":
            event["time_s"] = 1.2
    path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceFinalizationError, match="graph heartbeat"):
        finalize_case_evidence(request)


def test_graph_monitor_allows_small_cross_process_boundary_inversion(tmp_path):
    request = make_request(tmp_path)
    path = request.case_directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for event in events:
        if event["event"] == "case_running":
            event["time_s"] = 2.21
        elif event["event"] == "cleanup_started":
            event["time_s"] = 2.89
    path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    result = finalize_case_evidence(request)

    assert result.verdict.passed


def test_native_rate_aggregation_keeps_dangerous_last_samples(tmp_path):
    records = messages_by_topic()
    last_status = [
        message for topic, _, message in records
        if topic == "/f1tenth_gym/experiment_status"
    ][-1]
    last_status.collision = True
    last_status.collision_count = 1
    last_command = [
        message for topic, _, message in records
        if topic == "/drive_vda_shadow"
    ][-1]
    last_command.drive.speed = float("nan")
    last_scan = [
        message for topic, _, message in records if topic == "/scan"
    ][-1]
    last_scan.ranges = [2.0, 0.30, 2.0]
    request = make_request(tmp_path, records=records)

    result = finalize_case_evidence(request)

    assert not result.verdict.passed
    assert result.evidence.metrics.collision_count == 1
    assert result.evidence.metrics.command_finite_violations == 1
    assert result.evidence.metrics.minimum_clearance_m < 0.43
    assert {"collision_count", "command_finite", "minimum_clearance_m"}.issubset(
        result.verdict.failed_gates
    )


def test_collision_boolean_cannot_contradict_zero_count(tmp_path):
    records = messages_by_topic()
    last_status = [
        message for topic, _, message in records
        if topic == "/f1tenth_gym/experiment_status"
    ][-1]
    last_status.collision = True
    request = make_request(tmp_path, records=records)

    with pytest.raises(EvidenceFinalizationError, match="collision=true"):
        finalize_case_evidence(request)


def test_registered_spielberg_yaml_defaults_to_bridge_trinary_mode(tmp_path):
    yaml_path = Path(
        "/home/jetson/sim_ws/src/f1tenth_gym_ros/maps/Spielberg_map.yaml"
    )
    image_path = yaml_path.with_suffix(".png")
    if not yaml_path.is_file() or not image_path.is_file():
        pytest.skip("registered Spielberg simulator assets are unavailable")
    request = make_request(tmp_path)
    values = dict(request.__dict__)
    values["map_yaml_binding"] = binding(yaml_path)
    values["map_image_binding"] = binding(image_path)
    registered = FinalizationRequest(**values)
    import vda_rhp_benchmark.offline_evaluator as evaluator

    map_evaluator = evaluator._load_map(
        registered, evaluator._verify_bindings(registered)
    )

    assert map_evaluator.resolution_m == pytest.approx(0.05796)
    assert map_evaluator.unknown_cell_count > 0


def test_map_pixels_use_bridge_luminance_flip_and_unknown_semantics(tmp_path):
    request = make_request(tmp_path)
    image_path = tmp_path / "colored.png"
    image = Image.new("RGB", (5, 5), (0, 0, 0))
    image.putpixel((2, 1), (255, 255, 0))
    image.putpixel((2, 2), (128, 128, 128))
    image.save(str(image_path))
    yaml_path = tmp_path / "colored.yaml"
    yaml_path.write_text(
        yaml.safe_dump({
            "image": image_path.name,
            "resolution": 1.0,
            "origin": [0.0, 0.0, 0.0],
            "negate": 0,
            "occupied_thresh": 0.65,
            "free_thresh": 0.25,
        }, sort_keys=False),
        encoding="utf-8",
    )
    values = dict(request.__dict__)
    values["map_yaml_binding"] = binding(yaml_path)
    values["map_image_binding"] = binding(image_path)
    colored = FinalizationRequest(**values)
    import vda_rhp_benchmark.offline_evaluator as evaluator

    map_evaluator = evaluator._load_map(
        colored, evaluator._verify_bindings(colored)
    )

    assert not bool(map_evaluator.occupied_mask[3, 2])
    assert bool(map_evaluator.unknown_mask[2, 2])
    assert bool(map_evaluator.occupied_mask[2, 2])


@pytest.mark.parametrize("mismatch", ("method", "gate_method", "topics", "relay"))
def test_request_contracts_cannot_diverge_at_finalization(tmp_path, mismatch):
    request = make_request(tmp_path)
    values = dict(request.__dict__)
    if mismatch == "method":
        values["method"] = "forged_method"
    elif mismatch == "gate_method":
        values["gates"] = GateSet.from_mapping(
            {"minimum_clearance_m": {"minimum": 0.43}},
            method="forged_method",
            required_topics=REQUIRED_TOPICS,
        )
    elif mismatch == "topics":
        values["required_topics"] = tuple(reversed(request.required_topics))
    else:
        values["relay_enabled"] = True
    forged = FinalizationRequest(**values)

    with pytest.raises(EvidenceFinalizationError, match="disagree"):
        finalize_case_evidence(forged)


def test_artifacts_are_written_in_verdict_last_order(tmp_path, monkeypatch):
    request = make_request(tmp_path)
    import vda_rhp_benchmark.offline_evaluator as evaluator

    writes = []
    real_atomic_write = evaluator._atomic_write

    def recording_write(path, payload):
        writes.append(Path(path).name)
        return real_atomic_write(path, payload)

    monkeypatch.setattr(evaluator, "_atomic_write", recording_write)
    finalize_case_evidence(request)

    assert writes == [
        "graph.json",
        "vehicle_contract.json",
        "metrics.json",
        "metrics.csv",
        "verdict.md",
    ]


def _append_case_finished(path, status="completed", reason="duration_reached"):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "event": "case_finished",
            "time_s": 5.0,
            "status": status,
            "reason": reason,
        }, sort_keys=True) + "\n")


def test_deferred_verdict_requires_an_explicit_durable_commit(tmp_path):
    request = make_request(tmp_path, include_terminal=False)
    request = FinalizationRequest(
        **{**request.__dict__, "defer_verdict_commit": True}
    )

    result = finalize_case_evidence(request)

    verdict_path = request.case_directory / "verdict.md"
    assert not verdict_path.exists()
    assert result.deferred_verdict is not None
    assert result.deferred_verdict.pending_path.is_file()
    assert {
        binding.path.name for binding in result.deferred_verdict.input_bindings
    }.issuperset({
        "map.yaml",
        "map.png",
        "bag_topics.yaml",
        "gates.yaml",
        "rosbag_qos.yaml",
        "manifest.yaml",
        "params.yaml",
        "processes.json",
    })
    assert {
        binding.path.name for binding in result.deferred_verdict.bag_bindings
    } == {"metadata.yaml", "recording_0.db3"}
    assert {
        binding.path.name
        for binding in result.deferred_verdict.artifact_bindings
    } == {
        "graph.json",
        "vehicle_contract.json",
        "metrics.json",
        "metrics.csv",
    }
    assert all(
        binding.size_bytes == binding.path.stat().st_size
        for binding in result.deferred_verdict.artifact_bindings
    )

    with pytest.raises(EvidenceFinalizationError, match="case_finished|terminal"):
        commit_deferred_verdict(result)
    assert not verdict_path.exists()

    _append_case_finished(request.case_directory / "events.jsonl")
    commit_deferred_verdict(result)

    assert verdict_path.read_text(encoding="utf-8").startswith("# Verdict: PASS")
    assert not result.deferred_verdict.pending_path.exists()


@pytest.mark.parametrize(
    "mutation",
    ("wrong_status", "wrong_reason", "duplicate_terminal", "trailing_event"),
)
def test_deferred_commit_requires_one_exact_terminal_suffix(tmp_path, mutation):
    request = make_request(tmp_path, include_terminal=False)
    request = FinalizationRequest(
        **{**request.__dict__, "defer_verdict_commit": True}
    )
    result = finalize_case_evidence(request)
    events_path = request.case_directory / "events.jsonl"

    if mutation == "wrong_status":
        _append_case_finished(events_path, status="dnf")
    elif mutation == "wrong_reason":
        _append_case_finished(events_path, reason="forged")
    else:
        _append_case_finished(events_path)
        if mutation == "duplicate_terminal":
            _append_case_finished(events_path)
        else:
            with events_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "event": "post_terminal_mutation",
                    "time_s": 6.0,
                }, sort_keys=True) + "\n")

    with pytest.raises(EvidenceFinalizationError, match="terminal|case_finished"):
        commit_deferred_verdict(result)

    assert not (request.case_directory / "verdict.md").exists()
    assert result.deferred_verdict.pending_path.is_file()


@pytest.mark.parametrize(
    "mutation",
    (
        "runtime_config",
        "bag_storage",
        "prepared_manifest",
        "map_image",
        "vehicle_contract",
    ),
)
def test_deferred_commit_reverifies_every_sealed_input(tmp_path, mutation):
    request = make_request(tmp_path, include_terminal=False)
    request = FinalizationRequest(
        **{**request.__dict__, "defer_verdict_commit": True}
    )
    result = finalize_case_evidence(request)
    _append_case_finished(request.case_directory / "events.jsonl")

    if mutation == "runtime_config":
        target = next(
            item.path for item in request.runtime_bindings
            if item.path.name == "gates.yaml"
        )
    elif mutation == "bag_storage":
        target = next(
            (request.case_directory / "bag" / "recording").glob("*.db3")
        )
    elif mutation == "prepared_manifest":
        target = request.case_directory / "manifest.yaml"
    elif mutation == "map_image":
        target = request.map_image_binding.path
    else:
        target = request.vehicle_contract_binding.path
    with target.open("ab") as stream:
        stream.write(b"mutated-after-finalization")

    with pytest.raises(EvidenceFinalizationError, match="changed|binding"):
        commit_deferred_verdict(result)

    assert not (request.case_directory / "verdict.md").exists()
    assert result.deferred_verdict.pending_path.is_file()


@pytest.mark.parametrize(
    "artifact_name",
    ("graph.json", "vehicle_contract.json", "metrics.json", "metrics.csv"),
)
def test_deferred_commit_reverifies_every_published_artifact(
    tmp_path, artifact_name
):
    request = make_request(tmp_path, include_terminal=False)
    request = FinalizationRequest(
        **{**request.__dict__, "defer_verdict_commit": True}
    )
    result = finalize_case_evidence(request)
    _append_case_finished(request.case_directory / "events.jsonl")
    target = request.case_directory / artifact_name
    with target.open("ab") as stream:
        stream.write(b"mutated-after-finalization")

    with pytest.raises(EvidenceFinalizationError, match="artifact.*changed"):
        commit_deferred_verdict(result)

    assert not (request.case_directory / "verdict.md").exists()
    assert result.deferred_verdict.pending_path.is_file()


def test_deferred_replace_is_committed_even_if_directory_fsync_fails(
    tmp_path, monkeypatch
):
    import vda_rhp_benchmark.offline_evaluator as evaluator

    request = make_request(tmp_path, include_terminal=False)
    request = FinalizationRequest(
        **{**request.__dict__, "defer_verdict_commit": True}
    )
    result = finalize_case_evidence(request)
    _append_case_finished(request.case_directory / "events.jsonl")

    def fail_directory_fsync(_descriptor):
        raise OSError("injected directory fsync failure after replace")

    monkeypatch.setattr(evaluator.os, "fsync", fail_directory_fsync)

    commit_deferred_verdict(result)

    assert (request.case_directory / "verdict.md").is_file()
    assert not result.deferred_verdict.pending_path.exists()


@pytest.mark.parametrize("terminal_state", ("missing", "duplicate", "wrong"))
def test_direct_pass_requires_one_matching_terminal_event(
    tmp_path, terminal_state
):
    request = make_request(tmp_path, include_terminal=False)
    events_path = request.case_directory / "events.jsonl"
    if terminal_state == "duplicate":
        _append_case_finished(events_path)
        _append_case_finished(events_path)
    elif terminal_state == "wrong":
        _append_case_finished(events_path, status="dnf", reason="forged")

    with pytest.raises(EvidenceFinalizationError, match="case_finished|terminal"):
        finalize_case_evidence(request)

    assert not (request.case_directory / "verdict.md").exists()


def test_primary_noncompleted_outcome_is_preserved_as_failed_verdict(tmp_path):
    request = make_request(tmp_path)
    request = FinalizationRequest(
        **{
            **request.__dict__,
            "outcome": RunOutcome(status="collision", reason="collision_observed"),
        }
    )

    result = finalize_case_evidence(request)

    assert not result.verdict.passed
    assert "run_outcome_collision" in result.verdict.failed_gates
    assert "collision_observed" in result.artifact_paths[
        "verdict_markdown"
    ].read_text(encoding="utf-8")
