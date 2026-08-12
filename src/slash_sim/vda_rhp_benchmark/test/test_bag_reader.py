from dataclasses import FrozenInstanceError
from pathlib import Path
import sqlite3
import sys
from types import ModuleType

import pytest
import yaml

from vda_rhp_benchmark.bag_reader import BagValidationError, read_bag


TOPICS = {
    "/scan": "sensor_msgs/msg/LaserScan",
    "/odom": "nav_msgs/msg/Odometry",
}


def _write_database(path, topics, messages, malformed=False):
    if malformed:
        path.write_bytes(b"not a sqlite database")
        return

    connection = sqlite3.connect(str(path))
    try:
        connection.execute(
            "CREATE TABLE topics("
            "id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, "
            "serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE messages("
            "id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, "
            "timestamp INTEGER NOT NULL, data BLOB NOT NULL)"
        )
        for topic_id, (name, type_name, serialization_format) in enumerate(
            topics, start=1
        ):
            connection.execute(
                "INSERT INTO topics VALUES (?, ?, ?, ?, ?)",
                (topic_id, name, type_name, serialization_format, ""),
            )
        topic_ids = {name: index for index, (name, _, _) in enumerate(topics, 1)}
        for message_id, (name, timestamp_ns, payload) in enumerate(messages, 1):
            connection.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?)",
                (message_id, topic_ids[name], timestamp_ns, payload),
            )
        connection.commit()
    finally:
        connection.close()


def _metadata(topics, files_and_messages):
    all_messages = [
        message
        for _, messages, _ in files_and_messages
        for message in messages
    ]
    timestamps = [message[1] for message in all_messages]
    counts = {
        name: sum(message[0] == name for message in all_messages)
        for name, _, _ in topics
    }
    start = min(timestamps) if timestamps else 0
    end = max(timestamps) if timestamps else 0
    return {
        "rosbag2_bagfile_information": {
            "version": 5,
            "storage_identifier": "sqlite3",
            "duration": {"nanoseconds": end - start},
            "starting_time": {"nanoseconds_since_epoch": start},
            "message_count": len(all_messages),
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": name,
                        "type": type_name,
                        "serialization_format": serialization_format,
                        "offered_qos_profiles": "",
                    },
                    "message_count": counts[name],
                }
                for name, type_name, serialization_format in topics
            ],
            "relative_file_paths": [item[0] for item in files_and_messages],
        }
    }


def make_bag(
    root,
    topics=None,
    files_and_messages=None,
    metadata_mutator=None,
):
    topics = topics or [
        ("/scan", TOPICS["/scan"], "cdr"),
        ("/odom", TOPICS["/odom"], "cdr"),
    ]
    files_and_messages = files_and_messages or [
        (
            "bag_0.db3",
            [
                ("/scan", 100, b"scan-cdr"),
                ("/odom", 200, b"odom-cdr"),
            ],
            False,
        )
    ]
    root.mkdir()
    metadata = _metadata(topics, files_and_messages)
    if metadata_mutator is not None:
        metadata_mutator(metadata["rosbag2_bagfile_information"])
    (root / "metadata.yaml").write_text(yaml.safe_dump(metadata))
    for filename, messages, malformed in files_and_messages:
        _write_database(root / filename, topics, messages, malformed=malformed)
    return root


def install_fake_ros_deserializer(monkeypatch):
    calls = []
    rclpy = ModuleType("rclpy")
    rclpy.__path__ = []
    serialization = ModuleType("rclpy.serialization")
    rosidl = ModuleType("rosidl_runtime_py")
    rosidl.__path__ = []
    utilities = ModuleType("rosidl_runtime_py.utilities")
    message_types = {}

    def get_message(type_name):
        if type_name.startswith("unknown_msgs/"):
            raise LookupError(type_name)
        message_types.setdefault(
            type_name,
            type("FakeRosMessage", (), {"_type_name": type_name}),
        )
        return message_types[type_name]

    def deserialize_message(payload, type_support):
        calls.append((bytes(payload), type_support))
        if bytes(payload) == b"MALFORMED":
            raise ValueError("malformed CDR")
        if bytes(payload) == b"WRONG_OBJECT":
            return object()
        message = type_support()
        message.payload = bytes(payload)
        return message

    utilities.get_message = get_message
    serialization.deserialize_message = deserialize_message
    rclpy.serialization = serialization
    rosidl.utilities = utilities
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.serialization", serialization)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py", rosidl)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py.utilities", utilities)
    return calls


def test_read_bag_validates_and_deserializes_a_two_topic_sqlite_bag(
    tmp_path, monkeypatch
):
    calls = install_fake_ros_deserializer(monkeypatch)
    bag_path = make_bag(tmp_path / "bag")

    evidence = read_bag(bag_path, TOPICS)

    assert evidence.valid
    assert evidence.storage_id == "sqlite3"
    assert evidence.storage_files == ("bag_0.db3",)
    assert evidence.required_topics == tuple(TOPICS.items())
    assert evidence.message_count == 2
    assert evidence.start_time_ns == 100
    assert evidence.end_time_ns == 200
    assert evidence.duration_ns == 100
    assert {
        (topic.name, topic.type_name, topic.metadata_count, topic.sql_count)
        for topic in evidence.topics
    } == {
        ("/scan", TOPICS["/scan"], 1, 1),
        ("/odom", TOPICS["/odom"], 1, 1),
    }
    assert [message.topic_name for message in evidence.messages] == [
        "/scan",
        "/odom",
    ]
    assert len(calls) == 2
    assert evidence.messages[0].deserialize().payload == b"scan-cdr"
    with pytest.raises(FrozenInstanceError):
        evidence.duration_ns = 0


def test_read_bag_does_not_create_sidecars_for_closed_wal_mode_evidence(
    tmp_path, monkeypatch
):
    install_fake_ros_deserializer(monkeypatch)
    bag_path = make_bag(tmp_path / "bag")
    storage_path = bag_path / "bag_0.db3"
    connection = sqlite3.connect(str(storage_path))
    try:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == (
            "wal",
        )
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        connection.close()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(storage_path) + suffix)
        if sidecar.exists():
            sidecar.unlink()
    before = tuple(sorted(path.name for path in bag_path.iterdir()))

    evidence = read_bag(bag_path, TOPICS)

    assert evidence.valid
    assert tuple(sorted(path.name for path in bag_path.iterdir())) == before


@pytest.mark.parametrize("target", ["directory", "metadata"])
def test_read_bag_rejects_missing_directory_or_metadata(tmp_path, target):
    bag_path = tmp_path / "bag"
    if target == "metadata":
        bag_path.mkdir()

    with pytest.raises(BagValidationError, match=target):
        read_bag(bag_path, TOPICS)


def test_read_bag_rejects_missing_or_zero_sized_storage_file(tmp_path):
    bag_path = make_bag(tmp_path / "bag")
    (bag_path / "bag_0.db3").unlink()
    with pytest.raises(BagValidationError, match="storage file"):
        read_bag(bag_path, TOPICS)

    bag_path = make_bag(tmp_path / "second")
    (bag_path / "bag_0.db3").write_bytes(b"")
    with pytest.raises(BagValidationError, match="empty storage file"):
        read_bag(bag_path, TOPICS)


def test_read_bag_rejects_missing_required_topic(tmp_path):
    bag_path = make_bag(
        tmp_path / "bag",
        topics=[("/scan", TOPICS["/scan"], "cdr")],
        files_and_messages=[("bag_0.db3", [("/scan", 100, b"scan")], False)],
        metadata_mutator=lambda info: info["duration"].update(nanoseconds=1),
    )

    with pytest.raises(BagValidationError, match="required topic.*odom"):
        read_bag(bag_path, TOPICS)


def test_read_bag_rejects_topics_beyond_the_required_contract(
    tmp_path, monkeypatch
):
    install_fake_ros_deserializer(monkeypatch)
    topics = [
        ("/scan", TOPICS["/scan"], "cdr"),
        ("/odom", TOPICS["/odom"], "cdr"),
        ("/extra", "std_msgs/msg/String", "cdr"),
    ]
    bag_path = make_bag(
        tmp_path / "bag",
        topics=topics,
        files_and_messages=[
            (
                "bag_0.db3",
                [
                    ("/scan", 100, b"scan"),
                    ("/odom", 200, b"odom"),
                    ("/extra", 300, b"extra"),
                ],
                False,
            )
        ],
    )

    with pytest.raises(BagValidationError, match="required_topics.*extra"):
        read_bag(bag_path, TOPICS)


def test_read_bag_rejects_empty_sql_even_when_metadata_claims_messages(tmp_path):
    bag_path = make_bag(tmp_path / "bag")
    connection = sqlite3.connect(str(bag_path / "bag_0.db3"))
    try:
        connection.execute("DELETE FROM messages")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(BagValidationError, match="empty.*messages|message count"):
        read_bag(bag_path, TOPICS)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda info: info.update(storage_identifier="mcap"), "storage_identifier"),
        (lambda info: info.update(message_count=3), "message count"),
        (
            lambda info: info["topics_with_message_count"][0].update(
                message_count=2
            ),
            "topic count",
        ),
        (
            lambda info: info["topics_with_message_count"][0][
                "topic_metadata"
            ].update(type="sensor_msgs/msg/PointCloud2"),
            "type",
        ),
        (lambda info: info["duration"].update(nanoseconds=0), "duration"),
        (
            lambda info: info["topics_with_message_count"][0][
                "topic_metadata"
            ].update(serialization_format="cdr2"),
            "serialization format",
        ),
    ],
)
def test_read_bag_cross_checks_metadata_and_sql(tmp_path, mutation, match):
    bag_path = make_bag(tmp_path / "bag", metadata_mutator=mutation)

    with pytest.raises(BagValidationError, match=match):
        read_bag(bag_path, TOPICS)


def test_read_bag_rejects_a_malformed_sqlite_database(tmp_path):
    bag_path = make_bag(
        tmp_path / "bag",
        files_and_messages=[
            (
                "bag_0.db3",
                [("/scan", 100, b"scan"), ("/odom", 200, b"odom")],
                True,
            )
        ],
    )

    with pytest.raises(BagValidationError, match="SQLite"):
        read_bag(bag_path, TOPICS)


def test_read_bag_rejects_unknown_types_and_malformed_cdr(tmp_path, monkeypatch):
    install_fake_ros_deserializer(monkeypatch)
    unknown_topics = [
        ("/scan", "unknown_msgs/msg/Scan", "cdr"),
        ("/odom", TOPICS["/odom"], "cdr"),
    ]
    unknown = make_bag(tmp_path / "unknown", topics=unknown_topics)
    with pytest.raises(BagValidationError, match="resolve ROS type"):
        read_bag(
            unknown,
            {"/scan": "unknown_msgs/msg/Scan", "/odom": TOPICS["/odom"]},
        )

    malformed = make_bag(
        tmp_path / "malformed",
        files_and_messages=[
            (
                "bag_0.db3",
                [("/scan", 100, b"MALFORMED"), ("/odom", 200, b"odom")],
                False,
            )
        ],
    )
    with pytest.raises(BagValidationError, match="deserialize.*scan"):
        read_bag(malformed, TOPICS)

    wrong_object = make_bag(
        tmp_path / "wrong-object",
        files_and_messages=[
            (
                "bag_0.db3",
                [
                    ("/scan", 100, b"WRONG_OBJECT"),
                    ("/odom", 200, b"odom"),
                ],
                False,
            )
        ],
    )
    with pytest.raises(BagValidationError, match="message object.*scan"):
        read_bag(wrong_object, TOPICS)


def test_split_databases_are_validated_in_metadata_order(tmp_path, monkeypatch):
    calls = install_fake_ros_deserializer(monkeypatch)
    bag_path = make_bag(
        tmp_path / "bag",
        files_and_messages=[
            ("bag_1.db3", [("/scan", 100, b"first")], False),
            ("bag_0.db3", [("/odom", 200, b"second")], False),
        ],
    )

    evidence = read_bag(bag_path, TOPICS)

    assert evidence.storage_files == ("bag_1.db3", "bag_0.db3")
    assert [message.storage_file for message in evidence.messages] == [
        "bag_1.db3",
        "bag_0.db3",
    ]
    assert [call[0] for call in calls] == [b"first", b"second"]


@pytest.mark.parametrize("mutation", ("topic_identity", "qos"))
def test_split_databases_reject_conflicting_topic_id_identity(
    tmp_path, monkeypatch, mutation
):
    install_fake_ros_deserializer(monkeypatch)
    bag_path = make_bag(
        tmp_path / "bag",
        files_and_messages=[
            ("bag_0.db3", [("/scan", 100, b"first")], False),
            ("bag_1.db3", [("/odom", 200, b"second")], False),
        ],
    )
    connection = sqlite3.connect(str(bag_path / "bag_1.db3"))
    try:
        if mutation == "topic_identity":
            connection.execute("UPDATE topics SET id = 101 WHERE id = 1")
            connection.execute("UPDATE topics SET id = 1 WHERE id = 2")
            connection.execute("UPDATE topics SET id = 2 WHERE id = 101")
            connection.execute("UPDATE messages SET topic_id = 1 WHERE topic_id = 2")
        else:
            connection.execute(
                "UPDATE topics SET offered_qos_profiles = 'different' WHERE id = 1"
            )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(BagValidationError, match="topic id.*conflict"):
        read_bag(bag_path, TOPICS)


def test_required_topics_must_be_an_exact_string_to_type_mapping(tmp_path):
    bag_path = Path(tmp_path / "bag")
    with pytest.raises((TypeError, ValueError), match="required_topics"):
        read_bag(bag_path, ["/scan"])
