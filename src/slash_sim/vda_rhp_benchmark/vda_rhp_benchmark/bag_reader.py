"""Strict offline validation for ROS 2 SQLite3 bag evidence."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import yaml


class BagValidationError(ValueError):
    """Raised when a bag cannot serve as trustworthy benchmark evidence."""


@dataclass(frozen=True)
class BagTopicEvidence:
    name: str
    type_name: str
    serialization_format: str
    metadata_count: int
    sql_count: int
    first_timestamp_ns: int
    last_timestamp_ns: int

    def to_dict(self):
        return {
            "name": self.name,
            "type_name": self.type_name,
            "serialization_format": self.serialization_format,
            "metadata_count": self.metadata_count,
            "sql_count": self.sql_count,
            "first_timestamp_ns": self.first_timestamp_ns,
            "last_timestamp_ns": self.last_timestamp_ns,
        }


@dataclass(frozen=True)
class BagMessage:
    topic_name: str
    type_name: str
    timestamp_ns: int
    serialized_data: bytes
    storage_file: str

    def deserialize(self):
        """Deserialize this CDR record without importing ROS at module import time."""

        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message

        message_type = get_message(self.type_name)
        return deserialize_message(self.serialized_data, message_type)


@dataclass(frozen=True)
class BagEvidence:
    path: Path
    storage_id: str
    storage_files: tuple
    required_topics: tuple
    topics: tuple
    messages: tuple
    message_count: int
    start_time_ns: int
    end_time_ns: int
    duration_ns: int
    valid: bool = True
    violations: tuple = ()

    def required_topic_map(self):
        return dict(self.required_topics)

    def topic_map(self):
        return {topic.name: topic for topic in self.topics}

    def to_dict(self):
        return {
            "path": str(self.path),
            "storage_id": self.storage_id,
            "storage_files": list(self.storage_files),
            "required_topics": dict(self.required_topics),
            "topics": [topic.to_dict() for topic in self.topics],
            "message_count": self.message_count,
            "start_time_ns": self.start_time_ns,
            "end_time_ns": self.end_time_ns,
            "duration_ns": self.duration_ns,
            "valid": self.valid,
            "violations": list(self.violations),
        }


def _fail(message):
    raise BagValidationError(message)


def _positive_integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _fail("{} must be a positive integer".format(label))
    return value


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("{} must be an integer".format(label))
    return value


def _mapping(value, label):
    if not isinstance(value, Mapping):
        _fail("{} must be a mapping".format(label))
    return value


def _required_topic_contract(required_topics):
    if not isinstance(required_topics, Mapping) or not required_topics:
        raise TypeError("required_topics must be a non-empty topic-to-type mapping")
    normalized = []
    for name, type_name in required_topics.items():
        if (
            not isinstance(name, str)
            or not name.startswith("/")
            or not isinstance(type_name, str)
            or "/msg/" not in type_name
        ):
            raise ValueError(
                "required_topics must map absolute topic names to ROS message types"
            )
        normalized.append((name, type_name))
    if len({name for name, _ in normalized}) != len(normalized):
        raise ValueError("required_topics contains duplicate topic names")
    return tuple(normalized)


def _load_metadata(path):
    metadata_path = path / "metadata.yaml"
    if not metadata_path.is_file():
        _fail("metadata.yaml is missing")
    try:
        document = yaml.safe_load(metadata_path.read_text())
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        _fail("metadata.yaml is invalid: {}".format(error))
    root = _mapping(document, "metadata document")
    info = root.get("rosbag2_bagfile_information")
    return _mapping(info, "rosbag2_bagfile_information")


def _parse_metadata(info):
    if info.get("storage_identifier") != "sqlite3":
        _fail("storage_identifier must be sqlite3")

    relative_paths = info.get("relative_file_paths")
    if not isinstance(relative_paths, list) or not relative_paths:
        _fail("relative_file_paths must list at least one .db3 storage file")
    storage_files = []
    for relative_path in relative_paths:
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or Path(relative_path).is_absolute()
            or Path(relative_path).suffix != ".db3"
            or ".." in Path(relative_path).parts
        ):
            _fail("relative_file_paths contains an unsafe non-.db3 storage file")
        storage_files.append(relative_path)
    if len(set(storage_files)) != len(storage_files):
        _fail("relative_file_paths contains duplicate storage files")

    message_count = _positive_integer(info.get("message_count"), "message count")
    start_info = _mapping(info.get("starting_time"), "starting_time")
    start_time_ns = _integer(
        start_info.get("nanoseconds_since_epoch"), "starting_time nanoseconds"
    )
    duration_info = _mapping(info.get("duration"), "duration")
    duration_ns = _positive_integer(
        duration_info.get("nanoseconds"), "duration nanoseconds"
    )

    topics_value = info.get("topics_with_message_count")
    if not isinstance(topics_value, list) or not topics_value:
        _fail("topics_with_message_count must be a non-empty list")
    topics = {}
    for index, entry_value in enumerate(topics_value):
        entry = _mapping(entry_value, "topic metadata entry {}".format(index))
        metadata = _mapping(
            entry.get("topic_metadata"), "topic_metadata entry {}".format(index)
        )
        name = metadata.get("name")
        type_name = metadata.get("type")
        serialization_format = metadata.get("serialization_format")
        count = _positive_integer(
            entry.get("message_count"), "topic count for {!r}".format(name)
        )
        if not isinstance(name, str) or not name.startswith("/"):
            _fail("topic metadata name must be an absolute topic")
        if not isinstance(type_name, str) or "/msg/" not in type_name:
            _fail("topic metadata type for {} is invalid".format(name))
        if serialization_format != "cdr":
            _fail("serialization format for {} must be cdr".format(name))
        if name in topics:
            _fail("topic metadata contains duplicate topic {}".format(name))
        topics[name] = {
            "type_name": type_name,
            "serialization_format": serialization_format,
            "count": count,
        }

    return {
        "storage_files": tuple(storage_files),
        "message_count": message_count,
        "start_time_ns": start_time_ns,
        "duration_ns": duration_ns,
        "topics": topics,
    }


def _table_columns(connection, table_name):
    try:
        rows = connection.execute(
            "PRAGMA table_info({})".format(table_name)
        ).fetchall()
    except sqlite3.Error as error:
        _fail("SQLite schema inspection failed: {}".format(error))
    return tuple(row[1] for row in rows)


def _require_schema(connection):
    topic_columns = set(_table_columns(connection, "topics"))
    message_columns = set(_table_columns(connection, "messages"))
    expected_topics = {
        "id",
        "name",
        "type",
        "serialization_format",
        "offered_qos_profiles",
    }
    expected_messages = {"id", "topic_id", "timestamp", "data"}
    if not expected_topics.issubset(topic_columns):
        _fail("SQLite topics schema is missing required columns")
    if not expected_messages.issubset(message_columns):
        _fail("SQLite messages schema is missing required columns")


def _read_storage_file(root, relative_path):
    storage_path = root / relative_path
    if not storage_path.is_file():
        _fail("storage file {} is missing".format(relative_path))
    try:
        if storage_path.stat().st_size <= 0:
            _fail("empty storage file {}".format(relative_path))
    except OSError as error:
        _fail("storage file {} cannot be inspected: {}".format(relative_path, error))

    try:
        # ``mode=ro`` alone still creates ``-wal``/``-shm`` sidecars when the
        # database header retains WAL mode, mutating the evidence during its
        # own verification.  Finalization already requires a closed,
        # sidecar-free bag, so immutable read-only mode is the matching
        # contract: SQLite may neither recover a journal nor write a file.
        connection = sqlite3.connect(
            "{}?mode=ro&immutable=1".format(
                storage_path.resolve().as_uri()
            ),
            uri=True,
        )
    except sqlite3.Error as error:
        _fail("SQLite storage file {} cannot be opened: {}".format(relative_path, error))

    try:
        try:
            quick_check = connection.execute("PRAGMA quick_check").fetchone()
        except sqlite3.Error as error:
            _fail(
                "SQLite integrity check failed for {}: {}".format(
                    relative_path, error
                )
            )
        if quick_check != ("ok",):
            _fail("SQLite integrity check failed for {}".format(relative_path))
        _require_schema(connection)

        try:
            topic_rows = connection.execute(
                "SELECT id, name, type, serialization_format, "
                "offered_qos_profiles FROM topics ORDER BY id"
            ).fetchall()
            message_rows = connection.execute(
                "SELECT m.id, m.topic_id, m.timestamp, m.data, t.name, t.type "
                "FROM messages AS m LEFT JOIN topics AS t ON t.id = m.topic_id "
                "ORDER BY m.id"
            ).fetchall()
            raw_message_count = connection.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]
        except sqlite3.Error as error:
            _fail("SQLite query failed for {}: {}".format(relative_path, error))
    finally:
        connection.close()

    if not topic_rows:
        _fail("SQLite topics table is empty in {}".format(relative_path))
    if not message_rows or raw_message_count <= 0:
        _fail("empty SQLite messages table in {}".format(relative_path))
    if raw_message_count != len(message_rows):
        _fail("SQLite messages contain an unknown topic id in {}".format(relative_path))

    topics = {}
    topic_identities = {}
    topic_ids = set()
    for (
        topic_id,
        name,
        type_name,
        serialization_format,
        offered_qos_profiles,
    ) in topic_rows:
        if (
            isinstance(topic_id, bool)
            or not isinstance(topic_id, int)
            or topic_id <= 0
            or topic_id in topic_ids
        ):
            _fail("SQLite topics contain an invalid or duplicate id")
        topic_ids.add(topic_id)
        if not isinstance(name, str) or not name.startswith("/") or name in topics:
            _fail("SQLite topics contain an invalid or duplicate name")
        if not isinstance(type_name, str) or "/msg/" not in type_name:
            _fail("SQLite topic {} has an invalid type".format(name))
        if serialization_format != "cdr":
            _fail("SQLite serialization format for {} must be cdr".format(name))
        if not isinstance(offered_qos_profiles, str):
            _fail("SQLite offered QoS profiles for {} must be text".format(name))
        topics[name] = (type_name, serialization_format)
        topic_identities[topic_id] = (
            name,
            type_name,
            serialization_format,
            offered_qos_profiles,
        )

    records = []
    for _, topic_id, timestamp_ns, payload, name, type_name in message_rows:
        if topic_id not in topic_ids or name is None:
            _fail("SQLite message references an unknown topic id")
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int):
            _fail("SQLite message timestamp must be an integer")
        if not isinstance(payload, bytes) or not payload:
            _fail("SQLite message data must be a non-empty BLOB")
        records.append((name, type_name, timestamp_ns, payload))
    return topics, topic_identities, tuple(records)


def validate_cdr_messages(messages):
    """Resolve, deserialize, and type-check every supplied CDR record."""

    try:
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except (ImportError, ModuleNotFoundError) as error:
        _fail("ROS CDR deserialization support is unavailable: {}".format(error))

    resolved_types = {}
    for message in messages:
        if not isinstance(message, BagMessage):
            _fail("CDR evidence contains a non-BagMessage object")
        if message.type_name not in resolved_types:
            try:
                resolved_types[message.type_name] = get_message(message.type_name)
            except Exception as error:
                _fail(
                    "cannot resolve ROS type {}: {}".format(
                        message.type_name, error
                    )
                )
        message_type = resolved_types[message.type_name]
        try:
            deserialized = deserialize_message(
                message.serialized_data, resolved_types[message.type_name]
            )
        except Exception as error:
            _fail(
                "cannot deserialize topic {} CDR: {}".format(
                    message.topic_name, error
                )
            )
        if type(deserialized) is not message_type:
            _fail(
                "deserialized message object for topic {} does not match "
                "declared ROS type {}".format(
                    message.topic_name, message.type_name
                )
            )


def read_bag(path, required_topics):
    """Validate a ROS 2 SQLite3 bag and return immutable evidence.

    Structural checks precede the lazy ROS imports, so corrupt metadata/SQLite
    evidence can be audited in a plain Python environment.
    """

    required_contract = _required_topic_contract(required_topics)
    root = Path(path)
    if not root.exists() or not root.is_dir():
        _fail("bag directory does not exist")

    metadata = _parse_metadata(_load_metadata(root))
    metadata_topics = metadata["topics"]
    for name, expected_type in required_contract:
        if name not in metadata_topics:
            _fail("required topic {} is missing from metadata".format(name))
        actual_type = metadata_topics[name]["type_name"]
        if actual_type != expected_type:
            _fail(
                "required topic {} type mismatch: expected {}, got {}".format(
                    name, expected_type, actual_type
                )
            )
    unexpected_topics = sorted(
        set(metadata_topics) - {name for name, _ in required_contract}
    )
    if unexpected_topics:
        _fail(
            "required_topics contract excludes metadata topics {}".format(
                unexpected_topics
            )
        )

    aggregate_topics = {}
    aggregate_topic_ids = {}
    sql_counts = Counter()
    timestamp_bounds = {}
    selected_messages = []
    required_names = {name for name, _ in required_contract}
    for relative_path in metadata["storage_files"]:
        storage_topics, storage_topic_ids, records = _read_storage_file(
            root, relative_path
        )
        for name, schema in storage_topics.items():
            prior = aggregate_topics.get(name)
            if prior is not None and prior != schema:
                _fail("conflicting SQLite schemas for topic {}".format(name))
            aggregate_topics[name] = schema
        for topic_id, identity in storage_topic_ids.items():
            prior = aggregate_topic_ids.get(topic_id)
            if prior is not None and prior != identity:
                _fail(
                    "SQLite topic id {} identity conflict across split "
                    "storage files".format(topic_id)
                )
            aggregate_topic_ids[topic_id] = identity
        for name, type_name, timestamp_ns, payload in records:
            sql_counts[name] += 1
            bounds = timestamp_bounds.get(name)
            if bounds is None:
                timestamp_bounds[name] = [timestamp_ns, timestamp_ns]
            else:
                bounds[0] = min(bounds[0], timestamp_ns)
                bounds[1] = max(bounds[1], timestamp_ns)
            if name in required_names:
                selected_messages.append(
                    BagMessage(
                        topic_name=name,
                        type_name=type_name,
                        timestamp_ns=timestamp_ns,
                        serialized_data=payload,
                        storage_file=relative_path,
                    )
                )

    if set(metadata_topics) != set(aggregate_topics):
        missing_sql = sorted(set(metadata_topics) - set(aggregate_topics))
        undeclared_sql = sorted(set(aggregate_topics) - set(metadata_topics))
        _fail(
            "metadata/SQLite topic mismatch (missing SQL: {}, undeclared SQL: {})".format(
                missing_sql, undeclared_sql
            )
        )

    topic_evidence = []
    for name, metadata_topic in metadata_topics.items():
        sql_type, sql_format = aggregate_topics[name]
        if sql_type != metadata_topic["type_name"]:
            _fail("metadata/SQLite type mismatch for topic {}".format(name))
        if sql_format != metadata_topic["serialization_format"]:
            _fail("metadata/SQLite serialization format mismatch for {}".format(name))
        sql_count = sql_counts[name]
        if sql_count <= 0:
            _fail("topic {} has an empty SQL message count".format(name))
        if sql_count != metadata_topic["count"]:
            _fail("metadata/SQLite topic count mismatch for {}".format(name))
        bounds = timestamp_bounds[name]
        topic_evidence.append(
            BagTopicEvidence(
                name=name,
                type_name=sql_type,
                serialization_format=sql_format,
                metadata_count=metadata_topic["count"],
                sql_count=sql_count,
                first_timestamp_ns=bounds[0],
                last_timestamp_ns=bounds[1],
            )
        )

    sql_total = sum(sql_counts.values())
    if sql_total != metadata["message_count"]:
        _fail("metadata/SQLite message count mismatch")
    start_time_ns = min(bounds[0] for bounds in timestamp_bounds.values())
    end_time_ns = max(bounds[1] for bounds in timestamp_bounds.values())
    duration_ns = end_time_ns - start_time_ns
    if duration_ns <= 0:
        _fail("SQL timestamp duration must be positive")
    if start_time_ns != metadata["start_time_ns"]:
        _fail("metadata/SQLite starting timestamp mismatch")
    if duration_ns != metadata["duration_ns"]:
        _fail("metadata/SQLite duration mismatch")

    validate_cdr_messages(selected_messages)
    return BagEvidence(
        path=root.resolve(),
        storage_id="sqlite3",
        storage_files=metadata["storage_files"],
        required_topics=required_contract,
        topics=tuple(topic_evidence),
        messages=tuple(selected_messages),
        message_count=sql_total,
        start_time_ns=start_time_ns,
        end_time_ns=end_time_ns,
        duration_ns=duration_ns,
        valid=True,
        violations=(),
    )


__all__ = (
    "BagEvidence",
    "BagMessage",
    "BagTopicEvidence",
    "BagValidationError",
    "read_bag",
    "validate_cdr_messages",
)
