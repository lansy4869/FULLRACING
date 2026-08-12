"""Owned-process lifecycle runner for one isolated benchmark case."""

import argparse
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import subprocess
import sys
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from vda_rhp_core.vehicle_contract import (
    VehicleContract,
    load_vehicle_contract,
    validate_vehicle_contract,
)

from .graph_guard import (
    GraphVerdict,
    inspect_controller_graph,
    validate_controller_graph,
)
from .manifest import (
    BRIDGE_DRIVE_TOPIC,
    CaseManifest,
    HostRunOptions,
    PLANNER_DRIVE_TOPIC,
    ProcessSpec,
    RESOLVED_VEHICLE_CONTRACT,
    contains_credential_url,
    ros_parameters,
    sanitize_credential_urls,
    safe_environment_evidence,
    split_and_validate_ros_arguments,
    validate_process_payload,
)
from .runtime_config import (
    load_gate_set,
    load_method_topic_profile,
    resolve_config_path,
    validate_gate_set_vehicle_contract,
)


ARTIFACT_NAMES = frozenset(
    {
        "manifest.yaml",
        "commands.sh",
        "params.yaml",
        "graph.json",
        "processes.json",
        "events.jsonl",
        "bag",
        "stdout.log",
        "stderr.log",
        "metrics.json",
        "metrics.csv",
        "vehicle_contract.json",
    }
)
REQUIRED_PROVENANCE = frozenset(
    {
        "repository_commit",
        "dirty_diff_sha256",
        "host",
        "kernel",
        "python_package_lock",
        "f1tenth_gym_path",
        "f1tenth_gym_commit",
        "track_sha256",
        "track_assets",
        "cpu_governor",
    }
)
_EXTERNAL_COLLISION_EVENT = "experiment_collision_observed"
_RECORDER_NODE_FQN = "/_ros2cli_rosbag2"
_MONITOR_TRUSTED_NON_CONTROL_ROLES = MappingProxyType(
    {
        "/f1tenth_gym_bridge": "simulator",
        "/vda_rhp_experiment_status_monitor": "evaluator",
        "/_ros2cli_rosbag2": "infrastructure",
    }
)
_PRE_RECORDER_TRUSTED_NON_CONTROL_ROLES = MappingProxyType(
    {
        node_name: role
        for node_name, role in _MONITOR_TRUSTED_NON_CONTROL_ROLES.items()
        if node_name != _RECORDER_NODE_FQN
    }
)
_SIMULATOR_EVIDENCE_TOPICS = frozenset(
    {
        "/scan",
        "/odom",
        "/f1tenth_gym/experiment_status",
        "/vda_benchmark/ground_truth/odom",
    }
)


def _simulator_evidence_publishers_are_unique(
    verdict: GraphVerdict,
    required_topics: Sequence[str],
) -> bool:
    required = _SIMULATOR_EVIDENCE_TOPICS.intersection(required_topics)
    for topic in required:
        owners = tuple(
            (node.node_name, node.role)
            for node in verdict.inspected_nodes
            if topic in node.publishers
        )
        if owners != (("/f1tenth_gym_bridge", "simulator"),):
            return False
    return True


def _recorder_has_required_subscriptions(
    verdict: GraphVerdict,
    required_topics: Sequence[str],
) -> bool:
    """Prove the recorder data plane is attached to every required topic."""

    if (
        not verdict.accepted
        or dict(verdict.trusted_non_control_roles)
        != dict(_MONITOR_TRUSTED_NON_CONTROL_ROLES)
    ):
        return False
    recorder = next(
        (
            node
            for node in verdict.inspected_nodes
            if node.node_name == _RECORDER_NODE_FQN
            and node.role == "infrastructure"
        ),
        None,
    )
    return recorder is not None and set(required_topics).issubset(
        set(recorder.subscriptions)
    ) and _simulator_evidence_publishers_are_unique(verdict, required_topics)


_CONTROLLER_NODE_FQN_BY_PAYLOAD = MappingProxyType(
    {
        (
            "spaceracing_2026",
            "mapless_rh_highspeed",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "mapless_rh_highspeed_fresh",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "mapless_rh_continuous",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "mapless_rh_local_time_gain",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "mapless_rh_sn_lptg",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "mapless_rh_sn_lptg_async_shadow",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "mapless_rh_sn_lptg_async_active",
        ): "/wall_following2",
        (
            "spaceracing_2026",
            "bdevan5_ftg_functional",
        ): "/bdevan5_ftg_functional",
        (
            "spaceracing_2026",
            "disparity_extender_functional",
        ): "/disparity_extender_functional",
        (
            "spaceracing_2026",
            "global_centerline_pure_pursuit",
        ): "/global_centerline_pure_pursuit",
        (
            "vda_rhp_benchmark",
            "vda_rhp_battle_fast2_baseline",
        ): "/wall_following2",
        (
            "vda_rhp_benchmark",
            "vda_rhp_zero_command",
        ): "/vda_rhp_zero_command",
        (
            "vda_rhp_planner",
            "vda_rhp_controller",
        ): "/vda_rhp_controller",
    }
)
_RELAY_NODE_FQN = "/vda_rhp_private_drive_relay"


def _expected_control_roles(manifest: CaseManifest) -> Dict[str, str]:
    """Bind control-node identities from the validated manifest payloads."""
    if not isinstance(manifest, CaseManifest):
        raise TypeError("control role binding requires a CaseManifest")
    controllers = tuple(
        process for process in manifest.processes
        if process.role == "controller"
    )
    if len(controllers) != 1:
        raise ValueError("control role binding requires exactly one controller")
    argv = controllers[0].argv
    payload = tuple(argv[2:4]) if len(argv) >= 4 else ()
    controller_fqn = _CONTROLLER_NODE_FQN_BY_PAYLOAD.get(payload)
    if controller_fqn is None:
        raise ValueError(
            "controller payload has no protected ROS node identity"
        )
    roles = {controller_fqn: "controller"}
    relays = tuple(
        process for process in manifest.processes if process.role == "relay"
    )
    expected_relay_count = 1 if manifest.relay_enabled else 0
    if len(relays) != expected_relay_count:
        raise ValueError("control role binding disagrees with relay_enabled")
    if relays:
        roles[_RELAY_NODE_FQN] = "relay"
    return roles


class RequiredProcessExited(RuntimeError):
    """Raised as soon as a required owned child exits unexpectedly."""


class RunnerTermination(RuntimeError):
    """Controlled unwind requested by a host termination signal."""

    def __init__(self, signum: int) -> None:
        super().__init__("runner received signal {}".format(signum))
        self.signum = signum


class CleanupIncomplete(RuntimeError):
    """Raised when an owned process group cannot be proven absent."""

    def __init__(self, pgids: Sequence[int]) -> None:
        self.pgids = tuple(int(pgid) for pgid in pgids)
        super().__init__(
            "owned process groups remain after cleanup: {}".format(
                ", ".join(str(pgid) for pgid in self.pgids)
            )
        )


class _CollisionObserved(RuntimeError):
    pass


@dataclass(frozen=True)
class CaseResult:
    status: str
    reason: str
    result_path: Path
    evidence_failure: Optional[str] = None


@dataclass(frozen=True)
class RelayGuardEvidence:
    status_generation: int
    graph_generation: int
    ready: bool
    graph_safe: bool


@dataclass
class _OwnedProcess:
    spec: ProcessSpec
    process: Any
    pgid: int
    record: Dict[str, Any]
    group_absent: bool = False
    signal_failed: bool = False


def result_directory(results_root: Path, manifest: CaseManifest) -> Path:
    """Return the stable case hierarchy without touching the filesystem."""
    return (
        Path(results_root)
        / manifest.run_id
        / manifest.method
        / manifest.track
        / "seed_{:03d}".format(manifest.seed)
    )


def _default_process_factory(argv: Sequence[str], name: str, **kwargs: Any) -> Any:
    del name
    return subprocess.Popen(argv, **kwargs)


def _default_process_group_probe(pgid: int) -> bool:
    """Return true only when a zero-signal probe proves the group is absent."""
    try:
        os.killpg(int(pgid), 0)
    except OSError as error:
        return error.errno == errno.ESRCH
    return False


def _command_output(argv: Sequence[str], cwd: Optional[Path] = None) -> str:
    try:
        completed = subprocess.run(
            list(argv),
            cwd=str(cwd) if cwd is not None else None,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
    except (OSError, ValueError):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def sanitize_package_lock(lines: Sequence[str]) -> List[str]:
    """Redact URL user-info from reproducibility evidence deterministically."""
    sanitized = []
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("python package lock entries must be strings")
        sanitized.append(sanitize_credential_urls(line))
    return sanitized


def _sha256_file(path: Optional[Path]) -> str:
    if path is None or not path.is_file():
        return "UNAVAILABLE"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _git_bytes(repository_root: Path, arguments: Sequence[str]) -> bytes:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository_root)] + list(arguments),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise RuntimeError("cannot inspect repository: {}".format(error))
    if completed.returncode != 0:
        raise RuntimeError(
            "git {} failed: {}".format(
                " ".join(arguments),
                completed.stderr.decode("utf-8", errors="replace").strip(),
            )
        )
    return completed.stdout


def discover_repository_root(start: Path) -> Path:
    """Resolve the Git top-level independently of the caller's CWD."""
    output = _git_bytes(Path(start).resolve(), ("rev-parse", "--show-toplevel"))
    value = output.decode("utf-8", errors="strict").strip()
    if not value:
        raise RuntimeError("git repository root is empty")
    return Path(value).resolve()


def resolve_module_origin(
    module_name: str,
    finder: Callable[[str], Any] = importlib.util.find_spec,
) -> str:
    """Return one canonical module-origin identity for runner and wrapper hints."""
    try:
        spec = finder(module_name)
    except (ImportError, ValueError):
        return "UNAVAILABLE"
    origin = getattr(spec, "origin", None)
    if not origin:
        return "UNAVAILABLE"
    return str(Path(origin).expanduser().resolve())


def repository_dirty_sha256(repository_root: Path) -> str:
    """Hash tracked, staged, deleted, and untracked repository state and content."""
    root = Path(repository_root).resolve()
    status = _git_bytes(root, ("status", "--porcelain=v1", "-z", "--untracked-files=all"))
    tracked_diff = _git_bytes(root, ("diff", "--binary", "HEAD"))
    staged_diff = _git_bytes(root, ("diff", "--binary", "--cached", "HEAD"))
    untracked = _git_bytes(
        root, ("ls-files", "--others", "--exclude-standard", "-z")
    ).split(b"\0")

    digest = hashlib.sha256()
    for label, value in (
        (b"status", status),
        (b"tracked", tracked_diff),
        (b"staged", staged_diff),
    ):
        digest.update(label + b"\0" + str(len(value)).encode("ascii") + b"\0")
        digest.update(value)
    for encoded_path in sorted(item for item in untracked if item):
        relative_path = Path(os.fsdecode(encoded_path))
        path = root / relative_path
        digest.update(b"untracked\0" + encoded_path + b"\0")
        if path.is_symlink():
            digest.update(b"symlink\0" + os.fsencode(os.readlink(str(path))))
        elif path.is_file():
            with path.open("rb") as stream:
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
        else:
            digest.update(b"non-file")
        digest.update(b"\0")
    return digest.hexdigest()


def _append_framed_event(events_path: Path, payload_data: Mapping[str, Any]) -> None:
    payload = (json.dumps(dict(payload_data), sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(str(events_path), os.O_WRONLY | os.O_APPEND)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("event append made no progress")
            offset += written
        os.fsync(descriptor)
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def append_monitor_event(events_path: Path, event: str, **details: Any) -> None:
    """Atomically and durably append one event emitted by a monitor child."""
    payload_data = {
        "event": str(event),
        "source": "experiment_status_monitor",
        "time_s": float(details.pop("time_s", time.monotonic())),
    }
    payload_data.update(details)
    _append_framed_event(events_path, payload_data)


def append_relay_event(events_path: Path, event: str, **details: Any) -> None:
    """Atomically append one event emitted by the private relay child."""

    payload_data = {
        "event": str(event),
        "source": "private_drive_relay",
        "time_s": float(details.pop("time_s", time.monotonic())),
    }
    payload_data.update(details)
    _append_framed_event(events_path, payload_data)


def append_external_collision_event(events_path: Path, time_s: float) -> None:
    """Atomically append the collision marker emitted by the ROS monitor child."""
    append_monitor_event(
        events_path,
        _EXTERNAL_COLLISION_EVENT,
        time_s=float(time_s),
    )


def _ackermann_command_is_finite(message: Any) -> bool:
    """Match the offline evaluator's five-field finite command contract."""

    try:
        values = tuple(
            getattr(message.drive, field)
            for field in (
                "steering_angle",
                "steering_angle_velocity",
                "speed",
                "acceleration",
                "jerk",
            )
        )
    except AttributeError:
        return False
    return all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for value in values
    )


class EventCollisionPredicate:
    """Latch a collision from append-only monitor events without rewriting state."""

    def __init__(self, events_path: Path) -> None:
        self._events_path = Path(events_path)
        self._offset = 0
        self._partial = b""
        self._latched = False

    def __call__(self) -> bool:
        if self._latched:
            return True
        if not self._events_path.is_file():
            return False
        with self._events_path.open("rb") as stream:
            stream.seek(self._offset)
            chunk = stream.read()
            self._offset += len(chunk)
        frames = self._partial + chunk
        lines = frames.split(b"\n")
        self._partial = lines.pop()
        for line in lines:
            if not line:
                continue
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if event.get("event") == _EXTERNAL_COLLISION_EVENT:
                self._latched = True
        return self._latched


class RunnerArmEventLatch:
    """Accept only the runner-owned exact arm event from an append-only log."""

    def __init__(self, events_path: Path) -> None:
        self._events_path = Path(events_path)
        self._offset = 0
        self._partial = b""
        self._latched = False

    def __call__(self) -> bool:
        if self._latched:
            return True
        if not self._events_path.is_file():
            return False
        with self._events_path.open("rb") as stream:
            stream.seek(self._offset)
            chunk = stream.read()
            self._offset += len(chunk)
        frames = self._partial + chunk
        lines = frames.split(b"\n")
        self._partial = lines.pop()
        for line in lines:
            if not line:
                continue
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if (
                isinstance(event, Mapping)
                and set(event) == {"event", "time_s"}
                and event.get("event") == "benchmark_run_arm"
                and isinstance(event.get("time_s"), (int, float))
                and not isinstance(event.get("time_s"), bool)
                and math.isfinite(float(event["time_s"]))
            ):
                self._latched = True
        return self._latched


class StatusTransitionFilter:
    """Retain the first status ACK and only safety-relevant transitions."""

    def __init__(self) -> None:
        self._previous: Optional[Tuple[bool, int, int]] = None

    def observe(
        self,
        collision: bool,
        collision_count: int,
        reset_count: int,
        sim_step: int,
        sim_time_s: float,
        wall_elapsed_s: float,
        real_time_factor: float,
    ) -> Optional[Dict[str, Any]]:
        current = (bool(collision), int(collision_count), int(reset_count))
        if min(current[1:]) < 0:
            raise ValueError("status counters must be non-negative")
        if not isinstance(sim_step, int) or isinstance(sim_step, bool) or sim_step < 0:
            raise ValueError("status sim_step must be a non-negative integer")
        timing = (
            float(sim_time_s),
            float(wall_elapsed_s),
            float(real_time_factor),
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in timing):
            raise ValueError("status timing values must be finite and non-negative")
        if self._previous == current:
            return None
        first = self._previous is None
        self._previous = current
        return {
            "collision": current[0],
            "collision_count": current[1],
            "reset_count": current[2],
            "sim_step": int(sim_step),
            "sim_time_s": timing[0],
            "wall_elapsed_s": timing[1],
            "real_time_factor": timing[2],
            "first_valid_ack": first,
        }


class GraphTransitionFilter:
    """Retain the first graph sample and subsequent state changes only."""

    def __init__(self) -> None:
        self._previous_json: Optional[str] = None

    def observe(self, sample: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(sample, Mapping):
            raise TypeError("graph sample must be a mapping")
        if not all(isinstance(key, str) for key in sample):
            raise TypeError("graph sample keys must be strings")
        try:
            current_json = json.dumps(
                dict(sample),
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError) as error:
            raise ValueError("graph sample must contain finite JSON values") from error
        current = json.loads(current_json)
        if self._previous_json == current_json:
            return None
        self._previous_json = current_json
        return current


class PrivateDriveRelayIO:
    """Dependency-injected private-topic relay with observable readiness."""

    def __init__(
        self,
        node: Any,
        message_type: Any,
        input_topic: str,
        output_topic: str,
        ready_callback: Callable[[], None],
        armed_callback: Optional[Callable[[], None]] = None,
        gated: bool = False,
    ) -> None:
        for name, topic in (
            ("input_topic", input_topic),
            ("output_topic", output_topic),
        ):
            if not isinstance(topic, str) or not topic.startswith("/") or topic == "/drive":
                raise ValueError("{} must be a private absolute topic".format(name))
        if input_topic == output_topic:
            raise ValueError("relay input and output topics must differ")
        if not callable(ready_callback):
            raise TypeError("ready_callback must be callable")
        if armed_callback is not None and not callable(armed_callback):
            raise TypeError("armed_callback must be callable")
        if not isinstance(gated, bool):
            raise TypeError("gated must be bool")
        self._armed_callback = armed_callback or (lambda: None)
        self._arm_requested = not gated
        self._armed = not gated
        self._latest_message: Optional[Any] = None
        self.publisher = node.create_publisher(message_type, output_topic, 10)
        self.subscription = node.create_subscription(
            message_type, input_topic, self.forward, 10
        )
        ready_callback()

    def forward(self, message: Any) -> None:
        self._latest_message = message
        if not _ackermann_command_is_finite(message):
            return
        if self._arm_requested and not self._armed:
            self._armed = True
            self._armed_callback()
        if self._armed:
            self.publisher.publish(message)

    def request_arm(self) -> bool:
        """Arm once and immediately forward the newest finite native command."""

        self._arm_requested = True
        if self._armed:
            return True
        if not _ackermann_command_is_finite(self._latest_message):
            return False
        self._armed = True
        self._armed_callback()
        self.publisher.publish(self._latest_message)
        return True

    @property
    def armed(self) -> bool:
        return self._armed


class MonitorEvidence:
    """Incrementally consume monitor evidence and expose fail-closed probes."""

    def __init__(
        self,
        events_path: Path,
        expected_control_roles: Optional[Mapping[str, str]] = None,
        trusted_non_control_roles: Optional[Mapping[str, str]] = None,
        required_topics: Optional[Sequence[str]] = None,
    ) -> None:
        self._events_path = Path(events_path)
        raw_expected_roles = (
            {} if expected_control_roles is None else expected_control_roles
        )
        if not isinstance(raw_expected_roles, Mapping):
            raise TypeError("expected_control_roles must be a mapping")
        self._expected_control_roles = {}
        for node_name, role in raw_expected_roles.items():
            if (
                not isinstance(node_name, str)
                or not node_name.startswith("/")
                or node_name == "/"
                or role not in {"controller", "relay"}
            ):
                raise ValueError("expected_control_roles is invalid")
            self._expected_control_roles[node_name] = role
        self._trusted_contract_supplied = trusted_non_control_roles is not None
        raw_trusted_roles = trusted_non_control_roles or {}
        if not isinstance(raw_trusted_roles, Mapping):
            raise TypeError("trusted_non_control_roles must be a mapping")
        self._trusted_non_control_roles = {}
        for node_name, role in raw_trusted_roles.items():
            if (
                not isinstance(node_name, str)
                or not node_name.startswith("/")
                or node_name == "/"
                or node_name.endswith("/")
                or "//" in node_name
                or any(character.isspace() for character in node_name)
                or role not in {
                    "simulator",
                    "evaluator",
                    "infrastructure",
                }
                or node_name in self._expected_control_roles
            ):
                raise ValueError("trusted_non_control_roles is invalid")
            self._trusted_non_control_roles[node_name] = role
        raw_required_topics = () if required_topics is None else required_topics
        if (
            not isinstance(raw_required_topics, (list, tuple))
            or any(
                not isinstance(topic, str)
                or not topic.startswith("/")
                or topic == "/"
                for topic in raw_required_topics
            )
            or len(set(raw_required_topics)) != len(raw_required_topics)
        ):
            raise ValueError("required_topics is invalid")
        self._required_topics = tuple(raw_required_topics)
        self._offset = 0
        self._partial = b""
        self._status_received = False
        self._planner_command_received = False
        self._benchmark_started_at_s: Optional[float] = None
        self._collision_latched = False
        self._relay_ready = False
        self._recorder_topics_ready = False
        self._relay_guard_evidence: List[RelayGuardEvidence] = []
        self._graph_snapshot_generation = 0
        self._graph_snapshot_safety: List[Tuple[int, bool, bool]] = []
        self._graph_availability = {
            "scan_publisher": False,
            "odom_publisher": False,
            "status_publisher": False,
            "planner_output_publisher": False,
            "forbidden_drive_publisher": True,
        }
        self._graph_verdict: Optional[GraphVerdict] = None

    def _invalidate_graph_snapshot(self) -> None:
        self._graph_availability = {
            "scan_publisher": False,
            "odom_publisher": False,
            "status_publisher": False,
            "planner_output_publisher": False,
            "forbidden_drive_publisher": True,
        }
        self._graph_verdict = None
        self._recorder_topics_ready = False
        # A command acknowledgement is only meaningful for the graph epoch in
        # which it was observed.  Require a fresh sample after every graph
        # transition (including malformed/unsafe snapshots) so a recovered
        # graph cannot resurrect a stale controller command.
        self._planner_command_received = False

    def _consume_graph_snapshot(self, event: Mapping[str, Any]) -> None:
        self._graph_snapshot_generation += 1
        self._invalidate_graph_snapshot()
        envelope_fields = {"event", "source", "time_s"}
        evidence_fields = {
            "schema_version",
            "availability",
            "graph_verdict",
        }
        if set(event) != envelope_fields | evidence_fields:
            return
        if (
            event.get("event") != "experiment_graph_snapshot"
            or event.get("source") != "experiment_status_monitor"
            or not isinstance(event.get("time_s"), (int, float))
            or isinstance(event.get("time_s"), bool)
            or not math.isfinite(float(event["time_s"]))
        ):
            return
        if type(event.get("schema_version")) is not int:
            return
        if event["schema_version"] != 1:
            return
        availability = event.get("availability")
        if not isinstance(availability, Mapping):
            return
        if set(availability) != set(self._graph_availability):
            return
        if not all(type(value) is bool for value in availability.values()):
            return
        try:
            verdict = GraphVerdict.from_dict(event.get("graph_verdict"))
        except (TypeError, ValueError):
            return
        required_counts = dict(verdict.required_role_counts)
        if required_counts not in (
            {"controller": 1, "relay": 0},
            {"controller": 1, "relay": 1},
        ):
            return
        if self._expected_control_roles:
            expected_for_stage = {
                node_name: role
                for node_name, role in self._expected_control_roles.items()
                if role == "controller" or required_counts["relay"] == 1
            }
            if dict(verdict.expected_control_roles) != expected_for_stage:
                return
        if self._trusted_contract_supplied:
            observed_trusted_roles = dict(verdict.trusted_non_control_roles)
            allowed_trusted_roles = (self._trusted_non_control_roles,)
            if self._trusted_non_control_roles == dict(
                _MONITOR_TRUSTED_NON_CONTROL_ROLES
            ):
                allowed_trusted_roles += (
                    dict(_PRE_RECORDER_TRUSTED_NON_CONTROL_ROLES),
                )
            if observed_trusted_roles not in allowed_trusted_roles:
                return
        self._graph_availability = dict(availability)
        self._graph_verdict = verdict
        self._recorder_topics_ready = _recorder_has_required_subscriptions(
            verdict,
            self._required_topics,
        )
        if (
            required_counts == {"controller": 1, "relay": 0}
            and not self._controller_ready()
        ):
            self._planner_command_received = False

    def _typed_graph_accepted(self) -> bool:
        return (
            self._graph_verdict is not None
            and dict(self._graph_verdict.required_role_counts)
            == {"controller": 1, "relay": 0}
            and self._graph_verdict.accepted
        )

    def _controller_ready(self) -> bool:
        return (
            self._graph_availability["planner_output_publisher"]
            and self._typed_graph_accepted()
        )

    def _graph_safe(self) -> bool:
        return (
            self._graph_availability["scan_publisher"]
            and self._graph_availability["odom_publisher"]
            and self._graph_availability["status_publisher"]
            and self._controller_ready()
            and self._recorder_topics_ready
            and not self._graph_availability["forbidden_drive_publisher"]
        )

    def _post_relay_graph_safe(self) -> bool:
        verdict = self._graph_verdict
        if (
            verdict is None
            or dict(verdict.required_role_counts)
            != {"controller": 1, "relay": 1}
        ):
            return False
        process_roles = {
            node.node_name: node.role
            for node in verdict.inspected_nodes
            if node.role != "unassigned"
        }
        node_infos = {
            node.node_name: {
                "subscriptions": node.subscriptions,
                "publishers": node.publishers,
            }
            for node in verdict.inspected_nodes
        }
        try:
            revalidated = validate_controller_graph(
                process_roles,
                node_infos,
                required_role_counts={"controller": 1, "relay": 1},
                expected_control_roles=(
                    self._expected_control_roles
                    or dict(verdict.expected_control_roles)
                ),
                trusted_non_control_roles=(
                    self._trusted_non_control_roles
                    if self._trusted_contract_supplied
                    else dict(verdict.trusted_non_control_roles)
                ),
                observation_errors=verdict.observation_errors,
            )
        except (TypeError, ValueError):
            return False
        return (
            self._graph_availability["scan_publisher"]
            and self._graph_availability["odom_publisher"]
            and self._graph_availability["status_publisher"]
            and self._graph_availability["planner_output_publisher"]
            and self._recorder_topics_ready
            and not self._graph_availability["forbidden_drive_publisher"]
            and revalidated.accepted
        )

    def _refresh(self) -> None:
        if not self._events_path.is_file():
            return
        with self._events_path.open("rb") as stream:
            stream.seek(self._offset)
            chunk = stream.read()
            self._offset += len(chunk)
        frames = self._partial + chunk
        lines = frames.split(b"\n")
        self._partial = lines.pop()
        for line in lines:
            if not line:
                continue
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            kind = event.get("event")
            if kind == "experiment_status_sample":
                timing = (
                    event.get("sim_time_s"),
                    event.get("wall_elapsed_s"),
                    event.get("real_time_factor"),
                )
                counters = (
                    event.get("collision_count"),
                    event.get("reset_count"),
                    event.get("sim_step"),
                )
                if (
                    not isinstance(event.get("collision"), bool)
                    or not all(
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and value >= 0
                        for value in counters
                    )
                    or not all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                        and float(value) >= 0.0
                        for value in timing
                    )
                ):
                    continue
                self._status_received = True
                collision_count = event["collision_count"]
                reset_count = event["reset_count"]
                if (
                    event.get("collision") is True
                    or isinstance(collision_count, int) and collision_count > 0
                    or isinstance(reset_count, int) and reset_count > 0
                ):
                    self._collision_latched = True
            elif kind == _EXTERNAL_COLLISION_EVENT:
                self._collision_latched = True
            elif kind == "planner_command_sample":
                expected_fields = {
                    "event",
                    "source",
                    "time_s",
                    "finite",
                    "status_generation",
                    "graph_generation",
                }
                timing = event.get("time_s")
                generations = (
                    event.get("status_generation"),
                    event.get("graph_generation"),
                )
                if (
                    set(event) == expected_fields
                    and event.get("source") == "experiment_status_monitor"
                    and isinstance(timing, (int, float))
                    and not isinstance(timing, bool)
                    and math.isfinite(float(timing))
                    and all(
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and value > 0
                        for value in generations
                    )
                    and event.get("finite") is True
                ):
                    self._planner_command_received = True
            elif kind == "benchmark_run_started":
                expected_fields = {
                    "event",
                    "source",
                    "time_s",
                    "status_generation",
                    "graph_generation",
                    "sim_step",
                    "sim_time_s",
                    "wall_elapsed_s",
                }
                timing = (
                    event.get("time_s"),
                    event.get("sim_time_s"),
                    event.get("wall_elapsed_s"),
                )
                generations = (
                    event.get("status_generation"),
                    event.get("graph_generation"),
                )
                if (
                    set(event) == expected_fields
                    and event.get("source") == "experiment_status_monitor"
                    and event.get("sim_step") == 1
                    and all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                        and float(value) >= 0.0
                        for value in timing
                    )
                    and all(
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and value > 0
                        for value in generations
                    )
                ):
                    self._benchmark_started_at_s = float(event["time_s"])
            elif kind == "experiment_graph_snapshot":
                self._consume_graph_snapshot(event)
                self._graph_snapshot_safety.append(
                    (
                        self._graph_snapshot_generation,
                        self._graph_safe(),
                        self._post_relay_graph_safe(),
                    )
                )
            elif kind == "relay_guard_evidence":
                status_generation = event.get("status_generation")
                graph_generation = event.get("graph_generation")
                ready = event.get("ready")
                graph_safe = event.get("graph_safe")
                if (
                    isinstance(status_generation, int)
                    and not isinstance(status_generation, bool)
                    and status_generation > 0
                    and isinstance(graph_generation, int)
                    and not isinstance(graph_generation, bool)
                    and graph_generation > 0
                    and isinstance(ready, bool)
                    and isinstance(graph_safe, bool)
                ):
                    self._relay_guard_evidence.append(
                        RelayGuardEvidence(
                            status_generation=status_generation,
                            graph_generation=graph_generation,
                            ready=ready and self._status_received,
                            graph_safe=graph_safe and self._graph_safe(),
                        )
                    )
            elif kind == "relay_ready":
                self._relay_ready = True

    def status_received(self) -> bool:
        self._refresh()
        return self._status_received

    def collision_observed(self) -> bool:
        self._refresh()
        return self._collision_latched

    def relay_guard_ready(self) -> bool:
        self._refresh()
        return self._status_received

    def drain_relay_guard_evidence(self) -> Tuple[RelayGuardEvidence, ...]:
        """Return every currently queued post-guard sample in file order."""
        self._refresh()
        evidence = tuple(self._relay_guard_evidence)
        self._relay_guard_evidence.clear()
        return evidence

    def begin_relay_guard(self) -> Optional[RelayGuardEvidence]:
        """Discard pre-guard samples while retaining their newest state."""
        self._refresh()
        if not self._relay_guard_evidence:
            return None
        baseline = self._relay_guard_evidence[-1]
        self._relay_guard_evidence.clear()
        return baseline

    def simulator_ready(self) -> bool:
        self._refresh()
        return (
            self._status_received
            and self._graph_availability["scan_publisher"]
            and self._graph_availability["odom_publisher"]
            and self._graph_availability["status_publisher"]
        )

    def controller_ready(self) -> bool:
        self._refresh()
        return self._controller_ready() and self._planner_command_received

    def graph_safe(self) -> bool:
        self._refresh()
        return self._graph_safe()

    def recorder_ready(self) -> bool:
        self._refresh()
        return self._recorder_topics_ready

    def graph_snapshot_generation(self) -> int:
        self._refresh()
        return self._graph_snapshot_generation

    def post_relay_graph_safe(self, after_generation: int) -> bool:
        if (
            not isinstance(after_generation, int)
            or isinstance(after_generation, bool)
            or after_generation < 0
        ):
            raise ValueError(
                "post-relay graph baseline must be a non-negative integer"
            )
        self._refresh()
        return (
            self._graph_snapshot_generation > after_generation
            and self._post_relay_graph_safe()
        )

    def runtime_graph_safe(self, after_generation: int) -> bool:
        """Latch every typed graph transition after the running baseline."""
        if (
            not isinstance(after_generation, int)
            or isinstance(after_generation, bool)
            or after_generation < 0
        ):
            raise ValueError(
                "runtime graph baseline must be a non-negative integer"
            )
        if not self._expected_control_roles:
            return False
        self._refresh()
        relay_expected = any(
            role == "relay" for role in self._expected_control_roles.values()
        )
        current_safe = (
            self._post_relay_graph_safe()
            if relay_expected
            else self._graph_safe()
        )
        stage_index = 2 if relay_expected else 1
        return current_safe and all(
            record[stage_index]
            for record in self._graph_snapshot_safety
            if record[0] > after_generation
        )

    def relay_ready(self) -> bool:
        self._refresh()
        return self._relay_ready

    def benchmark_started_at_s(self) -> Optional[float]:
        self._refresh()
        return self._benchmark_started_at_s


class ProductionStartupProbe:
    """Map each lifecycle role to observable runtime evidence."""

    def __init__(self, evidence: MonitorEvidence) -> None:
        self._evidence = evidence

    def __call__(self, spec: ProcessSpec, case_directory: Path) -> bool:
        if spec.role == "simulator":
            return self._evidence.simulator_ready()
        if spec.role == "controller":
            return self._evidence.controller_ready()
        if spec.role == "evaluator" and spec.name == "monitor":
            return self._evidence.status_received()
        if spec.role == "infrastructure" and spec.name == "recorder":
            recording = Path(case_directory) / "bag/recording"
            storage_ready = any(
                path.is_file()
                for pattern in ("metadata.yaml", "*.db3", "*.mcap")
                for path in recording.glob(pattern)
            )
            return storage_ready and self._evidence.recorder_ready()
        if spec.role == "relay":
            return self._evidence.relay_ready()
        return False


def _validate_provenance(provenance: Mapping[str, Any]) -> None:
    missing = REQUIRED_PROVENANCE - set(provenance)
    if missing:
        raise ValueError(
            "provenance collector omitted required keys: {}".format(sorted(missing))
        )
    for key in (
        "repository_commit",
        "dirty_diff_sha256",
        "host",
        "kernel",
        "f1tenth_gym_path",
        "f1tenth_gym_commit",
        "track_sha256",
        "cpu_governor",
    ):
        value = provenance[key]
        if not isinstance(value, str) or not value.strip() or value == "UNAVAILABLE":
            raise ValueError("{} provenance is unavailable".format(key))
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", provenance["repository_commit"]):
        raise ValueError("repository_commit provenance must be a Git digest")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", provenance["dirty_diff_sha256"]):
        raise ValueError("dirty_diff_sha256 provenance must be a SHA256 digest")
    package_lock = provenance["python_package_lock"]
    if (
        not isinstance(package_lock, (list, tuple))
        or not package_lock
        or not all(isinstance(item, str) and item for item in package_lock)
    ):
        raise ValueError("python_package_lock provenance must be a non-empty list")
    if any(contains_credential_url(item) for item in package_lock):
        raise ValueError(
            "python_package_lock provenance contains a credential-bearing URL"
        )
    if contains_credential_url(provenance["f1tenth_gym_path"]):
        raise ValueError(
            "f1tenth_gym_path provenance contains a credential-bearing URL"
        )
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", provenance["f1tenth_gym_commit"]):
        raise ValueError("f1tenth_gym_commit provenance must be a Git digest")
    track_hash = provenance["track_sha256"]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", track_hash):
        raise ValueError("track_sha256 provenance must be a SHA256 digest")
    track_assets = provenance["track_assets"]
    if not isinstance(track_assets, Mapping) or set(track_assets) != {
        "map_yaml",
        "map_image",
        "centerline_csv",
    }:
        raise ValueError("track_assets provenance must contain every track asset")
    for name, record in track_assets.items():
        if (
            not isinstance(record, Mapping)
            or not isinstance(record.get("path"), str)
            or not record["path"]
            or not isinstance(record.get("sha256"), str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", record["sha256"]) is None
        ):
            raise ValueError("track_assets provenance is invalid for {}".format(name))
        if contains_credential_url(record["path"]):
            raise ValueError(
                "track_assets provenance contains a credential-bearing URL"
            )


def collect_cpu_governor(cpu_root: Path = Path("/sys/devices/system/cpu")) -> str:
    """Capture every Linux CPU policy governor in deterministic order."""
    root = Path(cpu_root)
    paths = set(root.glob("cpu[0-9]*/cpufreq/scaling_governor"))
    paths.update(root.glob("cpufreq/policy*/scaling_governor"))
    values = []
    for path in sorted(paths):
        try:
            governor = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if governor:
            relative_parts = path.relative_to(root).parts
            label = (
                relative_parts[0]
                if relative_parts[0].startswith("cpu")
                and relative_parts[0] != "cpufreq"
                else relative_parts[1]
            )
            values.append("{}={}".format(label, governor))
    return ",".join(values) if values else "UNAVAILABLE"


@dataclass(frozen=True)
class BoundAsset:
    """One canonical regular-file path and its construction-time digest."""

    path: Path
    sha256: str


@dataclass(frozen=True)
class BoundTrackAssets:
    """Single-source asset paths and digests shared by runtime evidence."""

    map_yaml: BoundAsset
    map_image: BoundAsset
    centerline_csv: BoundAsset
    track_sha256: str

    def provenance_records(self) -> Dict[str, Dict[str, str]]:
        records = {}
        for name in ("map_yaml", "map_image", "centerline_csv"):
            asset = getattr(self, name)
            records[name] = {
                "path": str(asset.path),
                "sha256": asset.sha256,
            }
        return records


@dataclass(frozen=True)
class BoundVehicleContract:
    """Hash-bound semantic vehicle authority reused by the whole case."""

    path: Path
    sha256: str
    contract: VehicleContract

    def evidence_record(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "contract": self.contract.to_dict(),
        }


def bind_vehicle_contract(extra: Mapping[str, Any]) -> BoundVehicleContract:
    """Load the manifest-bound contract before any case process can start."""

    if not isinstance(extra, Mapping):
        raise TypeError("vehicle contract binding must be a mapping")
    raw_path = extra.get("vehicle_contract_path")
    digest = extra.get("vehicle_contract_sha256")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("vehicle_contract_path is unavailable")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        raise ValueError("vehicle_contract_path must be absolute")
    if path.is_symlink() or not path.is_file():
        raise ValueError("vehicle contract must be an existing regular file")
    path = path.resolve()
    if (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise ValueError(
            "vehicle_contract_sha256 must be 64 lowercase hex digits"
        )
    contract = load_vehicle_contract(path, expected_sha256=digest)
    return BoundVehicleContract(
        path=path,
        sha256=digest,
        contract=contract,
    )


def verify_bound_vehicle_contract(bound: BoundVehicleContract) -> None:
    """Recheck file identity and semantics without replacing the bound object."""

    if not isinstance(bound, BoundVehicleContract):
        raise TypeError("bound vehicle contract has an invalid type")
    if (
        bound.path.is_symlink()
        or not bound.path.is_file()
        or _sha256_file(bound.path) != bound.sha256
    ):
        raise ValueError("vehicle contract changed after binding")
    observed = load_vehicle_contract(
        bound.path, expected_sha256=bound.sha256
    )
    expected = validate_vehicle_contract(bound.contract)
    if not expected.semantically_equal(observed):
        raise ValueError("vehicle contract semantics changed after binding")


def _absolute_track_path(extra: Mapping[str, Any], name: str) -> Path:
    value = extra.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError("{} track asset path is unavailable".format(name))
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("{} track asset path must be absolute".format(name))
    return path.resolve()


def _read_regular_track_asset(path: Path, name: str) -> bytes:
    if not path.is_file():
        raise ValueError(
            "{} track asset must be an existing regular file: {}".format(
                name, path
            )
        )
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError("{} track asset cannot be read: {}".format(name, error))


def _load_map_metadata(path: Path) -> Tuple[Mapping[str, Any], bytes]:
    contents = _read_regular_track_asset(path, "map_yaml")
    try:
        metadata = yaml.safe_load(contents.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError("map YAML track asset is invalid: {}".format(error))
    image = metadata.get("image") if isinstance(metadata, Mapping) else None
    if not isinstance(image, str) or not image.strip():
        raise ValueError("map YAML image must be a non-empty string")
    return metadata, contents


def bind_track_assets(extra: Mapping[str, Any]) -> BoundTrackAssets:
    """Resolve, validate, and hash one explicit production track contract."""
    if not isinstance(extra, Mapping):
        raise TypeError("track asset contract must be a mapping")
    map_base = _absolute_track_path(extra, "map_base")
    map_yaml = _absolute_track_path(extra, "map_yaml")
    explicit_map_image = _absolute_track_path(extra, "map_image")
    centerline = _absolute_track_path(extra, "centerline_csv")
    expected_map_yaml = Path(str(map_base) + ".yaml").resolve()
    if map_yaml != expected_map_yaml:
        raise ValueError("map_yaml track asset must match map_base")

    metadata, map_yaml_bytes = _load_map_metadata(map_yaml)
    image_reference = Path(str(metadata["image"])).expanduser()
    if not image_reference.is_absolute():
        image_reference = map_yaml.parent / image_reference
    yaml_map_image = image_reference.resolve()
    if explicit_map_image != yaml_map_image:
        raise ValueError("map_image must exactly match the map YAML image")

    map_image_bytes = _read_regular_track_asset(explicit_map_image, "map_image")
    centerline_bytes = _read_regular_track_asset(centerline, "centerline_csv")
    records = {
        "map_yaml": BoundAsset(
            map_yaml, hashlib.sha256(map_yaml_bytes).hexdigest()
        ),
        "map_image": BoundAsset(
            explicit_map_image, hashlib.sha256(map_image_bytes).hexdigest()
        ),
        "centerline_csv": BoundAsset(
            centerline, hashlib.sha256(centerline_bytes).hexdigest()
        ),
    }
    content_hashes = {
        name: record.sha256 for name, record in records.items()
    }
    canonical = json.dumps(
        content_hashes, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return BoundTrackAssets(
        map_yaml=records["map_yaml"],
        map_image=records["map_image"],
        centerline_csv=records["centerline_csv"],
        track_sha256=hashlib.sha256(canonical).hexdigest(),
    )


def verify_bound_track_assets(bound: BoundTrackAssets) -> None:
    """Recheck frozen file hashes without reparsing or replacing the record."""
    if not isinstance(bound, BoundTrackAssets):
        raise TypeError("bound track assets have an invalid type")
    for name in ("map_yaml", "map_image", "centerline_csv"):
        asset = getattr(bound, name)
        if not asset.path.is_file() or _sha256_file(asset.path) != asset.sha256:
            raise ValueError("track asset {} changed after binding".format(name))


def collect_track_assets(source: Any) -> Tuple[Dict[str, Any], str]:
    """Serialize one bound track record, binding an explicit mapping if needed."""
    bound = source if isinstance(source, BoundTrackAssets) else bind_track_assets(source)
    return bound.provenance_records(), bound.track_sha256


def validate_provenance_hints(
    provenance: Mapping[str, Any], environment: Mapping[str, str]
) -> None:
    """Treat wrapper exports as assertions, never as provenance authorities."""
    hint_mapping = {
        "VDA_RHP_REPOSITORY_COMMIT": "repository_commit",
        "VDA_RHP_DIRTY_DIFF_SHA256": "dirty_diff_sha256",
        "VDA_RHP_HOST_OS": "host",
        "VDA_RHP_KERNEL": "kernel",
        "VDA_RHP_F1TENTH_GYM_PATH": "f1tenth_gym_path",
        "VDA_RHP_F1TENTH_GYM_COMMIT": "f1tenth_gym_commit",
        "VDA_RHP_TRACK_SHA256": "track_sha256",
        "VDA_RHP_CPU_GOVERNOR": "cpu_governor",
    }
    for environment_name, provenance_name in hint_mapping.items():
        hint = environment.get(environment_name)
        if hint is not None and contains_credential_url(hint):
            raise ValueError("provenance hint contains a credential-bearing URL")
        if hint is not None and hint != provenance.get(provenance_name):
            raise ValueError(
                "provenance hint disagrees with {}".format(provenance_name)
            )
    package_hint = environment.get("VDA_RHP_PYTHON_LOCK")
    if package_hint is not None:
        if contains_credential_url(package_hint):
            raise ValueError("provenance hint contains a credential-bearing URL")
        expected = list(provenance.get("python_package_lock", ()))
        if package_hint.splitlines() != expected:
            raise ValueError("provenance hint disagrees with python_package_lock")


def run_with_signal_handlers(
    runner: "CaseRunner", signal_api: Any = signal
) -> CaseResult:
    """Convert TERM/HUP into an exception so CaseRunner finally can clean up."""
    watched = (signal_api.SIGTERM, signal_api.SIGHUP, signal_api.SIGINT)
    previous = {}

    def terminate(signum: int, frame: Any) -> None:
        del frame
        runner.request_termination(signum)

    try:
        for signum in watched:
            previous[signum] = signal_api.signal(signum, terminate)
        return runner.run()
    finally:
        for signum, handler in previous.items():
            signal_api.signal(signum, handler)


class CaseRunner:
    """Prepare, launch, guard, observe, and clean one immutable case."""

    def __init__(
        self,
        manifest: CaseManifest,
        results_root: Path,
        repository_root: Path,
        process_factory: Callable[..., Any] = _default_process_factory,
        signal_process_group: Callable[[int, int], None] = os.killpg,
        process_group_probe: Callable[[int], bool] = _default_process_group_probe,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        readiness_predicate: Optional[Callable[[], bool]] = None,
        graph_predicate: Optional[Callable[[], bool]] = None,
        relay_guard_evidence: Optional[
            Callable[[], Sequence[RelayGuardEvidence]]
        ] = None,
        collision_predicate: Optional[Callable[[], bool]] = None,
        startup_probe: Optional[Callable[[ProcessSpec, Path], bool]] = None,
        provenance_collector: Optional[Callable[[], Mapping[str, Any]]] = None,
        recorder_spec: Optional[ProcessSpec] = None,
        monitor_spec: Optional[ProcessSpec] = None,
        sample_period_s: float = 0.1,
        parent_environment: Optional[Mapping[str, str]] = None,
        relay_guard_baseline: Optional[
            Callable[[], Optional[RelayGuardEvidence]]
        ] = None,
        post_relay_graph_baseline: Optional[Callable[[], int]] = None,
        post_relay_graph_predicate: Optional[Callable[[int], bool]] = None,
        runtime_graph_baseline: Optional[Callable[[], int]] = None,
        runtime_graph_predicate: Optional[Callable[[int], bool]] = None,
        config_path_resolver: Callable[[str], Path] = resolve_config_path,
        method_topic_profile: Optional[Mapping[str, str]] = None,
        bound_track_assets: Optional[BoundTrackAssets] = None,
        bound_vehicle_contract: Optional[BoundVehicleContract] = None,
        expected_runtime_config_sha256: Optional[Mapping[str, str]] = None,
        evidence_finalizer: Optional[Callable[[Any], Any]] = None,
        benchmark_start_time: Optional[Callable[[], Optional[float]]] = None,
    ) -> None:
        if not isinstance(sample_period_s, (int, float)) or isinstance(
            sample_period_s, bool
        ):
            raise TypeError("sample_period_s must be a number")
        resolved_sample_period = float(sample_period_s)
        if not math.isfinite(resolved_sample_period) or resolved_sample_period <= 0.0:
            raise ValueError("sample_period_s must be finite and positive")
        if (relay_guard_evidence is None) != (relay_guard_baseline is None):
            raise ValueError(
                "relay guard evidence and guard-entry baseline must be configured together"
            )
        if (post_relay_graph_baseline is None) != (
            post_relay_graph_predicate is None
        ):
            raise ValueError(
                "post-relay graph baseline and predicate must be configured together"
            )
        if (runtime_graph_baseline is None) != (
            runtime_graph_predicate is None
        ):
            raise ValueError(
                "runtime graph baseline and predicate must be configured together"
            )
        for name, callback in (
            ("post_relay_graph_baseline", post_relay_graph_baseline),
            ("post_relay_graph_predicate", post_relay_graph_predicate),
            ("runtime_graph_baseline", runtime_graph_baseline),
            ("runtime_graph_predicate", runtime_graph_predicate),
        ):
            if callback is not None and not callable(callback):
                raise TypeError("{} must be callable".format(name))
        self.manifest = manifest
        self.results_root = Path(results_root).expanduser().resolve()
        self.repository_root = Path(repository_root).expanduser().resolve()
        self._process_factory = process_factory
        self._signal_process_group = signal_process_group
        self._process_group_probe = process_group_probe
        self._clock = clock
        self._sleeper = sleeper
        self._readiness_predicate = readiness_predicate
        self._graph_predicate = graph_predicate
        self._relay_guard_evidence = relay_guard_evidence
        self._relay_guard_baseline = relay_guard_baseline
        self._post_relay_graph_baseline = post_relay_graph_baseline
        self._post_relay_graph_predicate = post_relay_graph_predicate
        self._runtime_graph_baseline = runtime_graph_baseline
        self._runtime_graph_predicate = runtime_graph_predicate
        self._provenance_collector = provenance_collector or self._collect_provenance
        self._sample_period_s = resolved_sample_period
        inherited_environment = (
            os.environ if parent_environment is None else parent_environment
        )
        self._parent_environment = dict(inherited_environment)
        self.case_directory: Optional[Path] = None
        self._prepared = False
        self._cleaned = False
        self._spawn_in_progress = False
        self._cleanup_in_progress = False
        self._pending_termination: Optional[int] = None
        self._cleanup_evidence_failures: List[Dict[str, str]] = []
        self._process_records: List[Dict[str, Any]] = []
        self._owned: List[_OwnedProcess] = []
        self._environments: Dict[str, Dict[str, str]] = {}
        self._environment_evidence: Dict[str, Dict[str, str]] = {}
        self._prepared_input_sha256: Dict[str, str] = {}
        self._stdout_stream: Optional[Any] = None
        self._stderr_stream: Optional[Any] = None
        if evidence_finalizer is not None and not callable(evidence_finalizer):
            raise TypeError("evidence_finalizer must be callable")
        self._evidence_finalizer = evidence_finalizer
        if benchmark_start_time is not None and not callable(benchmark_start_time):
            raise TypeError("benchmark_start_time must be callable")
        self._benchmark_start_time = benchmark_start_time
        if (
            self.manifest.extra.get("benchmark_hold_until_command") is True
            and self._benchmark_start_time is None
        ):
            raise ValueError(
                "held benchmark requires a typed benchmark start callback"
            )
        self._cleanup_proof: Optional[Any] = None
        self._cleanup_started_persisted = False
        self._recorder_sigint_sent = False
        self._primary_error_pending = False

        if not callable(config_path_resolver):
            raise TypeError("config_path_resolver must be callable")
        self._runtime_config_paths = {}
        self._runtime_config_sha256 = {}
        for name in ("rosbag_qos.yaml", "bag_topics.yaml", "gates.yaml"):
            path = Path(config_path_resolver(name)).expanduser()
            if not path.is_absolute():
                raise ValueError(
                    "benchmark runtime config path must be absolute: {}".format(path)
                )
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    "benchmark runtime config is unavailable: {}".format(path)
                )
            self._runtime_config_paths[name] = path
            self._runtime_config_sha256[name] = _sha256_file(path)
        if expected_runtime_config_sha256 is not None:
            if not isinstance(expected_runtime_config_sha256, Mapping):
                raise TypeError(
                    "expected_runtime_config_sha256 must be a mapping"
                )
            if set(expected_runtime_config_sha256) != set(
                self._runtime_config_sha256
            ):
                raise ValueError(
                    "expected runtime config digests must cover every config"
                )
            for name, digest in expected_runtime_config_sha256.items():
                if digest != self._runtime_config_sha256[name]:
                    raise ValueError(
                        "runtime config {} changed after binding".format(name)
                    )
        if method_topic_profile is None:
            method_topic_profile = load_method_topic_profile(
                manifest.method,
                config_path=self._runtime_config_paths["bag_topics.yaml"],
                expected_sha256=self._runtime_config_sha256["bag_topics.yaml"],
            )
        if not isinstance(method_topic_profile, Mapping) or not method_topic_profile:
            raise ValueError("method_topic_profile must be a non-empty mapping")
        self._method_topic_profile = dict(method_topic_profile)
        for topic, type_name in self._method_topic_profile.items():
            if (
                not isinstance(topic, str)
                or not topic.startswith("/")
                or topic == "/"
                or not isinstance(type_name, str)
                or "/msg/" not in type_name
            ):
                raise ValueError("method_topic_profile contains an invalid contract")
        self._gate_set = load_gate_set(
            manifest.method,
            self._method_topic_profile,
            config_path=self._runtime_config_paths["gates.yaml"],
            expected_sha256=self._runtime_config_sha256["gates.yaml"],
        )
        if bound_track_assets is not None and not isinstance(
            bound_track_assets, BoundTrackAssets
        ):
            raise TypeError("bound_track_assets must be a BoundTrackAssets record")
        self._bound_track_assets = bound_track_assets
        if bound_vehicle_contract is None and (
            "vehicle_contract_path" in manifest.extra
            or "vehicle_contract_sha256" in manifest.extra
        ):
            bound_vehicle_contract = bind_vehicle_contract(manifest.extra)
        if bound_vehicle_contract is not None:
            if not isinstance(bound_vehicle_contract, BoundVehicleContract):
                raise TypeError(
                    "bound_vehicle_contract must be a BoundVehicleContract record"
                )
            verify_bound_vehicle_contract(bound_vehicle_contract)
        self._bound_vehicle_contract = bound_vehicle_contract
        if self._bound_vehicle_contract is not None:
            validate_gate_set_vehicle_contract(
                self._gate_set,
                self._bound_vehicle_contract.contract,
            )

        case_target = result_directory(self.results_root, manifest)
        events_path = case_target / "events.jsonl"
        self._collision_predicate = collision_predicate or EventCollisionPredicate(
            events_path
        )
        self._startup_probe = startup_probe
        auxiliary_startup_timeout_s = max(
            process.startup_timeout_s
            for process in manifest.processes
            if process.role != "simulator"
        )
        if monitor_spec is None:
            monitor_spec = ProcessSpec.from_dict(
                {
                    "name": "monitor",
                    "role": "evaluator",
                    "argv": [
                        "ros2",
                        "run",
                        "vda_rhp_benchmark",
                        "vda_rhp_run_case",
                        "--monitor",
                        "--events-path",
                        str(events_path),
                        "--status-topic",
                        "/f1tenth_gym/experiment_status",
                        "--planner-topic",
                        manifest.planner_drive_topic,
                    ],
                    "startup_timeout_s": auxiliary_startup_timeout_s,
                    "shutdown_timeout_s": max(
                        process.shutdown_timeout_s for process in manifest.processes
                    ),
                    "required": True,
                }
            )
        self._monitor_spec = monitor_spec

        manifest_relays = tuple(
            process for process in manifest.processes if process.role == "relay"
        )
        if len(manifest_relays) > 1:
            raise ValueError("manifest must define at most one relay process")
        if not manifest.relay_enabled and manifest_relays:
            raise ValueError("relay process requires relay_enabled=true")
        self._relay_spec = manifest_relays[0] if manifest_relays else None
        self._base_process_specs = tuple(
            process for process in manifest.processes if process.role != "relay"
        )
        if manifest.relay_enabled:
            if self._relay_spec is None:
                raise ValueError("relay_enabled requires exactly one relay process spec")
            if self._relay_spec.role != "relay":
                raise ValueError("relay process spec must have relay role")
            if readiness_predicate is None or graph_predicate is None:
                raise ValueError(
                    "relay_enabled requires real readiness and graph predicates"
                )
            if (
                post_relay_graph_baseline is None
                or post_relay_graph_predicate is None
            ):
                raise ValueError(
                    "relay_enabled requires post-relay graph observation"
                )
        if startup_probe is None:
            raise ValueError("a role-specific startup_probe is required")

        if recorder_spec is None:
            bag_target = result_directory(self.results_root, manifest) / "bag/recording"
            recorder_spec = ProcessSpec.from_dict(
                {
                    "name": "recorder",
                    "role": "infrastructure",
                    "argv": [
                        "ros2",
                        "bag",
                        "record",
                        "--qos-profile-overrides-path",
                        str(self._runtime_config_paths["rosbag_qos.yaml"]),
                        "-o",
                        str(bag_target),
                    ]
                    + list(manifest.topics),
                    "startup_timeout_s": auxiliary_startup_timeout_s,
                    "shutdown_timeout_s": max(
                        process.shutdown_timeout_s for process in manifest.processes
                    ),
                    "required": True,
                }
            )
        self._recorder_spec = recorder_spec

        all_specs = self._all_configured_specs()
        names = [spec.name for spec in all_specs]
        if len(set(names)) != len(names):
            raise ValueError("duplicate configured process name")

    def _verify_runtime_configs(self) -> None:
        for name, path in self._runtime_config_paths.items():
            if (
                not path.is_file()
                or _sha256_file(path) != self._runtime_config_sha256[name]
            ):
                raise ValueError(
                    "runtime config {} changed after binding".format(name)
                )

    def _runtime_config_records(self) -> Dict[str, Dict[str, str]]:
        return {
            name: {
                "path": str(self._runtime_config_paths[name]),
                "sha256": self._runtime_config_sha256[name],
            }
            for name in sorted(self._runtime_config_paths)
        }

    def _all_configured_specs(self) -> Tuple[ProcessSpec, ...]:
        configured = list(self._base_process_specs)
        if self._monitor_spec is not None:
            configured.append(self._monitor_spec)
        if self._recorder_spec is not None:
            configured.append(self._recorder_spec)
        if self.manifest.relay_enabled and self._relay_spec is not None:
            configured.append(self._relay_spec)
        return tuple(configured)

    def prepare(self) -> Path:
        """Create an exclusive result target and freeze provenance before launch."""
        if self._prepared:
            raise RuntimeError("case target has already been prepared")
        self._verify_runtime_configs()
        if self._bound_track_assets is not None:
            verify_bound_track_assets(self._bound_track_assets)
        if self._bound_vehicle_contract is not None:
            verify_bound_vehicle_contract(self._bound_vehicle_contract)
        target = result_directory(self.results_root, self.manifest)
        if target.exists():
            raise FileExistsError(str(target))
        specs = self._all_configured_specs()
        self._environments = {
            spec.name: self.manifest.child_environment(
                self._parent_environment, spec
            )
            for spec in specs
        }
        if self._relay_spec is not None:
            self._environments[self._relay_spec.name]["VDA_RHP_EVENTS_PATH"] = str(
                target / "events.jsonl"
            )
            self._environments[self._relay_spec.name]["VDA_RHP_GATED_RELAY"] = (
                "1"
                if self.manifest.extra.get("benchmark_hold_until_command") is True
                else "0"
            )
        self._environment_evidence = {
            name: safe_environment_evidence(environment)
            for name, environment in self._environments.items()
        }
        commands = {spec.name: list(spec.argv) for spec in specs}
        provenance = dict(self._provenance_collector())
        if self._bound_track_assets is not None:
            track_assets, track_sha256 = collect_track_assets(
                self._bound_track_assets
            )
            provenance["track_assets"] = track_assets
            provenance["track_sha256"] = track_sha256
        _validate_provenance(provenance)

        target.parent.mkdir(parents=True, exist_ok=True)
        target.mkdir(exist_ok=False)
        self.case_directory = target
        try:
            (target / "bag").mkdir()
            for name in {"events.jsonl", "stdout.log", "stderr.log"}:
                (target / name).touch(exist_ok=False)

            self._write_yaml_once(target / "manifest.yaml", self.manifest.to_dict())
            self._write_text_once(
                target / "commands.sh",
                "\n".join(
                    "{}: {}".format(name, " ".join(shlex.quote(token) for token in argv))
                    for name, argv in commands.items()
                )
                + "\n",
            )
            self._write_yaml_once(
                target / "params.yaml",
                {
                    "parameters": {
                        key: self.manifest.to_dict()[key]
                        for key in self.manifest.extra
                    },
                    "commands": commands,
                    "ros_parameters": {
                        spec.name: ros_parameters(spec.argv) for spec in specs
                    },
                    "child_environments": self._environment_evidence,
                    "provenance": provenance,
                    "evidence_config": {
                        "method": self.manifest.method,
                        "rosbag_qos_path": str(
                            self._runtime_config_paths["rosbag_qos.yaml"]
                        ),
                        "runtime_configs": self._runtime_config_records(),
                        "required_topics": dict(self._method_topic_profile),
                        **(
                            {
                                "vehicle_contract": (
                                    self._bound_vehicle_contract.evidence_record()
                                ),
                                "planner_surface": "not_applicable",
                            }
                            if self._bound_vehicle_contract is not None
                            else {}
                        ),
                        **(
                            {
                                "track_assets": provenance["track_assets"],
                                "track_sha256": provenance["track_sha256"],
                            }
                            if self._bound_track_assets is not None
                            else {}
                        ),
                    },
                },
            )
            self._prepared_input_sha256 = {
                name: _sha256_file(target / name)
                for name in ("manifest.yaml", "params.yaml")
            }
            self._write_json(target / "graph.json", {})
            self._write_json(target / "processes.json", [])
            self._write_json(target / "metrics.json", {})
            self._write_text_once(target / "metrics.csv", "status,reason\n")
            self._write_json(target / "vehicle_contract.json", {})
            self._prepared = True
            self._append_event("case_prepared")
            self._stdout_stream = (target / "stdout.log").open("ab", buffering=0)
            self._stderr_stream = (target / "stderr.log").open("ab", buffering=0)
            return target
        except Exception:
            self._close_streams()
            raise

    @staticmethod
    def _write_text_once(path: Path, text: str) -> None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)

    @classmethod
    def _write_yaml_once(cls, path: Path, value: Any) -> None:
        cls._write_text_once(path, yaml.safe_dump(value, sort_keys=False))

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        with path.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")

    def _append_event(self, event: str, **details: Any) -> None:
        if self.case_directory is None:
            raise RuntimeError("case directory is not prepared")
        payload = {"event": event, "time_s": float(self._clock())}
        payload.update(details)
        _append_framed_event(self.case_directory / "events.jsonl", payload)

    def _remember_cleanup_evidence_failure(
        self, operation: str, error: Exception
    ) -> None:
        self._cleanup_evidence_failures.append(
            {
                "operation": str(operation),
                "error_type": type(error).__name__,
            }
        )

    def _append_cleanup_event(self, event: str, **details: Any) -> bool:
        try:
            self._append_event(event, **details)
        except Exception as error:
            self._remember_cleanup_evidence_failure(
                "append_event:{}".format(event), error
            )
            return False
        return True

    def _persist_cleanup_processes(self) -> None:
        try:
            self._persist_processes()
        except Exception as error:
            self._remember_cleanup_evidence_failure(
                "persist_processes", error
            )

    def _persist_processes(self) -> None:
        if self.case_directory is None:
            raise RuntimeError("case directory is not prepared")
        self._write_json(self.case_directory / "processes.json", self._process_records)

    def _spawn(self, spec: ProcessSpec) -> _OwnedProcess:
        if not self._prepared:
            raise RuntimeError("provenance must be prepared before spawn")
        self._verify_runtime_configs()
        if self._bound_vehicle_contract is not None:
            verify_bound_vehicle_contract(self._bound_vehicle_contract)
        if not self._owned and self._bound_track_assets is not None:
            verify_bound_track_assets(self._bound_track_assets)
        environment = dict(self._environments[spec.name])
        if environment.get("ROS_DOMAIN_ID") != str(self.manifest.ros_domain_id):
            raise ValueError("child ROS_DOMAIN_ID does not match the case")
        if environment.get("ROS_LOCALHOST_ONLY") != "1":
            raise ValueError("child ROS_LOCALHOST_ONLY must equal 1")
        self._spawn_in_progress = True
        try:
            process = self._process_factory(
                list(spec.argv),
                name=spec.name,
                env=environment,
                start_new_session=True,
                stdout=self._stdout_stream,
                stderr=self._stderr_stream,
            )
            pid = int(process.pid)
            if pid <= 0:
                raise RuntimeError("spawned process returned an invalid PID")
            pgid = pid
            if any(owned.pgid == pgid for owned in self._owned):
                raise RuntimeError("spawned process group is not unique")
            started_at = float(self._clock())
            record = {
                "name": spec.name,
                "role": spec.role,
                "pid": pid,
                "pgid": pgid,
                "argv": list(spec.argv),
                "environment": dict(self._environment_evidence[spec.name]),
                "isolation": {
                    "ros_domain_id": self.manifest.ros_domain_id,
                    "ros_localhost_only": True,
                    "new_session": True,
                },
                "required": spec.required,
                "started_at_s": started_at,
                "owned_process_group": True,
                "state_history": [{"state": "running", "time_s": started_at}],
            }
            owned = _OwnedProcess(
                spec=spec, process=process, pgid=pgid, record=record
            )
            self._owned.append(owned)
            self._process_records.append(record)
            self._persist_processes()
            self._append_event(
                "process_spawned",
                process=spec.name,
                role=spec.role,
                pid=pid,
                pgid=pgid,
            )
        finally:
            self._spawn_in_progress = False
        if self._pending_termination is not None:
            signum = self._pending_termination
            self._pending_termination = None
            raise RunnerTermination(signum)
        self._check_required_processes()
        return owned

    def request_termination(self, signum: int) -> None:
        """Defer host termination only across the child-ownership critical section."""
        if self._spawn_in_progress or self._cleanup_in_progress:
            if self._pending_termination is None:
                self._pending_termination = int(signum)
            return
        raise RunnerTermination(signum)

    def _check_required_processes(self) -> None:
        for owned in self._owned:
            returncode = owned.process.poll()
            if owned.spec.required and returncode is not None:
                self._transition_process(owned, "exited", returncode=int(returncode))
                raise RequiredProcessExited(
                    "required process {} exited with {}".format(
                        owned.spec.name, returncode
                    )
                )

    def _transition_process(
        self,
        owned: _OwnedProcess,
        state: str,
        _cleanup_best_effort: bool = False,
        **details: Any
    ) -> None:
        previous = owned.record["state_history"][-1]["state"]
        if previous == state:
            return
        transition = {"state": state, "time_s": float(self._clock())}
        transition.update(details)
        owned.record["state_history"].append(transition)
        if _cleanup_best_effort:
            self._persist_cleanup_processes()
            self._append_cleanup_event(
                "process_{}".format(state),
                process=owned.spec.name,
                pgid=owned.pgid,
                **details,
            )
        else:
            self._persist_processes()
            self._append_event(
                "process_{}".format(state),
                process=owned.spec.name,
                pgid=owned.pgid,
                **details,
            )

    def _observe_collision(self) -> None:
        if self._collision_predicate():
            self._append_event("collision_observed")
            raise _CollisionObserved("collision_observed")

    def _wait_for_relay_guard(self) -> None:
        if self._relay_spec is None:
            raise RuntimeError("relay guard requires a relay spec")
        deadline = self._clock() + self._relay_spec.startup_timeout_s
        streak = 0
        status_generation = 0
        graph_generation = 0
        last_seen_status_generation = 0
        last_seen_graph_generation = 0
        if (
            self._relay_guard_evidence is not None
            and self._relay_guard_baseline is not None
        ):
            baseline = self._relay_guard_baseline()
            if baseline is not None:
                status_generation = baseline.status_generation
                graph_generation = baseline.graph_generation
                last_seen_status_generation = baseline.status_generation
                last_seen_graph_generation = baseline.graph_generation
                self._append_event(
                    "relay_guard_baseline",
                    ready=baseline.ready,
                    graph_safe=baseline.graph_safe,
                    status_generation=status_generation,
                    graph_generation=graph_generation,
                )

        def evaluate_evidence(
            evidence: Optional[RelayGuardEvidence],
        ) -> Tuple[bool, bool, Dict[str, Any]]:
            nonlocal graph_generation
            nonlocal last_seen_graph_generation
            nonlocal last_seen_status_generation
            nonlocal status_generation
            nonlocal streak
            ready = evidence.ready if evidence is not None else False
            graph_safe = evidence.graph_safe if evidence is not None else False
            status_fresh = (
                evidence is not None
                and evidence.status_generation > last_seen_status_generation
            )
            graph_fresh = (
                evidence is not None
                and evidence.graph_generation > last_seen_graph_generation
            )
            paired_fresh = (
                evidence is not None
                and status_fresh
                and graph_fresh
                and evidence.status_generation > status_generation
                and evidence.graph_generation > graph_generation
            )
            unsafe_status = status_fresh and not ready
            unsafe_graph = graph_fresh and not graph_safe
            graph_without_fresh_readiness = graph_fresh and not status_fresh
            if unsafe_status or unsafe_graph or graph_without_fresh_readiness:
                streak = 0
            elif paired_fresh and ready and graph_safe:
                status_generation = evidence.status_generation
                graph_generation = evidence.graph_generation
                streak += 1
            if status_fresh:
                last_seen_status_generation = evidence.status_generation
            if graph_fresh:
                last_seen_graph_generation = evidence.graph_generation
            details = {
                "fresh": paired_fresh,
                "status_fresh": status_fresh,
                "graph_fresh": graph_fresh,
                "unsafe_status": unsafe_status,
                "unsafe_graph": unsafe_graph,
                "status_generation": (
                    evidence.status_generation if evidence is not None else None
                ),
                "graph_generation": (
                    evidence.graph_generation if evidence is not None else None
                ),
            }
            return ready, graph_safe, details

        while streak < 5:
            self._check_required_processes()
            self._observe_collision()
            if self._relay_guard_evidence is None:
                ready = bool(self._readiness_predicate())
                graph_safe = bool(self._graph_predicate())
                streak = streak + 1 if ready and graph_safe else 0
                self._check_required_processes()
                self._observe_collision()
                self._append_event(
                    "relay_guard_sample",
                    ready=ready,
                    graph_safe=graph_safe,
                    streak=streak,
                )
                if streak >= 5:
                    self._append_event("relay_guard_passed", streak=streak)
                    return
            else:
                evidence_batch: Sequence[Optional[RelayGuardEvidence]] = tuple(
                    self._relay_guard_evidence()
                )
                if not evidence_batch:
                    evidence_batch = (None,)
                while True:
                    for evidence in evidence_batch:
                        self._check_required_processes()
                        self._observe_collision()
                        ready, graph_safe, details = evaluate_evidence(evidence)
                        self._check_required_processes()
                        self._observe_collision()
                        self._append_event(
                            "relay_guard_sample",
                            ready=ready,
                            graph_safe=graph_safe,
                            streak=streak,
                            **details,
                        )
                    if streak < 5:
                        break
                    evidence_batch = tuple(self._relay_guard_evidence())
                    if evidence_batch:
                        continue
                    self._check_required_processes()
                    self._observe_collision()
                    self._append_event("relay_guard_passed", streak=streak)
                    return
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                self._append_event("relay_guard_timeout", streak=streak)
                raise TimeoutError("relay readiness timed out")
            self._sleeper(min(self._sample_period_s, remaining))

    def _wait_for_startup(
        self,
        owned_processes: Sequence[_OwnedProcess],
        *,
        observe_collision: bool = True,
        startup_timeout_floor_s: Optional[float] = None,
    ) -> None:
        if self.case_directory is None or self._startup_probe is None:
            raise RuntimeError("startup probing is not configured")
        if type(observe_collision) is not bool:
            raise TypeError("observe_collision must be bool")
        if startup_timeout_floor_s is not None and (
            not isinstance(startup_timeout_floor_s, (int, float))
            or isinstance(startup_timeout_floor_s, bool)
            or not math.isfinite(float(startup_timeout_floor_s))
            or float(startup_timeout_floor_s) <= 0.0
        ):
            raise ValueError(
                "startup_timeout_floor_s must be finite and positive"
            )
        pending = list(owned_processes)

        def effective_timeout(owned: _OwnedProcess) -> float:
            return max(
                float(owned.spec.startup_timeout_s),
                0.0
                if startup_timeout_floor_s is None
                else float(startup_timeout_floor_s),
            )

        def timeout(owned: _OwnedProcess) -> None:
            self._append_event(
                "process_startup_timeout",
                process=owned.spec.name,
                timeout_s=effective_timeout(owned),
                declared_timeout_s=owned.spec.startup_timeout_s,
            )
            raise TimeoutError(
                "{} startup timed out after {} seconds".format(
                    owned.spec.name, effective_timeout(owned)
                )
            )

        while pending:
            self._check_required_processes()
            if observe_collision:
                self._observe_collision()
            now = float(self._clock())
            for owned in list(pending):
                deadline = (
                    owned.record["started_at_s"] + effective_timeout(owned)
                )
                if now + 1.0e-9 >= deadline:
                    timeout(owned)
                ready = self._startup_probe(owned.spec, self.case_directory)
                self._check_required_processes()
                if observe_collision:
                    self._observe_collision()
                now = float(self._clock())
                if now + 1.0e-9 >= deadline:
                    timeout(owned)
                if ready:
                    self._transition_process(owned, "ready")
                    pending.remove(owned)
                    continue
            if pending:
                next_deadline = min(
                    owned.record["started_at_s"]
                    + effective_timeout(owned)
                    for owned in pending
                )
                delay = max(0.0, next_deadline - self._clock())
                self._sleeper(min(self._sample_period_s, delay))

    def _wait_for_post_relay_graph(
        self, relay: _OwnedProcess, baseline_generation: int
    ) -> None:
        if self._post_relay_graph_predicate is None:
            raise RuntimeError("post-relay graph predicate is not configured")
        deadline = (
            float(relay.record["started_at_s"])
            + relay.spec.startup_timeout_s
        )

        def timeout() -> None:
            self._append_event(
                "post_relay_graph_timeout",
                baseline_generation=baseline_generation,
                timeout_s=relay.spec.startup_timeout_s,
            )
            raise TimeoutError(
                "post-relay graph observation timed out after {} seconds".format(
                    relay.spec.startup_timeout_s
                )
            )

        while True:
            self._check_required_processes()
            self._observe_collision()
            if deadline - self._clock() <= 0.0:
                timeout()
            predicate_satisfied = (
                self._post_relay_graph_predicate(baseline_generation) is True
            )
            self._check_required_processes()
            self._observe_collision()
            within_deadline = self._clock() < deadline
            observed = predicate_satisfied and within_deadline
            self._append_event(
                "post_relay_graph_sample",
                baseline_generation=baseline_generation,
                observed=observed,
            )
            if not within_deadline:
                timeout()
            if observed:
                self._append_event(
                    "post_relay_graph_observed",
                    baseline_generation=baseline_generation,
                )
                return
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                timeout()
            self._sleeper(min(self._sample_period_s, remaining))

    def _wait_for_benchmark_start(
        self,
        timeout_s: float,
        runtime_graph_baseline: Optional[int],
    ) -> float:
        """Wait for the monitor's exact step-zero to step-one ACK."""

        if self._benchmark_start_time is None:
            raise RuntimeError("benchmark start callback is not configured")
        if (
            not isinstance(timeout_s, (int, float))
            or isinstance(timeout_s, bool)
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ValueError("benchmark start timeout must be finite and positive")
        deadline = float(self._clock()) + float(timeout_s)
        while True:
            self._check_required_processes()
            self._observe_collision()
            self._check_runtime_graph(runtime_graph_baseline)
            started_at = self._benchmark_start_time()
            now = float(self._clock())
            if started_at is not None:
                if (
                    not isinstance(started_at, (int, float))
                    or isinstance(started_at, bool)
                    or not math.isfinite(float(started_at))
                    or float(started_at) > now + 1.0e-6
                ):
                    raise RuntimeError("benchmark start ACK has an invalid time")
                self._append_event(
                    "benchmark_run_start_acknowledged",
                    benchmark_started_at_s=float(started_at),
                )
                return float(started_at)
            remaining = deadline - now
            if remaining <= 0.0:
                self._append_event(
                    "benchmark_run_start_timeout", timeout_s=float(timeout_s)
                )
                raise TimeoutError("benchmark run start timed out")
            self._sleeper(min(self._sample_period_s, remaining))

    def _begin_runtime_graph_guard(self) -> Optional[int]:
        if self._runtime_graph_baseline is None:
            return None
        if self._runtime_graph_predicate is None:
            raise RuntimeError("runtime graph predicate is not configured")
        self._check_required_processes()
        self._observe_collision()
        baseline = self._runtime_graph_baseline()
        if (
            not isinstance(baseline, int)
            or isinstance(baseline, bool)
            or baseline < 0
        ):
            raise ValueError(
                "runtime graph baseline must be a non-negative integer"
            )
        self._check_required_processes()
        self._observe_collision()
        if self._runtime_graph_predicate(baseline) is not True:
            self._append_event(
                "runtime_graph_rejected",
                baseline_generation=baseline,
            )
            raise RuntimeError("runtime controller graph is unsafe")
        self._check_required_processes()
        self._observe_collision()
        self._append_event(
            "runtime_graph_baseline",
            baseline_generation=baseline,
        )
        return baseline

    def _check_runtime_graph(self, baseline_generation: Optional[int]) -> None:
        if baseline_generation is None:
            return
        if self._runtime_graph_predicate is None:
            raise RuntimeError("runtime graph predicate is not configured")
        self._check_required_processes()
        self._observe_collision()
        graph_safe = (
            self._runtime_graph_predicate(baseline_generation) is True
        )
        self._check_required_processes()
        self._observe_collision()
        if not graph_safe:
            self._append_event(
                "runtime_graph_rejected",
                baseline_generation=baseline_generation,
            )
            raise RuntimeError("runtime controller graph became unsafe")

    def _make_cleanup_proof(self, no_alive: bool) -> Any:
        from .offline_evaluator import CleanupProof

        recorder = next(
            (
                owned
                for owned in self._owned
                if self._recorder_spec is not None
                and owned.spec.name == self._recorder_spec.name
            ),
            None,
        )
        if recorder is None:
            raise ValueError("cleanup proof requires the owned recorder process")
        return CleanupProof(
            recorder_pgid=recorder.pgid,
            expected_pgids=tuple(owned.pgid for owned in self._owned),
            absent_pgids=tuple(
                owned.pgid for owned in self._owned if owned.group_absent
            ),
            recorder_sigint_sent=self._recorder_sigint_sent,
            cleanup_complete=bool(no_alive),
            cleanup_evidence_failures=tuple(
                (failure["operation"], failure["error_type"])
                for failure in self._cleanup_evidence_failures
            ),
        )

    def _finalization_request(self, outcome: Any) -> Any:
        from .offline_evaluator import FileBinding, FinalizationRequest
        from .verdict import GraphIdentityContract

        if self.case_directory is None:
            raise RuntimeError("case directory is not prepared")
        if self._bound_track_assets is None:
            raise ValueError("offline finalization requires bound track assets")
        if self._bound_vehicle_contract is None:
            raise ValueError(
                "offline finalization requires a bound vehicle contract"
            )
        verify_bound_vehicle_contract(self._bound_vehicle_contract)
        if self._cleanup_proof is None:
            raise ValueError("offline finalization requires typed cleanup proof")
        if set(self._prepared_input_sha256) != {
            "manifest.yaml",
            "params.yaml",
        }:
            raise ValueError(
                "offline finalization requires prepare-time input bindings"
            )
        graph_contract = GraphIdentityContract(
            expected_control_roles=tuple(
                sorted(_expected_control_roles(self.manifest).items())
            ),
            trusted_non_control_roles=tuple(
                sorted(_MONITOR_TRUSTED_NON_CONTROL_ROLES.items())
            ),
            relay_enabled=self.manifest.relay_enabled,
        )
        return FinalizationRequest(
            case_directory=self.case_directory,
            method=self.manifest.method,
            required_topics=dict(self._method_topic_profile),
            gates=self._gate_set,
            vehicle_contract=self._bound_vehicle_contract.contract,
            vehicle_contract_binding=FileBinding(
                path=self._bound_vehicle_contract.path,
                sha256=self._bound_vehicle_contract.sha256,
            ),
            map_yaml_binding=FileBinding(
                path=self._bound_track_assets.map_yaml.path,
                sha256=self._bound_track_assets.map_yaml.sha256,
            ),
            map_image_binding=FileBinding(
                path=self._bound_track_assets.map_image.path,
                sha256=self._bound_track_assets.map_image.sha256,
            ),
            runtime_bindings=tuple(
                FileBinding(
                    path=self._runtime_config_paths[name],
                    sha256=self._runtime_config_sha256[name],
                )
                for name in sorted(self._runtime_config_paths)
            ),
            prepared_input_bindings=tuple(
                FileBinding(
                    path=self.case_directory / name,
                    sha256=self._prepared_input_sha256[name],
                )
                for name in sorted(self._prepared_input_sha256)
            ),
            relay_enabled=self.manifest.relay_enabled,
            graph_identity_contract=graph_contract,
            cleanup=self._cleanup_proof,
            outcome=outcome,
            defer_verdict_commit=True,
        )

    def _finalize_evidence(self, status: str, reason: str) -> Any:
        if self._evidence_finalizer is None:
            return None
        from .offline_evaluator import EvidenceFinalizationError, RunOutcome

        try:
            proof = self._cleanup_proof
            if (
                proof is None
                or not proof.cleanup_complete
                or proof.cleanup_evidence_failures
                or self._cleanup_evidence_failures
                or proof.expected_pgids != proof.absent_pgids
                or not proof.recorder_sigint_sent
            ):
                raise EvidenceFinalizationError(
                    "cleanup proof is incomplete; offline finalization is forbidden"
                )
            self._verify_runtime_configs()
            if self._bound_track_assets is not None:
                verify_bound_track_assets(self._bound_track_assets)
            if self._bound_vehicle_contract is not None:
                verify_bound_vehicle_contract(self._bound_vehicle_contract)
            request = self._finalization_request(
                RunOutcome(status=status, reason=reason)
            )
            return self._evidence_finalizer(request)
        except (EvidenceFinalizationError, RunnerTermination):
            raise
        except Exception as error:
            raise EvidenceFinalizationError(
                "offline evidence finalization failed: {}: {}".format(
                    type(error).__name__, error
                )
            ) from error

    def run(self) -> CaseResult:
        """Execute a case with bounded gates and owned-group finalization."""
        if not self._prepared:
            self.prepare()
        status = "completed"
        reason = "duration_reached"
        evidence_failure: Optional[str] = None
        primary_error: Optional[RequiredProcessExited] = None
        try:
            held_benchmark = (
                self.manifest.extra.get("benchmark_hold_until_command") is True
            )
            if held_benchmark:
                simulators = tuple(
                    spec
                    for spec in self._base_process_specs
                    if spec.role == "simulator"
                )
                controllers = tuple(
                    spec
                    for spec in self._base_process_specs
                    if spec.role == "controller"
                )
                if len(simulators) != 1 or len(controllers) != 1:
                    raise RuntimeError(
                        "held benchmark requires one simulator and controller"
                    )
                simulator = self._spawn(simulators[0])
                monitor = (
                    None
                    if self._monitor_spec is None
                    else self._spawn(self._monitor_spec)
                )
                simulator_stage = tuple(
                    owned for owned in (simulator, monitor) if owned is not None
                )
                self._wait_for_startup(
                    simulator_stage,
                    observe_collision=False,
                    startup_timeout_floor_s=simulators[0].startup_timeout_s,
                )
                controller = self._spawn(controllers[0])
                self._wait_for_startup(
                    (controller,), observe_collision=False
                )
                if self._recorder_spec is not None:
                    recorder = self._spawn(self._recorder_spec)
                    self._wait_for_startup(
                        (recorder,), observe_collision=False
                    )
            else:
                startup_processes = [
                    self._spawn(spec) for spec in self._base_process_specs
                ]
                if self._monitor_spec is not None:
                    startup_processes.append(self._spawn(self._monitor_spec))
                if self._recorder_spec is not None:
                    startup_processes.append(self._spawn(self._recorder_spec))
                self._wait_for_startup(startup_processes)
            self._observe_collision()
            runtime_graph_baseline: Optional[int] = None
            if self.manifest.relay_enabled:
                self._wait_for_relay_guard()
                if self._post_relay_graph_baseline is None:
                    raise RuntimeError(
                        "post-relay graph baseline is not configured"
                    )
                graph_baseline = self._post_relay_graph_baseline()
                if (
                    not isinstance(graph_baseline, int)
                    or isinstance(graph_baseline, bool)
                    or graph_baseline < 0
                ):
                    raise ValueError(
                        "post-relay graph baseline must be a non-negative integer"
                    )
                self._append_event(
                    "post_relay_graph_baseline",
                    baseline_generation=graph_baseline,
                )
                relay = self._spawn(self._relay_spec)
                self._wait_for_startup((relay,))
                self._wait_for_post_relay_graph(relay, graph_baseline)
                if held_benchmark:
                    runtime_graph_baseline = self._begin_runtime_graph_guard()
                    self._append_event("benchmark_run_arm")
                    started_at = self._wait_for_benchmark_start(
                        relay.spec.startup_timeout_s,
                        runtime_graph_baseline,
                    )
                else:
                    started_at = float(self._clock())
            else:
                started_at = float(self._clock())

            if runtime_graph_baseline is None:
                runtime_graph_baseline = self._begin_runtime_graph_guard()
            self._append_event(
                "case_running", benchmark_started_at_s=float(started_at)
            )
            deadline = started_at + self.manifest.duration_s
            while deadline - self._clock() > 1.0e-9:
                self._check_required_processes()
                self._observe_collision()
                self._check_runtime_graph(runtime_graph_baseline)
                # The monotonic clock is sampled again after the graph and
                # collision guards.  A real scheduler preemption can cross
                # the duration boundary between the while predicate and this
                # sample; never pass that tiny negative remainder to sleep.
                remaining = max(0.0, deadline - self._clock())
                self._sleeper(min(self._sample_period_s, remaining))
            self._check_required_processes()
            self._observe_collision()
            self._check_runtime_graph(runtime_graph_baseline)
            self._append_event("duration_reached")
            self._check_runtime_graph(runtime_graph_baseline)
        except _CollisionObserved:
            status = "collision"
            reason = "collision_observed"
        except RequiredProcessExited as error:
            status = "dnf"
            reason = str(error)
            primary_error = error
            self._primary_error_pending = True
            try:
                self._append_event(
                    "case_failed",
                    error_type=type(error).__name__,
                    reason=str(error),
                )
            except Exception as event_error:
                self._remember_cleanup_evidence_failure(
                    "append_event:case_failed", event_error
                )
                evidence_failure = (
                    "case_failed evidence commit failed: {}".format(
                        type(event_error).__name__
                    )
                )
        except Exception as error:
            try:
                self._append_event(
                    "case_failed",
                    error_type=type(error).__name__,
                    reason=str(error),
                )
            except Exception as event_error:
                self._remember_cleanup_evidence_failure(
                    "append_event:case_failed", event_error
                )
            raise
        finally:
            self.cleanup()

        primary_status = status
        finalization_error: Optional[Exception] = None
        finalization = None
        if self._evidence_finalizer is not None:
            from .offline_evaluator import (
                EvidenceFinalizationError,
                FinalizationResult,
            )

            try:
                finalization = self._finalize_evidence(status, reason)
            except EvidenceFinalizationError as error:
                evidence_failure = str(error)
                finalization_error = error
                try:
                    self._append_event(
                        "evidence_finalization_failed",
                        error_type=type(error).__name__,
                        reason=str(error),
                    )
                except Exception:
                    pass
            else:
                if not isinstance(finalization, FinalizationResult):
                    error = EvidenceFinalizationError(
                        "offline finalizer returned no typed result"
                    )
                    evidence_failure = str(error)
                    finalization_error = error
                elif type(finalization.verdict.passed) is not bool:
                    error = EvidenceFinalizationError(
                        "offline finalizer returned an invalid verdict"
                    )
                    evidence_failure = str(error)
                    finalization_error = error
                elif status == "completed" and not finalization.verdict.passed:
                    status = "dnf"
                    reason = "evidence_verdict_failed: {}".format(
                        ",".join(finalization.verdict.failed_gates)
                    )
        if finalization_error is not None and primary_status == "completed":
            status = "dnf"
            reason = "evidence_failure: {}".format(finalization_error)
        case_finished_persisted = False
        try:
            finished_details = {"status": status, "reason": reason}
            if evidence_failure is not None:
                finished_details["evidence_failure"] = evidence_failure
            self._append_event("case_finished", **finished_details)
            case_finished_persisted = True
        except Exception as error:
            if (
                primary_status not in {"collision", "dnf"}
                and finalization_error is None
                and self._evidence_finalizer is None
            ):
                raise
            self._remember_cleanup_evidence_failure(
                "append_event:case_finished", error
            )
            if primary_status in {"collision", "dnf"}:
                case_finished_failure = (
                    "case_finished evidence commit failed: {}".format(
                        type(error).__name__
                    )
                )
                if evidence_failure is None:
                    evidence_failure = case_finished_failure
                else:
                    evidence_failure = "{}; {}".format(
                        evidence_failure, case_finished_failure
                    )
            if (
                primary_status == "completed"
                and finalization_error is None
                and self._evidence_finalizer is not None
            ):
                finalization_error = EvidenceFinalizationError(
                    "case_finished evidence commit failed: {}".format(
                        type(error).__name__
                    )
                )
                evidence_failure = str(finalization_error)
        if (
            case_finished_persisted
            and finalization_error is None
            and self._evidence_finalizer is not None
            and isinstance(finalization, FinalizationResult)
            and finalization.deferred_verdict is not None
        ):
            from .offline_evaluator import commit_deferred_verdict

            try:
                commit_deferred_verdict(finalization)
            except EvidenceFinalizationError as error:
                finalization_error = error
                commit_failure = str(error)
                if evidence_failure is None:
                    evidence_failure = commit_failure
                else:
                    evidence_failure = "{}; {}".format(
                        evidence_failure, commit_failure
                    )
                if primary_status == "completed":
                    status = "dnf"
                    reason = "evidence_failure: {}".format(error)
                try:
                    self._append_event(
                        "case_verdict_commit_failed",
                        error_type=type(error).__name__,
                        reason=str(error),
                    )
                except Exception:
                    pass
        if primary_error is not None:
            if evidence_failure is not None:
                primary_error.evidence_failure = evidence_failure
            self._primary_error_pending = False
            raise primary_error
        if finalization_error is not None and primary_status == "completed":
            raise finalization_error
        return CaseResult(
            status=status,
            reason=reason,
            result_path=self.case_directory,
            evidence_failure=evidence_failure,
        )

    def cleanup(self) -> None:
        """Escalate signals only across registered owned process groups."""
        if self._cleaned:
            return
        self._cleanup_in_progress = True
        primary_error_active = (
            sys.exc_info()[1] is not None or self._primary_error_pending
        )
        unresolved: List[int] = []
        try:
            if not self._cleanup_started_persisted:
                expected_pgids = [owned.pgid for owned in self._owned]
                recorder_pgid = next(
                    (
                        owned.pgid
                        for owned in self._owned
                        if self._recorder_spec is not None
                        and owned.spec.name == self._recorder_spec.name
                    ),
                    None,
                )
                try:
                    self._append_event(
                        "cleanup_started",
                        expected_pgids=expected_pgids,
                        recorder_pgid=recorder_pgid,
                    )
                except Exception as error:
                    self._remember_cleanup_evidence_failure(
                        "append_event:cleanup_started", error
                    )
                else:
                    self._cleanup_started_persisted = True
            recorder_name = (
                self._recorder_spec.name
                if self._recorder_spec is not None
                else None
            )
            ordered = sorted(
                (owned for owned in self._owned if not owned.group_absent),
                key=lambda item: (
                    0
                    if recorder_name is not None
                    and item.spec.name == recorder_name
                    else 1,
                    -self._owned.index(item),
                ),
            )
            interrupt_at = float(self._clock())
            interrupted = []
            for owned in ordered:
                if self._signal_owned(owned, signal.SIGINT, "sigint_sent"):
                    interrupted.append(owned)
            pending = [
                {
                    "owned": owned,
                    "phase": "interrupt",
                    "deadline": interrupt_at + owned.spec.shutdown_timeout_s,
                }
                for owned in interrupted
            ]
            while pending:
                now = float(self._clock())
                for state in list(pending):
                    owned = state["owned"]
                    if now + 1.0e-9 < state["deadline"]:
                        continue
                    if state["phase"] == "interrupt":
                        if (
                            self._recorder_spec is not None
                            and owned.spec.name == self._recorder_spec.name
                        ):
                            self._reap_owned_process(owned)
                            if not self._probe_owned_group(owned):
                                self._append_cleanup_event(
                                    "recorder_sigint_timeout",
                                    process=owned.spec.name,
                                    pgid=owned.pgid,
                                )
                                self._remember_cleanup_evidence_failure(
                                    "recorder_sigint_timeout",
                                    TimeoutError(
                                        "recorder process group remained alive "
                                        "at its SIGINT deadline"
                                    ),
                                )
                            pending.remove(state)
                            continue
                        if not self._signal_owned(
                            owned, signal.SIGTERM, "sigterm_sent"
                        ):
                            pending.remove(state)
                            continue
                        state["phase"] = "terminate"
                        state["deadline"] = float(self._clock()) + 2.0
                    else:
                        if self._signal_owned(
                            owned, signal.SIGKILL, "sigkill_sent"
                        ):
                            self._transition_process(
                                owned, "killed", _cleanup_best_effort=True
                            )
                        pending.remove(state)
                if pending:
                    next_deadline = min(state["deadline"] for state in pending)
                    delay = max(0.0, next_deadline - self._clock())
                    self._sleeper(min(self._sample_period_s, delay))
            self._reap_owned()
            for owned in self._owned:
                if not owned.group_absent:
                    self._probe_owned_group(owned)
            unresolved = [
                owned.pgid
                for owned in self._owned
                if not owned.group_absent
            ]
            no_alive = not unresolved
            if self._cleanup_evidence_failures:
                failures = tuple(self._cleanup_evidence_failures)
                self._append_cleanup_event(
                    "cleanup_evidence_failures",
                    count=len(failures),
                    operations=[item["operation"] for item in failures],
                )
            self._append_cleanup_event("cleanup_complete", no_alive=no_alive)
            self._cleaned = no_alive
        finally:
            self._close_streams_best_effort()
            self._cleanup_in_progress = False

        if self._evidence_finalizer is not None:
            try:
                self._cleanup_proof = self._make_cleanup_proof(not unresolved)
            except Exception as error:
                self._remember_cleanup_evidence_failure(
                    "build_cleanup_proof", error
                )
                self._cleanup_proof = None

        if unresolved:
            raise CleanupIncomplete(unresolved)
        if self._pending_termination is not None:
            signum = self._pending_termination
            self._pending_termination = None
            if not primary_error_active:
                raise RunnerTermination(signum)

    def _reap_owned(self) -> None:
        for owned in self._owned:
            self._reap_owned_process(owned)

    def _reap_owned_process(self, owned: _OwnedProcess) -> None:
        wait = getattr(owned.process, "wait", None)
        if wait is None:
            self._append_cleanup_event(
                "process_reap_unavailable",
                process=owned.spec.name,
                pgid=owned.pgid,
            )
            return
        try:
            returncode = wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            self._append_cleanup_event(
                "process_reap_timeout",
                process=owned.spec.name,
                pgid=owned.pgid,
            )
        except Exception as error:
            self._append_cleanup_event(
                "process_reap_failed",
                process=owned.spec.name,
                pgid=owned.pgid,
                error_type=type(error).__name__,
                reason=str(error),
            )
        else:
            self._transition_process(
                owned,
                "exited",
                _cleanup_best_effort=True,
                returncode=int(returncode),
            )

    def _signal_owned(self, owned: _OwnedProcess, sig: int, event: str) -> bool:
        if owned not in self._owned or not owned.record["owned_process_group"]:
            raise RuntimeError("refusing to signal an unowned process group")
        try:
            self._signal_process_group(owned.pgid, sig)
        except ProcessLookupError:
            owned.group_absent = True
            owned.signal_failed = False
            self._transition_process(
                owned,
                "exited",
                _cleanup_best_effort=True,
                reason="process_group_missing",
            )
            self._append_cleanup_event(
                "process_group_absent",
                process=owned.spec.name,
                pgid=owned.pgid,
            )
            return False
        except OSError as error:
            owned.signal_failed = True
            self._append_cleanup_event(
                "signal_failed",
                process=owned.spec.name,
                pgid=owned.pgid,
                signal=int(sig),
                error_type=type(error).__name__,
                reason=str(error),
            )
            return True
        owned.signal_failed = False
        self._append_cleanup_event(
            event, process=owned.spec.name, pgid=owned.pgid
        )
        if (
            sig == signal.SIGINT
            and self._recorder_spec is not None
            and owned.spec.name == self._recorder_spec.name
        ):
            self._recorder_sigint_sent = True
        return True

    def _probe_owned_group(self, owned: _OwnedProcess) -> bool:
        try:
            result = self._process_group_probe(owned.pgid)
        except ProcessLookupError:
            result = True
        except OSError as error:
            if error.errno == errno.ESRCH:
                result = True
            else:
                self._append_cleanup_event(
                    "process_group_probe_inconclusive",
                    process=owned.spec.name,
                    pgid=owned.pgid,
                    error_type=type(error).__name__,
                    reason=str(error),
                )
                return False
        except Exception as error:
            self._append_cleanup_event(
                "process_group_probe_inconclusive",
                process=owned.spec.name,
                pgid=owned.pgid,
                error_type=type(error).__name__,
                reason=str(error),
            )
            return False
        if result is not True:
            if result is not False:
                self._append_cleanup_event(
                    "process_group_probe_inconclusive",
                    process=owned.spec.name,
                    pgid=owned.pgid,
                    reason="probe did not return a boolean",
                )
            return False
        owned.group_absent = True
        owned.signal_failed = False
        self._append_cleanup_event(
            "process_group_absent", process=owned.spec.name, pgid=owned.pgid
        )
        return True

    def _close_streams(self) -> None:
        for stream_name in ("_stdout_stream", "_stderr_stream"):
            stream = getattr(self, stream_name)
            if stream is not None and not stream.closed:
                stream.close()
            setattr(self, stream_name, None)

    def _close_streams_best_effort(self) -> None:
        for stream_name in ("_stdout_stream", "_stderr_stream"):
            stream = getattr(self, stream_name)
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except Exception as error:
                self._remember_cleanup_evidence_failure(
                    "close_stream:{}".format(stream_name), error
                )
            finally:
                setattr(self, stream_name, None)

    def _collect_provenance(self) -> Mapping[str, Any]:
        repository_root = discover_repository_root(self.repository_root)
        commit = _command_output(("git", "rev-parse", "HEAD"), repository_root)
        dirty_hash = repository_dirty_sha256(repository_root)
        package_lock = sanitize_package_lock(
            _command_output((sys.executable, "-m", "pip", "freeze")).splitlines()
        )

        gym_path = resolve_module_origin("f110_gym")
        gym_commit = "UNAVAILABLE"
        if gym_path != "UNAVAILABLE":
            try:
                gym_repository = discover_repository_root(Path(gym_path).parent)
            except RuntimeError:
                gym_repository = None
            if gym_repository is not None:
                gym_commit = _command_output(
                    ("git", "rev-parse", "HEAD"), gym_repository
                ) or "UNAVAILABLE"

        track_asset_source = self._bound_track_assets or self.manifest.extra
        track_assets, track_hash = collect_track_assets(track_asset_source)
        provenance = {
            "repository_commit": commit or "UNAVAILABLE",
            "dirty_diff_sha256": dirty_hash,
            "host": platform.platform(),
            "kernel": platform.release(),
            "python_package_lock": package_lock,
            "f1tenth_gym_path": gym_path,
            "f1tenth_gym_commit": gym_commit,
            "track_sha256": track_hash,
            "track_assets": track_assets,
            "cpu_governor": collect_cpu_governor(),
        }
        validate_provenance_hints(provenance, self._parent_environment)
        return provenance


def build_production_runner(
    manifest: CaseManifest,
    results_root: Path,
    repository_root: Path,
    **case_runner_options: Any
) -> CaseRunner:
    """Wire the runner to monitor evidence instead of permissive predicates."""
    protected = {
        "readiness_predicate",
        "graph_predicate",
        "relay_guard_evidence",
        "relay_guard_baseline",
        "post_relay_graph_baseline",
        "post_relay_graph_predicate",
        "runtime_graph_baseline",
        "runtime_graph_predicate",
        "collision_predicate",
        "startup_probe",
        "recorder_spec",
        "monitor_spec",
        "method_topic_profile",
        "config_path_resolver",
        "bound_track_assets",
        "bound_vehicle_contract",
        "expected_runtime_config_sha256",
        "evidence_finalizer",
        "benchmark_start_time",
    }
    attempted = protected.intersection(case_runner_options)
    if attempted:
        if "recorder_spec" in attempted:
            raise ValueError("production recorder_spec cannot be overridden")
        if "monitor_spec" in attempted:
            raise ValueError("production monitor_spec cannot be overridden")
        if "config_path_resolver" in attempted:
            raise ValueError(
                "production config_path_resolver cannot be overridden"
            )
        if "bound_track_assets" in attempted:
            raise ValueError(
                "production bound_track_assets cannot be overridden"
            )
        if "bound_vehicle_contract" in attempted:
            raise ValueError(
                "production bound_vehicle_contract cannot be overridden"
            )
        if "expected_runtime_config_sha256" in attempted:
            raise ValueError(
                "production expected_runtime_config_sha256 cannot be overridden"
            )
        if "evidence_finalizer" in attempted:
            raise ValueError(
                "production evidence_finalizer cannot be overridden"
            )
        raise ValueError(
            "production runner predicates cannot be overridden: {}".format(
                sorted(attempted)
            )
        )
    if not isinstance(manifest, CaseManifest):
        raise TypeError("production manifest must be a CaseManifest")
    config_path_resolver = resolve_config_path
    if not callable(config_path_resolver):
        raise TypeError("config_path_resolver must be callable")
    resolved_configs: Dict[str, Path] = {}

    def cached_config_path(name: str) -> Path:
        if name not in resolved_configs:
            path = Path(config_path_resolver(name)).expanduser()
            if not path.is_absolute():
                raise ValueError(
                    "benchmark runtime config path must be absolute: {}".format(path)
                )
            resolved_configs[name] = path.resolve()
        return resolved_configs[name]

    expected_runtime_config_sha256 = {
        name: _sha256_file(cached_config_path(name))
        for name in ("bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml")
    }
    bag_topics_path = cached_config_path("bag_topics.yaml")
    method_topic_profile = load_method_topic_profile(
        manifest.method,
        config_path=bag_topics_path,
        expected_sha256=expected_runtime_config_sha256["bag_topics.yaml"],
    )
    _validate_production_manifest_shape(manifest)
    manifest = CaseManifest.from_dict(manifest.to_dict())
    bound_vehicle_contract = bind_vehicle_contract(manifest.extra)
    _validate_production_manifest(
        manifest,
        method_topic_profile,
        bound_vehicle_contract,
    )
    bound_track_assets = bind_track_assets(manifest.extra)
    resolved_results_root = Path(results_root).expanduser().resolve()
    events_path = result_directory(resolved_results_root, manifest) / "events.jsonl"
    evidence = MonitorEvidence(
        events_path,
        expected_control_roles=_expected_control_roles(manifest),
        trusted_non_control_roles=_MONITOR_TRUSTED_NON_CONTROL_ROLES,
        required_topics=manifest.topics,
    )
    from .offline_evaluator import finalize_case_evidence

    return CaseRunner(
        manifest=manifest,
        results_root=resolved_results_root,
        repository_root=Path(repository_root),
        readiness_predicate=evidence.relay_guard_ready,
        graph_predicate=evidence.graph_safe,
        relay_guard_evidence=evidence.drain_relay_guard_evidence,
        relay_guard_baseline=evidence.begin_relay_guard,
        post_relay_graph_baseline=evidence.graph_snapshot_generation,
        post_relay_graph_predicate=evidence.post_relay_graph_safe,
        runtime_graph_baseline=evidence.graph_snapshot_generation,
        runtime_graph_predicate=evidence.runtime_graph_safe,
        collision_predicate=evidence.collision_observed,
        startup_probe=ProductionStartupProbe(evidence),
        config_path_resolver=cached_config_path,
        method_topic_profile=method_topic_profile,
        bound_track_assets=bound_track_assets,
        bound_vehicle_contract=bound_vehicle_contract,
        expected_runtime_config_sha256=expected_runtime_config_sha256,
        evidence_finalizer=finalize_case_evidence,
        benchmark_start_time=evidence.benchmark_started_at_s,
        **case_runner_options
    )


def _validate_production_manifest_shape(manifest: CaseManifest) -> None:
    """Reject obvious production omissions before taking the deep snapshot."""

    if (
        manifest.planner_drive_topic != PLANNER_DRIVE_TOPIC
        or manifest.bridge_drive_topic != BRIDGE_DRIVE_TOPIC
    ):
        raise ValueError(
            "production drive endpoints must be {} and {}".format(
                PLANNER_DRIVE_TOPIC, BRIDGE_DRIVE_TOPIC
            )
        )
    required_extra = {
        "map_base",
        "map_yaml",
        "map_image",
        "centerline_csv",
        "benchmark_mode",
        "vehicle_contract_path",
        "vehicle_contract_sha256",
        "ground_truth_odom_topic",
        "command_timeout_s",
        "publish_path",
        "publish_markers",
        "publish_map",
    } | set(RESOLVED_VEHICLE_CONTRACT)
    missing = required_extra - set(manifest.extra)
    if missing:
        raise ValueError(
            "production manifest parameter values are missing: {}".format(
                sorted(missing)
            )
        )


def _validate_production_manifest(
    manifest: CaseManifest,
    method_topic_profile: Mapping[str, str],
    bound_vehicle_contract: BoundVehicleContract,
) -> None:
    verify_bound_vehicle_contract(bound_vehicle_contract)
    if (
        manifest.planner_drive_topic != PLANNER_DRIVE_TOPIC
        or manifest.bridge_drive_topic != BRIDGE_DRIVE_TOPIC
    ):
        raise ValueError(
            "production drive endpoints must be {} and {}".format(
                PLANNER_DRIVE_TOPIC, BRIDGE_DRIVE_TOPIC
            )
        )
    runner_owned = [
        spec
        for spec in manifest.processes
        if spec.role in {"evaluator", "infrastructure"}
    ]
    if runner_owned:
        raise ValueError(
            "production manifest cannot configure runner-owned evaluator or "
            "infrastructure processes"
        )
    optional_runtime_processes = [
        spec.name
        for spec in manifest.processes
        if spec.role in {"simulator", "controller", "relay"}
        and not spec.required
    ]
    if optional_runtime_processes:
        raise ValueError(
            "production runtime processes must be required: {}".format(
                sorted(optional_runtime_processes)
            )
        )
    simulators = [spec for spec in manifest.processes if spec.role == "simulator"]
    controllers = [spec for spec in manifest.processes if spec.role == "controller"]
    if len(simulators) != 1 or len(controllers) != 1:
        raise ValueError(
            "production manifest requires exactly one simulator and controller"
        )
    required_extra = {
        "map_base",
        "map_yaml",
        "map_image",
        "centerline_csv",
        "benchmark_mode",
        "ground_truth_odom_topic",
        "command_timeout_s",
        "publish_path",
        "publish_markers",
        "publish_map",
        "vehicle_contract_path",
        "vehicle_contract_sha256",
    } | set(RESOLVED_VEHICLE_CONTRACT)
    missing_extra = required_extra - set(manifest.extra)
    if missing_extra:
        raise ValueError(
            "production manifest parameter values are missing: {}".format(
                sorted(missing_extra)
            )
        )
    expected_flags = {
        "benchmark_mode": True,
        "publish_path": False,
        "publish_markers": False,
        "publish_map": False,
    }
    if "benchmark_hold_until_command" in manifest.extra:
        expected_flags["benchmark_hold_until_command"] = bool(
            manifest.extra["benchmark_hold_until_command"]
        )
    for name, expected in expected_flags.items():
        if manifest.extra[name] is not expected:
            raise ValueError(
                "production manifest parameter {} must be {}".format(name, expected)
            )
    for name in ("map_base", "map_yaml", "map_image", "centerline_csv"):
        value = manifest.extra[name]
        if not isinstance(value, str) or not value.startswith("/"):
            raise ValueError(
                "production manifest parameter {} must be an absolute path".format(name)
            )
    expected_map_yaml = Path(str(manifest.extra["map_base"]) + ".yaml").resolve()
    actual_map_yaml = Path(str(manifest.extra["map_yaml"])).resolve()
    if actual_map_yaml != expected_map_yaml:
        raise ValueError("production map_yaml must match map_base")
    expected_topics = tuple(method_topic_profile)
    if manifest.topics != expected_topics:
        raise ValueError(
            "production topics must exactly match the ordered method topic profile"
        )
    contract = bound_vehicle_contract.contract
    expected_vehicle_geometry = {
        "vehicle_length": contract.length_m,
        "vehicle_width": contract.width_m,
        "vehicle_wheelbase": contract.wheelbase_m,
        "vehicle_lf": contract.lf_m,
        "vehicle_lr": contract.lr_m,
        "laser_x_offset": contract.laser_x_offset_m,
    }
    if (
        Path(manifest.extra["vehicle_contract_path"]).resolve()
        != bound_vehicle_contract.path
        or manifest.extra["vehicle_contract_sha256"]
        != bound_vehicle_contract.sha256
    ):
        raise ValueError(
            "production vehicle contract binding disagrees with loaded authority"
        )
    for name, expected in expected_vehicle_geometry.items():
        value = manifest.extra[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not math.isclose(
                float(value), float(expected), rel_tol=0.0, abs_tol=1.0e-12
            )
        ):
            raise ValueError(
                "production vehicle geometry {} must equal {}".format(name, expected)
            )
    ground_truth_topic = manifest.extra["ground_truth_odom_topic"]
    if (
        not isinstance(ground_truth_topic, str)
        or not ground_truth_topic.startswith("/")
        or ground_truth_topic == "/drive"
    ):
        raise ValueError(
            "production manifest parameter ground_truth_odom_topic is invalid"
        )
    profile_ground_truth_topics = tuple(
        topic for topic in method_topic_profile if "ground_truth" in topic.lower()
    )
    if profile_ground_truth_topics != (ground_truth_topic,):
        raise ValueError(
            "production ground_truth_odom_topic must match the method topic profile"
        )
    command_timeout = manifest.extra["command_timeout_s"]
    if (
        not isinstance(command_timeout, (int, float))
        or isinstance(command_timeout, bool)
        or not math.isfinite(float(command_timeout))
        or float(command_timeout) <= 0.0
    ):
        raise ValueError("production command_timeout_s parameter must be positive")

    simulator_parameters = ros_parameters(simulators[0].argv)
    expected_simulator = {
        "benchmark_mode": "true",
        "vehicle_contract_path": str(bound_vehicle_contract.path),
        "vehicle_contract_sha256": bound_vehicle_contract.sha256,
        "map_base": str(manifest.extra["map_base"]),
        "centerline_csv": str(manifest.extra["centerline_csv"]),
        "drive_topic": manifest.bridge_drive_topic,
        "scan_topic": "/scan",
        "odom_topic": "/odom",
        "ground_truth_odom_topic": str(
            manifest.extra["ground_truth_odom_topic"]
        ),
        "auto_reset_on_collision": "false",
        "publish_path": "false",
        "publish_markers": "false",
        "publish_map": "false",
        "use_sim_time": "false",
    }
    if "benchmark_hold_until_command" in manifest.extra:
        expected_simulator["benchmark_hold_until_command"] = str(
            bool(manifest.extra["benchmark_hold_until_command"])
        ).lower()
    for name, expected in expected_simulator.items():
        if simulator_parameters.get(name, "").lower() != expected.lower():
            raise ValueError(
                "production simulator parameter {} is not fully resolved".format(name)
            )
    for name, expected in expected_vehicle_geometry.items():
        try:
            observed = float(simulator_parameters[name])
        except (KeyError, ValueError):
            raise ValueError(
                "production simulator vehicle parameter {} is not resolved".format(
                    name
                )
            )
        if not math.isclose(
            observed, float(expected), rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise ValueError(
                "production simulator vehicle parameter {} disagrees with "
                "the loaded contract".format(name)
            )
    try:
        resolved_timeout = float(simulator_parameters["command_timeout_s"])
    except (KeyError, ValueError):
        raise ValueError(
            "production simulator parameter command_timeout_s is not resolved"
        )
    if resolved_timeout != float(command_timeout):
        raise ValueError(
            "production simulator parameter command_timeout_s disagrees with manifest"
        )

    controller_parameters = ros_parameters(controllers[0].argv)
    controller_payload = tuple(controllers[0].argv[2:4])
    output_parameter = (
        "drive_topic"
        if controller_payload
        in {
            ("spaceracing_2026", "mapless_rh_highspeed"),
            ("spaceracing_2026", "mapless_rh_highspeed_fresh"),
            ("spaceracing_2026", "mapless_rh_continuous"),
            ("spaceracing_2026", "mapless_rh_local_time_gain"),
            ("spaceracing_2026", "mapless_rh_sn_lptg"),
            ("spaceracing_2026", "mapless_rh_sn_lptg_async_shadow"),
            ("spaceracing_2026", "mapless_rh_sn_lptg_async_active"),
            ("spaceracing_2026", "bdevan5_ftg_functional"),
            ("spaceracing_2026", "disparity_extender_functional"),
            ("spaceracing_2026", "global_centerline_pure_pursuit"),
            ("vda_rhp_benchmark", "vda_rhp_battle_fast2_baseline"),
        }
        else "output_topic"
    )
    if (
        controller_parameters.get(output_parameter)
        != manifest.planner_drive_topic
    ):
        raise ValueError(
            "production controller parameter {} is not fully resolved".format(
                output_parameter
            )
        )
    if controller_parameters.get("use_sim_time", "").lower() != "false":
        raise ValueError("production controller parameter use_sim_time must be false")

    relays = [spec for spec in manifest.processes if spec.role == "relay"]
    if manifest.relay_enabled and len(relays) != 1:
        raise ValueError("production relay requires exactly one manifest relay process")
    if not manifest.relay_enabled and relays:
        raise ValueError("production manifest contains a disabled relay process")
    if relays:
        relay_argv = relays[0].argv
        if tuple(relay_argv[2:4]) != (
            "vda_rhp_benchmark",
            "vda_rhp_run_case",
        ) or "--relay" not in relay_argv:
            raise ValueError("production relay payload is not approved")
        for option, expected in (
            ("--input-topic", manifest.planner_drive_topic),
            ("--output-topic", manifest.bridge_drive_topic),
        ):
            try:
                index = relay_argv.index(option)
                value = relay_argv[index + 1]
            except (ValueError, IndexError):
                raise ValueError("production relay parameter {} is missing".format(option))
            if value != expected:
                raise ValueError(
                    "production relay parameter {} disagrees with manifest".format(
                        option
                    )
                )


def _load_case_from_cli(arguments: argparse.Namespace) -> CaseManifest:
    with Path(arguments.manifest).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    manifest = CaseManifest.from_dict(raw)
    options = HostRunOptions.from_mapping(
        {
            "run_id": arguments.run_id,
            "method": arguments.method,
            "track": arguments.track,
            "seed": arguments.seed,
            "ros_domain_id": arguments.domain,
            "vehicle_ros_domain_id": arguments.vehicle_domain,
            "ros_localhost_only": arguments.ros_localhost_only == "1",
        }
    )
    for name, value in options.manifest_overrides().items():
        if getattr(manifest, name) != value:
            raise ValueError(
                "CLI {} disagrees with registered manifest".format(name)
            )
    return manifest


def _validated_internal_mode_arguments(
    argv: Sequence[str],
) -> Tuple[Tuple[str, ...], List[str]]:
    payload = (
        "ros2",
        "run",
        "vda_rhp_benchmark",
        "vda_rhp_run_case",
    ) + tuple(argv)
    validate_process_payload(payload)
    application, ros_tail = split_and_validate_ros_arguments(argv)
    normalized_tail = ("-p", "use_sim_time:=false")
    if ros_tail != normalized_tail:
        raise ValueError(
            "internal child ROS arguments must be normalized use_sim_time=false"
        )
    return application, ["--ros-args"] + list(ros_tail)


def _monitor_main(argv: Sequence[str]) -> int:
    application, ros_arguments = _validated_internal_mode_arguments(argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--monitor", action="store_true", required=True)
    parser.add_argument("--events-path", required=True)
    parser.add_argument(
        "--status-topic", default="/f1tenth_gym/experiment_status"
    )
    parser.add_argument("--planner-topic", default="/drive_vda_shadow")
    arguments = parser.parse_args(application)
    events_path = Path(arguments.events_path)
    manifest_path = events_path.parent / "manifest.yaml"
    with manifest_path.open("r", encoding="utf-8") as stream:
        monitor_manifest = CaseManifest.from_dict(yaml.safe_load(stream))
    expected_control_roles = _expected_control_roles(monitor_manifest)
    expected_controller_roles = {
        node_name: role
        for node_name, role in expected_control_roles.items()
        if role == "controller"
    }

    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from rclpy.node import Node
    from vda_rhp_msgs.msg import ExperimentStatus

    class ExperimentStatusMonitor(Node):
        def __init__(self) -> None:
            super().__init__("vda_rhp_experiment_status_monitor")
            self._events_path = events_path
            self._collision_latched = False
            self._status_transitions = StatusTransitionFilter()
            self._graph_transitions = GraphTransitionFilter()
            self._status_generation = 0
            self._graph_generation = 0
            self._subscription = self.create_subscription(
                ExperimentStatus,
                arguments.status_topic,
                self._status_callback,
                10,
            )
            self._planner_command_received = False
            self._planner_command_sampled = False
            self._controller_graph_accepted = False
            self._post_relay_graph_accepted = False
            self._prestart_status_seen = False
            self._benchmark_started = False
            self._benchmark_start_rejected = False
            self._planner_subscription = self.create_subscription(
                AckermannDriveStamped,
                arguments.planner_topic,
                self._planner_callback,
                10,
            )
            self._graph_timer = self.create_timer(0.1, self._sample_graph)

        def _planner_callback(self, message: Any) -> None:
            if (
                self._planner_command_sampled
                or self._status_generation <= 0
                or self._graph_generation <= 0
                or not self._controller_graph_accepted
            ):
                return
            finite = _ackermann_command_is_finite(message)
            append_monitor_event(
                self._events_path,
                "planner_command_sample",
                finite=finite,
                status_generation=self._status_generation,
                graph_generation=self._graph_generation,
            )
            self._planner_command_received = finite
            self._planner_command_sampled = True

        def _status_callback(self, message: Any) -> None:
            sim_step = int(message.sim_step)
            transition = self._status_transitions.observe(
                bool(message.collision),
                int(message.collision_count),
                int(message.reset_count),
                int(message.sim_step),
                float(message.sim_time_s),
                float(message.wall_elapsed_s),
                float(message.real_time_factor),
            )
            self._status_generation += 1
            if transition is not None:
                append_monitor_event(
                    self._events_path,
                    "experiment_status_sample",
                    **transition
                )
            if sim_step == 0 and not self._benchmark_started:
                self._prestart_status_seen = True
            elif sim_step > 0 and not self._benchmark_started:
                valid_start = (
                    self._prestart_status_seen
                    and sim_step == 1
                    and self._post_relay_graph_accepted
                    and math.isclose(
                        float(message.sim_time_s),
                        0.02,
                        rel_tol=0.0,
                        abs_tol=1.0e-9,
                    )
                    and float(message.wall_elapsed_s) >= 0.0
                )
                if valid_start:
                    self._benchmark_started = True
                    append_monitor_event(
                        self._events_path,
                        "benchmark_run_started",
                        status_generation=self._status_generation,
                        graph_generation=self._graph_generation,
                        sim_step=sim_step,
                        sim_time_s=float(message.sim_time_s),
                        wall_elapsed_s=float(message.wall_elapsed_s),
                    )
                elif not self._benchmark_start_rejected:
                    self._benchmark_start_rejected = True
                    append_monitor_event(
                        self._events_path,
                        "benchmark_run_start_rejected",
                        status_generation=self._status_generation,
                        graph_generation=self._graph_generation,
                        sim_step=sim_step,
                        prestart_status_seen=self._prestart_status_seen,
                        post_relay_graph_accepted=(
                            self._post_relay_graph_accepted
                        ),
                    )
            unsafe = (
                bool(message.collision)
                or int(message.collision_count) > 0
                or int(message.reset_count) > 0
            )
            if unsafe and not self._collision_latched:
                self._collision_latched = True
                append_external_collision_event(
                    self._events_path, time.monotonic()
                )

        def _sample_graph(self) -> None:
            def has_publisher(topic: str) -> bool:
                try:
                    return bool(
                        tuple(self.get_publishers_info_by_topic(topic))
                    )
                except Exception:
                    return False

            availability = {
                "scan_publisher": has_publisher("/scan"),
                "odom_publisher": has_publisher("/odom"),
                "status_publisher": has_publisher(arguments.status_topic),
                "planner_output_publisher": has_publisher(
                    arguments.planner_topic
                ),
                "forbidden_drive_publisher": has_publisher("/drive"),
            }
            relay_publisher = has_publisher(BRIDGE_DRIVE_TOPIC)
            relay_expected = any(
                role == "relay" for role in expected_control_roles.values()
            )
            post_relay = relay_expected and relay_publisher
            required_role_counts = {
                "controller": 1,
                "relay": 1 if post_relay else 0,
            }
            # The recorder is intentionally launched only after the simulator,
            # controller, monitor graph, and first finite controller command
            # are ready.  Validate the smaller trusted preflight graph until
            # the exact rosbag node appears, then require the complete graph.
            try:
                graph_nodes = tuple(self.get_node_names_and_namespaces())
                recorder_visible = any(
                    name == _RECORDER_NODE_FQN.lstrip("/") and namespace == "/"
                    for name, namespace in graph_nodes
                )
            except Exception:
                recorder_visible = True
            trusted_roles = (
                _MONITOR_TRUSTED_NON_CONTROL_ROLES
                if recorder_visible
                else _PRE_RECORDER_TRUSTED_NON_CONTROL_ROLES
            )
            verdict = inspect_controller_graph(
                self,
                planner_topic=arguments.planner_topic,
                bridge_topic=BRIDGE_DRIVE_TOPIC,
                required_role_counts=required_role_counts,
                expected_control_roles=(
                    expected_control_roles
                    if post_relay
                    else expected_controller_roles
                ),
                trusted_non_control_roles=trusted_roles,
            )
            recorder_topics_ready = _recorder_has_required_subscriptions(
                verdict,
                monitor_manifest.topics,
            )
            next_controller_graph_accepted = bool(
                required_role_counts == {"controller": 1, "relay": 0}
                and availability["scan_publisher"]
                and availability["odom_publisher"]
                and availability["status_publisher"]
                and availability["planner_output_publisher"]
                and not availability["forbidden_drive_publisher"]
                and verdict.accepted
            )
            if (
                self._controller_graph_accepted
                and not next_controller_graph_accepted
                and not post_relay
            ):
                self._planner_command_received = False
                self._planner_command_sampled = False
            self._controller_graph_accepted = next_controller_graph_accepted
            self._post_relay_graph_accepted = bool(
                post_relay
                and recorder_topics_ready
                and availability["scan_publisher"]
                and availability["odom_publisher"]
                and availability["status_publisher"]
                and availability["planner_output_publisher"]
                and not availability["forbidden_drive_publisher"]
                and verdict.accepted
            )
            sample = {
                "schema_version": 1,
                "availability": availability,
                "graph_verdict": verdict.to_dict(),
            }
            transition = self._graph_transitions.observe(sample)
            if transition is not None:
                append_monitor_event(
                    self._events_path,
                    "experiment_graph_snapshot",
                    **transition
                )
            self._graph_generation += 1
            append_monitor_event(
                self._events_path,
                "relay_guard_evidence",
                status_generation=self._status_generation,
                graph_generation=self._graph_generation,
                ready=self._status_generation > 0,
                graph_safe=(
                    availability["scan_publisher"]
                    and availability["odom_publisher"]
                    and availability["status_publisher"]
                    and availability["planner_output_publisher"]
                    and recorder_topics_ready
                    and not availability["forbidden_drive_publisher"]
                    and verdict.accepted
                ),
            )

    rclpy.init(args=ros_arguments)
    node = ExperimentStatusMonitor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


def _relay_main(argv: Sequence[str]) -> int:
    if "--events-path" in argv:
        raise ValueError("relay event channel is runner-owned")
    application, ros_arguments = _validated_internal_mode_arguments(argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--relay", action="store_true", required=True)
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output-topic", required=True)
    arguments = parser.parse_args(application)
    events_path_value = os.environ.get("VDA_RHP_EVENTS_PATH")
    if not events_path_value:
        raise ValueError("relay requires its case event channel")
    events_path = Path(events_path_value)
    if not events_path.is_absolute() or not events_path.is_file():
        raise ValueError("relay case event channel must be an existing absolute file")
    for name, topic in (
        ("input_topic", arguments.input_topic),
        ("output_topic", arguments.output_topic),
    ):
        if not topic.startswith("/") or topic == "/drive":
            raise ValueError("{} must be a private absolute topic".format(name))
    if arguments.input_topic == arguments.output_topic:
        raise ValueError("relay input and output topics must differ")
    gated_value = os.environ.get("VDA_RHP_GATED_RELAY", "0")
    if gated_value not in {"0", "1"}:
        raise ValueError("VDA_RHP_GATED_RELAY must equal 0 or 1")
    gated = gated_value == "1"

    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from rclpy.node import Node

    class PrivateDriveRelay(Node):
        def __init__(self) -> None:
            super().__init__("vda_rhp_private_drive_relay")
            self._arm_event = RunnerArmEventLatch(events_path)
            self._io = PrivateDriveRelayIO(
                self,
                message_type=AckermannDriveStamped,
                input_topic=arguments.input_topic,
                output_topic=arguments.output_topic,
                ready_callback=lambda: append_monitor_event(
                    events_path, "relay_ready"
                ),
                armed_callback=lambda: append_relay_event(
                    events_path, "relay_armed"
                ),
                gated=gated,
            )
            self._arm_timer = (
                self.create_timer(0.01, self._poll_arm) if gated else None
            )

        def _poll_arm(self) -> None:
            if self._io.armed:
                return
            if self._arm_event():
                self._io.request_arm()

    rclpy.init(args=ros_arguments)
    node = PrivateDriveRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    resolved_argv = list(sys.argv[1:] if argv is None else argv)
    if "--monitor" in resolved_argv:
        return _monitor_main(resolved_argv)
    if "--relay" in resolved_argv:
        return _relay_main(resolved_argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--domain", required=True, type=int)
    parser.add_argument("--vehicle-domain", required=True, type=int)
    parser.add_argument("--ros-localhost-only", required=True, choices=("1",))
    arguments = parser.parse_args(resolved_argv)
    manifest = _load_case_from_cli(arguments)
    repository_start = Path(
        os.environ.get("VDA_RHP_WORKSPACE_ROOT", str(Path.cwd()))
    )
    repository_root = discover_repository_root(repository_start)
    runner = build_production_runner(
        manifest=manifest,
        results_root=Path(arguments.results_root),
        repository_root=repository_root,
    )
    result = run_with_signal_handlers(runner)
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
