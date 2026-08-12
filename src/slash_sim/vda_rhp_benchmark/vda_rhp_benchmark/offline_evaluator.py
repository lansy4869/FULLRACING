"""Typed, fail-closed finalization of one completed benchmark case.

This module intentionally imports no ROS package at import time.  ROS message
resolution and CDR deserialization remain behind :func:`finalize_case_evidence`
through the existing strict SQLite bag reader.
"""

from collections.abc import Mapping
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from types import MappingProxyType

import yaml

from vda_rhp_core.vehicle_contract import (
    VehicleContract,
    load_vehicle_contract,
    validate_vehicle_contract,
)
from vda_rhp_core.ltv_mpc import TRACKER_BACKEND_IDENTITY

from .bag_reader import BagValidationError, read_bag
from .graph_guard import GraphVerdict
from .map_clearance import MapClearanceEvaluator, Pose2D, scan_footprint_clearance
from .manifest import ros_parameters
from .metrics import CaseMetrics, ClearanceMeasurement, compute_case_metrics
from .runtime_config import (
    load_gate_set,
    load_method_topic_profile,
    validate_gate_set_vehicle_contract,
)
from .verdict import (
    CaseEvidence,
    GateSet,
    GraphIdentityContract,
    Verdict,
    evaluate_case,
)


_CORE_TOPIC_TYPES = MappingProxyType(
    {
        "/scan": "sensor_msgs/msg/LaserScan",
        "/odom": "nav_msgs/msg/Odometry",
        "/drive_vda_shadow": "ackermann_msgs/msg/AckermannDriveStamped",
        "/f1tenth_gym/experiment_status": (
            "vda_rhp_msgs/msg/ExperimentStatus"
        ),
        "/vda_benchmark/ground_truth/odom": "nav_msgs/msg/Odometry",
    }
)
_FOUNDATION_METHODS = frozenset(
    {
        "battle_fast2_download_baseline",
        "bdevan5_ftg_functional",
        "disparity_extender_functional",
        "global_centerline_pure_pursuit",
        "mapless_rh_highspeed_hybrid",
        "mapless_rh_highspeed_hybrid_fresh",
        "mapless_rh_continuous_v8",
        "mapless_rh_local_time_gain_v9",
        "mapless_rh_sn_lptg_v10",
        "mapless_rh_sn_lptg_async_shadow_v11",
        "mapless_rh_sn_lptg_async_active_v12",
        "zero_command",
    }
)
_PLANNER_TOPIC_TYPES = MappingProxyType(
    {
        "/vda_rhp/planner_debug": "vda_rhp_msgs/msg/PlannerDebug",
        "/vda_rhp/planner_profiling": "vda_rhp_msgs/msg/PlannerProfiling",
    }
)
_GRAPH_AVAILABILITY_FIELDS = frozenset(
    {
        "scan_publisher",
        "odom_publisher",
        "status_publisher",
        "planner_output_publisher",
        "forbidden_drive_publisher",
    }
)
_SIGNAL_EVENTS = frozenset({"sigint_sent", "sigterm_sent", "sigkill_sent"})
_CLOSED_BAG_SUFFIXES = (
    "-wal",
    "-shm",
    "-journal",
    ".wal",
    ".shm",
    ".journal",
    ".tmp",
    ".active",
)
_GRAPH_HEARTBEAT_MAX_GAP_S = 0.5
_GRAPH_EVENT_BOUNDARY_TOLERANCE_S = 0.1
_NATIVE_TOPIC_MAX_GAP_NS = 1_000_000_000
_NATIVE_SOURCE_TOPIC_MAX_GAP_S = 1.0
_NATIVE_SOURCE_RECEIPT_MAX_SKEW_S = 1.0
_SPARSE_EVENT_EVIDENCE_TOPICS = frozenset(
    {"/vda_rhp/committed_trajectory"}
)
_HEADERLESS_RECEIPT_ONLY_TOPICS = frozenset(
    {
        "/battle_fast2/adaptive_speed_debug",
        "/mapless_rh/continuous_state",
        "/mapless_rh/local_time_gain_state",
        "/mapless_rh/sn_lptg_state",
        "/mapless_rh/sn_lptg_handoff_state",
    }
)
_SIMULATOR_FRAME_TOPICS = frozenset(
    {
        "/scan",
        "/odom",
        "/f1tenth_gym/experiment_status",
        "/vda_benchmark/ground_truth/odom",
    }
)
_RUN_DURATION_COVERAGE_TOLERANCE_S = 1.0
_EVIDENCE_STAMP_ALIGNMENT_TOLERANCE_S = 1.0e-6
_TERMINAL_PARTIAL_PLANNER_MAX_LAG_NS = 250_000_000
_PLANAR_TOLERANCE = 1.0e-6
_QUATERNION_NORM_TOLERANCE = 1.0e-6
_MINIMUM_PATH_SEGMENT_M = 1.0e-6
_MINIMUM_COMMITTED_PATH_ARC_LENGTH_M = 0.35
_MAXIMUM_PATH_POINTS = 4096
_MAXIMUM_PATH_ARC_LENGTH_M = 100.0


class EvidenceFinalizationError(RuntimeError):
    """Raised when raw case evidence cannot be finalized safely."""


def _absolute_path(value, label):
    try:
        path = Path(value)
    except TypeError as error:
        raise TypeError("{} must be path-like".format(label)) from error
    if not path.is_absolute():
        raise ValueError("{} must be absolute".format(label))
    return path.resolve()


def _positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("{} must be a positive integer".format(label))
    return value


def _normalize_pgids(value, label, allow_empty=False):
    if not isinstance(value, tuple):
        raise TypeError("{} must be a tuple".format(label))
    normalized = tuple(_positive_int(item, label) for item in value)
    if not allow_empty and not normalized:
        raise ValueError("{} must not be empty".format(label))
    if len(set(normalized)) != len(normalized):
        raise ValueError("{} contains duplicate process groups".format(label))
    return normalized


@dataclass(frozen=True)
class FileBinding:
    """One immutable regular-file identity consumed by finalization."""

    path: Path
    sha256: str

    def __post_init__(self):
        path = _absolute_path(self.path, "file binding path")
        digest = self.sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("file binding SHA256 must be 64 lowercase hex digits")
        object.__setattr__(self, "path", path)


@dataclass(frozen=True)
class ArtifactBinding:
    """Path, digest, and byte length of one generated evidence artifact."""

    path: Path
    sha256: str
    size_bytes: int

    def __post_init__(self):
        file_binding = FileBinding(path=self.path, sha256=self.sha256)
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes <= 0
        ):
            raise ValueError("artifact binding size must be a positive integer")
        object.__setattr__(self, "path", file_binding.path)


@dataclass(frozen=True)
class CleanupProof:
    """Runner-owned proof that all process groups, including rosbag, stopped."""

    recorder_pgid: int
    expected_pgids: tuple
    absent_pgids: tuple
    recorder_sigint_sent: bool
    cleanup_complete: bool
    cleanup_evidence_failures: tuple

    def __post_init__(self):
        _positive_int(self.recorder_pgid, "recorder_pgid")
        object.__setattr__(
            self,
            "expected_pgids",
            _normalize_pgids(self.expected_pgids, "expected_pgids"),
        )
        object.__setattr__(
            self,
            "absent_pgids",
            _normalize_pgids(self.absent_pgids, "absent_pgids", allow_empty=True),
        )
        if type(self.recorder_sigint_sent) is not bool:
            raise TypeError("recorder_sigint_sent must be boolean")
        if type(self.cleanup_complete) is not bool:
            raise TypeError("cleanup_complete must be boolean")
        if not isinstance(self.cleanup_evidence_failures, tuple):
            raise TypeError("cleanup_evidence_failures must be a tuple")
        for item in self.cleanup_evidence_failures:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or not all(isinstance(value, str) and value for value in item)
            ):
                raise ValueError(
                    "cleanup_evidence_failures entries must be "
                    "(operation, error_type) tuples"
                )


@dataclass(frozen=True)
class RunOutcome:
    """Primary runner outcome retained independently of offline evaluation."""

    status: str
    reason: str

    def __post_init__(self):
        for name in ("status", "reason"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError("run outcome {} must be non-empty".format(name))
        if not all(
            character.isalnum() or character in {"_", "-"}
            for character in self.status
        ):
            raise ValueError("run outcome status contains unsafe characters")


def _normalize_required_topics(value):
    if isinstance(value, Mapping):
        items = tuple(value.items())
    elif isinstance(value, tuple):
        items = value
    else:
        raise TypeError("required_topics must be a mapping or tuple")
    if not items:
        raise ValueError("required_topics must not be empty")
    normalized = []
    seen = set()
    for item in items:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("required_topics entries must be pairs")
        topic, type_name = item
        if (
            not isinstance(topic, str)
            or not topic.startswith("/")
            or topic == "/"
            or topic in seen
            or not isinstance(type_name, str)
            or "/msg/" not in type_name
        ):
            raise ValueError("required_topics contains an invalid contract")
        seen.add(topic)
        normalized.append((topic, type_name))
    return tuple(normalized)


@dataclass(frozen=True)
class FinalizationRequest:
    """Every manifest-bound input needed to finalize one case."""

    case_directory: Path
    method: str
    required_topics: object
    gates: GateSet
    vehicle_contract: VehicleContract
    vehicle_contract_binding: FileBinding
    map_yaml_binding: FileBinding
    map_image_binding: FileBinding
    runtime_bindings: tuple
    prepared_input_bindings: tuple
    relay_enabled: bool
    graph_identity_contract: GraphIdentityContract
    cleanup: CleanupProof
    outcome: RunOutcome
    defer_verdict_commit: bool = False

    def __post_init__(self):
        object.__setattr__(
            self,
            "case_directory",
            _absolute_path(self.case_directory, "case_directory"),
        )
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("method must be a non-empty string")
        object.__setattr__(
            self,
            "required_topics",
            _normalize_required_topics(self.required_topics),
        )
        if not isinstance(self.gates, GateSet):
            raise TypeError("gates must be a GateSet")
        if not isinstance(self.vehicle_contract, VehicleContract):
            raise TypeError("vehicle_contract must be a VehicleContract")
        for name in (
            "vehicle_contract_binding",
            "map_yaml_binding",
            "map_image_binding",
        ):
            if not isinstance(getattr(self, name), FileBinding):
                raise TypeError("{} must be a FileBinding".format(name))
        if (
            not isinstance(self.runtime_bindings, tuple)
            or not self.runtime_bindings
            or any(
                not isinstance(binding, FileBinding)
                for binding in self.runtime_bindings
            )
        ):
            raise TypeError("runtime_bindings must be a non-empty FileBinding tuple")
        if (
            not isinstance(self.prepared_input_bindings, tuple)
            or any(
                not isinstance(binding, FileBinding)
                for binding in self.prepared_input_bindings
            )
        ):
            raise TypeError(
                "prepared_input_bindings must be a FileBinding tuple"
            )
        prepared_by_name = {
            binding.path.name: binding
            for binding in self.prepared_input_bindings
        }
        if (
            len(prepared_by_name) != len(self.prepared_input_bindings)
            or set(prepared_by_name) != {"manifest.yaml", "params.yaml"}
            or any(
                binding.path != self.case_directory / name
                for name, binding in prepared_by_name.items()
            )
        ):
            raise ValueError(
                "prepared_input_bindings must bind this case's exact "
                "manifest.yaml and params.yaml"
            )
        paths = tuple(
            binding.path
            for binding in (
                self.vehicle_contract_binding,
                self.map_yaml_binding,
                self.map_image_binding,
            ) + self.runtime_bindings + self.prepared_input_bindings
        )
        if len(set(paths)) != len(paths):
            raise ValueError("file bindings contain duplicate paths")
        if type(self.relay_enabled) is not bool:
            raise TypeError("relay_enabled must be boolean")
        if not isinstance(self.graph_identity_contract, GraphIdentityContract):
            raise TypeError(
                "graph_identity_contract must be a GraphIdentityContract"
            )
        if not isinstance(self.cleanup, CleanupProof):
            raise TypeError("cleanup must be a CleanupProof")
        if not isinstance(self.outcome, RunOutcome):
            raise TypeError("outcome must be a RunOutcome")
        if type(self.defer_verdict_commit) is not bool:
            raise TypeError("defer_verdict_commit must be boolean")


@dataclass(frozen=True)
class StatusSample:
    timestamp_ns: int
    source_stamp_s: float
    source_stamp_ns: int
    sim_step: int
    sim_time_s: float
    wall_elapsed_s: float
    real_time_factor: float
    collision: bool
    collision_count: int
    reset_count: int
    progress_m: float
    lap_count: int
    rejected_progress_jump_count: int
    current_lap_time_s: float
    last_lap_time_s: float
    last_command_source_stamp_ns: int
    command_transport_age_valid: bool
    command_transport_age_ms: float


@dataclass(frozen=True)
class ActiveRunWindow:
    """Status-authorized physical interval inside the hash-bound raw bag."""

    start_ns: int
    end_ns: int
    first_status_ns: int
    causal_command_source_stamp_ns: int
    prestart_status_count: int
    leading_planner_path_included: bool


@dataclass(frozen=True)
class CommandSample:
    timestamp_ns: int
    source_stamp_s: float
    finite: bool
    speed_mps: float
    steering_rad: float


@dataclass(frozen=True)
class ScanSample:
    timestamp_ns: int
    source_stamp_s: float
    clearance: ClearanceMeasurement


@dataclass(frozen=True)
class OdometrySample:
    timestamp_ns: int
    source_stamp_s: float
    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float


@dataclass(frozen=True)
class CommittedTrajectorySample:
    timestamp_ns: int
    source_stamp_s: float
    source_stamp_ns: int
    point_count: int
    arc_length_m: float


@dataclass(frozen=True)
class PlannerDebugSample:
    timestamp_ns: int
    source_stamp_s: float
    candidate_total: int
    candidate_feasible: int
    tracker_backend_identity: str
    committed_valid: bool
    commit_reused: bool
    trajectory_switched: bool
    commit_reason: str
    commit_progress: float
    commit_displacement_m: float
    commit_discontinuity_m: float
    fallback: bool
    emergency_brake: bool
    reported_clearance_valid: bool
    reported_clearance_m: float
    curvature_1pm: float
    curvature_rate_1pm2: float
    lateral_error_m: float
    heading_error_rad: float
    tracking_error_valid: bool
    adaptive_enabled: bool
    adaptive_evaluated: bool
    adaptive_consistency_valid: bool
    adaptive_consistency: float
    adaptive_triggered: bool
    adaptive_consecutive: int
    adaptive_hold_elapsed_s: float
    adaptive_hold_satisfied: bool
    mpc_attempted: bool
    mpc_success: bool
    mpc_status: str
    mpc_deadline_missed: bool
    mpc_workspace_reused: bool


@dataclass(frozen=True)
class PlannerProfilingSample:
    timestamp_ns: int
    source_stamp_s: float
    frame_sequence: int
    mpc_solve_s: float
    total_s: float
    deadline_s: float
    scan_stamp_valid: bool
    odom_stamp_valid: bool
    scan_stamp_s: float
    scan_stamp_ns: int
    odom_stamp_s: float
    odom_stamp_ns: int
    scan_age_s: float
    odom_age_s: float


@dataclass(frozen=True)
class TerminalPartialPlannerFrame:
    """Audit record for one non-atomic planner frame cut by recorder stop."""

    raw_debug_frame_count: int
    raw_profiling_frame_count: int
    raw_committed_trajectory_count: int
    excluded_debug_frame_count: int
    excluded_committed_trajectory_count: int
    terminal_debug_timestamp_ns: object
    last_complete_profiling_timestamp_ns: int
    last_status_timestamp_ns: int
    terminal_debug_after_status_s: object
    terminal_committed_trajectory_timestamp_ns: object
    terminal_committed_trajectory_after_status_s: object


@dataclass(frozen=True)
class OfflineMetricSamples:
    """Native-rate records; topic series deliberately have independent sizes."""

    status: tuple
    commands: tuple
    scans: tuple
    odometry: tuple
    ground_truth: tuple
    committed_trajectories: tuple = ()
    planner_debug: tuple = ()
    planner_profiling: tuple = ()
    terminal_partial_planner_frame: object = None


@dataclass(frozen=True)
class DeferredVerdictCommit:
    """Bound pending verdict installed only after the terminal case event."""

    pending_path: Path
    final_path: Path
    sha256: str
    events_path: Path
    events_prefix_sha256: str
    events_prefix_size_bytes: int
    expected_terminal_status: str
    expected_terminal_reason: str
    input_bindings: tuple
    bag_bindings: tuple
    artifact_bindings: tuple

    def __post_init__(self):
        pending = _absolute_path(self.pending_path, "pending verdict path")
        final = _absolute_path(self.final_path, "final verdict path")
        if (
            pending.parent != final.parent
            or pending.name != ".verdict.md.pending"
            or final.name != "verdict.md"
        ):
            raise ValueError("deferred verdict paths are invalid")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.sha256
            )
        ):
            raise ValueError("deferred verdict SHA256 is invalid")
        events_path = _absolute_path(self.events_path, "events path")
        if events_path != final.parent / "events.jsonl":
            raise ValueError("deferred events path is invalid")
        if (
            not isinstance(self.events_prefix_sha256, str)
            or len(self.events_prefix_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.events_prefix_sha256
            )
        ):
            raise ValueError("events prefix SHA256 is invalid")
        if (
            isinstance(self.events_prefix_size_bytes, bool)
            or not isinstance(self.events_prefix_size_bytes, int)
            or self.events_prefix_size_bytes <= 0
        ):
            raise ValueError("events prefix size must be a positive integer")
        RunOutcome(
            status=self.expected_terminal_status,
            reason=self.expected_terminal_reason,
        )
        for name in ("input_bindings", "bag_bindings"):
            bindings = getattr(self, name)
            if (
                not isinstance(bindings, tuple)
                or not bindings
                or any(not isinstance(item, FileBinding) for item in bindings)
            ):
                raise TypeError("{} must be a non-empty FileBinding tuple".format(name))
            if len({item.path for item in bindings}) != len(bindings):
                raise ValueError("{} contains duplicate paths".format(name))
        all_paths = tuple(
            binding.path for binding in self.input_bindings + self.bag_bindings
        )
        if len(set(all_paths)) != len(all_paths) or events_path in all_paths:
            raise ValueError("deferred file bindings overlap")
        bag_parents = {binding.path.parent for binding in self.bag_bindings}
        if len(bag_parents) != 1:
            raise ValueError("deferred bag bindings must share one directory")
        if (
            not isinstance(self.artifact_bindings, tuple)
            or not self.artifact_bindings
            or any(
                not isinstance(item, ArtifactBinding)
                for item in self.artifact_bindings
            )
            or len({item.path for item in self.artifact_bindings})
            != len(self.artifact_bindings)
        ):
            raise TypeError(
                "artifact_bindings must be an ArtifactBinding tuple"
            )
        expected_artifact_names = {
            "graph.json",
            "vehicle_contract.json",
            "metrics.json",
            "metrics.csv",
        }
        if (
            {item.path.name for item in self.artifact_bindings}
            != expected_artifact_names
            or any(
                item.path.parent != final.parent
                for item in self.artifact_bindings
            )
        ):
            raise ValueError(
                "deferred artifact bindings must cover the exact evidence set"
            )
        artifact_paths = tuple(
            binding.path for binding in self.artifact_bindings
        )
        if set(artifact_paths).intersection(all_paths) or events_path in artifact_paths:
            raise ValueError("deferred artifact bindings overlap sealed inputs")
        object.__setattr__(self, "pending_path", pending)
        object.__setattr__(self, "final_path", final)
        object.__setattr__(self, "events_path", events_path)


@dataclass(frozen=True)
class FinalizationResult:
    evidence: CaseEvidence
    verdict: Verdict
    native_samples: OfflineMetricSamples
    artifact_paths: Mapping
    deferred_verdict: object = None

    def __post_init__(self):
        if not isinstance(self.evidence, CaseEvidence):
            raise TypeError("evidence must be CaseEvidence")
        if not isinstance(self.verdict, Verdict):
            raise TypeError("verdict must be Verdict")
        if not isinstance(self.native_samples, OfflineMetricSamples):
            raise TypeError("native_samples must be OfflineMetricSamples")
        if not isinstance(self.artifact_paths, Mapping):
            raise TypeError("artifact_paths must be a mapping")
        if self.deferred_verdict is not None and not isinstance(
            self.deferred_verdict, DeferredVerdictCommit
        ):
            raise TypeError(
                "deferred_verdict must be a DeferredVerdictCommit or None"
            )
        object.__setattr__(
            self, "artifact_paths", MappingProxyType(dict(self.artifact_paths))
        )


def _require_cleanup_proof(proof):
    complete = (
        proof.recorder_pgid in proof.expected_pgids
        and proof.absent_pgids == proof.expected_pgids
        and proof.recorder_sigint_sent
        and proof.cleanup_complete
        and not proof.cleanup_evidence_failures
    )
    if not complete:
        raise EvidenceFinalizationError(
            "cleanup proof is incomplete; offline finalization is forbidden"
        )


def _read_bound_bytes(binding):
    try:
        if not binding.path.is_file() or binding.path.is_symlink():
            raise EvidenceFinalizationError(
                "bound regular file is unavailable: {}".format(binding.path)
            )
        payload = binding.path.read_bytes()
    except OSError as error:
        raise EvidenceFinalizationError(
            "cannot read bound file {}: {}".format(binding.path, error)
        ) from error
    digest = hashlib.sha256(payload).hexdigest()
    if digest != binding.sha256:
        raise EvidenceFinalizationError(
            "bound file SHA256 changed: {}".format(binding.path)
        )
    return payload


def _verify_bindings(request):
    payloads = {}
    for binding in (
        request.vehicle_contract_binding,
        request.map_yaml_binding,
        request.map_image_binding,
    ) + request.runtime_bindings + request.prepared_input_bindings:
        payloads[binding.path] = _read_bound_bytes(binding)
    return payloads


def _validate_runtime_bindings(request, payloads):
    by_name = {}
    for binding in request.runtime_bindings:
        if binding.path.name in by_name:
            raise EvidenceFinalizationError(
                "runtime bindings contain duplicate config filenames"
            )
        by_name[binding.path.name] = binding
    if set(by_name) != {"bag_topics.yaml", "gates.yaml", "rosbag_qos.yaml"}:
        raise EvidenceFinalizationError(
            "runtime bindings must be exactly bag_topics.yaml, gates.yaml, "
            "and rosbag_qos.yaml"
        )
    bag_binding = by_name["bag_topics.yaml"]
    gate_binding = by_name["gates.yaml"]
    try:
        profile = load_method_topic_profile(
            request.method,
            config_path=bag_binding.path,
            expected_sha256=bag_binding.sha256,
        )
        loaded_gates = load_gate_set(
            request.method,
            dict(request.required_topics),
            config_path=gate_binding.path,
            expected_sha256=gate_binding.sha256,
        )
    except (OSError, TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "runtime config semantic reload failed: {}".format(error)
        ) from error
    if tuple(profile.items()) != tuple(request.required_topics):
        raise EvidenceFinalizationError(
            "bag_topics.yaml disagrees with request.required_topics"
        )
    if loaded_gates != request.gates:
        raise EvidenceFinalizationError(
            "gates.yaml disagrees with request.gates"
        )
    try:
        bag_config = yaml.safe_load(payloads[bag_binding.path].decode("utf-8"))
        gate_config = yaml.safe_load(payloads[gate_binding.path].decode("utf-8"))
        qos_config = yaml.safe_load(
            payloads[by_name["rosbag_qos.yaml"].path].decode("utf-8")
        )
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise EvidenceFinalizationError(
            "runtime config YAML is invalid: {}".format(error)
        ) from error
    if request.method == "mapless_rh_continuous_v8":
        profile_name = "foundation_continuous"
    elif request.method == "mapless_rh_local_time_gain_v9":
        profile_name = "foundation_local_time_gain"
    elif request.method == "mapless_rh_sn_lptg_async_active_v12":
        profile_name = "foundation_sn_lptg_async_active"
    elif request.method in {
        "mapless_rh_sn_lptg_v10",
        "mapless_rh_sn_lptg_async_shadow_v11",
    }:
        profile_name = "foundation_sn_lptg"
    elif request.method in _FOUNDATION_METHODS:
        profile_name = "foundation"
    else:
        profile_name = "future_vda_rhp"
    try:
        gate_profile = gate_config[profile_name]
        referenced_profile = gate_profile["required_topics_profile"]
        hard_gates = tuple(gate_profile["hard_gates"])
        referenced_topics = bag_config["methods"][referenced_profile]
    except (KeyError, TypeError) as error:
        raise EvidenceFinalizationError(
            "gate topic-profile authority is invalid"
        ) from error
    expected_hard_gates = (
        "bag_integrity",
        "graph_isolation",
        "vehicle_contract",
        "collision_count",
        "reset_count",
        "command_finite",
        "simulator_and_wall_time",
    )
    if hard_gates != expected_hard_gates:
        raise EvidenceFinalizationError(
            "gates.yaml hard gate authority is invalid"
        )
    if not isinstance(referenced_topics, Mapping) or any(
        referenced_topics.get(topic) != type_name
        for topic, type_name in request.required_topics
    ):
        raise EvidenceFinalizationError(
            "required_topics_profile does not authorize the request topics"
        )
    expected_qos = {
        "/scan": {
            "reliability": "best_effort",
            "durability": "volatile",
            "history": "keep_last",
            "depth": 10,
        }
    }
    if qos_config != expected_qos:
        raise EvidenceFinalizationError(
            "rosbag_qos.yaml does not match the protected scan QoS contract"
        )


def _validate_vehicle_contract_authority(request):
    """Bind the typed object to the exact vehicle YAML consumed at startup."""

    try:
        loaded = load_vehicle_contract(
            request.vehicle_contract_binding.path,
            expected_sha256=request.vehicle_contract_binding.sha256,
        )
        validated = validate_vehicle_contract(request.vehicle_contract)
    except (OSError, TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "vehicle contract binding is invalid: {}".format(error)
        ) from error
    if not validated.semantically_equal(loaded):
        raise EvidenceFinalizationError(
            "typed vehicle contract disagrees with its bound YAML"
        )
    try:
        validate_gate_set_vehicle_contract(request.gates, validated)
    except (TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "vehicle clearance gate binding is invalid: {}".format(error)
        ) from error


def _expected_controller_mode(manifest, method):
    if method == "zero_command":
        return None
    if method == "battle_fast2_download_baseline":
        processes = manifest.get("processes")
        if not isinstance(processes, list):
            raise EvidenceFinalizationError(
                "battle_fast2 baseline manifest must contain controller processes"
            )
        controllers = [
            process
            for process in processes
            if isinstance(process, Mapping)
            and process.get("role") == "controller"
        ]
        if len(controllers) != 1:
            raise EvidenceFinalizationError(
                "battle_fast2 baseline manifest must contain exactly one "
                "controller role"
            )
        argv = controllers[0].get("argv")
        if (
            not isinstance(argv, list)
            or not all(isinstance(item, str) for item in argv)
            or tuple(argv[1:4])
            != (
                "run",
                "vda_rhp_benchmark",
                "vda_rhp_battle_fast2_baseline",
            )
        ):
            raise EvidenceFinalizationError(
                "battle_fast2 baseline manifest controller payload is invalid"
            )
        return None
    if method == "bdevan5_ftg_functional":
        processes = manifest.get("processes")
        if not isinstance(processes, list):
            raise EvidenceFinalizationError(
                "BDEvan5 FTG manifest must contain controller processes"
            )
        controllers = [
            process
            for process in processes
            if isinstance(process, Mapping)
            and process.get("role") == "controller"
        ]
        if len(controllers) != 1:
            raise EvidenceFinalizationError(
                "BDEvan5 FTG manifest must contain exactly one controller role"
            )
        argv = controllers[0].get("argv")
        if (
            not isinstance(argv, list)
            or not all(isinstance(item, str) for item in argv)
            or tuple(argv[1:4])
            != ("run", "spaceracing_2026", "bdevan5_ftg_functional")
        ):
            raise EvidenceFinalizationError(
                "BDEvan5 FTG manifest controller payload is invalid"
            )
        return None
    paper_baseline_payloads = {
        "disparity_extender_functional": (
            "run",
            "spaceracing_2026",
            "disparity_extender_functional",
        ),
        "global_centerline_pure_pursuit": (
            "run",
            "spaceracing_2026",
            "global_centerline_pure_pursuit",
        ),
    }
    if method in paper_baseline_payloads:
        processes = manifest.get("processes")
        if not isinstance(processes, list):
            raise EvidenceFinalizationError(
                "paper baseline manifest must contain controller processes"
            )
        controllers = [
            process
            for process in processes
            if isinstance(process, Mapping)
            and process.get("role") == "controller"
        ]
        if len(controllers) != 1:
            raise EvidenceFinalizationError(
                "paper baseline manifest must contain exactly one controller role"
            )
        argv = controllers[0].get("argv")
        if (
            not isinstance(argv, list)
            or not all(isinstance(item, str) for item in argv)
            or tuple(argv[1:4]) != paper_baseline_payloads[method]
        ):
            raise EvidenceFinalizationError(
                "paper baseline manifest controller payload is invalid"
            )
        return None
    if method in {
        "mapless_rh_highspeed_hybrid",
        "mapless_rh_highspeed_hybrid_fresh",
        "mapless_rh_continuous_v8",
        "mapless_rh_local_time_gain_v9",
        "mapless_rh_sn_lptg_v10",
        "mapless_rh_sn_lptg_async_shadow_v11",
        "mapless_rh_sn_lptg_async_active_v12",
    }:
        processes = manifest.get("processes")
        if not isinstance(processes, list):
            raise EvidenceFinalizationError(
                "mapless high-speed manifest must contain controller processes"
            )
        controllers = [
            process
            for process in processes
            if isinstance(process, Mapping)
            and process.get("role") == "controller"
        ]
        if len(controllers) != 1:
            raise EvidenceFinalizationError(
                "mapless high-speed manifest must contain exactly one "
                "controller role"
            )
        argv = controllers[0].get("argv")
        expected_executable = {
            "mapless_rh_highspeed_hybrid": "mapless_rh_highspeed",
            "mapless_rh_highspeed_hybrid_fresh": (
                "mapless_rh_highspeed_fresh"
            ),
            "mapless_rh_continuous_v8": "mapless_rh_continuous",
            "mapless_rh_local_time_gain_v9": (
                "mapless_rh_local_time_gain"
            ),
            "mapless_rh_sn_lptg_v10": "mapless_rh_sn_lptg",
            "mapless_rh_sn_lptg_async_shadow_v11": (
                "mapless_rh_sn_lptg_async_shadow"
            ),
            "mapless_rh_sn_lptg_async_active_v12": (
                "mapless_rh_sn_lptg_async_active"
            ),
        }[method]
        if (
            not isinstance(argv, list)
            or not all(isinstance(item, str) for item in argv)
            or tuple(argv[1:4])
            != (
                "run",
                "spaceracing_2026",
                expected_executable,
            )
        ):
            raise EvidenceFinalizationError(
                "mapless high-speed manifest controller payload is invalid"
            )
        return None
    processes = manifest.get("processes")
    if not isinstance(processes, list):
        raise EvidenceFinalizationError(
            "future RHP manifest must contain controller processes"
        )
    controllers = [
        process
        for process in processes
        if isinstance(process, Mapping) and process.get("role") == "controller"
    ]
    if len(controllers) != 1:
        raise EvidenceFinalizationError(
            "future RHP manifest must contain exactly one controller role"
        )
    argv = controllers[0].get("argv")
    if (
        not isinstance(argv, list)
        or not all(isinstance(item, str) for item in argv)
        or tuple(argv[1:4])
        != ("run", "vda_rhp_planner", "vda_rhp_controller")
    ):
        raise EvidenceFinalizationError(
            "future RHP manifest controller payload is invalid"
        )
    try:
        parameters = ros_parameters(argv)
    except (TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "future RHP manifest controller parameters are invalid"
        ) from error
    mode = parameters.get("mode")
    if mode not in ("fixed", "adaptive"):
        raise EvidenceFinalizationError(
            "future RHP manifest controller mode must be fixed or adaptive"
        )
    return mode


def _validate_prepared_case_inputs(request, payloads):
    """Cross-check runner-generated startup files against typed authorities."""

    prepared = {
        binding.path.name: binding
        for binding in request.prepared_input_bindings
    }
    try:
        manifest = yaml.safe_load(
            payloads[prepared["manifest.yaml"].path].decode("utf-8")
        )
        params = yaml.safe_load(
            payloads[prepared["params.yaml"].path].decode("utf-8")
        )
    except (KeyError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise EvidenceFinalizationError(
            "prepared case inputs are invalid: {}".format(error)
        ) from error
    if not isinstance(manifest, Mapping) or not isinstance(params, Mapping):
        raise EvidenceFinalizationError(
            "prepared manifest and params must be mappings"
        )
    duration_s = _finite(manifest.get("duration_s"), "manifest duration_s")
    if duration_s <= 0.0:
        raise EvidenceFinalizationError(
            "manifest duration_s must be positive"
        )
    vehicle_binding = _binding_dict(request.vehicle_contract_binding)
    manifest_checks = {
        "method": request.method,
        "topics": [topic for topic, _ in request.required_topics],
        "map_yaml": str(request.map_yaml_binding.path),
        "map_image": str(request.map_image_binding.path),
        "vehicle_contract_path": vehicle_binding["path"],
        "vehicle_contract_sha256": vehicle_binding["sha256"],
    }
    if any(manifest.get(name) != value for name, value in manifest_checks.items()):
        raise EvidenceFinalizationError(
            "prepared manifest disagrees with finalization authorities"
        )
    parameters = params.get("parameters")
    evidence = params.get("evidence_config")
    if not isinstance(parameters, Mapping) or not isinstance(evidence, Mapping):
        raise EvidenceFinalizationError(
            "prepared params omit parameters or evidence_config"
        )
    if any(
        parameters.get(name) != manifest_checks[name]
        for name in (
            "map_yaml",
            "map_image",
            "vehicle_contract_path",
            "vehicle_contract_sha256",
        )
    ):
        raise EvidenceFinalizationError(
            "prepared parameters disagree with manifest authorities"
        )
    expected_runtime = {
        binding.path.name: _binding_dict(binding)
        for binding in request.runtime_bindings
    }
    expected_track = {
        "map_yaml": _binding_dict(request.map_yaml_binding),
        "map_image": _binding_dict(request.map_image_binding),
    }
    recorded_vehicle = evidence.get("vehicle_contract")
    if (
        evidence.get("method") != request.method
        or tuple((evidence.get("required_topics") or {}).items())
        != tuple(request.required_topics)
        or evidence.get("runtime_configs") != expected_runtime
        or not isinstance(recorded_vehicle, Mapping)
        or recorded_vehicle.get("path") != vehicle_binding["path"]
        or recorded_vehicle.get("sha256") != vehicle_binding["sha256"]
        or recorded_vehicle.get("contract")
        != request.vehicle_contract.to_dict()
    ):
        raise EvidenceFinalizationError(
            "prepared evidence_config disagrees with finalization authorities"
        )
    track_assets = evidence.get("track_assets")
    if not isinstance(track_assets, Mapping) or any(
        track_assets.get(name) != record
        for name, record in expected_track.items()
    ):
        raise EvidenceFinalizationError(
            "prepared track bindings disagree with finalization authorities"
        )
    return duration_s, _expected_controller_mode(manifest, request.method)


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key {!r}".format(key))
        result[key] = value
    return result


def _read_events(path):
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise EvidenceFinalizationError(
            "events.jsonl is unavailable: {}".format(error)
        ) from error
    if not payload or not payload.endswith(b"\n"):
        raise EvidenceFinalizationError("events.jsonl is empty or truncated")
    events = []
    for line_number, raw_line in enumerate(payload.splitlines(), 1):
        if not raw_line or len(raw_line) > 4 * 1024 * 1024:
            raise EvidenceFinalizationError(
                "events.jsonl line {} is empty or oversized".format(line_number)
            )
        try:
            event = json.loads(
                raw_line.decode("utf-8"), object_pairs_hook=_json_object
            )
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
            raise EvidenceFinalizationError(
                "events.jsonl line {} is invalid: {}".format(line_number, error)
            ) from error
        if not isinstance(event, Mapping):
            raise EvidenceFinalizationError(
                "events.jsonl line {} must be an object".format(line_number)
            )
        if any(not isinstance(key, str) for key in event):
            raise EvidenceFinalizationError("event keys must be strings")
        kind = event.get("event")
        time_s = event.get("time_s")
        if (
            not isinstance(kind, str)
            or not kind
            or isinstance(time_s, bool)
            or not isinstance(time_s, (int, float))
            or not math.isfinite(float(time_s))
            or float(time_s) < 0.0
        ):
            raise EvidenceFinalizationError(
                "events.jsonl line {} has an invalid envelope".format(line_number)
            )
        events.append(dict(event))
    return tuple(events)


def _load_process_registry(path, proof):
    try:
        payload = path.read_bytes()
        records = json.loads(
            payload.decode("utf-8"), object_pairs_hook=_json_object
        )
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "process registry is invalid: {}".format(error)
        ) from error
    if not isinstance(records, list) or not records:
        raise EvidenceFinalizationError("process registry must be a non-empty list")
    names_by_pgid = {}
    seen_names = set()
    for record in records:
        if (
            not isinstance(record, Mapping)
            or not isinstance(record.get("name"), str)
            or not record["name"]
            or record["name"] in seen_names
            or isinstance(record.get("pgid"), bool)
            or not isinstance(record.get("pgid"), int)
            or record["pgid"] <= 0
            or record["pgid"] in names_by_pgid
            or record.get("owned_process_group") is not True
        ):
            raise EvidenceFinalizationError(
                "process registry contains an invalid owned process"
            )
        seen_names.add(record["name"])
        names_by_pgid[record["pgid"]] = record["name"]
    if set(names_by_pgid) != set(proof.expected_pgids):
        raise EvidenceFinalizationError(
            "process registry disagrees with cleanup proof PGIDs"
        )
    return names_by_pgid


def _strict_cleanup_events(events, proof, process_names):
    starts = [
        (index, event)
        for index, event in enumerate(events)
        if event["event"] == "cleanup_started"
    ]
    completes = [
        (index, event)
        for index, event in enumerate(events)
        if event["event"] == "cleanup_complete"
    ]
    if len(starts) != 1 or len(completes) != 1:
        raise EvidenceFinalizationError(
            "events require exactly one cleanup_started and cleanup_complete"
        )
    start_index, started = starts[0]
    complete_index, completed = completes[0]
    if set(started) != {"event", "time_s", "expected_pgids", "recorder_pgid"}:
        raise EvidenceFinalizationError("cleanup_started fields are invalid")
    if (
        not isinstance(started["expected_pgids"], list)
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in started["expected_pgids"]
        )
        or tuple(started["expected_pgids"]) != proof.expected_pgids
        or started["recorder_pgid"] != proof.recorder_pgid
    ):
        raise EvidenceFinalizationError(
            "cleanup_started disagrees with the cleanup proof"
        )
    if set(completed) != {"event", "time_s", "no_alive"}:
        raise EvidenceFinalizationError("cleanup_complete fields are invalid")
    if complete_index <= start_index or completed["no_alive"] is not True:
        raise EvidenceFinalizationError("cleanup_complete is contradictory")
    signal_events = []
    for index, event in enumerate(events):
        if event["event"] in _SIGNAL_EVENTS:
            signal_events.append((index, event))
            if (
                set(event) != {"event", "time_s", "process", "pgid"}
                or not isinstance(event.get("process"), str)
                or not event["process"]
                or isinstance(event.get("pgid"), bool)
                or not isinstance(event.get("pgid"), int)
                or event["pgid"] not in proof.expected_pgids
                or event["process"] != process_names[event["pgid"]]
            ):
                raise EvidenceFinalizationError(
                    "cleanup signal event fields, PGID, or process registry "
                    "identity are invalid"
                )
        if event["event"] in _SIGNAL_EVENTS and index <= start_index:
            raise EvidenceFinalizationError(
                "a process signal precedes durable cleanup_started"
            )
        if event["event"] in _SIGNAL_EVENTS and index >= complete_index:
            raise EvidenceFinalizationError(
                "a process signal occurs after cleanup_complete"
            )
        if event["event"] == "cleanup_evidence_failures":
            raise EvidenceFinalizationError(
                "events contain cleanup evidence failures"
            )
        if event["event"] == "recorder_sigint_timeout":
            raise EvidenceFinalizationError(
                "recorder SIGINT timeout permanently invalidates cleanup"
            )
    if not signal_events:
        raise EvidenceFinalizationError("cleanup contains no process signals")
    first_signal_index, first_signal = signal_events[0]
    if (
        first_signal_index <= start_index
        or first_signal["event"] != "sigint_sent"
        or first_signal.get("pgid") != proof.recorder_pgid
    ):
        raise EvidenceFinalizationError(
            "recorder SIGINT must be the first signal after cleanup_started"
        )
    recorder_sigint = [
        event
        for _, event in signal_events
        if event["event"] == "sigint_sent"
        and event.get("pgid") == proof.recorder_pgid
    ]
    if len(recorder_sigint) != 1:
        raise EvidenceFinalizationError(
            "events require exactly one recorder SIGINT after cleanup_started"
        )
    signal_event = recorder_sigint[0]
    if (
        set(signal_event) != {"event", "time_s", "process", "pgid"}
        or signal_event.get("pgid") != proof.recorder_pgid
    ):
        raise EvidenceFinalizationError(
            "recorder SIGINT event disagrees with cleanup proof"
        )
    if any(
        event.get("pgid") == proof.recorder_pgid
        and event["event"] in {"sigterm_sent", "sigkill_sent"}
        for _, event in signal_events
    ):
        raise EvidenceFinalizationError(
            "recorder SIGTERM/SIGKILL cannot prove a closed bag"
        )
    absent_events = [
        event
        for index, event in enumerate(events)
        if start_index < index < complete_index
        and event["event"] == "process_group_absent"
    ]
    if any(
        set(event) != {"event", "time_s", "process", "pgid"}
        or not isinstance(event.get("process"), str)
        or not event["process"]
        or isinstance(event.get("pgid"), bool)
        or not isinstance(event.get("pgid"), int)
        or event.get("pgid") not in process_names
        or event.get("process") != process_names[event["pgid"]]
        for event in absent_events
    ):
        raise EvidenceFinalizationError(
            "process_group_absent fields or process registry identity are invalid"
        )
    absent_pgids = tuple(event["pgid"] for event in absent_events)
    if (
        len(set(absent_pgids)) != len(absent_pgids)
        or set(absent_pgids) != set(proof.expected_pgids)
    ):
        raise EvidenceFinalizationError(
            "process_group_absent events do not cover cleanup proof PGIDs exactly"
        )
    return start_index


def _validate_graph_heartbeats(events, cleanup_index, outcome):
    running = [
        (index, event)
        for index, event in enumerate(events[:cleanup_index])
        if event["event"] == "case_running"
    ]
    duration = [
        (index, event)
        for index, event in enumerate(events[:cleanup_index])
        if event["event"] == "duration_reached"
    ]
    if outcome.status == "completed":
        if len(running) != 1 or len(duration) != 1:
            raise EvidenceFinalizationError(
                "completed run requires one case_running and duration_reached"
            )
        if duration[0][0] <= running[0][0]:
            raise EvidenceFinalizationError(
                "duration_reached must follow case_running"
            )
    if running:
        start_index, start_event = running[-1]
    else:
        graph_events = [
            (index, event)
            for index, event in enumerate(events[:cleanup_index])
            if event["event"] == "experiment_graph_snapshot"
        ]
        if not graph_events:
            raise EvidenceFinalizationError(
                "graph heartbeat has no graph observation baseline"
            )
        start_index, start_event = graph_events[-1]

    expected_fields = {
        "event",
        "source",
        "time_s",
        "status_generation",
        "graph_generation",
        "ready",
        "graph_safe",
    }
    heartbeats = [
        event
        for index, event in enumerate(events)
        if start_index < index < cleanup_index
        and event["event"] == "relay_guard_evidence"
    ]
    if not heartbeats:
        raise EvidenceFinalizationError(
            "graph heartbeat evidence is missing during the run"
        )
    previous_graph_generation = 0
    previous_status_generation = 0
    previous_heartbeat_time = None
    for event in heartbeats:
        heartbeat_time = float(event["time_s"])
        if (
            set(event) != expected_fields
            or event.get("source") != "experiment_status_monitor"
            or type(event.get("status_generation")) is not int
            or event["status_generation"] <= 0
            or type(event.get("graph_generation")) is not int
            or event["graph_generation"] <= previous_graph_generation
            or event["status_generation"] < previous_status_generation
            or event.get("ready") is not True
            or event.get("graph_safe") is not True
            or (
                previous_heartbeat_time is not None
                and heartbeat_time <= previous_heartbeat_time
            )
        ):
            raise EvidenceFinalizationError(
                "graph heartbeat evidence is malformed or unsafe"
            )
        previous_graph_generation = event["graph_generation"]
        previous_status_generation = event["status_generation"]
        previous_heartbeat_time = heartbeat_time
    heartbeat_times = [float(event["time_s"]) for event in heartbeats]
    start_delta = heartbeat_times[0] - float(start_event["time_s"])
    cleanup_delta = (
        float(events[cleanup_index]["time_s"]) - heartbeat_times[-1]
    )
    heartbeat_gaps = [
        current - previous
        for previous, current in zip(heartbeat_times, heartbeat_times[1:])
    ]
    if (
        start_delta < -_GRAPH_EVENT_BOUNDARY_TOLERANCE_S
        or start_delta > _GRAPH_HEARTBEAT_MAX_GAP_S
        or cleanup_delta < -_GRAPH_EVENT_BOUNDARY_TOLERANCE_S
        or cleanup_delta > _GRAPH_HEARTBEAT_MAX_GAP_S
        or any(gap > _GRAPH_HEARTBEAT_MAX_GAP_S for gap in heartbeat_gaps)
    ):
        raise EvidenceFinalizationError(
            "graph heartbeat is stale before or during case cleanup"
        )


def _select_graph(events, cleanup_index, request):
    candidates = [
        (index, event)
        for index, event in enumerate(events)
        if index < cleanup_index and event["event"] == "experiment_graph_snapshot"
    ]
    if not candidates:
        raise EvidenceFinalizationError(
            "no graph snapshot exists strictly before cleanup_started"
        )
    event_index, event = candidates[-1]
    expected_fields = {
        "event",
        "source",
        "time_s",
        "schema_version",
        "availability",
        "graph_verdict",
    }
    if (
        set(event) != expected_fields
        or event.get("source") != "experiment_status_monitor"
        or type(event.get("schema_version")) is not int
        or event["schema_version"] != 1
    ):
        raise EvidenceFinalizationError("last pre-cleanup graph envelope is invalid")
    availability = event.get("availability")
    if (
        not isinstance(availability, Mapping)
        or set(availability) != _GRAPH_AVAILABILITY_FIELDS
        or any(type(value) is not bool for value in availability.values())
        or not availability["scan_publisher"]
        or not availability["odom_publisher"]
        or not availability["status_publisher"]
        or not availability["planner_output_publisher"]
        or availability["forbidden_drive_publisher"]
    ):
        raise EvidenceFinalizationError(
            "last pre-cleanup graph availability is unsafe"
        )
    try:
        graph = GraphVerdict.from_dict(event.get("graph_verdict"))
    except (TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "last pre-cleanup graph verdict is invalid: {}".format(error)
        ) from error
    identity = request.graph_identity_contract
    if request.relay_enabled != identity.relay_enabled:
        raise EvidenceFinalizationError(
            "relay_enabled disagrees with the graph identity contract"
        )
    if (
        not graph.accepted
        or graph.required_role_counts
        != (("controller", 1), ("relay", int(request.relay_enabled)))
        or graph.expected_control_roles != identity.expected_control_roles
        or graph.trusted_non_control_roles != identity.trusted_non_control_roles
    ):
        raise EvidenceFinalizationError(
            "last pre-cleanup graph is not authorized by the external identity contract"
        )
    simulator_topics = (
        {
            "/scan",
            "/odom",
            "/f1tenth_gym/experiment_status",
            "/vda_benchmark/ground_truth/odom",
        }.intersection(dict(request.required_topics))
        if request.relay_enabled
        else set()
    )
    for topic in simulator_topics:
        owners = tuple(
            (node.node_name, node.role)
            for node in graph.inspected_nodes
            if topic in node.publishers
        )
        if owners != (("/f1tenth_gym_bridge", "simulator"),):
            raise EvidenceFinalizationError(
                "simulator evidence topic {} lacks a unique bridge publisher".format(
                    topic
                )
            )
    canonical_event = json.dumps(
        event, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return graph, {
        "event_index": event_index,
        "time_s": float(event["time_s"]),
        "sha256": hashlib.sha256(canonical_event).hexdigest(),
    }


def _validate_held_benchmark_events(events, cleanup_index):
    """Bind the runner arm, relay ACK, bridge step ACK, and timing origin."""

    expected = {
        "benchmark_run_arm": {"event", "time_s"},
        "relay_armed": {"event", "source", "time_s"},
        "benchmark_run_started": {
            "event",
            "source",
            "time_s",
            "status_generation",
            "graph_generation",
            "sim_step",
            "sim_time_s",
            "wall_elapsed_s",
        },
        "benchmark_run_start_acknowledged": {
            "event",
            "time_s",
            "benchmark_started_at_s",
        },
        "case_running": {
            "event",
            "time_s",
            "benchmark_started_at_s",
        },
    }
    selected = {}
    for name, fields in expected.items():
        matches = [
            (index, event)
            for index, event in enumerate(events[:cleanup_index])
            if event.get("event") == name
        ]
        if len(matches) != 1 or set(matches[0][1]) != fields:
            raise EvidenceFinalizationError(
                "held benchmark event {} is missing or malformed".format(name)
            )
        selected[name] = matches[0]
    order = tuple(selected[name][0] for name in expected)
    if tuple(sorted(order)) != order:
        raise EvidenceFinalizationError(
            "held benchmark arm and start events are out of order"
        )
    ordered_events = tuple(selected[name][1] for name in expected)
    event_times = tuple(event.get("time_s") for event in ordered_events)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
        for value in event_times
    ) or any(
        float(current) <= float(previous)
        for previous, current in zip(event_times, event_times[1:])
    ):
        raise EvidenceFinalizationError(
            "held benchmark event clocks are invalid or out of order"
        )
    if (
        cleanup_index >= len(events)
        or float(event_times[-1]) >= float(events[cleanup_index]["time_s"])
    ):
        raise EvidenceFinalizationError(
            "held benchmark start events must precede cleanup"
        )
    relay = selected["relay_armed"][1]
    started = selected["benchmark_run_started"][1]
    acknowledged = selected["benchmark_run_start_acknowledged"][1]
    running = selected["case_running"][1]
    generations = (
        started.get("status_generation"),
        started.get("graph_generation"),
    )
    started_sim_time_s = started.get("sim_time_s")
    started_wall_elapsed_s = started.get("wall_elapsed_s")
    acknowledged_start_s = acknowledged.get("benchmark_started_at_s")
    running_start_s = running.get("benchmark_started_at_s")
    numeric_start_fields = (
        started_sim_time_s,
        started_wall_elapsed_s,
        acknowledged_start_s,
        running_start_s,
    )
    if (
        relay.get("source") != "private_drive_relay"
        or started.get("source") != "experiment_status_monitor"
        or type(started.get("sim_step")) is not int
        or started["sim_step"] != 1
        or any(type(value) is not int or value <= 0 for value in generations)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in numeric_start_fields
        )
        or not 0.0 <= float(started_wall_elapsed_s) <= 1.0
        or not math.isclose(
            float(started_sim_time_s),
            0.02,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        or not math.isclose(
            float(acknowledged_start_s),
            float(started["time_s"]),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        or not math.isclose(
            float(running_start_s),
            float(started["time_s"]),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
    ):
        raise EvidenceFinalizationError(
            "held benchmark start event identities disagree"
        )


def _validate_bag_directory(case_directory):
    bag_root = case_directory / "bag"
    recording = bag_root / "recording"
    if bag_root.is_symlink() or recording.is_symlink():
        raise EvidenceFinalizationError(
            "bag and recording directories must not be symlinks"
        )
    try:
        root_entries = tuple(bag_root.iterdir())
    except OSError as error:
        raise EvidenceFinalizationError(
            "bag directory is unavailable: {}".format(error)
        ) from error
    if root_entries != (recording,) or not recording.is_dir():
        raise EvidenceFinalizationError(
            "bag directory must contain only the finalized recording directory"
        )
    for path in recording.iterdir():
        lowered = path.name.lower()
        if any(lowered.endswith(suffix) for suffix in _CLOSED_BAG_SUFFIXES):
            raise EvidenceFinalizationError(
                "bag is not closed; SQLite sidecar or temporary file exists: {}".format(
                    path.name
                )
            )
        if not path.is_file() or path.is_symlink():
            raise EvidenceFinalizationError(
                "bag recording contains a non-regular entry: {}".format(path.name)
            )
    return recording


def _verify_declared_bag_files(recording, bag):
    actual = {path.name for path in recording.iterdir()}
    declared = {"metadata.yaml"} | set(bag.storage_files)
    if actual != declared:
        raise EvidenceFinalizationError(
            "bag contains undeclared or missing storage files"
        )


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceFinalizationError("{} must be numeric".format(label))
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceFinalizationError("{} must be finite".format(label))
    return result


def _required_field(message, name, label):
    try:
        return getattr(message, name)
    except AttributeError as error:
        raise EvidenceFinalizationError(
            "{} field {} is missing".format(label, name)
        ) from error


def _boolean_field(message, name, label):
    value = _required_field(message, name, label)
    if type(value) is not bool:
        raise EvidenceFinalizationError(
            "{} field {} must be boolean".format(label, name)
        )
    return value


def _nonempty_string_field(message, name, label):
    value = _required_field(message, name, label)
    if not isinstance(value, str) or not value.strip():
        raise EvidenceFinalizationError(
            "{} field {} must be a non-empty string".format(label, name)
        )
    return value


def _nonnegative_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvidenceFinalizationError(
            "{} must be a non-negative integer".format(label)
        )
    return value


def _time_nanoseconds(stamp, label):
    try:
        sec = stamp.sec
        nanosec = stamp.nanosec
    except AttributeError as error:
        raise EvidenceFinalizationError("{} time fields are missing".format(label)) from error
    if (
        isinstance(sec, bool)
        or not isinstance(sec, int)
        or sec < 0
        or isinstance(nanosec, bool)
        or not isinstance(nanosec, int)
        or nanosec < 0
        or nanosec >= 1_000_000_000
    ):
        raise EvidenceFinalizationError("{} time is invalid".format(label))
    return sec * 1_000_000_000 + nanosec


def _time_value(stamp, label):
    return _time_nanoseconds(stamp, label) / 1.0e9


def _header_stamp(message, label):
    try:
        stamp = message.header.stamp
    except AttributeError as error:
        raise EvidenceFinalizationError(
            "{} is missing header stamp".format(label)
        ) from error
    return _time_value(stamp, "{} header stamp".format(label))


def _header_stamp_ns(message, label):
    try:
        stamp = message.header.stamp
    except AttributeError as error:
        raise EvidenceFinalizationError(
            "{} is missing header stamp".format(label)
        ) from error
    return _time_nanoseconds(stamp, "{} header stamp".format(label))


def _require_nondecreasing(values, label):
    if any(current < previous for previous, current in zip(values, values[1:])):
        raise EvidenceFinalizationError(
            "{} must be monotonically non-decreasing".format(label)
        )


def _frame(message, expected, label):
    try:
        value = message.header.frame_id
    except AttributeError as error:
        raise EvidenceFinalizationError("{} is missing frame_id".format(label)) from error
    if value != expected:
        raise EvidenceFinalizationError(
            "{} frame_id must be {!r}".format(label, expected)
        )


def _pose_and_speed(message, label):
    try:
        pose = message.pose.pose
        twist = message.twist.twist
        values = (
            pose.position.x,
            pose.position.y,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
            twist.linear.x,
            twist.linear.y,
        )
    except AttributeError as error:
        raise EvidenceFinalizationError(
            "{} odometry fields are missing".format(label)
        ) from error
    x, y, qx, qy, qz, qw, vx, vy = tuple(
        _finite(value, "{} odometry field".format(label)) for value in values
    )
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0 or abs(norm - 1.0) > 1.0e-3:
        raise EvidenceFinalizationError(
            "{} quaternion is not normalized".format(label)
        )
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return x, y, yaw, math.hypot(vx, vy)


def _load_map(request, bound_payloads):
    try:
        document = yaml.safe_load(
            bound_payloads[request.map_yaml_binding.path].decode("utf-8")
        )
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise EvidenceFinalizationError("map YAML is invalid: {}".format(error)) from error
    required_fields = {
        "image",
        "resolution",
        "origin",
        "negate",
        "occupied_thresh",
        "free_thresh",
    }
    if (
        not isinstance(document, Mapping)
        or not required_fields.issubset(document)
        or set(document) - required_fields != ({"mode"} if "mode" in document else set())
    ):
        raise EvidenceFinalizationError("map YAML fields do not match trinary schema")
    image_value = document["image"]
    if not isinstance(image_value, str) or not image_value:
        raise EvidenceFinalizationError("map YAML image must be a path string")
    image_path = Path(image_value)
    if not image_path.is_absolute():
        image_path = request.map_yaml_binding.path.parent / image_path
    if image_path.resolve() != request.map_image_binding.path:
        raise EvidenceFinalizationError(
            "map YAML image disagrees with the bound map image"
        )
    if document.get("mode", "trinary") != "trinary":
        raise EvidenceFinalizationError("map mode must be trinary")
    resolution = _finite(document["resolution"], "map resolution")
    if resolution <= 0.0:
        raise EvidenceFinalizationError("map resolution must be positive")
    origin = document["origin"]
    if not isinstance(origin, list) or len(origin) != 3:
        raise EvidenceFinalizationError("map origin must contain x, y, yaw")
    origin_x, origin_y, origin_yaw = tuple(
        _finite(value, "map origin") for value in origin
    )
    if abs(origin_yaw) > 1.0e-12:
        raise EvidenceFinalizationError("rotated map origins are unsupported")
    negate = document["negate"]
    if isinstance(negate, bool) or negate not in (0, 1):
        raise EvidenceFinalizationError("map negate must be integer 0 or 1")
    occupied_threshold = _finite(document["occupied_thresh"], "occupied_thresh")
    free_threshold = _finite(document["free_thresh"], "free_thresh")
    if not 0.0 <= free_threshold < occupied_threshold <= 1.0:
        raise EvidenceFinalizationError("map occupancy thresholds are invalid")

    try:
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(bound_payloads[request.map_image_binding.path])) as image:
            image.load()
            pixels = np.asarray(image.convert("L"), dtype=float)
    except Exception as error:
        raise EvidenceFinalizationError("bound map image is invalid: {}".format(error)) from error
    shade = pixels / 255.0
    occupancy = shade if negate else 1.0 - shade
    occupied = occupancy > occupied_threshold
    free = occupancy < free_threshold
    mask = np.full(occupied.shape, -1, dtype=np.int8)
    mask[free] = 0
    mask[occupied] = 1
    mask = np.flipud(mask)
    return MapClearanceEvaluator(
        occupied_mask=mask,
        resolution_m=resolution,
        origin_x_m=origin_x,
        origin_y_m=origin_y,
        vehicle_length_m=request.vehicle_contract.length_m,
        vehicle_width_m=request.vehicle_contract.width_m,
        laser_x_offset_m=request.vehicle_contract.lidar_dist_m,
    )


def _deserialize_by_topic(bag):
    grouped = {name: [] for name, _ in bag.required_topics}
    for bag_message in sorted(
        bag.messages,
        key=lambda item: (item.timestamp_ns, item.storage_file, item.topic_name),
    ):
        try:
            message = bag_message.deserialize()
        except Exception as error:
            raise EvidenceFinalizationError(
                "cannot deserialize {} CDR fields: {}".format(
                    bag_message.topic_name, error
                )
            ) from error
        grouped[bag_message.topic_name].append((bag_message.timestamp_ns, message))
    return grouped


def _select_active_run_window(grouped, duration_s, outcome):
    """Select a fixed window from the trusted bridge's exact step 0 -> 1."""

    status_topic = "/f1tenth_gym/experiment_status"
    command_topic = "/drive_vda_shadow"
    status_records = grouped.get(status_topic, ())
    if len(status_records) < 2:
        raise EvidenceFinalizationError(
            "active run window requires at least two status samples"
        )
    parsed_status = _extract_status(status_records)
    active_index = next(
        (index for index, sample in enumerate(parsed_status) if sample.sim_step > 0),
        None,
    )
    if active_index is None or active_index == 0:
        raise EvidenceFinalizationError(
            "active run window requires recorded prestart status"
        )
    prestart = parsed_status[:active_index]
    if any(
        sample.sim_step != 0
        or sample.sim_time_s != 0.0
        or sample.wall_elapsed_s != 0.0
        or sample.real_time_factor != 0.0
        or sample.collision
        or sample.collision_count != 0
        or sample.reset_count != 0
        or sample.progress_m != 0.0
        or sample.lap_count != 0
        or sample.rejected_progress_jump_count != 0
        or sample.current_lap_time_s != 0.0
        or sample.last_lap_time_s != 0.0
        or sample.last_command_source_stamp_ns != 0
        or sample.command_transport_age_valid
        or sample.command_transport_age_ms != 0.0
        for sample in prestart
    ):
        raise EvidenceFinalizationError(
            "prestart status does not prove a frozen reset state"
        )
    first_active = parsed_status[active_index]
    if (
        first_active.sim_step != 1
        or not math.isclose(
            first_active.sim_time_s, 0.02, rel_tol=0.0, abs_tol=1.0e-9
        )
        or first_active.wall_elapsed_s < 0.0
        or first_active.wall_elapsed_s > 1.0
        or first_active.last_command_source_stamp_ns <= 0
    ):
        raise EvidenceFinalizationError(
            "active run window must begin at the exact first simulator step"
        )
    active = parsed_status[active_index:]
    previous_step = 0
    previous_sim_time = 0.0
    previous_wall_elapsed = 0.0
    for sample in active:
        if (
            sample.sim_step < previous_step
            or sample.sim_time_s < previous_sim_time
            or sample.wall_elapsed_s < previous_wall_elapsed
            or not math.isclose(
                sample.sim_time_s,
                sample.sim_step * 0.02,
                rel_tol=0.0,
                abs_tol=1.0e-8,
            )
        ):
            raise EvidenceFinalizationError(
                "active status step and time sequence is invalid"
            )
        previous_step = sample.sim_step
        previous_sim_time = sample.sim_time_s
        previous_wall_elapsed = sample.wall_elapsed_s

    causal_commands = tuple(
        (timestamp_ns, message)
        for timestamp_ns, message in grouped.get(command_topic, ())
        if _header_stamp_ns(message, "causal command")
        == first_active.last_command_source_stamp_ns
    )
    if len(causal_commands) != 1:
        raise EvidenceFinalizationError(
            "first simulator step must bind exactly one native command"
        )
    command_start_ns = causal_commands[0][0]
    if abs(first_active.timestamp_ns - command_start_ns) > _NATIVE_TOPIC_MAX_GAP_NS:
        raise EvidenceFinalizationError(
            "first simulator step command receipt is stale relative to status"
        )
    run_start_ns = min(command_start_ns, first_active.timestamp_ns)

    leading_planner_path = None
    if "/vda_rhp/committed_trajectory" in grouped:
        matches = tuple(
            record
            for record in grouped["/vda_rhp/committed_trajectory"]
            if _header_stamp_ns(record[1], "leading committed trajectory")
            == first_active.last_command_source_stamp_ns
        )
        if len(matches) > 1:
            raise EvidenceFinalizationError(
                "first simulator step has ambiguous committed trajectory evidence"
            )
        if matches and matches[0][0] < run_start_ns:
            if run_start_ns - matches[0][0] > _NATIVE_TOPIC_MAX_GAP_NS:
                raise EvidenceFinalizationError(
                    "first simulator step committed trajectory receipt is stale"
                )
            leading_planner_path = matches[0]

    if outcome.status == "completed":
        terminal = next(
            (
                sample
                for sample in active
                if sample.wall_elapsed_s + 1.0e-9 >= duration_s
            ),
            None,
        )
        if terminal is None:
            raise EvidenceFinalizationError(
                "completed run has no duration-bound terminal status"
            )
        if terminal.wall_elapsed_s > duration_s + 1.0:
            raise EvidenceFinalizationError(
                "completed run terminal status exceeds duration tolerance"
            )
    elif outcome.status == "collision":
        terminal = next((sample for sample in active if sample.collision), None)
        if terminal is None:
            raise EvidenceFinalizationError(
                "collision outcome lacks a collision terminal status"
            )
    else:
        terminal = active[-1]

    terminal_active_index = next(
        index for index, sample in enumerate(active) if sample is terminal
    )
    # DDS receipt order is not publisher call order.  Bind every required
    # bridge-owned simulator topic to the terminal status source stamp and
    # extend the receipt boundary just far enough to retain that same physical
    # frame.  This prevents a collision status from cropping a slightly later
    # scan/odom receipt while still excluding the post-collision plateau.
    terminal_frame_receipts = []
    for topic in sorted(_SIMULATOR_FRAME_TOPICS.intersection(grouped)):
        matches = tuple(
            timestamp_ns
            for timestamp_ns, message in grouped[topic]
            if _header_stamp_ns(message, "{} terminal frame".format(topic))
            == terminal.source_stamp_ns
        )
        if len(matches) != 1:
            raise EvidenceFinalizationError(
                "terminal simulator frame for {} is missing or ambiguous".format(
                    topic
                )
            )
        terminal_frame_receipts.append(matches[0])
    end_ns = max(terminal_frame_receipts)
    if end_ns <= run_start_ns:
        raise EvidenceFinalizationError(
            "active run window must have positive receipt duration"
        )
    selected = {
        topic: tuple(
            record
            for record in records
            if run_start_ns <= record[0] <= end_ns
        )
        for topic, records in grouped.items()
    }
    if leading_planner_path is not None:
        selected["/vda_rhp/committed_trajectory"] = (
            leading_planner_path,
        ) + selected["/vda_rhp/committed_trajectory"]
    selected[status_topic] = tuple(
        status_records[
            active_index:active_index + terminal_active_index + 1
        ]
    )
    if any(len(records) < 2 for records in selected.values()):
        raise EvidenceFinalizationError(
            "active run window has insufficient required-topic samples"
        )
    return selected, ActiveRunWindow(
        start_ns=run_start_ns,
        end_ns=end_ns,
        first_status_ns=first_active.timestamp_ns,
        causal_command_source_stamp_ns=(
            first_active.last_command_source_stamp_ns
        ),
        prestart_status_count=len(prestart),
        leading_planner_path_included=leading_planner_path is not None,
    )


def _validate_native_topic_coverage(grouped, run_window=None):
    status_records = grouped.get("/f1tenth_gym/experiment_status", ())
    if len(status_records) < 2:
        raise EvidenceFinalizationError(
            "native topic coverage requires at least two status samples"
        )
    run_start_ns = (
        status_records[0][0] if run_window is None else run_window.start_ns
    )
    run_end_ns = (
        status_records[-1][0] if run_window is None else run_window.end_ns
    )
    if run_end_ns <= run_start_ns:
        raise EvidenceFinalizationError(
            "native topic coverage requires a positive recorded run span"
        )
    for topic, records in grouped.items():
        if len(records) < 2:
            raise EvidenceFinalizationError(
                "native topic coverage for {} requires at least two samples".format(
                    topic
                )
            )
        timestamps = [
            record[0]
            for record in records
            if run_start_ns <= record[0] <= run_end_ns
        ]
        if len(timestamps) < 2:
            raise EvidenceFinalizationError(
                "native topic coverage for {} has fewer than two active samples".format(
                    topic
                )
            )
        gaps = [
            current - previous
            for previous, current in zip(timestamps, timestamps[1:])
        ]
        # A committed Path is a decision event, not a heartbeat.  Continuous
        # liveness comes from the paired debug/profiling frames; every true
        # committed_valid frame is paired exactly to one Path below.  Long
        # stretches in which all decisions fail closed are therefore valid.
        if topic in _SPARSE_EVENT_EVIDENCE_TOPICS:
            if any(gap < 0 for gap in gaps):
                raise EvidenceFinalizationError(
                    "native topic coverage for {} moved backwards".format(topic)
                )
            continue
        if (
            timestamps[0] - run_start_ns > _NATIVE_TOPIC_MAX_GAP_NS
            or run_end_ns - timestamps[-1] > _NATIVE_TOPIC_MAX_GAP_NS
            or any(gap < 0 or gap > _NATIVE_TOPIC_MAX_GAP_NS for gap in gaps)
        ):
            raise EvidenceFinalizationError(
                "native topic coverage for {} is stale or discontinuous".format(
                    topic
                )
            )


def _validate_source_stamp_coverage(grouped, required_topics):
    required_names = tuple(topic for topic, _ in required_topics)
    if tuple(grouped) != required_names:
        raise EvidenceFinalizationError(
            "source stamp coverage topics disagree with required_topics"
        )
    status_topic = "/f1tenth_gym/experiment_status"
    status_records = grouped.get(status_topic, ())
    if len(status_records) < 2:
        raise EvidenceFinalizationError(
            "source stamp coverage requires at least two status samples"
        )
    status_stamps = [
        _header_stamp(message, "{} source stamp coverage".format(status_topic))
        for _, message in status_records
    ]
    run_start_s = status_stamps[0]
    run_end_s = status_stamps[-1]
    if run_end_s <= run_start_s:
        raise EvidenceFinalizationError(
            "source stamp coverage requires a positive status envelope"
        )
    for topic in required_names:
        records = grouped[topic]
        if len(records) < 2:
            raise EvidenceFinalizationError(
                "source stamp coverage for {} requires at least two samples".format(
                    topic
                )
            )
        # Float32MultiArray diagnostics carry method evidence but no ROS
        # Header by message definition. Their continuous bag-receipt coverage
        # is already checked by _validate_native_topic_coverage; do not invent
        # a source timestamp that the producer did not publish.
        if topic in _HEADERLESS_RECEIPT_ONLY_TOPICS:
            continue
        stamps = [
            _header_stamp(message, "{} source stamp coverage".format(topic))
            for _, message in records
        ]
        receipt_stamps = [timestamp_ns / 1.0e9 for timestamp_ns, _ in records]
        gaps = [
            current - previous
            for previous, current in zip(stamps, stamps[1:])
        ]
        if any(
            abs(source_stamp - receipt_stamp)
            > _NATIVE_SOURCE_RECEIPT_MAX_SKEW_S
            for source_stamp, receipt_stamp in zip(stamps, receipt_stamps)
        ):
            raise EvidenceFinalizationError(
                "source stamp coverage receipt alignment for {} is invalid".format(
                    topic
                )
            )
        if topic in _SPARSE_EVENT_EVIDENCE_TOPICS:
            if any(gap < 0.0 for gap in gaps):
                raise EvidenceFinalizationError(
                    "source stamp coverage for {} moved backwards".format(topic)
                )
            continue
        if (
            stamps[0] - run_start_s > _NATIVE_SOURCE_TOPIC_MAX_GAP_S
            or run_end_s - stamps[-1] > _NATIVE_SOURCE_TOPIC_MAX_GAP_S
            or any(
                gap < 0.0 or gap > _NATIVE_SOURCE_TOPIC_MAX_GAP_S
                for gap in gaps
            )
        ):
            raise EvidenceFinalizationError(
                "source stamp coverage for {} is stale or discontinuous".format(
                    topic
                )
            )


def _extract_status(records):
    result = []
    for timestamp_ns, message in records:
        source_stamp = _header_stamp(message, "experiment status")
        source_stamp_ns = _header_stamp_ns(message, "experiment status")
        if type(message.collision) is not bool:
            raise EvidenceFinalizationError("experiment collision must be boolean")
        sim_time = _finite(message.sim_time_s, "sim_time_s")
        wall_elapsed = _finite(message.wall_elapsed_s, "wall_elapsed_s")
        progress = _finite(message.progress_m, "progress_m")
        current_lap_time = _finite(
            message.current_lap_time_s, "current_lap_time_s"
        )
        last_lap_time = _finite(message.last_lap_time_s, "last_lap_time_s")
        real_time_factor = _finite(
            message.real_time_factor, "experiment real_time_factor"
        )
        command_transport_age_valid = _boolean_field(
            message,
            "command_transport_age_valid",
            "experiment status",
        )
        command_transport_age_ms = _finite(
            message.command_transport_age_ms,
            "command_transport_age_ms",
        )
        if min(current_lap_time, last_lap_time) < 0.0:
            raise EvidenceFinalizationError(
                "lap time fields must be non-negative"
            )
        if min(sim_time, wall_elapsed, progress, real_time_factor) < 0.0:
            raise EvidenceFinalizationError(
                "experiment time/progress values must be non-negative"
            )
        if command_transport_age_ms < 0.0 or (
            not command_transport_age_valid
            and command_transport_age_ms != 0.0
        ):
            raise EvidenceFinalizationError(
                "command transport age validity/value contract is invalid"
            )
        collision_count = _nonnegative_int(
            message.collision_count, "collision_count"
        )
        sim_step = _nonnegative_int(message.sim_step, "sim_step")
        last_command_source_stamp_ns = _time_nanoseconds(
            message.last_command_source_stamp,
            "experiment last command source stamp",
        )
        if message.collision and collision_count == 0:
            raise EvidenceFinalizationError(
                "collision=true contradicts collision_count=0"
            )
        result.append(
            StatusSample(
                timestamp_ns=timestamp_ns,
                source_stamp_s=source_stamp,
                source_stamp_ns=source_stamp_ns,
                sim_step=sim_step,
                sim_time_s=sim_time,
                wall_elapsed_s=wall_elapsed,
                real_time_factor=real_time_factor,
                collision=message.collision,
                collision_count=collision_count,
                reset_count=_nonnegative_int(message.reset_count, "reset_count"),
                progress_m=progress,
                lap_count=_nonnegative_int(message.lap_count, "lap_count"),
                rejected_progress_jump_count=_nonnegative_int(
                    message.rejected_progress_jump_count,
                    "rejected_progress_jump_count",
                ),
                current_lap_time_s=current_lap_time,
                last_lap_time_s=last_lap_time,
                last_command_source_stamp_ns=last_command_source_stamp_ns,
                command_transport_age_valid=command_transport_age_valid,
                command_transport_age_ms=command_transport_age_ms,
            )
        )
    if len(result) < 2:
        raise EvidenceFinalizationError(
            "experiment status requires at least two native samples"
        )
    _require_nondecreasing(
        [sample.source_stamp_s for sample in result],
        "experiment status source stamps",
    )
    return tuple(result)


def _extract_commands(records):
    result = []
    for timestamp_ns, message in records:
        source_stamp = _header_stamp(message, "command")
        try:
            raw_values = (
                message.drive.steering_angle,
                message.drive.steering_angle_velocity,
                message.drive.speed,
                message.drive.acceleration,
                message.drive.jerk,
            )
        except AttributeError as error:
            raise EvidenceFinalizationError("command drive fields are missing") from error
        values = []
        finite = True
        for value in raw_values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EvidenceFinalizationError("command drive fields must be numeric")
            number = float(value)
            finite = finite and math.isfinite(number)
            values.append(number)
        result.append(
            CommandSample(
                timestamp_ns=timestamp_ns,
                source_stamp_s=source_stamp,
                finite=finite,
                speed_mps=values[2],
                steering_rad=values[0],
            )
        )
    if not result:
        raise EvidenceFinalizationError("command topic contains no samples")
    _require_nondecreasing(
        [sample.source_stamp_s for sample in result], "command source stamps"
    )
    return tuple(result)


def _extract_odometry(records, ground_truth, map_evaluator=None):
    result = []
    expected_frame = "map" if ground_truth else "odom"
    label = "ground truth" if ground_truth else "relative odometry"
    for timestamp_ns, message in records:
        source_stamp = _header_stamp(message, label)
        _frame(message, expected_frame, label)
        if message.child_frame_id != "base_link":
            raise EvidenceFinalizationError(
                "{} child_frame_id must be 'base_link'".format(label)
            )
        x, y, yaw, speed = _pose_and_speed(message, label)
        result.append(
            OdometrySample(timestamp_ns, source_stamp, x, y, yaw, speed)
        )
    if not result:
        raise EvidenceFinalizationError("{} contains no samples".format(label))
    _require_nondecreasing(
        [sample.source_stamp_s for sample in result],
        "{} source stamps".format(label),
    )
    return tuple(result)


def _extract_committed_trajectories(records, vehicle_contract):
    result = []
    minimum_arc_length_m = _MINIMUM_COMMITTED_PATH_ARC_LENGTH_M
    maximum_segment_length_m = max(
        1.0, 4.0 * float(vehicle_contract.length_m)
    )
    for timestamp_ns, message in records:
        label = "committed trajectory"
        source_stamp_ns = _header_stamp_ns(message, label)
        if source_stamp_ns <= 0:
            raise EvidenceFinalizationError(
                "committed trajectory source stamp must be positive"
            )
        _frame(message, "base_link", label)
        try:
            poses = tuple(message.poses)
        except (AttributeError, TypeError) as error:
            raise EvidenceFinalizationError(
                "committed trajectory poses are missing"
            ) from error
        if len(poses) < 3 or len(poses) > _MAXIMUM_PATH_POINTS:
            raise EvidenceFinalizationError(
                "committed trajectory must contain 3..{} poses".format(
                    _MAXIMUM_PATH_POINTS
                )
            )

        points = []
        for index, pose_stamped in enumerate(poses):
            pose_label = "committed trajectory pose {}".format(index)
            _frame(pose_stamped, "base_link", pose_label)
            if _header_stamp_ns(pose_stamped, pose_label) != source_stamp_ns:
                raise EvidenceFinalizationError(
                    "committed trajectory pose stamp disagrees with Path header"
                )
            try:
                pose = pose_stamped.pose
                values = tuple(
                    _finite(value, pose_label)
                    for value in (
                        pose.position.x,
                        pose.position.y,
                        pose.position.z,
                        pose.orientation.x,
                        pose.orientation.y,
                        pose.orientation.z,
                        pose.orientation.w,
                    )
                )
            except AttributeError as error:
                raise EvidenceFinalizationError(
                    "{} fields are missing".format(pose_label)
                ) from error
            x_m, y_m, z_m, qx, qy, qz, qw = values
            quaternion_norm = math.sqrt(
                qx * qx + qy * qy + qz * qz + qw * qw
            )
            if (
                abs(z_m) > _PLANAR_TOLERANCE
                or abs(qx) > _PLANAR_TOLERANCE
                or abs(qy) > _PLANAR_TOLERANCE
                or not math.isclose(
                    quaternion_norm,
                    1.0,
                    rel_tol=0.0,
                    abs_tol=_QUATERNION_NORM_TOLERANCE,
                )
            ):
                raise EvidenceFinalizationError(
                    "{} must contain a unit planar pose".format(pose_label)
                )
            points.append((x_m, y_m))

        segment_lengths = tuple(
            math.hypot(current[0] - previous[0], current[1] - previous[1])
            for previous, current in zip(points, points[1:])
        )
        if any(
            length < _MINIMUM_PATH_SEGMENT_M
            or length > maximum_segment_length_m
            for length in segment_lengths
        ):
            raise EvidenceFinalizationError(
                "committed trajectory adjacent spacing is invalid"
            )
        arc_length_m = sum(segment_lengths)
        if (
            arc_length_m + _PLANAR_TOLERANCE < minimum_arc_length_m
            or arc_length_m > _MAXIMUM_PATH_ARC_LENGTH_M
        ):
            raise EvidenceFinalizationError(
                "committed trajectory arc length is invalid"
            )
        result.append(
            CommittedTrajectorySample(
                timestamp_ns=timestamp_ns,
                source_stamp_s=source_stamp_ns / 1.0e9,
                source_stamp_ns=source_stamp_ns,
                point_count=len(points),
                arc_length_m=arc_length_m,
            )
        )
    if not result:
        raise EvidenceFinalizationError(
            "committed trajectory topic contains no samples"
        )
    source_stamps = [sample.source_stamp_ns for sample in result]
    if any(
        current <= previous
        for previous, current in zip(source_stamps, source_stamps[1:])
    ):
        raise EvidenceFinalizationError(
            "committed trajectory source stamps must be strictly increasing"
        )
    return tuple(result)


def _extract_scans(records, request):
    result = []
    for timestamp_ns, message in records:
        source_stamp = _header_stamp(message, "scan")
        _frame(message, "laser", "scan")
        angle_min = _finite(message.angle_min, "scan angle_min")
        angle_max = _finite(message.angle_max, "scan angle_max")
        increment = _finite(message.angle_increment, "scan angle_increment")
        range_min = _finite(message.range_min, "scan range_min")
        range_max = _finite(message.range_max, "scan range_max")
        if increment <= 0.0 or range_min < 0.0 or range_max <= range_min:
            raise EvidenceFinalizationError("scan angle/range contract is invalid")
        ranges = tuple(message.ranges)
        if not ranges:
            raise EvidenceFinalizationError("scan ranges must not be empty")
        expected_max = angle_min + (len(ranges) - 1) * increment
        if not math.isclose(expected_max, angle_max, rel_tol=0.0, abs_tol=1.0e-3):
            raise EvidenceFinalizationError("scan angular fields disagree with ranges")
        finite_ranges = []
        normalized_ranges = []
        for value in ranges:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EvidenceFinalizationError("scan ranges must be numeric")
            number = float(value)
            if math.isnan(number) or number < 0.0:
                raise EvidenceFinalizationError("scan ranges contain invalid values")
            if math.isfinite(number):
                if number < range_min or number > range_max:
                    raise EvidenceFinalizationError(
                        "finite scan range lies outside range_min/range_max"
                    )
                finite_ranges.append(number)
            normalized_ranges.append(number)
        if not finite_ranges:
            raise EvidenceFinalizationError("scan has no finite valid return")
        clearance = scan_footprint_clearance(
            normalized_ranges,
            angle_min,
            increment,
            request.vehicle_contract.lidar_dist_m,
            request.vehicle_contract.length_m,
            request.vehicle_contract.width_m,
        )
        if clearance is None:
            raise EvidenceFinalizationError("scan clearance is unavailable")
        result.append(ScanSample(timestamp_ns, source_stamp, clearance))
    if not result:
        raise EvidenceFinalizationError("scan topic contains no samples")
    _require_nondecreasing(
        [sample.source_stamp_s for sample in result], "scan source stamps"
    )
    return tuple(result)


def _extract_debug(records, method):
    result = []
    for timestamp_ns, message in records:
        source_stamp = _header_stamp(message, "planner debug")
        if message.method_variant != method:
            raise EvidenceFinalizationError(
                "planner debug method_variant disagrees with request.method"
            )
        candidate_total = _nonnegative_int(
            message.candidate_total, "candidate_total"
        )
        candidate_feasible = _nonnegative_int(
            message.candidate_feasible, "candidate_feasible"
        )
        if candidate_feasible > candidate_total:
            raise EvidenceFinalizationError(
                "candidate_feasible exceeds candidate_total"
            )

        backend_identity = _nonempty_string_field(
            message, "tracker_backend_identity", "planner debug"
        )
        if backend_identity != TRACKER_BACKEND_IDENTITY:
            raise EvidenceFinalizationError(
                "planner debug tracker_backend_identity is not the frozen "
                "OSQP-LTV functional-reproduction identity"
            )
        tracker_backend = _required_field(
            message, "tracker_backend", "planner debug"
        )
        expected_backend = _required_field(
            message, "TRACKER_OSQP_MPC", "planner debug"
        )
        if (
            isinstance(tracker_backend, bool)
            or not isinstance(tracker_backend, int)
            or tracker_backend != expected_backend
        ):
            raise EvidenceFinalizationError(
                "planner debug tracker_backend is not OSQP MPC"
            )

        committed_valid = _boolean_field(
            message, "committed_valid", "planner debug"
        )
        commit_reused = _boolean_field(
            message, "commit_reused", "planner debug"
        )
        trajectory_switched = _boolean_field(
            message, "trajectory_switched", "planner debug"
        )
        commit_reason = _nonempty_string_field(
            message, "commit_reason", "planner debug"
        )
        commit_progress = _finite(
            _required_field(message, "commit_progress", "planner debug"),
            "commit_progress",
        )
        commit_displacement = _finite(
            _required_field(
                message, "commit_displacement_m", "planner debug"
            ),
            "commit_displacement_m",
        )
        commit_discontinuity = _finite(
            _required_field(
                message, "commit_discontinuity_m", "planner debug"
            ),
            "commit_discontinuity_m",
        )
        if (
            commit_progress < 0.0
            or commit_progress > 1.0
            or commit_displacement < 0.0
            or commit_discontinuity < 0.0
        ):
            raise EvidenceFinalizationError(
                "planner debug commit lifecycle values are invalid"
            )
        if commit_reused and trajectory_switched:
            raise EvidenceFinalizationError(
                "planner debug commit cannot be reused and switched together"
            )
        if (commit_reused or trajectory_switched) and not committed_valid:
            raise EvidenceFinalizationError(
                "planner debug reuse/switch requires a valid commit"
            )

        fallback = _boolean_field(message, "fallback", "planner debug")
        emergency_brake = _boolean_field(
            message, "emergency_brake", "planner debug"
        )
        reported_clearance_valid = _boolean_field(
            message, "minimum_clearance_valid", "planner debug"
        )
        reported_clearance = _finite(
            message.minimum_clearance_m, "planner clearance"
        )
        if reported_clearance < 0.0 or (
            not reported_clearance_valid and reported_clearance != 0.0
        ):
            raise EvidenceFinalizationError(
                "planner clearance validity/value contract is invalid"
            )
        tracking_error_valid = _boolean_field(
            message, "tracking_error_valid", "planner debug"
        )

        adaptive_enabled = _boolean_field(
            message, "adaptive_enabled", "planner debug"
        )
        adaptive_evaluated = _boolean_field(
            message, "adaptive_evaluated", "planner debug"
        )
        adaptive_consistency_valid = _boolean_field(
            message, "adaptive_consistency_valid", "planner debug"
        )
        adaptive_consistency = _finite(
            _required_field(message, "adaptive_consistency", "planner debug"),
            "adaptive_consistency",
        )
        adaptive_triggered = _boolean_field(
            message, "adaptive_triggered", "planner debug"
        )
        adaptive_consecutive = _nonnegative_int(
            _required_field(message, "adaptive_consecutive", "planner debug"),
            "adaptive_consecutive",
        )
        adaptive_hold_elapsed = _finite(
            _required_field(
                message, "adaptive_hold_elapsed_s", "planner debug"
            ),
            "adaptive_hold_elapsed_s",
        )
        adaptive_hold_satisfied = _boolean_field(
            message, "adaptive_hold_satisfied", "planner debug"
        )
        if adaptive_consistency < 0.0 or adaptive_hold_elapsed < 0.0:
            raise EvidenceFinalizationError(
                "planner debug adaptive evidence is invalid"
            )
        if adaptive_evaluated and not adaptive_enabled:
            raise EvidenceFinalizationError(
                "planner debug adaptive evaluation requires adaptive mode"
            )
        if adaptive_consistency_valid and not adaptive_evaluated:
            raise EvidenceFinalizationError(
                "planner debug adaptive consistency requires evaluation"
            )
        if adaptive_triggered and not (
            adaptive_enabled
            and adaptive_evaluated
            and adaptive_consistency_valid
        ):
            raise EvidenceFinalizationError(
                "planner debug adaptive trigger lacks valid consistency evidence"
            )

        mpc_attempted = _boolean_field(
            message, "mpc_attempted", "planner debug"
        )
        mpc_success = _boolean_field(message, "mpc_success", "planner debug")
        mpc_status = _nonempty_string_field(
            message, "mpc_status", "planner debug"
        )
        mpc_deadline_missed = _boolean_field(
            message, "mpc_deadline_missed", "planner debug"
        )
        mpc_workspace_reused = _boolean_field(
            message, "mpc_workspace_reused", "planner debug"
        )
        if (
            mpc_success or mpc_deadline_missed or mpc_workspace_reused
        ) and not mpc_attempted:
            raise EvidenceFinalizationError(
                "planner debug MPC outcome requires an attempted solve"
            )

        result.append(
            PlannerDebugSample(
                timestamp_ns=timestamp_ns,
                source_stamp_s=source_stamp,
                candidate_total=candidate_total,
                candidate_feasible=candidate_feasible,
                tracker_backend_identity=backend_identity,
                committed_valid=committed_valid,
                commit_reused=commit_reused,
                trajectory_switched=trajectory_switched,
                commit_reason=commit_reason,
                commit_progress=commit_progress,
                commit_displacement_m=commit_displacement,
                commit_discontinuity_m=commit_discontinuity,
                fallback=fallback,
                emergency_brake=emergency_brake,
                reported_clearance_valid=reported_clearance_valid,
                reported_clearance_m=reported_clearance,
                curvature_1pm=_finite(
                    message.max_abs_curvature_inv_m, "curvature"
                ),
                curvature_rate_1pm2=_finite(
                    message.max_abs_curvature_rate_inv_m2, "curvature rate"
                ),
                lateral_error_m=_finite(
                    message.tracking_lateral_error_m, "lateral error"
                ),
                heading_error_rad=_finite(
                    message.tracking_heading_error_rad, "heading error"
                ),
                tracking_error_valid=tracking_error_valid,
                adaptive_enabled=adaptive_enabled,
                adaptive_evaluated=adaptive_evaluated,
                adaptive_consistency_valid=adaptive_consistency_valid,
                adaptive_consistency=adaptive_consistency,
                adaptive_triggered=adaptive_triggered,
                adaptive_consecutive=adaptive_consecutive,
                adaptive_hold_elapsed_s=adaptive_hold_elapsed,
                adaptive_hold_satisfied=adaptive_hold_satisfied,
                mpc_attempted=mpc_attempted,
                mpc_success=mpc_success,
                mpc_status=mpc_status,
                mpc_deadline_missed=mpc_deadline_missed,
                mpc_workspace_reused=mpc_workspace_reused,
            )
        )
    _require_nondecreasing(
        [sample.source_stamp_s for sample in result],
        "planner debug source stamps",
    )
    return tuple(result)


def _validated_profile_age(
    source_stamp, sensor_stamp, reported_age, valid, label
):
    if valid:
        age = source_stamp - sensor_stamp
        if age < 0.0:
            raise EvidenceFinalizationError(
                "{} profiling stamp is in the future".format(label)
            )
        if not math.isclose(
            age, reported_age, rel_tol=0.0, abs_tol=1.0e-3
        ):
            raise EvidenceFinalizationError(
                "reported {} age disagrees with ROS stamps".format(label)
            )
        return age
    if sensor_stamp != 0.0 or reported_age != 0.0:
        raise EvidenceFinalizationError(
            "invalid {} stamp must use zero stamp and zero age".format(label)
        )
    return None


def _extract_profiling(records):
    result = []
    for timestamp_ns, message in records:
        source_stamp = _header_stamp(message, "planner profiling")
        frame_sequence = _nonnegative_int(
            _required_field(message, "frame_sequence", "planner profiling"),
            "frame_sequence",
        )
        mpc_solve = _finite(
            _required_field(message, "mpc_solve_ms", "planner profiling"),
            "mpc_solve_ms",
        ) / 1000.0
        total = _finite(message.total_ms, "planner total_ms") / 1000.0
        deadline = _finite(message.deadline_ms, "planner deadline_ms") / 1000.0
        reported_scan_age = _finite(message.scan_age_ms, "scan_age_ms") / 1000.0
        reported_odom_age = _finite(message.odom_age_ms, "odom_age_ms") / 1000.0
        scan_stamp_ns = _time_nanoseconds(
            message.scan_stamp, "profiling scan_stamp"
        )
        odom_stamp_ns = _time_nanoseconds(
            message.odom_stamp, "profiling odom_stamp"
        )
        scan_stamp = scan_stamp_ns / 1.0e9
        odom_stamp = odom_stamp_ns / 1.0e9
        scan_stamp_valid = _boolean_field(
            message, "scan_stamp_valid", "planner profiling"
        )
        odom_stamp_valid = _boolean_field(
            message, "odom_stamp_valid", "planner profiling"
        )
        scan_age = _validated_profile_age(
            source_stamp,
            scan_stamp,
            reported_scan_age,
            scan_stamp_valid,
            "scan",
        )
        odom_age = _validated_profile_age(
            source_stamp,
            odom_stamp,
            reported_odom_age,
            odom_stamp_valid,
            "odom",
        )
        if min(mpc_solve, total, deadline) < 0.0 or deadline <= 0.0:
            raise EvidenceFinalizationError("planner profiling values are invalid")
        if mpc_solve > total + 1.0e-6:
            raise EvidenceFinalizationError(
                "mpc_solve_ms cannot exceed planner total_ms"
            )
        if type(message.deadline_missed) is not bool:
            raise EvidenceFinalizationError("deadline_missed must be boolean")
        if message.deadline_missed != (total >= deadline):
            raise EvidenceFinalizationError(
                "deadline_missed disagrees with total/deadline equality rule"
            )
        result.append(
            PlannerProfilingSample(
                timestamp_ns=timestamp_ns,
                source_stamp_s=source_stamp,
                frame_sequence=frame_sequence,
                mpc_solve_s=mpc_solve,
                total_s=total,
                deadline_s=deadline,
                scan_stamp_valid=scan_stamp_valid,
                odom_stamp_valid=odom_stamp_valid,
                scan_stamp_s=scan_stamp,
                scan_stamp_ns=scan_stamp_ns,
                odom_stamp_s=odom_stamp,
                odom_stamp_ns=odom_stamp_ns,
                scan_age_s=scan_age,
                odom_age_s=odom_age,
            )
        )
    _require_nondecreasing(
        [sample.source_stamp_s for sample in result],
        "planner profiling source stamps",
    )
    if any(
        current.frame_sequence <= previous.frame_sequence
        for previous, current in zip(result, result[1:])
    ):
        raise EvidenceFinalizationError(
            "planner profiling frame_sequence must be strictly increasing"
        )
    return tuple(result)


def _percentile(values, percentile):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * percentile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def _rms(values):
    if not values:
        return None
    return math.sqrt(sum(value * value for value in values) / float(len(values)))


def _rate(values):
    if not values:
        return None
    return sum(bool(value) for value in values) / float(len(values))


def _slope(times, values):
    if len(times) < 2:
        return None
    origin = times[0]
    normalized_times = [value - origin for value in times]
    mean_x = sum(normalized_times) / float(len(normalized_times))
    mean_y = sum(values) / float(len(values))
    denominator = sum((value - mean_x) ** 2 for value in normalized_times)
    if denominator <= 0.0:
        raise EvidenceFinalizationError("native timestamps cannot support a slope")
    numerator = sum(
        (time_value - mean_x) * (sample - mean_y)
        for time_value, sample in zip(normalized_times, values)
    )
    return numerator / denominator


def _case_metrics(samples, map_evaluator):
    status = samples.status
    try:
        base = compute_case_metrics(
            {
                "sim_time_s": tuple(sample.sim_time_s for sample in status),
                "wall_elapsed_s": tuple(sample.wall_elapsed_s for sample in status),
                "collision_count": tuple(
                    sample.collision_count for sample in status
                ),
                "reset_count": tuple(sample.reset_count for sample in status),
                "progress": tuple(sample.progress_m for sample in status),
                "lap_count": tuple(sample.lap_count for sample in status),
                "last_lap_time_s": tuple(
                    sample.last_lap_time_s for sample in status
                ),
            }
        )
    except (TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "native status metrics are invalid: {}".format(error)
        ) from error

    map_clearances = tuple(
        map_evaluator.footprint_clearance(
            Pose2D(sample.x_m, sample.y_m, sample.yaw_rad)
        )
        for sample in samples.ground_truth
    )
    scan_clearances = tuple(sample.clearance for sample in samples.scans)
    all_clearances = map_clearances + scan_clearances
    minimum_clearance = min(
        all_clearances, key=lambda measurement: measurement.clearance_m
    )
    commands = samples.commands
    finite_speeds = [
        sample.speed_mps for sample in commands if math.isfinite(sample.speed_mps)
    ]
    finite_steering = [
        sample.steering_rad
        for sample in commands
        if math.isfinite(sample.steering_rad)
    ]
    debug = samples.planner_debug
    profiling = samples.planner_profiling
    candidate_total = sum(sample.candidate_total for sample in debug)
    candidate_feasible_rate = (
        sum(sample.candidate_feasible for sample in debug) / float(candidate_total)
        if candidate_total > 0
        else None
    )
    switched = [sample for sample in debug if sample.trajectory_switched]
    tracking_valid = [sample for sample in debug if sample.tracking_error_valid]
    adaptive_enabled = [sample for sample in debug if sample.adaptive_enabled]
    adaptive_evaluated = [
        sample for sample in adaptive_enabled if sample.adaptive_evaluated
    ]
    adaptive_consistency_valid = [
        sample
        for sample in adaptive_evaluated
        if sample.adaptive_consistency_valid
    ]
    adaptive_triggered = [
        sample for sample in adaptive_evaluated if sample.adaptive_triggered
    ]
    adaptive_switched = [
        sample for sample in adaptive_triggered if sample.trajectory_switched
    ]
    attempted_mpc = [
        (debug_sample, profiling_sample)
        for debug_sample, profiling_sample in zip(debug, profiling)
        if debug_sample.mpc_attempted
    ]
    discrepancy = None
    clearance_debug = [sample for sample in debug if sample.reported_clearance_valid]
    if clearance_debug:
        timed_clearances = tuple(
            (sample.timestamp_ns, sample.clearance.clearance_m)
            for sample in samples.scans
        ) + tuple(
            (sample.timestamp_ns, clearance.clearance_m)
            for sample, clearance in zip(samples.ground_truth, map_clearances)
        )
        discrepancy = max(
            abs(
                sample.reported_clearance_m
                - min(
                    timed_clearances,
                    key=lambda item: abs(item[0] - sample.timestamp_ns),
                )[1]
            )
            for sample in clearance_debug
        )
    scan_age_profiles = [
        sample for sample in profiling if sample.scan_stamp_valid
    ]
    odom_age_profiles = [
        sample for sample in profiling if sample.odom_stamp_valid
    ]
    initial_values = {
        field.name: getattr(base, field.name)
        for field in fields(CaseMetrics)
        if field.init
    }
    initial_values.update(
        {
            "command_finite_violations": sum(
                not sample.finite for sample in commands
            ),
            "maximum_command_speed_mps": (
                max(abs(value) for value in finite_speeds)
                if finite_speeds
                else None
            ),
            "maximum_absolute_steering_rad": (
                max(abs(value) for value in finite_steering)
                if finite_steering
                else None
            ),
            "candidate_feasible_rate": candidate_feasible_rate,
            "committed_coverage": _rate(
                [sample.committed_valid for sample in debug]
            ),
            "commit_reuse_rate": _rate(
                [sample.commit_reused for sample in debug]
            ),
            "commit_switch_rate": _rate(
                [sample.trajectory_switched for sample in debug]
            ),
            "commit_progress_p50": _percentile(
                [sample.commit_progress for sample in debug], 0.50
            ),
            "commit_displacement_p95_m": _percentile(
                [sample.commit_displacement_m for sample in debug], 0.95
            ),
            "commit_handoff_discontinuity_p95_m": _percentile(
                [sample.commit_discontinuity_m for sample in switched], 0.95
            ),
            "maximum_commit_handoff_discontinuity_m": (
                max(sample.commit_discontinuity_m for sample in switched)
                if switched
                else None
            ),
            "fallback_rate": _rate([sample.fallback for sample in debug]),
            "emergency_brake_rate": _rate(
                [sample.emergency_brake for sample in debug]
            ),
            "minimum_clearance_measurement": minimum_clearance,
            "planner_clearance_discrepancy_max_m": discrepancy,
            "maximum_absolute_curvature_1pm": (
                max(abs(sample.curvature_1pm) for sample in debug)
                if debug
                else None
            ),
            "maximum_absolute_curvature_rate_1pm2": (
                max(abs(sample.curvature_rate_1pm2) for sample in debug)
                if debug
                else None
            ),
            "lateral_error_rms_m": _rms(
                [sample.lateral_error_m for sample in tracking_valid]
            ),
            "heading_error_rms_rad": _rms(
                [sample.heading_error_rad for sample in tracking_valid]
            ),
            "tracking_error_valid_rate": _rate(
                [sample.tracking_error_valid for sample in debug]
            ),
            "adaptive_enabled_rate": _rate(
                [sample.adaptive_enabled for sample in debug]
            ),
            "adaptive_evaluation_rate": (
                len(adaptive_evaluated) / float(len(adaptive_enabled))
                if adaptive_enabled
                else None
            ),
            "adaptive_consistency_valid_rate": (
                len(adaptive_consistency_valid)
                / float(len(adaptive_evaluated))
                if adaptive_evaluated
                else None
            ),
            "adaptive_consistency_p50": _percentile(
                [
                    sample.adaptive_consistency
                    for sample in adaptive_consistency_valid
                ],
                0.50,
            ),
            "adaptive_consistency_p95": _percentile(
                [
                    sample.adaptive_consistency
                    for sample in adaptive_consistency_valid
                ],
                0.95,
            ),
            "adaptive_trigger_rate": (
                len(adaptive_triggered) / float(len(adaptive_evaluated))
                if adaptive_evaluated
                else None
            ),
            "adaptive_trigger_to_switch_success_rate": (
                len(adaptive_switched) / float(len(adaptive_triggered))
                if adaptive_triggered
                else None
            ),
            "adaptive_switch_rate": (
                len(adaptive_switched) / float(len(adaptive_enabled))
                if adaptive_enabled
                else None
            ),
            "mpc_attempt_rate": _rate(
                [sample.mpc_attempted for sample in debug]
            ),
            "mpc_success_rate": _rate(
                [sample.mpc_success for sample, _ in attempted_mpc]
            ),
            "mpc_solve_p95_s": _percentile(
                [sample.mpc_solve_s for _, sample in attempted_mpc], 0.95
            ),
            "mpc_solve_p99_s": _percentile(
                [sample.mpc_solve_s for _, sample in attempted_mpc], 0.99
            ),
            "mpc_internal_deadline_miss_rate": _rate(
                [sample.mpc_deadline_missed for sample, _ in attempted_mpc]
            ),
            "mpc_workspace_reuse_rate": _rate(
                [sample.mpc_workspace_reused for sample, _ in attempted_mpc]
            ),
            "planner_latency_p50_s": _percentile(
                [sample.total_s for sample in profiling], 0.50
            ),
            "planner_latency_p95_s": _percentile(
                [sample.total_s for sample in profiling], 0.95
            ),
            "planner_latency_p99_s": _percentile(
                [sample.total_s for sample in profiling], 0.99
            ),
            "deadline_miss_rate": _rate(
                [sample.total_s >= sample.deadline_s for sample in profiling]
            ),
            "scan_age_p95_s": _percentile(
                [sample.scan_age_s for sample in scan_age_profiles], 0.95
            ),
            "scan_age_slope_s_per_s": _slope(
                [sample.timestamp_ns / 1.0e9 for sample in scan_age_profiles],
                [sample.scan_age_s for sample in scan_age_profiles],
            ) if len(scan_age_profiles) >= 2 else None,
            "odom_age_p95_s": _percentile(
                [sample.odom_age_s for sample in odom_age_profiles], 0.95
            ),
            "odom_age_slope_s_per_s": _slope(
                [sample.timestamp_ns / 1.0e9 for sample in odom_age_profiles],
                [sample.odom_age_s for sample in odom_age_profiles],
            ) if len(odom_age_profiles) >= 2 else None,
            "speed_p50_mps": _percentile(
                [sample.speed_mps for sample in samples.ground_truth], 0.50
            ),
            "speed_p90_mps": _percentile(
                [sample.speed_mps for sample in samples.ground_truth], 0.90
            ),
            "speed_p99_mps": _percentile(
                [sample.speed_mps for sample in samples.ground_truth], 0.99
            ),
        }
    )
    return CaseMetrics(**initial_values)


def _reconcile_terminal_partial_planner_frame(
    status, committed_trajectories, debug, profiling
):
    """Exclude only a provable recorder-stop cut of the final planner frame.

    Path, Debug, and Profiling are separate DDS topics published in that order
    from one typed frame, but rosbag2 cannot commit them atomically.  The
    benchmark deliberately stops the recorder first to freeze the evidence
    boundary, so SIGINT may retain either only the leading Path, or Path plus
    Debug without the trailing Profiling.  No interior or older mismatch is
    repairable.
    """

    if len(debug) == len(profiling):
        complete_valid_count = sum(
            sample.committed_valid for sample in debug
        )
        if len(committed_trajectories) == complete_valid_count:
            return committed_trajectories, debug, profiling, None
        if (
            len(committed_trajectories) != complete_valid_count + 1
            or not status
            or not profiling
        ):
            return committed_trajectories, debug, profiling, None

        terminal_path = committed_trajectories[-1]
        last_profile = profiling[-1]
        last_status = status[-1]
        terminal_lag_ns = (
            terminal_path.timestamp_ns - last_status.timestamp_ns
        )
        if (
            not last_profile.scan_stamp_valid
            or terminal_path.timestamp_ns <= last_profile.timestamp_ns
            or terminal_path.source_stamp_ns <= last_profile.scan_stamp_ns
            or abs(terminal_lag_ns)
            > _TERMINAL_PARTIAL_PLANNER_MAX_LAG_NS
        ):
            return committed_trajectories, debug, profiling, None

        audit = TerminalPartialPlannerFrame(
            raw_debug_frame_count=len(debug),
            raw_profiling_frame_count=len(profiling),
            raw_committed_trajectory_count=len(committed_trajectories),
            excluded_debug_frame_count=0,
            excluded_committed_trajectory_count=1,
            terminal_debug_timestamp_ns=None,
            last_complete_profiling_timestamp_ns=last_profile.timestamp_ns,
            last_status_timestamp_ns=last_status.timestamp_ns,
            terminal_debug_after_status_s=None,
            terminal_committed_trajectory_timestamp_ns=(
                terminal_path.timestamp_ns
            ),
            terminal_committed_trajectory_after_status_s=(
                terminal_lag_ns / 1.0e9
            ),
        )
        return committed_trajectories[:-1], debug, profiling, audit
    if (
        len(debug) != len(profiling) + 1
        or not status
        or not profiling
    ):
        raise EvidenceFinalizationError(
            "planner debug/profiling frame counts disagree"
        )

    terminal_debug = debug[-1]
    last_profile = profiling[-1]
    last_status = status[-1]
    terminal_lag_ns = terminal_debug.timestamp_ns - last_status.timestamp_ns
    if (
        terminal_debug.source_stamp_s
        <= last_profile.source_stamp_s
        + _EVIDENCE_STAMP_ALIGNMENT_TOLERANCE_S
        or terminal_debug.timestamp_ns <= last_profile.timestamp_ns
        or terminal_lag_ns < 0
        or terminal_lag_ns > _TERMINAL_PARTIAL_PLANNER_MAX_LAG_NS
    ):
        raise EvidenceFinalizationError(
            "planner debug/profiling frame counts disagree"
        )

    complete_debug = debug[:-1]
    complete_valid_count = sum(
        sample.committed_valid for sample in complete_debug
    )
    excluded_path_count = 0
    terminal_path_timestamp_ns = None
    terminal_path_after_status_s = None
    if terminal_debug.committed_valid:
        if len(committed_trajectories) != complete_valid_count + 1:
            raise EvidenceFinalizationError(
                "terminal partial planner frame path evidence disagrees"
            )
        terminal_path = committed_trajectories[-1]
        if (
            not last_profile.scan_stamp_valid
            or terminal_path.timestamp_ns <= last_profile.timestamp_ns
            or terminal_path.timestamp_ns > terminal_debug.timestamp_ns
            or terminal_path.source_stamp_ns <= last_profile.scan_stamp_ns
        ):
            raise EvidenceFinalizationError(
                "terminal partial planner frame path evidence disagrees"
            )
        committed_trajectories = committed_trajectories[:-1]
        excluded_path_count = 1
        terminal_path_timestamp_ns = terminal_path.timestamp_ns
        terminal_path_after_status_s = (
            terminal_path.timestamp_ns - last_status.timestamp_ns
        ) / 1.0e9

    audit = TerminalPartialPlannerFrame(
        raw_debug_frame_count=len(debug),
        raw_profiling_frame_count=len(profiling),
        raw_committed_trajectory_count=(
            len(committed_trajectories) + excluded_path_count
        ),
        excluded_debug_frame_count=1,
        excluded_committed_trajectory_count=excluded_path_count,
        terminal_debug_timestamp_ns=terminal_debug.timestamp_ns,
        last_complete_profiling_timestamp_ns=last_profile.timestamp_ns,
        last_status_timestamp_ns=last_status.timestamp_ns,
        terminal_debug_after_status_s=terminal_lag_ns / 1.0e9,
        terminal_committed_trajectory_timestamp_ns=(
            terminal_path_timestamp_ns
        ),
        terminal_committed_trajectory_after_status_s=(
            terminal_path_after_status_s
        ),
    )
    return committed_trajectories, complete_debug, profiling, audit


def _extract_native_samples(
    grouped, request, map_evaluator, expected_controller_mode
):
    topic_contract = dict(request.required_topics)
    for topic, expected_type in _CORE_TOPIC_TYPES.items():
        if topic_contract.get(topic) != expected_type:
            raise EvidenceFinalizationError(
                "required_topics omits or changes core topic {}".format(topic)
            )
    for topic, expected_type in _PLANNER_TOPIC_TYPES.items():
        if topic in topic_contract and topic_contract[topic] != expected_type:
            raise EvidenceFinalizationError(
                "planner evidence topic {} has wrong type".format(topic)
            )
    status = _extract_status(grouped["/f1tenth_gym/experiment_status"])
    commands = _extract_commands(grouped["/drive_vda_shadow"])
    odometry = _extract_odometry(grouped["/odom"], False)
    ground_truth = _extract_odometry(
        grouped["/vda_benchmark/ground_truth/odom"], True
    )
    scans = _extract_scans(grouped["/scan"], request)
    debug = _extract_debug(grouped.get("/vda_rhp/planner_debug", ()), request.method)
    profiling = _extract_profiling(
        grouped.get("/vda_rhp/planner_profiling", ())
    )
    committed_trajectories = (
        _extract_committed_trajectories(
            grouped.get("/vda_rhp/committed_trajectory", ()),
            request.vehicle_contract,
        )
        if "/vda_rhp/committed_trajectory" in topic_contract
        else ()
    )
    (
        committed_trajectories,
        debug,
        profiling,
        terminal_partial_planner_frame,
    ) = _reconcile_terminal_partial_planner_frame(
        status, committed_trajectories, debug, profiling
    )
    if debug or profiling:
        for debug_sample, profiling_sample in zip(debug, profiling):
            if abs(
                debug_sample.source_stamp_s - profiling_sample.source_stamp_s
            ) > _EVIDENCE_STAMP_ALIGNMENT_TOLERANCE_S:
                raise EvidenceFinalizationError(
                    "planner debug/profiling source stamps disagree"
                )
            if (
                not debug_sample.mpc_attempted
                and profiling_sample.mpc_solve_s > 1.0e-9
            ):
                raise EvidenceFinalizationError(
                    "planner profiling reports MPC solve time without an attempt"
                )
    if expected_controller_mode is not None:
        expected_adaptive = expected_controller_mode == "adaptive"
        real_decisions = tuple(
            sample
            for sample in debug
            if (
                sample.candidate_total > 0
                or sample.mpc_attempted
                or sample.committed_valid
            )
        )
        if not real_decisions:
            raise EvidenceFinalizationError(
                "controller mode has no real decision evidence"
            )
        if any(
            sample.adaptive_enabled != expected_adaptive
            for sample in real_decisions
        ):
            raise EvidenceFinalizationError(
                "planner debug adaptive_enabled disagrees with manifest "
                "controller mode"
            )

        valid_commit_frames = tuple(
            (debug_sample, profiling_sample)
            for debug_sample, profiling_sample in zip(debug, profiling)
            if debug_sample.committed_valid
        )
        if len(committed_trajectories) != len(valid_commit_frames):
            raise EvidenceFinalizationError(
                "committed trajectory count disagrees with valid commit decisions"
            )
        for path_sample, (_, profiling_sample) in zip(
            committed_trajectories, valid_commit_frames
        ):
            if not profiling_sample.scan_stamp_valid:
                raise EvidenceFinalizationError(
                    "valid commit decision lacks a valid scan source stamp"
                )
            if path_sample.source_stamp_ns != profiling_sample.scan_stamp_ns:
                raise EvidenceFinalizationError(
                    "committed trajectory stamp disagrees with valid commit "
                    "decision scan stamp"
                )
    return OfflineMetricSamples(
        status=status,
        commands=commands,
        scans=scans,
        odometry=odometry,
        ground_truth=ground_truth,
        committed_trajectories=committed_trajectories,
        planner_debug=debug,
        planner_profiling=profiling,
        terminal_partial_planner_frame=terminal_partial_planner_frame,
    )


def _validate_completed_run_duration(duration_s, bag, samples):
    """Require a completed run to cover its bound manifest duration."""

    status = samples.status
    if len(status) < 2:
        raise EvidenceFinalizationError(
            "manifest duration requires at least two status samples"
        )
    status_span_s = status[-1].wall_elapsed_s - status[0].wall_elapsed_s
    receipt_span_s = (
        status[-1].timestamp_ns - status[0].timestamp_ns
    ) / 1.0e9
    if (
        status_span_s + _RUN_DURATION_COVERAGE_TOLERANCE_S < duration_s
        or receipt_span_s + _RUN_DURATION_COVERAGE_TOLERANCE_S < duration_s
        or status[-1].wall_elapsed_s > duration_s + 1.0
        or receipt_span_s > duration_s + 1.0
    ):
        raise EvidenceFinalizationError(
            "manifest duration_s is not tightly covered by active status evidence"
        )


def _vehicle_dict(contract):
    return validate_vehicle_contract(contract).to_dict()


def _vehicle_contract_document(request):
    contract = validate_vehicle_contract(request.vehicle_contract)
    bridge_geometry = {
        "vehicle_length": contract.length_m,
        "vehicle_width": contract.width_m,
        "vehicle_wheelbase": contract.wheelbase_m,
        "vehicle_lf": contract.lf_m,
        "vehicle_lr": contract.lr_m,
        "laser_x_offset": contract.laser_x_offset_m,
    }
    return {
        "schema_version": 2,
        "binding": _binding_dict(request.vehicle_contract_binding),
        "contract": contract.to_dict(),
        "runtime_surfaces": {
            "bridge_legacy_geometry": bridge_geometry,
            "gym_params": contract.gym_params(),
            "planner_geometry": {
                "status": "not_applicable",
                "authorized_values": dict(contract.planner_geometry),
            },
            "evaluator_geometry": dict(contract.evaluator_geometry),
            "base_to_laser_x_m": contract.laser_x_offset_m,
            "scan_origin_x_m": contract.lidar_dist_m,
            "derived_limits": {
                "maximum_curvature_inv_m": (
                    contract.maximum_curvature_inv_m
                ),
                "maximum_steering_rate_radps": (
                    contract.maximum_steering_rate_radps
                ),
                "maximum_acceleration_mps2": (
                    contract.maximum_acceleration_mps2
                ),
                "conservative_brake_deceleration_mps2": (
                    contract.conservative_brake_deceleration_mps2
                ),
                "hardware_speed_limit_mps": contract.hardware_speed_limit_mps,
            },
        },
    }


def _bag_file_bindings(recording, bag):
    bindings = []
    for name in ("metadata.yaml",) + tuple(bag.storage_files):
        path = recording / name
        try:
            if not path.is_file() or path.is_symlink():
                raise EvidenceFinalizationError(
                    "bag evidence file is not a regular file: {}".format(name)
                )
            payload = path.read_bytes()
        except OSError as error:
            raise EvidenceFinalizationError(
                "cannot bind bag evidence file {}: {}".format(name, error)
            ) from error
        bindings.append(
            {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        )
    return tuple(bindings)


def _case_input_bindings(case_directory):
    bindings = {}
    for name in (
        "manifest.yaml",
        "params.yaml",
        "processes.json",
        "events.jsonl",
    ):
        path = case_directory / name
        try:
            if not path.is_file() or path.is_symlink():
                raise EvidenceFinalizationError(
                    "case input is not a regular file: {}".format(name)
                )
            payload = path.read_bytes()
        except OSError as error:
            raise EvidenceFinalizationError(
                "cannot bind case input {}: {}".format(name, error)
            ) from error
        if not payload:
            raise EvidenceFinalizationError(
                "case input is empty: {}".format(name)
            )
        bindings[name] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "scope": (
                "pre_terminal_prefix"
                if name == "events.jsonl"
                else "complete_file"
            ),
        }
    return bindings


def _binding_dict(binding):
    return {"path": str(binding.path), "sha256": binding.sha256}


def _gate_dict(gates):
    return {
        "method": gates.method,
        "required_topics": dict(gates.required_topics),
        "metric_gates": [asdict(gate) for gate in gates.metric_gates],
    }


def _evidence_context(
    request,
    bag,
    bag_bindings,
    samples,
    case_input_bindings,
    selected_graph,
    manifest_duration_s,
    controller_mode,
    active_run_window=None,
):
    native_counts = {
        name: len(getattr(samples, name))
        for name in (
            "status",
            "commands",
            "scans",
            "odometry",
            "ground_truth",
            "committed_trajectories",
            "planner_debug",
            "planner_profiling",
        )
    }
    debug = samples.planner_debug
    profiling = samples.planner_profiling
    planner_contract = {
        "tracker_backend_identities": sorted(
            {sample.tracker_backend_identity for sample in debug}
        ),
        "debug_frame_count": len(debug),
        "profiling_frame_count": len(profiling),
        "minimum_clearance_valid_frame_count": sum(
            sample.reported_clearance_valid for sample in debug
        ),
        "tracking_error_valid_frame_count": sum(
            sample.tracking_error_valid for sample in debug
        ),
        "adaptive_enabled_frame_count": sum(
            sample.adaptive_enabled for sample in debug
        ),
        "adaptive_evaluated_frame_count": sum(
            sample.adaptive_evaluated for sample in debug
        ),
        "adaptive_triggered_frame_count": sum(
            sample.adaptive_triggered for sample in debug
        ),
        "mpc_attempted_frame_count": sum(
            sample.mpc_attempted for sample in debug
        ),
        "mpc_success_frame_count": sum(sample.mpc_success for sample in debug),
        "valid_commit_frame_count": sum(
            sample.committed_valid for sample in debug
        ),
        "committed_trajectory_count": len(samples.committed_trajectories),
        "minimum_committed_path_arc_length_m": (
            _MINIMUM_COMMITTED_PATH_ARC_LENGTH_M
        ),
        "scan_stamp_valid_frame_count": sum(
            sample.scan_stamp_valid for sample in profiling
        ),
        "odom_stamp_valid_frame_count": sum(
            sample.odom_stamp_valid for sample in profiling
        ),
    }
    return {
        "schema_version": 2,
        "method": request.method,
        "controller_mode": controller_mode,
        "outcome": asdict(request.outcome),
        "relay_enabled": request.relay_enabled,
        "required_topics": dict(request.required_topics),
        "vehicle_contract": _vehicle_contract_document(request),
        "graph_identity_contract": {
            "expected_control_roles": dict(
                request.graph_identity_contract.expected_control_roles
            ),
            "trusted_non_control_roles": dict(
                request.graph_identity_contract.trusted_non_control_roles
            ),
            "relay_enabled": request.graph_identity_contract.relay_enabled,
        },
        "gates": _gate_dict(request.gates),
        "coverage_contract": {
            "graph_heartbeat_max_gap_s": _GRAPH_HEARTBEAT_MAX_GAP_S,
            "graph_event_boundary_tolerance_s": (
                _GRAPH_EVENT_BOUNDARY_TOLERANCE_S
            ),
            "native_topic_max_gap_s": _NATIVE_TOPIC_MAX_GAP_NS / 1.0e9,
            "native_source_topic_max_gap_s": (
                _NATIVE_SOURCE_TOPIC_MAX_GAP_S
            ),
            "native_source_receipt_max_skew_s": (
                _NATIVE_SOURCE_RECEIPT_MAX_SKEW_S
            ),
            "sparse_event_evidence_topics": sorted(
                _SPARSE_EVENT_EVIDENCE_TOPICS
            ),
            "headerless_receipt_only_topics": sorted(
                _HEADERLESS_RECEIPT_ONLY_TOPICS
            ),
            "manifest_duration_s": manifest_duration_s,
            "run_duration_coverage_tolerance_s": (
                _RUN_DURATION_COVERAGE_TOLERANCE_S
            ),
            "minimum_samples_per_required_topic": 2,
            "active_run_window": (
                None
                if active_run_window is None
                else asdict(active_run_window)
            ),
            "terminal_partial_planner_max_lag_s": (
                _TERMINAL_PARTIAL_PLANNER_MAX_LAG_NS / 1.0e9
            ),
        },
        "cleanup_proof": asdict(request.cleanup),
        "selected_graph": selected_graph,
        "case_input_bindings": case_input_bindings,
        "input_bindings": {
            "vehicle_contract": _binding_dict(
                request.vehicle_contract_binding
            ),
            "map_yaml": _binding_dict(request.map_yaml_binding),
            "map_image": _binding_dict(request.map_image_binding),
            "runtime": {
                binding.path.name: _binding_dict(binding)
                for binding in request.runtime_bindings
            },
            "prepared_case_inputs": {
                binding.path.name: _binding_dict(binding)
                for binding in request.prepared_input_bindings
            },
        },
        "bag": {
            "path": str(bag.path),
            "message_count": bag.message_count,
            "start_time_ns": bag.start_time_ns,
            "end_time_ns": bag.end_time_ns,
            "duration_ns": bag.duration_ns,
            "files": list(bag_bindings),
        },
        "topic_sample_counts": {
            topic.name: topic.sql_count for topic in bag.topics
        },
        "native_sample_counts": native_counts,
        "terminal_partial_planner_frame": (
            None
            if samples.terminal_partial_planner_frame is None
            else asdict(samples.terminal_partial_planner_frame)
        ),
        "planner_evidence_contract": planner_contract,
    }


def _json_payload(value):
    return (
        json.dumps(
            value,
            allow_nan=False,
            indent=2,
            sort_keys=True,
            separators=(",", ": "),
        )
        + "\n"
    ).encode("utf-8")


def _csv_payload(metrics):
    values = metrics.to_dict()
    field_names = sorted(values)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=field_names, lineterminator="\n")
    writer.writeheader()
    row = {}
    for name in field_names:
        value = values[name]
        if isinstance(value, Mapping):
            value = json.dumps(value, allow_nan=False, sort_keys=True)
        row[name] = "" if value is None else value
    writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def _verdict_payload(verdict, request, evidence_context):
    vehicle = _vehicle_contract_document(request)
    lines = [
        "# Verdict: {}".format("PASS" if verdict.passed else "FAIL"),
        "",
        "Method: `{}`".format(verdict.method),
        "",
        "Run outcome: `{}` (`{}`)".format(
            request.outcome.status, request.outcome.reason
        ),
        "",
        "Vehicle contract: `{}`".format(
            json.dumps(vehicle, allow_nan=False, sort_keys=True)
        ),
        "",
        "Native sample counts: `{}`".format(
            json.dumps(
                evidence_context["native_sample_counts"],
                allow_nan=False,
                sort_keys=True,
            )
        ),
        "",
        "Input bindings: `{}`".format(
            json.dumps(
                evidence_context["input_bindings"],
                allow_nan=False,
                sort_keys=True,
            )
        ),
        "",
        "Bag binding: `{}`".format(
            json.dumps(
                evidence_context["bag"], allow_nan=False, sort_keys=True
            )
        ),
        "",
        "| Gate | Value | Result | Reason |",
        "| --- | ---: | :---: | --- |",
    ]
    for result in verdict.results:
        value = "unavailable" if result.value is None else repr(result.value)
        lines.append(
            "| {} | {} | {} | {} |".format(
                result.name,
                value,
                "PASS" if result.passed else "FAIL",
                result.reason,
            )
        )
    if verdict.failed_gates:
        lines.extend(
            (
                "",
                "Failed gates: {}".format(
                    ", ".join(
                        "`{}`".format(name) for name in verdict.failed_gates
                    )
                ),
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _atomic_write(path, payload):
    """Replace one artifact with the rename as the commit linearization point.

    A file-content fsync failure occurs before the replace and is reported as a
    failure.  Once ``os.replace`` succeeds, the official path is committed;
    a later directory-fsync error is therefore not reported as a failed write
    that nevertheless left an official artifact behind.  A crash in that small
    durability window can only remove the marker, which remains fail-closed.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}-".format(path.name), suffix=".tmp", dir=str(path.parent)
    )
    replaced = False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, str(path))
        replaced = True
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_fd = os.open(str(path.parent), directory_flags)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        if replaced:
            return
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _record_binding(record):
    return FileBinding(path=record["path"], sha256=record["sha256"])


def _bind_artifact(path):
    path = _absolute_path(path, "artifact path")
    try:
        if not path.is_file() or path.is_symlink():
            raise EvidenceFinalizationError(
                "generated artifact is not a regular file: {}".format(path)
            )
        payload = path.read_bytes()
    except OSError as error:
        raise EvidenceFinalizationError(
            "cannot bind generated artifact {}: {}".format(path, error)
        ) from error
    if not payload:
        raise EvidenceFinalizationError(
            "generated artifact is empty: {}".format(path)
        )
    return ArtifactBinding(
        path=path,
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )


def _verify_artifact_binding(binding):
    try:
        if not binding.path.is_file() or binding.path.is_symlink():
            raise EvidenceFinalizationError(
                "artifact evidence changed before terminal commit: {}".format(
                    binding.path
                )
            )
        payload = binding.path.read_bytes()
    except OSError as error:
        raise EvidenceFinalizationError(
            "artifact evidence changed before terminal commit: {}".format(error)
        ) from error
    if (
        len(payload) != binding.size_bytes
        or hashlib.sha256(payload).hexdigest() != binding.sha256
    ):
        raise EvidenceFinalizationError(
            "artifact evidence changed before terminal commit: {}".format(
                binding.path
            )
        )


def _expected_terminal_outcome(request, verdict):
    status = request.outcome.status
    reason = request.outcome.reason
    if status == "completed" and not verdict.passed:
        status = "dnf"
        reason = "evidence_verdict_failed: {}".format(
            ",".join(verdict.failed_gates)
        )
    return status, reason


def _require_exact_terminal_event(events, expected_status, expected_reason):
    terminal_events = tuple(
        event for event in events if event["event"] == "case_finished"
    )
    if len(terminal_events) != 1 or events[-1] is not terminal_events[0]:
        raise EvidenceFinalizationError(
            "exactly one final case_finished terminal event is required"
        )
    terminal = terminal_events[0]
    if set(terminal) != {"event", "time_s", "status", "reason"}:
        raise EvidenceFinalizationError(
            "case_finished terminal event has unexpected fields"
        )
    if (
        terminal["status"] != expected_status
        or terminal["reason"] != expected_reason
    ):
        raise EvidenceFinalizationError(
            "case_finished terminal outcome disagrees with finalization"
        )
    return terminal


def _write_artifacts(
    request,
    graph,
    metrics,
    verdict,
    evidence_context,
    case_input_bindings,
    bag_bindings,
):
    directory = request.case_directory
    paths = {
        "graph_json": directory / "graph.json",
        "vehicle_contract_json": directory / "vehicle_contract.json",
        "metrics_json": directory / "metrics.json",
        "metrics_csv": directory / "metrics.csv",
        "verdict_markdown": directory / "verdict.md",
    }
    _atomic_write(paths["graph_json"], _json_payload(graph.to_dict()))
    _atomic_write(
        paths["vehicle_contract_json"],
        _json_payload(_vehicle_contract_document(request)),
    )
    metrics_document = metrics.to_dict()
    metrics_document["evidence"] = evidence_context
    _atomic_write(paths["metrics_json"], _json_payload(metrics_document))
    _atomic_write(paths["metrics_csv"], _csv_payload(metrics))
    artifact_bindings = tuple(
        _bind_artifact(paths[name])
        for name in (
            "graph_json",
            "vehicle_contract_json",
            "metrics_json",
            "metrics_csv",
        )
    )
    verdict_payload = _verdict_payload(verdict, request, evidence_context)
    deferred = None
    if request.defer_verdict_commit:
        pending_path = directory / ".verdict.md.pending"
        _atomic_write(pending_path, verdict_payload)
        expected_status, expected_reason = _expected_terminal_outcome(
            request, verdict
        )
        events_binding = case_input_bindings["events.jsonl"]
        process_binding = _record_binding(
            case_input_bindings["processes.json"]
        )
        deferred = DeferredVerdictCommit(
            pending_path=pending_path,
            final_path=paths["verdict_markdown"],
            sha256=hashlib.sha256(verdict_payload).hexdigest(),
            events_path=events_binding["path"],
            events_prefix_sha256=events_binding["sha256"],
            events_prefix_size_bytes=events_binding["size_bytes"],
            expected_terminal_status=expected_status,
            expected_terminal_reason=expected_reason,
            input_bindings=(
                request.vehicle_contract_binding,
                request.map_yaml_binding,
                request.map_image_binding,
            )
            + request.runtime_bindings
            + request.prepared_input_bindings
            + (process_binding,),
            bag_bindings=tuple(
                _record_binding(record) for record in bag_bindings
            ),
            artifact_bindings=artifact_bindings,
        )
    else:
        # The verdict is the commit marker and is deliberately written last.
        if verdict.passed:
            expected_status, expected_reason = _expected_terminal_outcome(
                request, verdict
            )
            _require_exact_terminal_event(
                _read_events(request.case_directory / "events.jsonl"),
                expected_status,
                expected_reason,
            )
        _atomic_write(paths["verdict_markdown"], verdict_payload)
    return paths, deferred


def commit_deferred_verdict(result):
    """Install a bound pending verdict as the final durable case write."""

    if not isinstance(result, FinalizationResult):
        raise TypeError("result must be a FinalizationResult")
    deferred = result.deferred_verdict
    if not isinstance(deferred, DeferredVerdictCommit):
        raise EvidenceFinalizationError(
            "finalization result has no deferred verdict to commit"
        )
    if result.artifact_paths.get("verdict_markdown") != deferred.final_path:
        raise EvidenceFinalizationError(
            "deferred verdict disagrees with finalization artifacts"
        )
    try:
        if (
            not deferred.pending_path.is_file()
            or deferred.pending_path.is_symlink()
            or deferred.final_path.is_symlink()
        ):
            raise EvidenceFinalizationError(
                "deferred verdict file identity is invalid"
            )
        for binding in deferred.input_bindings:
            _read_bound_bytes(binding)
        for binding in deferred.bag_bindings:
            _read_bound_bytes(binding)
        for binding in deferred.artifact_bindings:
            _verify_artifact_binding(binding)
        bag_directory = deferred.bag_bindings[0].path.parent
        if not bag_directory.is_dir() or bag_directory.is_symlink():
            raise EvidenceFinalizationError(
                "deferred bag directory identity is invalid"
            )
        expected_bag_names = {
            binding.path.name for binding in deferred.bag_bindings
        }
        if {path.name for path in bag_directory.iterdir()} != expected_bag_names:
            raise EvidenceFinalizationError(
                "bag evidence changed before terminal commit"
            )
        if (
            not deferred.events_path.is_file()
            or deferred.events_path.is_symlink()
        ):
            raise EvidenceFinalizationError(
                "events file identity is invalid before terminal commit"
            )
        events_payload = deferred.events_path.read_bytes()
        prefix_size = deferred.events_prefix_size_bytes
        if len(events_payload) <= prefix_size:
            raise EvidenceFinalizationError(
                "case_finished terminal event is missing"
            )
        if hashlib.sha256(events_payload[:prefix_size]).hexdigest() != (
            deferred.events_prefix_sha256
        ):
            raise EvidenceFinalizationError(
                "preterminal events prefix changed before terminal commit"
            )
        suffix = events_payload[prefix_size:]
        if not suffix.endswith(b"\n") or len(suffix.splitlines()) != 1:
            raise EvidenceFinalizationError(
                "exactly one case_finished terminal suffix is required"
            )
        events = _read_events(deferred.events_path)
        _require_exact_terminal_event(
            events,
            deferred.expected_terminal_status,
            deferred.expected_terminal_reason,
        )
        payload = deferred.pending_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != deferred.sha256:
            raise EvidenceFinalizationError(
                "deferred verdict changed before terminal commit"
            )
    except EvidenceFinalizationError:
        raise
    except OSError as error:
        raise EvidenceFinalizationError(
            "deferred verdict commit failed: {}".format(error)
        ) from error
    try:
        os.replace(str(deferred.pending_path), str(deferred.final_path))
    except OSError as error:
        raise EvidenceFinalizationError(
            "deferred verdict commit failed: {}".format(error)
        ) from error

    # The replace is the externally visible commit point.  Reporting failure
    # after it would contradict the official verdict path that now exists.
    directory_fd = None
    try:
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_fd = os.open(
            str(deferred.final_path.parent), directory_flags
        )
        os.fsync(directory_fd)
    except OSError:
        return
    finally:
        if directory_fd is not None:
            try:
                os.close(directory_fd)
            except OSError:
                pass


def _validate_request_contracts(request):
    if request.gates.method != request.method:
        raise EvidenceFinalizationError(
            "request.method and gates.method disagree"
        )
    if tuple(request.gates.required_topics) != tuple(request.required_topics):
        raise EvidenceFinalizationError(
            "request.required_topics and gates.required_topics disagree"
        )
    if request.relay_enabled != request.graph_identity_contract.relay_enabled:
        raise EvidenceFinalizationError(
            "request relay authority disagrees with graph identity contract"
        )


def finalize_case_evidence(request):
    """Finalize raw evidence after cleanup and write verdict as commit marker."""

    if not isinstance(request, FinalizationRequest):
        raise TypeError("request must be a FinalizationRequest")
    _require_cleanup_proof(request.cleanup)
    _validate_request_contracts(request)
    try:
        bound_payloads = _verify_bindings(request)
        _validate_vehicle_contract_authority(request)
        _validate_runtime_bindings(request, bound_payloads)
        duration_s, controller_mode = _validate_prepared_case_inputs(
            request, bound_payloads
        )
        events = _read_events(request.case_directory / "events.jsonl")
        case_input_bindings = _case_input_bindings(request.case_directory)
        process_names = _load_process_registry(
            request.case_directory / "processes.json", request.cleanup
        )
        cleanup_index = _strict_cleanup_events(
            events, request.cleanup, process_names
        )
        _validate_graph_heartbeats(events, cleanup_index, request.outcome)
        recording = _validate_bag_directory(request.case_directory)
        bag = read_bag(recording, dict(request.required_topics))
        _verify_declared_bag_files(recording, bag)
        bag_bindings = _bag_file_bindings(recording, bag)
        graph, selected_graph = _select_graph(
            events, cleanup_index, request
        )
        map_evaluator = _load_map(request, bound_payloads)
        grouped = _deserialize_by_topic(bag)
        active_run_window = None
        try:
            manifest_document = yaml.safe_load(
                bound_payloads[
                    next(
                        binding.path
                        for binding in request.prepared_input_bindings
                        if binding.path.name == "manifest.yaml"
                    )
                ].decode("utf-8")
            )
        except (KeyError, StopIteration, UnicodeDecodeError, yaml.YAMLError):
            manifest_document = {}
        if manifest_document.get("benchmark_hold_until_command") is True:
            _validate_held_benchmark_events(events, cleanup_index)
            grouped, active_run_window = _select_active_run_window(
                grouped, duration_s, request.outcome
            )
        _validate_native_topic_coverage(grouped, active_run_window)
        _validate_source_stamp_coverage(grouped, request.required_topics)
        native_samples = _extract_native_samples(
            grouped, request, map_evaluator, controller_mode
        )
        if request.outcome.status == "completed":
            _validate_completed_run_duration(duration_s, bag, native_samples)
        metrics = _case_metrics(native_samples, map_evaluator)
        evidence = CaseEvidence(
            bag=bag,
            graph=graph,
            graph_identity_contract=request.graph_identity_contract,
            metrics=metrics,
            vehicle_contract=request.vehicle_contract,
        )
        verdict = evaluate_case(evidence, request.gates)
        if request.outcome.status != "completed":
            outcome_failure = "run_outcome_{}".format(request.outcome.status)
            failures = verdict.failed_gates
            if outcome_failure not in failures:
                failures = failures + (outcome_failure,)
            verdict = Verdict(
                passed=False,
                failed_gates=failures,
                results=verdict.results,
                method=verdict.method,
            )
        # Detect mutation after parsing/metric computation but before commit.
        final_payloads = _verify_bindings(request)
        _validate_vehicle_contract_authority(request)
        _validate_runtime_bindings(request, final_payloads)
        final_prepared_contract = _validate_prepared_case_inputs(
            request, final_payloads
        )
        if final_prepared_contract != (duration_s, controller_mode):
            raise EvidenceFinalizationError(
                "manifest duration/controller mode changed during offline "
                "finalization"
            )
        if _bag_file_bindings(recording, bag) != bag_bindings:
            raise EvidenceFinalizationError(
                "bag evidence changed during offline finalization"
            )
        if _case_input_bindings(request.case_directory) != case_input_bindings:
            raise EvidenceFinalizationError(
                "case input evidence changed during offline finalization"
            )
        evidence_context = _evidence_context(
            request,
            bag,
            bag_bindings,
            native_samples,
            case_input_bindings,
            selected_graph,
            duration_s,
            controller_mode,
            active_run_window,
        )
        paths, deferred_verdict = _write_artifacts(
            request,
            graph,
            metrics,
            verdict,
            evidence_context,
            case_input_bindings,
            bag_bindings,
        )
        return FinalizationResult(
            evidence=evidence,
            verdict=verdict,
            native_samples=native_samples,
            artifact_paths=paths,
            deferred_verdict=deferred_verdict,
        )
    except EvidenceFinalizationError:
        raise
    except (BagValidationError, OSError, TypeError, ValueError) as error:
        raise EvidenceFinalizationError(
            "case evidence finalization failed: {}".format(error)
        ) from error


__all__ = (
    "ArtifactBinding",
    "CleanupProof",
    "DeferredVerdictCommit",
    "EvidenceFinalizationError",
    "FileBinding",
    "FinalizationRequest",
    "FinalizationResult",
    "GraphIdentityContract",
    "OfflineMetricSamples",
    "RunOutcome",
    "commit_deferred_verdict",
    "finalize_case_evidence",
)
