"""Append-only expansion and execution of registered benchmark matrices."""

import argparse
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import yaml

from .case_runner import (
    CaseResult,
    CleanupIncomplete,
    RequiredProcessExited,
    RunnerTermination,
    build_production_runner,
    discover_repository_root,
    run_with_signal_handlers,
)
from .manifest import CaseManifest


TRACK_ASSET_FIELDS = (
    "map_base",
    "map_yaml",
    "map_image",
    "centerline_csv",
)


def _canonical_track_asset_tuple(source: Mapping[str, Any]) -> Tuple[Path, ...]:
    assets = []
    for name in TRACK_ASSET_FIELDS:
        value = source.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError("campaign track needs a resolved full map asset tuple")
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError("campaign track asset paths must be absolute")
        assets.append(path.resolve())
    return tuple(assets)


@dataclass(frozen=True)
class CampaignRow:
    track: str
    method: str
    seed: int
    case_id: str
    status: str
    reason: str
    result_path: Optional[Path]
    evidence_failure: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track": self.track,
            "method": self.method,
            "seed": self.seed,
            "case_id": self.case_id,
            "status": self.status,
            "reason": self.reason,
            "result_path": (
                str(self.result_path) if self.result_path is not None else None
            ),
            "evidence_failure": self.evidence_failure,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CampaignRow":
        required = {
            "track",
            "method",
            "seed",
            "case_id",
            "status",
            "reason",
            "result_path",
            "evidence_failure",
        }
        if set(data) != required:
            raise ValueError("invalid persisted campaign row fields")
        if not isinstance(data["seed"], int) or isinstance(data["seed"], bool):
            raise ValueError("invalid persisted campaign seed")
        for name in ("track", "method", "case_id", "status", "reason"):
            if not isinstance(data[name], str):
                raise ValueError("invalid persisted campaign {}".format(name))
        result_path = data["result_path"]
        if result_path is not None and not isinstance(result_path, str):
            raise ValueError("invalid persisted campaign result_path")
        evidence_failure = data["evidence_failure"]
        if evidence_failure is not None and not isinstance(
            evidence_failure, str
        ):
            raise ValueError("invalid persisted campaign evidence_failure")
        return cls(
            track=data["track"],
            method=data["method"],
            seed=data["seed"],
            case_id=data["case_id"],
            status=data["status"],
            reason=data["reason"],
            result_path=Path(result_path) if result_path is not None else None,
            evidence_failure=evidence_failure,
        )


class CampaignRunner:
    """Own a fixed manifest registry and an append-only result table."""

    def __init__(
        self,
        base_manifest: CaseManifest,
        case_runner_factory: Callable[[CaseManifest], Any],
        state_root: Path,
        variant_resolver: Optional[
            Callable[[CaseManifest, str, str], Mapping[str, Any]]
        ] = None,
    ) -> None:
        self._base_manifest = base_manifest
        self._case_runner_factory = case_runner_factory
        self._state_root = Path(state_root)
        self._variant_resolver = variant_resolver
        self._registered: List[CaseManifest] = []
        self._registered_keys: Set[Tuple[str, str, int]] = set()
        self._rows: List[CampaignRow] = []
        self._has_run = False
        self._pending_termination: Optional[int] = None

    @property
    def registry_path(self) -> Path:
        return self._state_root / "campaign_registry.json"

    @property
    def results_path(self) -> Path:
        return self._state_root / "campaign_results.jsonl"

    @property
    def lock_path(self) -> Path:
        return self._state_root / "campaign.lock"

    @property
    def manifests(self) -> Tuple[CaseManifest, ...]:
        return tuple(self._registered)

    @property
    def rows(self) -> Tuple[CampaignRow, ...]:
        return tuple(self._rows)

    def register_matrix(
        self,
        tracks: Sequence[str],
        methods: Sequence[str],
        seeds: Sequence[int],
    ) -> Tuple[CaseManifest, ...]:
        if self._has_run:
            raise RuntimeError("cannot replace registrations after campaign execution")
        additions = []
        pending_keys = set()
        for track in tracks:
            for method in methods:
                for seed in seeds:
                    key = (track, method, seed)
                    if key in self._registered_keys or key in pending_keys:
                        raise ValueError("campaign row is already registered: {}".format(key))
                    if (
                        (track != self._base_manifest.track
                         or method != self._base_manifest.method)
                        and self._variant_resolver is None
                    ):
                        raise ValueError(
                            "campaign variant requires a resolved configuration"
                        )
                    overrides = (
                        self._variant_resolver(self._base_manifest, track, method)
                        if self._variant_resolver is not None
                        else {}
                    )
                    if not isinstance(overrides, Mapping):
                        raise TypeError("campaign variant resolver must return a mapping")
                    raw = self._base_manifest.to_dict()
                    raw.update(dict(overrides))
                    resolved_processes = raw.get("processes")
                    if not isinstance(resolved_processes, list):
                        raise ValueError("campaign resolved configuration needs processes")
                    base_processes = self._base_manifest.to_dict()["processes"]
                    base_controller_argv = [
                        process["argv"]
                        for process in base_processes
                        if process["role"] == "controller"
                    ]
                    resolved_controller_argv = [
                        process.get("argv")
                        for process in resolved_processes
                        if process.get("role") == "controller"
                    ]
                    if track != self._base_manifest.track:
                        resolved_assets = _canonical_track_asset_tuple(raw)
                        base_fields = tuple(
                            name in self._base_manifest.extra
                            for name in TRACK_ASSET_FIELDS
                        )
                        if any(base_fields) and not all(base_fields):
                            raise ValueError(
                                "campaign track needs a resolved full map asset tuple"
                            )
                        if all(base_fields):
                            base_assets = _canonical_track_asset_tuple(
                                self._base_manifest.extra
                            )
                            if not all(
                                resolved != base
                                for resolved, base in zip(
                                    resolved_assets, base_assets
                                )
                            ):
                                raise ValueError(
                                    "campaign track needs a distinct canonical full "
                                    "asset tuple"
                                )
                    if (
                        method != self._base_manifest.method
                        and resolved_controller_argv == base_controller_argv
                    ):
                        raise ValueError(
                            "campaign method needs a resolved configuration"
                        )
                    seeded_processes = []
                    for process in resolved_processes:
                        process_copy = dict(process)
                        environment = dict(process_copy.get("environment", {}))
                        environment["VDA_RHP_CASE_SEED"] = str(seed)
                        process_copy["environment"] = environment
                        seeded_processes.append(process_copy)
                    raw.update(
                        {
                            "case_id": "{}_{}_seed_{:03d}".format(
                                track, method, seed
                            ),
                            "track": track,
                            "method": method,
                            "seed": seed,
                            "processes": seeded_processes,
                        }
                    )
                    additions.append(CaseManifest.from_dict(raw))
                    pending_keys.add(key)
        self._registered.extend(additions)
        self._registered_keys.update(pending_keys)
        return tuple(additions)

    def run_all(self) -> Tuple[CampaignRow, ...]:
        if self._has_run:
            raise RuntimeError("refusing to replace registered campaign result rows")
        if not self._registered:
            raise RuntimeError("campaign has no registered rows")
        descriptor = self._acquire_campaign_lock()
        try:
            return self._run_all_locked()
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def _run_all_locked(self) -> Tuple[CampaignRow, ...]:
        self._persist_or_validate_registry()
        self._load_persisted_rows()
        self._raise_pending_termination()
        if any(row.status == "cleanup_failure" for row in self._rows):
            raise RuntimeError(
                "persisted cleanup_failure is a campaign contamination barrier"
            )
        completed_keys = {
            (row.track, row.method, row.seed) for row in self._rows
        }
        for manifest in self._registered:
            self._raise_pending_termination()
            key = (manifest.track, manifest.method, manifest.seed)
            if key in completed_keys:
                continue
            runner = None
            try:
                runner = self._case_runner_factory(manifest)
                result = runner.run()
            except RequiredProcessExited as error:
                row = CampaignRow(
                    track=manifest.track,
                    method=manifest.method,
                    seed=manifest.seed,
                    case_id=manifest.case_id,
                    status="dnf",
                    reason=str(error),
                    result_path=self._failure_result_path(runner, error),
                    evidence_failure=getattr(error, "evidence_failure", None),
                )
            except CleanupIncomplete as error:
                row = CampaignRow(
                    track=manifest.track,
                    method=manifest.method,
                    seed=manifest.seed,
                    case_id=manifest.case_id,
                    status="cleanup_failure",
                    reason=str(error),
                    result_path=self._failure_result_path(runner, error),
                )
                self._append_row(row)
                self._rows.append(row)
                self._has_run = True
                raise
            except RunnerTermination as error:
                row = CampaignRow(
                    track=manifest.track,
                    method=manifest.method,
                    seed=manifest.seed,
                    case_id=manifest.case_id,
                    status="interrupted",
                    reason=str(error),
                    result_path=self._failure_result_path(runner, error),
                )
                self._append_row(row)
                self._rows.append(row)
                self._has_run = True
                raise
            except Exception as error:
                from .offline_evaluator import EvidenceFinalizationError

                evidence_failure = isinstance(error, EvidenceFinalizationError)
                row = CampaignRow(
                    track=manifest.track,
                    method=manifest.method,
                    seed=manifest.seed,
                    case_id=manifest.case_id,
                    status="dnf" if evidence_failure else "launch_failure",
                    reason=(
                        "evidence_failure: {}".format(error)
                        if evidence_failure
                        else "{}: {}".format(type(error).__name__, error)
                    ),
                    result_path=self._failure_result_path(runner, error),
                    evidence_failure=(str(error) if evidence_failure else None),
                )
            else:
                if not isinstance(result, CaseResult):
                    error = TypeError("case runner must return CaseResult")
                    row = CampaignRow(
                        track=manifest.track,
                        method=manifest.method,
                        seed=manifest.seed,
                        case_id=manifest.case_id,
                        status="launch_failure",
                        reason="TypeError: {}".format(error),
                        result_path=self._failure_result_path(runner, error),
                    )
                else:
                    row = CampaignRow(
                        track=manifest.track,
                        method=manifest.method,
                        seed=manifest.seed,
                        case_id=manifest.case_id,
                        status=result.status,
                        reason=result.reason,
                        result_path=result.result_path,
                        evidence_failure=result.evidence_failure,
                    )
            self._append_row(row)
            self._rows.append(row)
            completed_keys.add(key)
            self._raise_pending_termination()
        self._has_run = True
        return self.rows

    def request_termination(self, signum: int) -> None:
        """Coalesce host termination until the current row is durable."""
        if self._pending_termination is None:
            self._pending_termination = int(signum)

    def _raise_pending_termination(self) -> None:
        if self._pending_termination is None:
            return
        signum = self._pending_termination
        self._pending_termination = None
        self._has_run = True
        raise RunnerTermination(signum)

    def _acquire_campaign_lock(self) -> int:
        self._state_root.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT
        flags |= getattr(os, "O_CLOEXEC", 0)
        descriptor = os.open(str(self.lock_path), flags, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise RuntimeError("campaign is already running") from error
            raise
        return descriptor

    @staticmethod
    def _failure_result_path(runner: Any, error: Exception) -> Optional[Path]:
        for candidate in (
            getattr(error, "result_path", None),
            getattr(runner, "case_directory", None),
        ):
            if candidate is not None:
                return Path(candidate)
        return None

    @staticmethod
    def _canonical_bytes(value: Any) -> bytes:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")

    def _registry_payload(self) -> Dict[str, Any]:
        body = {
            "version": 1,
            "manifests": [manifest.to_dict() for manifest in self._registered],
        }
        body["registry_sha256"] = hashlib.sha256(
            self._canonical_bytes(body)
        ).hexdigest()
        return body

    def _persist_or_validate_registry(self) -> None:
        expected = self._registry_payload()
        self._state_root.mkdir(parents=True, exist_ok=True)
        if self.registry_path.exists():
            try:
                existing = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError("campaign registry is unreadable: {}".format(error))
            digest = existing.get("registry_sha256")
            body = {key: value for key, value in existing.items() if key != "registry_sha256"}
            computed = hashlib.sha256(self._canonical_bytes(body)).hexdigest()
            if digest != computed:
                raise RuntimeError("campaign registry hash mismatch")
            if existing != expected:
                raise RuntimeError("campaign registry differs from registered matrix")
            return
        with self.registry_path.open("x", encoding="utf-8") as stream:
            json.dump(expected, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(str(self._state_root), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _load_persisted_rows(self) -> None:
        if not self.results_path.exists():
            return
        registered = {
            (manifest.track, manifest.method, manifest.seed): manifest
            for manifest in self._registered
        }
        loaded = {}
        try:
            raw_results = self.results_path.read_bytes()
        except OSError as error:
            raise RuntimeError("campaign result table is unreadable: {}".format(error))
        if not raw_results or not raw_results.endswith(b"\n"):
            raise RuntimeError("campaign result row is invalid: incomplete frame")
        try:
            lines = raw_results.decode("utf-8").splitlines()
        except UnicodeDecodeError as error:
            raise RuntimeError("campaign result row is invalid: {}".format(error))
        for line in lines:
            if not line:
                raise RuntimeError("campaign result row is invalid: empty frame")
            try:
                row = CampaignRow.from_dict(json.loads(line))
            except (ValueError, json.JSONDecodeError) as error:
                raise RuntimeError("campaign result row is invalid: {}".format(error))
            key = (row.track, row.method, row.seed)
            if key not in registered or key in loaded:
                raise RuntimeError("campaign result row is not in the immutable registry")
            if row.case_id != registered[key].case_id:
                raise RuntimeError("campaign result row case_id disagrees with registry")
            loaded[key] = row
        self._rows = [
            loaded[key]
            for key in (
                (manifest.track, manifest.method, manifest.seed)
                for manifest in self._registered
            )
            if key in loaded
        ]

    def _append_row(self, row: CampaignRow) -> None:
        payload = self._canonical_bytes(row.to_dict()) + b"\n"
        created = not self.results_path.exists()
        descriptor = os.open(
            str(self.results_path),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            offset = 0
            while offset < len(payload):
                written = os.write(descriptor, payload[offset:])
                if written <= 0:
                    raise OSError("campaign result append made no progress")
                offset += written
            os.fsync(descriptor)
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
        if created:
            directory = os.open(str(self._state_root), os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    def delete_row(self, track: str, method: str, seed: int) -> None:
        del track, method, seed
        raise RuntimeError("campaign rows are append-only and cannot be deleted")


def run_campaign_with_signal_handlers(
    campaign: CampaignRunner, signal_api: Any = signal
) -> Tuple[CampaignRow, ...]:
    """Defer campaign host signals through each durable result-row commit."""
    watched = (signal_api.SIGTERM, signal_api.SIGHUP, signal_api.SIGINT)
    previous = {}

    def terminate(signum: int, frame: Any) -> None:
        del frame
        campaign.request_termination(signum)

    for signum in watched:
        previous[signum] = signal_api.signal(signum, terminate)
    try:
        rows = campaign.run_all()
    except BaseException:
        for signum, handler in previous.items():
            signal_api.signal(signum, handler)
        raise
    for signum, handler in previous.items():
        signal_api.signal(signum, handler)
    campaign._raise_pending_termination()
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--tracks", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument(
        "--variants",
        help="YAML mapping of track:method keys to fully resolved manifest overrides",
    )
    arguments = parser.parse_args(argv)
    with Path(arguments.manifest).open("r", encoding="utf-8") as stream:
        base_manifest = CaseManifest.from_dict(yaml.safe_load(stream))

    repository_start = Path(
        os.environ.get("VDA_RHP_WORKSPACE_ROOT", str(Path.cwd()))
    )
    repository_root = discover_repository_root(repository_start)
    results_root = Path(arguments.results_root)

    variant_resolver = None
    if arguments.variants:
        with Path(arguments.variants).open("r", encoding="utf-8") as stream:
            loaded_variants = yaml.safe_load(stream)
        if not isinstance(loaded_variants, Mapping):
            raise ValueError("campaign variants must be a mapping")
        variant_entries = loaded_variants.get("variants", loaded_variants)
        if not isinstance(variant_entries, Mapping):
            raise ValueError("campaign variants entries must be a mapping")

        def variant_resolver(
            manifest: CaseManifest, track: str, method: str
        ) -> Mapping[str, Any]:
            del manifest
            key = "{}:{}".format(track, method)
            value = variant_entries.get(key)
            if not isinstance(value, Mapping):
                raise ValueError("missing resolved campaign variant {}".format(key))
            return value

    class SignalHandledRunner:
        def __init__(self, runner: Any) -> None:
            self._runner = runner

        @property
        def case_directory(self) -> Optional[Path]:
            return self._runner.case_directory

        def run(self) -> CaseResult:
            return run_with_signal_handlers(self._runner)

    def factory(manifest: CaseManifest) -> SignalHandledRunner:
        runner = build_production_runner(
            manifest=manifest,
            results_root=results_root,
            repository_root=repository_root,
        )
        return SignalHandledRunner(runner)

    state_root = results_root / ".campaigns" / base_manifest.run_id
    campaign = CampaignRunner(
        base_manifest, factory, state_root, variant_resolver
    )
    campaign.register_matrix(arguments.tracks, arguments.methods, arguments.seeds)
    rows = run_campaign_with_signal_handlers(campaign)
    return 0 if all(row.status == "completed" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
