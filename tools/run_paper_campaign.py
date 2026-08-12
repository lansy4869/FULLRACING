#!/usr/bin/env python3
"""Run the frozen paper-baseline smoke or anchor campaign sequentially."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, List, Mapping, Sequence, Tuple

import yaml


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "config/paper_baseline_campaign.yaml"
PROFILES = ("smoke", "anchor")
VALIDITY = ("VALID", "INVALID")
RACE_OUTCOMES = (
    "clean_completion",
    "timeout_no_lap",
    "collision_dnf",
    "invalid_control",
    "infrastructure_failure",
)


class CampaignError(RuntimeError):
    """A fail-closed paper campaign contract violation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_json(path: Path) -> Any:
    return strict_json_text(path.read_text(encoding="utf-8"))


def strict_json_text(value: str) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError("non-finite JSON constant: {}".format(value))

    return json.loads(value, parse_constant=reject_constant)


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    if path.exists() or path.is_symlink() or temporary.exists():
        raise CampaignError("refusing to overwrite campaign artifact: {}".format(path))
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_matrix() -> Mapping[str, Any]:
    value = yaml.safe_load(MATRIX.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise CampaignError("paper matrix must be a mapping")
    if (
        value.get("schema") != "fullracing.paper_baseline_campaign"
        or value.get("schema_version") != 1
        or value.get("execution_mode") != "sequential_only"
    ):
        raise CampaignError("paper matrix identity is invalid")
    return value


def git_output(*arguments: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(ROOT)) + arguments,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def verify_preflight() -> Tuple[str, str]:
    commit = git_output("rev-parse", "HEAD")
    if git_output("status", "--porcelain=v1", "--untracked-files=all"):
        raise CampaignError("formal paper campaign requires a clean worktree")
    subprocess.run(("bash", str(ROOT / "tools/verify_overlay.sh")), check=True)
    subprocess.run(
        (sys.executable, str(ROOT / "tools/check_environment.py")), check=True
    )
    overlay = ROOT / "runtime_generated/simulation"
    if not overlay.is_symlink():
        raise CampaignError("active simulation overlay must be a symlink")
    return commit, overlay.resolve().name


def import_projection():
    import importlib.util

    path = ROOT / "tools/paper_case_projection.py"
    spec = importlib.util.spec_from_file_location("paper_case_projection", path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise CampaignError("paper projection loader is unavailable")
    spec.loader.exec_module(module)
    return module


def expected_cells(matrix: Mapping[str, Any], profile_name: str) -> List[Mapping[str, Any]]:
    profiles = matrix.get("profiles")
    if not isinstance(profiles, Mapping) or profile_name not in profiles:
        raise CampaignError("paper profile is missing")
    profile = profiles[profile_name]
    cells = profile.get("cells")
    if not isinstance(cells, list) or not cells:
        raise CampaignError("paper profile must freeze an explicit cell order")
    observed = []
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise CampaignError("paper cell must be a mapping")
        key = (cell.get("track"), cell.get("method"), cell.get("seed"))
        if key in observed:
            raise CampaignError("paper profile contains a duplicate cell")
        observed.append(key)
    expected = {
        (track, method, seed)
        for track in profile.get("tracks", [])
        for method in profile.get("methods", [])
        for seed in profile.get("seeds", [])
    }
    if set(observed) != expected:
        raise CampaignError("paper cell order does not cover the profile grid")
    return cells


def _write_manifest(path: Path, case: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(dict(case), stream, sort_keys=False, allow_unicode=True)
        stream.flush()
        os.fsync(stream.fileno())


def create_plan(
    campaign_root: Path,
    matrix: Mapping[str, Any],
    profile_name: str,
    commit: str,
    overlay_key: str,
) -> Mapping[str, Any]:
    profile = matrix["profiles"][profile_name]
    methods = matrix["methods"]
    duration = float(profile["duration_s"])
    projection = import_projection()
    map_root = Path(
        os.environ.get(
            "FULLRACING_MAP_ROOT", ROOT / ".deps/simple_f1tenth_drl/maps"
        )
    )
    planned = campaign_root / "planned_manifests"
    planned.mkdir(parents=True, exist_ok=False)
    plan_cells = []
    registry_lines = []
    for sequence, requested in enumerate(
        expected_cells(matrix, profile_name), start=1
    ):
        track = str(requested["track"])
        method_id = str(requested["method"])
        scan_seed = int(requested["seed"])
        method_registry = methods[method_id]
        stem = "{:03d}_{}_{}_seed{}".format(
            sequence, track, method_id, scan_seed
        )
        manifest_relative = Path("planned_manifests") / (stem + ".yaml")
        result_relative = Path("cells") / stem
        case = projection.derive_case(
            ROOT, map_root, track, method_id, scan_seed, duration
        )
        manifest_path = campaign_root / manifest_relative
        _write_manifest(manifest_path, case)
        manifest_hash = sha256_file(manifest_path)
        registry_lines.append("{}  {}".format(manifest_hash, manifest_relative))
        plan_cells.append(
            {
                "sequence": sequence,
                "track": track,
                "method_id": method_id,
                "method": method_registry["method"],
                "group": method_registry["group"],
                "scan_seed": scan_seed,
                "duration_s": duration,
                "result_root": str(result_relative),
                "generated_manifest": str(manifest_relative),
                "generated_manifest_sha256": manifest_hash,
            }
        )
    registry_path = campaign_root / "manifest_registry.sha256"
    with registry_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(registry_lines) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    shutil.copyfile(str(MATRIX), str(campaign_root / "matrix.lock.yaml"))
    plan = {
        "schema": "fullracing.paper_campaign_plan",
        "schema_version": 1,
        "profile": profile_name,
        "performance_claim": profile["performance_claim"],
        "duration_s": duration,
        "matrix_sha256": sha256_file(MATRIX),
        "git_commit": commit,
        "overlay_key": overlay_key,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_cell_count": len(plan_cells),
        "manifest_registry_sha256": sha256_file(registry_path),
        "cells": plan_cells,
    }
    atomic_json(campaign_root / "campaign_plan.json", plan)
    return plan


def load_plan(campaign_root: Path) -> Mapping[str, Any]:
    plan = strict_json(campaign_root / "campaign_plan.json")
    if (
        not isinstance(plan, Mapping)
        or plan.get("schema") != "fullracing.paper_campaign_plan"
        or plan.get("schema_version") != 1
    ):
        raise CampaignError("campaign plan identity is invalid")
    return plan


def validate_frozen_plan(
    campaign_root: Path,
    plan: Mapping[str, Any],
    matrix: Mapping[str, Any],
    profile_name: str,
) -> None:
    profile = matrix["profiles"][profile_name]
    requested_cells = expected_cells(matrix, profile_name)
    plan_cells = plan.get("cells")
    if not isinstance(plan_cells, list) or len(plan_cells) != len(requested_cells):
        raise CampaignError("campaign plan cell count differs from the matrix")
    if (
        plan.get("profile") != profile_name
        or plan.get("duration_s") != float(profile["duration_s"])
        or plan.get("performance_claim") != profile["performance_claim"]
        or plan.get("expected_cell_count") != len(requested_cells)
        or plan.get("matrix_sha256") != sha256_file(MATRIX)
    ):
        raise CampaignError("campaign plan header differs from the matrix")
    matrix_lock = campaign_root / "matrix.lock.yaml"
    registry_path = campaign_root / "manifest_registry.sha256"
    if (
        matrix_lock.is_symlink()
        or not matrix_lock.is_file()
        or matrix_lock.read_bytes() != MATRIX.read_bytes()
        or registry_path.is_symlink()
        or not registry_path.is_file()
        or sha256_file(registry_path) != plan.get("manifest_registry_sha256")
    ):
        raise CampaignError("campaign matrix or registry lock is invalid")
    projection = import_projection()
    map_root = Path(
        os.environ.get(
            "FULLRACING_MAP_ROOT", ROOT / ".deps/simple_f1tenth_drl/maps"
        )
    )
    expected_registry = []
    for sequence, (requested, cell) in enumerate(
        zip(requested_cells, plan_cells), start=1
    ):
        method_id = str(requested["method"])
        registry = matrix["methods"][method_id]
        stem = "{:03d}_{}_{}_seed{}".format(
            sequence, requested["track"], method_id, requested["seed"]
        )
        expected = {
            "sequence": sequence,
            "track": requested["track"],
            "method_id": method_id,
            "method": registry["method"],
            "group": registry["group"],
            "scan_seed": requested["seed"],
            "duration_s": float(profile["duration_s"]),
            "result_root": str(Path("cells") / stem),
            "generated_manifest": str(
                Path("planned_manifests") / (stem + ".yaml")
            ),
        }
        for name, value in expected.items():
            if cell.get(name) != value:
                raise CampaignError(
                    "campaign plan cell differs from matrix field {}".format(name)
                )
        manifest_path = relative_path(
            campaign_root, cell.get("generated_manifest"), "planned manifest"
        )
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise CampaignError("planned manifest is missing")
        manifest_hash = sha256_file(manifest_path)
        if cell.get("generated_manifest_sha256") != manifest_hash:
            raise CampaignError("planned manifest hash changed")
        projected = projection.derive_case(
            ROOT,
            map_root,
            requested["track"],
            method_id,
            requested["seed"],
            float(profile["duration_s"]),
        )
        locked = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if locked != projected:
            raise CampaignError("planned manifest differs from fresh projection")
        expected_registry.append(
            "{}  {}".format(manifest_hash, cell["generated_manifest"])
        )
    observed_registry = registry_path.read_text(encoding="utf-8")
    if observed_registry != "\n".join(expected_registry) + "\n":
        raise CampaignError("manifest registry contents are invalid")


def load_statuses(path: Path) -> List[Mapping[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise CampaignError("blank campaign status line {}".format(number))
        value = strict_json_text(line)
        if not isinstance(value, Mapping):
            raise CampaignError("campaign status line must be a mapping")
        rows.append(value)
    return rows


def _finite_number(metrics: Mapping[str, Any], name: str, integer: bool = False):
    value = metrics.get(name)
    if integer:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CampaignError("invalid integer metric: {}".format(name))
        return value
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CampaignError("invalid numeric metric: {}".format(name))
    value = float(value)
    if not math.isfinite(value):
        raise CampaignError("non-finite metric: {}".format(name))
    return value


def classify_metrics(metrics: Mapping[str, Any], runner_exit_code: int) -> Tuple[str, str]:
    if runner_exit_code not in (0, 1):
        return "INVALID", "infrastructure_failure"
    evidence = metrics.get("evidence")
    if not isinstance(evidence, Mapping):
        return "INVALID", "infrastructure_failure"
    cleanup = evidence.get("cleanup_proof")
    if not isinstance(cleanup, Mapping):
        return "INVALID", "infrastructure_failure"
    if cleanup.get("cleanup_complete") is not True:
        return "INVALID", "infrastructure_failure"
    if cleanup.get("cleanup_evidence_failures") != []:
        return "INVALID", "infrastructure_failure"
    expected = cleanup.get("expected_pgids")
    absent = cleanup.get("absent_pgids")
    if (
        cleanup.get("recorder_sigint_sent") is not True
        or not isinstance(expected, list)
        or not isinstance(absent, list)
        or not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in expected + absent
        )
        or sorted(expected) != sorted(absent)
    ):
        return "INVALID", "infrastructure_failure"
    try:
        laps = _finite_number(metrics, "lap_count", integer=True)
        collisions = _finite_number(metrics, "collision_count", integer=True)
        resets = _finite_number(metrics, "reset_count", integer=True)
        nonfinite = _finite_number(metrics, "command_finite_violations", integer=True)
        first_lap = _finite_number(metrics, "first_lap_time_s")
    except CampaignError:
        return "INVALID", "infrastructure_failure"
    outcome = evidence.get("outcome")
    if not isinstance(outcome, Mapping):
        return "INVALID", "infrastructure_failure"
    status = outcome.get("status")
    reason = outcome.get("reason")
    if (laps > 0) != (first_lap is not None):
        return "INVALID", "infrastructure_failure"
    if status == "collision" and reason == "collision_observed":
        if runner_exit_code != 1 or collisions < 1:
            return "INVALID", "infrastructure_failure"
        if resets > 0 or nonfinite > 0:
            return "VALID", "invalid_control"
        return "VALID", "collision_dnf"
    if status == "completed" and reason == "duration_reached":
        if collisions != 0:
            return "INVALID", "infrastructure_failure"
        if resets > 0 or nonfinite > 0:
            return "VALID", "invalid_control"
        return "VALID", "clean_completion" if laps > 0 else "timeout_no_lap"
    # CaseRunner uses the generic dnf outcome for required-process and
    # evidence-finalization failures.  Without an independently authenticated
    # controller-failure subtype, treating it as an algorithm result would
    # silently turn infrastructure faults into negative racing evidence.
    return "INVALID", "infrastructure_failure"


def locate_metrics(result_root: Path) -> Path:
    matches = list(result_root.rglob("metrics.json"))
    if len(matches) != 1:
        raise CampaignError("cell must contain exactly one metrics.json")
    if matches[0].is_symlink() or not matches[0].is_file():
        raise CampaignError("cell metrics must be a non-symlink file")
    return matches[0]


def evidence_failure_reason(result_root: Path) -> str:
    """Recover the runner's durable first finalization error, if present."""

    matches = list(result_root.rglob("events.jsonl"))
    if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
        return "cell evidence is incomplete"
    try:
        events = load_statuses(matches[0])
    except (CampaignError, OSError, ValueError):
        return "cell evidence is incomplete"
    failures = [
        event
        for event in events
        if event.get("event") == "evidence_finalization_failed"
    ]
    if len(failures) != 1:
        return "cell evidence is incomplete"
    reason = failures[0].get("reason")
    if not isinstance(reason, str) or not reason:
        return "cell evidence finalization failed"
    return "evidence finalization failed: {}".format(reason)


def relative_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise CampaignError("{} must be a relative path".format(label))
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise CampaignError("{} escapes the campaign root".format(label))
    path = root / relative
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise CampaignError("{} escapes the campaign root".format(label)) from error
    return path


def validate_identity_inputs(
    identity: Mapping[str, Any], final_manifest: Path, manifest_hash: str
) -> None:
    inputs = identity.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise CampaignError("cell source identity inputs are missing")
    observed = set()
    manifest_matches = 0
    for item in inputs:
        if not isinstance(item, Mapping):
            raise CampaignError("cell source identity input is invalid")
        path_text = item.get("path")
        expected_hash = item.get("sha256")
        if not isinstance(path_text, str) or not isinstance(expected_hash, str):
            raise CampaignError("cell source identity input fields are invalid")
        path = Path(path_text)
        if not path.is_absolute() or path in observed:
            raise CampaignError("cell source identity input path is invalid")
        observed.add(path)
        if path.is_symlink() or not path.is_file():
            raise CampaignError("cell source identity input is unavailable")
        if sha256_file(path) != expected_hash:
            raise CampaignError("cell source identity input hash changed")
        if path.resolve() == final_manifest.resolve():
            if expected_hash != manifest_hash:
                raise CampaignError("source identity binds the wrong manifest hash")
            manifest_matches += 1
    if manifest_matches != 1:
        raise CampaignError("source identity must bind the generated manifest once")


def validate_metrics_manifest_binding(
    metrics: Mapping[str, Any], metrics_path: Path, final_manifest: Path
) -> None:
    try:
        binding = metrics["evidence"]["case_input_bindings"]["manifest.yaml"]
    except (KeyError, TypeError) as error:
        raise CampaignError("metrics manifest binding is missing") from error
    if not isinstance(binding, Mapping):
        raise CampaignError("metrics manifest binding is invalid")
    nested_manifest = metrics_path.parent / "manifest.yaml"
    if nested_manifest.is_symlink() or not nested_manifest.is_file():
        raise CampaignError("nested manifest is unavailable")
    if nested_manifest.read_bytes() != final_manifest.read_bytes():
        raise CampaignError("nested and generated manifests differ")
    if (
        binding.get("path") != str(nested_manifest.resolve())
        or binding.get("scope") != "complete_file"
        or binding.get("sha256") != sha256_file(final_manifest)
        or binding.get("size_bytes") != nested_manifest.stat().st_size
    ):
        raise CampaignError("metrics bind a different manifest")


def validate_cell(
    campaign_root: Path, plan_cell: Mapping[str, Any], runner_exit_code: int
) -> Mapping[str, Any]:
    result_root = relative_path(
        campaign_root, plan_cell.get("result_root"), "cell result_root"
    )
    if result_root.is_symlink() or not result_root.is_dir():
        raise CampaignError("cell result root is missing or is a symlink")
    final_manifest = result_root / "generated_case_manifest.yaml"
    identity_path = result_root / "case_source_identity.yaml"
    planned_manifest = relative_path(
        campaign_root,
        plan_cell.get("generated_manifest"),
        "planned generated_manifest",
    )
    if not final_manifest.is_file() or final_manifest.is_symlink():
        raise CampaignError("cell generated manifest is missing")
    if final_manifest.read_bytes() != planned_manifest.read_bytes():
        raise CampaignError("executed manifest differs from frozen plan")
    if sha256_file(final_manifest) != plan_cell["generated_manifest_sha256"]:
        raise CampaignError("executed manifest hash differs from frozen plan")
    if not identity_path.is_file() or identity_path.is_symlink():
        raise CampaignError("cell source identity is missing")
    manifest = yaml.safe_load(final_manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise CampaignError("cell generated manifest is invalid")
    if (
        manifest.get("track") != plan_cell["track"]
        or manifest.get("variant_id") != plan_cell["method_id"]
        or manifest.get("method") != plan_cell["method"]
        or manifest.get("paper_group") != plan_cell["group"]
        or manifest.get("seed") != plan_cell["scan_seed"]
        or manifest.get("scan_seed") != plan_cell["scan_seed"]
        or not math.isclose(
            float(manifest.get("duration_s", -1.0)),
            float(plan_cell["duration_s"]),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
    ):
        raise CampaignError("cell manifest does not match the plan")
    identity = yaml.safe_load(identity_path.read_text(encoding="utf-8"))
    if not isinstance(identity, Mapping):
        raise CampaignError("cell source identity is invalid")
    if (
        identity.get("schema") != "spaceracing.multitrack_case_source_identity"
        or identity.get("schema_version") != 1
        or identity.get("variant_id") != plan_cell["method_id"]
        or identity.get("method") != plan_cell["method"]
        or identity.get("track") != plan_cell["track"]
        or identity.get("run_id") != manifest.get("run_id")
        or identity.get("ros_domain_id") != manifest.get("ros_domain_id")
        or identity.get("vehicle_ros_domain_id")
        != manifest.get("vehicle_ros_domain_id")
        or identity.get("canonical_mco_template")
        != manifest.get("canonical_mco_template")
        or identity.get("canonical_mco_template_sha256")
        != manifest.get("canonical_mco_template_sha256")
        or not math.isclose(
            float(identity.get("duration_s", -1.0)),
            float(manifest.get("duration_s", -2.0)),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
    ):
        raise CampaignError("cell source identity does not match the plan")
    manifest_hash = sha256_file(final_manifest)
    validate_identity_inputs(identity, final_manifest, manifest_hash)
    metrics_path = locate_metrics(result_root)
    metrics = strict_json(metrics_path)
    if not isinstance(metrics, Mapping):
        raise CampaignError("cell metrics must be a mapping")
    evidence = metrics.get("evidence")
    if not isinstance(evidence, Mapping) or evidence.get("method") != plan_cell["method"]:
        if metrics == {}:
            raise CampaignError(evidence_failure_reason(result_root))
        raise CampaignError("cell metrics method does not match the plan")
    validate_metrics_manifest_binding(metrics, metrics_path, final_manifest)
    validity, race_outcome = classify_metrics(metrics, runner_exit_code)
    return {
        "metrics_path": str(metrics_path.relative_to(campaign_root)),
        "identity_path": str(identity_path.relative_to(campaign_root)),
        "manifest_sha256": manifest_hash,
        "evidence_validity": validity,
        "race_outcome": race_outcome,
    }


def verify_resume(
    campaign_root: Path,
    plan: Mapping[str, Any],
    profile: str,
    commit: str,
    overlay_key: str,
) -> List[Mapping[str, Any]]:
    matrix = load_matrix()
    validate_frozen_plan(campaign_root, plan, matrix, profile)
    if (
        plan.get("git_commit") != commit
        or plan.get("overlay_key") != overlay_key
    ):
        raise CampaignError("resume inputs differ from the frozen campaign")
    statuses = load_statuses(campaign_root / "campaign_status.jsonl")
    if len(statuses) > len(plan["cells"]):
        raise CampaignError("campaign has more statuses than planned cells")
    for index, row in enumerate(statuses):
        cell = plan["cells"][index]
        for field in (
            "sequence",
            "track",
            "method_id",
            "method",
            "group",
            "scan_seed",
            "duration_s",
            "result_root",
            "generated_manifest",
            "generated_manifest_sha256",
        ):
            if row.get(field) != cell.get(field):
                raise CampaignError(
                    "campaign status differs from plan field {}".format(field)
                )
        runner_exit = row.get("runner_exit_code")
        if isinstance(runner_exit, bool) or not isinstance(runner_exit, int):
            raise CampaignError("campaign status runner exit is invalid")
        validated = validate_cell(campaign_root, cell, runner_exit)
        for field in (
            "evidence_validity",
            "race_outcome",
            "metrics_path",
            "identity_path",
            "manifest_sha256",
        ):
            if row.get(field) != validated.get(field):
                raise CampaignError(
                    "campaign status differs from evidence field {}".format(field)
                )
        if validated["evidence_validity"] != "VALID":
            raise CampaignError("cannot resume after invalid evidence")
    if len(statuses) < len(plan["cells"]):
        pending_root = relative_path(
            campaign_root,
            plan["cells"][len(statuses)]["result_root"],
            "pending result root",
        )
        if pending_root.exists() or pending_root.is_symlink():
            raise CampaignError("incomplete next cell exists; use a new campaign root")
    return statuses


def run_campaign(profile: str, campaign_root: Path, resume: bool) -> int:
    requested_root = campaign_root.expanduser()
    if requested_root.is_symlink():
        raise CampaignError("campaign root must not be a symlink")
    campaign_root = requested_root.resolve()
    if not resume and (campaign_root.exists() or campaign_root.is_symlink()):
        raise CampaignError("refusing to overwrite campaign root")
    if resume and not campaign_root.is_dir():
        raise CampaignError("resume campaign root does not exist")
    commit, overlay_key = verify_preflight()
    matrix = load_matrix()
    if not resume:
        campaign_root.mkdir(parents=True, exist_ok=False)
    lock_path = campaign_root / ".campaign.lock"
    global_lock_path = ROOT / "runtime_generated/paper_campaign.lock"
    global_lock_path.parent.mkdir(parents=True, exist_ok=True)
    with global_lock_path.open("a+") as global_lock, lock_path.open("a+") as lock_stream:
        try:
            fcntl.flock(global_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CampaignError("paper campaign is already running") from error
        if resume:
            plan = load_plan(campaign_root)
            statuses = verify_resume(
                campaign_root, plan, profile, commit, overlay_key
            )
        else:
            plan = create_plan(
                campaign_root, matrix, profile, commit, overlay_key
            )
            validate_frozen_plan(campaign_root, plan, matrix, profile)
            statuses = []
        status_path = campaign_root / "campaign_status.jsonl"
        for cell in plan["cells"][len(statuses):]:
            result_root = relative_path(
                campaign_root, cell["result_root"], "cell result root"
            )
            result_root.parent.mkdir(parents=True, exist_ok=True)
            log_path = campaign_root / (
                ".cell_{:03d}.runner.log".format(cell["sequence"])
            )
            command = (
                str(ROOT / "fullracing"),
                "paper-case",
                cell["track"],
                cell["method_id"],
                str(cell["scan_seed"]),
                str(plan["duration_s"]),
                str(result_root),
            )
            started = datetime.now(timezone.utc).isoformat()
            pending_signals = []

            def defer_signal(signum, _frame):
                pending_signals.append(signum)

            previous_handlers = {
                signum: signal.getsignal(signum)
                for signum in (signal.SIGINT, signal.SIGTERM)
            }
            with log_path.open("x", encoding="utf-8", newline="\n") as log:
                process = subprocess.Popen(
                    command,
                    cwd=str(ROOT),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                for signum in previous_handlers:
                    signal.signal(signum, defer_signal)
                try:
                    while process.poll() is None:
                        try:
                            process.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    for signum, handler in previous_handlers.items():
                        signal.signal(signum, handler)
                log.flush()
                os.fsync(log.fileno())
            try:
                validation = validate_cell(campaign_root, cell, process.returncode)
            except (CampaignError, OSError, ValueError, KeyError, TypeError) as error:
                validation = {
                    "evidence_validity": "INVALID",
                    "race_outcome": "infrastructure_failure",
                    "failure_reason": str(error),
                }
            row = dict(cell)
            row.update(validation)
            row.update(
                {
                    "runner_exit_code": process.returncode,
                    "started_at_utc": started,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "runner_log": str(log_path.relative_to(campaign_root)),
                }
            )
            append_jsonl(status_path, row)
            print(
                "[{}/{}] {} {}: {} / {}".format(
                    cell["sequence"],
                    len(plan["cells"]),
                    cell["track"],
                    cell["method_id"],
                    row["evidence_validity"],
                    row["race_outcome"],
                ),
                flush=True,
            )
            if row["evidence_validity"] != "VALID":
                return 2
            if pending_signals:
                return 128 + pending_signals[0]
    return 0


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        return run_campaign(arguments.profile, arguments.results, arguments.resume)
    except (CampaignError, OSError, subprocess.CalledProcessError) as error:
        print("paper campaign failed: {}".format(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
