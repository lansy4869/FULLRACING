#!/usr/bin/env python3
"""Run the frozen Battle/v9 matrix sequentially and summarize the evidence."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import yaml


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "config/full_sim_matrix.yaml"
RUN_CASE = ROOT / "tools/run_case.sh"
VERIFY_OVERLAY = ROOT / "tools/verify_overlay.sh"
STATUS_FIELDS = (
    "index",
    "cell_id",
    "track",
    "variant",
    "duration_s",
    "started_utc",
    "finished_utc",
    "runner_exit_code",
    "evidence_status",
    "detail",
)


class CampaignError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def strict_json(path: Path) -> Dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError("non-finite JSON constant: {}".format(value))

    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("JSON root must be an object")
    return value


def load_matrix(profile: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    value = yaml.safe_load(MATRIX_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CampaignError("matrix must be a YAML mapping")
    if (
        value.get("schema") != "fullracing.battle_v9_matrix"
        or value.get("schema_version") != 1
        or value.get("execution_mode") != "sequential_only"
    ):
        raise CampaignError("matrix identity or execution mode is invalid")
    profiles = value.get("profiles")
    if not isinstance(profiles, dict) or profile not in profiles:
        raise CampaignError("unknown simulation profile: {}".format(profile))
    selected = profiles[profile]
    if not isinstance(selected, dict):
        raise CampaignError("profile must be a mapping")
    cells = selected.get("cells")
    duration = selected.get("duration_s")
    if not isinstance(cells, list) or not cells:
        raise CampaignError("profile must contain cells")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise CampaignError("profile duration is invalid")
    observed = set()
    for cell in cells:
        if not isinstance(cell, dict) or set(cell) != {"track", "variant"}:
            raise CampaignError("matrix cell has an invalid field set")
        key = (cell["track"], cell["variant"])
        if key in observed or key[0] not in {"mco", "aut", "gbr"} or key[1] not in {"battle", "v9"}:
            raise CampaignError("matrix contains an invalid or duplicate cell")
        observed.add(key)
    if profile == "full" and observed != {
        (track, variant)
        for track in ("mco", "aut", "gbr")
        for variant in ("battle", "v9")
    }:
        raise CampaignError("full profile must cover the complete 3 x 2 matrix")
    expected_gbr_collision = {
        "runner_exit_code": 1,
        "outcome": {"status": "collision", "reason": "collision_observed"},
        "lap_count": 0,
        "first_lap_time_s": None,
        "collision_count": 1,
        "reset_count": 0,
        "command_finite_violations": 0,
    }
    acceptance = value.get("acceptance")
    if (
        not isinstance(acceptance, dict)
        or acceptance.get("gbr_battle_collision_baseline")
        != expected_gbr_collision
    ):
        raise CampaignError("GBR Battle collision evidence contract is invalid")
    return value, selected


def initialize_root(requested: Path, resume: bool) -> Path:
    root = requested.expanduser()
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve()
    if root.is_symlink():
        raise CampaignError("campaign root must not be a symlink")
    frozen = root / "matrix.lock.yaml"
    digest_path = root / "matrix.lock.sha256"
    matrix_bytes = MATRIX_PATH.read_bytes()
    digest = sha256_bytes(matrix_bytes)
    if resume:
        if not root.is_dir():
            raise CampaignError("--resume requires an existing campaign root")
        if frozen.read_bytes() != matrix_bytes:
            raise CampaignError("current matrix differs from resumed campaign")
        expected = "{}  matrix.lock.yaml\n".format(digest)
        if digest_path.read_text(encoding="ascii") != expected:
            raise CampaignError("campaign matrix checksum is invalid")
    else:
        if root.exists():
            raise CampaignError("refusing to overwrite campaign root: {}".format(root))
        root.mkdir(parents=True)
        frozen.write_bytes(matrix_bytes)
        digest_path.write_text(
            "{}  matrix.lock.yaml\n".format(digest), encoding="ascii"
        )
        shutil.copy2(ROOT / "config/dependencies.lock.yaml", root)
        shutil.copy2(ROOT / "config/track_assets.sha256", root)
    return root


def bind_profile(root: Path, profile: str, selected: Mapping[str, Any], resume: bool) -> None:
    payload = yaml.safe_dump(
        {
            "profile": profile,
            "duration_s": float(selected["duration_s"]),
            "performance_claim": bool(selected["performance_claim"]),
            "cells": list(selected["cells"]),
        },
        sort_keys=False,
    )
    path = root / "profile.lock.yaml"
    if resume:
        if not path.is_file() or path.read_text(encoding="utf-8") != payload:
            raise CampaignError("resume profile/order/duration differs from campaign lock")
    else:
        path.write_text(payload, encoding="utf-8")


def append_status(root: Path, record: Mapping[str, Any]) -> None:
    if set(record) != set(STATUS_FIELDS):
        raise ValueError("invalid campaign status record")
    with (root / "campaign_status.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(record), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    csv_path = root / "campaign_status.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STATUS_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({name: record[name] for name in STATUS_FIELDS})
        stream.flush()
        os.fsync(stream.fileno())


def validate_metrics(
    cell_root: Path,
    *,
    expected_track: str,
    expected_variant: str,
    expected_duration_s: float,
) -> Tuple[Path, Dict[str, Any]]:
    paths = sorted(cell_root.rglob("metrics.json"))
    if len(paths) != 1:
        raise CampaignError(
            "{} must contain exactly one metrics.json, found {}".format(
                cell_root.name, len(paths)
            )
        )
    metrics = strict_json(paths[0])
    try:
        proof = metrics["evidence"]["cleanup_proof"]
        expected_pgids = proof["expected_pgids"]
        absent_pgids = proof["absent_pgids"]
    except (KeyError, TypeError) as error:
        raise CampaignError("cleanup proof is missing: {}".format(error))
    valid = (
        isinstance(proof, dict)
        and proof.get("cleanup_complete") is True
        and proof.get("cleanup_evidence_failures") == []
        and proof.get("recorder_sigint_sent") is True
        and isinstance(expected_pgids, list)
        and isinstance(absent_pgids, list)
        and all(isinstance(value, int) for value in expected_pgids + absent_pgids)
        and sorted(expected_pgids) == sorted(absent_pgids)
    )
    if not valid:
        raise CampaignError("cleanup proof is incomplete or contradictory")
    manifest_path = cell_root / "generated_case_manifest.yaml"
    identity_path = cell_root / "case_source_identity.yaml"
    for path in (manifest_path, identity_path):
        if path.is_symlink() or not path.is_file():
            raise CampaignError("cell is missing {}".format(path.name))
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    identity = yaml.safe_load(identity_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(identity, dict):
        raise CampaignError("cell manifest/identity must be mappings")
    expected_method = {
        "battle": "battle_fast2_download_baseline",
        "v9": "mapless_rh_local_time_gain_v9",
    }[expected_variant]
    expected_contract = (
        manifest.get("track") == expected_track
        and manifest.get("variant_id") == expected_variant
        and manifest.get("method") == expected_method
        and manifest.get("seed") == 12345
        and manifest.get("scan_seed") == 12345
        and manifest.get("start_index") == 1
        and manifest.get("duration_s") == expected_duration_s
        and identity.get("schema") == "spaceracing.multitrack_case_source_identity"
        and identity.get("variant_id") == expected_variant
        and identity.get("method") == expected_method
        and identity.get("track") == expected_track
        and identity.get("duration_s") == expected_duration_s
    )
    if not expected_contract:
        raise CampaignError("cell manifest/identity disagrees with expected matrix cell")
    inputs = identity.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise CampaignError("case source identity has no input bindings")
    for binding in inputs:
        if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
            raise CampaignError("case source identity binding is malformed")
        bound = Path(str(binding["path"]))
        if bound.is_symlink() or not bound.is_file():
            raise CampaignError("identity-bound file is unavailable: {}".format(bound))
        if hashlib.sha256(bound.read_bytes()).hexdigest() != binding["sha256"]:
            raise CampaignError("identity-bound file changed: {}".format(bound))
    nested_manifest = Path(
        str(metrics["evidence"]["case_input_bindings"]["manifest.yaml"]["path"])
    )
    if nested_manifest.is_symlink() or not nested_manifest.is_file():
        raise CampaignError("nested immutable manifest is unavailable")
    expected_nested_sha = metrics["evidence"]["case_input_bindings"]["manifest.yaml"][
        "sha256"
    ]
    if hashlib.sha256(nested_manifest.read_bytes()).hexdigest() != expected_nested_sha:
        raise CampaignError("nested immutable manifest hash mismatch")
    if yaml.safe_load(nested_manifest.read_text(encoding="utf-8")) != manifest:
        raise CampaignError("root and nested manifests are not byte-data equivalent")
    return paths[0], metrics


def run_streamed(command: Sequence[str], log_path: Path, label: str) -> int:
    with log_path.open("x", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print("[{}] {}".format(label, line), end="", flush=True)
        return int(process.wait())


def run_apex_audit(cell_root: Path, metrics: Mapping[str, Any]) -> str:
    bag = Path(str(metrics["evidence"]["bag"]["path"]))
    output = cell_root / "v9_apex_preview_audit.json"
    log = cell_root / "v9_apex_preview_audit.log"
    ros_setup = os.environ.get("FULLRACING_ROS_SETUP", "/opt/ros/foxy/setup.bash")
    overlay = ROOT / "runtime_generated/simulation/install/local_setup.bash"
    f110_root = os.environ.get(
        "FULLRACING_F110_ROOT", str(ROOT / ".deps/f1tenth_gym")
    )
    shell = (
        "set -e; "
        "export PATH=/opt/ros/foxy/bin:/usr/local/sbin:/usr/local/bin:"
        "/usr/sbin:/usr/bin:/sbin:/bin; "
        "unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH; "
        "unset LD_LIBRARY_PATH PKG_CONFIG_PATH; "
        "set +u; source \"$1\"; source \"$2\"; set -u; "
        "export PYTHONPATH=\"$3/gym:${PYTHONPATH:-}\"; "
        "python3 \"$4\" \"$5\" --output \"$6\""
    )
    command = [
        "bash",
        "-c",
        shell,
        "fullracing-apex-audit",
        ros_setup,
        str(overlay),
        str(f110_root),
        str(ROOT / "tools/audit_v9_apex_preview_bag.py"),
        str(bag),
        str(output),
    ]
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if not output.is_file():
        return "ERROR"
    try:
        report = strict_json(output)
    except (OSError, ValueError):
        return "ERROR"
    observed_bag = Path(str(report.get("bag_path", ""))).resolve()
    status = str(report.get("status", "")).upper()
    if observed_bag != bag.resolve() or status not in {"PASS", "FAIL", "INCONCLUSIVE"}:
        return "ERROR"
    expected_exit = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[status]
    return status if int(result.returncode) == expected_exit else "ERROR"


def finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def valid_gbr_battle_collision(
    row: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> bool:
    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        return False
    evidence = metrics.get("evidence")
    outcome = evidence.get("outcome") if isinstance(evidence, Mapping) else None
    runner_exit_code = row.get("runner_exit_code")
    integer_fields = (
        runner_exit_code,
        metrics.get("lap_count"),
        metrics.get("collision_count"),
        metrics.get("reset_count"),
        metrics.get("command_finite_violations"),
    )
    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in integer_fields
    ):
        return False
    observed = {
        "runner_exit_code": runner_exit_code,
        "outcome": outcome,
        "lap_count": metrics.get("lap_count"),
        "first_lap_time_s": metrics.get("first_lap_time_s"),
        "collision_count": metrics.get("collision_count"),
        "reset_count": metrics.get("reset_count"),
        "command_finite_violations": metrics.get(
            "command_finite_violations"
        ),
    }
    return observed == acceptance.get("gbr_battle_collision_baseline")


def valid_primary_outcome(
    track: str,
    variant: str,
    row: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> bool:
    """Separate a valid measured race result from an infrastructure failure."""
    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        return False
    evidence = metrics.get("evidence")
    outcome = evidence.get("outcome") if isinstance(evidence, Mapping) else None
    if outcome == {"status": "completed", "reason": "duration_reached"}:
        return True
    return (
        track == "gbr"
        and variant == "battle"
        and valid_gbr_battle_collision(row, acceptance)
    )


def summarize(
    root: Path,
    profile: str,
    selected: Mapping[str, Any],
    rows: Iterable[Mapping[str, Any]],
    apex_audit: str,
    acceptance: Mapping[str, Any],
) -> Dict[str, Any]:
    indexed = {(str(row["track"]), str(row["variant"])): row for row in rows}
    cell_summaries = []
    infrastructure = True
    clearance_threshold = 0.43
    absolute_clearance = True
    for key, row in indexed.items():
        metrics = row["metrics"]
        outcome = metrics.get("evidence", {}).get("outcome", {})
        summary = {
            "track": key[0],
            "variant": key[1],
            "runner_exit_code": int(row["runner_exit_code"]),
            "primary_outcome": outcome,
            "lap_count": metrics.get("lap_count"),
            "first_lap_time_s": metrics.get("first_lap_time_s"),
            "collision_count": metrics.get("collision_count"),
            "reset_count": metrics.get("reset_count"),
            "command_finite_violations": metrics.get("command_finite_violations"),
            "minimum_clearance_m": metrics.get("minimum_clearance_m"),
            "metrics_path": str(row["metrics_path"]),
        }
        cell_summaries.append(summary)
        clearance = summary["minimum_clearance_m"]
        if not finite_number(clearance) or float(clearance) < clearance_threshold:
            absolute_clearance = False
        if row["runner_exit_code"] not in (0, 1):
            infrastructure = False
        if not valid_primary_outcome(key[0], key[1], row, acceptance):
            infrastructure = False

    candidate_safe = True
    performance_checks = []
    for (track, variant), row in indexed.items():
        if variant != "v9":
            continue
        metrics = row["metrics"]
        safe = (
            metrics.get("evidence", {}).get("outcome")
            == {"status": "completed", "reason": "duration_reached"}
            and
            metrics.get("collision_count") == 0
            and metrics.get("reset_count") == 0
            and metrics.get("command_finite_violations") == 0
        )
        candidate_safe = candidate_safe and safe
        performance_checks.append(
            {"name": "{}_v9_safety".format(track), "passed": safe}
        )

    performance_claim = bool(selected.get("performance_claim"))
    if not performance_claim:
        performance = "NOT_EVALUATED"
    else:
        for track in ("mco", "aut"):
            if (track, "battle") not in indexed:
                continue
            battle = indexed[(track, "battle")]["metrics"]
            v9 = indexed[(track, "v9")]["metrics"]
            passed = (
                battle.get("evidence", {}).get("outcome")
                == {"status": "completed", "reason": "duration_reached"}
                and v9.get("evidence", {}).get("outcome")
                == {"status": "completed", "reason": "duration_reached"}
                and
                battle.get("lap_count", 0) >= 1
                and v9.get("lap_count", 0) >= 1
                and finite_number(battle.get("first_lap_time_s"))
                and finite_number(v9.get("first_lap_time_s"))
                and float(v9["first_lap_time_s"]) < float(battle["first_lap_time_s"])
                and battle.get("collision_count") == 0
                and battle.get("reset_count") == 0
            )
            performance_checks.append(
                {
                    "name": "{}_v9_faster_than_battle".format(track),
                    "passed": passed,
                }
            )
        if ("gbr", "v9") in indexed:
            battle_row = indexed.get(("gbr", "battle"), {})
            battle = battle_row.get("metrics", {})
            v9 = indexed[("gbr", "v9")]["metrics"]
            v9_lap = (
                v9.get("evidence", {}).get("outcome")
                == {"status": "completed", "reason": "duration_reached"}
                and
                v9.get("lap_count", 0) >= 1
                and finite_number(v9.get("first_lap_time_s"))
            )
            battle_completed_lap = (
                battle.get("evidence", {}).get("outcome")
                == {"status": "completed", "reason": "duration_reached"}
                and
                battle.get("lap_count", 0) >= 1
                and finite_number(battle.get("first_lap_time_s"))
                and battle.get("collision_count") == 0
                and battle.get("reset_count") == 0
                and battle.get("command_finite_violations") == 0
            )
            dominance = v9_lap and (
                valid_gbr_battle_collision(battle_row, acceptance)
                or (
                    battle_completed_lap
                    and float(v9["first_lap_time_s"])
                    < float(battle["first_lap_time_s"])
                )
            )
            performance_checks.append(
                {"name": "gbr_v9_completion_or_speed_dominance", "passed": dominance}
            )
        if ("mco", "v9") in indexed:
            performance_checks.append(
                {"name": "mco_v9_apex_semantic_audit", "passed": apex_audit == "PASS"}
            )
        performance = (
            "PASS"
            if candidate_safe
            and performance_checks
            and all(bool(check["passed"]) for check in performance_checks)
            else "FAIL"
        )

    report = {
        "schema": "fullracing.simulation_summary",
        "schema_version": 1,
        "generated_utc": utc_now(),
        "profile": profile,
        "campaign_root": str(root),
        "infrastructure_integrity": "PASS" if infrastructure else "FAIL",
        "performance_reproduction": performance,
        "absolute_clearance_acceptance": "PASS" if absolute_clearance else "FAIL",
        "absolute_clearance_threshold_m": clearance_threshold,
        "mco_v9_apex_semantic_audit": apex_audit,
        "performance_checks": performance_checks,
        "cells": cell_summaries,
        "interpretation": (
            "Relative Battle-v9 performance and the historical absolute clearance "
            "gate are independent decisions. A performance PASS does not waive a "
            "clearance FAIL and is not real-vehicle safety approval."
        ),
    }
    (root / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# FULLRACING simulation summary",
        "",
        "- Profile: `{}`".format(profile),
        "- Infrastructure integrity: **{}**".format(report["infrastructure_integrity"]),
        "- Performance reproduction: **{}**".format(report["performance_reproduction"]),
        "- Absolute clearance acceptance (>= {:.2f} m): **{}**".format(
            clearance_threshold, report["absolute_clearance_acceptance"]
        ),
        "- MCO v9 APEX semantic audit: **{}**".format(apex_audit),
        "",
        "| Track | Variant | Lap count | First lap (s) | Collisions | Resets | Min clearance (m) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cell in cell_summaries:
        lines.append(
            "| {track} | {variant} | {lap_count} | {first_lap_time_s} | "
            "{collision_count} | {reset_count} | {minimum_clearance_m} |".format(**cell)
        )
    lines.extend(
        (
            "",
            "> Relative performance PASS does not waive an absolute-clearance FAIL "
            "and is not authorization to drive a real vehicle.",
            "",
        )
    )
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke", "mco", "full"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    matrix, selected = load_matrix(args.profile)
    subprocess.run(("bash", str(VERIFY_OVERLAY)), cwd=str(ROOT), check=True)
    root = initialize_root(args.results, args.resume)
    bind_profile(root, args.profile, selected, args.resume)
    environment = os.environ.copy()
    environment.setdefault("FULLRACING_F110_ROOT", str(ROOT / ".deps/f1tenth_gym"))
    environment.setdefault(
        "FULLRACING_MAP_ROOT", str(ROOT / ".deps/simple_f1tenth_drl/maps")
    )
    subprocess.run(
        (sys.executable, str(ROOT / "tools/check_environment.py")),
        cwd=str(ROOT),
        env=environment,
        check=True,
    )
    if not (ROOT / "runtime_generated/simulation/install/local_setup.bash").is_file():
        raise CampaignError("simulation overlay is not built; run ./fullracing build")

    duration = float(selected["duration_s"])
    rows = []
    apex_audit = "NOT_RUN"
    for index, cell in enumerate(selected["cells"], start=1):
        track = str(cell["track"])
        variant = str(cell["variant"])
        cell_id = "cell_{:02d}_{}_{}".format(index, track, variant)
        cell_root = root / cell_id
        if args.resume and cell_root.is_dir():
            metrics_path, metrics = validate_metrics(
                cell_root,
                expected_track=track,
                expected_variant=variant,
                expected_duration_s=duration,
            )
            runner_exit = int(
                next(
                    (
                        record["runner_exit_code"]
                        for record in reversed(
                            [
                                json.loads(line)
                                for line in (root / "campaign_status.jsonl").read_text().splitlines()
                                if line.strip()
                            ]
                        )
                        if record["cell_id"] == cell_id
                    ),
                    1,
                )
            )
        else:
            started = utc_now()
            log_temp = root / ("." + cell_id + ".runner.log")
            print(
                "=== {} / {}: {} {} ({} s) ===".format(
                    index, len(selected["cells"]), track.upper(), variant, duration
                ),
                flush=True,
            )
            runner_exit = run_streamed(
                (
                    "bash",
                    str(RUN_CASE),
                    track,
                    variant,
                    str(duration),
                    str(cell_root),
                ),
                log_temp,
                cell_id,
            )
            if cell_root.is_dir():
                log_temp.replace(cell_root / "runner.log")
            if runner_exit not in (0, 1):
                append_status(
                    root,
                    {
                        "index": index,
                        "cell_id": cell_id,
                        "track": track,
                        "variant": variant,
                        "duration_s": duration,
                        "started_utc": started,
                        "finished_utc": utc_now(),
                        "runner_exit_code": runner_exit,
                        "evidence_status": "INFRASTRUCTURE_FAILURE",
                        "detail": "runner exit code > 1",
                    },
                )
                raise CampaignError("{} infrastructure failed".format(cell_id))
            try:
                metrics_path, metrics = validate_metrics(
                    cell_root,
                    expected_track=track,
                    expected_variant=variant,
                    expected_duration_s=duration,
                )
            except (
                CampaignError,
                KeyError,
                TypeError,
                ValueError,
                OSError,
            ) as error:
                append_status(
                    root,
                    {
                        "index": index,
                        "cell_id": cell_id,
                        "track": track,
                        "variant": variant,
                        "duration_s": duration,
                        "started_utc": started,
                        "finished_utc": utc_now(),
                        "runner_exit_code": runner_exit,
                        "evidence_status": "INFRASTRUCTURE_FAILURE",
                        "detail": "invalid or incomplete evidence: {}".format(
                            error
                        ),
                    },
                )
                raise CampaignError(
                    "{} infrastructure failed after runner exit {}: {}".format(
                        cell_id, runner_exit, error
                    )
                ) from error
            append_status(
                root,
                {
                    "index": index,
                    "cell_id": cell_id,
                    "track": track,
                    "variant": variant,
                    "duration_s": duration,
                    "started_utc": started,
                    "finished_utc": utc_now(),
                    "runner_exit_code": runner_exit,
                    "evidence_status": "COLLECTED",
                    "detail": (
                        "runner gate pass" if runner_exit == 0 else
                        "evidence collected; one or more case gates failed"
                    ),
                },
            )
        rows.append(
            {
                "track": track,
                "variant": variant,
                "runner_exit_code": runner_exit,
                "metrics_path": metrics_path,
                "metrics": metrics,
            }
        )
        if track == "mco" and variant == "v9" and duration >= 120.0:
            if not (cell_root / "v9_apex_preview_audit.json").exists():
                apex_audit = run_apex_audit(cell_root, metrics)
            else:
                apex_audit = str(
                    strict_json(cell_root / "v9_apex_preview_audit.json").get(
                        "status", "ERROR"
                    )
                ).upper()
            print("[{}] APEX semantic audit: {}".format(cell_id, apex_audit))

    report = summarize(
        root,
        args.profile,
        selected,
        rows,
        apex_audit,
        matrix["acceptance"],
    )
    print("\nSimulation evidence: {}".format(root))
    print("Infrastructure integrity: {}".format(report["infrastructure_integrity"]))
    print("Performance reproduction: {}".format(report["performance_reproduction"]))
    print(
        "Absolute clearance acceptance (>= 0.43 m): {}".format(
            report["absolute_clearance_acceptance"]
        )
    )
    if report["infrastructure_integrity"] != "PASS":
        return 2
    if report["performance_reproduction"] == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CampaignError, subprocess.CalledProcessError, OSError, ValueError) as error:
        print("FULLRACING campaign failed: {}".format(error), file=sys.stderr)
        raise SystemExit(2)
