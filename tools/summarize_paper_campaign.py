#!/usr/bin/env python3
"""Validate and summarize one frozen FULLRACING paper campaign."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, Iterable, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ("summary.json", "summary.csv", "summary.md")


class SummaryError(RuntimeError):
    """A paper summary evidence or matrix violation."""


def load_campaign_module():
    path = ROOT / "tools/run_paper_campaign.py"
    spec = importlib.util.spec_from_file_location("paper_campaign_runtime", path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise SummaryError("campaign runtime loader is unavailable")
    spec.loader.exec_module(module)
    return module


def _finite_metric(metrics: Mapping[str, Any], name: str):
    value = metrics.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SummaryError("metric is not numeric: {}".format(name))
    rendered = float(value)
    if not math.isfinite(rendered):
        raise SummaryError("metric is not finite: {}".format(name))
    return rendered


def _integer_metric(metrics: Mapping[str, Any], name: str) -> int:
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SummaryError("metric is not a non-negative integer: {}".format(name))
    return value


def _required_finite_metric(metrics: Mapping[str, Any], name: str) -> float:
    value = _finite_metric(metrics, name)
    if value is None:
        raise SummaryError("required metric is unavailable: {}".format(name))
    return value


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError as error:
        raise SummaryError("evidence path escapes the campaign root") from error


def validate_rows(campaign_root: Path) -> tuple[Mapping[str, Any], List[Dict[str, Any]]]:
    runtime = load_campaign_module()
    plan = runtime.load_plan(campaign_root)
    profile = plan.get("profile")
    if profile not in runtime.PROFILES:
        raise SummaryError("campaign plan profile is invalid")
    runtime.validate_frozen_plan(
        campaign_root, plan, runtime.load_matrix(), profile
    )
    cells = plan.get("cells")
    if not isinstance(cells, list) or len(cells) != plan.get("expected_cell_count"):
        raise SummaryError("campaign plan cell count is invalid")
    statuses = runtime.load_statuses(campaign_root / "campaign_status.jsonl")
    if len(statuses) != len(cells):
        raise SummaryError(
            "campaign is incomplete: expected {}, found {} statuses".format(
                len(cells), len(statuses)
            )
        )
    rows = []
    observed = set()
    for expected, status in zip(cells, statuses):
        key = (
            expected.get("track"),
            expected.get("method_id"),
            expected.get("scan_seed"),
        )
        if key in observed:
            raise SummaryError("campaign contains a duplicate planned cell")
        observed.add(key)
        for name in (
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
            if status.get(name) != expected.get(name):
                raise SummaryError("status does not match plan field {}".format(name))
        if status.get("evidence_validity") != "VALID":
            raise SummaryError("campaign contains invalid infrastructure evidence")
        runner_exit = status.get("runner_exit_code")
        if isinstance(runner_exit, bool) or not isinstance(runner_exit, int):
            raise SummaryError("runner exit code is invalid")
        try:
            validated = runtime.validate_cell(campaign_root, expected, runner_exit)
        except Exception as error:
            raise SummaryError("cell evidence revalidation failed: {}".format(error))
        if (
            validated["evidence_validity"] != "VALID"
            or validated["race_outcome"] != status.get("race_outcome")
            or validated["metrics_path"] != status.get("metrics_path")
            or validated["identity_path"] != status.get("identity_path")
            or validated["manifest_sha256"] != status.get("manifest_sha256")
        ):
            raise SummaryError("status classification differs from raw evidence")
        metrics_path = campaign_root / validated["metrics_path"]
        metrics = runtime.strict_json(metrics_path)
        first_lap = _finite_metric(metrics, "first_lap_time_s")
        race_outcome = validated["race_outcome"]
        reported_first_lap = (
            first_lap if race_outcome == "clean_completion" else None
        )
        row = {
            "sequence": expected["sequence"],
            "track": expected["track"],
            "method_id": expected["method_id"],
            "method": expected["method"],
            "group": expected["group"],
            "scan_seed": expected["scan_seed"],
            "evidence_validity": "VALID",
            "race_outcome": race_outcome,
            "runner_exit_code": runner_exit,
            "lap_count": _integer_metric(metrics, "lap_count"),
            "first_lap_time_s": reported_first_lap,
            "collision_count": _integer_metric(metrics, "collision_count"),
            "reset_count": _integer_metric(metrics, "reset_count"),
            "command_finite_violations": _integer_metric(
                metrics, "command_finite_violations"
            ),
            "minimum_clearance_m": _required_finite_metric(
                metrics, "minimum_clearance_m"
            ),
            "maximum_command_speed_mps": _required_finite_metric(
                metrics, "maximum_command_speed_mps"
            ),
            "speed_p50_mps": _finite_metric(metrics, "speed_p50_mps"),
            "speed_p90_mps": _finite_metric(metrics, "speed_p90_mps"),
            "speed_p99_mps": _finite_metric(metrics, "speed_p99_mps"),
            "progress_final": _required_finite_metric(metrics, "progress_final"),
            "progress_delta": _required_finite_metric(metrics, "progress_delta"),
            "planner_latency_p95_s": _finite_metric(
                metrics, "planner_latency_p95_s"
            ),
            "planner_latency_p99_s": _finite_metric(
                metrics, "planner_latency_p99_s"
            ),
            "deadline_miss_rate": _finite_metric(metrics, "deadline_miss_rate"),
            "emergency_brake_rate": _finite_metric(
                metrics, "emergency_brake_rate"
            ),
            "fallback_rate": _finite_metric(metrics, "fallback_rate"),
            "real_time_factor": _required_finite_metric(
                metrics, "real_time_factor"
            ),
            "sample_count": _integer_metric(metrics, "sample_count"),
            "metrics_path": validated["metrics_path"],
            "identity_path": validated["identity_path"],
            "manifest_sha256": validated["manifest_sha256"],
        }
        rows.append(row)
    return plan, rows


def aggregate_methods(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[tuple, List[Mapping[str, Any]]] = {}
    for row in rows:
        buckets.setdefault((row["group"], row["method_id"]), []).append(row)
    aggregates = []
    for (group, method_id), values in sorted(buckets.items()):
        lap_times = [
            row["first_lap_time_s"]
            for row in values
            if row["race_outcome"] == "clean_completion"
        ]
        aggregates.append(
            {
                "group": group,
                "method_id": method_id,
                "runs": len(values),
                "clean_completions": sum(
                    row["race_outcome"] == "clean_completion" for row in values
                ),
                "collision_dnfs": sum(
                    row["race_outcome"] == "collision_dnf" for row in values
                ),
                "timeout_no_lap": sum(
                    row["race_outcome"] == "timeout_no_lap" for row in values
                ),
                "invalid_control": sum(
                    row["race_outcome"] == "invalid_control" for row in values
                ),
                "conditional_first_lap_mean_s": (
                    statistics.fmean(lap_times) if lap_times else None
                ),
                "conditional_first_lap_median_s": (
                    statistics.median(lap_times) if lap_times else None
                ),
                "conditional_lap_denominator": len(lap_times),
                "minimum_clearance_m": min(
                    row["minimum_clearance_m"] for row in values
                ),
            }
        )
    return aggregates


def primary_contrast(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    index = {
        (row["track"], row["scan_seed"], row["method_id"]): row
        for row in rows
    }
    contrasts = []
    track_order = {track: index for index, track in enumerate(("mco", "aut", "gbr"))}
    blocks = sorted(
        {(row["track"], row["scan_seed"]) for row in rows},
        key=lambda value: (track_order[value[0]], value[1]),
    )
    for track, scan_seed in blocks:
        battle = index.get((track, scan_seed, "battle"))
        v9 = index.get((track, scan_seed, "v9"))
        if battle is None or v9 is None:
            continue
        both_complete = (
            battle["race_outcome"] == "clean_completion"
            and v9["race_outcome"] == "clean_completion"
        )
        delta = None
        relative = None
        if both_complete:
            delta = battle["first_lap_time_s"] - v9["first_lap_time_s"]
            relative = 100.0 * delta / battle["first_lap_time_s"]
        contrasts.append(
            {
                "track": track,
                "scan_seed": scan_seed,
                "battle_outcome": battle["race_outcome"],
                "v9_outcome": v9["race_outcome"],
                "paired_clean_completion": both_complete,
                "battle_first_lap_time_s": battle["first_lap_time_s"],
                "v9_first_lap_time_s": v9["first_lap_time_s"],
                "v9_time_reduction_s": delta,
                "v9_time_reduction_percent": relative,
                "v9_completion_dominance": (
                    v9["race_outcome"] == "clean_completion"
                    and battle["race_outcome"] != "clean_completion"
                ),
            }
        )
    return contrasts


def build_summary(plan: Mapping[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups = sorted(set(row["group"] for row in rows))
    if "mapless_primary" not in groups:
        raise SummaryError("mapless primary group is missing")
    for row in rows:
        expected_group = (
            "map_aware_upper_bound"
            if row["method_id"] == "global_pp"
            else "mapless_primary"
        )
        if row["group"] != expected_group:
            raise SummaryError("paper method leaked into the wrong comparison group")
    return {
        "schema": "fullracing.paper_campaign_summary",
        "schema_version": 1,
        "profile": plan["profile"],
        "performance_claim": plan["performance_claim"],
        "git_commit": plan["git_commit"],
        "matrix_sha256": plan["matrix_sha256"],
        "evidence_integrity": "PASS",
        "comparison_regime": "native_as_configured",
        "row_count": len(rows),
        "groups": groups,
        "rows": rows,
        "method_aggregates": aggregate_methods(rows),
        "primary_v9_vs_battle": primary_contrast(rows),
        "interpretation_limits": [
            "anchor seed 12345 is descriptive reproduction, not inferential evidence",
            "native method speed ceilings differ",
            "global_pp is a map-aware upper bound excluded from mapless ranking",
            "lap-time summaries are conditional on clean completion",
            "DNF outcomes retain null lap time",
        ],
    }


def csv_text(rows: List[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline="")
    fields = list(rows[0])
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def markdown_text(summary: Mapping[str, Any]) -> str:
    lines = [
        "# FULLRACING paper baseline summary",
        "",
        "Evidence integrity: **{}**  ".format(summary["evidence_integrity"]),
        "Profile: `{}` (`{}`)  ".format(
            summary["profile"], summary["performance_claim"]
        ),
        "Comparison regime: `native_as_configured`.",
        "",
        "| Group | Track | Method | Outcome | Laps | First lap (s) | Collision/reset/nonfinite | Min clearance (m) | Max speed (m/s) |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in summary["rows"]:
        lap = row["first_lap_time_s"]
        lines.append(
            "| {group} | {track} | {method_id} | {race_outcome} | {lap_count} | {lap} | {collision_count}/{reset_count}/{command_finite_violations} | {clearance} | {speed} |".format(
                group=row["group"],
                track=row["track"].upper(),
                method_id=row["method_id"],
                race_outcome=row["race_outcome"],
                lap_count=row["lap_count"],
                lap="—" if lap is None else "{:.3f}".format(lap),
                collision_count=row["collision_count"],
                reset_count=row["reset_count"],
                command_finite_violations=row["command_finite_violations"],
                clearance="{:.4f}".format(row["minimum_clearance_m"]),
                speed="{:.3f}".format(row["maximum_command_speed_mps"]),
            )
        )
    lines.extend(
        [
            "",
            "## Primary descriptive contrast: v9 vs Battle",
            "",
            "| Track | Battle outcome | v9 outcome | Battle lap (s) | v9 lap (s) | v9 reduction |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for contrast in summary["primary_v9_vs_battle"]:
        battle_lap = contrast["battle_first_lap_time_s"]
        v9_lap = contrast["v9_first_lap_time_s"]
        reduction = contrast["v9_time_reduction_percent"]
        lines.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                contrast["track"].upper(),
                contrast["battle_outcome"],
                contrast["v9_outcome"],
                "—" if battle_lap is None else "{:.3f}".format(battle_lap),
                "—" if v9_lap is None else "{:.3f}".format(v9_lap),
                (
                    "completion dominance"
                    if contrast["v9_completion_dominance"]
                    else "—" if reduction is None else "{:.2f}%".format(reduction)
                ),
            )
        )
    lines.extend(
        [
            "",
            "This anchor uses one deterministic simulator seed. It is descriptive only; no p-values or confidence intervals are claimed. Global Pure Pursuit uses privileged map/pose information and is not part of the mapless ranking.",
            "",
        ]
    )
    return "\n".join(lines)


def write_exclusive(path: Path, text: str) -> None:
    if path.exists() or path.is_symlink():
        raise SummaryError("refusing to overwrite summary artifact: {}".format(path))
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def summarize(
    campaign_root: Path, output_dir: Path = None
) -> Mapping[str, Any]:
    requested_root = campaign_root.expanduser()
    if requested_root.is_symlink():
        raise SummaryError("campaign root must be a non-symlink directory")
    campaign_root = requested_root.resolve()
    if not campaign_root.is_dir():
        raise SummaryError("campaign root must be a non-symlink directory")
    create_output = False
    if output_dir is None:
        output_dir = campaign_root
    else:
        requested_output = output_dir.expanduser()
        if requested_output.is_symlink():
            raise SummaryError("summary output directory must not be a symlink")
        output_dir = requested_output.resolve()
        if output_dir.exists():
            if not output_dir.is_dir():
                raise SummaryError("summary output must be a directory")
        else:
            create_output = True
    if not create_output:
        for output in OUTPUTS:
            if (output_dir / output).exists() or (output_dir / output).is_symlink():
                raise SummaryError("summary output already exists: {}".format(output))
    plan, rows = validate_rows(campaign_root)
    summary = build_summary(plan, rows)
    rendered = {
        "summary.json": json.dumps(
            summary, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        "summary.csv": csv_text(rows),
        "summary.md": markdown_text(summary),
    }
    if create_output:
        output_dir.mkdir(parents=True, exist_ok=False)
    for name, text in rendered.items():
        write_exclusive(output_dir / name, text)
    return summary


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args(argv)
    try:
        summary = summarize(arguments.campaign_root, arguments.output_dir)
    except (SummaryError, OSError, ValueError, KeyError, TypeError) as error:
        print("paper summary failed: {}".format(error), file=sys.stderr)
        return 2
    print(
        "paper summary: {} validated cells, evidence {}".format(
            summary["row_count"], summary["evidence_integrity"]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
