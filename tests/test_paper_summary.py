"""Fail-closed paper summary and DNF semantics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_summary():
    path = ROOT / "tools/summarize_paper_campaign.py"
    spec = importlib.util.spec_from_file_location("summarize_paper_campaign", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def row(method_id, track, outcome, lap=None, group="mapless_primary"):
    return {
        "sequence": 1,
        "track": track,
        "method_id": method_id,
        "method": method_id,
        "group": group,
        "scan_seed": 12345,
        "evidence_validity": "VALID",
        "race_outcome": outcome,
        "runner_exit_code": 1,
        "lap_count": 1 if lap is not None else 0,
        "first_lap_time_s": lap,
        "collision_count": 1 if outcome == "collision_dnf" else 0,
        "reset_count": 0,
        "command_finite_violations": 0,
        "minimum_clearance_m": 0.1,
        "maximum_command_speed_mps": 2.0,
        "speed_p50_mps": 1.5,
        "speed_p90_mps": 2.0,
        "speed_p99_mps": 2.0,
        "progress_final": 0.5,
        "progress_delta": 50.0,
        "planner_latency_p95_s": None,
        "planner_latency_p99_s": None,
        "deadline_miss_rate": None,
        "emergency_brake_rate": None,
        "fallback_rate": None,
        "real_time_factor": 1.0,
        "sample_count": 100,
        "metrics_path": "metrics.json",
        "identity_path": "identity.yaml",
        "manifest_sha256": "c" * 64,
    }


def plan():
    return {
        "profile": "anchor",
        "performance_claim": "descriptive_reproduction_only",
        "git_commit": "a" * 40,
        "matrix_sha256": "b" * 64,
    }


def test_dnf_is_retained_without_artificial_lap_time_in_aggregation():
    summary = load_summary()
    rows = [
        row("ftg", "mco", "collision_dnf"),
        row("ftg", "aut", "timeout_no_lap"),
        row("ftg", "gbr", "clean_completion", 50.0),
    ]
    aggregate = summary.aggregate_methods(rows)[0]
    assert aggregate["runs"] == 3
    assert aggregate["collision_dnfs"] == 1
    assert aggregate["timeout_no_lap"] == 1
    assert aggregate["conditional_lap_denominator"] == 1
    assert aggregate["conditional_first_lap_mean_s"] == 50.0


def test_primary_contrast_reports_seconds_percent_and_completion_dominance():
    summary = load_summary()
    rows = [
        row("battle", "mco", "clean_completion", 100.0),
        row("v9", "mco", "clean_completion", 90.0),
        row("battle", "gbr", "collision_dnf"),
        row("v9", "gbr", "clean_completion", 80.0),
    ]
    contrast = {item["track"]: item for item in summary.primary_contrast(rows)}
    assert contrast["mco"]["v9_time_reduction_s"] == 10.0
    assert contrast["mco"]["v9_time_reduction_percent"] == 10.0
    assert contrast["gbr"]["v9_time_reduction_percent"] is None
    assert contrast["gbr"]["v9_completion_dominance"] is True


def test_primary_contrast_preserves_every_paired_seed():
    summary = load_summary()
    rows = []
    for seed, battle_lap, v9_lap in ((7, 100.0, 90.0), (8, 80.0, 76.0)):
        battle = row("battle", "mco", "clean_completion", battle_lap)
        candidate = row("v9", "mco", "clean_completion", v9_lap)
        battle["scan_seed"] = candidate["scan_seed"] = seed
        rows.extend((battle, candidate))
    contrasts = summary.primary_contrast(rows)
    assert [item["scan_seed"] for item in contrasts] == [7, 8]
    assert [item["v9_time_reduction_s"] for item in contrasts] == [10.0, 4.0]


def test_global_pure_pursuit_cannot_leak_into_mapless_ranking():
    summary = load_summary()
    rows = [
        row("battle", "mco", "clean_completion", 90.0),
        row("global_pp", "mco", "clean_completion", 50.0),
    ]
    with pytest.raises(summary.SummaryError, match="wrong comparison group"):
        summary.build_summary(plan(), rows)


def test_mapless_method_cannot_be_relabelled_as_map_aware():
    summary = load_summary()
    rows = [
        row(
            "battle",
            "mco",
            "clean_completion",
            90.0,
            group="map_aware_upper_bound",
        ),
        row("v9", "mco", "clean_completion", 80.0),
    ]
    with pytest.raises(summary.SummaryError, match="wrong comparison group"):
        summary.build_summary(plan(), rows)


def test_markdown_keeps_dnf_lap_cell_blank_not_120_seconds():
    summary = load_summary()
    rows = [
        row("battle", "gbr", "collision_dnf"),
        row("v9", "gbr", "clean_completion", 89.0),
    ]
    built = summary.build_summary(plan(), rows)
    text = summary.markdown_text(built)
    assert "collision_dnf | 0 | —" in text
    assert "120.000" not in text


def test_missing_status_row_fails_before_any_statistical_summary(tmp_path, monkeypatch):
    summary = load_summary()
    campaign_plan = {
        "schema": "fullracing.paper_campaign_plan",
        "schema_version": 1,
        "profile": "anchor",
        "expected_cell_count": 1,
        "cells": [{"sequence": 1}],
    }
    (tmp_path / "campaign_plan.json").write_text(
        json.dumps(campaign_plan), encoding="utf-8"
    )

    class Runtime:
        PROFILES = ("anchor",)

        @staticmethod
        def load_plan(_root):
            return campaign_plan

        @staticmethod
        def validate_frozen_plan(*_arguments):
            return None

        @staticmethod
        def load_matrix():
            return {}

        @staticmethod
        def load_statuses(_path):
            return []

    monkeypatch.setattr(summary, "load_campaign_module", lambda: Runtime)
    with pytest.raises(summary.SummaryError, match="incomplete"):
        summary.validate_rows(tmp_path)


def test_nonfinite_metric_fails_closed():
    summary = load_summary()
    with pytest.raises(summary.SummaryError, match="not finite"):
        summary._finite_metric({"x": float("nan")}, "x")
