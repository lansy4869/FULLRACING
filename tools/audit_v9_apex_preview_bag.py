#!/usr/bin/env python3
"""Fail-closed semantic audit for v9 APEX-preview authorization.

The auditor reads a completed ROS 2 SQLite bag without replaying it.  A pass
requires schema-16, 125-field state messages and at least one APEX handoff
whose timing-onset and two-certificate lineages are fully visible in the bag.

Exit status:

* 0: pass
* 1: a complete observed state sequence contains a semantic violation
* 2: required evidence is absent or incomplete
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sqlite3

try:
    from audit_v9_straight_stitch_bag import (
        EvidenceUnavailable,
        STATE_TOPIC,
        STATE_TYPE,
        StateSample as _StateSample,
        read_state_samples,
    )
except ImportError:  # pragma: no cover - supports ``python -m runtime_tools``
    from runtime_tools.audit_v9_straight_stitch_bag import (
        EvidenceUnavailable,
        STATE_TOPIC,
        STATE_TYPE,
        StateSample as _StateSample,
        read_state_samples,
    )

StateSample = _StateSample


EXPECTED_SCHEMA = 16.0
EXPECTED_FIELD_COUNT = 125
APEX_PHASE = 2
ENTRY_PHASE = 1
MINIMUM_ENTRY_PHASE_FRAMES = 6
REQUIRED_CERTIFICATES = 2
COMPUTE_BUDGET_MS = 5.0
MAXIMUM_HANDOFF_AGE_MS = 50.0
EXPECTED_APEX_RESIDUAL_MICRORAD = 12_000
APEX_ONSET_THRESHOLD_RAD = 0.100
APEX_ONSET_MINIMUM_SLOPE_RADPS = 0.120
APEX_ONSET_MINIMUM_CROSSING_WINDOW_SLOPE_RADPS = 0.10
APEX_ONSET_MAXIMUM_JUMP_RAD = 0.006
APEX_ONSET_MAXIMUM_ARM_AGE_FRAMES = 2
APEX_ONSET_MINIMUM_ARM_HOLD_SLOPE_RADPS = -0.030
APEX_ONSET_MAXIMUM_AGE_FRAMES = 8
APEX_PREVIEW_MINIMUM_CERTIFICATE_MAGNITUDE_SLOPE_RADPS = 0.08
APEX_PREVIEW_MAXIMUM_GAP_WIDTH_BIN = 4
APEX_PREVIEW_MAXIMUM_ENTRY_PHASE_FRAME = 9
APEX_PREVIEW_MAXIMUM_BASE_CLEARANCE_M = 0.32
APEX_PREVIEW_MAXIMUM_CONTINUATION_BASE_CLEARANCE_M = 0.34
APEX_PREVIEW_MAXIMUM_CANDIDATE_DELTA_RAD = 0.0175
STAMP_SPLIT_MS = 1_000_000
LIMIT_TOLERANCE = 1.0e-4
FLOAT32_THRESHOLD_TOLERANCE = 1.0e-8
STEERING_TOLERANCE_RAD = 1.0e-5

REASON_COMPUTE_DEADLINE = 12
REASON_PARENT_NEGATIVE = 13
REASON_PARENT_RECOVERY = 14
REASON_SCAN_STALE_AT_HANDOFF = 27
REASON_FINAL_STEERING_MISMATCH = 28
RESET_REASONS = {
    REASON_COMPUTE_DEADLINE,
    REASON_PARENT_NEGATIVE,
    REASON_PARENT_RECOVERY,
    REASON_SCAN_STALE_AT_HANDOFF,
    REASON_FINAL_STEERING_MISMATCH,
}
TIMING_LINEAGE_RESET_REASONS = RESET_REASONS | {
    1,   # first parent evidence unavailable
    2,   # obstacle mode
    3,   # another steering owner
    4,   # recovery context
    6,   # no current gap
    7,   # invalid scan
    15,  # non-finite command
    19,  # exact phase candidate uncertified
    22,  # same-turn re-entry lock
    23,  # APEX continuation rejected
}

# Public schema indices from mapless_rh_local_time_gain_node.py.
FIELD = {
    "schema": 0,
    "frame_sequence": 1,
    "reason": 4,
    "base_steering": 5,
    "proposed_steering": 6,
    "schedule_steering": 7,
    "final_steering": 8,
    "route_active": 13,
    "scan_age_ms": 21,
    "compute_ms": 22,
    "parent_candidate_valid": 24,
    "parent_recovery_active": 25,
    "phase": 26,
    "turn_sign": 27,
    "filtered_magnitude": 28,
    "magnitude_slope": 29,
    "candidate_residual": 31,
    "applied_residual": 32,
    "phase_frame_count": 33,
    "candidate_certified": 34,
    "fixed_clearance_gate_passed": 41,
    "relative_clearance_gate_passed": 42,
    "benefit_gate_passed": 43,
    "preview_context": 78,
    "preview_current_certified": 79,
    "preview_confirmation_count": 80,
    "preview_authorized": 81,
    "preview_evaluated": 82,
    "preview_residual": 83,
    "preview_gap_id": 84,
    "preview_evidence_sequence": 85,
    "preview_gap_side": 86,
    "preview_gap_centre": 87,
    "preview_gap_width": 88,
    "preview_source_stamp_high_ms": 89,
    "preview_source_stamp_low_ms": 90,
    "preview_receipt_stamp_high_ms": 91,
    "preview_receipt_stamp_low_ms": 92,
    "preview_selected_latest": 93,
    "preview_fixed_gate_passed": 94,
    "preview_relative_gate_passed": 95,
    "preview_benefit_gate_passed": 96,
    "onset_armed": 97,
    "onset_latched": 98,
    "onset_source_frame": 99,
    "onset_crossing_frame": 100,
    "onset_latch_frame": 101,
    "onset_age_frames": 102,
    "onset_identity_centre": 103,
    "preview_confined_gate_passed": 104,
    "preview_candidate_steering": 105,
    "onset_missed": 106,
    "onset_identity_width": 107,
    "onset_gap_side": 108,
    "onset_crossing_slope": 109,
    "onset_source_evidence_sequence": 110,
    "onset_source_stamp_high_ms": 111,
    "onset_source_stamp_low_ms": 112,
    "onset_source_receipt_stamp_high_ms": 113,
    "onset_source_receipt_stamp_low_ms": 114,
    "onset_crossing_evidence_sequence": 115,
    "onset_crossing_source_stamp_high_ms": 116,
    "onset_crossing_source_stamp_low_ms": 117,
    "onset_crossing_receipt_stamp_high_ms": 118,
    "onset_crossing_receipt_stamp_low_ms": 119,
    "preview_handoff_age_ms": 120,
    "preview_base_clearance_m": 121,
    "preview_selected_clearance_m": 122,
    "preview_required_clearance_m": 123,
    "preview_continuation_confined": 124,
}

PREVIEW_FLAGS = (
    "preview_context",
    "preview_current_certified",
    "preview_authorized",
    "preview_evaluated",
    "preview_selected_latest",
    "preview_fixed_gate_passed",
    "preview_relative_gate_passed",
    "preview_benefit_gate_passed",
    "preview_confined_gate_passed",
    "preview_continuation_confined",
)

ONSET_FLAGS = (
    "onset_armed",
    "onset_latched",
    "onset_missed",
)


def _is_integer(value):
    return math.isfinite(value) and value == float(int(value))


def _is_flag(value, expected):
    return math.isfinite(value) and value == (1.0 if expected else 0.0)


def _approximately_equal(left, right, tolerance=STEERING_TOLERANCE_RAD):
    return (
        math.isfinite(left)
        and math.isfinite(right)
        and abs(left - right) <= tolerance
    )


def _split_stamp_ms(data, high_name, low_name):
    high = data[FIELD[high_name]]
    low = data[FIELD[low_name]]
    if not _is_integer(high) or not _is_integer(low):
        return None
    high = int(high)
    low = int(low)
    if high < 0 or low < 0 or low >= STAMP_SPLIT_MS:
        return None
    resolved = high * STAMP_SPLIT_MS + low
    return resolved if resolved > 0 else None


def _finding(rule, record, detail):
    finding = {
        "rule": str(rule),
        "message_index": int(record["message_index"]),
        "detail": str(detail),
    }
    if record.get("frame") is not None:
        finding["frame_sequence"] = int(record["frame"])
    return finding


def _require(condition, report, rule, record, detail):
    if not condition:
        report["violations"].append(
            _finding(rule, record, detail)
        )


def _empty_report(bag_path=None):
    return {
        "audit": "mapless_rh_v9_apex_preview_semantics",
        "bag_path": str(bag_path) if bag_path is not None else None,
        "topic": STATE_TOPIC,
        "topic_type": STATE_TYPE,
        "expected_schema": EXPECTED_SCHEMA,
        "expected_field_count": EXPECTED_FIELD_COUNT,
        "limits": {
            "required_current_certificates": REQUIRED_CERTIFICATES,
            "minimum_entry_phase_frames": MINIMUM_ENTRY_PHASE_FRAMES,
            "compute_budget_ms": COMPUTE_BUDGET_MS,
            "maximum_handoff_age_ms": MAXIMUM_HANDOFF_AGE_MS,
            "fixed_apex_target_abs_microrad": (
                EXPECTED_APEX_RESIDUAL_MICRORAD
            ),
            "apex_onset_threshold_rad": APEX_ONSET_THRESHOLD_RAD,
            "apex_onset_minimum_slope_radps": (
                APEX_ONSET_MINIMUM_SLOPE_RADPS
            ),
            "apex_onset_minimum_crossing_window_slope_radps": (
                APEX_ONSET_MINIMUM_CROSSING_WINDOW_SLOPE_RADPS
            ),
            "apex_onset_maximum_jump_rad": (
                APEX_ONSET_MAXIMUM_JUMP_RAD
            ),
            "apex_onset_maximum_age_frames": (
                APEX_ONSET_MAXIMUM_AGE_FRAMES
            ),
            "apex_preview_minimum_certificate_magnitude_slope_radps": (
                APEX_PREVIEW_MINIMUM_CERTIFICATE_MAGNITUDE_SLOPE_RADPS
            ),
            "apex_preview_maximum_gap_width_bin": (
                APEX_PREVIEW_MAXIMUM_GAP_WIDTH_BIN
            ),
            "apex_preview_maximum_entry_phase_frame": (
                APEX_PREVIEW_MAXIMUM_ENTRY_PHASE_FRAME
            ),
            "apex_preview_maximum_base_clearance_m": (
                APEX_PREVIEW_MAXIMUM_BASE_CLEARANCE_M
            ),
            "apex_preview_maximum_continuation_base_clearance_m": (
                APEX_PREVIEW_MAXIMUM_CONTINUATION_BASE_CLEARANCE_M
            ),
            "apex_preview_maximum_candidate_delta_rad": (
                APEX_PREVIEW_MAXIMUM_CANDIDATE_DELTA_RAD
            ),
            "limit_tolerance": LIMIT_TOLERANCE,
            "steering_tolerance_rad": STEERING_TOLERANCE_RAD,
        },
        "status": "inconclusive",
        "message_count": 0,
        "first_frame_sequence": None,
        "last_frame_sequence": None,
        "authorization_frame_count": 0,
        "authorization_chain_count": 0,
        "authorizations": [],
        "maximum_neutral_hold_frames": 0,
        "reason_counts": {},
        "maximum_authorized_compute_ms": None,
        "maximum_authorized_handoff_age_ms": None,
        "maximum_authorized_preview_handoff_age_ms": None,
        "violations": [],
        "inconclusive_reasons": [],
    }


def exit_code_for(report):
    return {
        "pass": 0,
        "fail": 1,
        "inconclusive": 2,
    }.get(report.get("status"), 2)


def _finish_report(report):
    if report["violations"]:
        report["status"] = "fail"
    elif report["inconclusive_reasons"]:
        report["status"] = "inconclusive"
    else:
        report["status"] = "pass"
    report["exit_code"] = exit_code_for(report)
    return report


def _normalise_sample(sample, index, report):
    record = {
        "message_index": int(index),
        "timestamp_ns": None,
        "frame": None,
    }
    try:
        raw = tuple(sample.data)
        record["timestamp_ns"] = int(sample.timestamp_ns)
    except (AttributeError, TypeError, ValueError, OverflowError):
        report["violations"].append(
            _finding(
                "state_message_not_a_sequence",
                record,
                "state sample or its data cannot be read",
            )
        )
        return None
    if len(raw) != EXPECTED_FIELD_COUNT:
        report["violations"].append(
            _finding(
                "state_field_count",
                record,
                "expected {} fields, observed {}".format(
                    EXPECTED_FIELD_COUNT, len(raw)
                ),
            )
        )
        return None
    try:
        data = tuple(float(value) for value in raw)
    except (TypeError, ValueError, OverflowError):
        report["violations"].append(
            _finding(
                "state_field_numeric",
                record,
                "one or more state fields are not numeric",
            )
        )
        return None
    if not all(math.isfinite(value) for value in data):
        report["violations"].append(
            _finding(
                "state_field_finite",
                record,
                "all state fields must be finite",
            )
        )
        return None
    frame_value = data[FIELD["frame_sequence"]]
    if _is_integer(frame_value) and int(frame_value) >= 1:
        record["frame"] = int(frame_value)
    else:
        report["violations"].append(
            _finding(
                "frame_sequence_integer",
                record,
                "frame sequence must be a positive integer",
            )
        )
        return None
    record["data"] = data
    if data[FIELD["schema"]] != EXPECTED_SCHEMA:
        report["violations"].append(
            _finding(
                "state_schema",
                record,
                "expected schema {}, observed {}".format(
                    EXPECTED_SCHEMA, data[FIELD["schema"]]
                ),
            )
        )
    return record


def _integer_field(record, name):
    value = record["data"][FIELD[name]]
    return int(value) if _is_integer(value) else None


def _evidence_identity(record):
    data = record["data"]
    sequence = _integer_field(record, "preview_evidence_sequence")
    source = _split_stamp_ms(
        data,
        "preview_source_stamp_high_ms",
        "preview_source_stamp_low_ms",
    )
    receipt = _split_stamp_ms(
        data,
        "preview_receipt_stamp_high_ms",
        "preview_receipt_stamp_low_ms",
    )
    if (
        sequence is None
        or sequence <= 0
        or source is None
        or receipt is None
    ):
        return None
    return sequence, source, receipt


def _onset_evidence_identity(record, prefix):
    if prefix == "source":
        sequence_name = "onset_source_evidence_sequence"
        source_high_name = "onset_source_stamp_high_ms"
        source_low_name = "onset_source_stamp_low_ms"
        receipt_high_name = "onset_source_receipt_stamp_high_ms"
        receipt_low_name = "onset_source_receipt_stamp_low_ms"
    elif prefix == "crossing":
        sequence_name = "onset_crossing_evidence_sequence"
        source_high_name = "onset_crossing_source_stamp_high_ms"
        source_low_name = "onset_crossing_source_stamp_low_ms"
        receipt_high_name = "onset_crossing_receipt_stamp_high_ms"
        receipt_low_name = "onset_crossing_receipt_stamp_low_ms"
    else:
        return None
    sequence = _integer_field(record, sequence_name)
    source = _split_stamp_ms(
        record["data"],
        source_high_name,
        source_low_name,
    )
    receipt = _split_stamp_ms(
        record["data"],
        receipt_high_name,
        receipt_low_name,
    )
    if (
        sequence is None
        or sequence <= 0
        or source is None
        or receipt is None
    ):
        return None
    return sequence, source, receipt


def _candidate_identity(record):
    source_frame = _integer_field(record, "onset_source_frame")
    side = _integer_field(record, "preview_gap_side")
    centre = _integer_field(record, "preview_gap_centre")
    onset_width = _integer_field(record, "onset_identity_width")
    turn = _integer_field(record, "turn_sign")
    residual = record["data"][FIELD["preview_residual"]]
    if (
        source_frame is None
        or source_frame < 1
        or side not in (-1, 0, 1)
        or centre is None
        or centre < 0
        or onset_width is None
        or onset_width <= 0
        or turn not in (-1, 1)
        or not math.isfinite(residual)
    ):
        return None
    residual_microrad = int(round(residual * 1.0e6))
    return (
        source_frame,
        side,
        centre,
        onset_width,
        turn,
        residual_microrad,
    )


def _expected_gap_id(record):
    side = _integer_field(record, "preview_gap_side")
    centre = _integer_field(record, "preview_gap_centre")
    width = _integer_field(record, "preview_gap_width")
    if side not in (-1, 0, 1) or centre is None or width is None:
        return None
    return float((side + 1) * 10000 + centre * 100 + width)


def _validate_onset_lineage(record, records_by_frame, report):
    data = record["data"]
    source_frame = _integer_field(record, "onset_source_frame")
    crossing_frame = _integer_field(record, "onset_crossing_frame")
    latch_frame = _integer_field(record, "onset_latch_frame")
    age_frames = _integer_field(record, "onset_age_frames")
    turn = _integer_field(record, "turn_sign")
    centre = _integer_field(record, "onset_identity_centre")
    width = _integer_field(record, "onset_identity_width")
    valid_frames = bool(
        source_frame is not None
        and crossing_frame is not None
        and latch_frame is not None
        and age_frames is not None
        and 1 <= source_frame < crossing_frame
        and crossing_frame == latch_frame
        and latch_frame <= record["frame"]
        and age_frames == record["frame"] - latch_frame
        and 0 <= age_frames <= APEX_ONSET_MAXIMUM_AGE_FRAMES
    )
    _require(
        valid_frames,
        report,
        "authorized_onset_frame_contract",
        record,
        "onset source/cross/latch frames and bounded age are invalid",
    )
    _require(
        source_frame is not None
        and crossing_frame is not None
        and 1
        <= crossing_frame - source_frame
        <= APEX_ONSET_MAXIMUM_ARM_AGE_FRAMES,
        report,
        "onset_arm_age_window",
        record,
        "the positive onset source survived beyond its bounded arm age",
    )
    _require(
        centre is not None
        and centre >= 0
        and width is not None
        and 0 < width <= APEX_PREVIEW_MAXIMUM_GAP_WIDTH_BIN,
        report,
        "authorized_onset_gap_identity",
        record,
        "latched onset centre/width identity is invalid",
    )
    source_record = records_by_frame.get(source_frame)
    crossing_record = records_by_frame.get(crossing_frame)
    if source_record is None or crossing_record is None:
        report["inconclusive_reasons"].append(
            {
                "rule": "authorization_onset_records_missing",
                "frame_sequence": record["frame"],
                "detail": (
                    "the onset source or crossing control state is absent"
                ),
            }
        )
        return source_record, crossing_record

    lineage = []
    missing_frames = []
    for frame in range(source_frame, record["frame"] + 1):
        lineage_record = records_by_frame.get(frame)
        if lineage_record is None:
            missing_frames.append(frame)
        else:
            lineage.append(lineage_record)
    if missing_frames:
        report["inconclusive_reasons"].append(
            {
                "rule": "authorization_onset_lineage_incomplete",
                "frame_sequence": record["frame"],
                "missing_frame_sequences": missing_frames,
                "detail": (
                    "every control frame from onset source through "
                    "authorization is required"
                ),
            }
        )
        return source_record, crossing_record

    for lineage_record in lineage:
        lineage_data = lineage_record["data"]
        lineage_frame = lineage_record["frame"]
        before_crossing = lineage_frame < crossing_frame
        reason = _integer_field(lineage_record, "reason")
        _require(
            reason not in TIMING_LINEAGE_RESET_REASONS
            and _is_flag(
                lineage_data[FIELD["parent_candidate_valid"]],
                True,
            )
            and _is_flag(
                lineage_data[FIELD["parent_recovery_active"]],
                False,
            )
            and not _is_flag(
                lineage_data[FIELD["onset_missed"]],
                True,
            ),
            report,
            "onset_lineage_reset",
            lineage_record,
            "negative/reset evidence interrupts the timing lineage",
        )
        _require(
            _integer_field(lineage_record, "onset_source_frame")
            == source_frame
            and _integer_field(
                lineage_record,
                "onset_identity_centre",
            )
            == centre
            and _integer_field(
                lineage_record,
                "onset_identity_width",
            )
            == width
            and _integer_field(lineage_record, "turn_sign") == turn,
            report,
            "onset_lineage_identity",
            lineage_record,
            "source frame, turn, centre, or width changed in the lineage",
        )
        if before_crossing:
            _require(
                _is_flag(
                    lineage_data[FIELD["onset_armed"]],
                    True,
                )
                and _is_flag(
                    lineage_data[FIELD["onset_latched"]],
                    False,
                )
                and lineage_data[FIELD["filtered_magnitude"]]
                < APEX_ONSET_THRESHOLD_RAD,
                report,
                "onset_crossing_is_first",
                lineage_record,
                "a pre-crossing frame lost its arm or reached the threshold",
            )
        else:
            _require(
                _is_flag(
                    lineage_data[FIELD["onset_armed"]],
                    True,
                )
                and _is_flag(
                    lineage_data[FIELD["onset_latched"]],
                    True,
                )
                and _integer_field(
                    lineage_record,
                    "onset_crossing_frame",
                )
                == crossing_frame
                and _integer_field(
                    lineage_record,
                    "onset_latch_frame",
                )
                == crossing_frame
                and _integer_field(
                    lineage_record,
                    "onset_age_frames",
                )
                == lineage_frame - crossing_frame
                and lineage_data[FIELD["filtered_magnitude"]]
                >= APEX_ONSET_THRESHOLD_RAD
                and lineage_data[FIELD["magnitude_slope"]] >= 0.0
                and _integer_field(
                    lineage_record,
                    "onset_gap_side",
                )
                == -turn,
                report,
                "onset_latched_lineage",
                lineage_record,
                "latched onset identity/age was not continuous",
            )

    source_data = source_record["data"]
    crossing_data = crossing_record["data"]
    _require(
        _integer_field(source_record, "phase") == ENTRY_PHASE,
        report,
        "onset_source_phase",
        record,
        "the latest below-threshold onset proof must be in ENTRY",
    )
    _require(
        _is_flag(source_data[FIELD["onset_armed"]], True),
        report,
        "onset_source_armed",
        record,
        "the source frame must publish armed timing evidence",
    )
    _require(
        _is_flag(crossing_data[FIELD["onset_latched"]], True),
        report,
        "onset_crossing_latched",
        record,
        "the crossing frame must publish a latched onset",
    )
    crossing_phase_frame = _integer_field(
        crossing_record,
        "phase_frame_count",
    )
    _require(
        crossing_phase_frame is not None
        and crossing_phase_frame
        <= APEX_PREVIEW_MAXIMUM_ENTRY_PHASE_FRAME,
        report,
        "onset_crossing_timing_window",
        record,
        "the crossing occurred after the bounded ENTRY timing window",
    )
    for proof_record, label in (
        (source_record, "source"),
        (crossing_record, "crossing"),
    ):
        _require(
            _integer_field(proof_record, "onset_identity_centre")
            == centre
            and _integer_field(proof_record, "onset_identity_width")
            == width
            and _integer_field(proof_record, "turn_sign") == turn,
            report,
            "onset_{}_identity".format(label),
            record,
            "onset proof centre/width/turn changed within the timing lineage",
        )
    _require(
        _integer_field(source_record, "onset_gap_side") in (0, -turn),
        report,
        "onset_source_gap_side",
        record,
        "the arm gap must be neutral or outside",
    )
    _require(
        _integer_field(crossing_record, "onset_gap_side") == -turn,
        report,
        "onset_crossing_gap_side",
        record,
        "the threshold crossing must occur in the outside gap",
    )
    source_magnitude = source_data[FIELD["filtered_magnitude"]]
    crossing_magnitude = crossing_data[FIELD["filtered_magnitude"]]
    jump = crossing_magnitude - source_magnitude
    _require(
        source_magnitude < APEX_ONSET_THRESHOLD_RAD,
        report,
        "onset_source_below_threshold",
        record,
        "the onset source must be strictly below 0.100 rad",
    )
    _require(
        source_data[FIELD["magnitude_slope"]] > 0.0,
        report,
        "onset_source_positive_window_slope",
        record,
        "the onset source must have a positive command-trend slope",
    )
    for intermediate_frame in range(source_frame + 1, crossing_frame):
        intermediate_record = records_by_frame[intermediate_frame]
        intermediate_data = intermediate_record["data"]
        _require(
            intermediate_data[FIELD["filtered_magnitude"]]
            >= source_magnitude
            and intermediate_data[FIELD["filtered_magnitude"]]
            < APEX_ONSET_THRESHOLD_RAD
            and intermediate_data[FIELD["magnitude_slope"]]
            >= APEX_ONSET_MINIMUM_ARM_HOLD_SLOPE_RADPS,
            report,
            "onset_arm_hold_bound",
            intermediate_record,
            (
                "an intervening onset-arm hold regressed, crossed the "
                "threshold, or exceeded the negative slope floor"
            ),
        )
    _require(
        crossing_magnitude >= APEX_ONSET_THRESHOLD_RAD,
        report,
        "onset_crossing_above_threshold",
        record,
        "the onset crossing must be at or above 0.100 rad",
    )
    _require(
        0.0 < jump <= APEX_ONSET_MAXIMUM_JUMP_RAD + LIMIT_TOLERANCE,
        report,
        "onset_crossing_jump",
        record,
        "the onset magnitude jump must be positive and <= 0.006 rad",
    )
    _require(
        crossing_data[FIELD["magnitude_slope"]] > 0.0,
        report,
        "onset_crossing_positive_window_slope",
        record,
        "the crossing frame must retain positive command-trend slope",
    )
    _require(
        crossing_data[FIELD["magnitude_slope"]]
        + FLOAT32_THRESHOLD_TOLERANCE
        >= APEX_ONSET_MINIMUM_CROSSING_WINDOW_SLOPE_RADPS,
        report,
        "onset_crossing_minimum_window_slope",
        record,
        "the crossing-frame command-trend slope must be >= 0.10 rad/s",
    )
    published_secant = data[FIELD["onset_crossing_slope"]]
    _require(
        published_secant
        >= APEX_ONSET_MINIMUM_SLOPE_RADPS - LIMIT_TOLERANCE,
        report,
        "onset_crossing_secant_slope",
        record,
        "arm-to-cross secant slope must be >= 0.120 rad/s",
    )
    source_evidence = _onset_evidence_identity(record, "source")
    crossing_evidence = _onset_evidence_identity(record, "crossing")
    _require(
        source_evidence is not None,
        report,
        "onset_source_evidence_identity",
        record,
        "onset source sequence/source/receipt evidence is invalid",
    )
    _require(
        crossing_evidence is not None
        and source_evidence is not None
        and all(
            current > prior
            for current, prior in zip(
                crossing_evidence,
                source_evidence,
            )
        ),
        report,
        "onset_crossing_evidence_order",
        record,
        "onset crossing requires a strictly newer parent scan",
    )
    if source_evidence is not None and crossing_evidence is not None:
        _require(
            source_evidence
            == _onset_evidence_identity(source_record, "source"),
            report,
            "onset_source_evidence_lineage",
            record,
            "authorized source evidence must match its source frame",
        )
        _require(
            crossing_evidence
            == _onset_evidence_identity(crossing_record, "crossing"),
            report,
            "onset_crossing_evidence_lineage",
            record,
            "authorized crossing evidence must match its crossing frame",
        )
        dt_s = (
            crossing_evidence[2] - source_evidence[2]
        ) * 1.0e-3
        derived = jump / dt_s if dt_s > 0.0 else math.inf
        _require(
            math.isfinite(derived)
            and derived
            >= APEX_ONSET_MINIMUM_SLOPE_RADPS - LIMIT_TOLERANCE
            and abs(derived - published_secant) <= 0.02,
            report,
            "onset_crossing_secant_identity",
            record,
            "published secant slope must match the split receipt stamps",
        )
    return source_record, crossing_record


def _continues_count_one_chain(previous, record):
    """Return whether ``record`` continues one adjacent candidate chain."""

    if (
        previous is None
        or previous["frame"] + 1 != record["frame"]
        or _integer_field(previous, "preview_confirmation_count") != 1
    ):
        return False
    prior_identity = _candidate_identity(previous)
    identity = _candidate_identity(record)
    prior_evidence = _evidence_identity(previous)
    evidence = _evidence_identity(record)
    evidence_continuous = bool(
        prior_evidence is not None
        and evidence is not None
        and (
            evidence == prior_evidence
            or all(
                current > prior
                for current, prior in zip(evidence, prior_evidence)
            )
        )
    )
    return bool(
        prior_identity is not None
        and identity is not None
        and prior_identity == identity
        and evidence_continuous
        and abs(
            record["data"][FIELD["preview_candidate_steering"]]
            - previous["data"][FIELD["preview_candidate_steering"]]
        )
        <= (
            APEX_PREVIEW_MAXIMUM_CANDIDATE_DELTA_RAD
            + LIMIT_TOLERANCE
        )
    )


def _validate_count_credit(record, previous, report):
    data = record["data"]
    count = _integer_field(record, "preview_confirmation_count")
    _require(
        count is not None and count in (0, 1, 2),
        report,
        "preview_count_bounded_integer",
        record,
        "preview confirmation count must be exactly 0, 1, or 2",
    )
    authorized = _is_flag(data[FIELD["preview_authorized"]], True)
    if count == REQUIRED_CERTIFICATES:
        _require(
            authorized,
            report,
            "count_two_without_authorization",
            record,
            "count two is reserved for the final authorized handoff",
        )
    if authorized:
        _require(
            count == REQUIRED_CERTIFICATES,
            report,
            "authorization_without_count_two",
            record,
            "authorization requires count exactly two",
        )
    if count is None or count <= 0:
        return
    _require(
        data[FIELD["magnitude_slope"]]
        + FLOAT32_THRESHOLD_TOLERANCE
        >= APEX_PREVIEW_MINIMUM_CERTIFICATE_MAGNITUDE_SLOPE_RADPS,
        report,
        "credited_apex_preview_magnitude_slope",
        record,
        "each positive APEX-preview certificate requires magnitude slope "
        ">= 0.08 rad/s",
    )
    base_clearance = data[FIELD["preview_base_clearance_m"]]
    selected_clearance = data[FIELD["preview_selected_clearance_m"]]
    required_clearance = data[FIELD["preview_required_clearance_m"]]
    continuation_confined = _is_flag(
        data[FIELD["preview_continuation_confined"]],
        True,
    )
    _require(
        base_clearance >= 0.0
        and selected_clearance >= 0.0
        and required_clearance >= 0.0,
        report,
        "credited_preview_clearance_values",
        record,
        "positive preview credit requires nonnegative rollout clearances",
    )
    _require(
        selected_clearance + LIMIT_TOLERANCE >= required_clearance,
        report,
        "credited_preview_selected_required_clearance",
        record,
        "selected rollout clearance must meet the published required "
        "clearance",
    )
    if continuation_confined:
        _require(
            _continues_count_one_chain(previous, record),
            report,
            "credited_continuation_confined_chain",
            record,
            "the continuation clearance band requires an adjacent, "
            "same-candidate count-one predecessor",
        )
        _require(
            base_clearance
            > APEX_PREVIEW_MAXIMUM_BASE_CLEARANCE_M + LIMIT_TOLERANCE
            and base_clearance
            <= (
                APEX_PREVIEW_MAXIMUM_CONTINUATION_BASE_CLEARANCE_M
                + LIMIT_TOLERANCE
            ),
            report,
            "credited_continuation_base_clearance",
            record,
            "continuation-confined credit requires 0.32 < base clearance "
            "<= 0.34 m",
        )
    else:
        _require(
            base_clearance
            <= APEX_PREVIEW_MAXIMUM_BASE_CLEARANCE_M + LIMIT_TOLERANCE,
            report,
            "credited_initial_base_clearance",
            record,
            "initial/non-relaxed preview credit requires base clearance "
            "<= 0.32 m",
        )
    for name in (
        "preview_context",
        "preview_current_certified",
        "preview_evaluated",
        "preview_selected_latest",
        "preview_fixed_gate_passed",
        "preview_relative_gate_passed",
        "preview_benefit_gate_passed",
        "preview_confined_gate_passed",
        "onset_armed",
    ):
        _require(
            _is_flag(data[FIELD[name]], True),
            report,
            "credited_{}".format(name),
            record,
            "positive preview credit requires {} == 1".format(name),
        )
    _require(
        _is_flag(data[FIELD["onset_missed"]], False),
        report,
        "credited_onset_not_missed",
        record,
        "positive preview credit cannot follow a missed onset",
    )
    _require(
        _candidate_identity(record) is not None,
        report,
        "credited_candidate_identity",
        record,
        "positive preview credit requires a valid coarse candidate identity",
    )
    _require(
        _evidence_identity(record) is not None,
        report,
        "credited_evidence_identity",
        record,
        "positive preview credit requires valid sequence/source/receipt "
        "evidence",
    )
    _require(
        0.0
        <= data[FIELD["preview_handoff_age_ms"]]
        <= MAXIMUM_HANDOFF_AGE_MS + LIMIT_TOLERANCE,
        report,
        "credited_preview_handoff_age",
        record,
        "each rollout certificate requires preview handoff age <= "
        "{:.3f} ms".format(MAXIMUM_HANDOFF_AGE_MS),
    )
    _require(
        _approximately_equal(
            data[FIELD["preview_candidate_steering"]],
            data[FIELD["base_steering"]]
            + data[FIELD["preview_residual"]],
        ),
        report,
        "credited_preview_candidate_identity",
        record,
        "published preview command must equal base plus preview residual",
    )
    current_width = _integer_field(record, "preview_gap_width")
    onset_width = _integer_field(record, "onset_identity_width")
    _require(
        current_width is not None
        and 0 < current_width <= APEX_PREVIEW_MAXIMUM_GAP_WIDTH_BIN
        and onset_width is not None
        and abs(current_width - onset_width) <= 1,
        report,
        "credited_gap_width_contract",
        record,
        "current gap width must remain within the bounded onset identity",
    )
    if _integer_field(record, "phase") == ENTRY_PHASE:
        phase_frame_count = _integer_field(
            record,
            "phase_frame_count",
        )
        _require(
            phase_frame_count is not None
            and phase_frame_count >= MINIMUM_ENTRY_PHASE_FRAMES
            and phase_frame_count
            <= APEX_PREVIEW_MAXIMUM_ENTRY_PHASE_FRAME,
            report,
            "credited_entry_timing_window",
            record,
            "ENTRY rollout credit is outside the bounded timing window",
        )


def _validate_onset_state(record, report):
    data = record["data"]
    armed = _is_flag(data[FIELD["onset_armed"]], True)
    latched = _is_flag(data[FIELD["onset_latched"]], True)
    missed = _is_flag(data[FIELD["onset_missed"]], True)
    if latched:
        _require(
            armed and not missed,
            report,
            "latched_onset_state",
            record,
            "a latched onset must remain armed and cannot be missed",
        )
    if missed:
        _require(
            not armed
            and not latched
            and _integer_field(record, "preview_confirmation_count") == 0,
            report,
            "missed_onset_clears_credit",
            record,
            "MISSED must clear timing and rollout certificate credit",
        )


def _validate_authorized(
    record,
    previous,
    safety_arm_record,
    records_by_frame,
    report,
):
    data = record["data"]
    count = _integer_field(record, "preview_confirmation_count")
    for name in (
        "preview_context",
        "preview_current_certified",
        "preview_evaluated",
        "preview_selected_latest",
        "preview_fixed_gate_passed",
        "preview_relative_gate_passed",
        "preview_benefit_gate_passed",
        "preview_confined_gate_passed",
        "onset_armed",
        "onset_latched",
        "route_active",
        "parent_candidate_valid",
        "candidate_certified",
        "fixed_clearance_gate_passed",
        "relative_clearance_gate_passed",
        "benefit_gate_passed",
    ):
        _require(
            _is_flag(data[FIELD[name]], True),
            report,
            "authorized_{}".format(name),
            record,
            "APEX authorization requires {} == 1".format(name),
        )
    _require(
        _is_flag(data[FIELD["parent_recovery_active"]], False),
        report,
        "authorized_parent_recovery",
        record,
        "APEX authorization requires parent recovery == 0",
    )
    _require(
        _is_flag(data[FIELD["onset_missed"]], False),
        report,
        "authorized_onset_not_missed",
        record,
        "APEX authorization cannot follow a missed onset",
    )
    _require(
        count == REQUIRED_CERTIFICATES,
        report,
        "authorized_confirmation_count",
        record,
        "APEX authorization requires exactly two current certificates",
    )
    _require(
        _integer_field(record, "phase") == APEX_PHASE,
        report,
        "authorized_phase",
        record,
        "APEX authorization requires phase == 2",
    )
    _require(
        0.0
        <= data[FIELD["compute_ms"]]
        <= COMPUTE_BUDGET_MS + LIMIT_TOLERANCE,
        report,
        "authorized_compute_budget",
        record,
        "APEX authorization compute time must be <= {:.3f} ms".format(
            COMPUTE_BUDGET_MS
        ),
    )
    _require(
        0.0
        <= data[FIELD["scan_age_ms"]]
        <= MAXIMUM_HANDOFF_AGE_MS + LIMIT_TOLERANCE,
        report,
        "authorized_handoff_age",
        record,
        "APEX authorization scan handoff age must be <= {:.3f} ms".format(
            MAXIMUM_HANDOFF_AGE_MS
        ),
    )
    _require(
        _approximately_equal(
            data[FIELD["final_steering"]],
            data[FIELD["base_steering"]]
            + data[FIELD["applied_residual"]],
        ),
        report,
        "authorized_final_command_identity",
        record,
        "final steering must equal base steering plus applied residual",
    )
    _require(
        _approximately_equal(
            data[FIELD["proposed_steering"]],
            data[FIELD["base_steering"]]
            + data[FIELD["candidate_residual"]],
        )
        and _approximately_equal(
            data[FIELD["applied_residual"]],
            data[FIELD["candidate_residual"]],
        )
        and _approximately_equal(
            data[FIELD["final_steering"]],
            data[FIELD["proposed_steering"]],
        ),
        report,
        "authorized_exact_transition_candidate",
        record,
        "the separately certified transition candidate must be the final "
        "published command",
    )

    identity = _candidate_identity(record)
    evidence = _evidence_identity(record)
    _require(
        identity is not None,
        report,
        "authorized_candidate_identity",
        record,
        "APEX authorization requires a valid coarse candidate identity",
    )
    _require(
        evidence is not None,
        report,
        "authorized_evidence_identity",
        record,
        "APEX authorization requires valid sequence/source/receipt evidence",
    )
    if identity is not None:
        _source_frame, side, centre, onset_width, turn, residual_microrad = (
            identity
        )
        _require(
            side == -turn,
            report,
            "authorized_outside_gap_identity",
            record,
            "APEX onset requires the coarse gap on the outside of the turn",
        )
        _require(
            residual_microrad
            == turn * EXPECTED_APEX_RESIDUAL_MICRORAD,
            report,
            "authorized_fixed_apex_target",
            record,
            "preview target must be the fixed signed 12,000 microradian "
            "APEX target",
        )
        _require(
            centre == _integer_field(record, "onset_identity_centre")
            and onset_width
            == _integer_field(record, "onset_identity_width"),
            report,
            "authorized_onset_candidate_identity",
            record,
            "safety candidate must bind the latched onset identity",
        )
        expected_gap_id = _expected_gap_id(record)
        _require(
            expected_gap_id is not None
            and _approximately_equal(
                data[FIELD["preview_gap_id"]],
                expected_gap_id,
                tolerance=0.5,
            ),
            report,
            "authorized_numeric_gap_identity",
            record,
            "numeric gap id must encode the published coarse gap triple",
        )
    _validate_onset_lineage(record, records_by_frame, report)

    if safety_arm_record is None:
        report["inconclusive_reasons"].append(
            {
                "rule": "authorization_safety_arm_missing",
                "frame_sequence": record["frame"],
                "detail": (
                    "the first current rollout certificate that armed this "
                    "authorization is unavailable"
                ),
            }
        )
    else:
        armed_data = safety_arm_record["data"]
        armed_identity = _candidate_identity(safety_arm_record)
        armed_evidence = _evidence_identity(safety_arm_record)
        _require(
            safety_arm_record["frame"] < record["frame"],
            report,
            "safety_arm_frame_order",
            record,
            "the first current rollout certificate must precede authorization",
        )
        _require(
            _integer_field(safety_arm_record, "phase") == ENTRY_PHASE,
            report,
            "safety_arm_phase",
            record,
            "the first rollout certificate must be observed in ENTRY",
        )
        safety_arm_phase_frame = _integer_field(
            safety_arm_record,
            "phase_frame_count",
        )
        _require(
            safety_arm_phase_frame is not None
            and safety_arm_phase_frame >= MINIMUM_ENTRY_PHASE_FRAMES
            and safety_arm_phase_frame
            <= APEX_PREVIEW_MAXIMUM_ENTRY_PHASE_FRAME,
            report,
            "safety_arm_timing_window",
            record,
            "the first rollout certificate is outside the ENTRY window",
        )
        _require(
            armed_identity is not None
            and identity is not None
            and armed_identity == identity,
            report,
            "safety_arm_candidate_identity",
            record,
            "the two rollout certificates must bind one candidate policy",
        )
        _require(
            armed_evidence is not None
            and evidence is not None
            and all(
                current > prior
                for current, prior in zip(evidence, armed_evidence)
            ),
            report,
            "safety_arm_evidence_order",
            record,
            "authorization needs a strictly newer scan than its arm proof",
        )
        _require(
            abs(
                data[FIELD["preview_candidate_steering"]]
                - armed_data[FIELD["preview_candidate_steering"]]
            )
            <= (
                APEX_PREVIEW_MAXIMUM_CANDIDATE_DELTA_RAD
                + LIMIT_TOLERANCE
            ),
            report,
            "safety_arm_candidate_continuity",
            record,
            "absolute preview steering changed beyond the bounded policy",
        )

    if previous is None or previous["frame"] + 1 != record["frame"]:
        report["inconclusive_reasons"].append(
            {
                "rule": "authorization_predecessor_missing",
                "frame_sequence": record["frame"],
                "detail": (
                    "the immediately preceding control frame is required to "
                    "prove the two-certificate authorization"
                ),
            }
        )
        return

    prior_data = previous["data"]
    prior_count = _integer_field(
        previous, "preview_confirmation_count"
    )
    _require(
        prior_count == 1,
        report,
        "authorization_predecessor_count",
        record,
        "authorization requires count one on the preceding frame",
    )
    for name in (
        "preview_context",
        "preview_current_certified",
        "preview_evaluated",
        "preview_selected_latest",
        "preview_fixed_gate_passed",
        "preview_relative_gate_passed",
        "preview_benefit_gate_passed",
    ):
        _require(
            _is_flag(prior_data[FIELD[name]], True),
            report,
            "authorization_predecessor_{}".format(name),
            record,
            "preceding certificate requires {} == 1".format(name),
        )
    _require(
        _integer_field(previous, "phase") == ENTRY_PHASE,
        report,
        "authorization_predecessor_phase",
        record,
        "the first certificate must be observed while phase == ENTRY",
    )

    previous_identity = _candidate_identity(previous)
    previous_evidence = _evidence_identity(previous)
    _require(
        identity is not None
        and previous_identity is not None
        and identity == previous_identity,
        report,
        "authorization_candidate_identity_changed",
        record,
        "coarse gap triple, turn sign, or target residual changed between "
        "the adjacent certificates",
    )
    _require(
        evidence is not None
        and previous_evidence is not None
        and all(
            current > prior
            for current, prior in zip(evidence, previous_evidence)
        ),
        report,
        "authorization_evidence_not_strictly_increasing",
        record,
        "frame-adjacent sequence, source stamp, and receipt stamp must all "
        "strictly increase",
    )
    _require(
        abs(
            data[FIELD["preview_candidate_steering"]]
            - prior_data[FIELD["preview_candidate_steering"]]
        )
        <= (
            APEX_PREVIEW_MAXIMUM_CANDIDATE_DELTA_RAD
            + LIMIT_TOLERANCE
        ),
        report,
        "authorization_candidate_steering_discontinuity",
        record,
        "adjacent preview commands exceed bounded candidate continuity",
    )


def _validate_reset(record, report):
    data = record["data"]
    _require(
        _is_flag(data[FIELD["preview_authorized"]], False),
        report,
        "reset_frame_authorized",
        record,
        "negative/recovery/deadline/stale evidence must revoke authorization",
    )
    _require(
        _integer_field(record, "preview_confirmation_count") == 0,
        report,
        "reset_frame_count",
        record,
        "negative/recovery/deadline/stale evidence must clear preview count",
    )


def _validate_adjacent_transition(previous, record, report):
    if previous is None or previous["frame"] + 1 != record["frame"]:
        return
    prior_count = _integer_field(
        previous, "preview_confirmation_count"
    )
    count = _integer_field(record, "preview_confirmation_count")
    if prior_count is None or count is None:
        return
    prior_evidence = _evidence_identity(previous)
    evidence = _evidence_identity(record)
    prior_identity = _candidate_identity(previous)
    identity = _candidate_identity(record)
    both_in_context = bool(
        _is_flag(
            previous["data"][FIELD["preview_context"]], True
        )
        and _is_flag(
            record["data"][FIELD["preview_context"]], True
        )
    )
    if not both_in_context:
        return

    if (
        prior_evidence is not None
        and evidence is not None
        and evidence == prior_evidence
    ):
        _require(
            count <= prior_count,
            report,
            "repeated_evidence_count_growth",
            record,
            "reusing the same scan evidence must not increase preview count",
        )
        _require(
            _is_flag(
                record["data"][FIELD["preview_authorized"]], False
            ),
            report,
            "repeated_evidence_authorized",
            record,
            "reused scan evidence must never authorize an APEX handoff",
        )
    elif (
        prior_count > 0
        and prior_evidence is not None
        and evidence is not None
        and not all(
            current > prior
            for current, prior in zip(evidence, prior_evidence)
        )
    ):
        _require(
            count == 0,
            report,
            "evidence_rollback_retained_credit",
            record,
            "rollback in sequence/source/receipt must clear all credit",
        )
        _require(
            _is_flag(
                record["data"][FIELD["preview_authorized"]], False
            ),
            report,
            "evidence_rollback_authorized",
            record,
            "rolled-back scan evidence cannot authorize",
        )

    if (
        prior_count > 0
        and prior_identity is not None
        and identity is not None
        and identity != prior_identity
    ):
        _require(
            count <= 1,
            report,
            "candidate_change_retained_count",
            record,
            "candidate identity change must restart preview count at one",
        )
        _require(
            _is_flag(
                record["data"][FIELD["preview_authorized"]], False
            ),
            report,
            "candidate_change_authorized",
            record,
            "candidate identity change must not authorize an APEX handoff",
        )
    if (
        prior_count > 0
        and abs(
            record["data"][FIELD["preview_candidate_steering"]]
            - previous["data"][FIELD["preview_candidate_steering"]]
        )
        > (
            APEX_PREVIEW_MAXIMUM_CANDIDATE_DELTA_RAD
            + LIMIT_TOLERANCE
        )
    ):
        _require(
            count <= 1,
            report,
            "candidate_steering_change_retained_credit",
            record,
            "steering discontinuity must restart preview credit",
        )
        _require(
            _is_flag(
                record["data"][FIELD["preview_authorized"]], False
            ),
            report,
            "candidate_steering_change_authorized",
            record,
            "steering discontinuity cannot authorize",
        )


def _neutral_hold_key(record):
    """Return the candidate/evidence key for retained neutral credit."""

    data = record["data"]
    count = _integer_field(record, "preview_confirmation_count")
    if (
        count is None
        or count <= 0
        or not _is_flag(data[FIELD["preview_context"]], True)
        or not _is_flag(
            data[FIELD["preview_current_certified"]], True
        )
        or not _is_flag(data[FIELD["preview_authorized"]], False)
    ):
        return None
    identity = _candidate_identity(record)
    evidence = _evidence_identity(record)
    if identity is None or evidence is None:
        return None
    return identity, evidence


def _advance_neutral_hold(previous, record, prior_key, hold_frames, report):
    """Reconstruct the one-frame same-evidence scheduling hold.

    The first count-positive frame establishes certificate credit.  One
    immediately adjacent frame may retain that credit when the latest-only
    scan has not advanced yet.  A second duplicate must have cleared credit;
    retaining a positive count for it is a semantic violation.
    """

    current_key = _neutral_hold_key(record)
    consecutive = bool(
        previous is not None
        and previous["frame"] + 1 == record["frame"]
    )
    if (
        current_key is not None
        and consecutive
        and current_key == prior_key
    ):
        hold_frames += 1
    else:
        hold_frames = 0
    if hold_frames > 1:
        report["violations"].append(
            _finding(
                "neutral_hold_limit_exceeded",
                record,
                "the same candidate/current certificate retained positive "
                "credit for more than one neutral control frame",
            )
        )
    report["maximum_neutral_hold_frames"] = max(
        report["maximum_neutral_hold_frames"],
        hold_frames,
    )
    return current_key, hold_frames


def audit_state_samples(samples, bag_path=None, evidence=None):
    """Audit already-deserialized state samples without requiring ROS."""

    report = _empty_report(bag_path)
    if evidence:
        report["evidence"] = dict(evidence)
    samples = tuple(samples)
    report["message_count"] = len(samples)
    if not samples:
        report["inconclusive_reasons"].append(
            {
                "rule": "state_topic_empty",
                "detail": "required state topic contains no messages",
            }
        )
        return _finish_report(report)

    records = []
    for index, sample in enumerate(samples):
        record = _normalise_sample(sample, index, report)
        if record is not None:
            records.append(record)
    if not records:
        return _finish_report(report)

    report["first_frame_sequence"] = records[0]["frame"]
    report["last_frame_sequence"] = records[-1]["frame"]
    records_by_frame = {
        record["frame"]: record
        for record in records
    }
    if records[0]["frame"] != 1:
        report["inconclusive_reasons"].append(
            {
                "rule": "initial_frames_missing",
                "first_observed_frame_sequence": records[0]["frame"],
                "detail": "the state sequence does not start at frame 1",
            }
        )
    for previous, current in zip(records, records[1:]):
        if current["frame"] == previous["frame"] + 1:
            continue
        if current["frame"] > previous["frame"] + 1:
            report["inconclusive_reasons"].append(
                {
                    "rule": "control_frames_missing",
                    "after_frame_sequence": previous["frame"],
                    "before_frame_sequence": current["frame"],
                    "detail": "one or more control state frames are absent",
                }
            )
        else:
            report["violations"].append(
                _finding(
                    "frame_sequence_not_strictly_increasing",
                    current,
                    "frame sequence is duplicated, reset, or out of order",
                )
            )

    reason_counts = Counter()
    authorizations = []
    previous = None
    prior_neutral_key = None
    neutral_hold_frames = 0
    armed_record = None
    for record in records:
        data = record["data"]
        reason = _integer_field(record, "reason")
        if reason is None:
            report["violations"].append(
                _finding(
                    "reason_code_integer",
                    record,
                    "reason code must be an integer",
                )
            )
        else:
            reason_counts[str(reason)] += 1

        for name in (
            "route_active",
            "parent_candidate_valid",
            "parent_recovery_active",
            "candidate_certified",
        ) + PREVIEW_FLAGS + ONSET_FLAGS:
            if not (
                _is_flag(data[FIELD[name]], False)
                or _is_flag(data[FIELD[name]], True)
            ):
                report["violations"].append(
                    _finding(
                        "binary_{}".format(name),
                        record,
                        "{} must be exactly 0 or 1".format(name),
                    )
                )

        _validate_count_credit(record, previous, report)
        _validate_onset_state(record, report)
        _validate_adjacent_transition(previous, record, report)
        (
            prior_neutral_key,
            neutral_hold_frames,
        ) = _advance_neutral_hold(
            previous,
            record,
            prior_neutral_key,
            neutral_hold_frames,
            report,
        )

        authorized = _is_flag(
            data[FIELD["preview_authorized"]], True
        )
        if authorized:
            record["onset_arm_record"] = armed_record
            authorizations.append(record)
            _validate_authorized(
                record,
                previous,
                armed_record,
                records_by_frame,
                report,
            )

        reset_required = bool(
            reason in RESET_REASONS
            or _is_flag(
                data[FIELD["parent_candidate_valid"]], False
            )
            or _is_flag(
                data[FIELD["parent_recovery_active"]], True
            )
            or data[FIELD["compute_ms"]]
            > COMPUTE_BUDGET_MS + LIMIT_TOLERANCE
            or data[FIELD["scan_age_ms"]]
            > MAXIMUM_HANDOFF_AGE_MS + LIMIT_TOLERANCE
        )
        if reset_required:
            _validate_reset(record, report)
        count = _integer_field(record, "preview_confirmation_count")
        current_key = _neutral_hold_key(record)
        if count == 1 and current_key is not None:
            armed_key = (
                _neutral_hold_key(armed_record)
                if armed_record is not None
                else None
            )
            if current_key != armed_key:
                armed_record = record
        elif count != 1:
            armed_record = None
        previous = record

    report["reason_counts"] = dict(sorted(reason_counts.items()))
    report["authorization_frame_count"] = len(authorizations)
    report["authorization_chain_count"] = len(authorizations)
    for record in authorizations:
        identity = _candidate_identity(record)
        evidence_identity = _evidence_identity(record)
        safety_arm = record.get("onset_arm_record")
        onset_source_frame = _integer_field(
            record, "onset_source_frame"
        )
        onset_crossing_frame = _integer_field(
            record, "onset_crossing_frame"
        )
        onset_source = records_by_frame.get(onset_source_frame)
        onset_crossing = records_by_frame.get(onset_crossing_frame)
        report["authorizations"].append(
            {
                "frame_sequence": record["frame"],
                "candidate_identity": (
                    list(identity) if identity is not None else None
                ),
                "evidence_identity": (
                    list(evidence_identity)
                    if evidence_identity is not None
                    else None
                ),
                "compute_ms": record["data"][FIELD["compute_ms"]],
                "handoff_age_ms": record["data"][FIELD["scan_age_ms"]],
                "preview_handoff_age_ms": record["data"][
                    FIELD["preview_handoff_age_ms"]
                ],
                "preview_base_clearance_m": record["data"][
                    FIELD["preview_base_clearance_m"]
                ],
                "preview_selected_clearance_m": record["data"][
                    FIELD["preview_selected_clearance_m"]
                ],
                "preview_required_clearance_m": record["data"][
                    FIELD["preview_required_clearance_m"]
                ],
                "preview_continuation_confined": _is_flag(
                    record["data"][
                        FIELD["preview_continuation_confined"]
                    ],
                    True,
                ),
                "onset_magnitude_rad": record["data"][
                    FIELD["filtered_magnitude"]
                ],
                "onset_slope_radps": record["data"][
                    FIELD["magnitude_slope"]
                ],
                "onset_arm_frame_sequence": (
                    onset_source_frame
                ),
                "onset_arm_magnitude_rad": (
                    onset_source["data"][FIELD["filtered_magnitude"]]
                    if onset_source is not None
                    else None
                ),
                "onset_arm_slope_radps": (
                    onset_source["data"][FIELD["magnitude_slope"]]
                    if onset_source is not None
                    else None
                ),
                "onset_crossing_frame_sequence": (
                    onset_crossing_frame
                ),
                "onset_crossing_magnitude_rad": (
                    onset_crossing["data"][FIELD["filtered_magnitude"]]
                    if onset_crossing is not None
                    else None
                ),
                "onset_crossing_secant_slope_radps": record["data"][
                    FIELD["onset_crossing_slope"]
                ],
                "safety_arm_frame_sequence": (
                    safety_arm["frame"]
                    if safety_arm is not None
                    else None
                ),
                "safety_arm_preview_handoff_age_ms": (
                    safety_arm["data"][
                        FIELD["preview_handoff_age_ms"]
                    ]
                    if safety_arm is not None
                    else None
                ),
            }
        )
    if authorizations:
        report["maximum_authorized_compute_ms"] = max(
            record["data"][FIELD["compute_ms"]]
            for record in authorizations
        )
        report["maximum_authorized_handoff_age_ms"] = max(
            record["data"][FIELD["scan_age_ms"]]
            for record in authorizations
        )
        report["maximum_authorized_preview_handoff_age_ms"] = max(
            record["data"][FIELD["preview_handoff_age_ms"]]
            for record in authorizations
        )
    elif not report["violations"]:
        report["inconclusive_reasons"].append(
            {
                "rule": "no_apex_preview_authorization_observed",
                "detail": (
                    "no final APEX-preview authorization exists, so the "
                    "handoff semantics cannot be demonstrated"
                ),
            }
        )

    return _finish_report(report)


def audit_bag(bag_path):
    """Read and audit one completed bag."""

    try:
        samples, evidence = read_state_samples(bag_path)
    except (EvidenceUnavailable, OSError, sqlite3.Error) as error:
        report = _empty_report(Path(bag_path).expanduser())
        report["inconclusive_reasons"].append(
            {
                "rule": "bag_evidence_unavailable",
                "detail": str(error),
            }
        )
        return _finish_report(report)
    return audit_state_samples(
        samples,
        bag_path=Path(bag_path).expanduser().resolve(),
        evidence=evidence,
    )


def _write_json_exclusive(path, payload):
    output = Path(path).expanduser()
    if not output.parent.is_dir():
        raise OSError(
            "output parent directory does not exist: {}".format(
                output.parent
            )
        )
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed schema-16 semantic audit of the v9 APEX-preview "
            "ROS bag state topic"
        )
    )
    parser.add_argument("bag", help="completed ROS 2 bag directory")
    parser.add_argument(
        "--output",
        help="optional new JSON file; an existing file is never overwritten",
    )
    arguments = parser.parse_args(argv)

    report = audit_bag(arguments.bag)
    if arguments.output:
        report["output_path"] = str(
            Path(arguments.output).expanduser().resolve()
        )
    payload = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    if arguments.output:
        try:
            _write_json_exclusive(arguments.output, payload)
        except OSError as error:
            report["inconclusive_reasons"].append(
                {
                    "rule": "json_output_unavailable",
                    "detail": str(error),
                }
            )
            _finish_report(report)
            payload = json.dumps(
                report,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
    print(payload)
    return exit_code_for(report)


if __name__ == "__main__":
    raise SystemExit(main())
