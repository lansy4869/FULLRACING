#!/usr/bin/env python3
"""Fail-closed semantic audit for the v9 straight-stitch state topic.

The auditor opens a completed ROS 2 SQLite bag read-only.  It does not play
the bag, publish ROS messages, or modify the controller.  A passing report
requires schema-13, 97-field state messages from frame one onward and at
least one causally witnessed straight-stitch authorization.

Exit status:

* 0: pass
* 1: a complete observed state sequence contains a semantic violation
* 2: inconclusive because required evidence is absent or incomplete
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3

import yaml


STATE_TOPIC = "/mapless_rh/local_time_gain_state"
STATE_TYPE = "std_msgs/msg/Float32MultiArray"
EXPECTED_SCHEMA = 13.0
EXPECTED_FIELD_COUNT = 97

COMPUTE_BUDGET_MS = 5.0
MAXIMUM_HANDOFF_AGE_MS = 50.0
LIMIT_TOLERANCE = 1.0e-4
STEERING_TOLERANCE_RAD = 1.0e-5
STAMP_SPLIT_MS = 1_000_000

REASON_COMPUTE_DEADLINE = 12
REASON_PARENT_NEGATIVE = 13
REASON_PARENT_RECOVERY = 14
REASON_STRAIGHT_AWAITING_CONFIRMATION = 25
REASON_STRAIGHT_COMMITTED = 26
REASON_SCAN_STALE_AT_HANDOFF = 27

# These indices are the public schema documented and published by
# mapless_rh_local_time_gain_node.py.  Keeping the names here makes the audit
# independent of the live controller implementation.
FIELD = {
    "schema": 0,
    "frame_sequence": 1,
    "reason": 4,
    "base_steering": 5,
    "final_steering": 8,
    "candidate_id": 9,
    "confirmation_count": 12,
    "route_active": 13,
    "scan_age_ms": 21,
    "compute_ms": 22,
    "parent_candidate_valid": 24,
    "parent_recovery_active": 25,
    "candidate_certified": 34,
    "straight_context": 64,
    "straight_certified": 65,
    "straight_confirmation_count": 66,
    "straight_active": 67,
    "evidence_sequence": 68,
    "gap_start": 69,
    "gap_end": 70,
    "selected_latest": 71,
    "source_stamp_high_ms": 72,
    "source_stamp_low_ms": 73,
    "receipt_stamp_high_ms": 74,
    "receipt_stamp_low_ms": 75,
    "open_scan_count": 76,
    "open_current": 77,
}


class EvidenceUnavailable(RuntimeError):
    """Raised when a bag cannot prove a complete state sequence."""


@dataclass(frozen=True)
class StateSample:
    timestamp_ns: int
    data: tuple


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


def _finding(rule, message_index, frame_sequence, detail):
    finding = {
        "rule": str(rule),
        "message_index": int(message_index),
        "detail": str(detail),
    }
    if frame_sequence is not None:
        finding["frame_sequence"] = int(frame_sequence)
    return finding


def _empty_report(bag_path=None):
    return {
        "audit": "mapless_rh_v9_straight_stitch_semantics",
        "bag_path": str(bag_path) if bag_path is not None else None,
        "topic": STATE_TOPIC,
        "topic_type": STATE_TYPE,
        "expected_schema": EXPECTED_SCHEMA,
        "expected_field_count": EXPECTED_FIELD_COUNT,
        "limits": {
            "compute_budget_ms": COMPUTE_BUDGET_MS,
            "maximum_handoff_age_ms": MAXIMUM_HANDOFF_AGE_MS,
            "limit_tolerance": LIMIT_TOLERANCE,
            "steering_tolerance_rad": STEERING_TOLERANCE_RAD,
        },
        "status": "inconclusive",
        "message_count": 0,
        "first_frame_sequence": None,
        "last_frame_sequence": None,
        "active_frame_count": 0,
        "active_chain_count": 0,
        "active_chains": [],
        "reason_counts": {},
        "maximum_active_compute_ms": None,
        "maximum_active_handoff_age_ms": None,
        "violations": [],
        "inconclusive_reasons": [],
    }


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
    try:
        raw = tuple(sample.data)
    except (AttributeError, TypeError):
        report["violations"].append(
            _finding(
                "state_message_not_a_sequence",
                index,
                None,
                "state message data cannot be read as a sequence",
            )
        )
        return None
    if len(raw) != EXPECTED_FIELD_COUNT:
        report["violations"].append(
            _finding(
                "state_field_count",
                index,
                None,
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
                index,
                None,
                "one or more state fields are not numeric",
            )
        )
        return None
    if not all(math.isfinite(value) for value in data):
        report["violations"].append(
            _finding(
                "state_field_finite",
                index,
                None,
                "all {} state fields must be finite".format(
                    EXPECTED_FIELD_COUNT
                ),
            )
        )
        return None
    frame_value = data[FIELD["frame_sequence"]]
    frame = int(frame_value) if _is_integer(frame_value) else None
    if data[FIELD["schema"]] != EXPECTED_SCHEMA:
        report["violations"].append(
            _finding(
                "state_schema",
                index,
                frame,
                "expected schema {}, observed {}".format(
                    EXPECTED_SCHEMA, data[FIELD["schema"]]
                ),
            )
        )
    if frame is None or frame < 1:
        report["violations"].append(
            _finding(
                "frame_sequence_integer",
                index,
                None,
                "frame sequence must be a positive integer",
            )
        )
        return None
    return {
        "message_index": int(index),
        "timestamp_ns": int(sample.timestamp_ns),
        "frame": frame,
        "data": data,
    }


def _require(
    condition,
    report,
    rule,
    record,
    detail,
):
    if not condition:
        report["violations"].append(
            _finding(
                rule,
                record["message_index"],
                record["frame"],
                detail,
            )
        )


def _validate_active_frame(record, report):
    data = record["data"]
    _require(
        _is_integer(data[FIELD["candidate_id"]])
        and int(data[FIELD["candidate_id"]]) == 3,
        report,
        "active_candidate_id",
        record,
        "straight active requires candidate_id == 3",
    )
    _require(
        _is_flag(data[FIELD["straight_context"]], True),
        report,
        "active_straight_context",
        record,
        "straight active requires current straight context",
    )
    _require(
        _is_flag(data[FIELD["straight_certified"]], True),
        report,
        "active_current_certificate",
        record,
        "straight active requires a current certificate",
    )
    count = data[FIELD["straight_confirmation_count"]]
    _require(
        _is_integer(count) and int(count) >= 2,
        report,
        "active_confirmation_count",
        record,
        "straight active requires at least two confirmations",
    )
    _require(
        0.0
        <= data[FIELD["compute_ms"]]
        <= COMPUTE_BUDGET_MS + LIMIT_TOLERANCE,
        report,
        "active_compute_budget",
        record,
        "straight active compute time must be <= {:.3f} ms".format(
            COMPUTE_BUDGET_MS
        ),
    )
    _require(
        0.0
        <= data[FIELD["scan_age_ms"]]
        <= MAXIMUM_HANDOFF_AGE_MS + LIMIT_TOLERANCE,
        report,
        "active_handoff_age",
        record,
        "straight active handoff age must be <= {:.3f} ms".format(
            MAXIMUM_HANDOFF_AGE_MS
        ),
    )
    _require(
        _approximately_equal(data[FIELD["final_steering"]], 0.0),
        report,
        "active_final_steering",
        record,
        "straight active final steering must be approximately zero",
    )
    _require(
        _is_integer(data[FIELD["open_scan_count"]])
        and int(data[FIELD["open_scan_count"]]) >= 3,
        report,
        "active_open_scan_count",
        record,
        "straight active requires at least three distinct open-scan proofs",
    )
    _require(
        _is_flag(data[FIELD["open_current"]], True),
        report,
        "active_open_current",
        record,
        "straight active requires the current scan to pass the open-straight "
        "predicate",
    )
    _require(
        _is_flag(data[FIELD["route_active"]], True),
        report,
        "active_route_flag",
        record,
        "straight active requires the generic route-active flag",
    )
    _require(
        _is_flag(data[FIELD["candidate_certified"]], True),
        report,
        "active_generic_certificate",
        record,
        "straight active requires the generic certificate flag",
    )
    reason = data[FIELD["reason"]]
    _require(
        _is_integer(reason) and int(reason) == REASON_STRAIGHT_COMMITTED,
        report,
        "active_reason",
        record,
        "straight active requires straight_stitch_committed reason 26",
    )
    evidence_sequence = data[FIELD["evidence_sequence"]]
    _require(
        _is_integer(evidence_sequence) and int(evidence_sequence) > 0,
        report,
        "active_evidence_sequence",
        record,
        "straight active requires a positive integer evidence sequence",
    )
    gap_start = data[FIELD["gap_start"]]
    gap_end = data[FIELD["gap_end"]]
    _require(
        _is_integer(gap_start)
        and _is_integer(gap_end)
        and int(gap_start) <= 90 <= int(gap_end),
        report,
        "active_exact_gap",
        record,
        "straight active exact parent gap must contain forward bin 90",
    )
    _require(
        _split_stamp_ms(
            data, "source_stamp_high_ms", "source_stamp_low_ms"
        )
        is not None,
        report,
        "active_source_stamp",
        record,
        "straight active requires a valid positive split source timestamp",
    )
    _require(
        _split_stamp_ms(
            data, "receipt_stamp_high_ms", "receipt_stamp_low_ms"
        )
        is not None,
        report,
        "active_receipt_stamp",
        record,
        "straight active requires a valid positive split receipt timestamp",
    )


def _validate_active_predecessor(record, previous, report):
    if previous is None or previous["frame"] + 1 != record["frame"]:
        report["inconclusive_reasons"].append(
            {
                "rule": "active_predecessor_missing",
                "frame_sequence": record["frame"],
                "detail": (
                    "cannot prove two-current-certificate lineage because "
                    "the immediately preceding frame is absent"
                ),
            }
        )
        return

    data = record["data"]
    prior = previous["data"]
    _require(
        _is_integer(prior[FIELD["candidate_id"]])
        and int(prior[FIELD["candidate_id"]]) == 3
        and _is_flag(prior[FIELD["straight_context"]], True)
        and _is_flag(prior[FIELD["straight_certified"]], True)
        and _is_flag(prior[FIELD["open_current"]], True)
        and _is_integer(prior[FIELD["open_scan_count"]])
        and int(prior[FIELD["open_scan_count"]]) >= 3,
        report,
        "active_predecessor_certificate",
        record,
        "active frame requires a candidate-3 current certificate with "
        "three-scan open proof on the immediately preceding frame",
    )
    prior_count = prior[FIELD["straight_confirmation_count"]]
    prior_active = _is_flag(prior[FIELD["straight_active"]], True)
    if prior_active:
        _require(
            _is_integer(prior_count) and int(prior_count) >= 2,
            report,
            "active_chain_prior_count",
            record,
            "an active predecessor must retain confirmation count >= 2",
        )
    else:
        _require(
            _is_integer(prior_count)
            and int(prior_count) == 1
            and _is_integer(prior[FIELD["reason"]])
            and int(prior[FIELD["reason"]])
            == REASON_STRAIGHT_AWAITING_CONFIRMATION,
            report,
            "active_first_confirmation",
            record,
            "the first active frame requires an immediately preceding "
            "awaiting-confirmation frame with count 1",
        )

    current_gap = (
        data[FIELD["gap_start"]],
        data[FIELD["gap_end"]],
    )
    previous_gap = (
        prior[FIELD["gap_start"]],
        prior[FIELD["gap_end"]],
    )
    _require(
        current_gap == previous_gap,
        report,
        "active_chain_exact_gap_changed",
        record,
        "exact parent-gap boundaries changed across the authorization chain",
    )

    current_sequence = data[FIELD["evidence_sequence"]]
    previous_sequence = prior[FIELD["evidence_sequence"]]
    _require(
        _is_integer(current_sequence)
        and _is_integer(previous_sequence)
        and int(current_sequence) > int(previous_sequence),
        report,
        "active_chain_evidence_not_increasing",
        record,
        "scan evidence sequence must strictly increase across the "
        "authorization chain",
    )

    current_source = _split_stamp_ms(
        data, "source_stamp_high_ms", "source_stamp_low_ms"
    )
    previous_source = _split_stamp_ms(
        prior, "source_stamp_high_ms", "source_stamp_low_ms"
    )
    _require(
        current_source is not None
        and previous_source is not None
        and current_source > previous_source,
        report,
        "active_chain_source_stamp_not_increasing",
        record,
        "source timestamp must strictly increase across current certificates",
    )
    current_receipt = _split_stamp_ms(
        data, "receipt_stamp_high_ms", "receipt_stamp_low_ms"
    )
    previous_receipt = _split_stamp_ms(
        prior, "receipt_stamp_high_ms", "receipt_stamp_low_ms"
    )
    _require(
        current_receipt is not None
        and previous_receipt is not None
        and current_receipt > previous_receipt,
        report,
        "active_chain_receipt_stamp_not_increasing",
        record,
        "receipt timestamp must strictly increase across current certificates",
    )


def _validate_revocation_frame(record, report):
    data = record["data"]
    reason = int(data[FIELD["reason"]])
    _require(
        _is_flag(data[FIELD["straight_active"]], False),
        report,
        "negative_straight_active",
        record,
        "parent negative/recovery evidence must clear straight active",
    )
    _require(
        _is_integer(data[FIELD["straight_confirmation_count"]])
        and int(data[FIELD["straight_confirmation_count"]]) == 0,
        report,
        "negative_confirmation_count",
        record,
        "parent negative/recovery evidence must clear confirmation count",
    )
    _require(
        _is_integer(data[FIELD["confirmation_count"]])
        and int(data[FIELD["confirmation_count"]]) == 0,
        report,
        "negative_generic_confirmation_count",
        record,
        "parent negative/recovery evidence must clear generic confirmation "
        "count",
    )
    _require(
        _is_flag(data[FIELD["route_active"]], False),
        report,
        "negative_route_active",
        record,
        "parent negative/recovery evidence must clear route active",
    )
    _require(
        _approximately_equal(
            data[FIELD["final_steering"]],
            data[FIELD["base_steering"]],
        ),
        report,
        "negative_fallback_to_base",
        record,
        "parent negative/recovery evidence must publish inherited "
        "base steering",
    )
    if reason == REASON_PARENT_NEGATIVE:
        _require(
            _is_flag(data[FIELD["parent_candidate_valid"]], False),
            report,
            "parent_negative_flag",
            record,
            "parent_negative reason requires parent_candidate_valid == 0",
        )
    if reason == REASON_PARENT_RECOVERY:
        _require(
            _is_flag(data[FIELD["parent_recovery_active"]], True),
            report,
            "parent_recovery_flag",
            record,
            "parent_recovery reason requires parent_recovery_active == 1",
        )


def _validate_deadline_or_stale_frame(record, report):
    data = record["data"]
    _require(
        _is_flag(data[FIELD["straight_active"]], False),
        report,
        "late_straight_active",
        record,
        "deadline/stale evidence must not authorize straight stitch",
    )
    _require(
        _is_flag(data[FIELD["route_active"]], False),
        report,
        "late_route_active",
        record,
        "deadline/stale evidence must clear generic route active",
    )
    _require(
        _is_integer(data[FIELD["straight_confirmation_count"]])
        and int(data[FIELD["straight_confirmation_count"]]) == 0,
        report,
        "late_confirmation_count",
        record,
        "deadline/stale evidence must clear straight confirmation count",
    )


def _validate_active_open_lineage(record_index, records, report):
    """Prove three distinct increasing source stamps without trusting count."""

    record = records[record_index]
    distinct_sources_reverse = []
    next_frame = record["frame"]
    last_source = None
    for index in range(record_index, -1, -1):
        candidate = records[index]
        if candidate["frame"] != next_frame:
            report["inconclusive_reasons"].append(
                {
                    "rule": "open_proof_frame_missing",
                    "frame_sequence": record["frame"],
                    "detail": (
                        "cannot reconstruct the three-scan open proof across "
                        "a missing control frame"
                    ),
                }
            )
            return
        next_frame -= 1
        data = candidate["data"]
        reason = data[FIELD["reason"]]
        if (
            index != record_index
            and _is_integer(reason)
            and int(reason)
            in (REASON_PARENT_NEGATIVE, REASON_PARENT_RECOVERY)
        ):
            break
        if not _is_flag(data[FIELD["open_current"]], True):
            break
        source_stamp = _split_stamp_ms(
            data, "source_stamp_high_ms", "source_stamp_low_ms"
        )
        if source_stamp is None:
            report["violations"].append(
                _finding(
                    "open_proof_source_stamp",
                    candidate["message_index"],
                    candidate["frame"],
                    "open-scan proof requires a valid positive source stamp",
                )
            )
            return
        if last_source is None:
            distinct_sources_reverse.append(source_stamp)
            last_source = source_stamp
        elif source_stamp == last_source:
            continue
        elif source_stamp < last_source:
            distinct_sources_reverse.append(source_stamp)
            last_source = source_stamp
        else:
            report["violations"].append(
                _finding(
                    "open_proof_source_not_increasing",
                    candidate["message_index"],
                    candidate["frame"],
                    "distinct open-scan source stamps do not increase in "
                    "forward control order",
                )
            )
            return
        if len(distinct_sources_reverse) >= 3:
            return

    report["violations"].append(
        _finding(
            "active_open_lineage",
            record["message_index"],
            record["frame"],
            "straight active lacks three observed distinct open-scan source "
            "stamps since the latest reset or negative evidence",
        )
    )


def _active_chains(records):
    chains = []
    current = None
    for record_index, record in enumerate(records):
        active = _is_flag(
            record["data"][FIELD["straight_active"]], True
        )
        if active:
            if (
                current is None
                or record["frame"] != current["end_frame_sequence"] + 1
            ):
                current = {
                    "start_frame_sequence": record["frame"],
                    "end_frame_sequence": record["frame"],
                    "frame_count": 1,
                    "gap_start": int(
                        record["data"][FIELD["gap_start"]]
                    ),
                    "gap_end": int(record["data"][FIELD["gap_end"]]),
                    "first_evidence_sequence": int(
                        record["data"][FIELD["evidence_sequence"]]
                    ),
                    "last_evidence_sequence": int(
                        record["data"][FIELD["evidence_sequence"]]
                    ),
                }
                chains.append(current)
            else:
                current["end_frame_sequence"] = record["frame"]
                current["frame_count"] += 1
                current["last_evidence_sequence"] = int(
                    record["data"][FIELD["evidence_sequence"]]
                )
        else:
            current = None
    return chains


def audit_state_samples(samples, bag_path=None, evidence=None):
    """Audit already-deserialized schema messages.

    This pure entry point is intentionally ROS-independent so the semantics
    can be regression-tested with synthetic state rows.
    """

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
                    "missing_frame_count": (
                        current["frame"] - previous["frame"] - 1
                    ),
                    "detail": "one or more control state frames are absent",
                }
            )
        else:
            report["violations"].append(
                _finding(
                    "frame_sequence_not_strictly_increasing",
                    current["message_index"],
                    current["frame"],
                    "frame sequence is duplicated, reset, or out of order",
                )
            )

    reason_counts = Counter()
    active_records = []
    previous = None
    for record_index, record in enumerate(records):
        data = record["data"]
        reason_value = data[FIELD["reason"]]
        if _is_integer(reason_value):
            reason = int(reason_value)
            reason_counts[str(reason)] += 1
        else:
            reason = None
            report["violations"].append(
                _finding(
                    "reason_code_integer",
                    record["message_index"],
                    record["frame"],
                    "reason code must be an integer",
                )
            )

        for name in (
            "route_active",
            "parent_candidate_valid",
            "parent_recovery_active",
            "candidate_certified",
            "straight_context",
            "straight_certified",
            "straight_active",
            "selected_latest",
            "open_current",
        ):
            if not (
                _is_flag(data[FIELD[name]], False)
                or _is_flag(data[FIELD[name]], True)
            ):
                report["violations"].append(
                    _finding(
                        "binary_{}".format(name),
                        record["message_index"],
                        record["frame"],
                        "{} must be exactly 0 or 1".format(name),
                    )
                )

        straight_active = _is_flag(
            data[FIELD["straight_active"]], True
        )
        if straight_active:
            active_records.append(record)
            _validate_active_frame(record, report)
            _validate_active_predecessor(record, previous, report)
            _validate_active_open_lineage(
                record_index, records, report
            )
        if reason in (
            REASON_PARENT_NEGATIVE,
            REASON_PARENT_RECOVERY,
        ):
            _validate_revocation_frame(record, report)
        if reason in (
            REASON_COMPUTE_DEADLINE,
            REASON_SCAN_STALE_AT_HANDOFF,
        ):
            _validate_deadline_or_stale_frame(record, report)
        previous = record

    report["reason_counts"] = dict(sorted(reason_counts.items()))
    report["active_frame_count"] = len(active_records)
    if not active_records and not report["violations"]:
        report["inconclusive_reasons"].append(
            {
                "rule": "no_straight_authorization_observed",
                "detail": (
                    "no straight-stitch active frame exists, so authorization "
                    "semantics cannot be demonstrated"
                ),
            }
        )
    if active_records:
        report["maximum_active_compute_ms"] = max(
            record["data"][FIELD["compute_ms"]]
            for record in active_records
        )
        report["maximum_active_handoff_age_ms"] = max(
            record["data"][FIELD["scan_age_ms"]]
            for record in active_records
        )
        report["active_chains"] = _active_chains(active_records)
        report["active_chain_count"] = len(report["active_chains"])

    return _finish_report(report)


def _mapping(value, label):
    if not isinstance(value, dict):
        raise EvidenceUnavailable("{} must be a mapping".format(label))
    return value


def _positive_integer(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise EvidenceUnavailable(
            "{} must be a positive integer".format(label)
        )
    return int(value)


def _metadata_contract(root):
    metadata_path = root / "metadata.yaml"
    if not metadata_path.is_file():
        raise EvidenceUnavailable("metadata.yaml is missing")
    try:
        document = yaml.safe_load(metadata_path.read_text())
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise EvidenceUnavailable(
            "metadata.yaml cannot be read: {}".format(error)
        )
    document = _mapping(document, "metadata document")
    info = _mapping(
        document.get("rosbag2_bagfile_information"),
        "rosbag2_bagfile_information",
    )
    if info.get("storage_identifier") != "sqlite3":
        raise EvidenceUnavailable("storage_identifier must be sqlite3")

    relative_paths = info.get("relative_file_paths")
    if not isinstance(relative_paths, list) or not relative_paths:
        raise EvidenceUnavailable(
            "relative_file_paths must list SQLite storage files"
        )
    storage_files = []
    for value in relative_paths:
        candidate = Path(value) if isinstance(value, str) else Path("")
        if (
            not isinstance(value, str)
            or not value
            or candidate.is_absolute()
            or candidate.suffix != ".db3"
            or ".." in candidate.parts
        ):
            raise EvidenceUnavailable(
                "relative_file_paths contains an unsafe storage path"
            )
        storage_files.append(value)
    if len(storage_files) != len(set(storage_files)):
        raise EvidenceUnavailable(
            "relative_file_paths contains duplicate storage files"
        )

    entries = info.get("topics_with_message_count")
    if not isinstance(entries, list):
        raise EvidenceUnavailable(
            "topics_with_message_count must be a list"
        )
    matches = []
    for index, raw_entry in enumerate(entries):
        entry = _mapping(
            raw_entry, "topic entry {}".format(index)
        )
        metadata = _mapping(
            entry.get("topic_metadata"),
            "topic_metadata entry {}".format(index),
        )
        if metadata.get("name") == STATE_TOPIC:
            matches.append((metadata, entry))
    if not matches:
        raise EvidenceUnavailable(
            "required topic {} is missing from metadata".format(STATE_TOPIC)
        )
    if len(matches) != 1:
        raise EvidenceUnavailable(
            "required topic {} is duplicated in metadata".format(STATE_TOPIC)
        )
    topic, entry = matches[0]
    if topic.get("type") != STATE_TYPE:
        raise EvidenceUnavailable(
            "required topic type mismatch: expected {}, observed {}".format(
                STATE_TYPE, topic.get("type")
            )
        )
    if topic.get("serialization_format") != "cdr":
        raise EvidenceUnavailable(
            "required topic serialization format must be cdr"
        )
    state_count = _positive_integer(
        entry.get("message_count"), "state topic metadata count"
    )
    return tuple(storage_files), state_count


def _require_sql_schema(connection, storage_name):
    try:
        topic_columns = {
            str(row[1])
            for row in connection.execute(
                "PRAGMA table_info(topics)"
            ).fetchall()
        }
        message_columns = {
            str(row[1])
            for row in connection.execute(
                "PRAGMA table_info(messages)"
            ).fetchall()
        }
    except sqlite3.Error as error:
        raise EvidenceUnavailable(
            "cannot inspect SQLite schema in {}: {}".format(
                storage_name, error
            )
        )
    if not {
        "id",
        "name",
        "type",
        "serialization_format",
    }.issubset(topic_columns):
        raise EvidenceUnavailable(
            "SQLite topics schema is incomplete in {}".format(storage_name)
        )
    if not {"id", "topic_id", "timestamp", "data"}.issubset(
        message_columns
    ):
        raise EvidenceUnavailable(
            "SQLite messages schema is incomplete in {}".format(storage_name)
        )


def _read_serialized_state(root, relative_paths):
    serialized = []
    for storage_index, relative_path in enumerate(relative_paths):
        storage_path = root / relative_path
        if not storage_path.is_file():
            raise EvidenceUnavailable(
                "storage file {} is missing".format(relative_path)
            )
        try:
            if storage_path.stat().st_size <= 0:
                raise EvidenceUnavailable(
                    "storage file {} is empty".format(relative_path)
                )
            connection = sqlite3.connect(
                "{}?mode=ro&immutable=1".format(
                    storage_path.resolve().as_uri()
                ),
                uri=True,
            )
        except (OSError, sqlite3.Error) as error:
            raise EvidenceUnavailable(
                "cannot open storage file {} read-only: {}".format(
                    relative_path, error
                )
            )
        try:
            try:
                integrity = connection.execute(
                    "PRAGMA quick_check"
                ).fetchall()
            except sqlite3.Error as error:
                raise EvidenceUnavailable(
                    "SQLite integrity check failed for {}: {}".format(
                        relative_path, error
                    )
                )
            if integrity != [("ok",)]:
                raise EvidenceUnavailable(
                    "SQLite integrity check failed for {}".format(
                        relative_path
                    )
                )
            _require_sql_schema(connection, relative_path)
            try:
                topic_rows = connection.execute(
                    "SELECT id, type, serialization_format FROM topics "
                    "WHERE name = ?",
                    (STATE_TOPIC,),
                ).fetchall()
            except sqlite3.Error as error:
                raise EvidenceUnavailable(
                    "cannot query topics in {}: {}".format(
                        relative_path, error
                    )
                )
            if len(topic_rows) > 1:
                raise EvidenceUnavailable(
                    "required topic is duplicated in {}".format(
                        relative_path
                    )
                )
            if not topic_rows:
                continue
            topic_id, type_name, serialization_format = topic_rows[0]
            if type_name != STATE_TYPE or serialization_format != "cdr":
                raise EvidenceUnavailable(
                    "required topic SQLite contract mismatch in {}".format(
                        relative_path
                    )
                )
            try:
                rows = connection.execute(
                    "SELECT id, timestamp, data FROM messages "
                    "WHERE topic_id = ? ORDER BY timestamp, id",
                    (topic_id,),
                ).fetchall()
            except sqlite3.Error as error:
                raise EvidenceUnavailable(
                    "cannot query state messages in {}: {}".format(
                        relative_path, error
                    )
                )
            for message_id, timestamp_ns, payload in rows:
                if (
                    isinstance(timestamp_ns, bool)
                    or not isinstance(timestamp_ns, int)
                    or timestamp_ns < 0
                    or not isinstance(payload, bytes)
                    or not payload
                ):
                    raise EvidenceUnavailable(
                        "invalid state record in {}".format(relative_path)
                    )
                serialized.append(
                    (
                        int(timestamp_ns),
                        int(storage_index),
                        int(message_id),
                        bytes(payload),
                    )
                )
        finally:
            connection.close()
    serialized.sort(key=lambda item: item[:3])
    return serialized


def read_state_samples(bag_path):
    """Return deserialized state samples plus structural evidence metadata."""

    root = Path(bag_path).expanduser().resolve()
    if not root.is_dir():
        raise EvidenceUnavailable("bag path must be a ROS 2 bag directory")
    storage_files, metadata_count = _metadata_contract(root)
    serialized = _read_serialized_state(root, storage_files)
    if len(serialized) != metadata_count:
        raise EvidenceUnavailable(
            "state message count mismatch: metadata {}, SQLite {}".format(
                metadata_count, len(serialized)
            )
        )
    if not serialized:
        raise EvidenceUnavailable("required state topic contains no messages")
    try:
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message

        message_type = get_message(STATE_TYPE)
    except (ImportError, ModuleNotFoundError, RuntimeError) as error:
        raise EvidenceUnavailable(
            "ROS CDR support is unavailable; source ROS Foxy and the "
            "workspace install: {}".format(error)
        )

    samples = []
    for timestamp_ns, _storage_index, _message_id, payload in serialized:
        try:
            message = deserialize_message(payload, message_type)
        except Exception as error:
            raise EvidenceUnavailable(
                "cannot deserialize state CDR: {}".format(error)
            )
        if type(message) is not message_type or not hasattr(message, "data"):
            raise EvidenceUnavailable(
                "deserialized state message has the wrong ROS type"
            )
        samples.append(
            StateSample(
                timestamp_ns=timestamp_ns,
                data=tuple(message.data),
            )
        )
    evidence = {
        "storage_identifier": "sqlite3",
        "storage_files": list(storage_files),
        "metadata_state_message_count": metadata_count,
        "sqlite_state_message_count": len(serialized),
        "read_mode": "immutable_read_only",
    }
    return tuple(samples), evidence


def audit_bag(bag_path):
    """Read and audit a bag, mapping unavailable evidence to inconclusive."""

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


def exit_code_for(report):
    return {
        "pass": 0,
        "fail": 1,
        "inconclusive": 2,
    }.get(report.get("status"), 2)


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
            "Fail-closed schema-13 semantic audit of the v9 "
            "straight-stitch ROS bag state topic"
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
