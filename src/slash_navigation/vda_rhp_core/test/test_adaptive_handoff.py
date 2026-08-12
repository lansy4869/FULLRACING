import ast
import math
from dataclasses import replace
from pathlib import Path

import pytest

from vda_rhp_core.adaptive_handoff import (
    AdaptiveHandoffConfig,
    ScanConsistencyHandoff,
    _linear_percentile_90,
)
from vda_rhp_core.models import Point2D, Trajectory, TrajectorySample
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment


def _trajectory(
    offsets_m=None,
    *,
    length_m=4.5,
    spacing_m=0.5,
    clearance_m=0.60,
    stamp_s=1.0,
    frame_id="base_link",
    start_x_m=0.0,
):
    count = int(round(length_m / spacing_m)) + 1
    if offsets_m is None:
        offsets_m = (0.0,) * count
    assert len(offsets_m) == count
    samples = tuple(
        TrajectorySample(
            index * spacing_m,
            start_x_m + index * spacing_m,
            float(offset_m),
            0.0,
            0.0,
            1.0,
        )
        for index, offset_m in enumerate(offsets_m)
    )
    return Trajectory(samples, clearance_m, 0.0, stamp_s, frame_id)


def _corridor(
    *,
    half_width_m=1.0,
    length_m=4.5,
    spacing_m=0.5,
    stamp_s=1.0,
    frame_id="base_link"
):
    segments = tuple(
        LocalMapSegment(
            s_m=index * spacing_m,
            center=Point2D(index * spacing_m, 0.0),
            left_boundary=Point2D(index * spacing_m, half_width_m),
            right_boundary=Point2D(index * spacing_m, -half_width_m),
            left_width_m=half_width_m,
            right_width_m=half_width_m,
        )
        for index in range(int(round(length_m / spacing_m)) + 1)
    )
    return CurrentScanLocalMap(segments, True, True, stamp_s, frame_id)


def _config(**overrides):
    return replace(
        AdaptiveHandoffConfig(
            eta=0.25,
            consecutive_scans=3,
            minimum_hold_time_s=0.0,
            sample_spacing_m=0.5,
            minimum_overlap_m=1.0,
            minimum_sample_count=3,
            maximum_source_stamp_skew_s=1.0e-6,
        ),
        **overrides
    )


def _update(
    gate,
    committed,
    *,
    fresh=None,
    corridor=None,
    feasible=True,
    safety_clearance_m=0.60,
    committed_progress=1.0,
    now_s=1.0
):
    return gate.update(
        committed=committed,
        fresh=fresh if fresh is not None else _trajectory(),
        corridor=corridor if corridor is not None else _corridor(),
        fresh_feasible=feasible,
        fresh_safety_clearance_m=safety_clearance_m,
        committed_progress=committed_progress,
        now_s=now_s,
    )


@pytest.mark.parametrize("lateral_offset_m", (-0.20, 0.20))
def test_left_and_right_offsets_have_symmetric_consistency_score(lateral_offset_m):
    gate = ScanConsistencyHandoff(
        _config(eta=0.1, consecutive_scans=1)
    )
    gate.record_commit(0.0)
    committed = _trajectory(offsets_m=(lateral_offset_m,) * 10)

    decision = _update(gate, committed)

    # 1.0 m corridor half-width - 0.145 m vehicle half-width - 0.43 m
    # immutable clearance leaves a 0.425 m usable half-width.
    assert decision.e_cons == pytest.approx(0.20 / 0.425)
    assert decision.trigger is True
    assert decision.reason == "triggered"


def test_score_is_linear_p90_and_not_the_single_worst_sample():
    # Eleven samples make the linear P90 exactly the tenth sorted value.  The
    # isolated terminal outlier must not turn this statistic into a maximum.
    score = _linear_percentile_90((0.10,) * 10 + (1.0,))

    assert score == pytest.approx(0.10)
    assert score != pytest.approx(1.0)


def test_projection_aligns_advanced_commit_with_current_local_fresh_station():
    gate = ScanConsistencyHandoff(
        _config(eta=0.1, consecutive_scans=1)
    )
    gate.record_commit(0.0)
    committed = _trajectory(length_m=6.0, start_x_m=-2.0)

    decision = _update(
        gate,
        committed,
        fresh=_trajectory(length_m=5.0, start_x_m=-1.0),
    )

    # The first 2 m of the committed path are now behind the vehicle.  Its
    # projected local station zero is x=0.  The fresh path also has 1 m behind
    # the vehicle, but both forward local paths agree exactly over x=0..4 m.
    assert decision.e_cons == pytest.approx(0.0, abs=1.0e-12)
    assert decision.trigger is False
    assert decision.reason == "below_threshold"


def test_projection_preserves_a_real_forward_lateral_disagreement():
    gate = ScanConsistencyHandoff(
        _config(eta=0.1, consecutive_scans=1)
    )
    gate.record_commit(0.0)
    committed = _trajectory(
        offsets_m=(0.20,) * 13,
        length_m=6.0,
        start_x_m=-2.0,
    )

    decision = _update(gate, committed)

    assert decision.e_cons == pytest.approx(0.20 / 0.425)
    assert decision.trigger is True


def test_early_handoff_requires_tracking_reserve_above_physical_contract():
    gate = ScanConsistencyHandoff(
        _config(eta=0.1, consecutive_scans=1)
    )
    gate.record_commit(0.0)
    committed = _trajectory(offsets_m=(0.20,) * 10)

    decision = _update(
        gate,
        committed,
        fresh=_trajectory(clearance_m=0.43),
        safety_clearance_m=0.43,
    )

    assert decision.trigger is False
    assert decision.reason == "insufficient_clearance"

    eligible = _update(
        gate,
        committed,
        fresh=_trajectory(clearance_m=0.53),
        safety_clearance_m=0.53,
        now_s=1.1,
    )

    assert eligible.trigger is True
    assert eligible.reason == "triggered"


def test_requires_k_consecutive_qualifying_scans_then_resets_after_trigger():
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(0.0)
    committed = _trajectory(offsets_m=(0.20,) * 10)

    first = _update(gate, committed, now_s=1.0)
    second = _update(gate, committed, now_s=1.1)
    third = _update(gate, committed, now_s=1.2)

    assert (first.trigger, first.reason, first.consecutive) == (
        False,
        "consistency_pending",
        1,
    )
    assert (second.trigger, second.consecutive) == (False, 2)
    assert (third.trigger, third.reason, third.consecutive) == (
        True,
        "triggered",
        3,
    )
    assert gate.consecutive == 0
    assert gate.last_handoff_time_s == pytest.approx(1.2)


def test_minimum_hold_prevents_counting_and_trigger_chatter():
    gate = ScanConsistencyHandoff(
        _config(consecutive_scans=2, minimum_hold_time_s=1.0)
    )
    gate.record_commit(0.0)
    committed = _trajectory(offsets_m=(0.20,) * 10)

    held = _update(gate, committed, now_s=0.9)
    first = _update(gate, committed, now_s=1.0)
    triggered = _update(gate, committed, now_s=1.1)
    held_again = _update(gate, committed, now_s=1.9)
    post_hold = _update(gate, committed, now_s=2.1)

    assert held.reason == "minimum_hold"
    assert held.consecutive == 0
    assert held.hold_satisfied is False
    assert held.hold_elapsed_s == pytest.approx(0.9)
    assert first.consecutive == 1
    assert triggered.trigger is True
    assert triggered.hold_satisfied is True
    assert held_again.reason == "minimum_hold"
    assert held_again.consecutive == 0
    assert post_hold.trigger is False
    assert post_hold.consecutive == 1


def test_below_threshold_clears_a_pending_sequence_immediately():
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(0.0)
    high = _trajectory(offsets_m=(0.20,) * 10)
    low = _trajectory(offsets_m=(0.02,) * 10)

    assert _update(gate, high, now_s=1.0).consecutive == 1
    rejected = _update(gate, low, now_s=1.1)
    restarted = _update(gate, high, now_s=1.2)

    assert rejected.reason == "below_threshold"
    assert rejected.consecutive == 0
    assert restarted.consecutive == 1


def test_public_infeasible_report_clears_count_without_placeholder_paths():
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(0.0)
    high = _trajectory(offsets_m=(0.20,) * 10)
    assert _update(gate, high, now_s=1.0).consecutive == 1

    rejected = gate.report_fresh_infeasible(now_s=1.1)
    restarted = _update(gate, high, now_s=1.2)

    assert rejected.reason == "fresh_infeasible"
    assert rejected.trigger is False
    assert rejected.consecutive == 0
    assert restarted.consecutive == 1


@pytest.mark.parametrize(
    "overrides,reason",
    (
        ({"feasible": False}, "fresh_infeasible"),
        ({"safety_clearance_m": 0.529999}, "insufficient_clearance"),
        (
            {"fresh": _trajectory(clearance_m=0.529999)},
            "insufficient_clearance",
        ),
        (
            {"fresh": _trajectory(stamp_s=1.01)},
            "source_stamp_mismatch",
        ),
        (
            {"corridor": _corridor(half_width_m=0.574999)},
            "corridor_too_narrow",
        ),
        ({"safety_clearance_m": math.nan}, "non_finite"),
    ),
)
def test_ineligible_or_unsafe_fresh_input_clears_pending_count(overrides, reason):
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(0.0)
    high = _trajectory(offsets_m=(0.20,) * 10)
    assert _update(gate, high, now_s=1.0).consecutive == 1

    rejected = _update(gate, high, now_s=1.1, **overrides)
    restarted = _update(gate, high, now_s=1.2)

    assert rejected.trigger is False
    assert rejected.reason == reason
    if reason == "insufficient_clearance":
        assert rejected.e_cons is not None
    else:
        assert rejected.e_cons is None
    assert rejected.consecutive == 0
    assert restarted.consecutive == 1


@pytest.mark.parametrize(
    "committed,fresh,corridor,reason",
    (
        (
            _trajectory(frame_id="odom"),
            _trajectory(),
            _corridor(),
            "frame_mismatch",
        ),
        (
            _trajectory(),
            _trajectory(frame_id="odom"),
            _corridor(),
            "frame_mismatch",
        ),
        (
            _trajectory(),
            _trajectory(),
            _corridor(frame_id="laser"),
            "frame_mismatch",
        ),
        (
            _trajectory(length_m=0.5),
            _trajectory(length_m=0.5),
            _corridor(length_m=0.5),
            "insufficient_overlap",
        ),
    ),
)
def test_wrong_frame_or_short_overlap_fails_closed(
    committed, fresh, corridor, reason
):
    gate = ScanConsistencyHandoff(_config(consecutive_scans=1))
    gate.record_commit(0.0)

    decision = _update(
        gate,
        committed,
        fresh=fresh,
        corridor=corridor,
        now_s=1.0,
    )

    assert decision.trigger is False
    assert decision.reason == reason
    assert decision.e_cons is None
    assert decision.consecutive == 0


def test_no_common_station_overlap_fails_closed_and_clears_count():
    committed = _trajectory(offsets_m=(0.20,) * 10)
    exhausted = _trajectory(length_m=4.5, start_x_m=-4.5)
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(0.0)
    assert _update(gate, committed, now_s=1.0).consecutive == 1

    decision = _update(gate, committed, fresh=exhausted, now_s=1.1)

    assert decision.reason == "insufficient_overlap"
    assert decision.consecutive == 0


def test_consistency_accumulates_but_handoff_waits_for_bounded_progress_window():
    gate = ScanConsistencyHandoff(
        _config(
            consecutive_scans=3,
            minimum_committed_progress=0.30,
        )
    )
    gate.record_commit(0.0)
    committed = _trajectory(offsets_m=(0.20,) * 10)

    first = _update(
        gate, committed, committed_progress=0.10, now_s=1.0
    )
    second = _update(
        gate, committed, committed_progress=0.20, now_s=1.1
    )
    still_early = _update(
        gate, committed, committed_progress=0.299, now_s=1.2
    )
    released = _update(
        gate, committed, committed_progress=0.30, now_s=1.3
    )

    assert first.reason == "minimum_progress"
    assert first.consecutive == 1
    assert second.reason == "minimum_progress"
    assert second.consecutive == 2
    assert still_early.reason == "minimum_progress"
    assert still_early.consecutive == 2
    assert not still_early.trigger
    assert released.reason == "triggered"
    assert released.consecutive == 3
    assert released.trigger


def test_nine_point_turning_candidate_cannot_replace_commit_early():
    gate = ScanConsistencyHandoff(_config(consecutive_scans=1))
    gate.record_commit(0.0)
    committed = _trajectory(offsets_m=(0.20,) * 10)
    turning_fresh = _trajectory(length_m=4.0, spacing_m=0.5)

    decision = _update(
        gate,
        committed,
        fresh=turning_fresh,
        now_s=1.0,
    )

    assert len(turning_fresh.samples) == 9
    assert decision.trigger is False
    assert decision.reason == "insufficient_overlap"
    assert decision.e_cons is not None


def test_station_values_must_match_geometric_arc_length():
    samples = list(_trajectory().samples)
    samples[4] = replace(samples[4], s_m=samples[4].s_m + 0.1)
    inconsistent = replace(_trajectory(), samples=tuple(samples))
    gate = ScanConsistencyHandoff(_config(consecutive_scans=1))
    gate.record_commit(0.0)

    decision = _update(gate, inconsistent)

    assert decision.reason == "invalid_trajectory"
    assert decision.trigger is False


def test_self_intersection_is_rejected_as_an_ambiguous_projection():
    points = (
        (-2.0, -1.0),
        (2.0, 1.0),
        (-2.0, 1.0),
        (2.0, -1.0),
        (3.0, -1.0),
    )
    stations = [0.0]
    for start, end in zip(points, points[1:]):
        stations.append(
            stations[-1] + math.hypot(end[0] - start[0], end[1] - start[1])
        )
    samples = tuple(
        TrajectorySample(station, x_m, y_m, 0.0, 0.0, 1.0)
        for station, (x_m, y_m) in zip(stations, points)
    )
    self_intersecting = Trajectory(samples, 0.50, 0.0, 1.0, "base_link")
    gate = ScanConsistencyHandoff(_config(consecutive_scans=1))
    gate.record_commit(0.0)

    decision = _update(gate, self_intersecting)

    assert decision.reason == "ambiguous_projection"
    assert decision.trigger is False


def test_same_reference_projection_cannot_move_backwards_between_updates():
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(0.0)
    first = _trajectory(
        offsets_m=(0.20,) * 13,
        length_m=6.0,
        start_x_m=-2.0,
    )
    rollback = _trajectory(
        offsets_m=(0.20,) * 13,
        length_m=6.0,
        start_x_m=-1.0,
    )
    assert _update(gate, first, now_s=1.0).consecutive == 1

    decision = _update(gate, rollback, now_s=1.1)

    assert decision.reason == "non_monotonic_projection"
    assert decision.trigger is False
    assert decision.consecutive == 0


def test_first_valid_observation_starts_a_hold_when_no_commit_was_recorded():
    gate = ScanConsistencyHandoff(
        _config(consecutive_scans=1, minimum_hold_time_s=0.5)
    )
    committed = _trajectory(offsets_m=(0.20,) * 10)

    first = _update(gate, committed, now_s=4.0)
    second = _update(gate, committed, now_s=4.5)

    assert first.reason == "minimum_hold"
    assert first.hold_elapsed_s == pytest.approx(0.0)
    assert second.trigger is True


def test_record_commit_and_non_monotonic_time_fail_closed_and_reset_count():
    gate = ScanConsistencyHandoff(_config(consecutive_scans=3))
    gate.record_commit(1.0)
    high = _trajectory(offsets_m=(0.20,) * 10)
    assert _update(gate, high, now_s=2.0).consecutive == 1

    rollback = _update(gate, high, now_s=1.5)
    gate.record_commit(3.0)

    assert rollback.reason == "non_monotonic_time"
    assert rollback.consecutive == 0
    assert gate.consecutive == 0
    assert gate.last_handoff_time_s == pytest.approx(3.0)


@pytest.mark.parametrize(
    "kwargs,error",
    (
        ({"eta": 0.0}, "eta"),
        ({"eta": math.nan}, "eta"),
        ({"consecutive_scans": 0}, "consecutive"),
        ({"consecutive_scans": True}, "consecutive"),
        ({"minimum_hold_time_s": -0.1}, "hold"),
        ({"sample_spacing_m": 0.0}, "spacing"),
        ({"minimum_overlap_m": 0.0}, "overlap"),
        ({"minimum_sample_count": 1}, "sample count"),
        ({"maximum_source_stamp_skew_s": -0.1}, "stamp skew"),
        ({"minimum_fresh_clearance_m": 0.429999}, "fresh clearance"),
        ({"minimum_committed_progress": -0.1}, "committed progress"),
        ({"minimum_committed_progress": 0.325}, "committed progress"),
    ),
)
def test_configuration_is_finite_and_fail_closed(kwargs, error):
    with pytest.raises(ValueError, match=error):
        replace(AdaptiveHandoffConfig(), **kwargs)


def test_module_has_no_ros_imports_and_parses_as_python_38():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "vda_rhp_core"
        / "adaptive_handoff.py"
    )
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path), feature_version=8)
    forbidden = {
        "ackermann_msgs",
        "geometry_msgs",
        "nav_msgs",
        "rclpy",
        "sensor_msgs",
        "tf2_ros",
        "vda_rhp_msgs",
    }
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    assert not (imported_roots & forbidden)
