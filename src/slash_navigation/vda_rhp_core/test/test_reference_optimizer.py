import math

import numpy as np
import pytest

import vda_rhp_core.reference_optimizer as reference_optimizer_module
from vda_rhp_core.models import Point2D
from vda_rhp_core.reference_optimizer import (
    MinimumCurvatureOptimizer,
    ReferenceOptimizationConfig,
    ReferenceOptimizationError,
    prepare_reference_problem,
)
from vda_rhp_core.scan_geometry import CurrentScanLocalMap, LocalMapSegment


def _local_map(
    count=20,
    center_y=None,
    left_width_m=0.9,
    right_width_m=0.9,
    first_x_m=0.0,
    step_m=0.25,
):
    if center_y is None:
        def center_y(x_m):
            return 0.0
    segments = []
    for index in range(count):
        x_m = first_x_m + index * step_m
        y_m = float(center_y(x_m))
        left_width = (
            float(left_width_m(index))
            if callable(left_width_m)
            else float(left_width_m)
        )
        right_width = (
            float(right_width_m(index))
            if callable(right_width_m)
            else float(right_width_m)
        )
        segments.append(
            LocalMapSegment(
                s_m=index * step_m,
                center=Point2D(x_m, y_m),
                left_boundary=Point2D(x_m, y_m + left_width),
                right_boundary=Point2D(x_m, y_m - right_width),
                left_width_m=left_width,
                right_width_m=right_width,
            )
        )
    return CurrentScanLocalMap(
        segments=tuple(segments),
        left_directly_observed=True,
        right_directly_observed=True,
        stamp_s=3.0,
        frame_id="base_link",
    )


def _config(**changes):
    values = dict(
        vehicle_half_width_m=0.145,
        safety_margin_m=0.05,
        regularization=1.0e-7,
        solver_absolute_tolerance=1.0e-7,
        solver_relative_tolerance=1.0e-7,
        solver_maximum_iterations=10000,
    )
    values.update(changes)
    return ReferenceOptimizationConfig(**values)


def _assert_workspace_discarded_and_recovers(
    optimizer, problem, previous_identity
):
    assert optimizer._solver is None
    assert optimizer._workspace_size is None
    assert optimizer._last_solution is None

    recovered = optimizer.solve(problem)

    assert not recovered.workspace_reused
    assert optimizer.workspace_setup_count == 2
    assert optimizer.workspace_identity != previous_identity


def test_preprocessing_removes_negative_x_and_inserts_exact_origin():
    local_map = _local_map(
        count=10,
        first_x_m=-0.5,
        center_y=lambda x_m: 0.08 * x_m,
    )

    problem = prepare_reference_problem(local_map, _config())

    assert problem.segments[0].center == Point2D(0.0, 0.0)
    assert all(segment.center.x >= 0.0 for segment in problem.segments)
    assert sum(segment.center.x == 0.0 for segment in problem.segments) == 1
    assert all(
        current.s_m > previous.s_m
        for previous, current in zip(problem.segments, problem.segments[1:])
    )


def test_origin_wall_evidence_never_reorders_a_returning_open_corridor():
    centers = (
        (-0.04, 0.02),
        (0.21, 0.00),
        (0.46, 0.02),
        (0.32, 0.11),
        (0.13, 0.27),
        (0.11, 0.16),
        (0.16, -0.08),
    )
    segments = tuple(
        LocalMapSegment(
            s_m=0.25 * index,
            center=Point2D(x_m, y_m),
            left_boundary=Point2D(x_m, y_m + 0.9),
            right_boundary=Point2D(x_m, y_m - 0.9),
            left_width_m=0.9,
            right_width_m=0.9,
        )
        for index, (x_m, y_m) in enumerate(centers)
    )
    local_map = CurrentScanLocalMap(
        segments=segments,
        left_directly_observed=True,
        right_directly_observed=False,
        stamp_s=3.0,
        frame_id="base_link",
    )

    selected = reference_optimizer_module._reference_source_segments(
        local_map, _config().minimum_point_spacing_m
    )

    assert selected[0] is segments[1]
    assert [segment.s_m for segment in selected] == sorted(
        segment.s_m for segment in selected
    )
    assert selected[-1] is segments[-1]


@pytest.mark.parametrize(
    "count,expected_section",
    [
        (9, "turning"),
        (10, "near_turn"),
        (11, "near_turn"),
        (29, "near_turn"),
        (30, "long_straight"),
    ],
)
def test_point_count_selects_documented_engineering_ties(
    count, expected_section
):
    problem = prepare_reference_problem(
        _local_map(count=count, center_y=lambda x_m: -0.02 * x_m * x_m),
        _config(),
    )

    assert len(problem.segments) == count
    assert problem.section == expected_section


def test_near_right_turn_zeros_only_inner_width_from_20_to_60_percent():
    problem = prepare_reference_problem(
        _local_map(count=20, center_y=lambda x_m: -0.025 * x_m * x_m),
        _config(),
    )

    assert problem.section == "near_turn"
    assert all(
        segment.right_width_m == 0.0 for segment in problem.segments[4:12]
    )
    assert all(
        segment.left_width_m > 0.0 for segment in problem.segments[4:12]
    )
    assert problem.segments[3].right_width_m > 0.0
    assert problem.segments[12].right_width_m > 0.0


def test_long_straight_forces_center_after_unchanged_first_20_percent():
    problem = prepare_reference_problem(_local_map(count=30), _config())
    required_clearance = 0.145 + 0.05

    assert all(
        segment.left_width_m > 0.0 and segment.right_width_m > 0.0
        for segment in problem.segments[:6]
    )
    assert all(
        segment.left_width_m == pytest.approx(required_clearance)
        and segment.right_width_m == pytest.approx(required_clearance)
        for segment in problem.segments[6:]
    )
    assert all(
        bounds == pytest.approx((0.0, 0.0))
        for bounds in problem.offset_bounds_m[6:]
    )


def test_internal_raw_width_view_preserves_geometry_without_paper_schedule():
    local_map = _local_map(
        count=20, center_y=lambda x_m: -0.025 * x_m * x_m
    )

    scheduled = prepare_reference_problem(local_map, _config())
    raw = prepare_reference_problem(
        local_map, _config(), apply_width_schedule=False
    )

    assert raw.section == scheduled.section == "near_turn"
    assert raw.turn_direction == scheduled.turn_direction
    assert tuple(segment.center for segment in raw.segments) == tuple(
        segment.center for segment in scheduled.segments
    )
    assert tuple(segment.normal for segment in raw.segments) == tuple(
        segment.normal for segment in scheduled.segments
    )
    assert all(segment.right_width_m == pytest.approx(0.9) for segment in raw.segments)
    assert all(
        segment.right_width_m == 0.0
        for segment in scheduled.segments[4:12]
    )


def test_width_schedule_selector_must_be_bool():
    with pytest.raises(ReferenceOptimizationError, match="must be bool"):
        prepare_reference_problem(
            _local_map(), _config(), apply_width_schedule=1
        )


def test_straight_symmetric_corridor_stays_centered():
    problem = prepare_reference_problem(_local_map(count=9), _config())
    result = MinimumCurvatureOptimizer(_config()).solve(problem)

    assert result.status in {"solved", "solved inaccurate"}
    assert result.section == "turning"
    assert result.points == tuple(
        segment.center for segment in problem.segments
    )
    assert result.offsets_m == pytest.approx((0.0,) * len(result.points))
    assert result.curvatures_inv_m == pytest.approx(
        (0.0,) * len(result.points), abs=1.0e-10
    )


def test_s_curve_curvature_surrogate_cost_does_not_increase():
    problem = prepare_reference_problem(
        _local_map(
            count=9,
            center_y=lambda x_m: 0.22 * math.sin(0.8 * x_m),
        ),
        _config(),
    )
    result = MinimumCurvatureOptimizer(_config()).solve(problem)

    assert result.curvature_cost <= (
        problem.centerline_curvature_cost + 1.0e-8
    )
    assert result.curvature_cost < 0.99 * problem.centerline_curvature_cost


def test_solution_respects_every_vehicle_and_margin_adjusted_bound():
    problem = prepare_reference_problem(
        _local_map(
            count=24,
            center_y=lambda x_m: 0.16 * math.sin(x_m),
            left_width_m=lambda index: 0.42 + 0.01 * (index % 3),
            right_width_m=lambda index: 0.36 + 0.01 * (index % 4),
        ),
        _config(),
    )
    result = MinimumCurvatureOptimizer(_config()).solve(problem)

    assert all(
        low - 1.0e-9 <= offset <= high + 1.0e-9
        for offset, (low, high) in zip(
            result.offsets_m, result.offset_bounds_m
        )
    )
    assert result.offset_bounds_m[1][0] == pytest.approx(
        -(0.37 - 0.145 - 0.05)
    )
    assert result.offset_bounds_m[1][1] == pytest.approx(
        0.43 - 0.145 - 0.05
    )


def test_first_point_is_fixed_and_curvature_stencils_are_open():
    problem = prepare_reference_problem(
        _local_map(count=18, center_y=lambda x_m: 0.035 * x_m * x_m),
        _config(),
    )
    result = MinimumCurvatureOptimizer(_config()).solve(problem)

    assert result.points[0] == Point2D(0.0, 0.0)
    assert result.offsets_m[0] == pytest.approx(0.0, abs=1.0e-10)
    assert result.points[1].y == pytest.approx(0.0, abs=1.0e-7)
    assert problem.curvature_stencil_count == len(problem.segments) - 2
    assert result.s_m[0] == 0.0
    assert all(
        current > previous
        for previous, current in zip(result.s_m, result.s_m[1:])
    )
    assert result.points[-1] != result.points[0]


def test_same_dimension_reuses_persistent_osqp_workspace_and_warm_start():
    optimizer = MinimumCurvatureOptimizer(_config())
    first_problem = prepare_reference_problem(
        _local_map(count=18, center_y=lambda x_m: 0.02 * x_m * x_m),
        _config(),
    )
    second_problem = prepare_reference_problem(
        _local_map(count=18, center_y=lambda x_m: -0.018 * x_m * x_m),
        _config(),
    )

    first = optimizer.solve(first_problem)
    workspace_identity = optimizer.workspace_identity
    second = optimizer.solve(second_problem)

    assert not first.workspace_reused
    assert second.workspace_reused
    assert optimizer.workspace_identity == workspace_identity
    assert optimizer.workspace_setup_count == 1


def test_dimension_change_rebuilds_workspace_instead_of_updating_bad_shape():
    optimizer = MinimumCurvatureOptimizer(_config())
    optimizer.solve(prepare_reference_problem(_local_map(count=18), _config()))
    first_identity = optimizer.workspace_identity

    result = optimizer.solve(
        prepare_reference_problem(_local_map(count=19), _config())
    )

    assert not result.workspace_reused
    assert optimizer.workspace_identity != first_identity
    assert optimizer.workspace_setup_count == 2


@pytest.mark.parametrize(
    "config_changes",
    [
        {"vehicle_half_width_m": math.nan},
        {"vehicle_half_width_m": 0.0},
        {"safety_margin_m": -0.01},
        {"regularization": 0.0},
        {"solver_maximum_iterations": 0},
    ],
)
def test_invalid_configuration_fails_closed(config_changes):
    with pytest.raises(ValueError):
        _config(**config_changes)


def test_narrow_or_insufficient_corridor_fails_closed():
    narrow = _local_map(count=20, left_width_m=0.18, right_width_m=0.18)
    with pytest.raises(ReferenceOptimizationError, match="clearance"):
        prepare_reference_problem(narrow, _config())

    insufficient = _local_map(count=3, first_x_m=-0.5)
    with pytest.raises(ReferenceOptimizationError, match="points"):
        prepare_reference_problem(insufficient, _config())


def test_width_metadata_cannot_overstate_observed_boundary_clearance():
    local_map = _local_map(count=18)
    segments = list(local_map.segments)
    original = segments[2]
    segments[2] = LocalMapSegment(
        s_m=original.s_m,
        center=original.center,
        left_boundary=Point2D(original.center.x, original.center.y + 0.4),
        right_boundary=original.right_boundary,
        left_width_m=0.9,
        right_width_m=original.right_width_m,
    )
    inconsistent = CurrentScanLocalMap(
        segments=tuple(segments),
        left_directly_observed=True,
        right_directly_observed=True,
        stamp_s=3.0,
        frame_id="base_link",
    )

    with pytest.raises(ReferenceOptimizationError, match="disagrees"):
        prepare_reference_problem(inconsistent, _config())


def test_nonaccepted_solver_status_never_returns_a_reference(monkeypatch):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    class _Info:
        status = "maximum iterations reached"
        iter = 10000
        obj_val = np.nan

    class _Result:
        info = _Info()
        x = np.zeros(len(problem.segments))

    monkeypatch.setattr(optimizer._solver, "solve", lambda: _Result())

    with pytest.raises(ReferenceOptimizationError, match="solver status"):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_solved_status_with_nonfinite_offsets_fails_closed(monkeypatch):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    class _Info:
        status = "solved"
        iter = 1
        obj_val = 0.0

    class _Result:
        info = _Info()
        x = np.full(len(problem.segments), np.nan)

    monkeypatch.setattr(optimizer._solver, "solve", lambda: _Result())

    with pytest.raises(ReferenceOptimizationError, match="non-finite"):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_non_psd_problem_is_rejected_before_solver_setup(monkeypatch):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    monkeypatch.setattr(
        reference_optimizer_module.np.linalg,
        "eigvalsh",
        lambda matrix: np.asarray([-1.0]),
    )

    with pytest.raises(
        ReferenceOptimizationError, match="positive semidefinite"
    ):
        optimizer.solve(problem)

    assert optimizer.workspace_setup_count == 0


def test_solver_bound_violation_is_not_silently_clipped(monkeypatch):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    class _Info:
        status = "solved"
        iter = 1
        obj_val = 0.0

    class _Result:
        info = _Info()
        x = np.full(len(problem.segments), 10.0)

    monkeypatch.setattr(optimizer._solver, "solve", lambda: _Result())

    with pytest.raises(ReferenceOptimizationError, match="violated"):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_solver_exception_discards_workspace_before_recovery(monkeypatch):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    def _fail_solve():
        raise RuntimeError("injected solve failure")

    monkeypatch.setattr(optimizer._solver, "solve", _fail_solve)

    with pytest.raises(ReferenceOptimizationError, match="OSQP solve failed"):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_workspace_update_exception_discards_workspace_before_recovery(
    monkeypatch,
):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    def _fail_update(**unused_arguments):
        raise RuntimeError("injected update failure")

    monkeypatch.setattr(optimizer._solver, "update", _fail_update)

    with pytest.raises(
        ReferenceOptimizationError, match="workspace preparation failed"
    ):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_malformed_solver_offsets_discard_workspace_before_recovery(
    monkeypatch,
):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    class _Info:
        status = "solved"
        iter = 1
        obj_val = 0.0

    class _Result:
        info = _Info()
        x = object()

    monkeypatch.setattr(optimizer._solver, "solve", lambda: _Result())

    with pytest.raises(ReferenceOptimizationError, match="malformed"):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_malformed_solver_diagnostics_discard_workspace_before_recovery(
    monkeypatch,
):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity

    class _Info:
        status = "solved"

    class _Result:
        info = _Info()
        x = np.zeros(len(problem.segments))

    monkeypatch.setattr(optimizer._solver, "solve", lambda: _Result())

    with pytest.raises(ReferenceOptimizationError, match="diagnostics"):
        optimizer.solve(problem)

    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_output_geometry_failure_discards_workspace_before_recovery(
    monkeypatch,
):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity
    original_curvature_function = (
        reference_optimizer_module._open_polyline_curvatures
    )

    def _fail_geometry(unused_points):
        raise ReferenceOptimizationError("injected output geometry failure")

    monkeypatch.setattr(
        reference_optimizer_module,
        "_open_polyline_curvatures",
        _fail_geometry,
    )

    with pytest.raises(ReferenceOptimizationError, match="output geometry"):
        optimizer.solve(problem)

    monkeypatch.setattr(
        reference_optimizer_module,
        "_open_polyline_curvatures",
        original_curvature_function,
    )
    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )


def test_qp_geometry_failure_discards_existing_workspace(monkeypatch):
    optimizer = MinimumCurvatureOptimizer(_config())
    problem = prepare_reference_problem(_local_map(count=18), _config())
    optimizer.solve(problem)
    previous_identity = optimizer.workspace_identity
    original_eigvalsh = reference_optimizer_module.np.linalg.eigvalsh

    monkeypatch.setattr(
        reference_optimizer_module.np.linalg,
        "eigvalsh",
        lambda matrix: np.asarray([-1.0]),
    )

    with pytest.raises(
        ReferenceOptimizationError, match="positive semidefinite"
    ):
        optimizer.solve(problem)

    monkeypatch.setattr(
        reference_optimizer_module.np.linalg,
        "eigvalsh",
        original_eigvalsh,
    )
    _assert_workspace_discarded_and_recovers(
        optimizer, problem, previous_identity
    )
