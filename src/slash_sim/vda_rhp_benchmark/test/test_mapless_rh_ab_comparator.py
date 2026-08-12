"""Strict relative acceptance tests for the Mapless-RH A/B comparator."""

import hashlib
import json
import math
from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.mapless_rh_ab_comparator import (
    BASELINE_METHOD,
    ComparisonInputError,
    FAIL_EXIT_CODE,
    HYBRID_METHOD,
    HYBRID_STEERING_LIMIT_RAD,
    PASS_EXIT_CODE,
    STEERING_ABSOLUTE_TOLERANCE_RAD,
    compare_mapless_rh_ab,
    main,
    render_markdown,
    write_reports,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _metrics(method, **overrides):
    document = {
        "lap_count": 1,
        "first_lap_time_s": 10.0 if method == BASELINE_METHOD else 9.5,
        "collision_count": 0,
        "reset_count": 0,
        "command_finite_violations": 0,
        "minimum_clearance_m": 0.30 if method == BASELINE_METHOD else 0.31,
        "maximum_absolute_steering_rad": (
            0.38 if method == BASELINE_METHOD else 0.4189
        ),
    }
    document.update(overrides)
    return document


def _write_metrics(path, document):
    path.write_text(
        json.dumps(document, sort_keys=True, allow_nan=True),
        encoding="utf-8",
    )
    return path


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assets(tmp_path):
    root = tmp_path / "assets"
    root.mkdir(exist_ok=True)
    paths = {
        "map_yaml": root / "mco.yaml",
        "map_image": root / "mco.png",
        "centerline_csv": root / "mco_centerline.csv",
        "vehicle_contract": root / "vehicle.yaml",
    }
    paths["map_yaml"].write_text("image: mco.png\n", encoding="utf-8")
    paths["map_image"].write_bytes(b"test-map-image")
    paths["centerline_csv"].write_text("x,y\n0,0\n", encoding="utf-8")
    paths["vehicle_contract"].write_text("schema_version: 2\n", encoding="utf-8")
    return paths


def _manifest(method, domain, assets):
    vehicle_sha = _sha256(assets["vehicle_contract"])
    geometry = {
        "vehicle_length": 0.5,
        "vehicle_width": 0.29,
        "vehicle_wheelbase": 0.25,
        "vehicle_lf": 0.125,
        "vehicle_lr": 0.125,
        "laser_x_offset": 0.12,
    }
    bridge_parameters = {
        "benchmark_mode": "true",
        "vehicle_contract_path": str(assets["vehicle_contract"]),
        "vehicle_contract_sha256": vehicle_sha,
        "map_base": str(assets["map_yaml"].with_suffix("")),
        "centerline_csv": str(assets["centerline_csv"]),
        "timestep": "0.02",
        "command_timeout_s": "0.2",
        "drive_topic": "/drive_sim",
        "ground_truth_odom_topic": "/vda_benchmark/ground_truth/odom",
        **{field: str(value) for field, value in geometry.items()},
    }
    argv = [
        "ros2",
        "run",
        "f1tenth_gym_ros_bridge",
        "f1tenth_gym_bridge",
        "--ros-args",
    ]
    for name, value in bridge_parameters.items():
        argv.extend(["-p", "{}:={}".format(name, value)])
    return {
        "case_id": "case-{}".format(domain),
        "run_id": "run-{}".format(domain),
        "method": method,
        "track": "mco",
        "seed": 1,
        "ros_domain_id": domain,
        "vehicle_ros_domain_id": 10,
        "ros_localhost_only": True,
        "duration_s": 120.0,
        "bridge_drive_topic": "/drive_sim",
        "planner_drive_topic": "/drive_vda_shadow",
        "auto_reset_on_collision": False,
        "relay_enabled": True,
        "map_base": bridge_parameters["map_base"],
        "map_yaml": str(assets["map_yaml"]),
        "map_image": str(assets["map_image"]),
        "centerline_csv": str(assets["centerline_csv"]),
        "benchmark_mode": True,
        "vehicle_contract_path": str(assets["vehicle_contract"]),
        "vehicle_contract_sha256": vehicle_sha,
        "ground_truth_odom_topic": "/vda_benchmark/ground_truth/odom",
        "command_timeout_s": 0.2,
        **geometry,
        "publish_path": False,
        "publish_markers": False,
        "publish_map": False,
        "topics": [
            "/scan",
            "/odom",
            "/drive_vda_shadow",
            "/f1tenth_gym/experiment_status",
            "/vda_benchmark/ground_truth/odom",
        ],
        "processes": [
            {"name": "bridge", "role": "simulator", "argv": argv},
            {
                "name": "controller-{}".format(domain),
                "role": "controller",
                "argv": ["controller", method],
            },
        ],
    }


def _write_case(root, method, domain, assets, overrides=None):
    root.mkdir(parents=True)
    manifest_path = root / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(_manifest(method, domain, assets), sort_keys=False),
        encoding="utf-8",
    )
    manifest_sha = _sha256(manifest_path)
    vehicle_sha = _sha256(assets["vehicle_contract"])
    geometry = {
        "laser_x_offset_m": 0.12,
        "vehicle_length_m": 0.5,
        "vehicle_width_m": 0.29,
    }
    vehicle_contract = {
        "schema_version": 2,
        "binding": {
            "path": str(assets["vehicle_contract"]),
            "sha256": vehicle_sha,
        },
        "contract": {
            "geometry": {
                **geometry,
                "wheelbase_m": 0.25,
                "lf_m": 0.125,
                "lr_m": 0.125,
            }
        },
        "runtime_surfaces": {"evaluator_geometry": geometry},
    }
    document = _metrics(method)
    document.update(
        {
            "clearance_geometry": geometry,
            "minimum_clearance_measurement": {
                "clearance_m": document["minimum_clearance_m"],
                "geometry": geometry,
            },
            "evidence": {
                "schema_version": 2,
                "method": method,
                "outcome": {
                    "status": "completed",
                    "reason": "duration_reached",
                },
                "coverage_contract": {"manifest_duration_s": 120.0},
                "case_input_bindings": {
                    "manifest.yaml": {
                        "path": str(manifest_path),
                        "scope": "complete_file",
                        "sha256": manifest_sha,
                        "size_bytes": manifest_path.stat().st_size,
                    }
                },
                "input_bindings": {
                    "map_image": {
                        "path": str(assets["map_image"]),
                        "sha256": _sha256(assets["map_image"]),
                    },
                    "map_yaml": {
                        "path": str(assets["map_yaml"]),
                        "sha256": _sha256(assets["map_yaml"]),
                    },
                    "prepared_case_inputs": {
                        "manifest.yaml": {
                            "path": str(manifest_path),
                            "sha256": manifest_sha,
                        }
                    },
                    "vehicle_contract": {
                        "path": str(assets["vehicle_contract"]),
                        "sha256": vehicle_sha,
                    },
                },
                "vehicle_contract": vehicle_contract,
            },
        }
    )
    document.update(overrides or {})
    if overrides and "minimum_clearance_m" in overrides:
        document["minimum_clearance_measurement"]["clearance_m"] = overrides[
            "minimum_clearance_m"
        ]
    return _write_metrics(root / "metrics.json", document)


def _valid_pair(tmp_path, baseline_overrides=None, hybrid_overrides=None):
    assets = _assets(tmp_path)
    baseline = _write_case(
        tmp_path / "baseline",
        BASELINE_METHOD,
        149,
        assets,
        baseline_overrides,
    )
    hybrid = _write_case(
        tmp_path / "hybrid",
        HYBRID_METHOD,
        151,
        assets,
        hybrid_overrides,
    )
    return baseline, hybrid


def _load_metrics(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rewrite_metrics(path, transform):
    document = _load_metrics(path)
    transform(document)
    _write_metrics(path, document)


def _rewrite_manifest(metrics_path, transform):
    metrics = _load_metrics(metrics_path)
    manifest_path = metrics_path.parent / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    transform(manifest)
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    digest = _sha256(manifest_path)
    binding = metrics["evidence"]["case_input_bindings"]["manifest.yaml"]
    binding["sha256"] = digest
    binding["size_bytes"] = manifest_path.stat().st_size
    prepared = metrics["evidence"]["input_bindings"][
        "prepared_case_inputs"
    ]["manifest.yaml"]
    prepared["sha256"] = digest
    _write_metrics(metrics_path, metrics)


def _gate(report, name):
    return next(gate for gate in report["gates"] if gate["name"] == name)


def test_valid_safer_faster_hybrid_passes_every_gate(tmp_path):
    baseline, hybrid = _valid_pair(tmp_path)

    report = compare_mapless_rh_ab(baseline, hybrid)

    assert report["status"] == "PASS"
    assert report["accepted"] is True
    assert report["failure_kind"] is None
    assert report["failures"] == []
    assert len(report["gates"]) == 11
    assert all(gate["accepted"] for gate in report["gates"])
    assert report["baseline"]["method"] == BASELINE_METHOD
    assert report["hybrid"]["method"] == HYBRID_METHOD
    assert report["derived"] == {
        "first_lap_time_improvement_s": 0.5,
        "minimum_clearance_gain_m": pytest.approx(0.01),
        "hybrid_steering_margin_rad": pytest.approx(1.0e-6),
    }
    assert len(report["baseline"]["sha256"]) == 64
    assert Path(report["baseline"]["path"]).is_absolute()


def test_different_ros_domains_and_controllers_share_one_experiment(tmp_path):
    baseline, hybrid = _valid_pair(tmp_path)

    report = compare_mapless_rh_ab(baseline, hybrid)

    baseline_conditions = report["baseline"]["experiment"]["manifest"][
        "conditions"
    ]
    hybrid_conditions = report["hybrid"]["experiment"]["manifest"][
        "conditions"
    ]
    assert baseline_conditions == hybrid_conditions
    assert baseline_conditions["track"] == "mco"
    assert baseline_conditions["seed"] == 1
    assert baseline_conditions["timestep_s"] == 0.02
    assert baseline_conditions["start_index"] == 1


@pytest.mark.parametrize(
    "mutation,error_fragment",
    [
        (
            lambda document: document["evidence"].update(schema_version=1),
            "schema_version must equal 2",
        ),
        (
            lambda document: document["evidence"]["outcome"].update(
                status="failed"
            ),
            "outcome must be completed",
        ),
        (
            lambda document: document["evidence"]["coverage_contract"].update(
                manifest_duration_s=60.0
            ),
            "manifest_duration_s does not match manifest",
        ),
        (
            lambda document: document["evidence"]["input_bindings"][
                "map_image"
            ].update(sha256="0" * 64),
            "map_image binding SHA256 mismatch",
        ),
        (
            lambda document: document["minimum_clearance_measurement"][
                "geometry"
            ].update(vehicle_width_m=0.31),
            "clearance geometry disagrees",
        ),
        (
            lambda document: document["evidence"]["vehicle_contract"][
                "runtime_surfaces"
            ]["evaluator_geometry"].update(vehicle_width_m=0.31),
            "evaluator geometry disagrees",
        ),
    ],
)
def test_invalid_evidence_contracts_are_rejected(
    tmp_path, mutation, error_fragment
):
    baseline, hybrid = _valid_pair(tmp_path)
    _rewrite_metrics(hybrid, mutation)

    with pytest.raises(ComparisonInputError, match=error_fragment):
        compare_mapless_rh_ab(baseline, hybrid)


def test_manifest_binding_must_match_sibling_bytes(tmp_path):
    baseline, hybrid = _valid_pair(tmp_path)
    _rewrite_metrics(
        hybrid,
        lambda document: document["evidence"]["case_input_bindings"][
            "manifest.yaml"
        ].update(sha256="0" * 64),
    )

    with pytest.raises(ComparisonInputError, match="manifest binding SHA256 mismatch"):
        compare_mapless_rh_ab(baseline, hybrid)


def test_duplicate_manifest_yaml_keys_are_rejected_after_hash_verification(tmp_path):
    baseline, hybrid = _valid_pair(tmp_path)
    metrics = _load_metrics(hybrid)
    manifest_path = hybrid.parent / "manifest.yaml"
    with manifest_path.open("a", encoding="utf-8") as stream:
        stream.write("track: other\n")
    digest = _sha256(manifest_path)
    case_binding = metrics["evidence"]["case_input_bindings"]["manifest.yaml"]
    case_binding.update(sha256=digest, size_bytes=manifest_path.stat().st_size)
    metrics["evidence"]["input_bindings"]["prepared_case_inputs"][
        "manifest.yaml"
    ]["sha256"] = digest
    _write_metrics(hybrid, metrics)

    with pytest.raises(ComparisonInputError, match="duplicate key 'track'"):
        compare_mapless_rh_ab(baseline, hybrid)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda manifest: manifest.update(track="other"),
        lambda manifest: manifest.update(seed=2),
        lambda manifest: next(
            process for process in manifest["processes"]
            if process["role"] == "simulator"
        )["argv"].extend(["-p", "start_index:=2"]),
        lambda manifest: next(
            process for process in manifest["processes"]
            if process["role"] == "simulator"
        )["argv"].__setitem__(
            next(
                index
                for index, token in enumerate(
                    next(
                        process for process in manifest["processes"]
                        if process["role"] == "simulator"
                    )["argv"]
                )
                if token == "timestep:=0.02"
            ),
            "timestep:=0.01",
        ),
    ],
)
def test_mismatched_manifest_experiment_conditions_are_rejected(
    tmp_path, mutation
):
    baseline, hybrid = _valid_pair(tmp_path)
    _rewrite_manifest(hybrid, mutation)

    with pytest.raises(ComparisonInputError, match="experiment evidence differs"):
        compare_mapless_rh_ab(baseline, hybrid)


@pytest.mark.parametrize(
    "side,field,gate_name",
    [
        ("baseline", "collision_count", "baseline_collision_free"),
        ("hybrid", "collision_count", "hybrid_collision_free"),
        ("baseline", "reset_count", "baseline_reset_free"),
        ("hybrid", "reset_count", "hybrid_reset_free"),
        (
            "baseline",
            "command_finite_violations",
            "baseline_finite_commands",
        ),
        (
            "hybrid",
            "command_finite_violations",
            "hybrid_finite_commands",
        ),
    ],
)
def test_each_safety_violation_fails_its_own_gate(
    tmp_path, side, field, gate_name
):
    kwargs = {field: 1}
    baseline, hybrid = _valid_pair(
        tmp_path,
        baseline_overrides=kwargs if side == "baseline" else None,
        hybrid_overrides=kwargs if side == "hybrid" else None,
    )

    report = compare_mapless_rh_ab(baseline, hybrid)

    assert report["status"] == "FAIL"
    assert _gate(report, gate_name)["accepted"] is False
    assert gate_name in report["failures"]


@pytest.mark.parametrize("side", ["baseline", "hybrid"])
def test_zero_lap_evidence_is_well_formed_but_fails_closed(tmp_path, side):
    incomplete = {"lap_count": 0, "first_lap_time_s": None}
    baseline, hybrid = _valid_pair(
        tmp_path,
        baseline_overrides=incomplete if side == "baseline" else None,
        hybrid_overrides=incomplete if side == "hybrid" else None,
    )

    report = compare_mapless_rh_ab(baseline, hybrid)

    assert report["accepted"] is False
    assert "{}_complete_lap".format(side) in report["failures"]
    assert "hybrid_faster_first_lap" in report["failures"]
    assert report["derived"]["first_lap_time_improvement_s"] is None


@pytest.mark.parametrize(
    "baseline_overrides,hybrid_overrides,failed_gate",
    [
        ({"first_lap_time_s": 10.0}, {"first_lap_time_s": 10.0},
         "hybrid_faster_first_lap"),
        ({"minimum_clearance_m": 0.30}, {"minimum_clearance_m": 0.30},
         "hybrid_greater_minimum_clearance"),
        ({"first_lap_time_s": 10.0}, {"first_lap_time_s": 10.1},
         "hybrid_faster_first_lap"),
        ({"minimum_clearance_m": 0.30}, {"minimum_clearance_m": 0.29},
         "hybrid_greater_minimum_clearance"),
    ],
)
def test_relative_time_and_clearance_comparisons_are_strict(
    tmp_path, baseline_overrides, hybrid_overrides, failed_gate
):
    baseline, hybrid = _valid_pair(
        tmp_path,
        baseline_overrides=baseline_overrides,
        hybrid_overrides=hybrid_overrides,
    )

    report = compare_mapless_rh_ab(baseline, hybrid)

    assert report["accepted"] is False
    assert _gate(report, failed_gate)["accepted"] is False


def test_float32_steering_representation_is_inside_small_tolerance(tmp_path):
    observed_float32 = 0.4189000129699707
    baseline, hybrid = _valid_pair(
        tmp_path,
        hybrid_overrides={
            "maximum_absolute_steering_rad": observed_float32,
        },
    )

    report = compare_mapless_rh_ab(baseline, hybrid)

    assert report["accepted"] is True
    assert _gate(report, "hybrid_steering_within_limit")["accepted"] is True


def test_steering_tolerance_boundary_is_inclusive_and_excess_fails(tmp_path):
    threshold = HYBRID_STEERING_LIMIT_RAD + STEERING_ABSOLUTE_TOLERANCE_RAD
    baseline, hybrid = _valid_pair(
        tmp_path,
        hybrid_overrides={"maximum_absolute_steering_rad": threshold},
    )
    assert compare_mapless_rh_ab(baseline, hybrid)["accepted"] is True

    _rewrite_metrics(
        hybrid,
        lambda document: document.update(
            maximum_absolute_steering_rad=threshold + 1.0e-12
        ),
    )
    report = compare_mapless_rh_ab(baseline, hybrid)
    assert report["accepted"] is False
    assert report["failures"] == ["hybrid_steering_within_limit"]


@pytest.mark.parametrize(
    "side,field,value,error_fragment",
    [
        ("baseline", "evidence.method", HYBRID_METHOD, "baseline metrics method"),
        ("hybrid", "evidence.method", BASELINE_METHOD, "hybrid metrics method"),
        (
            "baseline",
            "first_lap_time_s",
            None,
            "lap_count is positive",
        ),
        (
            "hybrid",
            "lap_count",
            0,
            "lap_count is zero",
        ),
        (
            "baseline",
            "collision_count",
            True,
            "must be an integer",
        ),
        (
            "hybrid",
            "minimum_clearance_m",
            -0.1,
            "must be non-negative",
        ),
    ],
)
def test_wrong_identity_and_inconsistent_or_invalid_values_are_rejected(
    tmp_path, side, field, value, error_fragment
):
    baseline, hybrid = _valid_pair(tmp_path)
    path = baseline if side == "baseline" else hybrid

    def mutate(document):
        if field == "evidence.method":
            document["evidence"]["method"] = value
        else:
            document[field] = value
        if field == "minimum_clearance_m":
            document["minimum_clearance_measurement"]["clearance_m"] = value

    _rewrite_metrics(path, mutate)

    with pytest.raises(ComparisonInputError, match=error_fragment):
        compare_mapless_rh_ab(baseline, hybrid)


@pytest.mark.parametrize(
    "field",
    [
        "lap_count",
        "first_lap_time_s",
        "collision_count",
        "reset_count",
        "command_finite_violations",
        "minimum_clearance_m",
        "maximum_absolute_steering_rad",
    ],
)
def test_every_comparison_field_is_required(tmp_path, field):
    baseline, hybrid = _valid_pair(tmp_path)
    _rewrite_metrics(baseline, lambda document: document.pop(field))

    with pytest.raises(ComparisonInputError, match="missing required field"):
        compare_mapless_rh_ab(baseline, hybrid)


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf, -math.inf])
def test_nonfinite_json_numbers_are_rejected(tmp_path, nonfinite):
    baseline, hybrid = _valid_pair(tmp_path)
    _rewrite_metrics(
        hybrid,
        lambda document: document.update(minimum_clearance_m=nonfinite),
    )

    with pytest.raises(ComparisonInputError, match="non-finite"):
        compare_mapless_rh_ab(baseline, hybrid)


def test_duplicate_json_keys_and_non_object_roots_are_rejected(tmp_path):
    baseline, hybrid = _valid_pair(tmp_path)
    baseline.write_text(
        '{"lap_count": 1, "lap_count": 2}', encoding="utf-8"
    )
    with pytest.raises(ComparisonInputError, match="duplicate object key"):
        compare_mapless_rh_ab(baseline, hybrid)

    baseline.write_text("[]", encoding="utf-8")
    with pytest.raises(ComparisonInputError, match="root must be an object"):
        compare_mapless_rh_ab(baseline, hybrid)


def test_missing_path_and_directory_are_rejected(tmp_path):
    _, hybrid = _valid_pair(tmp_path)
    with pytest.raises(ComparisonInputError, match="cannot be resolved"):
        compare_mapless_rh_ab(tmp_path / "missing.json", hybrid)
    with pytest.raises(ComparisonInputError, match="not a regular file"):
        compare_mapless_rh_ab(tmp_path, hybrid)


def test_json_and_markdown_outputs_are_deterministic_and_complete(tmp_path):
    baseline, hybrid = _valid_pair(tmp_path)
    report = compare_mapless_rh_ab(baseline, hybrid)
    json_output = tmp_path / "nested" / "report.json"
    markdown_output = tmp_path / "nested" / "report.md"

    write_reports(report, json_output, markdown_output)
    first_json = json_output.read_bytes()
    first_markdown = markdown_output.read_bytes()
    write_reports(report, json_output, markdown_output)

    assert json_output.read_bytes() == first_json
    assert markdown_output.read_bytes() == first_markdown
    assert json.loads(first_json)["status"] == "PASS"
    markdown = first_markdown.decode("utf-8")
    assert "**Status: PASS**" in markdown
    assert "hybrid_faster_first_lap" in markdown
    assert "hybrid_greater_minimum_clearance" in markdown
    assert "hybrid_steering_within_limit" in markdown


def test_markdown_escapes_table_metacharacters():
    report = {
        "status": "PASS",
        "failure_kind": None,
        "baseline": {"path": "base|line", "sha256": "a" * 64},
        "hybrid": {"path": "hybrid", "sha256": "b" * 64},
        "gates": [
            {
                "name": "gate|name",
                "requirement": "one|two\nthree",
                "accepted": True,
                "baseline_value": 1,
                "hybrid_value": 2,
            }
        ],
        "derived": {
            "first_lap_time_improvement_s": 1.0,
            "minimum_clearance_gain_m": 0.1,
            "hybrid_steering_margin_rad": 0.01,
        },
    }

    markdown = render_markdown(report)

    assert "gate\\|name" in markdown
    assert "one\\|two three" in markdown
    assert "base\\|line" in markdown


def test_cli_returns_zero_and_writes_both_reports_on_pass(tmp_path, capsys):
    baseline, hybrid = _valid_pair(tmp_path)
    json_output = tmp_path / "report.json"
    markdown_output = tmp_path / "report.md"

    exit_code = main(
        [
            "--baseline-metrics",
            str(baseline),
            "--hybrid-metrics",
            str(hybrid),
            "--json-out",
            str(json_output),
            "--markdown-out",
            str(markdown_output),
        ]
    )

    assert exit_code == PASS_EXIT_CODE
    assert json.loads(json_output.read_text())["status"] == "PASS"
    assert "**Status: PASS**" in markdown_output.read_text()
    assert capsys.readouterr().out.startswith("PASS:")


def test_cli_returns_one_but_still_writes_reports_on_gate_failure(
    tmp_path, capsys
):
    baseline, hybrid = _valid_pair(
        tmp_path,
        hybrid_overrides={"first_lap_time_s": 10.1},
    )
    json_output = tmp_path / "report.json"
    markdown_output = tmp_path / "report.md"

    exit_code = main(
        [
            "--baseline-metrics",
            str(baseline),
            "--hybrid-metrics",
            str(hybrid),
            "--json-out",
            str(json_output),
            "--markdown-out",
            str(markdown_output),
        ]
    )

    assert exit_code == FAIL_EXIT_CODE
    report = json.loads(json_output.read_text())
    assert report["status"] == "FAIL"
    assert report["failure_kind"] == "comparison"
    assert report["failures"] == ["hybrid_faster_first_lap"]
    assert "hybrid_faster_first_lap" in capsys.readouterr().out


def test_cli_rejects_missing_or_incomplete_input_and_emits_fail_reports(
    tmp_path, capsys
):
    _, hybrid = _valid_pair(tmp_path)
    json_output = tmp_path / "report.json"
    markdown_output = tmp_path / "report.md"

    exit_code = main(
        [
            "--baseline-metrics",
            str(tmp_path / "missing.json"),
            "--hybrid-metrics",
            str(hybrid),
            "--json-out",
            str(json_output),
            "--markdown-out",
            str(markdown_output),
        ]
    )

    assert exit_code == FAIL_EXIT_CODE
    report = json.loads(json_output.read_text())
    assert report["status"] == "FAIL"
    assert report["accepted"] is False
    assert report["failure_kind"] == "invalid_input"
    assert report["failures"] == ["invalid_input"]
    assert "invalid or incomplete" in markdown_output.read_text()
    assert "cannot be resolved" in capsys.readouterr().err


def test_cli_refuses_same_json_and_markdown_destination(tmp_path, capsys):
    baseline, hybrid = _valid_pair(tmp_path)
    output = tmp_path / "same-output"

    exit_code = main(
        [
            "--baseline-metrics",
            str(baseline),
            "--hybrid-metrics",
            str(hybrid),
            "--json-out",
            str(output),
            "--markdown-out",
            str(output),
        ]
    )

    assert exit_code == FAIL_EXIT_CODE
    assert "must be different" in capsys.readouterr().err


def test_setup_registers_mapless_rh_ab_console_entrypoint():
    setup_text = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")

    assert "vda_rhp_compare_mapless_rh_ab = " in setup_text
    assert "vda_rhp_benchmark.mapless_rh_ab_comparator:main" in setup_text
