"""Safety-critical bindings shared by every formal VDA-RHP case."""

from pathlib import Path

import pytest
import yaml

from vda_rhp_benchmark.manifest import CaseManifest, ros_parameters


CASES_ROOT = Path(__file__).resolve().parents[1] / "config/cases"
FORMAL_CASES = (
    "aut_rhp_adaptive_lap.yaml",
    "aut_rhp_fixed_lap.yaml",
    "mco_rhp_adaptive_60s.yaml",
    "mco_rhp_adaptive_lap.yaml",
    "mco_rhp_fixed_60s.yaml",
    "mco_rhp_fixed_lap.yaml",
)


@pytest.mark.parametrize("name", FORMAL_CASES)
def test_formal_case_binds_local_horizon_and_private_drive_authority(name):
    raw = yaml.safe_load((CASES_ROOT / name).read_text(encoding="utf-8"))
    manifest = CaseManifest.from_dict(raw)
    controller = next(
        process for process in manifest.processes if process.role == "controller"
    )
    bridge = next(
        process for process in manifest.processes if process.role == "simulator"
    )
    parameters = ros_parameters(controller.argv)
    bridge_parameters = ros_parameters(bridge.argv)

    assert bridge_parameters["timestep"] == "0.02"
    assert bridge.argv.count("timestep:=0.02") == 1
    assert parameters["maximum_local_horizon_m"] == "4.0"
    assert controller.argv.count("maximum_local_horizon_m:=4.0") == 1
    assert parameters["minimum_segments"] == "3"
    assert controller.argv.count("minimum_segments:=3") == 1
    assert parameters["minimum_remaining_distance_m"] == "0.35"
    assert (
        controller.argv.count("minimum_remaining_distance_m:=0.35")
        == 1
    )
    assert parameters["adaptive_minimum_fresh_clearance_m"] == "0.53"
    assert (
        controller.argv.count(
            "adaptive_minimum_fresh_clearance_m:=0.53"
        )
        == 1
    )
    assert parameters["adaptive_minimum_committed_progress"] == "0.30"
    assert (
        controller.argv.count(
            "adaptive_minimum_committed_progress:=0.30"
        )
        == 1
    )
    assert parameters["boundary_position_half_window_points"] == "2"
    assert (
        controller.argv.count("boundary_position_half_window_points:=2")
        == 1
    )
    assert parameters["boundary_tangent_half_window_points"] == "3"
    assert (
        controller.argv.count("boundary_tangent_half_window_points:=3") == 1
    )
    assert dict(controller.environment) == {
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    assert manifest.planner_drive_topic == "/drive_vda_shadow"
    assert manifest.bridge_drive_topic == "/drive_sim"
    assert "/drive" not in manifest.topics
    assert all(
        token != "/drive"
        for process in manifest.processes
        for token in process.argv
    )
