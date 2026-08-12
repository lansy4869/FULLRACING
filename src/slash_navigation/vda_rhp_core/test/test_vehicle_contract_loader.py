from dataclasses import FrozenInstanceError
from dataclasses import replace
import hashlib
import math
from pathlib import Path

import pytest

from vda_rhp_core.vehicle_contract import (
    F110_DEFAULT_DYNAMICS,
    VehicleContract,
    VehicleDynamics,
    VehicleGeometry,
    VehicleMetadata,
    VehicleSafety,
    VehicleSteering,
    load_vehicle_contract,
)


ROOT = Path(__file__).resolve().parents[4]
CANONICAL_PATH = (
    ROOT / "src/slash_navigation/vda_rhp_planner/config/vehicle.yaml"
)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path=CANONICAL_PATH):
    return load_vehicle_contract(path, expected_sha256=_digest(path))


def test_loader_resolves_every_exact_typed_surface_and_derived_value():
    contract = _load()

    assert isinstance(contract, VehicleContract)
    assert contract.geometry == VehicleGeometry(
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        length_m=0.50,
        width_m=0.29,
        laser_x_offset_m=0.12,
        lidar_dist_m=0.12,
    )
    assert contract.safety == VehicleSafety(0.43, 0.10)
    assert contract.steering == VehicleSteering(0.42, 1.40, 3.0)
    assert contract.dynamics == VehicleDynamics(3.0, 5.0, 6.0, 5.0)
    assert contract.f110_params == F110_DEFAULT_DYNAMICS
    assert contract.metadata == VehicleMetadata(
        "existing_f1tenth_and_validated_mincurv_configuration",
        "SIMULATION_ONLY_PROVISIONAL_FOR_HARDWARE",
    )
    assert contract.maximum_curvature_inv_m == pytest.approx(
        math.tan(0.42) / 0.25
    )
    assert contract.maximum_steering_rate_radps == 1.40
    assert contract.maximum_acceleration_mps2 == 3.0
    assert contract.conservative_brake_deceleration_mps2 == 5.0
    assert contract.hardware_speed_limit_mps == 5.0
    assert contract.planner_geometry == {
        "length_m": 0.50,
        "width_m": 0.29,
        "wheelbase_m": 0.25,
        "lf_m": 0.125,
        "lr_m": 0.125,
        "laser_x_offset_m": 0.12,
    }
    assert contract.evaluator_geometry == {
        "vehicle_length_m": 0.50,
        "vehicle_width_m": 0.29,
        "laser_x_offset_m": 0.12,
    }

    with pytest.raises(FrozenInstanceError):
        contract.safety.minimum_footprint_clearance_m = 0.0
    with pytest.raises(TypeError):
        contract.f110_params["mu"] = 0.0
    with pytest.raises(TypeError):
        contract.planner_geometry["width_m"] = 0.31
    with pytest.raises(TypeError):
        contract.evaluator_geometry["vehicle_width_m"] = 0.31

    serialized = contract.to_dict()
    assert serialized == yaml_safe_load(CANONICAL_PATH)
    serialized["geometry"]["vehicle_width_m"] = 9.0
    assert contract.to_dict()["geometry"]["vehicle_width_m"] == 0.29


def yaml_safe_load(path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_semantic_equality_validates_the_complete_contract():
    contract = _load()

    assert contract.semantically_equal(_load())
    assert not contract.semantically_equal(
        replace(contract, minimum_footprint_clearance_m=0.44)
    )
    assert not contract.semantically_equal(object())


def test_loader_requires_the_expected_file_digest(tmp_path):
    copied = tmp_path / "vehicle.yaml"
    copied.write_bytes(CANONICAL_PATH.read_bytes())

    with pytest.raises(ValueError, match="SHA256"):
        load_vehicle_contract(copied, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="expected_sha256"):
        load_vehicle_contract(copied, expected_sha256="not-a-digest")


def test_loader_rejects_a_final_path_symlink_even_when_target_hash_matches(
    tmp_path,
):
    copied = tmp_path / "vehicle.yaml"
    copied.write_bytes(CANONICAL_PATH.read_bytes())
    linked = tmp_path / "vehicle-link.yaml"
    linked.symlink_to(copied)

    with pytest.raises(ValueError, match="symlink"):
        load_vehicle_contract(linked, expected_sha256=_digest(copied))


def test_loader_rejects_non_regular_files_before_reading(tmp_path):
    directory = tmp_path / "vehicle.yaml"
    directory.mkdir()

    with pytest.raises(ValueError, match="regular file"):
        load_vehicle_contract(directory, expected_sha256="0" * 64)


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("  vehicle_width_m: 0.29\n", "", "missing"),
        (
            "  vehicle_width_m: 0.29\n",
            "  vehicle_width_m: 0.29\n  mystery_m: 1.0\n",
            "extra",
        ),
        (
            "  vehicle_width_m: 0.29\n",
            "  vehicle_width_m: 0.29\n  vehicle_width_m: 0.29\n",
            "duplicate",
        ),
        ("  wheelbase_m: 0.25\n", "  wheelbase_m: true\n", "wheelbase_m"),
        ("  wheelbase_m: 0.25\n", "  wheelbase_m: .nan\n", "wheelbase_m"),
        ("  lr_m: 0.125\n", "  lr_m: 0.120\n", "wheelbase_m"),
        (
            "  lidar_dist_m: 0.12\n",
            "  lidar_dist_m: 0.11\n",
            "laser_x_offset_m",
        ),
        ("  mu: 1.0489\n", "  mu: 1.0\n", "f110_dynamics.mu"),
    ],
)
def test_loader_rejects_malformed_or_drifted_contracts(
    tmp_path, old, new, message
):
    path = tmp_path / "vehicle.yaml"
    contents = CANONICAL_PATH.read_text(encoding="utf-8")
    assert old in contents
    path.write_text(contents.replace(old, new, 1), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _load(path)


def test_loader_runtime_audit_cross_checks_all_derived_surfaces():
    contract = _load()

    contract.verify_runtime(
        gym_params=contract.gym_params(),
        planner_geometry=contract.planner_geometry,
        base_to_laser_x_m=0.12,
        scan_origin_x_m=0.12,
        evaluator_geometry=contract.evaluator_geometry,
    )

    with pytest.raises(ValueError, match="planner_geometry"):
        contract.verify_runtime(
            gym_params=contract.gym_params(),
            planner_geometry={**contract.planner_geometry, "width_m": 0.31},
            base_to_laser_x_m=0.12,
            scan_origin_x_m=0.12,
            evaluator_geometry=contract.evaluator_geometry,
        )
