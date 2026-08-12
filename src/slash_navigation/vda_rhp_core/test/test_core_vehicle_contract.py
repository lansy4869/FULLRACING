from dataclasses import FrozenInstanceError

import pytest

from vda_rhp_core.vehicle_contract import (
    F110_DEFAULT_DYNAMICS,
    RESOLVED_VEHICLE_PARAMETERS,
    VehicleContract,
    make_vehicle_contract,
)


def resolved_contract():
    return make_vehicle_contract(
        length_m=0.50,
        width_m=0.29,
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        lidar_dist_m=0.12,
    )


def test_canonical_vehicle_contract_matches_gym_and_ros_parameter_values():
    contract = resolved_contract()

    assert RESOLVED_VEHICLE_PARAMETERS == {
        "vehicle_length": 0.50,
        "vehicle_width": 0.29,
        "vehicle_wheelbase": 0.25,
        "vehicle_lf": 0.125,
        "vehicle_lr": 0.125,
        "laser_x_offset": 0.12,
    }
    assert contract.gym_params() == {
        **F110_DEFAULT_DYNAMICS,
        "lf": 0.125,
        "lr": 0.125,
        "length": 0.50,
        "width": 0.29,
    }


def test_contract_and_canonical_mappings_are_immutable():
    contract = resolved_contract()

    with pytest.raises(FrozenInstanceError):
        contract.length_m = 0.58
    with pytest.raises(TypeError):
        RESOLVED_VEHICLE_PARAMETERS["vehicle_length"] = 0.58
    with pytest.raises(TypeError):
        F110_DEFAULT_DYNAMICS["mu"] = 0.0

    copied = contract.gym_params()
    copied["length"] = 0.58
    assert contract.gym_params()["length"] == 0.50


@pytest.mark.parametrize(
    "changes, field",
    [
        ({"length_m": 0.58}, "length_m"),
        ({"width_m": 0.31}, "width_m"),
        ({"wheelbase_m": 0.3302}, "wheelbase_m"),
        ({"lf_m": 0.15875}, "lf_m"),
        ({"lr_m": 0.17145}, "lr_m"),
        ({"lidar_dist_m": 0.0}, "lidar_dist_m"),
        ({"width_m": float("nan")}, "width_m"),
    ],
)
def test_contract_rejects_any_geometry_drift(changes, field):
    values = {
        "length_m": 0.50,
        "width_m": 0.29,
        "wheelbase_m": 0.25,
        "lf_m": 0.125,
        "lr_m": 0.125,
        "lidar_dist_m": 0.12,
    }
    values.update(changes)

    with pytest.raises(ValueError, match=field):
        make_vehicle_contract(**values)


def test_direct_dataclass_construction_cannot_bypass_validation():
    with pytest.raises(ValueError, match="wheelbase_m"):
        VehicleContract(
            length_m=0.50,
            width_m=0.29,
            wheelbase_m=0.3302,
            lf_m=0.125,
            lr_m=0.125,
            lidar_dist_m=0.12,
        )
