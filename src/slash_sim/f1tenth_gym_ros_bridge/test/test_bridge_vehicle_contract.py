from dataclasses import FrozenInstanceError
import hashlib
from pathlib import Path
import re
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from catkin_pkg.package import parse_package

from vda_rhp_core.vehicle_contract import (
    VehicleContract as CoreVehicleContract,
)
from f1tenth_gym_ros_bridge.simulation_state import (
    ScanContract,
    VehicleContract,
    create_f110_environment,
    full_scan_view,
    make_vehicle_contract,
    racing_scan_view,
    resolve_bridge_vehicle_contract,
    scan_contract_from_environment,
)


EXPECTED_GYM_PARAMS = {
    "mu": 1.0489,
    "C_Sf": 4.718,
    "C_Sr": 5.4562,
    "lf": 0.125,
    "lr": 0.125,
    "h": 0.074,
    "m": 3.74,
    "I": 0.04712,
    "s_min": -0.4189,
    "s_max": 0.4189,
    "sv_min": -3.2,
    "sv_max": 3.2,
    "v_switch": 7.319,
    "a_max": 9.51,
    "v_min": -5.0,
    "v_max": 20.0,
    "length": 0.50,
    "width": 0.29,
}

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
VEHICLE_CONTRACT_PATH = (
    WORKSPACE_ROOT
    / "src/slash_navigation/vda_rhp_planner/config/vehicle.yaml"
)


def vehicle_contract_sha256():
    return hashlib.sha256(VEHICLE_CONTRACT_PATH.read_bytes()).hexdigest()


def legacy_vehicle_parameters(**changes):
    parameters = {
        "length_m": 0.50,
        "width_m": 0.29,
        "wheelbase_m": 0.25,
        "lf_m": 0.125,
        "lr_m": 0.125,
        "laser_x_offset_m": 0.12,
    }
    parameters.update(changes)
    return parameters


def required_contract():
    return make_vehicle_contract(
        length_m=0.50,
        width_m=0.29,
        wheelbase_m=0.25,
        lf_m=0.125,
        lr_m=0.125,
        lidar_dist_m=0.12,
    )


def test_bridge_manifest_is_a_valid_ament_python_package():
    package = Path(__file__).resolve().parents[1]

    manifest = parse_package(str(package / "package.xml"))

    assert manifest.name == "f1tenth_gym_ros_bridge"
    assert manifest.get_build_type() == "ament_python"
    assert {
        "python3-numpy",
        "python3-yaml",
        "python3-pil",
    }.issubset({dependency.name for dependency in manifest.exec_depends})


def test_python_metadata_declares_every_direct_non_ros_dependency():
    package = Path(__file__).resolve().parents[1]
    captured = {}

    def capture_setup(**kwargs):
        captured.update(kwargs)

    with patch("setuptools.setup", capture_setup):
        runpy.run_path(str(package / "setup.py"), run_name="__main__")

    normalized = {
        re.split(r"[<>=!~ ]", requirement, maxsplit=1)[0]
        .lower()
        .replace("_", "-")
        for requirement in captured["install_requires"]
    }
    assert {
        "gym",
        "numpy",
        "pyyaml",
        "pillow",
        "f110-gym",
    }.issubset(normalized)


def fake_f110_environment(
    *,
    beam_count=5,
    fov_rad=4.0,
    max_range_m=30.0,
    agent_count=2,
):
    angle_increment = fov_rad / (beam_count - 1)
    scanner = SimpleNamespace(
        num_beams=beam_count,
        fov=fov_rad,
        angle_increment=angle_increment,
        max_range=max_range_m,
    )
    scan_angles = np.linspace(-0.5 * fov_rad, 0.5 * fov_rad, beam_count)
    upstream_side_distances = np.full(beam_count, 0.125, dtype=np.float64)
    agents = [
        SimpleNamespace(
            num_beams=beam_count,
            fov=fov_rad,
            scan_simulator=scanner,
            scan_angles=scan_angles.copy(),
            side_distances=upstream_side_distances,
            params=dict(EXPECTED_GYM_PARAMS),
            lidar_dist=0.12,
        )
        for _ in range(agent_count)
    ]
    simulator = SimpleNamespace(
        agents=agents,
        ego_idx=0,
        params=dict(EXPECTED_GYM_PARAMS),
    )
    unwrapped = SimpleNamespace(
        sim=simulator,
        ego_idx=0,
        params=dict(EXPECTED_GYM_PARAMS),
        lidar_dist=0.12,
    )
    return SimpleNamespace(unwrapped=unwrapped)


def create_from_resolved_environment(environment):
    return create_f110_environment(
        lambda _environment_id, **_kwargs: environment,
        map_base="/tracks/Spielberg_map",
        map_ext=".png",
        num_agents=len(environment.unwrapped.sim.agents),
        timestep=0.01,
        vehicle_contract=required_contract(),
    )


def test_environment_factory_passes_explicit_scan_seed_to_gym():
    environment = fake_f110_environment()
    captured = {}

    def make_environment(_environment_id, **kwargs):
        captured.update(kwargs)
        return environment

    created = create_f110_environment(
        make_environment,
        map_base="/tracks/Spielberg_map",
        map_ext=".png",
        num_agents=2,
        timestep=0.01,
        vehicle_contract=required_contract(),
        scan_seed=23456,
    )

    assert created is environment
    assert captured["seed"] == 23456


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5, "12345"])
def test_environment_factory_rejects_invalid_scan_seed(seed):
    environment = fake_f110_environment()
    with pytest.raises(ValueError, match="scan_seed"):
        create_f110_environment(
            lambda _environment_id, **_kwargs: environment,
            map_base="/tracks/Spielberg_map",
            map_ext=".png",
            num_agents=2,
            timestep=0.01,
            vehicle_contract=required_contract(),
            scan_seed=seed,
        )


def introduce_resolved_contract_fault(environment, fault):
    unwrapped = environment.unwrapped
    simulator = unwrapped.sim
    if fault == "environment_params_drift":
        unwrapped.params["length"] = 9.0
    elif fault == "environment_params_missing":
        del unwrapped.params
    elif fault == "simulator_params_drift":
        simulator.params["width"] = 9.0
    elif fault == "simulator_params_malformed":
        simulator.params = []
    elif fault == "agent_0_params_drift":
        simulator.agents[0].params["C_Sf"] = 9.0
    elif fault == "agent_0_params_missing_field":
        del simulator.agents[0].params["mu"]
    elif fault == "agent_1_params_malformed":
        simulator.agents[1].params = {"length": float("nan")}
    elif fault == "environment_lidar_drift":
        unwrapped.lidar_dist = 8.0
    elif fault == "environment_lidar_missing":
        del unwrapped.lidar_dist
    elif fault == "agent_0_lidar_drift":
        simulator.agents[0].lidar_dist = 8.0
    elif fault == "agent_0_lidar_missing":
        del simulator.agents[0].lidar_dist
    elif fault == "agent_1_lidar_malformed":
        simulator.agents[1].lidar_dist = "0.12"
    else:  # pragma: no cover - protects the test helper itself
        raise AssertionError("unknown fault {}".format(fault))


@pytest.mark.parametrize(
    "fault, surface",
    [
        ("environment_params_drift", "environment params"),
        ("environment_params_missing", "environment params"),
        ("simulator_params_drift", "simulator params"),
        ("simulator_params_malformed", "simulator params"),
        ("agent_0_params_drift", "agent 0 params"),
        ("agent_0_params_missing_field", "agent 0 params"),
        ("agent_1_params_malformed", "agent 1 params"),
        ("environment_lidar_drift", "environment lidar_dist"),
        ("environment_lidar_missing", "environment lidar_dist"),
        ("agent_0_lidar_drift", "agent 0 lidar_dist"),
        ("agent_0_lidar_missing", "agent 0 lidar_dist"),
        ("agent_1_lidar_malformed", "agent 1 lidar_dist"),
    ],
)
def test_environment_factory_fails_closed_on_resolved_contract_faults(
    fault, surface
):
    environment = fake_f110_environment()
    introduce_resolved_contract_fault(environment, fault)

    with pytest.raises(ValueError, match=surface):
        create_from_resolved_environment(environment)


def test_environment_factory_replaces_wall_ttc_with_exact_lidar_rectangle():
    environment = fake_f110_environment(
        beam_count=5,
        fov_rad=2.0 * np.pi,
    )

    created = create_from_resolved_environment(environment)

    expected = np.array([0.37, 0.145, 0.13, 0.145, 0.37])
    agents = created.unwrapped.sim.agents
    for agent in agents:
        np.testing.assert_allclose(agent.side_distances, expected, atol=1.0e-12)
        assert agent.side_distances.flags.writeable is False
        with pytest.raises(ValueError):
            agent.side_distances[0] = 0.0
    assert agents[0].side_distances is not agents[1].side_distances
    assert not np.shares_memory(
        agents[0].side_distances,
        agents[1].side_distances,
    )


def fake_scan_environment(
    *,
    beam_count=5,
    fov_rad=4.0,
    angle_increment_rad=1.0,
    max_range_m=30.0,
    agent_beam_count=None,
    agent_fov_rad=None,
    simulator_ego_index=0,
):
    environment = fake_f110_environment(
        beam_count=beam_count,
        fov_rad=fov_rad,
        max_range_m=max_range_m,
    )
    scanner = environment.unwrapped.sim.agents[0].scan_simulator
    scanner.angle_increment = angle_increment_rad
    environment.unwrapped.sim.agents[0].num_beams = (
        beam_count if agent_beam_count is None else agent_beam_count
    )
    environment.unwrapped.sim.agents[0].fov = (
        fov_rad if agent_fov_rad is None else agent_fov_rad
    )
    environment.unwrapped.sim.ego_idx = simulator_ego_index
    return environment


def test_bridge_reexports_the_canonical_core_vehicle_contract():
    assert VehicleContract is CoreVehicleContract


def test_benchmark_mode_loads_hash_bound_vehicle_contract_and_audits_legacy():
    contract = resolve_bridge_vehicle_contract(
        benchmark_mode=True,
        vehicle_contract_path=VEHICLE_CONTRACT_PATH,
        vehicle_contract_sha256=vehicle_contract_sha256(),
        legacy_geometry=legacy_vehicle_parameters(),
    )

    assert contract.to_dict() == yaml.safe_load(
        VEHICLE_CONTRACT_PATH.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "path, digest",
    [
        ("", ""),
        (VEHICLE_CONTRACT_PATH, ""),
        ("", "0" * 64),
    ],
)
def test_benchmark_mode_requires_both_vehicle_file_bindings(path, digest):
    with pytest.raises(ValueError, match="vehicle_contract_(path|sha256)"):
        resolve_bridge_vehicle_contract(
            benchmark_mode=True,
            vehicle_contract_path=path,
            vehicle_contract_sha256=digest,
            legacy_geometry=legacy_vehicle_parameters(),
        )


def test_hash_bound_contract_rejects_legacy_geometry_drift():
    with pytest.raises(ValueError, match="legacy vehicle parameters.*width_m"):
        resolve_bridge_vehicle_contract(
            benchmark_mode=True,
            vehicle_contract_path=VEHICLE_CONTRACT_PATH,
            vehicle_contract_sha256=vehicle_contract_sha256(),
            legacy_geometry=legacy_vehicle_parameters(width_m=0.31),
        )


def test_contract_preserves_every_gym_dynamic_default():
    contract = required_contract()

    assert contract.gym_params() == EXPECTED_GYM_PARAMS
    assert contract.lidar_dist_m == 0.12
    assert contract.wheelbase_m == 0.25


def test_environment_factory_receives_explicit_params_and_lidar_distance():
    calls = []

    def capture_make(environment_id, **kwargs):
        calls.append((environment_id, kwargs))
        return fake_f110_environment(agent_count=1)

    created = create_f110_environment(
        capture_make,
        map_base="/tracks/Spielberg_map",
        map_ext=".png",
        num_agents=1,
        timestep=0.01,
        vehicle_contract=required_contract(),
    )

    assert created is not None
    assert calls == [
        (
            "f110-v0",
            {
                "map": "/tracks/Spielberg_map",
                "map_ext": ".png",
                "num_agents": 1,
                    "timestep": 0.01,
                    "params": EXPECTED_GYM_PARAMS,
                    "lidar_dist": 0.12,
                    "seed": 12345,
                },
        )
    ]
    assert calls[0][1]["params"]["length"] != 0.58
    assert calls[0][1]["params"]["width"] != 0.31
    wheelbase = calls[0][1]["params"]["lf"] + calls[0][1]["params"]["lr"]
    assert wheelbase != 0.3302
    assert calls[0][1]["lidar_dist"] != 0.0


def test_environment_factory_revalidates_forged_contract_before_gym_make():
    valid = required_contract()
    forged = object.__new__(VehicleContract)
    for name, value in valid.__dict__.items():
        object.__setattr__(forged, name, value)
    object.__setattr__(forged, "width_m", 9.0)
    calls = []

    with pytest.raises(ValueError, match="width_m"):
        create_f110_environment(
            lambda *args, **kwargs: calls.append((args, kwargs)),
            map_base="/tracks/Spielberg_map",
            map_ext=".png",
            num_agents=1,
            timestep=0.01,
            vehicle_contract=forged,
        )

    assert calls == []


def test_scan_contract_reads_and_cross_validates_the_unwrapped_ego_agent():
    contract = scan_contract_from_environment(fake_scan_environment())

    assert contract == ScanContract(
        beam_count=5,
        fov_rad=4.0,
        angle_increment_rad=1.0,
        max_range_m=30.0,
    )
    with pytest.raises(FrozenInstanceError):
        contract.fov_rad = 6.28


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"agent_beam_count": 4}, "beam_count"),
        ({"agent_fov_rad": 3.0}, "fov"),
        ({"angle_increment_rad": 0.9}, "increment"),
        ({"max_range_m": 0.0}, "max_range"),
        ({"simulator_ego_index": 1}, "ego"),
    ],
)
def test_scan_contract_fails_closed_on_environment_disagreement(changes, message):
    with pytest.raises(ValueError, match=message):
        scan_contract_from_environment(fake_scan_environment(**changes))


def test_full_scan_view_uses_real_fov_increment_and_range_limit():
    contract = ScanContract(
        beam_count=5,
        fov_rad=4.0,
        angle_increment_rad=1.0,
        max_range_m=30.0,
    )

    view = full_scan_view(contract, [0.0, 10.0, 20.0, 30.0, 40.0])

    assert view.ranges == (0.0, 10.0, 20.0, 30.0, 30.0)
    assert view.angle_min_rad == -2.0
    assert view.angle_increment_rad == 1.0
    assert view.angle_max_rad == 2.0
    assert view.max_range_m == 30.0


def test_full_scan_view_rejects_range_count_mismatch():
    contract = ScanContract(5, 4.0, 1.0, 30.0)

    with pytest.raises(ValueError, match="range.*beam_count"):
        full_scan_view(contract, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize("invalid_range", [float("nan"), float("inf")])
def test_full_scan_view_rejects_nonfinite_simulator_ranges(invalid_range):
    contract = ScanContract(5, 4.0, 1.0, 30.0)

    with pytest.raises(ValueError, match="finite"):
        full_scan_view(contract, [1.0, 2.0, invalid_range, 4.0, 5.0])


def test_racing_scan_view_resamples_only_inside_the_real_fov():
    contract = ScanContract(5, 4.0, 1.0, 30.0)

    view = racing_scan_view(
        contract,
        [0.0, 10.0, 20.0, 30.0, 40.0],
        half_angle_rad=1.0,
        racing_beams=3,
    )

    assert view.ranges == (10.0, 20.0, 30.0)
    assert view.angle_min_rad == -1.0
    assert view.angle_increment_rad == 1.0
    assert view.angle_max_rad == 1.0
    assert view.max_range_m == 30.0


@pytest.mark.parametrize(
    "half_angle_rad, racing_beams, message",
    [
        (2.01, 3, "half_angle"),
        (float("nan"), 3, "half_angle"),
        (1.0, 1, "racing_beams"),
    ],
)
def test_racing_scan_view_rejects_invalid_window(
    half_angle_rad, racing_beams, message
):
    contract = ScanContract(5, 4.0, 1.0, 30.0)

    with pytest.raises(ValueError, match=message):
        racing_scan_view(
            contract,
            [0.0, 10.0, 20.0, 30.0, 40.0],
            half_angle_rad=half_angle_rad,
            racing_beams=racing_beams,
        )


def test_contract_is_immutable_and_returned_gym_params_cannot_mutate_it():
    contract = required_contract()

    with pytest.raises(FrozenInstanceError):
        contract.length_m = 0.58

    parameters = contract.gym_params()
    parameters["length"] = 0.58
    assert contract.gym_params()["length"] == 0.50


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"length_m": 0.58}, "length_m"),
        ({"width_m": 0.31}, "width_m"),
        ({"wheelbase_m": 0.3302}, "wheelbase_m"),
        ({"lf_m": 0.15875}, "lf_m"),
        ({"lr_m": 0.17145}, "lr_m"),
        ({"lidar_dist_m": 0.0}, "lidar_dist_m"),
        ({"wheelbase_m": 0.25, "lf_m": 0.10, "lr_m": 0.10}, "lf_m"),
        ({"width_m": float("nan")}, "width_m"),
    ],
)
def test_contract_fails_closed_on_geometry_drift(changes, message):
    values = {
        "length_m": 0.50,
        "width_m": 0.29,
        "wheelbase_m": 0.25,
        "lf_m": 0.125,
        "lr_m": 0.125,
        "lidar_dist_m": 0.12,
    }
    values.update(changes)

    with pytest.raises(ValueError, match=message):
        make_vehicle_contract(**values)


def test_vehicle_contract_cannot_be_constructed_without_validation():
    with pytest.raises(ValueError, match="length_m"):
        VehicleContract(
            length_m=0.58,
            width_m=0.29,
            wheelbase_m=0.25,
            lf_m=0.125,
            lr_m=0.125,
            lidar_dist_m=0.12,
        )


def test_bridge_wires_physics_tf_and_marker_to_the_same_contract():
    package = Path(__file__).resolve().parents[1]
    source = (
        package / "f1tenth_gym_ros_bridge/gym_bridge_node.py"
    ).read_text(encoding="utf-8")

    assert "self.vehicle_contract = resolve_bridge_vehicle_contract(" in source
    assert 'self.declare_parameter("vehicle_contract_path", "")' in source
    assert 'self.declare_parameter("vehicle_contract_sha256", "")' in source
    assert "self.env = create_f110_environment(" in source
    assert "self.env = gym.make(" not in source
    assert "x=self.vehicle_contract.lidar_dist_m" in source
    assert "marker.scale.x = self.vehicle_contract.length_m" in source
    assert "marker.scale.y = self.vehicle_contract.width_m" in source


def test_spielberg_manifest_explicitly_passes_the_resolved_vehicle_contract():
    slash_sim = Path(__file__).resolve().parents[2]
    path = slash_sim / "vda_rhp_benchmark/config/cases/spielberg_shadow.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert manifest["vehicle_length"] == 0.50
    assert manifest["vehicle_width"] == 0.29
    assert manifest["vehicle_wheelbase"] == 0.25
    assert manifest["vehicle_lf"] == 0.125
    assert manifest["vehicle_lr"] == 0.125
    assert manifest["laser_x_offset"] == 0.12
    assert manifest["vehicle_contract_path"] == (
        "package://vda_rhp_planner/config/vehicle.yaml"
    )
    assert manifest["vehicle_contract_sha256"] == vehicle_contract_sha256()

    bridge = next(
        item for item in manifest["processes"] if item["name"] == "bridge"
    )
    argv = bridge["argv"]
    explicit_parameters = {
        argv[index + 1]
        for index, token in enumerate(argv[:-1])
        if token == "-p"
    }
    assert {
        "vehicle_length:=0.50",
        "vehicle_width:=0.29",
        "vehicle_wheelbase:=0.25",
        "vehicle_lf:=0.125",
        "vehicle_lr:=0.125",
        "laser_x_offset:=0.12",
        "vehicle_contract_path:={}".format(
            manifest["vehicle_contract_path"]
        ),
        "vehicle_contract_sha256:={}".format(
            manifest["vehicle_contract_sha256"]
        ),
    }.issubset(explicit_parameters)
