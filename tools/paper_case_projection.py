#!/usr/bin/env python3
"""Generate one locked paper-baseline case without changing the Battle/v9 path."""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, MutableMapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "config/paper_baseline_campaign.yaml"
for source_root in (
    ROOT / "src/slash_navigation/vda_rhp_core",
    ROOT / "src/slash_sim/vda_rhp_benchmark",
):
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)

from vda_rhp_benchmark.manifest import CaseManifest  # noqa: E402


TRACKS = ("mco", "aut", "gbr")
METHODS = ("battle", "ftg", "disparity", "rhp_fixed", "v9", "global_pp")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mapping(path: Path, label: str) -> MutableMapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("{} must be an existing non-symlink file".format(label))
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, MutableMapping):
        raise ValueError("{} must contain a YAML mapping".format(label))
    return value


def process_by_role(case: Mapping[str, Any], role: str) -> MutableMapping[str, Any]:
    processes = case.get("processes")
    if not isinstance(processes, list):
        raise ValueError("template processes must be a list")
    matches = [
        process
        for process in processes
        if isinstance(process, MutableMapping) and process.get("role") == role
    ]
    if len(matches) != 1:
        raise ValueError("template must contain exactly one {}".format(role))
    return matches[0]


def argv_of(process: Mapping[str, Any], label: str) -> list[str]:
    argv = process.get("argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise ValueError("{} argv must be a list of strings".format(label))
    return argv


def set_parameter(argv: list[str], name: str, value: object) -> None:
    matches = [index for index, item in enumerate(argv) if item.startswith(name + ":=")]
    if len(matches) > 1:
        raise ValueError("duplicate ROS parameter in template: {}".format(name))
    rendered = "{}:={}".format(name, value)
    if matches:
        argv[matches[0]] = rendered
    else:
        argv.extend(("-p", rendered))


def track_assets(map_root: Path, track: str) -> Dict[str, str]:
    map_root = map_root.resolve()
    map_yaml = map_root / (track + ".yaml")
    centerline = map_root / (track + "_centerline.csv")
    metadata = load_mapping(map_yaml, "map YAML")
    image_reference = metadata.get("image")
    if not isinstance(image_reference, str) or not image_reference:
        raise ValueError("map image reference is missing")
    image = Path(image_reference).expanduser()
    if not image.is_absolute():
        image = map_yaml.parent / image
    image = image.resolve()
    expected_image = (map_root / (track + ".png")).resolve()
    if image != expected_image:
        raise ValueError("map YAML binds an unexpected image")
    for path in (map_yaml, image, centerline):
        if path.is_symlink() or not path.is_file():
            raise ValueError("track asset is not a regular file: {}".format(path))
    return {
        "map_base": str((map_root / track).resolve()),
        "map_yaml": str(map_yaml.resolve()),
        "map_image": str(image),
        "centerline_csv": str(centerline.resolve()),
    }


def load_matrix(workspace: Path) -> MutableMapping[str, Any]:
    matrix = load_mapping(
        workspace / "config/paper_baseline_campaign.yaml", "paper matrix"
    )
    if (
        matrix.get("schema") != "fullracing.paper_baseline_campaign"
        or matrix.get("schema_version") != 1
        or matrix.get("execution_mode") != "sequential_only"
    ):
        raise ValueError("paper matrix identity is invalid")
    methods = matrix.get("methods")
    if not isinstance(methods, Mapping) or tuple(methods) != METHODS:
        raise ValueError("paper method registry/order is invalid")
    return matrix


def derive_case(
    workspace: Path,
    map_root: Path,
    track: str,
    method_id: str,
    scan_seed: int,
    duration_s: float,
) -> Dict[str, Any]:
    workspace = workspace.resolve()
    if track not in TRACKS or method_id not in METHODS:
        raise ValueError("unsupported paper track or method")
    if isinstance(scan_seed, bool) or not isinstance(scan_seed, int):
        raise ValueError("scan seed must be an integer")
    if not 0 <= scan_seed <= 0xFFFFFFFF:
        raise ValueError("scan seed must fit uint32")
    if (
        isinstance(duration_s, bool)
        or not isinstance(duration_s, (int, float))
        or not math.isfinite(float(duration_s))
        or not 1.0 <= float(duration_s) <= 120.0
    ):
        raise ValueError("duration must be within 1..120 seconds")
    duration_s = float(duration_s)
    matrix = load_matrix(workspace)
    registry = matrix["methods"][method_id]
    required_registry = {
        "group",
        "method",
        "canonical_template",
        "canonical_template_sha256",
        "executable",
        "ros_domain_id",
        "online_inputs",
        "provenance",
    }
    if not required_registry.issubset(registry):
        raise ValueError("paper method registry entry is incomplete")
    template = (workspace / str(registry["canonical_template"])).resolve()
    if sha256_file(template) != registry["canonical_template_sha256"]:
        raise ValueError("paper canonical template hash changed")
    original = load_mapping(template, "paper canonical template")
    original_controller = copy.deepcopy(process_by_role(original, "controller"))
    controller_argv = argv_of(original_controller, "controller")
    if (
        original.get("track") != "mco"
        or original.get("method") != registry["method"]
        or original.get("seed") != 1
        or original.get("ros_domain_id") != registry["ros_domain_id"]
        or controller_argv[2:4] != registry["executable"]
    ):
        raise ValueError("paper canonical template identity changed")

    conditions = matrix["conditions"]
    assets = track_assets(map_root, track)
    case = copy.deepcopy(original)
    label = str(int(duration_s)) if duration_s.is_integer() else str(duration_s)
    case.update(assets)
    case["case_id"] = "paper_{}_{}_seed{}_{}s".format(
        track, method_id, scan_seed, label
    )
    case["run_id"] = "paper_{}_{}_seed{}_{}s".format(
        method_id, track, scan_seed, label
    )
    case["track"] = track
    case["seed"] = scan_seed
    case["scan_seed"] = scan_seed
    case["start_index"] = int(conditions["simulator_start_index"])
    case["benchmark_hold_until_command"] = bool(
        conditions["benchmark_hold_until_command"]
    )
    case["duration_s"] = duration_s
    case["variant_id"] = method_id
    case["paper_group"] = registry["group"]
    case["paper_provenance"] = registry["provenance"]
    case["paper_case_schema"] = 1
    case["canonical_mco_template"] = str(template)
    case["canonical_mco_template_sha256"] = sha256_file(template)

    simulator = process_by_role(case, "simulator")
    simulator["startup_timeout_s"] = float(conditions["bridge_startup_timeout_s"])
    bridge_argv = argv_of(simulator, "simulator")
    for name, value in (
        ("map_base", assets["map_base"]),
        ("centerline_csv", assets["centerline_csv"]),
        ("scan_seed", scan_seed),
        ("start_index", conditions["simulator_start_index"]),
        (
            "benchmark_hold_until_command",
            str(bool(conditions["benchmark_hold_until_command"])).lower(),
        ),
    ):
        set_parameter(bridge_argv, name, value)

    controller = process_by_role(case, "controller")
    controller_projected_argv = argv_of(controller, "controller")
    if method_id == "global_pp":
        set_parameter(
            controller_projected_argv, "centerline_csv", assets["centerline_csv"]
        )
        set_parameter(
            controller_projected_argv,
            "start_index",
            conditions["simulator_start_index"],
        )
    for process in case["processes"]:
        environment = process.setdefault("environment", {})
        environment["VDA_RHP_CASE_SEED"] = str(scan_seed)

    if controller_projected_argv[2:4] != registry["executable"]:
        raise AssertionError("controller executable changed during projection")
    if method_id != "global_pp" and controller != original_controller:
        expected = copy.deepcopy(original_controller)
        expected.setdefault("environment", {})["VDA_RHP_CASE_SEED"] = str(scan_seed)
        if controller != expected:
            raise AssertionError("mapless controller arguments changed during projection")
    if case.get("topics") != original.get("topics"):
        raise AssertionError("recorded topic surface changed during projection")
    if case["bridge_drive_topic"] != "/drive_sim":
        raise AssertionError("simulator drive topic must remain private")
    if case["planner_drive_topic"] != "/drive_vda_shadow":
        raise AssertionError("controller drive topic must remain shadow-only")
    canonical = CaseManifest.from_dict(case).to_dict()
    if CaseManifest.from_dict(canonical).to_dict() != canonical:
        raise AssertionError("paper manifest normalization is not idempotent")
    return canonical


def write_exclusive(output: Path, case: Mapping[str, Any]) -> None:
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(dict(case), sort_keys=False, allow_unicode=True)
    try:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as error:
        raise FileExistsError("refusing to overwrite manifest: {}".format(output)) from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--scan-seed", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument(
        "--map-root",
        type=Path,
        default=Path(
            os.environ.get(
                "FULLRACING_MAP_ROOT", ROOT / ".deps/simple_f1tenth_drl/maps"
            )
        ),
    )
    arguments = parser.parse_args(argv)
    write_exclusive(
        arguments.output,
        derive_case(
            arguments.workspace,
            arguments.map_root.expanduser(),
            arguments.track,
            arguments.method,
            arguments.scan_seed,
            arguments.duration,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
