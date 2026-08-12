#!/usr/bin/env python3
"""Generate one path-resolved Battle or v9 simulation manifest without ROS."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, MutableMapping, Sequence, Tuple

import yaml


ROOT = Path(__file__).resolve().parents[1]
for source_root in (
    ROOT / "src/slash_navigation/vda_rhp_core",
    ROOT / "src/slash_sim/vda_rhp_benchmark",
):
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)

from vda_rhp_benchmark.manifest import CaseManifest  # noqa: E402


TRACKS = ("mco", "aut", "gbr")
SCAN_SEED = 12345
START_INDEX = 1


@dataclass(frozen=True)
class Variant:
    template: str
    method: str
    executable: Tuple[str, str]
    domain: int


VARIANTS: Mapping[str, Variant] = {
    "battle": Variant(
        "mco_battle_fast2_baseline_lap.yaml",
        "battle_fast2_download_baseline",
        ("vda_rhp_benchmark", "vda_rhp_battle_fast2_baseline"),
        149,
    ),
    "v9": Variant(
        "mco_mapless_rh_local_time_gain_lap.yaml",
        "mapless_rh_local_time_gain_v9",
        ("spaceracing_2026", "mapless_rh_local_time_gain"),
        162,
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mapping(path: Path, label: str) -> MutableMapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("{} must be an existing non-symlink file: {}".format(label, path))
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
    map_base = map_root / track
    map_yaml = map_root / (track + ".yaml")
    centerline = map_root / (track + "_centerline.csv")
    metadata = load_mapping(map_yaml, "map YAML")
    image_reference = metadata.get("image")
    if not isinstance(image_reference, str) or not image_reference:
        raise ValueError("map image reference is missing: {}".format(map_yaml))
    map_image = Path(image_reference).expanduser()
    if not map_image.is_absolute():
        map_image = map_yaml.parent / map_image
    map_image = map_image.resolve()
    expected_image = (map_root / (track + ".png")).resolve()
    if map_image != expected_image:
        raise ValueError("map YAML does not bind the expected {}.png".format(track))
    for label, path in (
        ("map YAML", map_yaml),
        ("map image", map_image),
        ("centerline", centerline),
    ):
        if path.is_symlink() or not path.is_file():
            raise ValueError("{} must be an existing non-symlink file: {}".format(label, path))
    return {
        "map_base": str(map_base.resolve()),
        "map_yaml": str(map_yaml.resolve()),
        "map_image": str(map_image),
        "centerline_csv": str(centerline.resolve()),
    }


def derive_case(
    workspace: Path,
    map_root: Path,
    track: str,
    variant_id: str,
    duration_s: float,
) -> Dict[str, Any]:
    workspace = workspace.resolve()
    if track not in TRACKS:
        raise ValueError("unsupported track: {}".format(track))
    if variant_id not in VARIANTS:
        raise ValueError("unsupported variant: {}".format(variant_id))
    if not 1.0 <= duration_s <= 120.0:
        raise ValueError("duration must be within 1..120 seconds")
    variant = VARIANTS[variant_id]
    matrix = load_mapping(
        workspace / "config/full_sim_matrix.yaml", "FULLRACING simulation matrix"
    )
    locked_variant = matrix.get("variants", {}).get(variant_id, {})
    locked_templates = matrix.get("canonical_template_sha256", {})
    conditions = matrix.get("conditions", {})
    bridge_startup_timeout_s = conditions.get("bridge_startup_timeout_s")
    if (
        isinstance(bridge_startup_timeout_s, bool)
        or not isinstance(bridge_startup_timeout_s, (int, float))
        or not math.isfinite(float(bridge_startup_timeout_s))
        or not 30.0 <= float(bridge_startup_timeout_s) <= 300.0
    ):
        raise ValueError("matrix bridge startup timeout must be within 30..300 seconds")
    if (
        locked_variant.get("method") != variant.method
        or locked_variant.get("ros_domain_id") != variant.domain
        or Path(str(locked_variant.get("canonical_template", ""))).name
        != variant.template
    ):
        raise ValueError("generator registry disagrees with the simulation matrix")
    template = (
        workspace
        / "src/slash_sim/vda_rhp_benchmark/config/cases"
        / variant.template
    ).resolve()
    original = load_mapping(template, "canonical template")
    if sha256_file(template) != locked_templates.get(variant_id):
        raise ValueError("canonical template differs from the simulation matrix lock")
    if (
        original.get("track") != "mco"
        or original.get("method") != variant.method
        or original.get("seed") != 1
        or original.get("ros_domain_id") != variant.domain
    ):
        raise ValueError("canonical template identity changed")
    original_controller = copy.deepcopy(process_by_role(original, "controller"))
    controller_argv = argv_of(original_controller, "controller")
    if tuple(controller_argv[2:4]) != variant.executable:
        raise ValueError("canonical controller executable changed")

    case = copy.deepcopy(original)
    assets = track_assets(map_root, track)
    duration_label = str(int(duration_s)) if duration_s.is_integer() else str(duration_s)
    case.update(assets)
    case["case_id"] = "{}_{}_{}s".format(track, variant_id, duration_label)
    case["run_id"] = "fullracing_{}_{}_{}s".format(variant_id, track, duration_label)
    case["track"] = track
    case["seed"] = SCAN_SEED
    case["scan_seed"] = SCAN_SEED
    case["start_index"] = START_INDEX
    case["duration_s"] = float(duration_s)
    case["ros_domain_id"] = variant.domain
    case["variant_id"] = variant_id
    case["fullracing_derivation_schema"] = 1
    case["canonical_mco_template"] = str(template)
    case["canonical_mco_template_sha256"] = sha256_file(template)

    bridge_process = process_by_role(case, "simulator")
    bridge_process["startup_timeout_s"] = float(bridge_startup_timeout_s)
    case["fullracing_bridge_startup_timeout_s"] = float(
        bridge_startup_timeout_s
    )
    bridge_argv = argv_of(bridge_process, "simulator")
    set_parameter(bridge_argv, "map_base", assets["map_base"])
    set_parameter(bridge_argv, "centerline_csv", assets["centerline_csv"])
    set_parameter(bridge_argv, "scan_seed", SCAN_SEED)
    set_parameter(bridge_argv, "start_index", START_INDEX)

    if process_by_role(case, "controller") != original_controller:
        raise AssertionError("controller arguments changed during track projection")
    if case.get("topics") != original.get("topics"):
        raise AssertionError("recorded topic surface changed during projection")
    if case["bridge_drive_topic"] != "/drive_sim":
        raise AssertionError("simulator drive topic must remain private")
    if case["planner_drive_topic"] != "/drive_vda_shadow":
        raise AssertionError("controller drive topic must remain shadow-only")
    canonical = CaseManifest.from_dict(case).to_dict()
    if CaseManifest.from_dict(canonical).to_dict() != canonical:
        raise AssertionError("generated manifest normalization is not idempotent")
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
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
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
    args = parser.parse_args(argv)
    write_exclusive(
        args.output,
        derive_case(
            args.workspace,
            args.map_root.expanduser(),
            args.track,
            args.variant,
            args.duration,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
