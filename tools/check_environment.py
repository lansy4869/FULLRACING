#!/usr/bin/env python3
"""Fail closed unless the simulation dependencies and frozen sources match."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from typing import Dict, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEPENDENCY_LOCK = ROOT / "config/dependencies.lock.yaml"
TRACK_LOCK = ROOT / "config/track_assets.sha256"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ("git", "-C", str(path), "rev-parse", "HEAD"), text=True
    ).strip()


def git_dirty(path: Path) -> str:
    return subprocess.check_output(
        ("git", "-C", str(path), "status", "--porcelain=v1", "--untracked-files=all"),
        text=True,
    )


def load_lock() -> Dict[str, object]:
    value = yaml.safe_load(DEPENDENCY_LOCK.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != "fullracing.dependencies":
        raise ValueError("dependency lock schema is invalid")
    return value


def expected_python_versions() -> Dict[str, str]:
    result: Dict[str, str] = {}
    for raw_line in (ROOT / "requirements-sim.txt").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.count("==") != 1:
            raise ValueError("requirements-sim.txt must contain exact pins")
        name, version = line.split("==", 1)
        result[name] = version
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    lock = load_lock()
    repositories = lock["repositories"]
    if not isinstance(repositories, dict):
        raise ValueError("repository lock is invalid")

    f110_root = Path(
        os.environ.get("FULLRACING_F110_ROOT", ROOT / ".deps/f1tenth_gym")
    ).expanduser().resolve()
    map_root = Path(
        os.environ.get(
            "FULLRACING_MAP_ROOT", ROOT / ".deps/simple_f1tenth_drl/maps"
        )
    ).expanduser().resolve()
    ros_setup = Path(
        os.environ.get("FULLRACING_ROS_SETUP", "/opt/ros/foxy/setup.bash")
    ).expanduser().resolve()

    errors = []
    observed: Dict[str, object] = {
        "f1tenth_gym_root": str(f110_root),
        "map_root": str(map_root),
        "ros_setup": str(ros_setup),
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "architecture": platform.machine(),
    }
    if not ros_setup.is_file():
        errors.append("ROS setup is missing: {}".format(ros_setup))
    expected_python = str(lock["platform"]["python"])
    if observed["python"] != expected_python:
        errors.append(
            "Python is {}, expected {}".format(observed["python"], expected_python)
        )
    expected_architecture = str(lock["platform"]["architecture"])
    if observed["architecture"] != expected_architecture:
        errors.append(
            "architecture is {}, expected {}".format(
                observed["architecture"], expected_architecture
            )
        )
    os_release = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                os_release[key] = value.strip().strip('"')
    except OSError as error:
        errors.append("cannot read /etc/os-release: {}".format(error))
    observed["os_id"] = os_release.get("ID")
    observed["os_version_id"] = os_release.get("VERSION_ID")
    if os_release.get("ID") != "ubuntu" or os_release.get("VERSION_ID") != "20.04":
        errors.append("platform must be Ubuntu 20.04")

    for label, root, key in (
        ("f1tenth_gym", f110_root, "f1tenth_gym"),
        ("simple_f1tenth_drl", map_root.parent, "simple_f1tenth_drl"),
    ):
        try:
            commit = git_head(root)
        except (OSError, subprocess.CalledProcessError) as error:
            errors.append("{} is not a readable Git checkout: {}".format(label, error))
            continue
        observed[label + "_commit"] = commit
        expected = str(repositories[key]["commit"])
        if commit != expected:
            errors.append("{} commit is {}, expected {}".format(label, commit, expected))
        try:
            dirty = git_dirty(root)
        except (OSError, subprocess.CalledProcessError) as error:
            errors.append("{} status is unavailable: {}".format(label, error))
        else:
            observed[label + "_clean"] = not bool(dirty)
            if dirty:
                errors.append("{} worktree is dirty".format(label))

    track_hashes = {}
    for raw_line in TRACK_LOCK.read_text(encoding="ascii").splitlines():
        if not raw_line.strip():
            continue
        digest, relative = raw_line.split(None, 1)
        name = Path(relative.strip()).name
        path = map_root / name
        if path.is_symlink() or not path.is_file():
            errors.append("track asset is unavailable or symlinked: {}".format(path))
            continue
        actual = sha256_file(path)
        track_hashes[name] = actual
        if actual != digest:
            errors.append("track asset SHA256 mismatch: {}".format(path))
    observed["track_assets"] = track_hashes

    baseline_path = ROOT / "baselines/battle_fast2_node.py"
    baseline_digest = sha256_file(baseline_path)
    expected_baseline = str(
        yaml.safe_load((ROOT / "config/full_sim_matrix.yaml").read_text())["variants"]
        ["battle"]["source_sha256"]
    )
    observed["battle_source_sha256"] = baseline_digest
    if baseline_digest != expected_baseline:
        errors.append("Battle source SHA256 mismatch")
    frozen_path = (
        ROOT
        / "src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark/frozen/battle_fast2_node.py.b64"
    )
    try:
        encoded = b"".join(frozen_path.read_bytes().split())
        frozen = base64.b64decode(encoded, validate=True)
    except Exception as error:
        errors.append("frozen Battle source cannot be decoded: {}".format(error))
    else:
        frozen_digest = hashlib.sha256(frozen).hexdigest()
        observed["frozen_battle_source_sha256"] = frozen_digest
        if frozen_digest != expected_baseline or frozen != baseline_path.read_bytes():
            errors.append("frozen Battle source differs from baselines/battle_fast2_node.py")

    matrix = yaml.safe_load((ROOT / "config/full_sim_matrix.yaml").read_text())
    v9_source = (
        ROOT
        / "src/slash_navigation/spaceracing_2026/spaceracing_2026/mapless_rh_local_time_gain_node.py"
    )
    v9_digest = sha256_file(v9_source)
    expected_v9 = str(matrix["variants"]["v9"]["controller_source_sha256"])
    observed["v9_controller_source_sha256"] = v9_digest
    if v9_digest != expected_v9:
        errors.append("v9 controller source SHA256 mismatch")
    parent_source = (
        ROOT
        / "src/slash_navigation/spaceracing_2026/spaceracing_2026/battle_fast2_node.py"
    )
    parent_digest = sha256_file(parent_source)
    observed["v9_parent_source_sha256"] = parent_digest
    if parent_digest != matrix["variants"]["v9"]["parent_source_sha256"]:
        errors.append("v9 parent source SHA256 mismatch")

    expected_template_hashes = matrix.get("canonical_template_sha256", {})
    for variant in ("battle", "v9"):
        relative = Path(str(matrix["variants"][variant]["canonical_template"]))
        template = ROOT / relative
        digest = sha256_file(template)
        observed[variant + "_canonical_template_sha256"] = digest
        if digest != expected_template_hashes.get(variant):
            errors.append("{} canonical template SHA256 mismatch".format(variant))

    python_versions = {}
    for package, expected in expected_python_versions().items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            errors.append("Python package is missing: {}=={}".format(package, expected))
            continue
        python_versions[package] = actual
        if actual != expected:
            errors.append(
                "Python package {} is {}, expected {}".format(package, actual, expected)
            )
    observed["python_packages"] = python_versions
    observed["ok"] = not errors
    observed["errors"] = errors
    if args.json:
        print(json.dumps(observed, indent=2, sort_keys=True))
    else:
        print("FULLRACING environment: {}".format("PASS" if not errors else "FAIL"))
        for error in errors:
            print("- {}".format(error))
        if not errors:
            print("- Battle source, dependency commits, map hashes, and Python pins match")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
