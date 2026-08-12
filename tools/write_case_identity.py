#!/usr/bin/env python3
"""Write one exclusive, plotter-readable multi-track source identity YAML."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


SCHEMA = "spaceracing.multitrack_case_source_identity"
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        manifest = yaml.safe_load(stream)
    if not isinstance(manifest, Mapping):
        raise ValueError("generated manifest must be a YAML mapping")
    return manifest


def build_identity(manifest_path: Path, input_paths: Sequence[Path]) -> Dict[str, Any]:
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = load_manifest(manifest_path)
    required = (
        "variant_id",
        "method",
        "track",
        "run_id",
        "duration_s",
        "ros_domain_id",
        "vehicle_ros_domain_id",
        "canonical_mco_template",
        "canonical_mco_template_sha256",
    )
    missing = [name for name in required if name not in manifest]
    if missing:
        raise ValueError(f"generated manifest lacks identity fields: {missing}")

    resolved_inputs = sorted(
        {Path(path).expanduser().resolve() for path in input_paths},
        key=lambda path: str(path),
    )
    if manifest_path not in resolved_inputs:
        raise ValueError("identity inputs must include the installed generated manifest")
    template = Path(str(manifest["canonical_mco_template"])).resolve()
    if template not in resolved_inputs:
        raise ValueError("identity inputs must include the canonical MCO template")
    records = []
    for path in resolved_inputs:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"identity input must be a non-symlink file: {path}")
        records.append({"path": str(path), "sha256": sha256_file(path)})

    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "variant_id": str(manifest["variant_id"]),
        "method": str(manifest["method"]),
        "track": str(manifest["track"]),
        "run_id": str(manifest["run_id"]),
        "duration_s": float(manifest["duration_s"]),
        "ros_domain_id": int(manifest["ros_domain_id"]),
        "vehicle_ros_domain_id": int(manifest["vehicle_ros_domain_id"]),
        "canonical_mco_template": str(template),
        "canonical_mco_template_sha256": str(
            manifest["canonical_mco_template_sha256"]
        ),
        "inputs": records,
    }


def write_exclusive(output: Path, identity: Mapping[str, Any]) -> None:
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            yaml.safe_dump(dict(identity), stream, sort_keys=False, allow_unicode=True)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as error:
        raise FileExistsError(f"refusing to overwrite identity sidecar: {output}") from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    arguments = parser.parse_args(argv)
    write_exclusive(
        arguments.output,
        build_identity(arguments.manifest, arguments.inputs),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
