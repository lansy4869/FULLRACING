from pathlib import Path


import re
import yaml


ROOT = Path(__file__).resolve().parents[4]
UPSTREAM = ROOT / "docs/research/vda_rhp/upstream_sources.yaml"
NOTICES = ROOT / "docs/research/vda_rhp/THIRD_PARTY_NOTICES.md"

EXPECTED_PINS = {
    "F1TENTH_BENCHMARKS": "c9730789dd0fa85fc18dd4b600c5246e134ebe22",
    "F1TENTH_PLANNING": "70f0b6ccd09a975ee8711e132e75800da6cc61e0",
    "ALEX_LINIGER_MPCC": "bd331621ba47ae3326711922a863bdb1cdf2d2ea",
}
EXPECTED_FILE_HASHES = {
    (
        "F1TENTH_BENCHMARKS",
        "f1tenth_benchmarks/mapless_racing/FollowTheGap.py",
    ): "ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd",
    (
        "F1TENTH_BENCHMARKS",
        "params/FollowTheGap.yaml",
    ): "c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4",
    (
        "F1TENTH_BENCHMARKS",
        "f1tenth_benchmarks/localmap_racing/LocalMapGenerator.py",
    ): "b6e88c757d9a6d5b0cef5b5ef550818978014434d7c5f767acd9d11be7ed033c",
    (
        "F1TENTH_PLANNING",
        "f1tenth_planning/control/kinematic_mpc/kinematic_mpc.py",
    ): "5f8fe12ac5aa19f889f1af1930d0d42be563cb794303305671f5e0c684e6282f",
    (
        "F1TENTH_PLANNING",
        "f1tenth_planning/utils/utils.py",
    ): "6528c20fa1709cc01a85488e58350a7b610d266bc4eb3a2176090b080d0249b1",
}
EXPECTED_LICENSE_HASHES = {
    "F1TENTH_BENCHMARKS": (
        "094bedda295c0702807d1027a00e1134f4cb71d523dc49f6d4b3caf589053068"
    ),
    "F1TENTH_PLANNING": (
        "c9efdf579c49125a1c138006c7386f2b4cd36bccf37a7672098d14e69f925229"
    ),
}
PERMITTED_RUNTIME_SPDX = {"Apache-2.0", "MIT"}
PERMITTED_DISPOSITIONS = {
    "runtime_derived",
    "test_oracle",
    "external_oracle",
    "forbidden_runtime",
}
FORBIDDEN_RUNTIME_MODULES = {
    "trajectory_planning_helpers",
    "quadprog",
    "hpipm",
    "casadi",
    "cvxpy",
}
RUNTIME_TREES = (
    ROOT / "src/slash_navigation/vda_rhp_core",
    ROOT / "src/slash_navigation/vda_rhp_planner",
    ROOT / "src/slash_sim/vda_rhp_benchmark",
)
NON_RUNTIME_PARTS = {"test", ".pytest_cache", "__pycache__"}


def _upstream_document():
    assert UPSTREAM.is_file(), "upstream source ledger is required"
    return yaml.safe_load(UPSTREAM.read_text())


def test_upstream_ledger_freezes_pins_licenses_files_and_dispositions():
    document = _upstream_document()
    sources = document["sources"]

    assert document["schema_version"] == 1
    assert document["review_date"] == "2026-07-14"
    assert set(document["permitted_runtime_spdx"]) == PERMITTED_RUNTIME_SPDX
    assert (
        set(document["forbidden_runtime_modules"])
        == FORBIDDEN_RUNTIME_MODULES
    )
    assert {item["source_id"] for item in sources} == set(EXPECTED_PINS)

    selected = {}
    for source in sources:
        source_id = source["source_id"]
        assert source["url"].startswith("https://github.com/")
        assert re.fullmatch(r"[0-9a-f]{40}", source["commit"])
        assert source["commit"] == EXPECTED_PINS[source_id]
        assert isinstance(source["branch"], str) and source["branch"].strip()
        assert source["spdx"] in PERMITTED_RUNTIME_SPDX
        assert source["disposition"] in PERMITTED_DISPOSITIONS
        assert source["dependency_closure_risk"].strip()
        for file_record in source["selected_files"]:
            assert not Path(file_record["path"]).is_absolute()
            assert re.fullmatch(r"[0-9a-f]{64}", file_record["sha256"])
            assert file_record["disposition"] in PERMITTED_DISPOSITIONS
            if file_record["disposition"] == "runtime_derived":
                assert source["spdx"] in PERMITTED_RUNTIME_SPDX
                assert file_record["notice_id"].strip()
            selected[(source_id, file_record["path"])] = file_record["sha256"]

    assert selected == EXPECTED_FILE_HASHES
    for source_id, license_sha256 in EXPECTED_LICENSE_HASHES.items():
        source = next(
            item for item in sources if item["source_id"] == source_id
        )
        assert source["license_sha256"] == license_sha256


def test_runtime_sources_have_attribution_and_future_vendoring_notice():
    document = _upstream_document()
    assert NOTICES.is_file(), "third-party notices are required"
    notices = NOTICES.read_text()

    for source in document["sources"]:
        for file_record in source["selected_files"]:
            if file_record["disposition"] != "runtime_derived":
                continue
            assert file_record["notice_id"] in notices
            assert source["commit"] in notices
            assert file_record["path"] in notices
            assert file_record["sha256"] in notices
            assert source["spdx"] in notices

    for obligation in (
        "prominent modification notice",
        "preserve copyright and license text",
        "update upstream_sources.yaml",
        "verify file-level provenance",
    ):
        assert obligation in notices


def test_forbidden_oracle_dependencies_are_absent_from_vda_runtime_trees():
    for runtime_tree in RUNTIME_TREES:
        assert runtime_tree.is_dir()
        for path in runtime_tree.rglob("*"):
            package_relative = path.relative_to(runtime_tree)
            if not path.is_file() or NON_RUNTIME_PARTS.intersection(
                package_relative.parts
            ):
                continue
            relative_path = path.relative_to(ROOT).as_posix().lower()
            try:
                contents = path.read_text(encoding="utf-8").lower()
            except UnicodeDecodeError:
                contents = ""
            for module_name in FORBIDDEN_RUNTIME_MODULES:
                assert module_name not in relative_path
                assert module_name not in contents
