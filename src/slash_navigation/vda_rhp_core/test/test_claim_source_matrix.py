from pathlib import Path


import csv
import re
import yaml


ROOT = Path(__file__).resolve().parents[4]
SOURCES = ROOT / "docs/research/vda_rhp/sources.yaml"
MATRIX = ROOT / "docs/research/vda_rhp/claim_source_matrix.csv"
BOUNDARY = ROOT / "docs/research/vda_rhp/innovation_boundary.md"

APPROVED_SOURCE_IDS = {
    "SEZER_GOKASAN_2012",
    "EVANS_ET_AL_2024",
    "KUSUMA_KIM_2025",
    "NUMEROW_ET_AL_2024",
    "PICCININI_ET_AL_2024",
}
REQUIRED_SOURCE_KEYS = {
    "source_id",
    "citation",
    "doi",
    "url",
    "access_level",
    "retrieved_at",
    "local_sha256",
    "page_count",
}
EXPECTED_MATRIX_HEADER = [
    "claim_id",
    "component",
    "claim_text",
    "source_id",
    "locator",
    "evidence_type",
    "status",
    "baseline_or_novelty",
    "implementation_consequence",
]
REQUIRED_CLAIM_IDS = {"B12", "B24", "B25", "C1", "C2", "C3"}
CONTRIBUTION_IDS = {"C1", "C2", "C3"}
PDF_PATH = (
    "/home/jetson/Downloads/Receding Horizon Smooth Trajectory Generation "
    "and Tracking for Autonomous Mapless Racing.pdf"
)
PDF_SHA256 = "73c942e1d5b1ea2e89389113010988903164781dfda1dad2eebeb0c88bc3e51d"
REVIEW_DATE = "2026-07-14"
SOURCE_CODE_STATUS = "NOT_FOUND_AFTER_DOCUMENTED_SEARCH"
OVERLAP_DECISION = "NO_MATERIAL_OVERLAP_WITH_2025_FULL_TEXT"
REPRODUCTION_LABEL = (
    "Full-text-informed functional reproduction of Kusuma & Kim (2025), "
    "independently implemented; original source code and complete "
    "parameterization were unavailable. Not an exact reproduction."
)
FULL_TEXT_B25_LOCATORS = {
    "pp. 3303-3304; Eq. (1)-(3)",
    "pp. 3306-3307; Algorithm 1",
    "pp. 3307-3308; Algorithm 2",
    "p. 3308; Eq. (11)-(13)",
    "pp. 3312-3313",
}


def _matrix_rows():
    with MATRIX.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == EXPECTED_MATRIX_HEADER
        return list(reader)


def test_sources_record_verified_2025_full_text_and_documented_code_search():
    document = yaml.safe_load(SOURCES.read_text())
    sources = document["sources"]

    assert document["retrieval_date"] == REVIEW_DATE
    assert len(sources) == len(APPROVED_SOURCE_IDS)
    assert {item["source_id"] for item in sources} == APPROVED_SOURCE_IDS

    for item in sources:
        assert REQUIRED_SOURCE_KEYS <= item.keys()
        assert isinstance(item["citation"], str) and item["citation"].strip()
        assert (
            isinstance(item["access_level"], str)
            and item["access_level"].strip()
        )
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", item["retrieved_at"])
        assert any(
            isinstance(item[key], str) and item[key].strip()
            for key in ("doi", "url")
        )
        if item["access_level"] == "FULL_TEXT":
            assert re.fullmatch(r"[0-9a-f]{64}", item["local_sha256"])
            assert int(item["local_sha256"], 16) > 0
            assert type(item["page_count"]) is int
            assert item["page_count"] > 0

    paper = next(
        item for item in sources if item["source_id"] == "KUSUMA_KIM_2025"
    )
    assert paper["access_level"] == "FULL_TEXT"
    assert paper["retrieved_at"] == REVIEW_DATE
    assert paper["local_pdf_path"] == PDF_PATH
    assert paper["local_sha256"] == PDF_SHA256
    assert paper["page_count"] == 13
    assert paper["reproduction_label"] == REPRODUCTION_LABEL

    review = paper["full_text_review"]
    assert review["status"] == "COMPLETE"
    assert review["reviewed_at"] == REVIEW_DATE
    assert len(review["confirmed_scope"]) == 6
    assert all(
        isinstance(item, str) and item.strip()
        for item in review["confirmed_scope"]
    )

    search = paper["source_code_search"]
    assert search["status"] == SOURCE_CODE_STATUS
    assert search["reviewed_at"] == REVIEW_DATE
    assert search["embedded_files"] == SOURCE_CODE_STATUS
    assert search["supplement"] == SOURCE_CODE_STATUS
    assert search["author_repository"] == SOURCE_CODE_STATUS
    assert search["third_party_full_reproduction"] == SOURCE_CODE_STATUS
    assert len(search["documented_search"]) >= 4


def test_claim_matrix_records_full_text_b25_scope_and_overlap_decisions():
    source_document = yaml.safe_load(SOURCES.read_text())
    source_ids = {item["source_id"] for item in source_document["sources"]}
    rows = _matrix_rows()

    assert REQUIRED_CLAIM_IDS <= {row["claim_id"] for row in rows}
    assert all(row["source_id"] in source_ids for row in rows)
    assert all(row["locator"] for row in rows)
    assert {row["status"] for row in rows} <= {
        "CONFIRMED_FULL_TEXT",
        "CONFIRMED_PUBLIC",
        "PROVISIONAL",
        OVERLAP_DECISION,
    }

    b25_rows = [
        row
        for row in rows
        if row["claim_id"] == "B25"
        and row["source_id"] == "KUSUMA_KIM_2025"
        and row["evidence_type"] == "FULL_TEXT"
    ]
    assert len(b25_rows) >= len(FULL_TEXT_B25_LOCATORS)
    assert all(row["status"] == "CONFIRMED_FULL_TEXT" for row in b25_rows)
    locators = "\n".join(row["locator"] for row in b25_rows)
    for locator in FULL_TEXT_B25_LOCATORS:
        assert locator in locators

    for contribution_id in CONTRIBUTION_IDS:
        overlap_rows = [
            row
            for row in rows
            if row["claim_id"] == contribution_id
            and row["source_id"] == "KUSUMA_KIM_2025"
            and row["status"] == OVERLAP_DECISION
        ]
        assert len(overlap_rows) == 1
        assert overlap_rows[0]["evidence_type"] == "FULL_TEXT_OVERLAP_REVIEW"
        assert "broader-literature novelty is not proven" in overlap_rows[0][
            "implementation_consequence"
        ].lower()


def test_full_text_review_opens_only_the_implementation_gate():
    boundary = BOUNDARY.read_text()

    required_markers = (
        "NOVELTY_GATE: OPEN",
        "FULL_TEXT_REVIEW: COMPLETE",
        "SOURCE_CODE_STATUS: NOT_FOUND_AFTER_DOCUMENTED_SEARCH",
        "REPRODUCTION_FIDELITY: FUNCTIONAL_FULLTEXT_INFORMED",
    )
    assert boundary.count("NOVELTY_GATE:") == 1
    for marker in required_markers:
        assert boundary.count(marker) == 1
    assert "NOVELTY_GATE: CLOSED" not in boundary
    assert boundary.count(REPRODUCTION_LABEL) == 1
    assert PDF_PATH in boundary
    assert PDF_SHA256 in boundary
    assert "Page count: 13" in boundary
    assert "Review date: 2026-07-14" in boundary
    assert "Reviewer:" in boundary

    for contribution_id in CONTRIBUTION_IDS:
        assert (
            "{}_OVERLAP_DECISION: {}".format(contribution_id, OVERLAP_DECISION)
            in boundary
        )
    assert "Broader-literature novelty is not proven" in boundary
    assert (
        "Opening this gate permits implementation; "
        "it does not assert universal novelty."
    ) in boundary
