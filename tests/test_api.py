"""FastAPI tests for multipart brief creation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from data_to_text_ai.app import api, service
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.faithfulness import FaithfulnessReport
from data_to_text_ai.schemas.input import UserRequest
from data_to_text_ai.schemas.output import (
    DataQualityReport,
    FinalDataBrief,
    ReproducibilityMetadata,
)


def make_final_brief(request: UserRequest) -> FinalDataBrief:
    """Build a minimal FinalDataBrief for API serialization tests."""

    evidence = EvidenceSlice(
        evidence_id="evidence-api-1",
        kind=EvidenceKind.DATA_PROFILE,
        dataset_id=request.dataset.dataset_id,
        title="API test evidence",
        columns=["revenue"],
        source_columns=["revenue"],
        row_count=1,
        calculation="test calculation",
        caveats=["Test caveat."],
        values={"row_count": 1},
    )
    evidence_pack = EvidencePack(
        pack_id="pack-api-1",
        dataset_id=request.dataset.dataset_id,
        evidence=[evidence],
    )
    faithfulness_report = FaithfulnessReport(
        report_id="faithfulness-api-1",
        checked_claim_ids=[],
        violations=[],
        grounded_claim_rate=1.0,
        summary="No claims to verify in API test.",
    )
    return FinalDataBrief(
        brief_id="brief-api-1",
        request=request,
        profile=None,
        questions=[],
        routes=[],
        findings=[],
        evidence_pack=evidence_pack,
        faithfulness_report=faithfulness_report,
        data_quality_report=DataQualityReport(
            report_id="quality-api-1",
            dataset_id=request.dataset.dataset_id,
            row_count=1,
            column_count=1,
            missing_rate=0.0,
        ),
        reproducibility=ReproducibilityMetadata(
            run_id="run-api-1",
            dataset_id=request.dataset.dataset_id,
        ),
        title="API test brief",
        executive_summary="API test summary.",
        confidence=1.0,
    )


def test_post_brief_accepts_csv_upload_and_returns_final_brief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /brief creates a UserRequest from multipart input and returns JSON."""

    seen: dict[str, object] = {}

    async def fake_create_data_brief(request: UserRequest) -> FinalDataBrief:
        temp_path = Path(str(request.dataset.source_uri))
        seen["request"] = request
        seen["temp_path"] = temp_path
        seen["temp_exists_during_service"] = temp_path.exists()
        seen["temp_content"] = temp_path.read_text(encoding="utf-8")
        return make_final_brief(request)

    monkeypatch.setattr(service, "create_data_brief", fake_create_data_brief)
    client = TestClient(api.app)

    response = client.post(
        "/brief",
        data={"user_message": "Summarise this"},
        files={"csv": ("sales.csv", b"revenue\n10\n", "text/csv")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "API test brief"
    assert body["request"]["objective"] == "Summarise this"
    assert body["request"]["question"] == "Summarise this"
    assert body["request"]["dataset"]["filename"] == "sales.csv"
    assert body["request"]["dataset"]["size_bytes"] == len(b"revenue\n10\n")
    assert body["faithfulness_report"]["grounded_claim_rate"] == 1.0
    assert seen["temp_exists_during_service"] is True
    assert seen["temp_content"] == "revenue\n10\n"
    assert not Path(str(seen["temp_path"])).exists()


def test_post_brief_rejects_non_csv_upload() -> None:
    """POST /brief rejects files that are not CSVs."""

    client = TestClient(api.app)

    response = client.post(
        "/brief",
        data={"user_message": "Summarise this"},
        files={"csv": ("sales.txt", b"revenue\n10\n", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only CSV uploads are supported."
