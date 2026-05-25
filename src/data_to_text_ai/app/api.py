"""FastAPI application for data-to-text brief generation."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from data_to_text_ai.app import service
from data_to_text_ai.schemas.input import UploadedDataset, UserRequest
from data_to_text_ai.schemas.output import FinalDataBrief

app = FastAPI(
    title="data_to_text_ai",
    description="Generate faithful, evidence-backed data briefs from uploaded CSV data.",
    version="0.1.0",
)


@app.post("/brief", response_model=FinalDataBrief)
async def create_brief_endpoint(
    csv: Annotated[UploadFile, File(description="CSV file to summarize.")],
    user_message: Annotated[
        str,
        Form(min_length=1, description="User instruction for the brief."),
    ],
) -> FinalDataBrief:
    """Create a data brief from a multipart CSV upload and user message."""

    if not csv.filename:
        raise HTTPException(status_code=400, detail="Uploaded CSV must have a filename.")
    if not csv.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are supported.")

    temp_path = _temporary_csv_path(csv.filename)
    size_bytes = 0
    try:
        with temp_path.open("wb") as file:
            while chunk := await csv.read(1024 * 1024):
                size_bytes += len(chunk)
                file.write(chunk)

        request = UserRequest(
            request_id=f"request-{uuid.uuid4().hex}",
            dataset=UploadedDataset(
                dataset_id=f"dataset-{uuid.uuid4().hex}",
                filename=csv.filename,
                content_type=csv.content_type or "text/csv",
                size_bytes=size_bytes,
                source_uri=str(temp_path),
            ),
            objective=user_message,
            question=user_message,
        )
        return await service.create_data_brief(request)
    finally:
        await csv.close()
        temp_path.unlink(missing_ok=True)


def _temporary_csv_path(filename: str) -> Path:
    suffix = Path(filename).suffix or ".csv"
    temp_dir = Path(tempfile.gettempdir()) / "data_to_text_ai_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix,
        prefix="upload-",
        dir=temp_dir,
    ) as handle:
        return Path(handle.name)


application = app
