"""Application service entrypoints for data-to-text jobs."""

from __future__ import annotations

from data_to_text_ai.orchestration.runner import run_data_to_text_job
from data_to_text_ai.schemas.input import UserRequest
from data_to_text_ai.schemas.output import FinalDataBrief


async def create_data_brief(request: UserRequest) -> FinalDataBrief:
    """Create a faithful, evidence-backed data brief for an uploaded dataset."""

    return await run_data_to_text_job(request)
