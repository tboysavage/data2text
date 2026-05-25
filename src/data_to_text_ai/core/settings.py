"""Runtime settings for data-to-text AI components."""

from __future__ import annotations

import os

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import ModelConfig, NonEmptyStr


def load_environment() -> None:
    """Load local .env values without overriding the real environment."""

    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(env_path, override=False)
    if "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" in os.environ:
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


load_environment()


class AgentSettings(BaseModel):
    """Settings used by Pydantic AI agent factories."""

    model_config = ModelConfig

    model_name: NonEmptyStr = Field(
        default="google:gemini-2.5-flash",
        description="Pydantic AI model name used by agent factories.",
    )

    @classmethod
    def from_env(cls) -> AgentSettings:
        """Build settings from environment variables."""

        default_model_name = str(cls.model_fields["model_name"].default)
        return cls(
            model_name=os.getenv("DATA_TO_TEXT_AI_MODEL_NAME", default_model_name)
        )
