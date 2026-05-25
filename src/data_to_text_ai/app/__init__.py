"""Application boundary for future FastAPI routes, lifespan hooks, and API wiring."""

from data_to_text_ai.app.service import create_data_brief

__all__ = ["create_data_brief"]
