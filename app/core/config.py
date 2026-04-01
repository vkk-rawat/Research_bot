from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Agentic Research Assistant"
    environment: str = "development"
    llm_provider: Literal["openai", "azure"] = "openai"
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    azure_openai_api_key: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None
    azure_openai_deployment: Optional[str] = None
    azure_openai_api_version: str = "2024-10-21"
    serpapi_api_key: Optional[str] = None
    db_path: Path = Field(default=Path("research_assistant.db"))
    log_level: str = "INFO"
    max_retries: int = 2
    max_plan_steps: int = 6
    search_result_limit: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def search_provider(self) -> str:
        return "serpapi" if self.serpapi_api_key else "mock"

