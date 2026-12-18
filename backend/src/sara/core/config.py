from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["mock", "openai", "gemini", "ollama"]
AgentRole = Literal["planner", "worker", "verifier", "memory", "fallback"]


class Settings(BaseSettings):
    """Centralized runtime settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    sara_env: Literal["development", "staging", "production", "test"] = "development"
    sara_log_level: str = "INFO"
    sara_api_host: str = "0.0.0.0"
    sara_api_port: int = 8000
    sara_cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # Database
    sara_use_sqlite_fallback: bool = True
    sara_database_url: str = "postgresql+asyncpg://sara:sara_dev_password@localhost:5432/sara"
    sara_sqlite_url: str = "sqlite+aiosqlite:///./data/sara_local.db"

    # Redis / Event Bus
    sara_use_inmemory_bus_fallback: bool = True
    sara_redis_url: str = "redis://localhost:6379/0"

    # Qdrant Vector Memory
    sara_qdrant_mode: Literal["local", "remote", "memory"] = "local"
    sara_qdrant_local_path: str = "./data/qdrant"
    sara_qdrant_url: str = "http://localhost:6333"
    sara_qdrant_api_key: str | None = None

    # Hybrid Model Routing
    sara_planner_provider: ProviderName = "mock"
    sara_planner_model: str = "mock-planner-v1"
    sara_worker_provider: ProviderName = "mock"
    sara_worker_model: str = "mock-worker-v1"
    sara_verifier_provider: ProviderName = "mock"
    sara_verifier_model: str = "mock-verifier-v1"
    sara_memory_provider: ProviderName = "mock"
    sara_memory_model: str = "mock-memory-v1"
    sara_fallback_provider: ProviderName = "mock"
    sara_fallback_model: str = "mock-fallback-v1"

    # Provider Credentials
    openai_api_key: str | None = None
    google_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings & Tools
    sara_embedding_provider: Literal["hash", "openai", "ollama"] = "hash"
    sara_embedding_dim: int = 384
    sara_allow_live_web_search: bool = True

    # LangSmith Observability
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str | None = None
    langsmith_project: str = "sara-agentic-platform"

    @property
    def effective_database_url(self) -> str:
        """Return SQLite fallback URL in local mode, otherwise PostgreSQL URL."""
        if self.sara_use_sqlite_fallback:
            return self.sara_sqlite_url
        return self.sara_database_url

    def ensure_local_dirs(self) -> None:
        """Create local storage directories when using file-backed dev backends."""
        if self.sara_use_sqlite_fallback and ":///" in self.sara_sqlite_url:
            raw_path = self.sara_sqlite_url.split(":///", 1)[1]
            if raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        if self.sara_qdrant_mode == "local":
            Path(self.sara_qdrant_local_path).mkdir(parents=True, exist_ok=True)

    def configure_langsmith_env(self) -> None:
        """Propagate LangSmith tracing flags into process env for LangChain/LangGraph."""
        if self.langsmith_tracing and self.langsmith_api_key:
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
        else:
            os.environ["LANGSMITH_TRACING"] = "false"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
