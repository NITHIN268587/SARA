from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def force_mock_llm_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure automated unit/integration tests stay deterministic regardless of local .env."""
    monkeypatch.setenv("SARA_PLANNER_PROVIDER", "mock")
    monkeypatch.setenv("SARA_PLANNER_MODEL", "mock-planner-v1")
    monkeypatch.setenv("SARA_WORKER_PROVIDER", "mock")
    monkeypatch.setenv("SARA_WORKER_MODEL", "mock-worker-v1")
    monkeypatch.setenv("SARA_VERIFIER_PROVIDER", "mock")
    monkeypatch.setenv("SARA_VERIFIER_MODEL", "mock-verifier-v1")
    monkeypatch.setenv("SARA_MEMORY_PROVIDER", "mock")
    monkeypatch.setenv("SARA_MEMORY_MODEL", "mock-memory-v1")
    monkeypatch.setenv("SARA_FALLBACK_PROVIDER", "mock")
    monkeypatch.setenv("SARA_FALLBACK_MODEL", "mock-fallback-v1")
    monkeypatch.setenv("SARA_ALLOW_LIVE_WEB_SEARCH", "false")
