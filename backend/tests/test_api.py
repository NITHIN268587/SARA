from __future__ import annotations

import httpx
from fastapi import FastAPI

from sara.api.app import create_app
from sara.core.config import Settings


async def _make_test_app() -> FastAPI:
    settings = Settings(
        sara_env="test",
        sara_use_sqlite_fallback=True,
        sara_sqlite_url="sqlite+aiosqlite:///:memory:",
        sara_use_inmemory_bus_fallback=True,
        sara_redis_url="redis://127.0.0.1:63999/0",
        sara_qdrant_mode="memory",
    )
    return create_app(settings)


async def test_health_and_workspace_run_lifecycle() -> None:
    app = await _make_test_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            ready_body = ready.json()
            assert ready_body["status"] == "ready"
            assert ready_body["database"] is True

            models = await client.get("/api/v1/models")
            assert models.status_code == 200
            assert len(models.json()) == 5

            ws_res = await client.post(
                "/api/v1/workspaces",
                json={"name": "sara-demo", "description": "Phase 1 workspace"},
            )
            assert ws_res.status_code == 201
            ws_id = ws_res.json()["id"]

            dup_res = await client.post(
                "/api/v1/workspaces",
                json={"name": "sara-demo"},
            )
            assert dup_res.status_code == 409

            run_res = await client.post(
                "/api/v1/runs",
                json={"workspace_id": ws_id, "goal": "Verify Phase 1 API"},
            )
            assert run_res.status_code == 201
            run_id = run_res.json()["id"]
            assert run_res.json()["status"] == "queued"

            get_run = await client.get(f"/api/v1/runs/{run_id}")
            assert get_run.status_code == 200
            assert get_run.json()["goal"] == "Verify Phase 1 API"

            missing_ws_run = await client.post(
                "/api/v1/runs",
                json={"workspace_id": "nonexistent", "goal": "Should fail"},
            )
            assert missing_ws_run.status_code == 404
