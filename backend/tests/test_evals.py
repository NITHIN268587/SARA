from __future__ import annotations

import httpx

from sara.api.app import create_app
from sara.core.config import Settings


async def test_eval_benchmark_suite_and_summary() -> None:
    settings = Settings(
        sara_env="test",
        sara_use_sqlite_fallback=True,
        sara_sqlite_url="sqlite+aiosqlite:///:memory:",
        sara_use_inmemory_bus_fallback=True,
        sara_redis_url="redis://127.0.0.1:63999/0",
        sara_qdrant_mode="memory",
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            eval_res = await client.post("/api/v1/evals/run")
            assert eval_res.status_code == 200
            report = eval_res.json()
            assert report["total_cases"] == 5
            assert report["passed_cases"] == 5
            assert report["task_success_rate"] == 100.0
            assert report["verification_catch_rate"] == 100.0
            assert report["sandbox_security_block_rate"] == 100.0

            summary_res = await client.get("/api/v1/evals/summary")
            assert summary_res.status_code == 200
            assert summary_res.json()["latest_benchmark"]["passed_cases"] == 5

            adv_res = await client.post("/api/v1/evals/adversarial")
            assert adv_res.status_code == 200
            adv_report = adv_res.json()
            assert adv_report["total_cases"] == 6
            assert adv_report["passed_cases"] == 6
            assert adv_report["sandbox_security_block_rate"] == 100.0
            assert adv_report["verification_catch_rate"] == 100.0

            summary_after = await client.get("/api/v1/evals/summary")
            assert summary_after.json()["latest_adversarial"]["passed_cases"] == 6
