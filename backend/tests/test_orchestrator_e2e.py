from __future__ import annotations

import httpx

from sara.api.app import create_app
from sara.core.config import Settings
from sara.llm.router import HybridModelRouter
from sara.orchestrator.graph import SaraOrchestrator


async def test_langgraph_orchestrator_executes_dag_and_sandbox() -> None:
    settings = Settings(sara_env="test")
    router = HybridModelRouter(settings=settings)
    orchestrator = SaraOrchestrator(router=router)

    state = await orchestrator.run_state(
        run_id="run-local-1",
        workspace_id="ws-local-1",
        goal="Analyze latency metrics and write Python code to calculate averages",
    )

    assert state["status"] == "completed"
    assert state["final_output"] is not None
    assert state["verdict"] is not None
    assert state["verdict"]["passed"] is True

    agent_sequence = [t["assigned_agent"] for t in state["task_dag"]]
    assert agent_sequence == ["research", "analyst", "coding", "execution"]
    assert len(state["executions"]) == 1
    assert state["executions"][0]["success"] is True
    assert "ALL_ASSERTIONS_PASSED" in state["executions"][0]["stdout"]
    assert len(state["telemetry"]) >= 4


async def test_api_execute_run_persists_tasks_and_metrics() -> None:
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
            tools_res = await client.get("/api/v1/tools")
            assert tools_res.status_code == 200
            tool_names = {t["name"] for t in tools_res.json()}
            assert {"web_search", "python_sandbox", "mcp_notes_read"}.issubset(tool_names)

            ws_res = await client.post("/api/v1/workspaces", json={"name": "phase2-ws"})
            assert ws_res.status_code == 201
            ws_id = ws_res.json()["id"]

            run_res = await client.post(
                "/api/v1/runs",
                json={
                    "workspace_id": ws_id,
                    "goal": "Write Python script to compute metrics",
                },
            )
            assert run_res.status_code == 201
            run_id = run_res.json()["id"]

            exec_res = await client.post(f"/api/v1/runs/{run_id}/execute")
            assert exec_res.status_code == 200
            body = exec_res.json()
            assert body["status"] == "completed"
            assert body["completed_at"] is not None
            assert len(body["tasks"]) >= 3
            assert all(t["status"] == "completed" for t in body["tasks"])
            assert len(body["metrics"]) >= 3
            assert body["final_output"]["verdict"]["passed"] is True

            detail_res = await client.get(f"/api/v1/runs/{run_id}/detail")
            assert detail_res.status_code == 200
            assert detail_res.json()["status"] == "completed"


async def test_verification_catches_failed_execution_and_escalates() -> None:
    settings = Settings(sara_env="test")
    router = HybridModelRouter(settings=settings)
    orchestrator = SaraOrchestrator(router=router)

    broken_state = {
        "run_id": "run-fail-1",
        "workspace_id": "ws-1",
        "goal": "Run broken code",
        "context": {},
        "task_dag": [
            {
                "node_key": "task-exec",
                "title": "Run failing script",
                "objective": "Execute broken Python",
                "assigned_agent": "execution",
                "depends_on": [],
                "acceptance_criteria": ["exit_code == 0"],
                "requires_execution": True,
                "status": "pending",
                "retry_count": 0,
            }
        ],
        "patches": [
            {
                "node_key": "task-code",
                "language": "python",
                "summary": "Broken code",
                "code": "raise ValueError('intentional bug')",
                "test_code": "",
            }
        ],
        "evidence": [],
        "analyses": [],
        "executions": [],
        "verdict": None,
        "telemetry": [],
        "events": [],
        "step_count": 0,
        "max_steps": 10,
        "replan_count": 2,
        "max_replans": 2,
        "final_output": None,
        "status": "running",
    }

    final_state = await orchestrator.graph.ainvoke(broken_state)
    assert final_state["status"] == "escalated"
    assert final_state["verdict"]["passed"] is False
    assert final_state["verdict"]["decision"] == "replan"
    assert len(final_state["executions"]) == 2
    assert all(e["success"] is False for e in final_state["executions"])
