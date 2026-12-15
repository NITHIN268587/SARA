from __future__ import annotations

import httpx

from sara.api.app import create_app
from sara.core.config import Settings
from sara.infra.vector_store import VectorMemoryStore
from sara.llm.router import HybridModelRouter
from sara.mcp.client import MCPClientManager
from sara.memory.manager import MemoryManager
from sara.tools.defaults import build_default_tool_registry


def _test_settings() -> Settings:
    return Settings(
        sara_env="test",
        sara_use_sqlite_fallback=True,
        sara_sqlite_url="sqlite+aiosqlite:///:memory:",
        sara_use_inmemory_bus_fallback=True,
        sara_redis_url="redis://127.0.0.1:63999/0",
        sara_qdrant_mode="memory",
    )


async def test_memory_manager_recall_and_consolidation() -> None:
    settings = _test_settings()
    vectors = VectorMemoryStore(settings)
    router = HybridModelRouter(settings)
    manager = MemoryManager(vectors, router)

    manager.remember_semantic("ws-a", "Always validate CSV schemas before analysis", kind="rule")
    manager.remember_semantic("ws-b", "Unrelated workspace fact", kind="rule")

    consolidation = await manager.consolidate_run(
        workspace_id="ws-a",
        run_id="run-mem-1",
        goal="Analyze CSV anomalies",
        status="completed",
        tasks=[{"node_key": "t1", "assigned_agent": "analyst", "status": "completed"}],
        verdict={"passed": True, "feedback": "Verified"},
    )
    assert consolidation["episodic_id"]

    recalled = manager.recall_for_goal("ws-a", "Analyze CSV anomalies")
    assert len(recalled["semantic"]) >= 1
    assert all(h["payload"]["workspace_id"] == "ws-a" for h in recalled["semantic"])
    assert len(recalled["episodic"]) == 1
    vectors.close()


async def test_mcp_builtin_tools_and_rbac_scope() -> None:
    registry = build_default_tool_registry()
    mcp = MCPClientManager()
    mcp.register_builtin_defaults(registry)

    read_rec = await registry.invoke("mcp_notes_read", "research", {"topic": "architecture"})
    assert read_rec.success is True
    assert len(read_rec.output.notes) == 1

    denied_write = await registry.invoke(
        "mcp_notes_write",
        "research",
        {"topic": "architecture", "content": "Unauthorized"},
    )
    assert denied_write.allowed is False

    allowed_write = await registry.invoke(
        "mcp_notes_write",
        "execution",
        {"topic": "architecture", "content": "Approved note"},
    )
    assert allowed_write.success is True
    assert allowed_write.output.total_notes == 2


async def test_hitl_pause_approve_and_reject_with_audit_logs() -> None:
    app = create_app(_test_settings())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            ws_res = await client.post("/api/v1/workspaces", json={"name": "hitl-ws"})
            ws_id = ws_res.json()["id"]

            # 1. HITL pause -> approve flow
            run_res = await client.post(
                "/api/v1/runs",
                json={"workspace_id": ws_id, "goal": "Write Python code to sum numbers"},
            )
            run_id = run_res.json()["id"]

            paused = await client.post(
                f"/api/v1/runs/{run_id}/execute",
                json={"hitl_enabled": True},
            )
            assert paused.status_code == 200
            assert paused.json()["status"] == "awaiting_approval"
            assert paused.json()["final_output"]["pending_approval"]["tool_name"] == "python_sandbox"

            resumed = await client.post(
                f"/api/v1/runs/{run_id}/approve",
                json={"decision": "approve", "feedback": "Looks safe"},
            )
            assert resumed.status_code == 200
            assert resumed.json()["status"] == "completed"
            assert resumed.json()["final_output"]["verdict"]["passed"] is True

            audits = await client.get(f"/api/v1/audit-logs?run_id={run_id}")
            assert audits.status_code == 200
            action_types = {a["action_type"] for a in audits.json()}
            assert "human_approval" in action_types
            assert "tool_call" in action_types

            episodic = await client.get(f"/api/v1/memories?workspace_id={ws_id}&tier=episodic")
            assert episodic.status_code == 200
            assert len(episodic.json()) >= 1

            # 2. HITL pause -> reject flow
            run2 = await client.post(
                "/api/v1/runs",
                json={"workspace_id": ws_id, "goal": "Write Python code to inspect metrics"},
            )
            run2_id = run2.json()["id"]
            await client.post(f"/api/v1/runs/{run2_id}/execute", json={"hitl_enabled": True})
            rejected = await client.post(
                f"/api/v1/runs/{run2_id}/approve",
                json={"decision": "reject", "feedback": "Stop execution"},
            )
            assert rejected.status_code == 200
            assert rejected.json()["status"] == "rejected"


async def test_workspace_rbac_override_blocks_execution_and_logs_audit() -> None:
    app = create_app(_test_settings())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            ws_res = await client.post("/api/v1/workspaces", json={"name": "locked-ws"})
            ws_id = ws_res.json()["id"]

            perm_res = await client.post(
                "/api/v1/permissions",
                json={
                    "workspace_id": ws_id,
                    "agent_role": "execution",
                    "tool_name": "python_sandbox",
                    "risk_tier": "compute",
                    "allowed": False,
                    "requires_human_approval": False,
                },
            )
            assert perm_res.status_code == 201

            mcp_res = await client.post(
                "/api/v1/mcp/servers",
                json={
                    "name": "github-mcp",
                    "transport": "stdio",
                    "endpoint": "npx @modelcontextprotocol/server-github",
                },
            )
            assert mcp_res.status_code == 201
            assert mcp_res.json()[0]["tool_name"] == "mcp_github-mcp_ping"

            run_res = await client.post(
                "/api/v1/runs",
                json={"workspace_id": ws_id, "goal": "Write Python script and run it"},
            )
            run_id = run_res.json()["id"]
            exec_res = await client.post(f"/api/v1/runs/{run_id}/execute")
            assert exec_res.status_code == 200
            assert exec_res.json()["status"] in {"escalated", "failed"}

            audits = await client.get(f"/api/v1/audit-logs?run_id={run_id}")
            decisions = {a["permission_decision"] for a in audits.json()}
            assert "denied" in decisions
