from __future__ import annotations

import asyncio

from sara.core.config import Settings
from sara.db.models import (
    AgentRun,
    AuditLog,
    CheckpointRecord,
    RunMetric,
    TaskNodeRecord,
    ToolPermission,
    Workspace,
)
from sara.db.session import DatabaseManager
from sara.infra.event_bus import EventBus
from sara.infra.vector_store import (
    EPISODIC_COLLECTION,
    SEMANTIC_COLLECTION,
    VectorMemoryStore,
)


async def test_database_models_roundtrip() -> None:
    settings = Settings(
        sara_env="test",
        sara_use_sqlite_fallback=True,
        sara_sqlite_url="sqlite+aiosqlite:///:memory:",
    )
    db = DatabaseManager(settings)
    await db.create_tables()

    assert await db.health_check() is True

    async for session in db.session():
        ws = Workspace(name="core-ws", description="Primary test workspace")
        session.add(ws)
        await session.flush()

        run = AgentRun(workspace_id=ws.id, goal="Analyze Q4 latency spikes", status="running")
        session.add(run)
        await session.flush()

        task = TaskNodeRecord(
            run_id=run.id,
            node_key="plan-1",
            title="Fetch metrics",
            assigned_agent="research",
            depends_on=[],
            acceptance_criteria=["Has p95 latency"],
        )
        checkpoint = CheckpointRecord(
            run_id=run.id,
            thread_id=run.thread_id,
            step_index=1,
            node_name="planner",
            requires_approval=False,
            state_snapshot={"step": 1},
        )
        perm = ToolPermission(
            workspace_id=ws.id,
            agent_role="execution",
            tool_name="python_sandbox",
            risk_tier="compute",
            allowed=True,
            requires_human_approval=True,
        )
        audit = AuditLog(
            run_id=run.id,
            agent_role="execution",
            action_type="tool_call",
            tool_name="python_sandbox",
            permission_decision="allowed",
            request_payload={"code": "print(1)"},
            outcome_status="success",
            duration_ms=12.4,
        )
        metric = RunMetric(
            run_id=run.id,
            agent_role="planner",
            provider="mock",
            model_name="mock-planner-v1",
            prompt_tokens=100,
            completion_tokens=45,
            latency_ms=15.0,
        )
        session.add_all([task, checkpoint, perm, audit, metric])
        await session.commit()

        loaded_run = await session.get(AgentRun, run.id)
        assert loaded_run is not None
        assert loaded_run.goal == "Analyze Q4 latency spikes"

    await db.close()


async def test_event_bus_in_memory_pubsub() -> None:
    settings = Settings(
        sara_env="test",
        sara_use_inmemory_bus_fallback=True,
        sara_redis_url="redis://127.0.0.1:63999/0",
    )
    bus = EventBus(settings)
    await bus.connect()
    assert bus.mode == "in-memory"

    received: list[dict[str, str]] = []

    async def _consume() -> None:
        async for msg in bus.subscribe("run:test-1"):
            received.append(msg)
            break

    consumer = asyncio.create_task(_consume())
    await asyncio.sleep(0.02)
    await bus.publish("run:test-1", {"event": "step.done", "node": "planner"})
    await asyncio.wait_for(consumer, timeout=1.0)

    assert received == [{"event": "step.done", "node": "planner"}]
    await bus.close()


def test_qdrant_vector_memory_store() -> None:
    settings = Settings(sara_env="test", sara_qdrant_mode="memory", sara_embedding_dim=128)
    store = VectorMemoryStore(settings)
    store.ensure_collections()

    health = store.health_check()
    assert health["status"] == "ok"
    assert SEMANTIC_COLLECTION in health["collections"]
    assert EPISODIC_COLLECTION in health["collections"]

    store.upsert_memory(
        SEMANTIC_COLLECTION,
        content="User prefers Python 3.12 with strict type hints.",
        metadata={"workspace_id": "ws-1", "kind": "preference"},
    )
    hits = store.search_memory(
        SEMANTIC_COLLECTION,
        query="User prefers Python 3.12 with strict type hints.",
        limit=1,
    )
    assert len(hits) == 1
    assert hits[0]["score"] > 0.99
    assert hits[0]["payload"]["kind"] == "preference"
    store.close()
