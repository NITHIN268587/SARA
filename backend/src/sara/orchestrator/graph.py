from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langgraph.graph import END, StateGraph
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from sara.agents.nodes import AgentNodes
from sara.agents.schemas import AgentState
from sara.core.logging import get_logger
from sara.db.models import (
    AgentRun,
    CheckpointRecord,
    RunMetric,
    TaskNodeRecord,
    ToolPermission,
)
from sara.infra.event_bus import EventBus
from sara.llm.router import HybridModelRouter
from sara.memory.manager import MemoryManager
from sara.security.policy import PermissionPolicyEngine
from sara.tools.defaults import build_default_tool_registry
from sara.tools.registry import ToolRegistry

logger = get_logger(__name__)


def _supervisor_node(state: AgentState) -> dict[str, Any]:
    """Deterministic LangGraph supervisor routing tasks based on DAG, HITL, & verdict state."""
    if state.get("status") == "awaiting_approval" and state.get("pending_approval"):
        return {"next_agent": "finalize", "status": "awaiting_approval"}

    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 20)
    if step_count >= max_steps:
        return {"next_agent": "finalize", "status": "failed"}

    tasks = state.get("task_dag", [])
    if not tasks:
        return {"next_agent": "planner", "active_node_key": None, "status": "running"}

    verdict = state.get("verdict")
    if verdict is not None:
        decision = verdict.get("decision")
        if verdict.get("passed") or decision == "pass":
            return {"next_agent": "finalize", "status": "completed"}
        if decision == "replan":
            if state.get("replan_count", 0) < state.get("max_replans", 2):
                return {"next_agent": "planner", "active_node_key": None}
            return {"next_agent": "finalize", "status": "escalated"}
        if decision == "escalate":
            return {"next_agent": "finalize", "status": "escalated"}

    completed_keys = {t["node_key"] for t in tasks if t["status"] == "completed"}
    failed_tasks = [t for t in tasks if t["status"] == "failed"]
    if failed_tasks:
        return {"next_agent": "verifier", "active_node_key": failed_tasks[0]["node_key"]}

    for task in tasks:
        if task["status"] == "pending" and all(dep in completed_keys for dep in task["depends_on"]):
            return {
                "next_agent": task["assigned_agent"],
                "active_node_key": task["node_key"],
            }

    if all(t["status"] == "completed" for t in tasks):
        return {"next_agent": "verifier", "active_node_key": None}

    return {"next_agent": "finalize", "status": "failed"}


def _finalize_node(state: AgentState) -> dict[str, Any]:
    """Assemble structured final deliverable or preserve HITL awaiting_approval state."""
    if state.get("status") == "awaiting_approval" and state.get("pending_approval"):
        return {
            "status": "awaiting_approval",
            "final_output": {
                "goal": state["goal"],
                "status": "awaiting_approval",
                "pending_approval": state.get("pending_approval"),
                "tasks": state.get("task_dag", []),
                "step_count": state.get("step_count", 0),
            },
        }

    verdict = state.get("verdict") or {}
    passed = bool(verdict.get("passed", False))
    final_status = "completed" if passed else state.get("status", "failed")
    if final_status == "running":
        final_status = "failed"

    final_output = {
        "goal": state["goal"],
        "status": final_status,
        "recalled_memories": state.get("recalled_memories", {}),
        "tasks": state.get("task_dag", []),
        "evidence": state.get("evidence", []),
        "analyses": state.get("analyses", []),
        "patches": state.get("patches", []),
        "executions": state.get("executions", []),
        "verdict": verdict,
        "step_count": state.get("step_count", 0),
    }
    return {"final_output": final_output, "status": final_status}


def _route_from_supervisor(state: AgentState) -> str:
    return str(state.get("next_agent", "finalize"))


class SaraOrchestrator:
    """Compiles and executes SARA's cyclic multi-agent LangGraph workflow."""

    def __init__(
        self,
        router: HybridModelRouter,
        tools: ToolRegistry | None = None,
        bus: EventBus | None = None,
        memory: MemoryManager | None = None,
        policy: PermissionPolicyEngine | None = None,
    ) -> None:
        self.router = router
        self.tools = tools or build_default_tool_registry()
        self.bus = bus
        self.memory = memory
        self.policy = policy or PermissionPolicyEngine()
        self.nodes = AgentNodes(self.router, self.tools)
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("supervisor", _supervisor_node)
        builder.add_node("planner", self.nodes.planner_node)
        builder.add_node("research", self.nodes.research_node)
        builder.add_node("analyst", self.nodes.analyst_node)
        builder.add_node("coding", self.nodes.coding_node)
        builder.add_node("execution", self.nodes.execution_node)
        builder.add_node("verifier", self.nodes.verification_node)
        builder.add_node("finalize", _finalize_node)

        builder.set_entry_point("supervisor")
        builder.add_conditional_edges(
            "supervisor",
            _route_from_supervisor,
            {
                "planner": "planner",
                "research": "research",
                "analyst": "analyst",
                "coding": "coding",
                "execution": "execution",
                "verifier": "verifier",
                "finalize": "finalize",
            },
        )
        for worker in ("planner", "research", "analyst", "coding", "execution", "verifier"):
            builder.add_edge(worker, "supervisor")
        builder.add_edge("finalize", END)
        return builder.compile()

    async def _stream_graph(self, state: AgentState, run_id: str) -> AgentState:
        """Run graph.astream and publish newly added events to EventBus."""
        emitted_count = len(state.get("events", []))
        final_state: AgentState = dict(state)
        async for chunk in self.graph.astream(state, stream_mode="values"):
            final_state = chunk
            events = chunk.get("events", [])
            if self.bus is not None and len(events) > emitted_count:
                for event in events[emitted_count:]:
                    await self.bus.publish(f"run:{run_id}", event)
                emitted_count = len(events)
        return final_state

    async def run_state(
        self,
        run_id: str,
        workspace_id: str,
        goal: str,
        max_steps: int = 20,
        hitl_enabled: bool = False,
        context: dict[str, Any] | None = None,
    ) -> AgentState:
        """Execute the LangGraph workflow in memory and stream events to EventBus."""
        recalled: dict[str, Any] = {"semantic": [], "episodic": []}
        initial_events: list[dict[str, Any]] = []
        if self.memory is not None:
            recalled = self.memory.recall_for_goal(workspace_id, goal)
            initial_events.append(
                {
                    "step": 0,
                    "agent": "memory",
                    "event_type": "memory.recalled",
                    "message": (
                        f"Recalled {len(recalled['semantic'])} semantic & "
                        f"{len(recalled['episodic'])} episodic memories"
                    ),
                    "payload": {
                        "semantic_count": len(recalled["semantic"]),
                        "episodic_count": len(recalled["episodic"]),
                    },
                }
            )
            if self.bus is not None:
                await self.bus.publish(f"run:{run_id}", initial_events[0])

        initial_state: AgentState = {
            "run_id": run_id,
            "workspace_id": workspace_id,
            "goal": goal,
            "context": context or {},
            "hitl_enabled": hitl_enabled,
            "recalled_memories": recalled,
            "pending_approval": None,
            "approval_resolution": None,
            "tool_audit_events": [],
            "task_dag": [],
            "active_node_key": None,
            "next_agent": "planner",
            "evidence": [],
            "analyses": [],
            "patches": [],
            "executions": [],
            "verdict": None,
            "telemetry": [],
            "events": initial_events,
            "step_count": 0,
            "max_steps": max_steps,
            "replan_count": 0,
            "max_replans": 2,
            "final_output": None,
            "status": "running",
        }
        return await self._stream_graph(initial_state, run_id)

    async def _persist_state(
        self,
        run: AgentRun,
        final_state: AgentState,
        db: AsyncSession,
        audit_offset: int = 0,
    ) -> AgentRun:
        """Persist task nodes, metrics, audit logs, checkpoints, and consolidated memories."""
        await db.execute(delete(TaskNodeRecord).where(TaskNodeRecord.run_id == run.id))
        await db.execute(delete(RunMetric).where(RunMetric.run_id == run.id))

        for task in final_state.get("task_dag", []):
            db.add(
                TaskNodeRecord(
                    run_id=run.id,
                    node_key=task["node_key"],
                    title=task["title"],
                    assigned_agent=task["assigned_agent"],
                    depends_on=task.get("depends_on", []),
                    acceptance_criteria=task.get("acceptance_criteria", []),
                    status=task.get("status", "pending"),
                    output_payload={"summary": task.get("result_summary"), "error": task.get("error")},
                    retry_count=int(task.get("retry_count", 0)),
                )
            )

        for item in final_state.get("telemetry", []):
            db.add(
                RunMetric(
                    run_id=run.id,
                    agent_role=item.get("agent_name", item.get("role", "worker")),
                    provider=item.get("provider", "mock"),
                    model_name=item.get("model_name", "unknown"),
                    prompt_tokens=int(item.get("prompt_tokens", 0)),
                    completion_tokens=int(item.get("completion_tokens", 0)),
                    latency_ms=float(item.get("latency_ms", 0.0)),
                    fallback_triggered=bool(item.get("fallback_triggered", False)),
                )
            )

        for audit in final_state.get("tool_audit_events", [])[audit_offset:]:
            await self.policy.record_audit(
                db=db,
                run_id=run.id,
                agent_role=audit["agent_role"],
                action_type="tool_call",
                tool_name=audit["tool_name"],
                permission_decision=audit["permission_decision"],
                request_payload=audit.get("request_payload", {}),
                outcome_status=audit["outcome_status"],
                duration_ms=audit.get("duration_ms"),
            )

        run_status = final_state.get("status", "failed")
        if run_status == "awaiting_approval":
            db.add(
                CheckpointRecord(
                    run_id=run.id,
                    thread_id=run.thread_id,
                    step_index=int(final_state.get("step_count", 0)),
                    node_name="execution",
                    requires_approval=True,
                    approval_status="pending",
                    state_snapshot=dict(final_state),
                )
            )
            run.status = "awaiting_approval"
            run.current_agent = "execution"
            run.final_output = final_state.get("final_output")
            await db.commit()
            await db.refresh(run)
            if self.bus is not None:
                await self.bus.publish(
                    f"run:{run.id}",
                    {
                        "event_type": "run.awaiting_approval",
                        "run_id": run.id,
                        "status": run.status,
                    },
                )
            return run

        final_output = dict(final_state.get("final_output") or {})
        if self.memory is not None and run_status in {"completed", "failed", "escalated"}:
            consolidation = await self.memory.consolidate_run(
                workspace_id=run.workspace_id,
                run_id=run.id,
                goal=run.goal,
                status=run_status,
                tasks=final_state.get("task_dag", []),
                verdict=final_state.get("verdict"),
            )
            final_output["memory_consolidation"] = consolidation

        run.status = run_status
        run.current_agent = "finalize"
        run.final_output = final_output
        run.completed_at = datetime.now(UTC)
        await db.commit()
        await db.refresh(run)

        if self.bus is not None:
            await self.bus.publish(
                f"run:{run.id}",
                {
                    "event_type": "run.finished",
                    "run_id": run.id,
                    "status": run.status,
                },
            )
        logger.info("sara_run_finished", run_id=run.id, status=run.status)
        return run

    async def _load_denied_tools(self, workspace_id: str, db: AsyncSession) -> list[str]:
        rows = await db.scalars(
            select(ToolPermission).where(
                ToolPermission.workspace_id == workspace_id,
                ToolPermission.allowed.is_(False),
            )
        )
        return [f"{row.agent_role}:{row.tool_name}" for row in rows]

    async def execute_and_persist(
        self,
        run_id: str,
        db: AsyncSession,
        max_steps: int = 20,
        hitl_enabled: bool = False,
    ) -> AgentRun:
        """Run the workflow for an existing AgentRun and persist tasks, metrics, and outcome."""
        run = await db.get(AgentRun, run_id)
        if run is None:
            raise ValueError(f"AgentRun '{run_id}' not found")

        run.status = "running"
        run.current_agent = "supervisor"
        await db.commit()

        denied_tools = await self._load_denied_tools(run.workspace_id, db)
        final_state = await self.run_state(
            run_id=run.id,
            workspace_id=run.workspace_id,
            goal=run.goal,
            max_steps=max_steps,
            hitl_enabled=hitl_enabled,
            context={"denied_tools": denied_tools},
        )
        return await self._persist_state(run, final_state, db)

    async def resume_from_approval(
        self,
        run_id: str,
        decision: str,
        db: AsyncSession,
        edited_code: str | None = None,
        feedback: str | None = None,
    ) -> AgentRun:
        """Resume a run paused at a Human-in-the-Loop approval checkpoint."""
        run = await db.get(AgentRun, run_id)
        if run is None:
            raise ValueError(f"AgentRun '{run_id}' not found")

        checkpoint = await db.scalar(
            select(CheckpointRecord)
            .where(
                CheckpointRecord.run_id == run_id,
                CheckpointRecord.requires_approval.is_(True),
                CheckpointRecord.approval_status == "pending",
            )
            .order_by(CheckpointRecord.created_at.desc())
        )
        if checkpoint is None:
            raise ValueError(f"No pending approval checkpoint found for run '{run_id}'")

        await self.policy.record_audit(
            db=db,
            run_id=run.id,
            agent_role="human",
            action_type="human_approval",
            tool_name="python_sandbox",
            permission_decision=decision,
            request_payload={"feedback": feedback, "edited": bool(edited_code)},
            outcome_status="resolved",
        )

        snapshot: AgentState = dict(checkpoint.state_snapshot)
        audit_offset = len(snapshot.get("tool_audit_events", []))

        if decision == "reject":
            checkpoint.approval_status = "rejected"
            snapshot["status"] = "rejected"
            snapshot["pending_approval"] = None
            snapshot["final_output"] = {
                "goal": run.goal,
                "status": "rejected",
                "feedback": feedback or "Rejected by human reviewer",
                "tasks": snapshot.get("task_dag", []),
            }
            return await self._persist_state(run, snapshot, db, audit_offset=audit_offset)

        checkpoint.approval_status = "approved"
        snapshot["status"] = "running"
        snapshot["approval_resolution"] = {
            "decision": decision,
            "edited_code": edited_code,
            "feedback": feedback,
        }
        snapshot["pending_approval"] = None
        await db.commit()

        final_state = await self._stream_graph(snapshot, run.id)
        return await self._persist_state(run, final_state, db, audit_offset=audit_offset)
