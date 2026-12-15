from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langgraph.graph import END, StateGraph
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from sara.agents.nodes import AgentNodes
from sara.agents.schemas import AgentState
from sara.core.logging import get_logger
from sara.db.models import AgentRun, RunMetric, TaskNodeRecord
from sara.infra.event_bus import EventBus
from sara.llm.router import HybridModelRouter
from sara.tools.defaults import build_default_tool_registry
from sara.tools.registry import ToolRegistry

logger = get_logger(__name__)


def _supervisor_node(state: AgentState) -> dict[str, Any]:
    """Deterministic LangGraph supervisor routing tasks based on DAG & verdict state."""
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
    """Assemble structured final deliverable once verification passes or halts."""
    verdict = state.get("verdict") or {}
    passed = bool(verdict.get("passed", False))
    final_status = "completed" if passed else state.get("status", "failed")
    if final_status == "running":
        final_status = "failed"

    final_output = {
        "goal": state["goal"],
        "status": final_status,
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
    ) -> None:
        self.router = router
        self.tools = tools or build_default_tool_registry()
        self.bus = bus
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

    async def run_state(
        self,
        run_id: str,
        workspace_id: str,
        goal: str,
        max_steps: int = 20,
    ) -> AgentState:
        """Execute the LangGraph workflow in memory and stream events to EventBus."""
        initial_state: AgentState = {
            "run_id": run_id,
            "workspace_id": workspace_id,
            "goal": goal,
            "context": {},
            "task_dag": [],
            "active_node_key": None,
            "next_agent": "planner",
            "evidence": [],
            "analyses": [],
            "patches": [],
            "executions": [],
            "verdict": None,
            "telemetry": [],
            "events": [],
            "step_count": 0,
            "max_steps": max_steps,
            "replan_count": 0,
            "max_replans": 2,
            "final_output": None,
            "status": "running",
        }

        emitted_count = 0
        final_state: AgentState = dict(initial_state)

        async for chunk in self.graph.astream(initial_state, stream_mode="values"):
            final_state = chunk
            events = chunk.get("events", [])
            if self.bus is not None and len(events) > emitted_count:
                for event in events[emitted_count:]:
                    await self.bus.publish(f"run:{run_id}", event)
                emitted_count = len(events)

        return final_state

    async def execute_and_persist(
        self,
        run_id: str,
        db: AsyncSession,
        max_steps: int = 20,
    ) -> AgentRun:
        """Run the workflow for an existing AgentRun and persist tasks, metrics, and outcome."""
        run = await db.get(AgentRun, run_id)
        if run is None:
            raise ValueError(f"AgentRun '{run_id}' not found")

        run.status = "running"
        run.current_agent = "supervisor"
        await db.commit()

        final_state = await self.run_state(
            run_id=run.id,
            workspace_id=run.workspace_id,
            goal=run.goal,
            max_steps=max_steps,
        )

        # Replace task nodes and metrics cleanly for this run execution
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

        run.status = final_state.get("status", "failed")
        run.current_agent = "finalize"
        run.final_output = final_state.get("final_output")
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
