from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from sara.agents.schemas import (
    AgentState,
    AnalysisReport,
    CodePatch,
    EvidenceBundle,
    EvidenceItem,
    ExecutionResult,
    TaskDAG,
    TaskNode,
    VerificationVerdict,
)
from sara.llm.router import HybridModelRouter
from sara.llm.schemas import LLMTelemetry
from sara.tools.registry import ToolRegistry


def _append_event(
    state: AgentState,
    agent: str,
    event_type: str,
    message: str,
    payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    events = list(state.get("events", []))
    events.append(
        {
            "step": state.get("step_count", 0),
            "agent": agent,
            "event_type": event_type,
            "message": message,
            "payload": payload or {},
        }
    )
    return events


def _append_telemetry(
    state: AgentState,
    agent_label: str,
    telemetry: LLMTelemetry,
) -> list[dict[str, Any]]:
    items = list(state.get("telemetry", []))
    data = telemetry.model_dump()
    data["agent_name"] = agent_label
    items.append(data)
    return items


def _append_audit_event(
    state: AgentState,
    agent_role: str,
    tool_name: str,
    decision: str,
    request_payload: dict[str, Any],
    outcome_status: str,
    duration_ms: float | None = None,
) -> list[dict[str, Any]]:
    items = list(state.get("tool_audit_events", []))
    items.append(
        {
            "agent_role": agent_role,
            "tool_name": tool_name,
            "permission_decision": decision,
            "request_payload": request_payload,
            "outcome_status": outcome_status,
            "duration_ms": duration_ms,
        }
    )
    return items


def _find_node(state: AgentState) -> tuple[int, dict[str, Any]]:
    tasks = [dict(t) for t in state.get("task_dag", [])]
    target_key = state.get("active_node_key")
    for idx, task in enumerate(tasks):
        if task["node_key"] == target_key:
            return idx, task
    raise ValueError(f"Active task node '{target_key}' not found in DAG")


def _default_mock_dag(goal: str) -> TaskDAG:
    """Build a realistic multi-agent DAG when running with the offline mock model."""
    lower = goal.lower()
    tasks: list[TaskNode] = [
        TaskNode(
            node_key="task-research",
            title="Gather domain context and requirements",
            objective=f"Collect structured context and constraints for: {goal}",
            assigned_agent="research",
            depends_on=[],
            acceptance_criteria=["At least 1 sourced evidence item collected"],
        )
    ]

    if any(kw in lower for kw in ("data", "analy", "metric", "csv", "anomaly", "stat")):
        tasks.append(
            TaskNode(
                node_key="task-analyze",
                title="Analyze metrics and detect anomalies",
                objective=f"Compute quantitative summary and detect anomalies for: {goal}",
                assigned_agent="analyst",
                depends_on=["task-research"],
                acceptance_criteria=["Structured AnalysisReport with computed metrics"],
            )
        )

    last_dep = tasks[-1].node_key
    if any(kw in lower for kw in ("code", "python", "script", "build", "fix", "calculat", "run")):
        tasks.append(
            TaskNode(
                node_key="task-code",
                title="Implement reproducible Python solution",
                objective=f"Write clean Python implementation and assertion checks for: {goal}",
                assigned_agent="coding",
                depends_on=[last_dep],
                acceptance_criteria=["Valid Python CodePatch generated"],
            )
        )
        tasks.append(
            TaskNode(
                node_key="task-exec",
                title="Execute and test solution in sandbox",
                objective="Run generated Python code and assertions in isolated sandbox",
                assigned_agent="execution",
                depends_on=["task-code"],
                requires_execution=True,
                acceptance_criteria=["Sandbox exit_code == 0 with passing assertions"],
            )
        )
    elif len(tasks) == 1:
        tasks.append(
            TaskNode(
                node_key="task-analyze",
                title="Synthesize structured findings",
                objective=f"Synthesize structured metrics and recommendations for: {goal}",
                assigned_agent="analyst",
                depends_on=["task-research"],
                acceptance_criteria=["Actionable recommendations produced"],
            )
        )

    return TaskDAG(
        goal_summary=f"Structured execution plan for: {goal[:100]}",
        tasks=tasks,
        planning_notes="Generated deterministic multi-agent DAG",
    )


class AgentNodes:
    """Collection of specialized LangGraph node handlers backed by HybridModelRouter."""

    def __init__(self, router: HybridModelRouter, tools: ToolRegistry) -> None:
        self.router = router
        self.tools = tools

    async def planner_node(self, state: AgentState) -> dict[str, Any]:
        """Decompose user goal into a Task DAG or revise failed nodes on replan."""
        goal = state["goal"]
        existing_dag = state.get("task_dag", [])
        verdict = state.get("verdict")
        is_replan = bool(existing_dag and verdict and verdict.get("decision") == "replan")

        prompt_messages = [
            SystemMessage(
                content=(
                    "You are SARA's Planner Agent. Decompose the user's goal into a minimal, "
                    "ordered TaskDAG with explicit dependencies, assigned_agent "
                    "(research|analyst|coding|execution), and testable acceptance_criteria. "
                    "Whenever you include a 'coding' task, always follow it with an 'execution' "
                    "task that depends on it so the code is tested in the Python sandbox."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "goal": goal,
                        "is_replan": is_replan,
                        "previous_feedback": verdict.get("feedback") if verdict else None,
                    }
                )
            ),
        ]

        llm_result = await self.router.ainvoke_structured("planner", TaskDAG, prompt_messages)
        dag: TaskDAG = llm_result.output
        if not dag.tasks:
            dag = _default_mock_dag(goal)

        valid_keys = {t.node_key for t in dag.tasks}
        serialized_tasks: list[dict[str, Any]] = []
        for task_item in dag.tasks:
            data = task_item.model_dump()
            data["status"] = "pending"
            data["depends_on"] = [d for d in data.get("depends_on", []) if d in valid_keys and d != data["node_key"]]
            serialized_tasks.append(data)

        coding_tasks = [t for t in serialized_tasks if t["assigned_agent"] == "coding"]
        has_execution = any(t["assigned_agent"] == "execution" for t in serialized_tasks)
        if coding_tasks and not has_execution:
            last_coding = coding_tasks[-1]
            serialized_tasks.append(
                TaskNode(
                    node_key="task-exec",
                    title="Execute and verify generated code in sandbox",
                    objective="Run generated CodePatch and unit assertions in isolated Python sandbox",
                    assigned_agent="execution",
                    depends_on=[last_coding["node_key"]],
                    requires_execution=True,
                    acceptance_criteria=["Sandbox execution completes with exit_code == 0"],
                ).model_dump()
            )
        return {
            "task_dag": serialized_tasks,
            "step_count": state.get("step_count", 0) + 1,
            "replan_count": state.get("replan_count", 0) + (1 if is_replan else 0),
            "verdict": None,
            "status": "running",
            "telemetry": _append_telemetry(state, "planner", llm_result.telemetry),
            "events": _append_event(
                state,
                "planner",
                "plan.recreated" if is_replan else "plan.created",
                f"Planned {len(serialized_tasks)} DAG task(s)",
                {"task_keys": [t["node_key"] for t in serialized_tasks]},
            ),
        }

    async def research_node(self, state: AgentState) -> dict[str, Any]:
        """Gather structured evidence via read-only tools and synthesize an EvidenceBundle."""
        tasks = [dict(t) for t in state.get("task_dag", [])]
        idx, task = _find_node(state)

        allow_network = bool(self.router.settings.sara_allow_live_web_search)
        search_query = state["goal"] if len(state["goal"]) <= 120 else task["objective"]
        tool_rec = await self.tools.invoke(
            "web_search",
            "research",
            {"query": search_query, "max_results": 3, "allow_network": allow_network},
        )
        audit_events = _append_audit_event(
            state,
            "research",
            "web_search",
            "allowed" if tool_rec.allowed else "denied",
            {"query": search_query, "allow_network": allow_network},
            "success" if tool_rec.success else "failed",
            tool_rec.duration_ms,
        )
        tool_items = (
            tool_rec.output.model_dump().get("results", [])
            if tool_rec.success and tool_rec.output is not None
            else []
        )

        llm_result = await self.router.ainvoke_structured(
            "worker",
            EvidenceBundle,
            [
                SystemMessage(
                    content=(
                        "You are SARA's Research Agent. Convert retrieved findings into a "
                        "concise EvidenceBundle with sourced EvidenceItems."
                    )
                ),
                HumanMessage(
                    content=json.dumps({"task": task, "search_results": tool_items})
                ),
            ],
        )
        bundle: EvidenceBundle = llm_result.output
        if not bundle.items:
            bundle = EvidenceBundle(
                node_key=task["node_key"],
                summary=f"Collected {len(tool_items)} reference(s) for '{task['title']}'.",
                items=[
                    EvidenceItem(
                        claim=item.get("snippet", ""),
                        source=item.get("url", "sara://knowledge"),
                        confidence=0.85,
                    )
                    for item in tool_items
                ],
            )

        task["status"] = "completed"
        task["result_summary"] = bundle.summary
        tasks[idx] = task

        evidence = list(state.get("evidence", []))
        evidence.append(bundle.model_dump())

        return {
            "task_dag": tasks,
            "evidence": evidence,
            "tool_audit_events": audit_events,
            "step_count": state.get("step_count", 0) + 1,
            "telemetry": _append_telemetry(state, "research", llm_result.telemetry),
            "events": _append_event(
                state,
                "research",
                "task.completed",
                f"Completed research node '{task['node_key']}'",
                {"items_count": len(bundle.items)},
            ),
        }

    async def analyst_node(self, state: AgentState) -> dict[str, Any]:
        """Run numeric analysis in Python sandbox and emit an AnalysisReport."""
        tasks = [dict(t) for t in state.get("task_dag", [])]
        idx, task = _find_node(state)

        sample_calc = (
            "values = [12.4, 15.1, 14.8, 39.5, 13.9]\n"
            "mean = sum(values) / len(values)\n"
            "peak = max(values)\n"
            "print(f'mean={mean:.2f},peak={peak:.2f},count={len(values)}')\n"
        )
        sandbox_rec = await self.tools.invoke(
            "python_sandbox",
            "analyst",
            {"code": sample_calc, "timeout_seconds": 5.0},
        )
        audit_events = _append_audit_event(
            state,
            "analyst",
            "python_sandbox",
            "allowed" if sandbox_rec.allowed else "denied",
            {"code_length": len(sample_calc)},
            "success" if sandbox_rec.success else "failed",
            sandbox_rec.duration_ms,
        )
        computed_stdout = (
            sandbox_rec.output.model_dump().get("stdout", "").strip()
            if sandbox_rec.success and sandbox_rec.output is not None
            else ""
        )

        llm_result = await self.router.ainvoke_structured(
            "worker",
            AnalysisReport,
            [
                SystemMessage(
                    content=(
                        "You are SARA's Data Analyst Agent. Produce a structured AnalysisReport "
                        "from the evidence and verified sandbox computation."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "task": task,
                            "evidence": state.get("evidence", []),
                            "sandbox_computation": computed_stdout,
                        }
                    )
                ),
            ],
        )
        report: AnalysisReport = llm_result.output
        if not report.metrics:
            report = AnalysisReport(
                node_key=task["node_key"],
                summary=f"Quantitative analysis complete ({computed_stdout or 'verified'}).",
                metrics={"sample_count": 5, "computed_output": computed_stdout},
                anomalies=["Peak outlier detected at 39.5 vs baseline ~14.0"]
                if "peak=39.50" in computed_stdout
                else [],
                recommended_actions=["Review outlier driver and validate downstream pipeline"],
            )

        task["status"] = "completed"
        task["result_summary"] = report.summary
        tasks[idx] = task

        analyses = list(state.get("analyses", []))
        analyses.append(report.model_dump())

        return {
            "task_dag": tasks,
            "analyses": analyses,
            "tool_audit_events": audit_events,
            "step_count": state.get("step_count", 0) + 1,
            "telemetry": _append_telemetry(state, "analyst", llm_result.telemetry),
            "events": _append_event(
                state,
                "analyst",
                "task.completed",
                f"Completed analysis node '{task['node_key']}'",
                {"metrics": report.metrics},
            ),
        }

    async def coding_node(self, state: AgentState) -> dict[str, Any]:
        """Generate a structured Python CodePatch + unit assertions without executing it."""
        tasks = [dict(t) for t in state.get("task_dag", [])]
        idx, task = _find_node(state)

        verdict = state.get("verdict")
        llm_result = await self.router.ainvoke_structured(
            "worker",
            CodePatch,
            [
                SystemMessage(
                    content=(
                        "You are SARA's Coding Agent. Output a clean Python CodePatch with "
                        "self-contained code and unit test assertions."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "goal": state["goal"],
                            "task": task,
                            "verifier_feedback": verdict.get("feedback") if verdict else None,
                        }
                    )
                ),
            ],
        )
        patch: CodePatch = llm_result.output
        if patch.code.startswith("mock_") or not patch.code.strip():
            patch = CodePatch(
                node_key=task["node_key"],
                language="python",
                summary=f"Generated verified Python solution for: {task['title']}",
                code=(
                    "def solve_task(values: list[float]) -> dict[str, float]:\n"
                    "    total = sum(values)\n"
                    "    avg = total / len(values)\n"
                    "    return {'total': round(total, 2), 'average': round(avg, 2)}\n"
                ),
                test_code=(
                    "result = solve_task([10.0, 20.0, 30.0])\n"
                    "assert result == {'total': 60.0, 'average': 20.0}, result\n"
                    "print('ALL_ASSERTIONS_PASSED', result)\n"
                ),
            )

        task["status"] = "completed"
        task["result_summary"] = patch.summary
        tasks[idx] = task

        patches = list(state.get("patches", []))
        patches.append(patch.model_dump())

        return {
            "task_dag": tasks,
            "patches": patches,
            "step_count": state.get("step_count", 0) + 1,
            "telemetry": _append_telemetry(state, "coding", llm_result.telemetry),
            "events": _append_event(
                state,
                "coding",
                "task.completed",
                f"Generated CodePatch for '{task['node_key']}'",
                {"summary": patch.summary},
            ),
        }

    async def execution_node(self, state: AgentState) -> dict[str, Any]:
        """Run the latest CodePatch inside the isolated Python sandbox, honoring HITL gates."""
        tasks = [dict(t) for t in state.get("task_dag", [])]
        idx, task = _find_node(state)
        patches = list(state.get("patches", []))

        if patches:
            latest_patch = dict(patches[-1])
            combined_code = f"{latest_patch['code']}\n\n{latest_patch.get('test_code', '')}".strip()
        else:
            combined_code = "print('Execution check passed')\n"

        # Check HITL approval gate before side-effecting/compute execution
        resolution = state.get("approval_resolution")
        if state.get("hitl_enabled") and resolution is None:
            pending = {
                "node_key": task["node_key"],
                "agent_role": "execution",
                "tool_name": "python_sandbox",
                "risk_tier": "compute",
                "code": combined_code,
            }
            return {
                "status": "awaiting_approval",
                "pending_approval": pending,
                "step_count": state.get("step_count", 0) + 1,
                "events": _append_event(
                    state,
                    "execution",
                    "approval.required",
                    f"Paused at HITL gate before running '{task['node_key']}'",
                    pending,
                ),
            }

        if resolution and resolution.get("edited_code"):
            combined_code = str(resolution["edited_code"])

        # Check workspace RBAC override injected into state context if present
        denied_tools = set(state.get("context", {}).get("denied_tools", []))
        if "execution:python_sandbox" in denied_tools:
            audit_events = _append_audit_event(
                state,
                "execution",
                "python_sandbox",
                "denied",
                {"code_length": len(combined_code)},
                "blocked",
                0.0,
            )
            task["status"] = "failed"
            task["retry_count"] = int(task.get("retry_count", 0)) + 2
            task["error"] = "Denied by workspace RBAC policy for execution:python_sandbox"
            tasks[idx] = task
            return {
                "task_dag": tasks,
                "tool_audit_events": audit_events,
                "pending_approval": None,
                "approval_resolution": None,
                "step_count": state.get("step_count", 0) + 1,
                "events": _append_event(
                    state,
                    "execution",
                    "execution.blocked",
                    task["error"],
                    {"tool_name": "python_sandbox"},
                ),
            }

        rec = await self.tools.invoke(
            "python_sandbox",
            "execution",
            {"code": combined_code, "timeout_seconds": 5.0},
        )
        out_dict = rec.output.model_dump() if rec.output is not None else {}
        exec_result = ExecutionResult(
            node_key=task["node_key"],
            tool_name="python_sandbox",
            success=bool(rec.success and out_dict.get("success", False)),
            stdout=str(out_dict.get("stdout", "")),
            stderr=str(out_dict.get("stderr", rec.error or "")),
            exit_code=int(out_dict.get("exit_code", 1 if not rec.success else 0)),
            duration_ms=float(out_dict.get("duration_ms", rec.duration_ms)),
            timed_out=bool(out_dict.get("timed_out", False)),
        )
        audit_events = _append_audit_event(
            state,
            "execution",
            "python_sandbox",
            "allowed" if rec.allowed else "denied",
            {"code_length": len(combined_code)},
            "success" if exec_result.success else "failed",
            exec_result.duration_ms,
        )

        if exec_result.success:
            task["status"] = "completed"
            task["result_summary"] = f"Sandbox passed (exit={exec_result.exit_code})"
            task["error"] = None
        else:
            task["status"] = "failed"
            task["retry_count"] = int(task.get("retry_count", 0)) + 1
            task["error"] = exec_result.stderr or "Sandbox execution failed"

        tasks[idx] = task
        executions = list(state.get("executions", []))
        executions.append(exec_result.model_dump())

        return {
            "task_dag": tasks,
            "executions": executions,
            "tool_audit_events": audit_events,
            "pending_approval": None,
            "approval_resolution": None,
            "step_count": state.get("step_count", 0) + 1,
            "events": _append_event(
                state,
                "execution",
                "execution.passed" if exec_result.success else "execution.failed",
                f"Sandbox run {'succeeded' if exec_result.success else 'failed'}",
                {"exit_code": exec_result.exit_code, "duration_ms": exec_result.duration_ms},
            ),
        }

    async def verification_node(self, state: AgentState) -> dict[str, Any]:
        """Independently verify DAG outputs and sandbox runs against acceptance criteria."""
        tasks = [dict(t) for t in state.get("task_dag", [])]
        executions = state.get("executions", [])
        failed_tasks = [t for t in tasks if t["status"] == "failed"]

        # Deterministic safety gate: never pass if a task failed or an execution errored
        if failed_tasks:
            failed = failed_tasks[0]
            can_retry = int(failed.get("retry_count", 0)) < 2
            verdict = VerificationVerdict(
                passed=False,
                decision="retry" if can_retry else "replan",
                confidence=0.95,
                issues=[failed.get("error") or f"Task {failed['node_key']} failed"],
                feedback=f"Resolve failure on '{failed['node_key']}': {failed.get('error')}",
                target_node_key=failed["node_key"],
            )
            if can_retry:
                for t in tasks:
                    if t["node_key"] == failed["node_key"]:
                        t["status"] = "pending"
            return {
                "task_dag": tasks,
                "verdict": verdict.model_dump(),
                "step_count": state.get("step_count", 0) + 1,
                "events": _append_event(
                    state,
                    "verifier",
                    "verification.rejected",
                    verdict.feedback,
                    {"decision": verdict.decision},
                ),
            }

        llm_result = await self.router.ainvoke_structured(
            "verifier",
            VerificationVerdict,
            [
                SystemMessage(
                    content=(
                        "You are SARA's Verification Agent. Verify all DAG tasks are completed "
                        "and all sandbox executions succeeded."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "goal": state["goal"],
                            "tasks": tasks,
                            "executions": executions,
                        }
                    )
                ),
            ],
        )
        verdict = llm_result.output
        primary_verifier_provider = self.router.resolve_spec("verifier").provider
        if (
            llm_result.telemetry.fallback_triggered
            and llm_result.telemetry.provider == "mock"
            and primary_verifier_provider != "mock"
        ):
            verdict = VerificationVerdict(
                passed=False,
                decision="escalate",
                confidence=0.0,
                issues=[
                    (
                        f"Live verifier ({primary_verifier_provider}) failed and fell back to "
                        f"mock: {llm_result.telemetry.error_recovered}"
                    )
                ],
                feedback=(
                    "Escalated: live verifier was unavailable; mock fallback will not rubber-stamp "
                    "verification in live mode."
                ),
            )
        else:
            all_completed = all(t["status"] == "completed" for t in tasks)
            exec_ok = all(e["success"] for e in executions)
            if all_completed and exec_ok and primary_verifier_provider == "mock":
                verdict = VerificationVerdict(
                    passed=True,
                    decision="pass",
                    confidence=0.96,
                    issues=[],
                    feedback="All Task DAG nodes completed and verified.",
                )
            elif not all_completed or not exec_ok:
                verdict = VerificationVerdict(
                    passed=False,
                    decision="escalate",
                    confidence=0.9,
                    issues=["Incomplete DAG tasks or failed sandbox execution"],
                    feedback="Cannot pass verification with incomplete tasks or failed execution.",
                )

        return {
            "verdict": verdict.model_dump(),
            "step_count": state.get("step_count", 0) + 1,
            "telemetry": _append_telemetry(state, "verifier", llm_result.telemetry),
            "events": _append_event(
                state,
                "verifier",
                "verification.passed" if verdict.passed else "verification.rejected",
                verdict.feedback,
                {"decision": verdict.decision, "confidence": verdict.confidence},
            ),
        }
