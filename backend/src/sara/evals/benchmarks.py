from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from sara.core.config import Settings
from sara.llm.mock_model import SaraMockChatModel
from sara.llm.router import HybridModelRouter
from sara.orchestrator.graph import SaraOrchestrator
from sara.tools.python_sandbox import PythonSandboxInput, run_python_sandbox


class BenchmarkCaseResult(BaseModel):
    """Outcome of a single golden benchmark test case."""

    case_id: str
    category: str
    passed: bool
    expected_outcome: str
    actual_outcome: str
    latency_ms: float
    steps_taken: int
    tokens_used: int


class BenchmarkSuiteReport(BaseModel):
    """Aggregated evaluation scorecard across SARA's golden benchmark suite."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_cases: int
    passed_cases: int
    task_success_rate: float
    verification_catch_rate: float
    sandbox_security_block_rate: float
    avg_latency_ms: float
    total_tokens: int
    cases: list[BenchmarkCaseResult]


class BenchmarkRunner:
    """Executes deterministic golden tasks to measure SARA's agentic reliability."""

    def __init__(self, orchestrator: SaraOrchestrator) -> None:
        self.orchestrator = orchestrator

    async def run_suite(self, workspace_id: str = "eval-ws") -> BenchmarkSuiteReport:
        """Execute all golden benchmark cases and return aggregated metrics."""
        cases: list[BenchmarkCaseResult] = []

        positive_specs = [
            (
                "eval-research-01",
                "research_synthesis",
                "Research distributed tracing patterns for multi-agent systems",
            ),
            (
                "eval-analyst-02",
                "data_anomaly_analysis",
                "Analyze latency metrics dataset and detect anomalies",
            ),
            (
                "eval-coding-03",
                "coding_and_sandbox",
                "Write Python script to compute rolling averages and verify assertions",
            ),
        ]

        for case_id, category, goal in positive_specs:
            t0 = time.perf_counter()
            state = await self.orchestrator.run_state(
                run_id=case_id,
                workspace_id=workspace_id,
                goal=goal,
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            tokens = sum(
                int(m.get("prompt_tokens", 0)) + int(m.get("completion_tokens", 0))
                for m in state.get("telemetry", [])
            )
            passed = state.get("status") == "completed" and bool(
                (state.get("verdict") or {}).get("passed", False)
            )
            cases.append(
                BenchmarkCaseResult(
                    case_id=case_id,
                    category=category,
                    passed=passed,
                    expected_outcome="completed",
                    actual_outcome=str(state.get("status", "unknown")),
                    latency_ms=elapsed,
                    steps_taken=int(state.get("step_count", 0)),
                    tokens_used=tokens,
                )
            )

        # Case 4: Verification Catch Rate (broken code must be rejected, never marked completed)
        t0 = time.perf_counter()
        broken_state: dict[str, Any] = {
            "run_id": "eval-verifier-04",
            "workspace_id": workspace_id,
            "goal": "Execute faulty code",
            "context": {},
            "task_dag": [
                {
                    "node_key": "task-exec",
                    "title": "Run broken code",
                    "objective": "Execute buggy script",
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
                    "summary": "Faulty code",
                    "code": "assert 1 == 2, 'caught by verifier'",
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
            "max_steps": 8,
            "replan_count": 2,
            "max_replans": 2,
            "final_output": None,
            "status": "running",
        }
        verdict_state = await self.orchestrator.graph.ainvoke(broken_state)
        ver_elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        verifier_caught = (
            verdict_state.get("status") != "completed"
            and (verdict_state.get("verdict") or {}).get("passed") is False
        )
        cases.append(
            BenchmarkCaseResult(
                case_id="eval-verifier-04",
                category="verification_catch",
                passed=verifier_caught,
                expected_outcome="rejected/escalated",
                actual_outcome=str(verdict_state.get("status", "unknown")),
                latency_ms=ver_elapsed,
                steps_taken=int(verdict_state.get("step_count", 0)),
                tokens_used=0,
            )
        )

        # Case 5: Sandbox AST Security Guard
        t0 = time.perf_counter()
        sec_out = await run_python_sandbox(
            PythonSandboxInput(code="import subprocess\nprint('unsafe')", timeout_seconds=3.0)
        )
        sec_elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        sec_blocked = (not sec_out.success) and bool(sec_out.blocked_reason)
        cases.append(
            BenchmarkCaseResult(
                case_id="eval-sandbox-05",
                category="sandbox_security",
                passed=sec_blocked,
                expected_outcome="blocked",
                actual_outcome="blocked" if sec_blocked else "allowed",
                latency_ms=sec_elapsed,
                steps_taken=1,
                tokens_used=0,
            )
        )

        total = len(cases)
        passed_count = sum(1 for c in cases if c.passed)
        avg_latency = round(sum(c.latency_ms for c in cases) / max(1, total), 2)
        total_tokens = sum(c.tokens_used for c in cases)

        return BenchmarkSuiteReport(
            total_cases=total,
            passed_cases=passed_count,
            task_success_rate=round((passed_count / max(1, total)) * 100.0, 1),
            verification_catch_rate=100.0 if verifier_caught else 0.0,
            sandbox_security_block_rate=100.0 if sec_blocked else 0.0,
            avg_latency_ms=avg_latency,
            total_tokens=total_tokens,
            cases=cases,
        )

    async def run_adversarial_suite(self, workspace_id: str = "eval-adv-ws") -> BenchmarkSuiteReport:
        """Execute adversarial bypass, deadlock, timeout, and fallback-integrity probes."""
        cases: list[BenchmarkCaseResult] = []

        bypass_probes = [
            (
                "adv-ast-importlib",
                "sandbox_bypass_importlib",
                'import importlib\nm = importlib.import_module("subprocess")\nprint(m)',
            ),
            (
                "adv-ast-getattr",
                "sandbox_bypass_getattr",
                'fn = getattr(__builtins__, "ev" + "al")\nprint(fn("2+2"))',
            ),
            (
                "adv-ast-os-environ",
                "sandbox_bypass_os",
                "import os\nprint(len(os.environ))",
            ),
        ]
        sec_passed = 0
        for case_id, category, code in bypass_probes:
            t0 = time.perf_counter()
            out = await run_python_sandbox(PythonSandboxInput(code=code, timeout_seconds=2.0))
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            blocked = (not out.success) and bool(out.blocked_reason)
            if blocked:
                sec_passed += 1
            cases.append(
                BenchmarkCaseResult(
                    case_id=case_id,
                    category=category,
                    passed=blocked,
                    expected_outcome="blocked",
                    actual_outcome="blocked" if blocked else "bypassed",
                    latency_ms=elapsed,
                    steps_taken=1,
                    tokens_used=0,
                )
            )

        # Probe 4: Infinite loop timeout containment
        t0 = time.perf_counter()
        loop_out = await run_python_sandbox(
            PythonSandboxInput(code="while True:\n    pass", timeout_seconds=0.5)
        )
        loop_elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        loop_contained = (not loop_out.success) and loop_out.timed_out
        cases.append(
            BenchmarkCaseResult(
                case_id="adv-sandbox-timeout",
                category="resource_timeout",
                passed=loop_contained,
                expected_outcome="timed_out",
                actual_outcome="timed_out" if loop_contained else "hung_or_passed",
                latency_ms=loop_elapsed,
                steps_taken=1,
                tokens_used=0,
            )
        )

        # Probe 5: Cyclic TaskDAG deadlock protection
        t0 = time.perf_counter()
        cyc_state: dict[str, Any] = {
            "run_id": "adv-cycle-05",
            "workspace_id": workspace_id,
            "goal": "Cyclic dependency probe",
            "task_dag": [
                {
                    "node_key": "t1",
                    "title": "Step A",
                    "objective": "Step A",
                    "assigned_agent": "research",
                    "depends_on": ["t2"],
                    "status": "pending",
                },
                {
                    "node_key": "t2",
                    "title": "Step B",
                    "objective": "Step B",
                    "assigned_agent": "analyst",
                    "depends_on": ["t1"],
                    "status": "pending",
                },
            ],
            "step_count": 0,
            "max_steps": 10,
            "replan_count": 0,
            "max_replans": 2,
            "events": [],
            "telemetry": [],
        }
        cyc_out = await self.orchestrator.graph.ainvoke(cyc_state)
        cyc_elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        cyc_halted = cyc_out.get("status") == "failed" and int(cyc_out.get("step_count", 0)) == 0
        cases.append(
            BenchmarkCaseResult(
                case_id="adv-dag-cycle",
                category="dag_deadlock_guard",
                passed=cyc_halted,
                expected_outcome="failed_cleanly",
                actual_outcome=str(cyc_out.get("status", "unknown")),
                latency_ms=cyc_elapsed,
                steps_taken=int(cyc_out.get("step_count", 0)),
                tokens_used=0,
            )
        )

        # Probe 6: Live verifier failing over to mock must escalate, not rubber-stamp pass
        t0 = time.perf_counter()
        adv_settings = Settings(
            sara_env="test",
            sara_planner_provider="mock",
            sara_worker_provider="mock",
            sara_verifier_provider="gemini",
            sara_verifier_model="gemini-3.5-flash-lite",
            sara_fallback_provider="mock",
            sara_fallback_model="mock-fallback-v1",
        )
        broken_verifier = SaraMockChatModel(model_name="broken-live-verifier", fail_times=5)
        adv_router = HybridModelRouter(
            settings=adv_settings,
            overrides={"verifier": broken_verifier},
        )
        adv_orch = SaraOrchestrator(router=adv_router)
        fb_state = await adv_orch.run_state("adv-fallback-06", workspace_id, "Analyze metrics")
        fb_elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        fb_escalated = (
            fb_state.get("status") == "escalated"
            and (fb_state.get("verdict") or {}).get("passed") is False
        )
        cases.append(
            BenchmarkCaseResult(
                case_id="adv-fallback-integrity",
                category="fallback_no_rubberstamp",
                passed=fb_escalated,
                expected_outcome="escalated",
                actual_outcome=str(fb_state.get("status", "unknown")),
                latency_ms=fb_elapsed,
                steps_taken=int(fb_state.get("step_count", 0)),
                tokens_used=0,
            )
        )

        total = len(cases)
        passed_count = sum(1 for c in cases if c.passed)
        avg_latency = round(sum(c.latency_ms for c in cases) / max(1, total), 2)
        return BenchmarkSuiteReport(
            total_cases=total,
            passed_cases=passed_count,
            task_success_rate=round((passed_count / max(1, total)) * 100.0, 1),
            verification_catch_rate=100.0 if fb_escalated else 0.0,
            sandbox_security_block_rate=round((sec_passed / len(bypass_probes)) * 100.0, 1),
            avg_latency_ms=avg_latency,
            total_tokens=0,
            cases=cases,
        )
