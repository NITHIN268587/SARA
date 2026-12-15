# SARA — System for Autonomous Reasoning & Action: Interview Defense Guide

Use this reference to explain every architectural choice directly from the codebase.

## 1. "How is SARA different from a basic LangChain agent loop?"
- **Typed State Machine (`backend/src/sara/orchestrator/graph.py`):** SARA runs a cyclic LangGraph `StateGraph` where a deterministic `supervisor_node` schedules `TaskDAG` dependencies (`depends_on`), tracks `step_count` / `replan_count` budgets, and enforces a mandatory `VerificationAgent` gate before completion.
- **Role Separation:** `CodingAgent` never executes code directly; `ExecutionAgent` is the scoped role that invokes `python_sandbox` through `ToolRegistry`.

## 2. "How do you prevent an agent from running dangerous Python on your server?"
- **AST Pre-Check + Isolated Subprocess (`backend/src/sara/tools/python_sandbox.py`):** `inspect_code_safety()` parses the AST and blocks unsafe imports (`subprocess`, `socket`, `ctypes`, `shutil`, `multiprocessing`) and calls (`eval`, `exec`, `os.system`) *before* spawning `sys.executable -I` in a fresh `TemporaryDirectory` with stripped env vars and an async timeout.

## 3. "Walk me through Human-in-the-Loop (HITL) pause and resume."
- When `hitl_enabled=True`, `execution_node` halts before calling `python_sandbox` and sets `status="awaiting_approval"` + `pending_approval`.
- `SaraOrchestrator._persist_state` writes the serialized `AgentState` to `CheckpointRecord` (`requires_approval=True, approval_status="pending"`).
- Calling `POST /api/v1/runs/{run_id}/approve` (`approve`, `edit`, or `reject`) logs an immutable `AuditLog` entry, restores the snapshot with `approval_resolution`, and resumes the LangGraph workflow seamlessly.

## 4. "How does memory work across runs?"
- `MemoryManager` (`backend/src/sara/memory/manager.py`) recalls workspace-scoped semantic facts (`sara_semantic_memory`) and past run trajectories (`sara_episodic_memory`) from Qdrant before planning, and extracts post-run lessons in `consolidate_run()`.

## 5. "How do you measure and verify quality?"
- `BenchmarkRunner` (`backend/src/sara/evals/benchmarks.py`) runs golden cases across research, data analysis, coding + sandbox execution, verification catch rate (broken code must be rejected), and sandbox security blocking, surfaced via `POST /api/v1/evals/run` and the Next.js Evaluation Dashboard.
