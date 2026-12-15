# SARA — System for Autonomous Reasoning & Action

**SARA (System for Autonomous Reasoning & Action)** is an enterprise-grade autonomous agentic AI platform built around **structured state, typed tool contracts, permissioned execution, multi-tier memory, MCP integration, Human-in-the-Loop oversight, and closed-loop verification**.

## Architecture Highlights

- **Stateful Multi-Agent Orchestration (LangGraph):** Cyclic Supervisor + specialized agents (`Planner`, `Research`, `Data Analyst`, `Coding`, `Execution`, `Verification`, `Memory Manager`) exchanging typed Pydantic state (`TaskDAG`, `EvidenceBundle`, `AnalysisReport`, `CodePatch`, `ExecutionResult`, `VerificationVerdict`).
- **Hybrid Model Router (LangChain):** Unified provider layer supporting OpenAI, Gemini, local Ollama models, and a deterministic mock/replay adapter with automatic fallbacks and per-step telemetry.
- **Security, Sandboxing & HITL:** AST-inspected isolated Python sandbox (`python -I`), workspace RBAC `PermissionPolicyEngine`, immutable `AuditLog`, and checkpoint pause/resume approvals.
- **Multi-Tier Memory & MCP:** Semantic and episodic vector memory in Qdrant + dynamic MCP server bridging into `ToolRegistry`.
- **Mission Control UI & Evaluations:** Next.js + React + TypeScript dashboard with live Task DAG visualization, HITL approval queue, memory browser, audit log explorer, and a golden benchmark suite.

## Development Phases

- [x] **Phase 1 — Foundation:** Repo architecture, config, DB/Qdrant/Redis layers, Hybrid LLM Router, FastAPI core, automated tests.
- [x] **Phase 2 — Core Intelligence:** LangGraph Supervisor, Task DAG Planner, specialized agents, sandboxed Python execution, SSE streaming.
- [x] **Phase 3 — Advanced Capabilities:** Multi-tier Memory Manager, MCP integration, Human-in-the-Loop approval gates, RBAC & audit logging.
- [x] **Phase 4 — Production Engineering:** Next.js Mission Control UI, evaluation benchmarks, ADRs, CI workflow, Docker deployment.

## Quick Start (Local Windows / CPU-Only)

### 1. Start the Backend API (port 8000)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
uvicorn sara.api.app:app --reload --port 8000
```

### 2. Start the Next.js Mission Control UI (port 3000)
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` for Mission Control and `http://localhost:8000/docs` for the OpenAPI docs.

## Documentation & Engineering Proof
- [Architecture Blueprint](docs/architecture.md)
- [Architecture Decision Records (ADRs)](docs/decisions/)
- [Interview Defense Guide](docs/interview-prep.md)
