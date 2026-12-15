# SARA — System for Autonomous Reasoning & Action

**SARA (System for Autonomous Reasoning & Action)** is an enterprise-grade autonomous agentic AI platform built around **structured state, typed tool contracts, permissioned execution, multi-tier memory, and closed-loop verification**.

## Architecture Highlights

- **Stateful Multi-Agent Orchestration (LangGraph):** Supervisor + 7 specialized agents (Planner, Research, Data Analyst, Coding, Execution, Verification, Memory Manager) exchanging typed Pydantic state rather than unstructured prose.
- **Hybrid Model Router (LangChain):** Unified provider layer supporting OpenAI, Gemini, local Ollama/Hugging Face models, and a deterministic mock/replay adapter with automatic fallbacks.
- **Persistence & Memory:**
  - **PostgreSQL** (with SQLite async local fallback) for runs, tasks, LangGraph checkpoints, tool permissions, metrics, and immutable audit logs.
  - **Redis** (with in-memory async fallback) for real-time event streaming and short-term cache.
  - **Qdrant** (embedded local disk or server mode) for semantic and episodic vector memory.
- **Observability:** Native structured telemetry stored in DB + optional **LangSmith** distributed tracing.

## Development Phases

- [x] **Phase 1 — Foundation:** Repo architecture, config, DB/Qdrant/Redis layers, Hybrid LLM Router, FastAPI core, automated tests.
- [ ] **Phase 2 — Core Intelligence:** LangGraph Supervisor, Task DAG Planner, specialized agents, sandboxed Python execution, SSE streaming.
- [ ] **Phase 3 — Advanced Capabilities:** Multi-tier Memory Manager, MCP integration, Human-in-the-Loop approval gates, RBAC & audit logging.
- [ ] **Phase 4 — Production Engineering:** Next.js Mission Control UI, evaluation benchmarks, Docker deployment, portfolio demos.

## Quick Start (Local Windows / CPU-Only)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
uvicorn sara.api.app:app --reload --port 8000
```

See [docs/architecture.md](docs/architecture.md) for the full design blueprint.
