# SARA — System for Autonomous Reasoning & Action (Architecture Blueprint)

## Core Design Principle
Agents in SARA do not collaborate via unstructured chat. Every transition operates over a strongly-typed state schema, validated Pydantic tool contracts, RBAC tool permissions, and closed-loop verification.

## Storage & Infrastructure Separation
- **PostgreSQL (SQLite local fallback):** Transactional system of record for workspaces, agent runs, Task DAG nodes, LangGraph checkpoints, RBAC permissions, telemetry metrics, and immutable audit logs.
- **Redis (In-memory async fallback):** Low-latency pub/sub event bus for real-time UI streaming and short-term execution state.
- **Qdrant (Embedded local or remote):** Dense vector collections for `sara_semantic_memory` and `sara_episodic_memory`.

## Hybrid Model Router
Every agent role (`planner`, `worker`, `verifier`, `memory`) resolves independently to an API model (`openai`, `gemini`), local model (`ollama`), or deterministic `mock` adapter via LangChain `BaseChatModel`, with automatic failover to a configured fallback provider.
