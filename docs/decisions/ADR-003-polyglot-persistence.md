# ADR-003: Polyglot Persistence (PostgreSQL + Redis + Qdrant) with Local Fallbacks

- **Status:** Accepted
- **Context:** Transactional workflow state, real-time streaming pub/sub events, and semantic vector search have fundamentally different access patterns.
- **Decision:** Separate storage into PostgreSQL (runs, Task DAG nodes, checkpoints, RBAC permissions, audit logs, metrics), Redis (real-time SSE event bus), and Qdrant (`sara_semantic_memory` and `sara_episodic_memory`), with local-first dev adapters (async SQLite, in-memory async bus, local-disk Qdrant).
- **Consequences:** Production deployments scale each datastore independently via Docker/cloud managed services while developers can boot and test the entire platform locally with zero external dependencies.
