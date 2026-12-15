# ADR-002: Typed Pydantic State Handoffs Instead of Free-Text Agent Chat

- **Status:** Accepted
- **Context:** Multi-agent demos that exchange unstructured chat strings suffer from argument hallucination, broken downstream parsing, and non-deterministic control flow.
- **Decision:** All SARA agents communicate via `AgentState` (`backend/src/sara/agents/schemas.py`) and enforced `.with_structured_output()` Pydantic schemas (`TaskDAG`, `EvidenceBundle`, `AnalysisReport`, `CodePatch`, `ExecutionResult`, `VerificationVerdict`).
- **Consequences:**
  - `supervisor_node` schedules ready nodes deterministically based on `depends_on` status rather than guessing from prose.
  - `VerificationAgent` evaluates concrete execution exit codes and structured evidence before permitting `status="completed"`.
