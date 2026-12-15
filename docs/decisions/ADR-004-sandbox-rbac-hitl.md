# ADR-004: Defense-in-Depth Execution Security (Sandbox + RBAC + HITL)

- **Status:** Accepted
- **Context:** Allowing autonomous agents to generate and execute code or write external state introduces severe host-compromise and unintended side-effect risks.
- **Decision:**
  1. Separate `CodingAgent` (writes `CodePatch`) from `ExecutionAgent` (invokes `python_sandbox`).
  2. Enforce AST safety inspection before spawning `python -I` in an isolated temporary directory with stripped environment variables and timeouts.
  3. Enforce workspace-level RBAC via `PermissionPolicyEngine` + `ToolRegistry` and log every action to an immutable `AuditLog` table.
  4. Support Human-in-the-Loop (`hitl_enabled`) checkpoint pauses persisted in `CheckpointRecord` and resumed via `POST /api/v1/runs/{run_id}/approve`.
- **Consequences:** Unauthorized role invocations, dangerous imports, and unapproved compute runs are blocked and auditable end to end.
