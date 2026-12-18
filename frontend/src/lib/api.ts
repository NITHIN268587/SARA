export const API_BASE =
  process.env.NEXT_PUBLIC_SARA_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export interface Workspace {
  id: string;
  name: string;
  description: string | null;
  created_at: string;
}

export interface TaskNode {
  node_key: string;
  title: string;
  assigned_agent: string;
  depends_on: string[];
  status: string;
  retry_count: number;
  output_payload: { summary?: string; error?: string } | null;
}

export interface RunMetric {
  agent_role: string;
  provider: string;
  model_name: string;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
  fallback_triggered: boolean;
}

export interface AgentRun {
  id: string;
  workspace_id: string;
  thread_id: string;
  goal: string;
  status: string;
  current_agent: string | null;
  created_at: string;
}

export interface RunDetail extends AgentRun {
  completed_at: string | null;
  final_output: Record<string, unknown> | null;
  tasks: TaskNode[];
  metrics: RunMetric[];
}

export interface ModelRoute {
  role: string;
  provider: string;
  model_name: string;
  temperature: number;
}

export interface ToolSummary {
  name: string;
  description: string;
  risk_tier: string;
  allowed_roles: string[];
}

export interface MemoryItem {
  id: string;
  collection: string;
  payload: Record<string, unknown>;
}

export interface AuditLogEntry {
  id: string;
  run_id: string | null;
  agent_role: string;
  action_type: string;
  tool_name: string | null;
  permission_decision: string;
  outcome_status: string;
  duration_ms: number | null;
  created_at: string;
}

export interface BenchmarkCase {
  case_id: string;
  category: string;
  passed: boolean;
  expected_outcome: string;
  actual_outcome: string;
  latency_ms: number;
  steps_taken: number;
  tokens_used: number;
}

export interface BenchmarkReport {
  generated_at: string;
  total_cases: number;
  passed_cases: number;
  task_success_rate: number;
  verification_catch_rate: number;
  sandbox_security_block_rate: number;
  avg_latency_ms: number;
  total_tokens: number;
  cases: BenchmarkCase[];
}

export interface EvalSummary {
  total_runs: number;
  completed_runs: number;
  run_completion_rate: number;
  total_model_calls: number;
  fallback_triggers: number;
  avg_model_latency_ms: number;
  total_audit_events: number;
  latest_benchmark: BenchmarkReport | null;
  latest_adversarial: BenchmarkReport | null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`API ${res.status}: ${body}`);
  }
  return (await res.json()) as T;
}

export const saraApi = {
  readiness: () =>
    request<{ status: string; database: boolean; event_bus: { mode: string }; vector_store: { mode: string } }>(
      "/health/ready"
    ),
  listWorkspaces: () => request<Workspace[]>("/api/v1/workspaces"),
  createWorkspace: (name: string, description?: string) =>
    request<Workspace>("/api/v1/workspaces", {
      method: "POST",
      body: JSON.stringify({ name, description }),
    }),
  listRuns: (workspaceId?: string) =>
    request<AgentRun[]>(
      workspaceId ? `/api/v1/runs?workspace_id=${encodeURIComponent(workspaceId)}` : "/api/v1/runs"
    ),
  createRun: (workspaceId: string, goal: string) =>
    request<AgentRun>("/api/v1/runs", {
      method: "POST",
      body: JSON.stringify({ workspace_id: workspaceId, goal }),
    }),
  executeRun: (runId: string, hitlEnabled: boolean) =>
    request<RunDetail>(`/api/v1/runs/${runId}/execute`, {
      method: "POST",
      body: JSON.stringify({ hitl_enabled: hitlEnabled }),
    }),
  getRunDetail: (runId: string) => request<RunDetail>(`/api/v1/runs/${runId}/detail`),
  approveRun: (
    runId: string,
    decision: "approve" | "edit" | "reject",
    editedCode?: string,
    feedback?: string
  ) =>
    request<RunDetail>(`/api/v1/runs/${runId}/approve`, {
      method: "POST",
      body: JSON.stringify({ decision, edited_code: editedCode, feedback }),
    }),
  listModels: () => request<ModelRoute[]>("/api/v1/models"),
  listTools: () => request<ToolSummary[]>("/api/v1/tools"),
  listMemories: (workspaceId: string, tier: "semantic" | "episodic") =>
    request<MemoryItem[]>(
      `/api/v1/memories?workspace_id=${encodeURIComponent(workspaceId)}&tier=${tier}`
    ),
  addMemory: (workspaceId: string, content: string) =>
    request<MemoryItem>("/api/v1/memories", {
      method: "POST",
      body: JSON.stringify({ workspace_id: workspaceId, content, kind: "fact" }),
    }),
  listAuditLogs: () => request<AuditLogEntry[]>("/api/v1/audit-logs"),
  runBenchmarks: () => request<BenchmarkReport>("/api/v1/evals/run", { method: "POST" }),
  runAdversarialBenchmarks: () =>
    request<BenchmarkReport>("/api/v1/evals/adversarial", { method: "POST" }),
  getEvalSummary: () => request<EvalSummary>("/api/v1/evals/summary"),
};
