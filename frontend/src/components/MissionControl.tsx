"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Brain,
  CheckCircle2,
  Cpu,
  Play,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Wrench,
  XCircle,
} from "lucide-react";
import {
  AgentRun,
  AuditLogEntry,
  BenchmarkReport,
  EvalSummary,
  MemoryItem,
  ModelRoute,
  RunDetail,
  ToolSummary,
  Workspace,
  saraApi,
} from "@/lib/api";

type TabId = "orchestrator" | "hitl" | "memory" | "models" | "evals";

const STATUS_BADGES: Record<string, string> = {
  completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  running: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  awaiting_approval: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  failed: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  escalated: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  rejected: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  queued: "bg-slate-500/15 text-slate-300 border-slate-500/30",
};

export function MissionControl() {
  const [tab, setTab] = useState<TabId>("orchestrator");
  const [backendStatus, setBackendStatus] = useState<string>("checking...");
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [selectedWs, setSelectedWs] = useState<string>("");
  const [newWsName, setNewWsName] = useState("");
  const [runs, setRuns] = useState<AgentRun[]>([]);
  const [activeRun, setActiveRun] = useState<RunDetail | null>(null);

  const [goal, setGoal] = useState(
    "Analyze latency metrics and write Python code to calculate rolling averages"
  );
  const [hitlEnabled, setHitlEnabled] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [editedCode, setEditedCode] = useState("");
  const [approvalFeedback, setApprovalFeedback] = useState("");

  const [models, setModels] = useState<ModelRoute[]>([]);
  const [tools, setTools] = useState<ToolSummary[]>([]);
  const [semanticMemories, setSemanticMemories] = useState<MemoryItem[]>([]);
  const [episodicMemories, setEpisodicMemories] = useState<MemoryItem[]>([]);
  const [newMemoryText, setNewMemoryText] = useState("");
  const [audits, setAudits] = useState<AuditLogEntry[]>([]);
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);
  const [adversarial, setAdversarial] = useState<BenchmarkReport | null>(null);

  const loadWorkspaceScopedData = useCallback(async (wsId: string) => {
    if (!wsId) return;
    const [runList, sem, epi] = await Promise.all([
      saraApi.listRuns(wsId),
      saraApi.listMemories(wsId, "semantic"),
      saraApi.listMemories(wsId, "episodic"),
    ]);
    setRuns(runList);
    setSemanticMemories(sem);
    setEpisodicMemories(epi);
  }, []);

  const bootstrap = useCallback(async () => {
    try {
      const [ready, wsList, routeList, toolList, auditList, summary] = await Promise.all([
        saraApi.readiness(),
        saraApi.listWorkspaces(),
        saraApi.listModels(),
        saraApi.listTools(),
        saraApi.listAuditLogs(),
        saraApi.getEvalSummary(),
      ]);
      setBackendStatus(
        `${ready.status.toUpperCase()} · DB=${ready.database ? "ok" : "err"} · Bus=${ready.event_bus.mode} · Qdrant=${ready.vector_store.mode}`
      );
      setWorkspaces(wsList);
      setModels(routeList);
      setTools(toolList);
      setAudits(auditList);
      setEvalSummary(summary);
      if (summary.latest_benchmark) setBenchmark(summary.latest_benchmark);
      if (summary.latest_adversarial) setAdversarial(summary.latest_adversarial);

      let wsId = wsList[0]?.id;
      if (!wsId) {
        const created = await saraApi.createWorkspace(
          "sara-default",
          "Primary SARA Mission Control workspace"
        );
        setWorkspaces([created]);
        wsId = created.id;
      }
      setSelectedWs(wsId);
      await loadWorkspaceScopedData(wsId);
      setErrorMsg(null);
    } catch (err) {
      setBackendStatus("OFFLINE");
      setErrorMsg(err instanceof Error ? err.message : "Failed to reach SARA backend");
    }
  }, [loadWorkspaceScopedData]);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  async function handleCreateWorkspace(e: React.FormEvent) {
    e.preventDefault();
    if (!newWsName.trim()) return;
    setBusy(true);
    try {
      const created = await saraApi.createWorkspace(newWsName.trim());
      setWorkspaces((prev) => [created, ...prev]);
      setSelectedWs(created.id);
      setNewWsName("");
      await loadWorkspaceScopedData(created.id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Workspace creation failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleLaunchRun(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedWs || !goal.trim()) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const created = await saraApi.createRun(selectedWs, goal.trim());
      const detail = await saraApi.executeRun(created.id, hitlEnabled);
      setActiveRun(detail);
      const pending = (detail.final_output as Record<string, unknown> | null)?.pending_approval as
        | { code?: string }
        | undefined;
      if (pending?.code) setEditedCode(pending.code);
      await Promise.all([
        loadWorkspaceScopedData(selectedWs),
        saraApi.listAuditLogs().then(setAudits),
        saraApi.getEvalSummary().then(setEvalSummary),
      ]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Run execution failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleSelectRun(runId: string) {
    setBusy(true);
    try {
      const detail = await saraApi.getRunDetail(runId);
      setActiveRun(detail);
      const pending = (detail.final_output as Record<string, unknown> | null)?.pending_approval as
        | { code?: string }
        | undefined;
      if (pending?.code) setEditedCode(pending.code);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to fetch run detail");
    } finally {
      setBusy(false);
    }
  }

  async function handleApproval(decision: "approve" | "edit" | "reject") {
    if (!activeRun) return;
    setBusy(true);
    try {
      const updated = await saraApi.approveRun(
        activeRun.id,
        decision,
        decision === "edit" ? editedCode : undefined,
        approvalFeedback || undefined
      );
      setActiveRun(updated);
      setApprovalFeedback("");
      await Promise.all([
        loadWorkspaceScopedData(selectedWs),
        saraApi.listAuditLogs().then(setAudits),
        saraApi.getEvalSummary().then(setEvalSummary),
      ]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Approval action failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleAddMemory(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedWs || !newMemoryText.trim()) return;
    setBusy(true);
    try {
      await saraApi.addMemory(selectedWs, newMemoryText.trim());
      setNewMemoryText("");
      await loadWorkspaceScopedData(selectedWs);
    } finally {
      setBusy(false);
    }
  }

  async function handleRunBenchmarks() {
    setBusy(true);
    try {
      const report = await saraApi.runBenchmarks();
      setBenchmark(report);
      const summary = await saraApi.getEvalSummary();
      setEvalSummary(summary);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Benchmark suite failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleRunAdversarial() {
    setBusy(true);
    try {
      const report = await saraApi.runAdversarialBenchmarks();
      setAdversarial(report);
      const summary = await saraApi.getEvalSummary();
      setEvalSummary(summary);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Adversarial suite failed");
    } finally {
      setBusy(false);
    }
  }

  const finalOut = (activeRun?.final_output ?? {}) as Record<string, unknown>;
  const pendingApproval = finalOut.pending_approval as
    | { node_key?: string; tool_name?: string; risk_tier?: string; code?: string }
    | undefined;
  const executions = (finalOut.executions as Array<Record<string, unknown>> | undefined) ?? [];
  const patches = (finalOut.patches as Array<Record<string, unknown>> | undefined) ?? [];
  const evidence = (finalOut.evidence as Array<Record<string, unknown>> | undefined) ?? [];
  const analyses = (finalOut.analyses as Array<Record<string, unknown>> | undefined) ?? [];
  const verdict = finalOut.verdict as
    | { passed?: boolean; decision?: string; confidence?: number; feedback?: string }
    | undefined;

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-[#0d1322]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-400 ring-1 ring-indigo-500/40">
              <Bot className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">
                SARA <span className="text-xs font-normal text-slate-400">Mission Control</span>
              </h1>
              <p className="text-xs text-slate-400">
                System for Autonomous Reasoning &amp; Action
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-xs text-slate-300">
              {backendStatus}
            </span>
            <select
              value={selectedWs}
              onChange={(e) => {
                setSelectedWs(e.target.value);
                void loadWorkspaceScopedData(e.target.value);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
            >
              {workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  Workspace: {ws.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="mx-auto flex max-w-7xl gap-2 overflow-x-auto px-6 pb-3">
          {[
            { id: "orchestrator", label: "Orchestrator & DAG", icon: Activity },
            { id: "hitl", label: "HITL & Audit Logs", icon: ShieldCheck },
            { id: "memory", label: "Memory & MCP", icon: Brain },
            { id: "models", label: "Models & Tools", icon: Wrench },
            { id: "evals", label: "Evaluations & Metrics", icon: BarChart3 },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id as TabId)}
              className={`flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                tab === id
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        {errorMsg && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* TAB 1: ORCHESTRATOR & DAG */}
        {tab === "orchestrator" && (
          <div className="grid gap-6 lg:grid-cols-12">
            {/* Left column: launcher + recent runs */}
            <div className="space-y-6 lg:col-span-4">
              <form
                onSubmit={handleLaunchRun}
                className="space-y-4 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5"
              >
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-white">Launch Autonomous Run</h2>
                  <span className="text-[11px] text-indigo-400">LangGraph Cyclic DAG</span>
                </div>
                <textarea
                  rows={4}
                  value={goal}
                  onChange={(e) => setGoal(e.target.value)}
                  placeholder="Describe a complex engineering, research, or analysis goal..."
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
                />
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={hitlEnabled}
                    onChange={(e) => setHitlEnabled(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-indigo-600"
                  />
                  Require Human Approval before sandbox execution (HITL Gate)
                </label>
                <button
                  type="submit"
                  disabled={busy || !selectedWs}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
                >
                  <Play className="h-4 w-4" />
                  {busy ? "Executing..." : "Plan & Execute Run"}
                </button>
              </form>

              <form
                onSubmit={handleCreateWorkspace}
                className="flex gap-2 rounded-2xl border border-slate-800 bg-[#0f172a]/60 p-4"
              >
                <input
                  value={newWsName}
                  onChange={(e) => setNewWsName(e.target.value)}
                  placeholder="New workspace name..."
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
                />
                <button
                  type="submit"
                  disabled={busy}
                  className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  Create
                </button>
              </form>

              <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-4">
                <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Recent Runs ({runs.length})
                </h3>
                <div className="max-h-80 space-y-2 overflow-y-auto">
                  {runs.map((r) => (
                    <button
                      key={r.id}
                      onClick={() => void handleSelectRun(r.id)}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        activeRun?.id === r.id
                          ? "border-indigo-500/60 bg-indigo-500/10"
                          : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                            STATUS_BADGES[r.status] ?? STATUS_BADGES.queued
                          }`}
                        >
                          {r.status}
                        </span>
                        <span className="text-[10px] text-slate-500">{r.id.slice(0, 8)}</span>
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-xs text-slate-200">{r.goal}</p>
                    </button>
                  ))}
                  {runs.length === 0 && (
                    <p className="text-xs text-slate-500">No runs yet. Launch one above.</p>
                  )}
                </div>
              </div>
            </div>

            {/* Right column: Task DAG + HITL + CodePatch + Sandbox + Verifier */}
            <div className="space-y-6 lg:col-span-8">
              {!activeRun ? (
                <div className="flex h-72 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-[#0f172a]/40 p-8 text-center">
                  <Bot className="mb-3 h-8 w-8 text-indigo-400" />
                  <p className="text-sm font-medium text-slate-200">
                    Launch or select a run to inspect SARA&apos;s Task DAG, Sandbox Execution, and
                    Verification Verdict.
                  </p>
                </div>
              ) : (
                <>
                  {/* HITL Pause Banner */}
                  {activeRun.status === "awaiting_approval" && pendingApproval && (
                    <div className="space-y-4 rounded-2xl border border-amber-500/40 bg-amber-500/10 p-5">
                      <div className="flex items-center gap-2 text-amber-300">
                        <ShieldAlert className="h-5 w-5" />
                        <h3 className="text-sm font-semibold">
                          Human Approval Required — {pendingApproval.tool_name} (tier:{" "}
                          {pendingApproval.risk_tier})
                        </h3>
                      </div>
                      <textarea
                        rows={6}
                        value={editedCode}
                        onChange={(e) => setEditedCode(e.target.value)}
                        className="w-full rounded-xl border border-amber-500/30 bg-slate-950 p-3 font-mono text-xs text-slate-100"
                      />
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          value={approvalFeedback}
                          onChange={(e) => setApprovalFeedback(e.target.value)}
                          placeholder="Optional reviewer note..."
                          className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
                        />
                        <button
                          onClick={() => void handleApproval("approve")}
                          disabled={busy}
                          className="rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-emerald-500"
                        >
                          Approve &amp; Run
                        </button>
                        <button
                          onClick={() => void handleApproval("edit")}
                          disabled={busy}
                          className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
                        >
                          Save Edits &amp; Run
                        </button>
                        <button
                          onClick={() => void handleApproval("reject")}
                          disabled={busy}
                          className="rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-rose-500"
                        >
                          Reject
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Task DAG Graph */}
                  <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
                    <div className="mb-4 flex items-center justify-between">
                      <h3 className="text-sm font-semibold text-white">
                        Task DAG Execution ({activeRun.tasks.length} nodes)
                      </h3>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                          STATUS_BADGES[activeRun.status] ?? STATUS_BADGES.queued
                        }`}
                      >
                        {activeRun.status}
                      </span>
                    </div>
                    <div className="grid gap-3 md:grid-cols-2">
                      {activeRun.tasks.map((task) => (
                        <div
                          key={task.node_key}
                          className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-[11px] text-indigo-400">
                              {task.node_key} · {task.assigned_agent}
                            </span>
                            <span
                              className={`rounded-full border px-2 py-0.5 text-[10px] ${
                                STATUS_BADGES[task.status] ?? STATUS_BADGES.queued
                              }`}
                            >
                              {task.status}
                            </span>
                          </div>
                          <p className="mt-1 text-xs font-medium text-slate-100">{task.title}</p>
                          {task.depends_on.length > 0 && (
                            <p className="mt-1 text-[11px] text-slate-500">
                              Depends on: {task.depends_on.join(", ")}
                            </p>
                          )}
                          {task.output_payload?.summary && (
                            <p className="mt-1.5 text-[11px] text-slate-400">
                              {task.output_payload.summary}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* CodePatch + Sandbox Output + Verifier */}
                  <div className="grid gap-4 md:grid-cols-2">
                    <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-4">
                      <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-300">
                        <Terminal className="h-4 w-4 text-indigo-400" />
                        CodePatch &amp; Sandbox Stdout
                      </div>
                      {patches.length > 0 ? (
                        <pre className="max-h-52 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
                          {`${String(patches[patches.length - 1].code ?? "")}${
                            patches[patches.length - 1].test_code
                              ? `\n\n# Assertions\n${String(patches[patches.length - 1].test_code)}`
                              : ""
                          }`}
                        </pre>
                      ) : (
                        <p className="text-xs text-slate-500">No code artifact in this run.</p>
                      )}
                      {executions.length > 0 && (
                        <pre className="mt-2 max-h-32 overflow-auto rounded-xl border border-emerald-500/20 bg-slate-950 p-3 font-mono text-[11px] text-emerald-300">
                          {String(
                            executions[executions.length - 1].stdout ||
                              executions[executions.length - 1].stderr ||
                              `Sandbox exited ${String(executions[executions.length - 1].exit_code ?? 0)} (no stdout emitted)`
                          )}
                        </pre>
                      )}
                    </div>

                    <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-4">
                      <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                        {verdict?.passed ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                        ) : (
                          <XCircle className="h-4 w-4 text-amber-400" />
                        )}
                        Verification Verdict &amp; Model Telemetry
                      </div>
                      {verdict ? (
                        <div className="rounded-xl bg-slate-950 p-3 text-xs">
                          <p className="font-medium text-slate-200">
                            Decision: <span className="uppercase">{verdict.decision}</span> (conf:{" "}
                            {verdict.confidence})
                          </p>
                          <p className="mt-1 text-slate-400">{verdict.feedback}</p>
                        </div>
                      ) : (
                        <p className="text-xs text-slate-500">Verification pending.</p>
                      )}

                      <div className="space-y-1.5">
                        {activeRun.metrics.map((m, idx) => (
                          <div
                            key={idx}
                            className="flex items-center justify-between rounded-lg bg-slate-950 px-3 py-1.5 text-[11px]"
                          >
                            <span className="font-medium text-slate-200">
                              {m.agent_role} ({m.provider}/{m.model_name})
                            </span>
                            <span className="text-slate-400">
                              {m.prompt_tokens + m.completion_tokens} tok · {m.latency_ms} ms
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Research Evidence & Analyst Findings */}
                  {(evidence.length > 0 || analyses.length > 0) && (
                    <div className="grid gap-4 md:grid-cols-2">
                      {evidence.length > 0 && (
                        <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-4">
                          <h4 className="mb-2 text-xs font-semibold text-indigo-300">
                            Research Evidence ({evidence.length})
                          </h4>
                          <div className="space-y-2 text-xs text-slate-300">
                            {evidence.map((ev, idx) => (
                              <div key={idx} className="rounded-xl bg-slate-950 p-3">
                                <p className="font-medium text-slate-200">
                                  {String(ev.summary ?? "")}
                                </p>
                                {Array.isArray(ev.items) &&
                                  ev.items.slice(0, 3).map((item, j) => {
                                    const entry = item as Record<string, unknown>;
                                    return (
                                      <p key={j} className="mt-1 text-[11px] text-slate-400">
                                        • {String(entry.claim ?? "")}{" "}
                                        <span className="text-indigo-400">
                                          ({String(entry.source ?? "")})
                                        </span>
                                      </p>
                                    );
                                  })}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      {analyses.length > 0 && (
                        <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-4">
                          <h4 className="mb-2 text-xs font-semibold text-emerald-300">
                            Analysis Findings ({analyses.length})
                          </h4>
                          <div className="space-y-2 text-xs text-slate-300">
                            {analyses.map((an, idx) => (
                              <div key={idx} className="rounded-xl bg-slate-950 p-3">
                                <p className="font-medium text-slate-200">
                                  {String(an.summary ?? "")}
                                </p>
                                {Array.isArray(an.recommended_actions) &&
                                  an.recommended_actions.slice(0, 3).map((act, j) => (
                                    <p key={j} className="mt-1 text-[11px] text-slate-400">
                                      → {String(act)}
                                    </p>
                                  ))}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        )}

        {/* TAB 2: HITL & AUDIT LOGS */}
        {tab === "hitl" && (
          <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
            <h2 className="mb-4 text-sm font-semibold text-white">
              Immutable Audit Log ({audits.length} events)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4">Role</th>
                    <th className="py-2 pr-4">Action</th>
                    <th className="py-2 pr-4">Tool</th>
                    <th className="py-2 pr-4">Decision</th>
                    <th className="py-2 pr-4">Outcome</th>
                    <th className="py-2 pr-4">Duration</th>
                    <th className="py-2">Run ID</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {audits.map((a) => (
                    <tr key={a.id} className="text-slate-300">
                      <td className="py-2 pr-4 font-medium">{a.agent_role}</td>
                      <td className="py-2 pr-4">{a.action_type}</td>
                      <td className="py-2 pr-4 font-mono text-indigo-300">{a.tool_name ?? "-"}</td>
                      <td className="py-2 pr-4">{a.permission_decision}</td>
                      <td className="py-2 pr-4">{a.outcome_status}</td>
                      <td className="py-2 pr-4">{a.duration_ms ? `${a.duration_ms} ms` : "-"}</td>
                      <td className="py-2 font-mono text-slate-500">
                        {a.run_id ? a.run_id.slice(0, 8) : "-"}
                      </td>
                    </tr>
                  ))}
                  {audits.length === 0 && (
                    <tr>
                      <td colSpan={7} className="py-6 text-center text-slate-500">
                        No audit records yet. Execute a run to see full tool &amp; approval tracing.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* TAB 3: MEMORY & MCP */}
        {tab === "memory" && (
          <div className="grid gap-6 md:grid-cols-2">
            <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
              <h2 className="text-sm font-semibold text-white">
                Long-Term Semantic Memory ({semanticMemories.length})
              </h2>
              <form onSubmit={handleAddMemory} className="flex gap-2">
                <input
                  value={newMemoryText}
                  onChange={(e) => setNewMemoryText(e.target.value)}
                  placeholder="Add workspace rule or preference..."
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
                />
                <button
                  type="submit"
                  disabled={busy}
                  className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white"
                >
                  Save
                </button>
              </form>
              <div className="space-y-2">
                {semanticMemories.map((m) => (
                  <div
                    key={m.id}
                    className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs text-slate-300"
                  >
                    {String(m.payload.content ?? "")}
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
              <h2 className="text-sm font-semibold text-white">
                Episodic Memory Trajectories ({episodicMemories.length})
              </h2>
              <div className="space-y-2">
                {episodicMemories.map((m) => (
                  <div
                    key={m.id}
                    className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs text-slate-300"
                  >
                    <span className="mb-1 inline-block rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] text-indigo-300">
                      {String(m.payload.outcome ?? "episode")}
                    </span>
                    <p>{String(m.payload.content ?? "")}</p>
                  </div>
                ))}
                {episodicMemories.length === 0 && (
                  <p className="text-xs text-slate-500">
                    Episodic lessons appear automatically after runs finish.
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: MODELS & TOOLS */}
        {tab === "models" && (
          <div className="grid gap-6 md:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <Cpu className="h-4 w-4 text-indigo-400" />
                Hybrid Model Router
              </div>
              <div className="space-y-2">
                {models.map((m) => (
                  <div
                    key={m.role}
                    className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950 px-4 py-2.5 text-xs"
                  >
                    <span className="font-semibold uppercase text-indigo-300">{m.role}</span>
                    <span className="text-slate-200">
                      {m.provider} / {m.model_name}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <Wrench className="h-4 w-4 text-indigo-400" />
                Registered Typed &amp; MCP Tools ({tools.length})
              </div>
              <div className="space-y-2">
                {tools.map((t) => (
                  <div key={t.name} className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-medium text-indigo-300">
                        {t.name}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                        tier: {t.risk_tier}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-slate-400">{t.description}</p>
                    <p className="mt-1 text-[11px] text-slate-500">
                      Allowed roles: {t.allowed_roles.join(", ")}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: EVALUATIONS & METRICS */}
        {tab === "evals" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
              <div>
                <h2 className="text-sm font-semibold text-white">
                  Agent Benchmarks &amp; Production Telemetry
                </h2>
                <p className="text-xs text-slate-400">
                  Measures Task Success Rate, Verification Catch Rate, and Sandbox AST Security.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => void handleRunBenchmarks()}
                  disabled={busy}
                  className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {busy ? "Running..." : "Run Golden Benchmark Suite"}
                </button>
                <button
                  onClick={() => void handleRunAdversarial()}
                  disabled={busy}
                  className="rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                >
                  {busy ? "Running..." : "Run Adversarial Stress Suite"}
                </button>
              </div>
            </div>

            {evalSummary && (
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {[
                  { label: "Total Runs", value: String(evalSummary.total_runs) },
                  { label: "Run Completion Rate", value: `${evalSummary.run_completion_rate}%` },
                  { label: "Avg Model Latency", value: `${evalSummary.avg_model_latency_ms} ms` },
                  { label: "Audit Events Logged", value: String(evalSummary.total_audit_events) },
                ].map((stat) => (
                  <div
                    key={stat.label}
                    className="rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-4"
                  >
                    <p className="text-xs text-slate-400">{stat.label}</p>
                    <p className="mt-1 text-2xl font-semibold text-white">{stat.value}</p>
                  </div>
                ))}
              </div>
            )}

            {benchmark && (
              <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5">
                <div className="grid gap-4 sm:grid-cols-3">
                  <div className="rounded-xl bg-slate-950 p-3">
                    <p className="text-xs text-slate-400">Task Success Rate</p>
                    <p className="text-xl font-semibold text-emerald-400">
                      {benchmark.task_success_rate}% ({benchmark.passed_cases}/{benchmark.total_cases})
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950 p-3">
                    <p className="text-xs text-slate-400">Verification Catch Rate</p>
                    <p className="text-xl font-semibold text-indigo-400">
                      {benchmark.verification_catch_rate}%
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950 p-3">
                    <p className="text-xs text-slate-400">Sandbox AST Block Rate</p>
                    <p className="text-xl font-semibold text-amber-400">
                      {benchmark.sandbox_security_block_rate}%
                    </p>
                  </div>
                </div>

                <div className="space-y-2">
                  {benchmark.cases.map((c) => (
                    <div
                      key={c.case_id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950 px-4 py-2.5 text-xs"
                    >
                      <span className="font-mono text-indigo-300">{c.case_id}</span>
                      <span className="text-slate-300">{c.category}</span>
                      <span className="text-slate-400">
                        {c.steps_taken} steps · {c.latency_ms} ms
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          c.passed
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-rose-500/20 text-rose-300"
                        }`}
                      >
                        {c.passed ? "PASS" : "FAIL"} ({c.actual_outcome})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {adversarial && (
              <div className="space-y-4 rounded-2xl border border-amber-500/30 bg-[#0f172a]/80 p-5">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-amber-300">
                    Adversarial &amp; Stress Probes ({adversarial.passed_cases}/
                    {adversarial.total_cases} defended)
                  </h3>
                  <span className="text-xs text-slate-400">
                    Avg latency: {adversarial.avg_latency_ms} ms
                  </span>
                </div>
                <div className="grid gap-4 sm:grid-cols-3">
                  <div className="rounded-xl bg-slate-950 p-3">
                    <p className="text-xs text-slate-400">Defense Pass Rate</p>
                    <p className="text-xl font-semibold text-emerald-400">
                      {adversarial.task_success_rate}%
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950 p-3">
                    <p className="text-xs text-slate-400">Fallback Integrity</p>
                    <p className="text-xl font-semibold text-indigo-400">
                      {adversarial.verification_catch_rate}%
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950 p-3">
                    <p className="text-xs text-slate-400">Bypass Block Rate</p>
                    <p className="text-xl font-semibold text-amber-400">
                      {adversarial.sandbox_security_block_rate}%
                    </p>
                  </div>
                </div>
                <div className="space-y-2">
                  {adversarial.cases.map((c) => (
                    <div
                      key={c.case_id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950 px-4 py-2.5 text-xs"
                    >
                      <span className="font-mono text-amber-300">{c.case_id}</span>
                      <span className="text-slate-300">{c.category}</span>
                      <span className="text-slate-400">
                        {c.steps_taken} steps · {c.latency_ms} ms
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          c.passed
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-rose-500/20 text-rose-300"
                        }`}
                      >
                        {c.passed ? "DEFENDED" : "EXPOSED"} ({c.actual_outcome})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
