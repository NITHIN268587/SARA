from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sara import __version__
from sara.api.schemas import (
    ApprovalRequest,
    AuditLogResponse,
    ExecuteRunRequest,
    HealthResponse,
    MemoryCreateRequest,
    MemoryItemResponse,
    PermissionResponse,
    PermissionUpsertRequest,
    ReadinessResponse,
    RunCreate,
    RunDetailResponse,
    RunMetricResponse,
    RunResponse,
    TaskNodeResponse,
    ToolSummaryResponse,
    WorkspaceCreate,
    WorkspaceResponse,
)
from sara.core.config import Settings, get_settings
from sara.core.logging import configure_logging, get_logger
from sara.db.models import AgentRun, AuditLog, RunMetric, TaskNodeRecord, ToolPermission, Workspace
from sara.db.session import DatabaseManager
from sara.evals.benchmarks import BenchmarkRunner, BenchmarkSuiteReport
from sara.infra.event_bus import EventBus
from sara.infra.vector_store import (
    EPISODIC_COLLECTION,
    SEMANTIC_COLLECTION,
    VectorMemoryStore,
)
from sara.llm.router import HybridModelRouter
from sara.llm.schemas import ModelSpec
from sara.mcp.client import MCPClientManager, MCPServerConfig, MCPToolDescriptor
from sara.memory.manager import MemoryManager
from sara.orchestrator.graph import SaraOrchestrator
from sara.security.policy import PermissionPolicyEngine
from sara.tools.defaults import build_default_tool_registry

logger = get_logger(__name__)


class AppContainer:
    """Holds initialized SARA infrastructure, tools, MCP, memory, and orchestration services."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = DatabaseManager(settings)
        self.bus = EventBus(settings)
        self.vectors = VectorMemoryStore(settings)
        self.router = HybridModelRouter(settings)
        self.tools = build_default_tool_registry()
        self.mcp = MCPClientManager()
        self.mcp.register_builtin_defaults(self.tools)
        self.memory = MemoryManager(self.vectors, self.router)
        self.policy = PermissionPolicyEngine()
        self.orchestrator = SaraOrchestrator(
            router=self.router,
            tools=self.tools,
            bus=self.bus,
            memory=self.memory,
            policy=self.policy,
        )
        self.benchmarks = BenchmarkRunner(self.orchestrator)
        self.latest_benchmark: BenchmarkSuiteReport | None = None
        self.latest_adversarial: BenchmarkSuiteReport | None = None


def get_container(request: Request) -> AppContainer:
    """Retrieve initialized AppContainer from FastAPI app state."""
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


async def get_db_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    """Yield an async database session bound to the request."""
    async for session in container.db.session():
        yield session


DbSessionDep = Annotated[AsyncSession, Depends(get_db_session)]


async def _build_run_detail(run: AgentRun, db: AsyncSession) -> RunDetailResponse:
    """Load persisted tasks and telemetry metrics for an AgentRun."""
    task_rows = await db.scalars(select(TaskNodeRecord).where(TaskNodeRecord.run_id == run.id))
    metric_rows = await db.scalars(select(RunMetric).where(RunMetric.run_id == run.id))
    return RunDetailResponse(
        id=run.id,
        workspace_id=run.workspace_id,
        thread_id=run.thread_id,
        goal=run.goal,
        status=run.status,
        current_agent=run.current_agent,
        created_at=run.created_at,
        completed_at=run.completed_at,
        final_output=run.final_output,
        tasks=[
            TaskNodeResponse(
                node_key=t.node_key,
                title=t.title,
                assigned_agent=t.assigned_agent,
                depends_on=list(t.depends_on or []),
                status=t.status,
                retry_count=t.retry_count,
                output_payload=t.output_payload,
            )
            for t in task_rows
        ],
        metrics=[
            RunMetricResponse(
                agent_role=m.agent_role,
                provider=m.provider,
                model_name=m.model_name,
                prompt_tokens=m.prompt_tokens,
                completion_tokens=m.completion_tokens,
                latency_ms=m.latency_ms,
                fallback_triggered=m.fallback_triggered,
            )
            for m in metric_rows
        ],
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the SARA FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(log_level=cfg.sara_log_level, json_logs=(cfg.sara_env == "production"))

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        container = AppContainer(cfg)
        await container.db.create_tables()
        await container.bus.connect()
        container.vectors.ensure_collections()
        application.state.container = container
        logger.info(
            "sara_started",
            env=cfg.sara_env,
            db_sqlite_fallback=cfg.sara_use_sqlite_fallback,
            bus_mode=container.bus.mode,
            qdrant_mode=cfg.sara_qdrant_mode,
        )
        try:
            yield
        finally:
            await container.bus.close()
            container.vectors.close()
            await container.db.close()
            logger.info("sara_stopped")

    application = FastAPI(
        title="SARA — System for Autonomous Reasoning & Action",
        version=__version__,
        description=(
            "System for Autonomous Reasoning & Action: stateful multi-agent orchestration, "
            "typed tool execution, memory, MCP, HITL, and evals."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.sara_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, environment=cfg.sara_env)

    @application.get("/health/ready", response_model=ReadinessResponse, tags=["system"])
    async def readiness(container: ContainerDep) -> ReadinessResponse:
        db_ok = await container.db.health_check()
        bus_status = await container.bus.health_check()
        vector_status = container.vectors.health_check()
        overall = (
            "ready"
            if db_ok and bus_status.get("status") == "ok" and vector_status.get("status") == "ok"
            else "degraded"
        )
        return ReadinessResponse(
            status=overall,
            database=db_ok,
            event_bus=bus_status,
            vector_store=vector_status,
        )

    @application.get("/api/v1/models", response_model=list[ModelSpec], tags=["models"])
    async def list_model_routes(container: ContainerDep) -> list[ModelSpec]:
        return container.router.list_routes()

    @application.get("/api/v1/tools", response_model=list[ToolSummaryResponse], tags=["tools"])
    async def list_tools(container: ContainerDep) -> list[ToolSummaryResponse]:
        return [
            ToolSummaryResponse(
                name=spec.name,
                description=spec.description,
                risk_tier=spec.risk_tier,
                allowed_roles=sorted(spec.allowed_roles),
            )
            for spec in container.tools.list_tools()
        ]

    # --- Workspaces ---
    @application.post(
        "/api/v1/workspaces",
        response_model=WorkspaceResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["workspaces"],
    )
    async def create_workspace(payload: WorkspaceCreate, db: DbSessionDep) -> WorkspaceResponse:
        existing = await db.scalar(select(Workspace).where(Workspace.name == payload.name))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Workspace '{payload.name}' already exists",
            )
        ws = Workspace(name=payload.name, description=payload.description)
        db.add(ws)
        await db.commit()
        await db.refresh(ws)
        return WorkspaceResponse(
            id=ws.id, name=ws.name, description=ws.description, created_at=ws.created_at
        )

    @application.get("/api/v1/workspaces", response_model=list[WorkspaceResponse], tags=["workspaces"])
    async def list_workspaces(db: DbSessionDep) -> list[WorkspaceResponse]:
        result = await db.scalars(select(Workspace).order_by(Workspace.created_at.desc()))
        return [
            WorkspaceResponse(
                id=w.id, name=w.name, description=w.description, created_at=w.created_at
            )
            for w in result
        ]

    # --- Runs & HITL Execution ---
    @application.post(
        "/api/v1/runs",
        response_model=RunResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["runs"],
    )
    async def create_run(
        payload: RunCreate,
        container: ContainerDep,
        db: DbSessionDep,
    ) -> RunResponse:
        ws = await db.get(Workspace, payload.workspace_id)
        if ws is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found")
        run = AgentRun(
            workspace_id=payload.workspace_id,
            goal=payload.goal,
            status="queued",
            current_agent="planner",
        )
        db.add(run)
        await db.commit()
        await db.refresh(run)

        await container.bus.publish(
            f"run:{run.id}",
            {"event": "run.created", "run_id": run.id, "goal": run.goal, "status": run.status},
        )
        return RunResponse(
            id=run.id,
            workspace_id=run.workspace_id,
            thread_id=run.thread_id,
            goal=run.goal,
            status=run.status,
            current_agent=run.current_agent,
            created_at=run.created_at,
        )

    @application.get("/api/v1/runs", response_model=list[RunResponse], tags=["runs"])
    async def list_runs(
        db: DbSessionDep,
        workspace_id: str | None = None,
    ) -> list[RunResponse]:
        stmt = select(AgentRun).order_by(AgentRun.created_at.desc())
        if workspace_id:
            stmt = stmt.where(AgentRun.workspace_id == workspace_id)
        rows = await db.scalars(stmt)
        return [
            RunResponse(
                id=r.id,
                workspace_id=r.workspace_id,
                thread_id=r.thread_id,
                goal=r.goal,
                status=r.status,
                current_agent=r.current_agent,
                created_at=r.created_at,
            )
            for r in rows
        ]

    @application.post(
        "/api/v1/runs/{run_id}/execute",
        response_model=RunDetailResponse,
        tags=["runs"],
    )
    async def execute_run(
        run_id: str,
        container: ContainerDep,
        db: DbSessionDep,
        options: ExecuteRunRequest | None = None,
    ) -> RunDetailResponse:
        existing = await db.get(AgentRun, run_id)
        if existing is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
        opts = options or ExecuteRunRequest()
        run = await container.orchestrator.execute_and_persist(
            run_id=run_id,
            db=db,
            max_steps=opts.max_steps,
            hitl_enabled=opts.hitl_enabled,
        )
        return await _build_run_detail(run, db)

    @application.post(
        "/api/v1/runs/{run_id}/approve",
        response_model=RunDetailResponse,
        tags=["runs"],
    )
    async def approve_run(
        run_id: str,
        payload: ApprovalRequest,
        container: ContainerDep,
        db: DbSessionDep,
    ) -> RunDetailResponse:
        try:
            run = await container.orchestrator.resume_from_approval(
                run_id=run_id,
                decision=payload.decision,
                db=db,
                edited_code=payload.edited_code,
                feedback=payload.feedback,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return await _build_run_detail(run, db)

    @application.get("/api/v1/runs/{run_id}", response_model=RunResponse, tags=["runs"])
    async def get_run(run_id: str, db: DbSessionDep) -> RunResponse:
        run = await db.get(AgentRun, run_id)
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
        return RunResponse(
            id=run.id,
            workspace_id=run.workspace_id,
            thread_id=run.thread_id,
            goal=run.goal,
            status=run.status,
            current_agent=run.current_agent,
            created_at=run.created_at,
        )

    @application.get("/api/v1/runs/{run_id}/detail", response_model=RunDetailResponse, tags=["runs"])
    async def get_run_detail(run_id: str, db: DbSessionDep) -> RunDetailResponse:
        run = await db.get(AgentRun, run_id)
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
        return await _build_run_detail(run, db)

    @application.get("/api/v1/runs/{run_id}/stream", tags=["runs"])
    async def stream_run_events(run_id: str, container: ContainerDep) -> StreamingResponse:
        async def _event_stream() -> AsyncIterator[str]:
            async for event in container.bus.subscribe(f"run:{run_id}"):
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("event_type") in {"run.finished", "run.awaiting_approval"}:
                    break

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    # --- Memory ---
    @application.post(
        "/api/v1/memories",
        response_model=MemoryItemResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["memory"],
    )
    async def add_semantic_memory(
        payload: MemoryCreateRequest,
        container: ContainerDep,
    ) -> MemoryItemResponse:
        mem_id = container.memory.remember_semantic(
            workspace_id=payload.workspace_id,
            content=payload.content,
            kind=payload.kind,
        )
        return MemoryItemResponse(
            id=mem_id,
            collection=SEMANTIC_COLLECTION,
            payload={
                "workspace_id": payload.workspace_id,
                "content": payload.content,
                "kind": payload.kind,
            },
        )

    @application.get("/api/v1/memories", response_model=list[MemoryItemResponse], tags=["memory"])
    async def list_memories(
        container: ContainerDep,
        workspace_id: str | None = None,
        tier: Annotated[str, Query(pattern="^(semantic|episodic)$")] = "semantic",
    ) -> list[MemoryItemResponse]:
        collection = SEMANTIC_COLLECTION if tier == "semantic" else EPISODIC_COLLECTION
        items = container.memory.list_memories(collection, workspace_id=workspace_id)
        return [MemoryItemResponse(**item) for item in items]

    # --- MCP ---
    @application.get("/api/v1/mcp/servers", response_model=list[MCPServerConfig], tags=["mcp"])
    async def list_mcp_servers(container: ContainerDep) -> list[MCPServerConfig]:
        return container.mcp.list_servers()

    @application.get("/api/v1/mcp/tools", response_model=list[MCPToolDescriptor], tags=["mcp"])
    async def list_mcp_tools(container: ContainerDep) -> list[MCPToolDescriptor]:
        return container.mcp.list_tools()

    @application.post(
        "/api/v1/mcp/servers",
        response_model=list[MCPToolDescriptor],
        status_code=status.HTTP_201_CREATED,
        tags=["mcp"],
    )
    async def register_mcp_server(
        payload: MCPServerConfig,
        container: ContainerDep,
    ) -> list[MCPToolDescriptor]:
        return container.mcp.register_server(payload, container.tools)

    # --- Security RBAC & Audit Logs ---
    @application.post(
        "/api/v1/permissions",
        response_model=PermissionResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["security"],
    )
    async def upsert_permission(
        payload: PermissionUpsertRequest,
        db: DbSessionDep,
    ) -> PermissionResponse:
        existing = await db.scalar(
            select(ToolPermission).where(
                ToolPermission.workspace_id == payload.workspace_id,
                ToolPermission.agent_role == payload.agent_role,
                ToolPermission.tool_name == payload.tool_name,
            )
        )
        if existing is None:
            perm = ToolPermission(
                workspace_id=payload.workspace_id,
                agent_role=payload.agent_role,
                tool_name=payload.tool_name,
                risk_tier=payload.risk_tier,
                allowed=payload.allowed,
                requires_human_approval=payload.requires_human_approval,
            )
            db.add(perm)
        else:
            existing.risk_tier = payload.risk_tier
            existing.allowed = payload.allowed
            existing.requires_human_approval = payload.requires_human_approval
            perm = existing

        await db.commit()
        await db.refresh(perm)
        return PermissionResponse(
            id=perm.id,
            workspace_id=perm.workspace_id,
            agent_role=perm.agent_role,
            tool_name=perm.tool_name,
            risk_tier=perm.risk_tier,
            allowed=perm.allowed,
            requires_human_approval=perm.requires_human_approval,
        )

    @application.get(
        "/api/v1/permissions",
        response_model=list[PermissionResponse],
        tags=["security"],
    )
    async def list_permissions(
        db: DbSessionDep,
        workspace_id: str | None = None,
    ) -> list[PermissionResponse]:
        stmt = select(ToolPermission)
        if workspace_id:
            stmt = stmt.where(ToolPermission.workspace_id == workspace_id)
        rows = await db.scalars(stmt)
        return [
            PermissionResponse(
                id=p.id,
                workspace_id=p.workspace_id,
                agent_role=p.agent_role,
                tool_name=p.tool_name,
                risk_tier=p.risk_tier,
                allowed=p.allowed,
                requires_human_approval=p.requires_human_approval,
            )
            for p in rows
        ]

    @application.get("/api/v1/audit-logs", response_model=list[AuditLogResponse], tags=["security"])
    async def list_audit_logs(
        db: DbSessionDep,
        run_id: str | None = None,
    ) -> list[AuditLogResponse]:
        stmt = select(AuditLog).order_by(AuditLog.created_at.desc())
        if run_id:
            stmt = stmt.where(AuditLog.run_id == run_id)
        rows = await db.scalars(stmt)
        return [
            AuditLogResponse(
                id=a.id,
                run_id=a.run_id,
                agent_role=a.agent_role,
                action_type=a.action_type,
                tool_name=a.tool_name,
                permission_decision=a.permission_decision,
                request_payload=a.request_payload,
                outcome_status=a.outcome_status,
                duration_ms=a.duration_ms,
                created_at=a.created_at,
            )
            for a in rows
        ]

    # --- Evaluations & Telemetry Summary ---
    @application.post(
        "/api/v1/evals/run",
        response_model=BenchmarkSuiteReport,
        tags=["evals"],
    )
    async def run_benchmarks(container: ContainerDep) -> BenchmarkSuiteReport:
        report = await container.benchmarks.run_suite()
        container.latest_benchmark = report
        return report

    @application.post(
        "/api/v1/evals/adversarial",
        response_model=BenchmarkSuiteReport,
        tags=["evals"],
    )
    async def run_adversarial_benchmarks(container: ContainerDep) -> BenchmarkSuiteReport:
        report = await container.benchmarks.run_adversarial_suite()
        container.latest_adversarial = report
        return report

    @application.get("/api/v1/evals/summary", tags=["evals"])
    async def get_eval_summary(
        container: ContainerDep,
        db: DbSessionDep,
    ) -> dict[str, object]:
        runs = list(await db.scalars(select(AgentRun)))
        metrics = list(await db.scalars(select(RunMetric)))
        audits = list(await db.scalars(select(AuditLog)))
        completed = sum(1 for r in runs if r.status == "completed")
        fallbacks = sum(1 for m in metrics if m.fallback_triggered)
        avg_latency = (
            round(sum(m.latency_ms for m in metrics) / len(metrics), 2) if metrics else 0.0
        )
        return {
            "total_runs": len(runs),
            "completed_runs": completed,
            "run_completion_rate": round((completed / len(runs)) * 100.0, 1) if runs else 0.0,
            "total_model_calls": len(metrics),
            "fallback_triggers": fallbacks,
            "avg_model_latency_ms": avg_latency,
            "total_audit_events": len(audits),
            "latest_benchmark": (
                container.latest_benchmark.model_dump()
                if container.latest_benchmark is not None
                else None
            ),
            "latest_adversarial": (
                container.latest_adversarial.model_dump()
                if container.latest_adversarial is not None
                else None
            ),
        }

    return application


app = create_app()
