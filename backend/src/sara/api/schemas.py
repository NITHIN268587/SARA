from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str = "sara-api"
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: str
    database: bool
    event_bus: dict[str, Any]
    vector_store: dict[str, Any]


class WorkspaceCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str | None = None


class WorkspaceResponse(BaseModel):
    id: str
    name: str
    description: str | None
    created_at: datetime


class RunCreate(BaseModel):
    workspace_id: str
    goal: str = Field(..., min_length=3)


class RunResponse(BaseModel):
    id: str
    workspace_id: str
    thread_id: str
    goal: str
    status: str
    current_agent: str | None
    created_at: datetime


class TaskNodeResponse(BaseModel):
    node_key: str
    title: str
    assigned_agent: str
    depends_on: list[str]
    status: str
    retry_count: int
    output_payload: dict[str, Any] | None


class RunMetricResponse(BaseModel):
    agent_role: str
    provider: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    fallback_triggered: bool


class RunDetailResponse(RunResponse):
    completed_at: datetime | None = None
    final_output: dict[str, Any] | None = None
    tasks: list[TaskNodeResponse] = Field(default_factory=list)
    metrics: list[RunMetricResponse] = Field(default_factory=list)


class ToolSummaryResponse(BaseModel):
    name: str
    description: str
    risk_tier: str
    allowed_roles: list[str]
