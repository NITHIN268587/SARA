from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from sara.core.config import AgentRole, ProviderName


class ModelSpec(BaseModel):
    """Resolved model configuration for a given agent role."""

    role: AgentRole
    provider: ProviderName
    model_name: str
    temperature: float = 0.2


class LLMTelemetry(BaseModel):
    """Execution telemetry emitted for every model call."""

    role: AgentRole
    provider: ProviderName
    model_name: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fallback_triggered: bool = False
    error_recovered: str | None = None


class LLMCallResult[T: BaseModel](BaseModel):
    """Typed wrapper pairing model output with execution telemetry."""

    output: Any
    telemetry: LLMTelemetry
    metadata: dict[str, Any] = Field(default_factory=dict)
