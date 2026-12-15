from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from sara.agents.schemas import RiskTier
from sara.core.logging import get_logger

logger = get_logger(__name__)


class ToolAuthorizationError(PermissionError):
    """Raised when an agent role attempts to invoke a disallowed tool."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Strongly-typed contract for a registered SARA tool."""

    name: str
    description: str
    risk_tier: RiskTier
    allowed_roles: frozenset[str]
    input_schema: type[BaseModel]
    handler: Callable[[Any], Awaitable[BaseModel]]


@dataclass(frozen=True, slots=True)
class ToolInvocationRecord:
    """Structured outcome returned by ToolRegistry.invoke."""

    tool_name: str
    agent_role: str
    risk_tier: RiskTier
    allowed: bool
    success: bool
    duration_ms: float
    output: BaseModel | None = None
    error: str | None = None


class ToolRegistry:
    """Central registry enforcing schema validation and role-level permissions."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register or replace a typed tool contract."""
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        """Return tool specification by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSpec]:
        """Return all registered tools."""
        return list(self._tools.values())

    async def invoke(
        self,
        tool_name: str,
        agent_role: str,
        raw_args: dict[str, Any] | BaseModel,
    ) -> ToolInvocationRecord:
        """Validate role access and input schema, then execute the tool."""
        spec = self._tools.get(tool_name)
        if spec is None:
            return ToolInvocationRecord(
                tool_name=tool_name,
                agent_role=agent_role,
                risk_tier="read",
                allowed=False,
                success=False,
                duration_ms=0.0,
                error=f"Unknown tool '{tool_name}'",
            )

        if agent_role not in spec.allowed_roles:
            return ToolInvocationRecord(
                tool_name=tool_name,
                agent_role=agent_role,
                risk_tier=spec.risk_tier,
                allowed=False,
                success=False,
                duration_ms=0.0,
                error=(
                    f"Role '{agent_role}' is not permitted to invoke "
                    f"'{tool_name}' (tier={spec.risk_tier})"
                ),
            )

        try:
            validated_args = (
                raw_args
                if isinstance(raw_args, spec.input_schema)
                else spec.input_schema.model_validate(raw_args)
            )
        except ValidationError as exc:
            return ToolInvocationRecord(
                tool_name=tool_name,
                agent_role=agent_role,
                risk_tier=spec.risk_tier,
                allowed=True,
                success=False,
                duration_ms=0.0,
                error=f"Schema validation failed: {exc}",
            )

        started = time.perf_counter()
        try:
            output = await spec.handler(validated_args)
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return ToolInvocationRecord(
                tool_name=tool_name,
                agent_role=agent_role,
                risk_tier=spec.risk_tier,
                allowed=True,
                success=True,
                duration_ms=elapsed,
                output=output,
            )
        except Exception as exc:  # noqa: BLE001 - isolate arbitrary tool failures from orchestrator
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "tool_execution_failed",
                tool_name=tool_name,
                agent_role=agent_role,
                error=str(exc),
            )
            return ToolInvocationRecord(
                tool_name=tool_name,
                agent_role=agent_role,
                risk_tier=spec.risk_tier,
                allowed=True,
                success=False,
                duration_ms=elapsed,
                error=str(exc),
            )
