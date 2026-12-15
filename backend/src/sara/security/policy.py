from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sara.db.models import AuditLog, ToolPermission


class PermissionDecision(BaseModel):
    """Evaluated authorization decision for a tool invocation."""

    allowed: bool
    requires_approval: bool
    reason: str
    risk_tier: str


class PermissionPolicyEngine:
    """Enforces workspace RBAC policies and records immutable audit logs."""

    async def evaluate(
        self,
        db: AsyncSession,
        workspace_id: str,
        agent_role: str,
        tool_name: str,
        risk_tier: str,
        default_allowed: bool,
        hitl_enabled: bool = False,
    ) -> PermissionDecision:
        """Evaluate DB overrides first, then fallback to default role & risk tier policy."""
        override = await db.scalar(
            select(ToolPermission).where(
                ToolPermission.workspace_id == workspace_id,
                ToolPermission.agent_role == agent_role,
                ToolPermission.tool_name == tool_name,
            )
        )
        if override is not None:
            if not override.allowed:
                return PermissionDecision(
                    allowed=False,
                    requires_approval=False,
                    reason=f"Denied by workspace RBAC override for {agent_role}:{tool_name}",
                    risk_tier=override.risk_tier,
                )
            return PermissionDecision(
                allowed=True,
                requires_approval=override.requires_human_approval,
                reason="Allowed by workspace RBAC policy",
                risk_tier=override.risk_tier,
            )

        if not default_allowed:
            return PermissionDecision(
                allowed=False,
                requires_approval=False,
                reason=f"Role '{agent_role}' lacks default scope for '{tool_name}'",
                risk_tier=risk_tier,
            )

        requires_approval = risk_tier in {"external_write", "destructive"} or (
            hitl_enabled and risk_tier == "compute"
        )
        return PermissionDecision(
            allowed=True,
            requires_approval=requires_approval,
            reason="Allowed by default role scope",
            risk_tier=risk_tier,
        )

    async def record_audit(
        self,
        db: AsyncSession,
        run_id: str | None,
        agent_role: str,
        action_type: str,
        tool_name: str | None,
        permission_decision: str,
        request_payload: dict[str, Any],
        outcome_status: str,
        duration_ms: float | None = None,
    ) -> AuditLog:
        """Append an immutable AuditLog record to the database."""
        entry = AuditLog(
            run_id=run_id,
            agent_role=agent_role,
            action_type=action_type,
            tool_name=tool_name,
            permission_decision=permission_decision,
            request_payload=request_payload,
            outcome_status=outcome_status,
            duration_ms=duration_ms,
        )
        db.add(entry)
        await db.flush()
        return entry
