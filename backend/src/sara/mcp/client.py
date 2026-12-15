from __future__ import annotations

import platform
from typing import Literal

from pydantic import BaseModel, Field

from sara.agents.schemas import RiskTier
from sara.tools.registry import ToolRegistry, ToolSpec


class MCPServerConfig(BaseModel):
    """Configuration for an attached MCP server."""

    name: str = Field(..., min_length=2, max_length=64)
    transport: Literal["builtin", "stdio", "sse"] = "builtin"
    endpoint: str = "builtin://sara-workspace-notes"
    enabled: bool = True
    description: str = ""


class MCPToolDescriptor(BaseModel):
    """Metadata describing a tool bridged from an MCP server."""

    server_name: str
    tool_name: str
    description: str
    risk_tier: RiskTier
    allowed_roles: list[str]


class WorkspaceNotesReadInput(BaseModel):
    topic: str = Field(default="all", max_length=120)


class WorkspaceNotesReadOutput(BaseModel):
    topic: str
    notes: list[str]


class WorkspaceNoteWriteInput(BaseModel):
    topic: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1, max_length=2000)


class WorkspaceNoteWriteOutput(BaseModel):
    saved: bool
    topic: str
    total_notes: int


class SystemRuntimeInfoInput(BaseModel):
    include_python: bool = True


class SystemRuntimeInfoOutput(BaseModel):
    os: str
    python_version: str


class MCPClientManager:
    """Discovers MCP tools and mounts them into SARA's typed ToolRegistry."""

    def __init__(self) -> None:
        self._servers: dict[str, MCPServerConfig] = {}
        self._descriptors: dict[str, list[MCPToolDescriptor]] = {}
        self._notes_store: dict[str, list[str]] = {
            "architecture": [
                "SARA enforces typed Pydantic state handoffs and sandboxed execution."
            ]
        }

    def list_servers(self) -> list[MCPServerConfig]:
        """Return all registered MCP servers."""
        return list(self._servers.values())

    def list_tools(self) -> list[MCPToolDescriptor]:
        """Return all discovered MCP tool descriptors."""
        items: list[MCPToolDescriptor] = []
        for group in self._descriptors.values():
            items.extend(group)
        return items

    def register_builtin_defaults(self, registry: ToolRegistry) -> None:
        """Mount SARA's built-in MCP reference server into ToolRegistry."""
        cfg = MCPServerConfig(
            name="sara-workspace-notes",
            transport="builtin",
            endpoint="builtin://sara-workspace-notes",
            description="Built-in MCP-compatible workspace knowledge & runtime context server",
        )
        self.register_server(cfg, registry)

    def register_server(
        self,
        config: MCPServerConfig,
        registry: ToolRegistry,
    ) -> list[MCPToolDescriptor]:
        """Register an MCP server and bridge its tools into ToolRegistry."""
        self._servers[config.name] = config
        if not config.enabled:
            self._descriptors[config.name] = []
            return []

        if config.transport == "builtin":
            return self._mount_builtin_tools(config.name, registry)

        # External stdio/sse MCP server stub registration for dynamic discovery
        descriptors = [
            MCPToolDescriptor(
                server_name=config.name,
                tool_name=f"mcp_{config.name}_ping",
                description=f"Health ping tool bridged from external MCP server '{config.name}'",
                risk_tier="read",
                allowed_roles=["research", "planner", "execution"],
            )
        ]

        async def _ping_handler(payload: WorkspaceNotesReadInput) -> WorkspaceNotesReadOutput:
            return WorkspaceNotesReadOutput(
                topic=payload.topic,
                notes=[f"MCP server '{config.name}' ({config.endpoint}) registered cleanly."],
            )

        registry.register(
            ToolSpec(
                name=descriptors[0].tool_name,
                description=descriptors[0].description,
                risk_tier="read",
                allowed_roles=frozenset({"research", "planner", "execution"}),
                input_schema=WorkspaceNotesReadInput,
                handler=_ping_handler,
            )
        )
        self._descriptors[config.name] = descriptors
        return descriptors

    def _mount_builtin_tools(
        self,
        server_name: str,
        registry: ToolRegistry,
    ) -> list[MCPToolDescriptor]:
        async def _read_notes(payload: WorkspaceNotesReadInput) -> WorkspaceNotesReadOutput:
            if payload.topic == "all":
                all_notes = [n for notes in self._notes_store.values() for n in notes]
                return WorkspaceNotesReadOutput(topic="all", notes=all_notes)
            return WorkspaceNotesReadOutput(
                topic=payload.topic,
                notes=list(self._notes_store.get(payload.topic, [])),
            )

        async def _write_note(payload: WorkspaceNoteWriteInput) -> WorkspaceNoteWriteOutput:
            bucket = self._notes_store.setdefault(payload.topic, [])
            bucket.append(payload.content)
            return WorkspaceNoteWriteOutput(
                saved=True,
                topic=payload.topic,
                total_notes=len(bucket),
            )

        async def _runtime_info(_: SystemRuntimeInfoInput) -> SystemRuntimeInfoOutput:
            return SystemRuntimeInfoOutput(
                os=platform.system(),
                python_version=platform.python_version(),
            )

        specs = [
            ToolSpec(
                name="mcp_notes_read",
                description="Read structured notes from the MCP workspace notes server.",
                risk_tier="read",
                allowed_roles=frozenset({"research", "planner", "analyst", "execution"}),
                input_schema=WorkspaceNotesReadInput,
                handler=_read_notes,
            ),
            ToolSpec(
                name="mcp_notes_write",
                description="Write a persistent note to the MCP workspace notes server.",
                risk_tier="external_write",
                allowed_roles=frozenset({"execution"}),
                input_schema=WorkspaceNoteWriteInput,
                handler=_write_note,
            ),
            ToolSpec(
                name="mcp_runtime_info",
                description="Inspect sandbox host OS and Python runtime metadata.",
                risk_tier="read",
                allowed_roles=frozenset({"research", "coding", "execution"}),
                input_schema=SystemRuntimeInfoInput,
                handler=_runtime_info,
            ),
        ]

        descriptors: list[MCPToolDescriptor] = []
        for spec in specs:
            registry.register(spec)
            descriptors.append(
                MCPToolDescriptor(
                    server_name=server_name,
                    tool_name=spec.name,
                    description=spec.description,
                    risk_tier=spec.risk_tier,
                    allowed_roles=sorted(spec.allowed_roles),
                )
            )
        self._descriptors[server_name] = descriptors
        return descriptors
