from __future__ import annotations

from sara.tools.python_sandbox import PythonSandboxInput, run_python_sandbox
from sara.tools.registry import ToolRegistry, ToolSpec
from sara.tools.web_research import WebSearchInput, run_web_search


def build_default_tool_registry() -> ToolRegistry:
    """Create a ToolRegistry populated with SARA's built-in typed tools."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="web_search",
            description="Search structured references and external documentation.",
            risk_tier="read",
            allowed_roles=frozenset({"research", "planner"}),
            input_schema=WebSearchInput,
            handler=run_web_search,
        )
    )
    registry.register(
        ToolSpec(
            name="python_sandbox",
            description="Execute Python code inside an isolated temporary sandbox.",
            risk_tier="compute",
            allowed_roles=frozenset({"execution", "analyst"}),
            input_schema=PythonSandboxInput,
            handler=run_python_sandbox,
        )
    )
    return registry
