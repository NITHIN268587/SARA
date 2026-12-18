from __future__ import annotations

from sara.tools.defaults import build_default_tool_registry
from sara.tools.python_sandbox import PythonSandboxInput, run_python_sandbox
from sara.tools.web_research import WebSearchInput, run_web_search


async def test_tool_registry_enforces_role_permissions_and_schemas() -> None:
    registry = build_default_tool_registry()

    denied = await registry.invoke(
        "python_sandbox",
        agent_role="research",
        raw_args={"code": "print('nope')"},
    )
    assert denied.allowed is False
    assert denied.success is False
    assert "not permitted" in (denied.error or "")

    invalid_schema = await registry.invoke(
        "python_sandbox",
        agent_role="execution",
        raw_args={"code": ""},
    )
    assert invalid_schema.allowed is True
    assert invalid_schema.success is False
    assert "Schema validation failed" in (invalid_schema.error or "")


async def test_python_sandbox_executes_safe_code_and_blocks_unsafe() -> None:
    ok_res = await run_python_sandbox(
        PythonSandboxInput(code="print(sum([2, 4, 6]))", timeout_seconds=5.0)
    )
    assert ok_res.success is True
    assert ok_res.stdout.strip() == "12"
    assert ok_res.exit_code == 0

    blocked_res = await run_python_sandbox(
        PythonSandboxInput(code="import subprocess\nprint('x')", timeout_seconds=5.0)
    )
    assert blocked_res.success is False
    assert blocked_res.blocked_reason == "Blocked import: 'subprocess'"

    for bypass_code in (
        'import importlib\nm = importlib.import_module("subprocess")',
        'fn = getattr(__builtins__, "ev" + "al")\nfn("2+2")',
        "import os\nprint(os.getcwd())",
        "open('secret.txt', 'r')",
    ):
        adv_res = await run_python_sandbox(PythonSandboxInput(code=bypass_code, timeout_seconds=2.0))
        assert adv_res.success is False
        assert adv_res.blocked_reason is not None


async def test_python_sandbox_enforces_timeout() -> None:
    timeout_res = await run_python_sandbox(
        PythonSandboxInput(code="import time\ntime.sleep(2.0)", timeout_seconds=0.5)
    )
    assert timeout_res.success is False
    assert timeout_res.timed_out is True
    assert "timed out" in timeout_res.stderr.lower()


async def test_web_search_offline_fallback() -> None:
    res = await run_web_search(WebSearchInput(query="LangGraph cyclic state", allow_network=False))
    assert res.source_mode == "offline-fallback"
    assert len(res.results) == 1
