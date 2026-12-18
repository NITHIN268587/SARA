from __future__ import annotations

import ast
import asyncio
import sys
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, Field

BLOCKED_MODULES = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "multiprocessing",
        "shutil",
        "importlib",
        "os",
        "sys",
        "pathlib",
        "builtins",
        "io",
        "http",
        "urllib",
    }
)
BLOCKED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "__import__",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
    }
)
BLOCKED_NAMES = frozenset({"__builtins__", "__loader__", "__spec__"})
BLOCKED_ATTRS = frozenset(
    {
        "system",
        "popen",
        "rmtree",
        "remove",
        "unlink",
        "import_module",
        "__subclasses__",
        "__globals__",
        "__builtins__",
    }
)
MAX_OUTPUT_CHARS = 8000


class PythonSandboxInput(BaseModel):
    """Input schema for sandboxed Python execution."""

    code: str = Field(..., min_length=1, max_length=20000)
    timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)


class PythonSandboxOutput(BaseModel):
    """Structured output returned by the isolated Python sandbox."""

    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    duration_ms: float = 0.0
    timed_out: bool = False
    blocked_reason: str | None = None


def inspect_code_safety(code: str) -> str | None:
    """Perform static AST inspection to block unsafe imports, indirection, and host calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in BLOCKED_MODULES:
                    return f"Blocked import: '{root_pkg}'"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            if root_pkg in BLOCKED_MODULES:
                return f"Blocked import: '{root_pkg}'"
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"Blocked identifier: '{node.id}'"
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
            return f"Blocked attribute access: '{node.attr}'"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in BLOCKED_CALLS
        ):
            return f"Blocked builtin call: '{node.func.id}'"
    return None


async def run_python_sandbox(payload: PythonSandboxInput) -> PythonSandboxOutput:
    """Execute Python code in an isolated temp directory with timeout and env stripping."""
    blocked = inspect_code_safety(payload.code)
    if blocked is not None:
        return PythonSandboxOutput(
            success=False,
            stderr=blocked,
            exit_code=1,
            blocked_reason=blocked,
        )

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="sara_sandbox_") as tmp_dir:
        script_path = Path(tmp_dir) / "main.py"
        script_path.write_text(payload.code, encoding="utf-8")

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(script_path),
            cwd=tmp_dir,
            env={"PYTHONIOENCODING": "utf-8"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        timed_out = False
        try:
            raw_out, raw_err = await asyncio.wait_for(
                proc.communicate(),
                timeout=payload.timeout_seconds,
            )
        except TimeoutError:
            timed_out = True
            proc.kill()
            raw_out, raw_err = await proc.communicate()

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        stdout = raw_out.decode("utf-8", errors="replace")[:MAX_OUTPUT_CHARS]
        stderr = raw_err.decode("utf-8", errors="replace")[:MAX_OUTPUT_CHARS]
        exit_code = -1 if timed_out else (proc.returncode or 0)

        return PythonSandboxOutput(
            success=(not timed_out and exit_code == 0),
            stdout=stdout,
            stderr=stderr if not timed_out else f"Execution timed out after {payload.timeout_seconds}s",
            exit_code=exit_code,
            duration_ms=elapsed,
            timed_out=timed_out,
        )
