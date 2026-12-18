from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from sara.core.config import Settings
from sara.llm.mock_model import SaraMockChatModel
from sara.llm.router import HybridModelRouter


class SamplePlanStep(BaseModel):
    step_id: str
    agent: Literal["research", "coding", "verifier"]
    objective: str


async def test_router_text_invocation_and_routes() -> None:
    settings = Settings(sara_env="test")
    router = HybridModelRouter(settings=settings)

    routes = router.list_routes()
    assert {r.role for r in routes} == {"planner", "worker", "verifier", "memory", "fallback"}

    result = await router.ainvoke_text("planner", "Create a project plan")
    assert "mock-planner-v1" in result.output
    assert result.telemetry.fallback_triggered is False
    assert result.telemetry.prompt_tokens >= 1


async def test_router_structured_output() -> None:
    settings = Settings(sara_env="test")
    router = HybridModelRouter(settings=settings)

    result = await router.ainvoke_structured(
        "planner",
        SamplePlanStep,
        "Plan the first step",
    )
    assert isinstance(result.output, SamplePlanStep)
    assert result.output.agent == "research"
    assert result.telemetry.fallback_triggered is False
    assert result.telemetry.prompt_tokens >= 1
    assert result.telemetry.completion_tokens >= 1


async def test_router_automatic_fallback_on_primary_failure() -> None:
    settings = Settings(sara_env="test")
    failing_primary = SaraMockChatModel(model_name="broken-primary", fail_times=1)
    router = HybridModelRouter(settings=settings, overrides={"worker": failing_primary})

    result = await router.ainvoke_text("worker", "Execute step")
    assert "mock-fallback-v1" in result.output
    assert result.telemetry.fallback_triggered is True
    assert result.telemetry.provider == "mock"
    assert "Simulated provider failure" in (result.telemetry.error_recovered or "")
