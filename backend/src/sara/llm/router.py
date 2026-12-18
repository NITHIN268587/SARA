from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from sara.core.config import AgentRole, ProviderName, Settings, get_settings
from sara.core.logging import get_logger
from sara.llm.mock_model import SaraMockChatModel
from sara.llm.schemas import LLMCallResult, LLMTelemetry, ModelSpec

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


def _extract_text(content: Any) -> str:
    """Normalize string or content-block list responses from chat models."""
    if isinstance(content, list):
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "".join(parts)
    return str(content)


class HybridModelRouter:
    """Routes agent roles to API/local/mock LangChain models with automatic fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        overrides: dict[AgentRole, BaseChatModel] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.configure_langsmith_env()
        self._overrides: dict[AgentRole, BaseChatModel] = overrides or {}

    def resolve_spec(self, role: AgentRole) -> ModelSpec:
        """Resolve provider and model name for a specific agent role."""
        mapping: dict[AgentRole, tuple[ProviderName, str]] = {
            "planner": (self.settings.sara_planner_provider, self.settings.sara_planner_model),
            "worker": (self.settings.sara_worker_provider, self.settings.sara_worker_model),
            "verifier": (self.settings.sara_verifier_provider, self.settings.sara_verifier_model),
            "memory": (self.settings.sara_memory_provider, self.settings.sara_memory_model),
            "fallback": (self.settings.sara_fallback_provider, self.settings.sara_fallback_model),
        }
        provider, model_name = mapping[role]
        return ModelSpec(role=role, provider=provider, model_name=model_name)

    def build_model(self, spec: ModelSpec) -> BaseChatModel:
        """Instantiate the LangChain BaseChatModel for the given ModelSpec."""
        if spec.role in self._overrides:
            return self._overrides[spec.role]

        if spec.provider == "mock":
            return SaraMockChatModel(model_name=spec.model_name)

        if spec.provider == "openai":
            if not self.settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required when provider='openai'")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=spec.model_name,
                api_key=self.settings.openai_api_key,
                temperature=spec.temperature,
            )

        if spec.provider == "gemini":
            if not self.settings.google_api_key:
                raise ValueError("GOOGLE_API_KEY is required when provider='gemini'")
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=spec.model_name,
                google_api_key=self.settings.google_api_key,
                temperature=spec.temperature,
            )

        if spec.provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=spec.model_name,
                base_url=self.settings.ollama_base_url,
                temperature=spec.temperature,
            )

        raise ValueError(f"Unsupported LLM provider: {spec.provider}")

    def list_routes(self) -> list[ModelSpec]:
        """Return configured routes for all agent roles."""
        roles: tuple[AgentRole, ...] = ("planner", "worker", "verifier", "memory", "fallback")
        return [self.resolve_spec(role) for role in roles]

    async def _invoke_with_fallback(
        self,
        role: AgentRole,
        runner: Callable[[BaseChatModel], Awaitable[tuple[Any, dict[str, Any]]]],
    ) -> LLMCallResult[Any]:
        """Execute a model runner with transient retry, automatic fallback, and telemetry."""
        primary_spec = self.resolve_spec(role)
        started = time.perf_counter()
        last_exc: Exception | None = None

        max_attempts = 2 if primary_spec.provider != "mock" else 1
        for attempt in range(1, max_attempts + 1):
            try:
                model = self.build_model(primary_spec)
                output, usage = await runner(model)
                latency_ms = (time.perf_counter() - started) * 1000.0
                return LLMCallResult(
                    output=output,
                    telemetry=LLMTelemetry(
                        role=role,
                        provider=primary_spec.provider,
                        model_name=primary_spec.model_name,
                        latency_ms=round(latency_ms, 2),
                        prompt_tokens=int(usage.get("input_tokens", 0)),
                        completion_tokens=int(usage.get("output_tokens", 0)),
                        fallback_triggered=False,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - catch provider SDK/HTTP errors for retry & fallback
                last_exc = exc
                if attempt < max_attempts and any(
                    code in str(exc) for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                ):
                    await asyncio.sleep(0.5 * attempt)
                    continue
                break

        if role == "fallback":
            assert last_exc is not None
            raise last_exc
        logger.warning(
            "llm_primary_failed_falling_back",
            role=role,
            provider=primary_spec.provider,
            error=str(last_exc),
        )
        fallback_spec = self.resolve_spec("fallback")
        fallback_model = self.build_model(fallback_spec)
        output, usage = await runner(fallback_model)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return LLMCallResult(
            output=output,
            telemetry=LLMTelemetry(
                role=role,
                provider=fallback_spec.provider,
                model_name=fallback_spec.model_name,
                latency_ms=round(latency_ms, 2),
                prompt_tokens=int(usage.get("input_tokens", 0)),
                completion_tokens=int(usage.get("output_tokens", 0)),
                fallback_triggered=True,
                error_recovered=str(last_exc),
            ),
        )

    async def ainvoke_text(
        self,
        role: AgentRole,
        messages: list[BaseMessage] | str,
    ) -> LLMCallResult[Any]:
        """Invoke a text/chat model with automatic fallback on failure."""
        msg_list = [HumanMessage(content=messages)] if isinstance(messages, str) else messages

        async def _run(model: BaseChatModel) -> tuple[str, dict[str, Any]]:
            response = await model.ainvoke(msg_list)
            usage = getattr(response, "usage_metadata", None) or {}
            return _extract_text(response.content), usage

        return await self._invoke_with_fallback(role, _run)

    async def ainvoke_structured(
        self,
        role: AgentRole,
        schema: type[T],
        messages: list[BaseMessage] | str,
    ) -> LLMCallResult[T]:
        """Invoke a model bound to a Pydantic schema with automatic fallback & token telemetry."""
        msg_list = [HumanMessage(content=messages)] if isinstance(messages, str) else messages

        async def _run(model: BaseChatModel) -> tuple[T, dict[str, Any]]:
            structured = model.with_structured_output(schema, include_raw=True)
            result = await structured.ainvoke(msg_list)
            if isinstance(result, dict) and "parsed" in result:
                if result.get("parsing_error") is not None:
                    raise ValueError(f"Structured output parsing error: {result['parsing_error']}")
                parsed = result["parsed"]
                if parsed is None:
                    raise ValueError("Structured output returned None")
                raw_msg = result.get("raw")
                usage = getattr(raw_msg, "usage_metadata", None) or {}
                return parsed, usage
            return result, {}

        return await self._invoke_with_fallback(role, _run)
