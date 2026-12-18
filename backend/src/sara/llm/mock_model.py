from __future__ import annotations

import json
from typing import Any, Literal, get_args, get_origin

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, PrivateAttr, ValidationError

from sara.core.logging import get_logger

logger = get_logger(__name__)


def _build_default_value(annotation: Any, field_name: str) -> Any:
    """Synthesize a valid placeholder value matching a Pydantic field annotation."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal and args:
        return args[0]
    if origin in (list, set, tuple):
        return []
    if origin is dict:
        return {}
    if annotation is bool:
        return True
    if annotation is int:
        return 1
    if annotation is float:
        return 1.0
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _synthesize_model(annotation).model_dump()
    if origin is not None and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _build_default_value(non_none[0], field_name)
        return None
    return f"mock_{field_name}"


def _synthesize_model(schema: type[BaseModel]) -> BaseModel:
    """Build a valid instance of a Pydantic model for deterministic offline tests."""
    payload: dict[str, Any] = {}
    for name, field_info in schema.model_fields.items():
        if not field_info.is_required():
            continue
        payload[name] = _build_default_value(field_info.annotation, name)
    return schema.model_validate(payload)


class SaraMockChatModel(BaseChatModel):
    """Deterministic local chat model for offline development and automated testing."""

    model_name: str = "mock-v1"
    fail_times: int = 0
    canned_response: str | None = None
    _calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "sara-mock"

    def _next_message(self, messages: list[BaseMessage]) -> AIMessage:
        self._calls += 1
        if self._calls <= self.fail_times:
            raise RuntimeError(f"Simulated provider failure ({self._calls}/{self.fail_times})")

        last_text = str(messages[-1].content) if messages else ""
        content = self.canned_response or f"[{self.model_name}] processed: {last_text[:120]}"
        return AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": max(1, len(last_text) // 4),
                "output_tokens": max(1, len(content) // 4),
                "total_tokens": max(2, (len(last_text) + len(content)) // 4),
            },
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._next_message(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._next_message(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Return a runnable that produces a validated Pydantic instance or dict."""

        async def _run_structured(prompt_input: Any) -> Any:
            messages = (
                prompt_input
                if isinstance(prompt_input, list)
                else [AIMessage(content=str(prompt_input))]
            )
            msg = self._next_message(messages)
            parsed: Any
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                if self.canned_response:
                    try:
                        parsed = schema.model_validate_json(self.canned_response)
                    except ValidationError as exc:
                        logger.debug("mock_canned_schema_mismatch", error=str(exc))
                        parsed = _synthesize_model(schema)
                else:
                    parsed = _synthesize_model(schema)
            elif self.canned_response:
                try:
                    parsed = json.loads(self.canned_response)
                except json.JSONDecodeError as exc:
                    logger.debug("mock_canned_json_invalid", error=str(exc))
                    parsed = {"raw": msg.content}
            else:
                parsed = {"raw": msg.content}

            if include_raw:
                return {"raw": msg, "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(_run_structured)
