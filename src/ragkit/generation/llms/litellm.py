from __future__ import annotations

import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ragkit.core.errors import LLMError, optional_import
from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.registry import register


@register("llm", "litellm")
class LiteLLM(LLM):
    """LiteLLM SDK (``ragkit[litellm]``): 100+ providers through ``acompletion``.

    Options: ``model`` (e.g. ``anthropic/claude-sonnet-4-5``), ``api_key``, ``api_base``,
    ``timeout``, ``max_retries``, ``extra`` (extra ``acompletion`` kwargs).
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        extra: dict[str, Any] | None = None,
    ):
        self.model_name = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra = extra or {}

    def _kwargs(
        self,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int | None,
        model: str | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model or self.model_name,
            "messages": [m.model_dump() for m in messages],
            "timeout": self.timeout,
            "num_retries": self.max_retries,
            **self.extra,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        return kwargs

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        litellm = optional_import("litellm", "litellm")
        kwargs = self._kwargs(messages, temperature, max_tokens, model)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            resp = await litellm.acompletion(**kwargs)
        except Exception as exc:
            raise LLMError(f"litellm: {exc}") from exc
        usage = getattr(resp, "usage", None)
        return LLMResult(
            text=resp.choices[0].message.content or "",
            model=getattr(resp, "model", None) or kwargs["model"],
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
            finish_reason=resp.choices[0].finish_reason,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> AsyncIterator[LLMDelta]:
        litellm = optional_import("litellm", "litellm")
        kwargs = self._kwargs(messages, temperature, max_tokens, model)
        finish: str | None = None
        tokens_in = tokens_out = None
        try:
            response = await litellm.acompletion(
                **kwargs, stream=True, stream_options={"include_usage": True}
            )
            async for chunk in response:
                usage = getattr(chunk, "usage", None)
                if usage:
                    tokens_in = getattr(usage, "prompt_tokens", tokens_in)
                    tokens_out = getattr(usage, "completion_tokens", tokens_out)
                for choice in chunk.choices or []:
                    text = getattr(choice.delta, "content", None)
                    if text:
                        yield LLMDelta(text=text)
                    finish = choice.finish_reason or finish
        except Exception as exc:
            raise LLMError(f"litellm: {exc}") from exc
        yield LLMDelta(finish_reason=finish, tokens_in=tokens_in, tokens_out=tokens_out)
