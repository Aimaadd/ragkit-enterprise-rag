from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ragkit.core.errors import LLMError
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.registry import register
from ragkit.generation.llms._common import HTTPLLM, env_key

JSON_HINT = "Réponds uniquement avec un objet JSON valide, sans texte autour. / Reply with a valid JSON object only."


@register("llm", "anthropic")
class AnthropicLLM(HTTPLLM):
    """Anthropic Messages API with SSE streaming (system prompt sent separately).

    Options: ``model`` (default ``claude-sonnet-4-5``), ``api_key`` (env ANTHROPIC_API_KEY),
    ``base_url``, ``max_tokens`` (default when the caller gives none), ``anthropic_version``,
    ``timeout``, ``max_retries``, ``extra_headers``, ``extra_body``.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        anthropic_version: str = "2023-06-01",
        **kwargs: Any,
    ):
        super().__init__(model=model, **kwargs)
        self.api_key = api_key or env_key("ANTHROPIC_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.anthropic_version = anthropic_version

    @staticmethod
    def split_messages(messages: Sequence[ChatMessage]) -> tuple[str, list[dict[str, str]]]:
        """System text + strictly alternating user/assistant turns starting with a user turn."""
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns: list[dict[str, str]] = []
        for m in messages:
            if m.role == "system":
                continue
            if turns and turns[-1]["role"] == m.role:
                turns[-1]["content"] += "\n\n" + m.content
            else:
                turns.append({"role": m.role, "content": m.content})
        if not turns or turns[0]["role"] != "user":
            turns.insert(0, {"role": "user", "content": "(…)"})
        return system, turns

    def _request(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        model: str,
        json_mode: bool,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        system, turns = self.split_messages(messages)
        if json_mode:
            system = f"{system}\n\n{JSON_HINT}".strip()
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": turns,
        }
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature
        if stream:
            payload["stream"] = True
        payload.update(self.extra_body)
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.anthropic_version,
            **({"x-api-key": self.api_key} if self.api_key else {}),
            **self.extra_headers,
        }
        return f"{self.base_url}/v1/messages", payload, headers

    def _parse_result(self, data: Any, model: str) -> LLMResult:
        if data.get("type") == "error":
            raise LLMError(f"anthropic: {data.get('error')}")
        text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        usage = data.get("usage") or {}
        return LLMResult(
            text=text,
            model=data.get("model") or model,
            tokens_in=usage.get("input_tokens"),
            tokens_out=usage.get("output_tokens"),
            finish_reason=data.get("stop_reason"),
        )

    async def _parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[LLMDelta]:
        finish: str | None = None
        tokens_in = tokens_out = None
        async for data in events:
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            kind = obj.get("type")
            if kind == "content_block_delta":
                delta = obj.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield LLMDelta(text=delta["text"])
            elif kind == "message_start":
                usage = (obj.get("message") or {}).get("usage") or {}
                tokens_in = usage.get("input_tokens", tokens_in)
                tokens_out = usage.get("output_tokens", tokens_out)
            elif kind == "message_delta":
                finish = (obj.get("delta") or {}).get("stop_reason") or finish
                usage = obj.get("usage") or {}
                tokens_in = usage.get("input_tokens", tokens_in)
                tokens_out = usage.get("output_tokens", tokens_out)
            elif kind == "error":
                raise LLMError(f"anthropic stream error: {obj.get('error')}")
            elif kind == "message_stop":
                break
        yield LLMDelta(finish_reason=finish, tokens_in=tokens_in, tokens_out=tokens_out)
