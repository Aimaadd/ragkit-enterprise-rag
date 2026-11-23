from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ragkit.core.errors import LLMError
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.registry import register
from ragkit.generation.llms._common import HTTPLLM, env_key


def _text(data: Any) -> tuple[str, str | None]:
    cands = data.get("candidates") or []
    if not cands:
        return "", None
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts), cands[0].get("finishReason")


@register("llm", "gemini")
class GeminiLLM(HTTPLLM):
    """Google Gemini REST (``generateContent`` / ``streamGenerateContent?alt=sse``).

    Options: ``model``, ``api_key`` (env GEMINI_API_KEY / GOOGLE_API_KEY), ``base_url``,
    ``timeout``, ``max_retries``, ``extra_headers``, ``extra_body`` (merged in the payload).
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        **kwargs: Any,
    ):
        super().__init__(model=model, **kwargs)
        self.api_key = api_key or env_key("GEMINI_API_KEY", "GOOGLE_API_KEY")
        self.base_url = base_url.rstrip("/")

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
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in messages
            if m.role != "system"
        ]
        config: dict[str, Any] = {}
        if temperature is not None:
            config["temperature"] = temperature
        if max_tokens is not None:
            config["maxOutputTokens"] = max_tokens
        if json_mode:
            config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if config:
            payload["generationConfig"] = config
        payload.update(self.extra_body)
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        headers = {
            "Content-Type": "application/json",
            **({"x-goog-api-key": self.api_key} if self.api_key else {}),
            **self.extra_headers,
        }
        return f"{self.base_url}/models/{model}:{action}", payload, headers

    def _parse_result(self, data: Any, model: str) -> LLMResult:
        text, finish = _text(data)
        usage = data.get("usageMetadata") or {}
        return LLMResult(
            text=text,
            model=data.get("modelVersion") or model,
            tokens_in=usage.get("promptTokenCount"),
            tokens_out=usage.get("candidatesTokenCount"),
            finish_reason=finish,
        )

    async def _parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[LLMDelta]:
        finish: str | None = None
        tokens_in = tokens_out = None
        async for data in events:
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("error"):
                raise LLMError(f"gemini stream error: {obj['error']}")
            text, reason = _text(obj)
            if text:
                yield LLMDelta(text=text)
            finish = reason or finish
            usage = obj.get("usageMetadata") or {}
            tokens_in = usage.get("promptTokenCount", tokens_in)
            tokens_out = usage.get("candidatesTokenCount", tokens_out)
        yield LLMDelta(finish_reason=finish, tokens_in=tokens_in, tokens_out=tokens_out)
