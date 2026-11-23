from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ragkit.core.errors import LLMError
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.registry import register
from ragkit.generation.llms._common import HTTPLLM, env_key


def _default_key(base_url: str) -> str | None:
    host = base_url.lower()
    if "azure" in host:
        return env_key("AZURE_OPENAI_API_KEY")
    if "mistral" in host:
        return env_key("MISTRAL_API_KEY")
    if "groq" in host:
        return env_key("GROQ_API_KEY")
    if "api.openai.com" in host:
        return env_key("OPENAI_API_KEY")
    return None  # never leak a vendor key to an arbitrary self-hosted endpoint


@register("llm", "openai_compatible", "openai")
class OpenAICompatibleLLM(HTTPLLM):
    """``/chat/completions`` with SSE streaming.

    Covers OpenAI, Azure OpenAI, Mistral, Ollama (``/v1``), vLLM, LiteLLM proxy, Groq...

    Options: ``base_url``, ``api_key`` (env fallback by host: OPENAI_API_KEY for api.openai.com, MISTRAL_API_KEY,
    GROQ_API_KEY, AZURE_OPENAI_API_KEY; none for other hosts: pass ``api_key: ${VAR}``),
    ``model``, ``timeout``, ``max_retries``, ``extra_headers``, ``extra_body``,
    ``max_tokens_param`` (use ``max_completion_tokens`` for o-series models),
    ``stream_usage`` (send ``stream_options.include_usage``).
    Azure: set ``api_version`` (and ``azure_deployment`` with an account-level ``base_url``);
    the key is then sent in the ``api-key`` header.
    """

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        *,
        api_version: str | None = None,
        azure_deployment: str | None = None,
        max_tokens_param: str = "max_tokens",
        stream_usage: bool = True,
        **kwargs: Any,
    ):
        super().__init__(model=model, **kwargs)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or _default_key(self.base_url)
        self.api_version = api_version
        self.azure_deployment = azure_deployment
        self.max_tokens_param = max_tokens_param
        self.stream_usage = stream_usage

    def _url(self) -> str:
        if self.api_version:
            prefix = (
                f"{self.base_url}/openai/deployments/{self.azure_deployment}"
                if self.azure_deployment
                else self.base_url
            )
            return f"{prefix}/chat/completions?api-version={self.api_version}"
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            if self.api_version:
                headers["api-key"] = self.api_key
            else:
                headers["Authorization"] = f"Bearer {self.api_key}"
        return {**headers, **self.extra_headers}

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
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload[self.max_tokens_param] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if stream:
            payload["stream"] = True
            if self.stream_usage:
                payload["stream_options"] = {"include_usage": True}
        payload.update(self.extra_body)
        return self._url(), payload, self._headers()

    def _parse_result(self, data: Any, model: str) -> LLMResult:
        if isinstance(data, dict) and data.get("error"):
            raise LLMError(f"openai_compatible: {data['error']}")
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return LLMResult(
            text=(choice.get("message") or {}).get("content") or "",
            model=data.get("model") or model,
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )

    async def _parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[LLMDelta]:
        finish: str | None = None
        tokens_in = tokens_out = None
        async for data in events:
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("error"):
                raise LLMError(f"openai_compatible stream error: {obj['error']}")
            usage = obj.get("usage")
            if usage:
                tokens_in = usage.get("prompt_tokens", tokens_in)
                tokens_out = usage.get("completion_tokens", tokens_out)
            for choice in obj.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield LLMDelta(text=text)
                finish = choice.get("finish_reason") or finish
        yield LLMDelta(finish_reason=finish, tokens_in=tokens_in, tokens_out=tokens_out)
