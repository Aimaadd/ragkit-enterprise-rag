from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ragkit.core.config import ComponentConfig
from ragkit.core.errors import ConfigError, optional_import
from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.registry import create, register


@register("llm", "cached")
class CachedLLM(LLM):
    """Exact-match cache around another LLM (in memory, or Redis with ``redis_url``).

    The key hashes the model, sampling parameters and the FULL prompt. The RAG prompt embeds
    the (ACL-filtered) excerpts, so two users with different permissions never share an entry.
    Options: ``llm`` ({type, options}), ``ttl`` (seconds), ``max_entries`` (memory only),
    ``redis_url``, ``key_prefix``, ``cache_stream`` (serve/fill the cache for ``stream`` too).
    """

    def __init__(
        self,
        llm: dict[str, Any] | LLM,
        ttl: float = 3600.0,
        max_entries: int = 1024,
        redis_url: str | None = None,
        key_prefix: str = "ragkit:llm:",
        cache_stream: bool = True,
    ):
        if isinstance(llm, dict):
            llm = create("llm", ComponentConfig(**llm))
        if llm is None:
            raise ConfigError("cached llm needs an `llm` option")
        self.inner: LLM = llm
        self.ttl = ttl
        self.max_entries = max_entries
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.cache_stream = cache_stream
        self._mem: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._redis: Any = None
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:  # type: ignore[override]
        return self.inner.model_name

    async def startup(self) -> None:
        await self.inner.startup()
        if self.redis_url and self._redis is None:
            redis = optional_import("redis.asyncio", "redis")
            self._redis = redis.from_url(self.redis_url)

    async def aclose(self) -> None:
        await self.inner.aclose()
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    def key(
        self,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int | None,
        model: str | None,
        json_mode: bool,
    ) -> str:
        blob = json.dumps(
            [
                model or self.inner.model_name,
                temperature,
                max_tokens,
                json_mode,
                [(m.role, m.content) for m in messages],
            ],
            ensure_ascii=False,
        )
        return self.key_prefix + hashlib.sha256(blob.encode()).hexdigest()

    async def _get(self, key: str) -> LLMResult | None:
        raw: str | None = None
        if self._redis is not None:
            value = await self._redis.get(key)
            raw = value.decode() if isinstance(value, bytes) else value
        else:
            entry = self._mem.get(key)
            if entry and entry[0] > time.monotonic():
                self._mem.move_to_end(key)
                raw = entry[1]
            elif entry:
                del self._mem[key]
        return LLMResult.model_validate_json(raw) if raw else None

    async def _put(self, key: str, result: LLMResult) -> None:
        raw = result.model_dump_json()
        if self._redis is not None:
            await self._redis.set(key, raw, ex=int(self.ttl))
            return
        self._mem[key] = (time.monotonic() + self.ttl, raw)
        self._mem.move_to_end(key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        key = self.key(messages, temperature, max_tokens, model, json_mode)
        cached = await self._get(key)
        if cached is not None:
            self.hits += 1
            return cached.model_copy(update={"latency_ms": 0})
        self.misses += 1
        result = await self.inner.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
            json_mode=json_mode,
        )
        await self._put(key, result)
        return result

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> AsyncIterator[LLMDelta]:
        if not self.cache_stream:
            async for delta in self.inner.stream(
                messages, temperature=temperature, max_tokens=max_tokens, model=model
            ):
                yield delta
            return
        key = self.key(messages, temperature, max_tokens, model, False)
        cached = await self._get(key)
        if cached is not None:
            self.hits += 1
            yield LLMDelta(text=cached.text)
            yield LLMDelta(
                finish_reason=cached.finish_reason,
                tokens_in=cached.tokens_in,
                tokens_out=cached.tokens_out,
            )
            return
        self.misses += 1
        parts: list[str] = []
        last = LLMDelta()
        async for delta in self.inner.stream(
            messages, temperature=temperature, max_tokens=max_tokens, model=model
        ):
            parts.append(delta.text)
            last = delta
            yield delta
        await self._put(
            key,
            LLMResult(
                text="".join(parts),
                model=model or self.inner.model_name,
                tokens_in=last.tokens_in,
                tokens_out=last.tokens_out,
                finish_reason=last.finish_reason,
            ),
        )
