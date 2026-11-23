from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from ragkit.core.config import ComponentConfig
from ragkit.core.errors import ConfigError, LLMError
from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.core.observability import get_logger
from ragkit.core.registry import create, register
from ragkit.generation.llms._common import LLMTimeoutError

log = get_logger(__name__)


class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures; half-open (one trial) after ``cooldown``."""

    def __init__(
        self, threshold: int, cooldown: float, clock: Callable[[], float] = time.monotonic
    ):
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        return self.opened_at is not None and self.clock() - self.opened_at < self.cooldown

    def allow(self) -> bool:
        return not self.is_open

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = self.clock()  # also re-opens after a failed half-open trial


@register("llm", "fallback")
class FallbackLLM(LLM):
    """LLM gateway: tries ``providers`` in order with a per-provider timeout and circuit breaker.

    Options: ``providers`` (list of ``{type, options}``), ``timeout`` (seconds per attempt, for
    streaming: time to first token and between tokens), ``failure_threshold``,
    ``cooldown`` (seconds), ``max_tokens_cap`` (hard per-request output cap). The per-request
    ``model`` override is ignored (model names are provider-specific). ``last_model`` records which
    model answered; streaming only fails over before the first token.
    """

    def __init__(
        self,
        providers: Sequence[dict[str, Any] | LLM],
        timeout: float = 60.0,
        failure_threshold: int = 3,
        cooldown: float = 30.0,
        max_tokens_cap: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not providers:
            raise ConfigError("fallback llm needs at least one provider")
        self.providers: list[LLM] = [
            p if isinstance(p, LLM) else create("llm", ComponentConfig(**p)) for p in providers
        ]
        self.breakers = [CircuitBreaker(failure_threshold, cooldown, clock) for _ in self.providers]
        self.timeout = timeout
        self.max_tokens_cap = max_tokens_cap
        self.last_model: str | None = None

    @property
    def model_name(self) -> str:  # type: ignore[override]
        return self.providers[0].model_name

    async def startup(self) -> None:
        for p in self.providers:
            await p.startup()

    async def aclose(self) -> None:
        for p in self.providers:
            await p.aclose()

    async def healthcheck(self) -> bool:
        return any([await p.healthcheck() for p in self.providers])

    def _cap(self, max_tokens: int | None) -> int | None:
        if self.max_tokens_cap is None:
            return max_tokens
        return min(max_tokens, self.max_tokens_cap) if max_tokens else self.max_tokens_cap

    def _candidates(self) -> list[tuple[LLM, CircuitBreaker]]:
        ready = [(p, b) for p, b in zip(self.providers, self.breakers, strict=True) if b.allow()]
        if not ready:
            raise LLMError("all LLM providers are unavailable (circuit breakers open)")
        return ready

    @staticmethod
    def _fail(errors: list[str]) -> LLMError:
        return LLMError("all LLM providers failed: " + " | ".join(errors))

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        errors: list[str] = []
        for provider, breaker in self._candidates():
            try:
                result = await asyncio.wait_for(
                    provider.complete(
                        messages,
                        temperature=temperature,
                        max_tokens=self._cap(max_tokens),
                        json_mode=json_mode,
                    ),
                    self.timeout,
                )
            except Exception as exc:
                breaker.failure()
                errors.append(f"{provider.model_name}: {type(exc).__name__}: {exc}")
                log.warning("LLM provider %s failed: %s", provider.model_name, exc)
                continue
            breaker.success()
            self.last_model = result.model
            return result
        raise self._fail(errors)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> AsyncIterator[LLMDelta]:
        errors: list[str] = []
        for provider, breaker in self._candidates():
            iterator = provider.stream(
                messages, temperature=temperature, max_tokens=self._cap(max_tokens)
            ).__aiter__()
            started = False
            try:
                while True:
                    try:
                        delta = await asyncio.wait_for(iterator.__anext__(), self.timeout)
                    except StopAsyncIteration:
                        break
                    except TimeoutError as exc:
                        raise LLMTimeoutError(f"no token within {self.timeout}s") from exc
                    started = True
                    yield delta
            except LLMError as exc:
                breaker.failure()
                if started:
                    raise
                errors.append(f"{provider.model_name}: {exc}")
                continue
            except Exception as exc:
                breaker.failure()
                if started:
                    raise LLMError(f"{provider.model_name}: {exc}") from exc
                errors.append(f"{provider.model_name}: {type(exc).__name__}: {exc}")
                continue
            finally:
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    await aclose()
            breaker.success()
            self.last_model = provider.model_name
            return
        raise self._fail(errors)
