"""Tolerant bridges to modules owned by other teams (metrics, logging): no-ops if missing."""

from __future__ import annotations

import importlib
from types import ModuleType

from ragkit.core.observability import get_logger

log = get_logger(__name__)

_UNSET = object()
_metrics: ModuleType | None | object = _UNSET


def _metrics_module() -> ModuleType | None:
    global _metrics
    if _metrics is _UNSET:
        try:
            _metrics = importlib.import_module("ragkit.observability.metrics")
        except ImportError:
            _metrics = None
    return _metrics  # type: ignore[return-value]


def observe_request(route: str, status: int, seconds: float) -> None:
    mod = _metrics_module()
    if mod is None or not hasattr(mod, "observe_request"):
        return
    try:
        mod.observe_request(route, status, seconds)
    except Exception:
        log.debug("observe_request failed", exc_info=True)


def observe_chat(
    answered: bool,
    seconds: float,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    model: str | None = None,
) -> None:
    mod = _metrics_module()
    if mod is None or not hasattr(mod, "observe_chat"):
        return
    try:
        mod.observe_chat(answered, seconds, tokens_in, tokens_out, model)
    except Exception:
        log.debug("observe_chat failed", exc_info=True)


def render_latest() -> tuple[bytes, str] | None:
    """Prometheus exposition, or None when the metrics module is unavailable."""
    mod = _metrics_module()
    if mod is None or not hasattr(mod, "render_latest"):
        return None
    return mod.render_latest()
