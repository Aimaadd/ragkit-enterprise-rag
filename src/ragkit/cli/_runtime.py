"""CLI plumbing: settings loading, service lifecycle, friendly error handling."""

import asyncio
import functools
import logging
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

import typer
from rich.console import Console
from rich.markup import escape

from ragkit.core.config import Settings, load_settings
from ragkit.core.errors import ConfigError, MissingDependencyError, RagkitError
from ragkit.core.models import User

console = Console()
err_console = Console(stderr=True)

T = TypeVar("T")

EXIT_ERROR = 1
EXIT_CONFIG = 2

SECRET_KEY_RE = re.compile(r"secret|password|token|api_key", re.IGNORECASE)
URL_CREDENTIALS_RE = re.compile(r"(://[^:/@\s]+:)[^@\s]+(@)")


@dataclass
class CliState:
    """Global options, stored in ``ctx.obj``."""

    config: str | None = None
    log_level: str | None = None
    _settings: Settings | None = None

    def settings(self) -> Settings:
        if self._settings is None:
            settings = load_settings(self.config)
            if self.log_level:
                settings.observability.log_level = self.log_level.upper()
            self._settings = settings
            _configure_logging(settings)
        return self._settings


def _configure_logging(settings: Settings) -> None:
    try:
        from ragkit.observability.setup import configure_logging
    except ImportError:
        logging.basicConfig(
            level=getattr(logging, settings.observability.log_level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        return
    configure_logging(settings)


def state_of(ctx: typer.Context) -> CliState:
    root = ctx.find_root()
    if not isinstance(root.obj, CliState):
        root.obj = CliState()
    return root.obj


def settings_of(ctx: typer.Context) -> Settings:
    return state_of(ctx).settings()


def fail(message: str, code: int = EXIT_ERROR) -> typer.Exit:
    err_console.print(f"[red]Erreur :[/red] {escape(message)}", highlight=False)
    return typer.Exit(code)


def guard(fn: Callable[..., T]) -> Callable[..., T]:
    """Turn expected failures into a one-line message and a clean exit code."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        try:
            return fn(*args, **kwargs)
        except MissingDependencyError as exc:
            err_console.print(
                f"[red]Dépendance optionnelle manquante :[/red] {exc.module}\n"
                f"Installez-la avec : [bold]uv sync --extra {exc.extra}[/bold]",
                highlight=False,
            )
            raise typer.Exit(EXIT_CONFIG) from exc
        except ConfigError as exc:
            raise fail(f"Configuration invalide : {exc}", EXIT_CONFIG) from exc
        except RagkitError as exc:
            raise fail(str(exc)) from exc

    return wrapper


def run(coro: Awaitable[T]) -> T:
    return asyncio.run(coro)  # type: ignore[arg-type]


@asynccontextmanager
async def open_services(settings: Settings, *, with_connectors: bool = True) -> AsyncIterator[Any]:
    """Build the services and always close them."""
    from ragkit.app.container import build_services

    services = await build_services(settings, with_connectors=with_connectors)
    try:
        yield services
    finally:
        await services.aclose()


def load_class(module: str, name: str) -> Any:
    """Lazy import of classes owned by other packages, with an actionable error."""
    import importlib

    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise RagkitError(f"Composant indisponible : {module}.{name} ({exc})") from exc


def make_user(settings: Settings, user: str | None, groups: str | None) -> User:
    """CLI identity: dev defaults from config, overridable with --user/--groups."""
    auth = settings.auth
    user_id = user or auth.dev_user
    if groups is not None:
        group_list = [g.strip() for g in groups.split(",") if g.strip()]
    elif user is None:
        group_list = list(auth.dev_groups)
    else:
        group_list = ["public"]
    return User(
        id=user_id,
        email=user_id if "@" in user_id else None,
        groups=group_list,
        is_admin=any(g in auth.admin_groups for g in group_list),
    )


def mask_secrets(value: Any, key: str = "") -> Any:
    """Recursively mask values whose key looks secret, and credentials inside URLs."""
    secret_key = bool(SECRET_KEY_RE.search(key))
    if isinstance(value, dict | list | str) and value and secret_key:
        return "***"  # numbers/booleans (e.g. max_tokens) are never secrets
    if isinstance(value, dict):
        return {k: mask_secrets(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_secrets(v, key) for v in value]
    if isinstance(value, str):
        return URL_CREDENTIALS_RE.sub(r"\1***\2", value)
    return value


def install_signal_handlers(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    import signal

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):  # Windows / non-main thread
            pass


def propagate_config(config: str | None) -> None:
    """Make uvicorn workers/reloaders (fresh processes) load the same config file."""
    if config:
        os.environ["RAGKIT_CONFIG"] = str(config)
