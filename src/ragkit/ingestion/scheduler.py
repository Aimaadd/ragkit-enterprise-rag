"""Connector scheduler: interval ('30s', '15m', '1h', '1d') or 5-field cron expressions (UTC)."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ragkit.core.errors import ConfigError
from ragkit.core.observability import get_logger
from ragkit.ingestion.pipeline import IngestionPipeline

if TYPE_CHECKING:
    from ragkit.app.container import Services

log = get_logger(__name__)

_INTERVAL_RE = re.compile(r"^\s*(\d+)\s*(s|sec|secs|m|min|mins|h|hr|hrs|d)\s*$", re.I)
_UNITS = {"s": 1, "sec": 1, "secs": 1, "m": 60, "min": 60, "mins": 60, "h": 3600, "hr": 3600,
          "hrs": 3600, "d": 86400}
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_DAYS = {d: i for i, d in enumerate("sun mon tue wed thu fri sat".split())}


@dataclass(frozen=True)
class IntervalSchedule:
    seconds: float


@dataclass(frozen=True)
class CronSchedule:
    """Minimal cron: ``* */n a-b a-b/n a,b`` per field; day-of-month/day-of-week use the OR rule."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday
    days_any: bool
    weekdays_any: bool

    def matches(self, dt: datetime) -> bool:
        if dt.minute not in self.minutes or dt.hour not in self.hours or dt.month not in self.months:
            return False
        dom = dt.day in self.days
        dow = (dt.weekday() + 1) % 7 in self.weekdays
        if self.days_any and self.weekdays_any:
            return True
        if self.days_any:
            return dow
        if self.weekdays_any:
            return dom
        return dom or dow


def _parse_field(text: str, lo: int, hi: int, names: dict[str, int] | None = None) -> tuple[frozenset[int], bool]:
    values: set[int] = set()
    any_value = text in ("*", "?")

    def num(token: str) -> int:
        token = token.lower()
        if names and token in names:
            return names[token]
        if not token.isdigit():
            raise ConfigError(f"Invalid cron value '{token}'")
        return int(token)

    for part in text.split(","):
        step = 1
        if "/" in part:
            part, _, step_s = part.partition("/")
            if not step_s.isdigit() or int(step_s) < 1:
                raise ConfigError(f"Invalid cron step '{step_s}'")
            step = int(step_s)
        if part in ("*", "?", ""):
            start, end = lo, hi
        elif "-" in part:
            a, _, b = part.partition("-")
            start, end = num(a), num(b)
        else:
            start = num(part)
            end = hi if step > 1 else start
        if not (lo <= start <= hi and lo <= end <= hi and start <= end):
            raise ConfigError(f"Cron value out of range [{lo}-{hi}]: '{text}'")
        values.update(range(start, end + 1, step))
    return frozenset(values), any_value


def parse_schedule(expr: str) -> IntervalSchedule | CronSchedule:
    """``'15m'`` -> IntervalSchedule(900); ``'*/15 * * * *'`` -> CronSchedule."""
    if m := _INTERVAL_RE.match(expr):
        return IntervalSchedule(int(m.group(1)) * _UNITS[m.group(2).lower()])
    fields = expr.split()
    if len(fields) != 5:
        raise ConfigError(f"Invalid schedule '{expr}': use '15m', '1h' or a 5-field cron expression")
    minutes, _ = _parse_field(fields[0], 0, 59)
    hours, _ = _parse_field(fields[1], 0, 23)
    days, days_any = _parse_field(fields[2], 1, 31)
    months, _ = _parse_field(fields[3], 1, 12, _MONTHS)
    weekdays, weekdays_any = _parse_field(fields[4], 0, 7, _DAYS)
    weekdays = frozenset(d % 7 for d in weekdays)
    return CronSchedule(minutes, hours, days, months, weekdays, days_any, weekdays_any)


def schedule_to_cron(expr: str) -> str | None:
    """Best-effort cron equivalent (for Dagster); None if not expressible (e.g. seconds)."""
    sched = parse_schedule(expr)
    if isinstance(sched, CronSchedule):
        return expr
    s = int(sched.seconds)
    if s % 86400 == 0:
        return "0 0 * * *" if s == 86400 else f"0 0 */{s // 86400} * *"
    if s % 3600 == 0:
        return f"0 */{s // 3600} * * *"
    if s % 60 == 0 and s < 3600:
        return f"*/{s // 60} * * * *"
    return None


async def run_scheduler(
    services: Services,
    pipeline: IngestionPipeline,
    *,
    stop_event: asyncio.Event | None = None,
    tick_s: float = 1.0,
    via_queue: bool = False,
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> None:
    """Run each scheduled connector on its ``schedule``; a connector never overlaps itself.

    Interval jobs run once at start-up, then every interval; cron jobs fire on matching minutes.
    """
    stop = stop_event or asyncio.Event()
    jobs: dict[str, IntervalSchedule | CronSchedule] = {}
    for c in services.settings.connectors:
        if not (c.enabled and c.schedule and c.name in services.connectors):
            continue
        try:
            jobs[c.name] = parse_schedule(c.schedule)
        except ConfigError as exc:
            log.error("connector %s: %s (not scheduled)", c.name, exc)
    log.info("scheduler started for %d connector(s): %s", len(jobs), sorted(jobs))
    running: dict[str, asyncio.Task[None]] = {}
    last_start: dict[str, float] = {}
    last_minute: dict[str, tuple[int, ...]] = {}

    async def job(name: str) -> None:
        try:
            await pipeline.sync_connector(name, via_queue=via_queue)
        except Exception:
            log.exception("scheduled sync of %s failed", name)

    while not stop.is_set():
        current, t = now(), clock()
        for name, sched in jobs.items():
            task = running.get(name)
            if task is not None and not task.done():
                continue
            if isinstance(sched, IntervalSchedule):
                due = name not in last_start or t - last_start[name] >= sched.seconds
            else:
                minute = (current.year, current.month, current.day, current.hour, current.minute)
                due = last_minute.get(name) != minute and sched.matches(current)
                if due:
                    last_minute[name] = minute
            if due:
                last_start[name] = t
                running[name] = asyncio.create_task(job(name))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), tick_s)
    pending = [t for t in running.values() if not t.done()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
