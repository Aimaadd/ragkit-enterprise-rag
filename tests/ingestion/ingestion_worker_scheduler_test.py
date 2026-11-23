import asyncio
from datetime import UTC, datetime

import pytest

from ragkit.core.config import ConnectorConfig, IngestionConfig, Settings
from ragkit.core.errors import ConfigError
from ragkit.core.models import ConnectorEvent, EventKind, SourceDocument
from ragkit.ingestion.pipeline import DEAD_LETTER_TOPIC, DOCUMENTS_TOPIC, IngestionPipeline
from ragkit.ingestion.scheduler import (
    CronSchedule,
    IntervalSchedule,
    parse_schedule,
    run_scheduler,
    schedule_to_cron,
)
from ragkit.ingestion.testing import FakeConnector, make_services
from ragkit.ingestion.worker import run_worker


def upsert(source_id: str, text: str = "contenu", mime: str = "text/markdown", content: bytes | None = None):
    d = SourceDocument(
        source_system="fake", source_id=source_id, title=source_id,
        content=content if content is not None else f"# {source_id}\n\n{text}".encode(), mime_type=mime,
    )
    return ConnectorEvent(kind=EventKind.UPSERT, connector="fs", source_system="fake", source_id=source_id, document=d)


async def wait_for(predicate) -> None:
    async with asyncio.timeout(3.0):
        while not predicate():  # noqa: ASYNC110 (polling a plain predicate)
            await asyncio.sleep(0.005)


def setup(**ingestion):
    cfg = Settings(
        connectors=[ConnectorConfig(name="fs", type="fake", schedule="1s")],
        ingestion=IngestionConfig(**ingestion),
    )
    conn = FakeConnector(cfg.connectors[0], emits_deletes=True)
    services = make_services(cfg, connectors=[conn])
    pipeline = IngestionPipeline(services)
    pipeline.retry_backoff_s = 0
    return services, pipeline, conn


# --------------------------------------------------------------------------- worker


async def test_worker_processes_queued_events_and_stops():
    services, pipeline, conn = setup()
    conn.events = [upsert(f"d{i}.md") for i in range(5)]
    report = await pipeline.sync_connector("fs", via_queue=True)
    assert report.upserted == 5
    assert await services.metadata.list_documents() == []  # only queued so far
    stop = asyncio.Event()
    task = asyncio.create_task(run_worker(services, pipeline, stop_event=stop))
    await wait_for(lambda: len(services.queue.acked) == 5)
    assert len(await services.metadata.list_documents()) == 5
    stop.set()
    await asyncio.wait_for(task, 2)
    assert services.queue.nacked == []


async def test_worker_acks_failed_documents_after_dead_lettering_and_rejects_malformed():
    services, pipeline, _ = setup(max_attempts=2)
    await services.queue.publish(DOCUMENTS_TOPIC, {"not": "an event"})
    await services.queue.publish(
        DOCUMENTS_TOPIC,
        pipeline_payload(upsert("bad.pdf", mime="application/pdf", content=b"%PDF-1.4 junk")),
    )
    await services.queue.publish(DOCUMENTS_TOPIC, pipeline_payload(upsert("ok.md")))
    stop = asyncio.Event()
    task = asyncio.create_task(run_worker(services, pipeline, stop_event=stop, concurrency=1))
    await wait_for(lambda: len(services.queue.acked) == 3)
    stop.set()
    await asyncio.wait_for(task, 2)
    dead = services.queue.published[DEAD_LETTER_TOPIC]
    assert len(dead) == 2
    assert any(str(p.get("error", "")).startswith("malformed") for p in dead)
    assert any(p.get("source_id") == "bad.pdf" and p["stage"] == "parse" for p in dead)
    assert [d.source_id for d in await services.metadata.list_documents()] == ["ok.md"]


async def test_worker_nacks_on_unexpected_errors_until_max_attempts():
    services, pipeline, _ = setup(max_attempts=2)

    async def explode(event):
        raise RuntimeError("worker bug")

    pipeline.process_event = explode  # type: ignore[method-assign]
    await services.queue.publish(DOCUMENTS_TOPIC, pipeline_payload(upsert("a.md")))
    stop = asyncio.Event()
    task = asyncio.create_task(run_worker(services, pipeline, stop_event=stop))
    await wait_for(lambda: len(services.queue.nacked) == 2)
    stop.set()
    await asyncio.wait_for(task, 2)
    assert [requeue for _, requeue in services.queue.nacked] == [True, False]
    assert len(services.queue.published[DEAD_LETTER_TOPIC]) == 1


async def test_worker_stops_promptly_on_an_empty_queue():
    services, pipeline, _ = setup()
    stop = asyncio.Event()
    task = asyncio.create_task(run_worker(services, pipeline, stop_event=stop))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, 1)


def pipeline_payload(event):
    from ragkit.ingestion.pipeline import event_to_payload

    return event_to_payload(event)


# --------------------------------------------------------------------------- schedules


def test_interval_parsing():
    assert parse_schedule("30s") == IntervalSchedule(30)
    assert parse_schedule("15m") == IntervalSchedule(900)
    assert parse_schedule("1h") == IntervalSchedule(3600)
    assert parse_schedule(" 2 d ") == IntervalSchedule(172800)
    for bad in ("", "soon", "15", "* * *", "61 * * * *", "*/0 * * * *", "a-b * * * *"):
        with pytest.raises(ConfigError):
            parse_schedule(bad)


def at(y=2024, mo=3, d=4, h=10, mi=0) -> datetime:  # 2024-03-04 is a Monday
    return datetime(y, mo, d, h, mi, tzinfo=UTC)


def test_cron_matching():
    every15 = parse_schedule("*/15 * * * *")
    assert isinstance(every15, CronSchedule)
    assert [m for m in range(60) if every15.matches(at(mi=m))] == [0, 15, 30, 45]
    weekdays_9 = parse_schedule("0 9 * * 1-5")
    assert weekdays_9.matches(at(h=9)) and not weekdays_9.matches(at(h=10))
    assert not weekdays_9.matches(at(d=9, h=9))  # Saturday
    assert parse_schedule("30 2 * * 0").matches(at(d=10, h=2, mi=30))  # Sunday
    assert parse_schedule("30 2 * * 7").matches(at(d=10, h=2, mi=30))  # 7 = Sunday too
    assert parse_schedule("0 0 1,15 jan-mar *").matches(at(mo=2, d=15, h=0))
    assert not parse_schedule("0 0 1,15 jan-mar *").matches(at(mo=4, d=15, h=0))
    assert parse_schedule("0 8-18/5 * * *").matches(at(h=13)) and not parse_schedule("0 8-18/5 * * *").matches(at(h=14))
    # day-of-month OR day-of-week when both are restricted (classic cron semantics)
    both = parse_schedule("0 0 13 * 5")
    assert both.matches(at(d=13, h=0)) and both.matches(at(d=8, h=0)) and not both.matches(at(d=9, h=0))


def test_schedule_to_cron():
    assert schedule_to_cron("15m") == "*/15 * * * *"
    assert schedule_to_cron("1h") == "0 */1 * * *"
    assert schedule_to_cron("1d") == "0 0 * * *"
    assert schedule_to_cron("30s") is None
    assert schedule_to_cron("5 4 * * *") == "5 4 * * *"


# --------------------------------------------------------------------------- scheduler


class FakePipeline:
    def __init__(self, duration: float = 0.0) -> None:
        self.calls: list[str] = []
        self.running = 0
        self.max_running = 0
        self.duration = duration

    async def sync_connector(self, name: str, *, full: bool = False, via_queue: bool = False):
        self.calls.append(name)
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        await asyncio.sleep(self.duration)
        self.running -= 1


def scheduler_services(*schedules: tuple[str, str | None, bool]):
    cfg = Settings(
        connectors=[ConnectorConfig(name=n, type="fake", schedule=s, enabled=e) for n, s, e in schedules]
    )
    return make_services(cfg, connectors=[FakeConnector(c) for c in cfg.connectors if c.enabled])


async def test_interval_jobs_run_on_schedule_and_never_overlap():
    services = scheduler_services(("fast", "10s", True), ("unscheduled", None, True), ("off", "10s", False), ("bad", "whenever", True))
    pipeline = FakePipeline(duration=0.05)
    clock = {"t": 0.0}
    stop = asyncio.Event()
    task = asyncio.create_task(
        run_scheduler(services, pipeline, stop_event=stop, tick_s=0.005, clock=lambda: clock["t"])
    )
    await wait_for(lambda: pipeline.calls == ["fast"])  # first run immediately
    await asyncio.sleep(0.1)
    assert pipeline.calls == ["fast"]  # interval (10s) not elapsed
    clock["t"] = 10.0
    await wait_for(lambda: len(pipeline.calls) == 2)
    clock["t"] = 25.0
    await wait_for(lambda: len(pipeline.calls) == 3)
    stop.set()
    await asyncio.wait_for(task, 2)
    assert set(pipeline.calls) == {"fast"} and pipeline.max_running == 1


async def test_a_slow_run_is_not_started_twice():
    services = scheduler_services(("slow", "1s", True))
    pipeline = FakePipeline(duration=0.15)
    clock = {"t": 0.0}
    stop = asyncio.Event()
    task = asyncio.create_task(run_scheduler(services, pipeline, stop_event=stop, tick_s=0.005, clock=lambda: clock["t"]))
    await wait_for(lambda: len(pipeline.calls) == 1)
    clock["t"] = 5.0  # due again while the first run is still going
    await asyncio.sleep(0.05)
    assert len(pipeline.calls) == 1
    await wait_for(lambda: len(pipeline.calls) == 2)
    assert pipeline.max_running == 1
    stop.set()
    await asyncio.wait_for(task, 2)


async def test_cron_jobs_fire_once_per_matching_minute():
    services = scheduler_services(("nightly", "*/15 * * * *", True))
    pipeline = FakePipeline()
    clock = {"now": at(h=10, mi=7)}
    stop = asyncio.Event()
    task = asyncio.create_task(
        run_scheduler(services, pipeline, stop_event=stop, tick_s=0.005, now=lambda: clock["now"])
    )
    await asyncio.sleep(0.05)
    assert pipeline.calls == []
    clock["now"] = at(h=10, mi=15)
    await wait_for(lambda: len(pipeline.calls) == 1)
    await asyncio.sleep(0.05)
    assert len(pipeline.calls) == 1  # same minute: no second run
    clock["now"] = at(h=10, mi=30)
    await wait_for(lambda: len(pipeline.calls) == 2)
    stop.set()
    await asyncio.wait_for(task, 2)


async def test_scheduler_survives_failing_syncs():
    services = scheduler_services(("x", "1s", True))

    class Boom(FakePipeline):
        async def sync_connector(self, name, **kw):
            self.calls.append(name)
            raise RuntimeError("sync crashed")

    pipeline = Boom()
    clock = {"t": 0.0}
    stop = asyncio.Event()
    task = asyncio.create_task(run_scheduler(services, pipeline, stop_event=stop, tick_s=0.005, clock=lambda: clock["t"]))
    await wait_for(lambda: len(pipeline.calls) == 1)
    clock["t"] = 3.0
    await wait_for(lambda: len(pipeline.calls) == 2)
    stop.set()
    await asyncio.wait_for(task, 2)


async def test_scheduler_with_real_pipeline_end_to_end():
    services, pipeline, conn = setup()
    conn.events = [upsert("a.md")]
    stop = asyncio.Event()
    task = asyncio.create_task(run_scheduler(services, pipeline, stop_event=stop, tick_s=0.005))
    await wait_for(lambda: conn.received_cursors != [])
    await wait_for(lambda: services.metadata.cursors.get("fs") == "cursor-1")
    stop.set()
    await asyncio.wait_for(task, 2)
    assert len(await services.metadata.list_documents()) == 1


def test_dagster_defs_import_is_lazy_and_cron_conversion_is_pure():
    import ragkit.ingestion.dagster_defs as dd

    assert callable(dd.build_definitions)
    dagster = pytest.importorskip("dagster")
    settings = Settings(connectors=[ConnectorConfig(name="fs-a", type="fake", schedule="15m")])
    defs = dd.build_definitions(settings)
    assert dagster is not None and defs is not None
