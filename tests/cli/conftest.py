"""CLI test harness: fake services and fake sibling modules injected through sys.modules."""

from __future__ import annotations

import sys
import types
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from ragkit.core.config import Settings, load_settings
from ragkit.core.models import (
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    Citation,
    DocumentRecord,
    RetrievedChunk,
    SyncReport,
)

CONFIG_YAML = """\
profile: test
llm:
  type: extractive
  options: { api_key: sk-very-secret, max_tokens: 99 }
metadata_store:
  type: memory
  options: { dsn: "postgresql://rag:hunter2@db:5432/rag" }
auth:
  dev_user: tester@corp.com
  dev_groups: [public, rag-admins]
evaluation:
  thresholds: { recall_at_k: 0.8 }
connectors:
  - name: wiki
    type: filesystem
    schedule: 15m
  - name: disabled
    type: filesystem
    enabled: false
"""


class FakeMeta:
    def __init__(self) -> None:
        self.migrated = 0
        self.purged_before = None
        self.erased: list[str] = []
        self.audits: list[Any] = []

    async def migrate(self) -> None:
        self.migrated += 1

    async def purge_conversations(self, older_than) -> int:
        self.purged_before = older_than
        return 4

    async def delete_user_data(self, user_id: str) -> int:
        self.erased.append(user_id)
        return 7

    async def audit(self, event) -> None:
        self.audits.append(event)


class FakeConnector:
    def __init__(self, ok: bool) -> None:
        self.ok = ok

    async def healthcheck(self) -> bool:
        return self.ok


class FakeServices:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.metadata = FakeMeta()
        self.connectors = {"wiki": FakeConnector(True)}
        self.closed = False
        self.with_connectors: bool | None = None

    async def aclose(self) -> None:
        self.closed = True


class Recorder:
    """Shared by the fake sibling modules; tests assert on it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.users: list[Any] = []
        self.stream_events: list[ChatStreamEvent] | None = None
        self.fail_upload: set[str] = set()
        self.eval_metrics = {"recall_at_k": 0.9}
        self.worker_stop_seen = False


def citation() -> Citation:
    return Citation(
        index=1, chunk_id=uuid4(), document_id=uuid4(), title="Politique RH", version="3",
        section_path="Congés > Annuels", page=4, url="https://wiki/rh",
    )


def default_stream() -> list[ChatStreamEvent]:
    c = citation()
    final = ChatResponse(answer="25 jours [1]", answered=True, citations=[c])
    return [
        ChatStreamEvent(event="status", data={"stage": "retrieval"}),
        ChatStreamEvent(event="token", data={"text": "25 jours "}),
        ChatStreamEvent(event="token", data={"text": "[1]"}),
        ChatStreamEvent(event="citations", data=[c.model_dump(mode="json")]),
        ChatStreamEvent(event="done", data=final.model_dump(mode="json")),
    ]


@pytest.fixture
def rec() -> Recorder:
    return Recorder()


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "ragkit.yaml"
    path.write_text(CONFIG_YAML)
    monkeypatch.chdir(tmp_path)
    from ragkit.cli import _runtime

    for console in (_runtime.console, _runtime.err_console):  # width is read at construction
        monkeypatch.setattr(console, "_width", 220)
        monkeypatch.setattr(console, "_height", 50)
    monkeypatch.delenv("RAGKIT_CONFIG", raising=False)
    return path


@pytest.fixture
def services_box(cfg: Path, monkeypatch) -> SimpleNamespace:
    """Patches build_services; ``box.last`` is the most recent FakeServices."""
    box = SimpleNamespace(last=None, error=None, connector_ok=True)

    async def fake_build(settings: Settings, with_connectors: bool = True):
        if box.error:
            raise box.error
        svc = FakeServices(settings)
        svc.with_connectors = with_connectors
        svc.connectors["wiki"].ok = box.connector_ok
        box.last = svc
        return svc

    monkeypatch.setattr("ragkit.app.container.build_services", fake_build)
    return box


@pytest.fixture
def fake_modules(rec: Recorder, monkeypatch) -> Recorder:
    class RAGService:
        def __init__(self, services) -> None:
            self.services = services

        async def retrieve(self, question, user, *, history=(), source_systems=None, metadata_filters=None):
            rec.calls.append(("retrieve", question))
            rec.users.append(user)
            chunk = RetrievedChunk(
                chunk_id=uuid4(), document_id=uuid4(), score=0.8, content="x", title="Politique RH",
                section_path="Congés", dense_rank=2, lexical_rank=1, fused_score=0.0312, rerank_score=0.912,
            )
            return SimpleNamespace(
                rewritten_question="question réécrite", top=[chunk], candidates=[chunk, chunk, chunk],
                below_threshold=False,
            )

        async def answer(self, request: ChatRequest, user) -> ChatResponse:
            rec.calls.append(("answer", request.question))
            rec.users.append(user)
            return ChatResponse(answer="25 jours [1]", answered=True, citations=[citation()])

        async def stream(self, request: ChatRequest, user) -> AsyncIterator[ChatStreamEvent]:
            rec.calls.append(("stream", request.question))
            rec.users.append(user)
            for event in rec.stream_events or default_stream():
                yield event

    class IngestionPipeline:
        def __init__(self, services) -> None:
            self.services = services

        async def sync_connector(self, name, *, full=False, via_queue=False):
            rec.calls.append(("sync_connector", (name, full, via_queue)))
            return SyncReport(connector=name, upserted=3, unchanged=1, cursor="c-1", errors=["boom [x]"], failed=1)

        async def sync_all(self, *, full=False):
            rec.calls.append(("sync_all", full))
            return [SyncReport(connector="wiki", upserted=5)]

        async def reindex(self, document_ids=None):
            rec.calls.append(("reindex", document_ids))
            return 12

        async def ingest_bytes(self, *, content, filename, title=None, acl=None, connector="upload", metadata=None):
            rec.calls.append(("ingest_bytes", (filename, content, title, acl)))
            if filename in rec.fail_upload:
                raise RuntimeError("parse error")
            return DocumentRecord(
                source_system="upload", source_id=filename, title=title or filename,
                content_hash="h", raw_object_key="k",
            )

    async def run_worker(services, pipeline, *, topic="documents", stop_event=None):
        rec.calls.append(("run_worker", topic))
        rec.worker_stop_seen = stop_event is not None and not stop_event.is_set()

    async def run_scheduler(services, pipeline, *, stop_event=None):
        rec.calls.append(("run_scheduler", None))
        rec.worker_stop_seen = stop_event is not None

    class Report:
        def __init__(self, metrics: dict[str, float]) -> None:
            self.metrics = metrics

        def passed(self, thresholds: dict[str, float]) -> bool:
            return all(self.metrics.get(k, 0) >= v for k, v in thresholds.items())

        def to_markdown(self) -> str:
            return f"# Rapport\n\n- recall_at_k: {self.metrics.get('recall_at_k')}"

    async def run_evaluation(services, dataset_path, *, with_generation=True, k=None, report_path=None):
        rec.calls.append(("run_evaluation", (str(dataset_path), with_generation, k, report_path)))
        return Report(rec.eval_metrics)

    def module(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    module("ragkit.generation.service", RAGService=RAGService)
    module("ragkit.ingestion.pipeline", IngestionPipeline=IngestionPipeline)
    module("ragkit.ingestion.worker", run_worker=run_worker)
    module("ragkit.ingestion.scheduler", run_scheduler=run_scheduler)
    module("ragkit.evaluation.runner", run_evaluation=run_evaluation)
    return rec


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def settings_from_cfg(cfg: Path) -> Settings:
    return load_settings(cfg)
