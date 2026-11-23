"""In-test fakes for the services the API depends on (the real ones are built elsewhere)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from ragkit.api.app import create_app
from ragkit.core.config import ConnectorConfig, Settings
from ragkit.core.errors import AccessDeniedError
from ragkit.core.models import (
    AuditEvent,
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    Chunk,
    Citation,
    ConversationRecord,
    DocumentRecord,
    Feedback,
    IngestionFailure,
    MessageRecord,
    RetrievedChunk,
    SyncReport,
    User,
    utcnow,
)

DOC_PUBLIC = UUID("00000000-0000-0000-0000-0000000000a1")
DOC_PRIVATE = UUID("00000000-0000-0000-0000-0000000000b2")


class FakeMetadataStore:
    def __init__(self) -> None:
        self.documents: dict[UUID, DocumentRecord] = {}
        self.conversations: dict[UUID, ConversationRecord] = {}
        self.messages: dict[UUID, MessageRecord] = {}
        self.chunks: dict[UUID, Chunk] = {}
        self.feedback: list[tuple[str, Feedback]] = []
        self.audit_events: list[AuditEvent] = []
        self.failures: list[IngestionFailure] = []
        self.cursors: dict[str, str] = {}
        self.purged_before: datetime | None = None
        self.deleted_users: list[str] = []

    async def can_access(self, document_id: UUID, principals: list[str]) -> bool:
        doc = self.documents.get(document_id)
        return doc is not None and bool(set(doc.acl) & set(principals))

    async def get_document(self, document_id: UUID) -> DocumentRecord | None:
        return self.documents.get(document_id)

    async def get_chunks(self, chunk_ids) -> list[Chunk]:
        return [self.chunks[i] for i in chunk_ids if i in self.chunks]

    async def create_conversation(self, user_id: str, title: str | None = None) -> ConversationRecord:
        conv = ConversationRecord(user_id=user_id, title=title)
        self.conversations[conv.id] = conv
        return conv

    async def get_conversation(self, conversation_id: UUID) -> ConversationRecord | None:
        return self.conversations.get(conversation_id)

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        return [c for c in self.conversations.values() if c.user_id == user_id][:limit]

    async def add_message(self, message: MessageRecord) -> MessageRecord:
        self.messages[message.id] = message
        return message

    async def get_message(self, message_id: UUID) -> MessageRecord | None:
        return self.messages.get(message_id)

    async def get_messages(self, conversation_id: UUID) -> list[MessageRecord]:
        return [m for m in self.messages.values() if m.conversation_id == conversation_id]

    async def set_feedback(self, user_id: str, feedback: Feedback) -> None:
        self.feedback.append((user_id, feedback))

    async def delete_user_data(self, user_id: str) -> int:
        self.deleted_users.append(user_id)
        mine = [c.id for c in self.conversations.values() if c.user_id == user_id]
        for cid in mine:
            del self.conversations[cid]
        return len(mine)

    async def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        return self.conversations.pop(conversation_id, None) is not None

    async def purge_conversations(self, older_than: datetime) -> int:
        self.purged_before = older_than
        return 3

    async def audit(self, event: AuditEvent) -> None:
        self.audit_events.append(event)

    async def list_failures(self, connector: str | None = None, limit: int = 100):
        return [f for f in self.failures if connector in (None, f.connector)][:limit]

    async def get_cursor(self, connector: str) -> str | None:
        return self.cursors.get(connector)

    def actions(self) -> list[str]:
        return [e.action for e in self.audit_events]


class FakeObjects:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    async def get(self, key: str) -> bytes:
        if key not in self.data:
            raise FileNotFoundError(key)
        return self.data[key]


class FakeConnector:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy

    async def healthcheck(self) -> bool:
        return self.healthy


class FakeServices:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.metadata = FakeMetadataStore()
        self.objects = FakeObjects()
        self.connectors: dict[str, Any] = {"wiki": FakeConnector(True)}
        self.health_result: dict[str, bool] = {"Store": True, "Index": True}
        self.closed = False

    async def health(self) -> dict[str, bool]:
        return self.health_result

    async def aclose(self) -> None:
        self.closed = True


def make_chunk(doc_id: UUID = DOC_PUBLIC, title: str = "Politique RH") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        score=0.9,
        content="Vous avez droit à 25 jours de congés.",
        section_path="Congés > Annuels",
        title=title,
        version="2",
        source_system="wiki",
        dense_rank=1,
        lexical_rank=2,
        fused_score=0.03,
        rerank_score=0.88,
    )


class FakeRAG:
    """Records calls; behaviour switched by markers in the question."""

    def __init__(self, store: FakeMetadataStore) -> None:
        self.store = store
        self.calls: list[tuple[str, Any]] = []
        self.requests: list[ChatRequest] = []
        self.delay = 0.0

    def _citation(self) -> Citation:
        return Citation(
            index=1, chunk_id=uuid4(), document_id=DOC_PUBLIC, title="Politique RH", version="2",
            section_path="Congés > Annuels", url="https://wiki.example/rh", snippet="25 jours",
        )

    async def retrieve(self, question, user, *, history=(), source_systems=None, metadata_filters=None):
        self.calls.append(("retrieve", (question, user.id, source_systems, metadata_filters)))
        return SimpleNamespace(
            rewritten_question=f"reformulé: {question}",
            top=[make_chunk(), make_chunk(DOC_PRIVATE, "Autre")],
            candidates=[make_chunk() for _ in range(7)],
            below_threshold=False,
        )

    async def answer(self, request: ChatRequest, user: User) -> ChatResponse:
        self.calls.append(("answer", user.id))
        self.requests.append(request)
        if "interdit" in request.question:
            raise AccessDeniedError("foreign conversation")
        if "boom" in request.question:
            raise RuntimeError("secret internal detail /srv/app/db.py")
        return ChatResponse(
            answer="25 jours [1]", answered=True, citations=[self._citation()],
            model="fake-llm", tokens_in=10, tokens_out=5,
        )

    async def stream(self, request: ChatRequest, user: User) -> AsyncIterator[ChatStreamEvent]:
        """Mirrors the real RAGService contract: failures are `error` events, done = ChatResponse."""
        self.calls.append(("stream", user.id))
        self.requests.append(request)
        if "interdit" in request.question:
            yield ChatStreamEvent(event="error", data={"message": "no", "code": "access_denied"})
            return
        yield ChatStreamEvent(event="status", data={"stage": "retrieval"})
        if self.delay:
            await asyncio.sleep(self.delay)
        if "crash" in request.question:  # misbehaving implementation: raises instead of an event
            raise RuntimeError("secret internal detail /srv/app/db.py")
        if "boom" in request.question:
            yield ChatStreamEvent(
                event="error", data={"message": "Une erreur interne est survenue.", "code": "internal_error"}
            )
            return
        for tok in ("25 ", "jours ", "[1]"):
            yield ChatStreamEvent(event="token", data={"text": tok})
        citations = [self._citation()]
        yield ChatStreamEvent(event="citations", data=[c.model_dump(mode="json") for c in citations])
        response = ChatResponse(
            answer="25 jours [1]", answered=True, citations=citations, model="fake-llm",
            tokens_in=10, tokens_out=5, conversation_id=uuid4(), message_id=uuid4(),
        )
        yield ChatStreamEvent(event="done", data=response.model_dump(mode="json"))


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.fail = False
        self.gate: asyncio.Event | None = None

    async def sync_connector(self, name, *, full=False, via_queue=False):
        self.calls.append(("sync_connector", (name, full, via_queue)))
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("sync exploded")
        return SyncReport(connector=name, upserted=2)

    async def sync_all(self, *, full=False):
        self.calls.append(("sync_all", full))
        return [SyncReport(connector="wiki", upserted=1)]

    async def reindex(self, document_ids=None):
        self.calls.append(("reindex", document_ids))
        return 42

    async def ingest_bytes(self, *, content, filename, title=None, acl=None, connector="upload", metadata=None):
        self.calls.append(("ingest_bytes", {"filename": filename, "acl": acl, "metadata": metadata}))
        return DocumentRecord(
            source_system="upload", source_id=filename, title=title or filename,
            content_hash="h", raw_object_key=f"raw/{filename}", acl=acl or [], connector=connector,
            metadata=metadata or {},
        )

    async def delete_document(self, document_id) -> None:
        self.calls.append(("delete_document", document_id))


@pytest.fixture
def settings() -> Settings:
    s = Settings()
    s.api.rate_limit_per_minute = 100
    s.api.max_question_chars = 200
    s.api.cors_origins = ["http://localhost:3000"]
    s.connectors = [
        ConnectorConfig(name="wiki", type="filesystem", schedule="15m"),
        ConnectorConfig(name="off", type="filesystem", enabled=False),
    ]
    return s


@pytest.fixture
def services(settings: Settings) -> FakeServices:
    svc = FakeServices(settings)
    svc.metadata.documents[DOC_PUBLIC] = DocumentRecord(
        id=DOC_PUBLIC, source_system="wiki", source_id="rh", title="Politique RH", content_hash="x",
        raw_object_key="raw/rh.txt", acl=["public"], owner="rh@corp.com", mime_type="text/plain",
        connector="wiki", metadata={"filename": "rh.txt"},
    )
    svc.metadata.documents[DOC_PRIVATE] = DocumentRecord(
        id=DOC_PRIVATE, source_system="wiki", source_id="fin", title="Budget", content_hash="y",
        raw_object_key="raw/fin.txt", acl=["finance"], owner="cfo@corp.com", mime_type="text/plain",
    )
    svc.objects.data["raw/rh.txt"] = b"contenu RH"
    svc.objects.data["raw/fin.txt"] = b"contenu finance"
    return svc


@pytest.fixture
def rag(services: FakeServices) -> FakeRAG:
    return FakeRAG(services.metadata)


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def app(settings, services, rag, pipeline):
    return create_app(settings, services=services, rag=rag, pipeline=pipeline)


@pytest.fixture
def make_client() -> Callable[..., httpx.AsyncClient]:
    def factory(app, **kwargs: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", **kwargs
        )

    return factory


@pytest.fixture
async def client(app, make_client):
    async with make_client(app) as c:
        yield c


@pytest.fixture
def hdr() -> SimpleNamespace:
    return SimpleNamespace(
        admin={"X-Dev-User": "root@corp.com", "X-Dev-Groups": "public,rag-admins"},
        alice={"X-Dev-User": "alice@corp.com", "X-Dev-Groups": "public,rh"},
        bob={"X-Dev-User": "bob@corp.com", "X-Dev-Groups": "public,finance"},
    )


@pytest.fixture
def doc_ids() -> SimpleNamespace:
    return SimpleNamespace(public=DOC_PUBLIC, private=DOC_PRIVATE)


async def _seed_conversation(
    store: FakeMetadataStore, user_id: str, *, with_citation: bool = True
) -> tuple[ConversationRecord, MessageRecord]:
    conv = await store.create_conversation(user_id, "Congés")
    await store.add_message(MessageRecord(conversation_id=conv.id, role="user", content="Combien ?"))
    citations = (
        [
            Citation(
                index=1, chunk_id=uuid4(), document_id=DOC_PUBLIC, title="Politique RH",
                section_path="Congés",
            )
        ]
        if with_citation
        else []
    )
    msg = await store.add_message(
        MessageRecord(
            conversation_id=conv.id, role="assistant", content="25 jours [1]", citations=citations,
            created_at=utcnow() + timedelta(seconds=1),
        )
    )
    return conv, msg


@pytest.fixture
def seed_conversation():
    return _seed_conversation
