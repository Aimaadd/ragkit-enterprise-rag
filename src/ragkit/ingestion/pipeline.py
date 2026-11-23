"""Ingestion pipeline: connector events -> parse -> clean -> chunk -> enrich -> embed -> index.

Public contract (see ``IngestionPipeline``): ``sync_connector``, ``sync_all``, ``process_event``,
``reindex``, ``ingest_bytes``, ``delete_document``. Every step is idempotent.

Write order for one document (indexes reference the ``chunks`` table of the metadata store):
``objects.put`` -> parse/clean/chunk/enrich/embed (no state change) -> ``metadata.upsert_document``
(``metadata['indexed']=False``) -> ``metadata.replace_chunks`` -> stale index rows removed ->
``vector_index.upsert`` + ``lexical_index.upsert`` -> ``metadata['indexed']=True`` -> previous
version marked OBSOLETE. A crash in between leaves ``indexed=False`` so the next sync re-processes
the document instead of treating it as unchanged.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import mimetypes
import os
import weakref
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from ragkit.core.errors import ConfigError, IngestionError
from ragkit.core.models import (
    PUBLIC_PRINCIPAL,
    Chunk,
    ConnectorEvent,
    DocumentRecord,
    DocumentStatus,
    EventKind,
    IndexedChunk,
    IngestionFailure,
    ParsedDocument,
    SourceDocument,
    SyncReport,
    utcnow,
)
from ragkit.core.observability import get_logger
from ragkit.ingestion.cleaning import clean_document
from ragkit.ingestion.dedupe import DuplicateIndex, Fingerprint, fingerprint
from ragkit.ingestion.enrichment import Enricher

if TYPE_CHECKING:
    from ragkit.app.container import Services

log = get_logger(__name__)

DOCUMENTS_TOPIC = "documents"
DEAD_LETTER_TOPIC = "dead-letter"
_INTERNAL_META = {"fingerprint", "indexed", "previous_versions", "ingestion", "cleaning"}


# --------------------------------------------------------------------------- queue payloads


def event_to_payload(event: ConnectorEvent) -> dict[str, Any]:
    """JSON-safe dict for the queue (document bytes are base64-encoded)."""
    payload = event.model_dump(mode="json", exclude={"document": {"content"}})
    if event.document is not None:
        payload["document"]["content"] = base64.b64encode(event.document.content).decode("ascii")
    return payload


def event_from_payload(payload: dict[str, Any]) -> ConnectorEvent:
    """Inverse of ``event_to_payload``; extra keys (dead-letter errors...) are ignored."""
    data = dict(payload)
    doc = data.get("document")
    if isinstance(doc, dict):
        doc = dict(doc)
        content = doc.get("content", "")
        doc["content"] = base64.b64decode(content) if isinstance(content, str) else content
        data["document"] = doc
    return ConnectorEvent.model_validate(data)


class _StageError(Exception):
    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(f"{stage}: {cause}")
        self.stage = stage
        self.cause = cause


@contextlib.contextmanager
def _stage(name: str) -> Iterator[None]:
    try:
        yield
    except _StageError:
        raise
    except Exception as exc:
        raise _StageError(name, exc) from exc


# --------------------------------------------------------------------------- pipeline


class IngestionPipeline:
    """Orchestrates ingestion on top of the configured ``Services``."""

    retry_backoff_s: float = 0.5  # base of the exponential backoff between attempts

    def __init__(self, services: Services) -> None:
        self.services = services
        self.settings = services.settings
        self.cfg = services.settings.ingestion
        self.enricher = Enricher(services)
        self._sem = asyncio.Semaphore(max(self.cfg.concurrency, 1))
        self._locks: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._dupes = DuplicateIndex(near=self.cfg.dedupe_near_duplicates)
        self._dupes_loaded = False
        self._dupes_lock = asyncio.Lock()

    # ------------------------------------------------------------------ helpers

    def _lock(self, source_system: str, source_id: str) -> asyncio.Lock:
        key = (source_system, source_id)
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock

    def _connector_cfg(self, name: str | None) -> Any | None:
        if not name:
            return None
        try:
            return self.settings.connector(name)
        except ConfigError:
            return None

    @staticmethod
    def _raw_key(source_system: str, source_id: str, sha: str) -> str:
        # Scoped per source id: identical bytes from two sources must not share a key,
        # otherwise deleting one document removes the raw object the other reindexes from.
        sid = hashlib.sha256(source_id.encode()).hexdigest()[:16]
        return f"raw/{source_system}/{sid}/{sha}"

    # ------------------------------------------------------------------ sync

    async def sync_all(self, *, full: bool = False) -> list[SyncReport]:
        """Sync every enabled connector, one after the other. Never raises for one connector."""
        reports: list[SyncReport] = []
        for name in list(self.services.connectors):
            try:
                reports.append(await self.sync_connector(name, full=full))
            except Exception as exc:
                log.exception("sync of connector %s crashed", name)
                reports.append(SyncReport(connector=name, errors=[f"fatal: {exc}"], finished_at=utcnow()))
        return reports

    async def sync_connector(
        self, name: str, *, full: bool = False, via_queue: bool = False
    ) -> SyncReport:
        """Run one connector. ``via_queue``: UPSERT/DELETE events are published to the
        ``documents`` topic instead of processed inline (the report then counts published events);
        ACL updates and reconciliation always run inline."""
        connector = self.services.connectors.get(name)
        if connector is None:
            raise ConfigError(
                f"Connector '{name}' is not enabled. Known: {sorted(self.services.connectors)}"
            )
        report = SyncReport(connector=name)
        cursor = None if full else await self.services.metadata.get_cursor(name)
        seen: set[str] = set()
        inflight: set[asyncio.Task[None]] = set()
        fatal = False
        max_inflight = max(self.cfg.concurrency, 1) * 2

        async def run(event: ConnectorEvent) -> None:
            try:
                if via_queue and event.kind in (EventKind.UPSERT, EventKind.DELETE):
                    await self.services.queue.publish(DOCUMENTS_TOPIC, event_to_payload(event))
                    outcome = "upserted" if event.kind is EventKind.UPSERT else "deleted"
                    error = None
                else:
                    outcome, error = await self._process(event)
            except Exception as exc:
                log.exception("event %s/%s crashed", name, event.source_id)
                outcome, error = "failed", str(exc)
            self._tally(report, event, outcome, error)

        async with self.services.tracer.span("ingestion.sync", connector=name, full=full) as span:
            try:
                try:
                    async for event in connector.sync(cursor):
                        if event.kind is not EventKind.DELETE:
                            seen.add(event.source_id)
                        if event.kind is EventKind.SEEN:
                            continue
                        if event.kind is EventKind.ACL_UPDATE:  # priority path: never queued
                            await run(event)
                            continue
                        while len(inflight) >= max_inflight:
                            await asyncio.wait(inflight, return_when=asyncio.FIRST_COMPLETED)
                        task = asyncio.create_task(run(event))
                        inflight.add(task)
                        task.add_done_callback(inflight.discard)
                except Exception as exc:
                    fatal = True
                    log.exception("connector %s failed", name)
                    report.errors.append(f"fatal: {exc}")
                if inflight:
                    await asyncio.gather(*inflight)
            except asyncio.CancelledError:
                for t in inflight:
                    t.cancel()
                raise

            # A full sync lists everything, so it also catches deletions a change feed
            # missed (expired delta token, 410 resync).
            if not fatal and (not connector.emits_deletes or cursor is None):
                await self._reconcile(name, seen, report)
            if not fatal:
                report.cursor = connector.next_cursor()
                await self.services.metadata.set_cursor(name, report.cursor)
            report.finished_at = utcnow()
            span.set(
                upserted=report.upserted, unchanged=report.unchanged, deleted=report.deleted,
                acl_updated=report.acl_updated, failed=report.failed, fatal=fatal,
            )
        log.info(
            "sync %s: %d upserted, %d unchanged, %d deleted, %d acl, %d failed",
            name, report.upserted, report.unchanged, report.deleted, report.acl_updated, report.failed,
        )
        return report

    @staticmethod
    def _tally(report: SyncReport, event: ConnectorEvent, outcome: str, error: str | None) -> None:
        if outcome == "failed":
            report.failed += 1
            if len(report.errors) < 50:
                report.errors.append(f"{event.source_id}: {error}")
        elif outcome in ("upserted", "unchanged", "deleted", "acl_updated"):
            setattr(report, outcome, getattr(report, outcome) + 1)

    async def _reconcile(self, connector: str, seen: set[str], report: SyncReport) -> None:
        """Connectors without delete events: drop documents whose source id was not listed."""
        existing = await self.services.metadata.list_source_ids(connector)
        for source_id, ids in existing.items():
            if source_id in seen:
                continue
            try:
                for document_id in ids:
                    await self.delete_document(document_id)
                report.deleted += 1
            except Exception as exc:
                log.exception("reconciliation delete of %s failed", source_id)
                report.failed += 1
                report.errors.append(f"{source_id}: delete: {exc}")

    # ------------------------------------------------------------------ events

    async def process_event(self, event: ConnectorEvent) -> str:
        """Handle one event with retries. Returns
        ``'upserted'|'unchanged'|'deleted'|'acl_updated'|'seen'|'failed'``."""
        return (await self._process(event))[0]

    async def _process(self, event: ConnectorEvent) -> tuple[str, str | None]:
        if event.kind is EventKind.SEEN:
            return "seen", None
        attempts = max(self.cfg.max_attempts, 1)
        stage, error = "upsert", None
        async with self.services.tracer.span(
            "ingestion.event", connector=event.connector, source_id=event.source_id, kind=event.kind.value
        ) as span:
            for attempt in range(1, attempts + 1):
                try:
                    outcome, _ = await self._dispatch(event)
                    span.set(outcome=outcome, attempt=attempt)
                    return outcome, None
                except _StageError as exc:
                    stage, error = exc.stage, exc.cause
                except Exception as exc:
                    stage, error = "upsert", exc
                log.warning(
                    "ingestion of %s/%s failed at %s (attempt %d/%d): %s",
                    event.connector, event.source_id, stage, attempt, attempts, error,
                )
                if attempt < attempts and self.retry_backoff_s > 0:
                    await asyncio.sleep(min(self.retry_backoff_s * 2 ** (attempt - 1), 30))
            message = f"{stage}: {type(error).__name__}: {error}"
            span.set(outcome="failed", stage=stage, error=message)
        await self._dead_letter(event, stage, message, attempts)
        return "failed", message

    async def _dead_letter(self, event: ConnectorEvent, stage: str, error: str, attempts: int) -> None:
        try:
            await self.services.metadata.record_failure(
                IngestionFailure(
                    connector=event.connector, source_id=event.source_id, stage=stage,
                    error=error[:2000], attempts=attempts,
                )
            )
        except Exception:
            log.exception("cannot record ingestion failure")
        try:
            await self.services.queue.publish(
                DEAD_LETTER_TOPIC,
                {**event_to_payload(event), "error": error[:2000], "stage": stage, "attempts": attempts},
            )
        except Exception:
            log.exception("cannot publish to the dead-letter topic")

    async def _dispatch(self, event: ConnectorEvent) -> tuple[str, DocumentRecord | None]:
        if event.kind is EventKind.UPSERT:
            return await self._upsert(event)
        if event.kind is EventKind.DELETE:
            return await self._delete_source(event.source_system, event.source_id)
        if event.kind is EventKind.ACL_UPDATE:
            return await self._acl_update(event)
        return "seen", None

    # ------------------------------------------------------------------ delete / acl

    async def delete_document(self, document_id: UUID) -> None:
        """Remove one document record (indexes, chunks, raw object)."""
        record = await self.services.metadata.get_document(document_id)
        if record is None:
            return
        async with self._lock(record.source_system, record.source_id):
            await self._purge(record)

    async def _purge(self, record: DocumentRecord, *, delete_raw: bool = True) -> None:
        s = self.services
        await asyncio.gather(
            s.vector_index.delete_document(record.id), s.lexical_index.delete_document(record.id)
        )
        await s.metadata.delete_document(record.id)
        self._dupes.remove(record.id)
        if delete_raw:
            latest = await s.metadata.get_document_by_source(record.source_system, record.source_id)
            if latest is None or latest.raw_object_key != record.raw_object_key:
                try:
                    await s.objects.delete(record.raw_object_key)
                except Exception as exc:
                    log.warning("cannot delete raw object %s: %s", record.raw_object_key, exc)

    async def _all_versions(self, source_system: str, source_id: str) -> list[DocumentRecord]:
        """Latest record + older versions (tracked in ``metadata['previous_versions']``)."""
        md = self.services.metadata
        latest = await md.get_document_by_source(source_system, source_id)
        if latest is None:
            return []
        records = [latest]
        for raw_id in latest.metadata.get("previous_versions", []):
            with contextlib.suppress(ValueError):
                rec = await md.get_document(UUID(str(raw_id)))
                if rec is not None and rec.id != latest.id:
                    records.append(rec)
        return records

    async def _delete_source(
        self, source_system: str, source_id: str
    ) -> tuple[str, DocumentRecord | None]:
        """Delete every version of a source document."""
        async with self._lock(source_system, source_id):
            records = await self._all_versions(source_system, source_id)
            for r in records:
                await self._purge(r, delete_raw=False)
            deleted = {r.id for r in records}
            rec = await self.services.metadata.get_document_by_source(source_system, source_id)
            while rec is not None and rec.id not in deleted and len(deleted) < 1000:
                deleted.add(rec.id)
                records.append(rec)
                await self._purge(rec, delete_raw=False)
                rec = await self.services.metadata.get_document_by_source(source_system, source_id)
            for key in {r.raw_object_key for r in records}:
                try:
                    await self.services.objects.delete(key)
                except Exception as exc:
                    log.warning("cannot delete raw object %s: %s", key, exc)
            return ("deleted" if deleted else "unchanged"), None

    async def _acl_update(self, event: ConnectorEvent) -> tuple[str, DocumentRecord | None]:
        if event.acl is None:
            return "unchanged", None
        cfg = self._connector_cfg(event.connector)
        acl = list(dict.fromkeys(event.acl)) or list(cfg.default_acl if cfg else [PUBLIC_PRINCIPAL])
        s = self.services
        changed = False
        async with self._lock(event.source_system, event.source_id):
            for rec in await self._all_versions(event.source_system, event.source_id):
                if set(rec.acl) == set(acl):
                    continue
                await s.metadata.set_acl(rec.id, acl)
                await asyncio.gather(
                    s.vector_index.update_document_access(rec.id, acl, rec.status),
                    s.lexical_index.update_document_access(rec.id, acl, rec.status),
                )
                changed = True
        return ("acl_updated" if changed else "unchanged"), None

    # ------------------------------------------------------------------ upsert

    async def ingest_bytes(
        self,
        *,
        content: bytes,
        filename: str,
        title: str | None = None,
        acl: list[str] | None = None,
        connector: str = "upload",
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        """Ingest a file directly (uploads, API). ``source_id`` is the filename; re-uploading a
        changed file replaces it. Empty ``acl`` falls back to the connector default (public)."""
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        doc = SourceDocument(
            source_system=connector, source_id=filename, title=title or "", content=content,
            mime_type=mime, filename=filename, acl=list(acl or []), metadata=dict(metadata or {}),
        )
        event = ConnectorEvent(
            kind=EventKind.UPSERT, connector=connector, source_system=connector,
            source_id=filename, document=doc,
        )
        try:
            _, record = await self._upsert(event)
        except _StageError as exc:
            raise IngestionError(str(exc)) from exc.cause
        if record is None:
            raise IngestionError(f"Document {filename} was not ingested")
        return record

    async def _upsert(self, event: ConnectorEvent) -> tuple[str, DocumentRecord | None]:
        doc = event.document
        if doc is None:
            raise IngestionError("UPSERT event without document")
        if doc.status is DocumentStatus.DELETED:
            return await self._delete_source(doc.source_system, doc.source_id)
        async with self._lock(doc.source_system, doc.source_id), self._sem:
            return await self._upsert_locked(event, doc)

    async def _upsert_locked(
        self, event: ConnectorEvent, doc: SourceDocument
    ) -> tuple[str, DocumentRecord | None]:
        s = self.services
        md = s.metadata
        cfg = self._connector_cfg(event.connector)
        acl = list(dict.fromkeys(doc.acl or (cfg.default_acl if cfg else [PUBLIC_PRINCIPAL])))
        sha = doc.content_hash()

        with _stage("fetch"):
            latest = await md.get_document_by_source(doc.source_system, doc.source_id)
            target = latest if latest is not None and latest.version == doc.version else None
            if target is None and doc.version is not None and latest is not None:
                target = await md.get_document_by_source(doc.source_system, doc.source_id, doc.version)

        if target is not None and target.content_hash == sha and target.metadata.get("indexed", True):
            if set(target.acl) == set(acl) and target.status == doc.status:
                return "unchanged", target
            updated = target.model_copy(update={"acl": acl, "status": doc.status, "updated_at": utcnow()})
            with _stage("upsert"):
                await md.upsert_document(updated)
                await asyncio.gather(
                    s.vector_index.update_document_access(updated.id, acl, doc.status),
                    s.lexical_index.update_document_access(updated.id, acl, doc.status),
                )
                await self._obsolete_previous(latest, updated)
            return "acl_updated", updated

        # new content (or new version): from here on, `target`/`latest` decide how to write
        replace_in_place = target
        if replace_in_place is None and not self.cfg.keep_versions:
            replace_in_place = latest
        previous = latest
        if replace_in_place is not None and latest is not None and latest.id == replace_in_place.id:
            previous = None
        key = self._raw_key(doc.source_system, doc.source_id, sha)
        with _stage("fetch"):
            await s.objects.put(key, doc.content, doc.mime_type)

        base_meta = {**cfg.metadata, **doc.metadata} if cfg else dict(doc.metadata)
        record = DocumentRecord(
            id=replace_in_place.id if replace_in_place else uuid4(),
            connector=event.connector,
            source_system=doc.source_system,
            source_id=doc.source_id,
            title=doc.title,
            url=doc.url,
            version=doc.version,
            status=doc.status,
            valid_from=doc.valid_from,
            valid_to=doc.valid_to,
            owner=doc.owner,
            language=doc.language,
            mime_type=doc.mime_type,
            content_hash=sha,
            raw_object_key=key,
            acl=acl,
            metadata=base_meta,
            source_updated_at=doc.source_updated_at,
        )
        base = replace_in_place or latest
        old_versions = [str(v) for v in base.metadata.get("previous_versions", [])] if base else []
        if previous is not None:
            old_versions = list(dict.fromkeys([str(previous.id), *old_versions]))
        if old_versions:
            record.metadata["previous_versions"] = old_versions

        parsed, chunks = await self._prepare(record, doc.content, doc.mime_type, doc.filename)
        with _stage("embed"):
            vectors = await self._embed(chunks)
        await self._load_duplicates()
        registered = self._register_fingerprint(record, parsed)
        try:
            await self._commit(record, chunks, vectors, replace=replace_in_place is not None)
            if previous is not None and doc.status is DocumentStatus.ACTIVE:
                with _stage("upsert"):
                    await self._obsolete_previous(previous, record)
        except BaseException:
            if registered and replace_in_place is None:
                self._dupes.remove(record.id)
            raise
        if (
            replace_in_place is not None
            and not self.cfg.keep_versions
            and replace_in_place.raw_object_key != key
        ):
            with contextlib.suppress(Exception):
                await s.objects.delete(replace_in_place.raw_object_key)
        return "upserted", record

    async def _obsolete_previous(self, previous: DocumentRecord | None, current: DocumentRecord) -> None:
        """Mark the superseded active version OBSOLETE (metadata + both indexes)."""
        if (
            previous is None
            or previous.id == current.id
            or previous.status is not DocumentStatus.ACTIVE
            or current.status is not DocumentStatus.ACTIVE
            or not self.cfg.keep_versions
        ):
            return
        s = self.services
        await s.metadata.set_document_status(previous.id, DocumentStatus.OBSOLETE)
        await asyncio.gather(
            s.vector_index.update_document_access(previous.id, previous.acl, DocumentStatus.OBSOLETE),
            s.lexical_index.update_document_access(previous.id, previous.acl, DocumentStatus.OBSOLETE),
        )
        self._dupes.remove(previous.id)

    # ------------------------------------------------------------------ stages

    async def _prepare(
        self, record: DocumentRecord, content: bytes, mime_type: str, filename: str | None
    ) -> tuple[ParsedDocument, list[Chunk]]:
        """parse -> clean -> chunk -> enrich. Mutates title/language/metadata of ``record``."""
        s = self.services
        tracer = s.tracer
        async with tracer.span("ingestion.parse", mime_type=mime_type):
            with _stage("parse"):
                parsed = await s.parser.parse(content, mime_type, filename)
        with _stage("clean"):
            parsed = await asyncio.to_thread(clean_document, parsed)
        record.title = (record.title or parsed.title or os.path.splitext(filename or "")[0]).strip() or record.source_id
        record.language = record.language or parsed.language
        extra = {k: v for k, v in parsed.metadata.items() if k not in _INTERNAL_META}
        record.metadata = {**extra, **record.metadata}
        if filename:
            record.metadata.setdefault("filename", filename)
        if parsed.page_count:
            record.metadata.setdefault("page_count", parsed.page_count)
        record.metadata["ingestion"] = {
            "chunker": getattr(type(s.chunker), "registry_name", type(s.chunker).__name__),
            "embedding_model": getattr(s.embedder, "model_name", None),
        }
        async with tracer.span("ingestion.chunk"):
            with _stage("chunk"):
                chunks = await s.chunker.chunk(record, parsed)
        if not chunks:
            record.metadata["empty"] = True
        async with tracer.span("ingestion.enrich_step"):
            try:
                chunks = await self.enricher.enrich(record, parsed, chunks)
            except Exception as exc:  # enrichment must never block ingestion
                log.warning("enrichment failed for %s: %s", record.source_id, exc)
        return parsed, chunks

    async def _embed(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        texts = [c.text_for_embedding() for c in chunks]
        size = max(self.cfg.embed_batch_size, 1)
        vectors: list[list[float]] = []
        async with self.services.tracer.span("ingestion.embed", chunks=len(texts)):
            for i in range(0, len(texts), size):
                vectors.extend(await self.services.embedder.embed_documents(texts[i : i + size]))
        if len(vectors) != len(texts):
            raise IngestionError(f"Embedder returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors

    def _register_fingerprint(self, record: DocumentRecord, parsed: ParsedDocument) -> bool:
        """Flag exact/near duplicates in ``metadata`` (they are still indexed)."""
        fp = fingerprint(parsed.markdown)
        group = (record.source_system, record.source_id)
        record.metadata["fingerprint"] = fp.to_dict()
        for k in ("duplicate_of", "duplicate_kind", "duplicate_distance"):
            record.metadata.pop(k, None)
        if record.status is not DocumentStatus.ACTIVE or not parsed.markdown.strip():
            return False
        match = self._dupes.find(fp, group)
        if match is not None:
            record.metadata["duplicate_of"] = str(match.document_id)
            record.metadata["duplicate_kind"] = match.kind
            record.metadata["duplicate_distance"] = match.distance
            log.info("document %s is a %s duplicate of %s", record.source_id, match.kind, match.document_id)
        self._dupes.add(record.id, fp, group)
        return True

    async def _load_duplicates(self) -> None:
        async with self._dupes_lock:
            if self._dupes_loaded:
                return
            offset, page = 0, 500
            while True:
                docs = await self.services.metadata.list_documents(
                    status=DocumentStatus.ACTIVE, limit=page, offset=offset
                )
                for d in docs:
                    fp = Fingerprint.from_dict(d.metadata.get("fingerprint") or {})
                    if fp is not None:
                        self._dupes.add(d.id, fp, (d.source_system, d.source_id))
                if len(docs) < page:
                    break
                offset += page
            self._dupes_loaded = True

    def _indexed_chunks(
        self, record: DocumentRecord, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> list[IndexedChunk]:
        doc_meta = {k: v for k, v in record.metadata.items() if k not in _INTERNAL_META}
        doc_meta.setdefault("connector", record.connector)
        model = getattr(self.services.embedder, "model_name", None)
        return [
            IndexedChunk(
                **c.model_dump(),
                embedding=list(v),
                embedding_model=model,
                acl=record.acl,
                status=record.status,
                source_system=record.source_system,
                language=record.language,
                title=record.title,
                url=record.url,
                version=record.version,
                valid_from=record.valid_from,
                valid_to=record.valid_to,
                doc_metadata=doc_meta,
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]

    async def _commit(
        self,
        record: DocumentRecord,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        replace: bool,
    ) -> None:
        s = self.services
        indexed = self._indexed_chunks(record, chunks, vectors)
        async with s.tracer.span("ingestion.upsert", chunks=len(indexed)):
            with _stage("upsert"):
                record.metadata["indexed"] = False
                record.updated_at = utcnow()
                await s.metadata.upsert_document(record)
                await s.metadata.replace_chunks(record.id, list(chunks))
                if replace:
                    await asyncio.gather(
                        s.vector_index.delete_document(record.id),
                        s.lexical_index.delete_document(record.id),
                    )
                if indexed:
                    await s.vector_index.upsert(indexed)
                    await s.lexical_index.upsert(indexed)
                record.metadata["indexed"] = True
                await s.metadata.upsert_document(record)

    # ------------------------------------------------------------------ reindex

    async def reindex(self, document_ids: Sequence[UUID] | None = None) -> int:
        """Rebuild chunks + embeddings of existing documents from their raw objects (new embedding
        model, chunker or enrichment settings). Returns the number of documents reindexed;
        failures are recorded and skipped."""
        md = self.services.metadata
        records: list[DocumentRecord] = []
        if document_ids is not None:
            for document_id in document_ids:
                if (rec := await md.get_document(document_id)) is not None:
                    records.append(rec)
        else:
            offset, page = 0, 200
            while True:
                docs = await md.list_documents(limit=page, offset=offset)
                records.extend(d for d in docs if d.status is not DocumentStatus.DELETED)
                if len(docs) < page:
                    break
                offset += page

        async def one(rec: DocumentRecord) -> bool:
            try:
                async with self._lock(rec.source_system, rec.source_id), self._sem:
                    await self._reindex_one(rec)
                return True
            except Exception as exc:
                stage = exc.stage if isinstance(exc, _StageError) else "embed"
                cause = exc.cause if isinstance(exc, _StageError) else exc
                log.warning("reindex of %s failed: %s", rec.id, cause)
                with contextlib.suppress(Exception):
                    await md.record_failure(
                        IngestionFailure(
                            connector=rec.connector or "reindex", source_id=rec.source_id,
                            stage=stage, error=f"reindex: {cause}"[:2000],
                        )
                    )
                return False

        async with self.services.tracer.span("ingestion.reindex", documents=len(records)):
            results = await asyncio.gather(*(one(r) for r in records))
        return sum(results)

    async def _reindex_one(self, rec: DocumentRecord) -> None:
        s = self.services
        with _stage("fetch"):
            raw = await s.objects.get(rec.raw_object_key)
            self.enricher.seed_cache(await s.metadata.get_document_chunks(rec.id))
        parsed, chunks = await self._prepare(
            rec, raw, rec.mime_type or "application/octet-stream", rec.metadata.get("filename")
        )
        with _stage("embed"):
            vectors = await self._embed(chunks)
        await self._load_duplicates()
        self._register_fingerprint(rec, parsed)
        await self._commit(rec, chunks, vectors, replace=True)
