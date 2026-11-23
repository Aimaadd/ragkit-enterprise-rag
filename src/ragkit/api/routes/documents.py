"""Document access (ACL-checked, audited) and upload."""

from __future__ import annotations

import json
import os
from datetime import date, datetime
from typing import Annotated, Any
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from ragkit.api.auth import CurrentUser, split_groups
from ragkit.api.deps import PipelineDep, ServicesDep, StoreDep
from ragkit.api.routes._util import safe_audit
from ragkit.core.errors import IngestionError
from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import DocumentRecord, DocumentStatus, User
from ragkit.core.observability import get_logger

log = get_logger(__name__)
router = APIRouter(tags=["documents"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_CHUNK = 1024 * 1024


class DocumentOut(BaseModel):
    id: UUID
    title: str
    url: str | None = None
    version: str | None = None
    status: DocumentStatus
    source_system: str
    owner: str | None = None
    language: str | None = None
    mime_type: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    source_updated_at: datetime | None = None
    updated_at: datetime
    metadata: dict[str, Any] = {}
    acl: list[str] | None = None  # admins only
    connector: str | None = None  # admins only

    @classmethod
    def from_record(cls, record: DocumentRecord, *, admin: bool = False) -> DocumentOut:
        data = record.model_dump(
            include=set(cls.model_fields) - {"acl", "connector"}, exclude={"metadata"}
        )
        metadata = {k: v for k, v in record.metadata.items() if not k.startswith("_")}
        extra = {"acl": record.acl, "connector": record.connector} if admin else {}
        return cls(**data, metadata=metadata, **extra)


async def accessible_document(
    store: MetadataStore, document_id: UUID, user: User
) -> DocumentRecord:
    """Existence is never revealed: unknown, deleted and forbidden documents all give 404."""
    not_found = HTTPException(status_code=404, detail="Document introuvable")
    if not await store.can_access(document_id, user.principals()):
        raise not_found
    record = await store.get_document(document_id)
    if record is None or record.status == DocumentStatus.DELETED:
        raise not_found
    return record


@router.get("/documents/{document_id}", response_model=DocumentOut)
async def get_document(document_id: UUID, user: CurrentUser, store: StoreDep) -> DocumentOut:
    record = await accessible_document(store, document_id, user)
    await safe_audit(store, user.id, "document_view", [str(document_id)])
    return DocumentOut.from_record(record, admin=user.is_admin)


@router.get("/documents/{document_id}/raw")
async def download_document(
    document_id: UUID, user: CurrentUser, store: StoreDep, services: ServicesDep
) -> Response:
    record = await accessible_document(store, document_id, user)
    try:
        content = await services.objects.get(record.raw_object_key)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail="Document introuvable") from exc
    await safe_audit(store, user.id, "document_download", [str(document_id)])
    name = os.path.basename(str(record.metadata.get("filename") or record.title)) or "document"
    return Response(
        content,
        media_type=record.mime_type or "application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}",
            "X-Content-Type-Options": "nosniff",
        },
    )


async def _read_limited(file: UploadFile) -> bytes:
    data = bytearray()
    while chunk := await file.read(_CHUNK):
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Fichier trop volumineux (maximum {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo).",
            )
    return bytes(data)


@router.post("/documents", response_model=DocumentOut, status_code=201)
async def upload_document(
    user: CurrentUser,
    pipeline: PipelineDep,
    store: StoreDep,
    file: Annotated[UploadFile, File(description="Document à indexer")],
    title: Annotated[str | None, Form()] = None,
    acl: Annotated[str | None, Form(description="Principals séparés par des virgules (admin)")] = None,
    metadata: Annotated[str | None, Form(description="Objet JSON (admin)")] = None,
) -> DocumentOut:
    """Index a file. Without explicit ACL the document is private to the uploader."""
    requested_acl = split_groups(acl) if acl else None
    if (requested_acl or metadata) and not user.is_admin:
        raise HTTPException(
            status_code=403, detail="Seuls les administrateurs peuvent définir l'ACL ou les métadonnées."
        )
    extra: dict[str, Any] = {}
    if metadata:
        try:
            parsed = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="metadata doit être un objet JSON.") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=422, detail="metadata doit être un objet JSON.")
        extra = parsed

    filename = os.path.basename((file.filename or "").replace("\\", "/")) or "document"
    content = await _read_limited(file)
    if not content:
        raise HTTPException(status_code=422, detail="Fichier vide.")
    try:
        record = await pipeline.ingest_bytes(
            content=content,
            filename=filename,
            title=(title or "").strip() or None,
            acl=requested_acl or [f"user:{user.id}"],
            connector="upload",
            metadata={**extra, "uploaded_by": user.id, "filename": filename},
        )
    except IngestionError as exc:
        log.warning("Upload rejected (%s): %s", filename, exc)
        raise HTTPException(status_code=422, detail="Impossible d'indexer ce document.") from exc
    await safe_audit(store, user.id, "document_upload", [str(record.id)], filename=filename)
    return DocumentOut.from_record(record, admin=user.is_admin)
