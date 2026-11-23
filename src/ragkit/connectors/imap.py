"""IMAP mailbox connector (stdlib ``imaplib``, blocking calls run in threads)."""

from __future__ import annotations

import asyncio
import email
import email.policy
import imaplib
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import parseaddr, parsedate_to_datetime
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from ragkit.connectors._common import (
    DEFAULT_MIME,
    LocalConnector,
    decode_json_cursor,
    encode_json_cursor,
    guess_mime,
    parse_options,
    sha_prefix,
)
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, SourceDocument, utcnow
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class ImapOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str
    port: int = 993
    username: str
    password: str
    ssl: bool = True
    folders: list[str] = Field(default_factory=lambda: ["INBOX"], min_length=1)
    since_days: int = Field(365, ge=1)
    include_attachments: bool = True
    acl: list[str] | None = None  # default: ["user:<username>"]; [] -> config.default_acl
    max_message_mb: float = 25


def _imap_date(moment: datetime) -> str:
    # strftime('%b') is locale dependent; IMAP requires English month names
    return f"{moment.day:02d}-{_MONTHS[moment.month - 1]}-{moment.year}"


def _quote_folder(folder: str) -> str:
    return '"' + folder.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _attachments(msg: EmailMessage) -> Iterator[EmailMessage]:
    if not msg.is_multipart():
        return
    for part in msg.iter_parts():
        if part.get_content_type() == "message/rfc822":
            yield part  # type: ignore[misc]
        elif part.is_multipart():
            yield from _attachments(part)  # type: ignore[arg-type]
        elif part.get_filename() or part.get_content_disposition() == "attachment":
            yield part  # type: ignore[misc]


@register("connector", "imap")
class ImapConnector(LocalConnector):
    """Each message is a ``message/rfc822`` document; attachments are separate documents
    (``<folder>/<uid>#att-<n>``, ``metadata.parent`` = message source_id).

    Every sync lists the UIDs of the ``since_days`` window (cheap SEARCH) and yields SEEN
    for messages already ingested (attachment counts are kept in the cursor), so deletions
    and messages leaving the window are reconciled on each sync. The cursor is JSON:
    per folder ``uidvalidity``, ``last_uid`` and attachment counts. If a folder's
    UIDVALIDITY changes, it is fully re-fetched.
    """

    source_system = "imap"
    emits_deletes = False

    def __init__(self, config: ConnectorConfig):
        super().__init__(config)
        self.options = parse_options(ImapOptions, config)
        opts = self.options
        self._acl = list(opts.acl) if opts.acl is not None else [f"user:{opts.username}"]

    # ------------------------------------------------------------------ blocking IMAP

    def _connect(self) -> Any:
        opts = self.options
        try:
            conn = (
                imaplib.IMAP4_SSL(opts.host, opts.port)
                if opts.ssl
                else imaplib.IMAP4(opts.host, opts.port)
            )
            conn.login(opts.username, opts.password)
        except (imaplib.IMAP4.error, OSError) as exc:
            raise ConnectorError(
                f"cannot connect/login to imap://{opts.host}:{opts.port} as {opts.username}: {exc}"
            ) from exc
        return conn

    @staticmethod
    def _logout(conn: Any) -> None:
        try:
            conn.logout()
        except Exception:  # noqa: S110
            pass

    def _list_folder(self, conn: Any, folder: str) -> tuple[int, list[int]]:
        try:
            typ, _ = conn.select(_quote_folder(folder), readonly=True)
        except imaplib.IMAP4.error as exc:
            raise ConnectorError(f"cannot select IMAP folder {folder!r}: {exc}") from exc
        if typ != "OK":
            raise ConnectorError(f"cannot select IMAP folder {folder!r}")
        _, data = conn.response("UIDVALIDITY")
        uidvalidity = int(data[0]) if data and data[0] else 0
        since = _imap_date(utcnow() - timedelta(days=self.options.since_days))
        typ, found = conn.uid("SEARCH", None, "SINCE", since)
        if typ != "OK":
            raise ConnectorError(f"IMAP search failed in folder {folder!r}")
        uids = [int(u) for u in (found[0] or b"").split()]
        return uidvalidity, sorted(uids)

    def _load(self, conn: Any, folder: str, uidvalidity: int, uid: int) -> list[SourceDocument]:
        typ, data = conn.uid("FETCH", str(uid), "(BODY.PEEK[])")
        raw = next(
            (item[1] for item in data or [] if isinstance(item, tuple) and len(item) > 1), None
        )
        if typ != "OK" or raw is None:
            raise ConnectorError(f"cannot fetch UID {uid} in {folder!r}")
        if len(raw) > self.options.max_message_mb * 1024 * 1024:
            log.warning("Skipping %s/%s: larger than max_message_mb", folder, uid)
            return []
        return self._to_documents(raw, folder, uidvalidity, uid)

    # ------------------------------------------------------------------ conversion

    def _to_documents(
        self, raw: bytes, folder: str, uidvalidity: int, uid: int
    ) -> list[SourceDocument]:
        opts = self.options
        msg: Any = email.message_from_bytes(raw, policy=email.policy.default)
        source_id = f"{folder}/{uid}"
        subject = str(msg["Subject"] or "").strip() or "(sans objet)"
        sent: datetime | None = None
        if msg["Date"]:
            try:
                sent = parsedate_to_datetime(str(msg["Date"]))
            except (TypeError, ValueError):
                sent = None
        sender = parseaddr(str(msg["From"] or ""))[1] or None
        base_meta = {"folder": folder, "uid": uid, "uidvalidity": uidvalidity}
        attachments: list[SourceDocument] = []
        if opts.include_attachments:
            for index, part in enumerate(_attachments(msg), start=1):
                try:
                    attachments.append(self._attachment(part, index, source_id, base_meta, sent))
                except Exception as exc:
                    log.error("Cannot read attachment #%d of %s: %s", index, source_id, exc)
        main = SourceDocument(
            source_system=self.source_system,
            source_id=source_id,
            title=subject,
            content=raw,
            mime_type="message/rfc822",
            filename=f"{uid}.eml",
            url=f"imap://{opts.host}/{quote(folder, safe='')};UIDVALIDITY={uidvalidity};UID={uid}",
            version=sha_prefix(raw),
            owner=sender,
            acl=list(self._acl),
            source_updated_at=sent,
            metadata=self._merge_metadata(
                {
                    **base_meta,
                    "message_id": str(msg["Message-ID"] or "") or None,
                    "from": str(msg["From"] or "") or None,
                    "to": str(msg["To"] or "") or None,
                    "cc": str(msg["Cc"] or "") or None,
                    "subject": subject,
                    "attachments": len(attachments),
                }
            ),
        )
        return [main, *attachments]

    def _attachment(
        self,
        part: Any,
        index: int,
        parent_id: str,
        base_meta: dict[str, Any],
        sent: datetime | None,
    ) -> SourceDocument:
        if part.get_content_type() == "message/rfc822":
            inner = part.get_payload()
            content = inner[0].as_bytes() if inner else b""
            filename = part.get_filename() or f"attachment-{index}.eml"
            mime = "message/rfc822"
        else:
            content = part.get_payload(decode=True) or b""
            filename = part.get_filename() or f"attachment-{index}"
            mime = part.get_content_type()
            if mime == DEFAULT_MIME:
                mime = guess_mime(filename)
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{parent_id}#att-{index}",
            title=filename,
            content=content,
            mime_type=mime,
            filename=filename,
            version=sha_prefix(content),
            acl=list(self._acl),
            source_updated_at=sent,
            metadata=self._merge_metadata(
                {**base_meta, "parent": parent_id, "attachment_index": index}
            ),
        )

    # ------------------------------------------------------------------ connector API

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        previous: dict[str, Any] = decode_json_cursor(cursor).get("folders") or {}
        state: dict[str, Any] = {}
        conn = await asyncio.to_thread(self._connect)
        try:
            for folder in self.options.folders:
                uidvalidity, uids = await asyncio.to_thread(self._list_folder, conn, folder)
                prev = previous.get(folder) or {}
                if prev.get("uidvalidity") != uidvalidity:
                    if prev:
                        log.warning("UIDVALIDITY changed for %s, re-fetching the folder", folder)
                    prev = {}
                last_uid = int(prev.get("last_uid", 0))
                known_att: dict[str, int] = prev.get("att", {})
                att_counts: dict[str, int] = {}
                failed: list[int] = []
                for uid in uids:
                    source_id = f"{folder}/{uid}"
                    if uid <= last_uid:
                        yield self._seen(source_id)
                        count = int(known_att.get(str(uid), 0))
                        for n in range(1, count + 1):
                            yield self._seen(f"{source_id}#att-{n}")
                        if count:
                            att_counts[str(uid)] = count
                        continue
                    try:
                        documents = await asyncio.to_thread(
                            self._load, conn, folder, uidvalidity, uid
                        )
                    except Exception as exc:
                        log.error("Cannot ingest %s: %s", source_id, exc)
                        failed.append(uid)
                        continue
                    for document in documents:
                        yield self._upsert(document)
                    if len(documents) > 1:
                        att_counts[str(uid)] = len(documents) - 1
                new_last = max(uids, default=last_uid)
                if failed:
                    new_last = min(failed) - 1
                state[folder] = {
                    "uidvalidity": uidvalidity,
                    "last_uid": max(new_last, last_uid),
                    "att": att_counts,
                }
        finally:
            await asyncio.to_thread(self._logout, conn)
        self._next_cursor = encode_json_cursor({"v": 1, "folders": state})

    async def healthcheck(self) -> bool:
        def check() -> bool:
            conn = self._connect()
            try:
                typ, _ = conn.noop()
                return typ == "OK"
            finally:
                self._logout(conn)

        try:
            return await asyncio.to_thread(check)
        except Exception:
            return False
