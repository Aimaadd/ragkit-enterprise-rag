"""RFC 822 email parser: headers -> metadata, body without quoted replies and signatures."""

from __future__ import annotations

import email as _email
import email.policy
import re
from typing import Any

from ragkit.core.errors import IngestionError
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import blocks_to_markdown, build_parsed, parse_markdown

_REPLY_LINE = [
    re.compile(r"^On .{5,250}wrote:\s*$", re.I),
    re.compile(r"^Le .{5,250}(?:a écrit|écrit)\s*:\s*$", re.I),
    re.compile(
        r"^-{2,}\s*(?:Original Message|Message d.origine|Message original|Forwarded message|"
        r"Message transféré)\b.*$",
        re.I,
    ),
    re.compile(r"^_{8,}\s*$"),
]
_HEADER_BLOCK = re.compile(r"^\**\s*(?:De|From)\s*:", re.I)
_HEADER_FOLLOW = re.compile(r"^\**\s*(?:Envoy|Sent|Date|À|A :|To|Objet|Subject|Cc)", re.I)
_SIGN_OFF = re.compile(
    r"^(?:Cordialement|Bien cordialement|Très cordialement|Bien à vous|Cdlt|Bonne journée|"
    r"Best regards|Kind regards|Regards|Sincerely|Best|Thanks|Thank you)\s*[,.!]*\s*$",
    re.I,
)
_MOBILE = re.compile(r"^(?:Envoyé de mon|Sent from my|Get Outlook for)\b", re.I)


def strip_quotes_and_signature(text: str) -> str:
    """Remove quoted replies ('> ...', 'On ... wrote:', Outlook headers) and signatures."""
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(">"):
            continue
        if stripped in ("--", "-- ", "—") or line == "-- ":
            break
        joined = f"{stripped} {lines[i + 1].strip()}" if i + 1 < len(lines) else stripped
        if any(p.match(stripped) or p.match(joined) for p in _REPLY_LINE):
            break
        if _HEADER_BLOCK.match(stripped) and any(
            _HEADER_FOLLOW.match(x.strip()) for x in lines[i + 1 : i + 5]
        ):
            break
        if _SIGN_OFF.match(stripped) and sum(1 for x in lines[i + 1 :] if x.strip()) <= 8:
            break
        if _MOBILE.match(stripped):
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    from ragkit.ingestion.parsers.html import html_to_blocks

    soup = BeautifulSoup(html, "html.parser")
    for q in soup.find_all("blockquote"):
        q.decompose()
    return blocks_to_markdown(html_to_blocks(soup.find("body") or soup))


def _addresses(msg: Any, name: str) -> str:
    value = msg.get(name)
    return str(value).strip() if value else ""


@register("parser", "email", "eml")
class EmailParser(ThreadedParser):
    mime_types = ("message/rfc822",)
    extensions = (".eml",)

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        try:
            msg = _email.message_from_bytes(content, policy=email.policy.default)
        except Exception as exc:
            raise IngestionError(f"Cannot read email: {exc}") from exc

        body_part = msg.get_body(preferencelist=("plain", "html"))
        body = ""
        if body_part is not None:
            raw = body_part.get_content()
            body = _html_to_text(raw) if body_part.get_content_type() == "text/html" else raw
        body = strip_quotes_and_signature(body)

        subject = _addresses(msg, "subject") or "(sans objet)"
        sent: str | None = None
        try:
            date_hdr = msg["date"]
            sent = date_hdr.datetime.isoformat() if date_hdr is not None else None
        except Exception:
            sent = str(msg.get("date") or "") or None
        attachments = [p.get_filename() for p in msg.iter_attachments() if p.get_filename()]
        meta = {
            "from": _addresses(msg, "from"),
            "to": _addresses(msg, "to"),
            "cc": _addresses(msg, "cc"),
            "subject": subject,
            "date": sent,
            "message_id": _addresses(msg, "message-id"),
            "attachments": attachments,
        }
        header = "\n".join(
            f"{label} : {value}"
            for label, value in (("De", meta["from"]), ("À", meta["to"]), ("Date", sent or ""))
            if value
        )
        blocks: list[Block] = []
        if header:
            blocks.append(Block(type=BlockType.PARAGRAPH, text=header))
        blocks.extend(parse_markdown(body))
        lang = str(msg.get("content-language") or "")[:2].lower() or None
        return build_parsed(blocks, title=subject, language=lang, metadata={"email": meta})
