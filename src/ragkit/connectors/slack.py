"""Slack connector (bot token): channel threads or channel-day digests as markdown documents.

Every sync lists the channel history over the ``since_days`` window (cheap: top-level messages only)
and compares each thread's last activity (``ts`` / ``latest_reply`` / ``edited``) with the
per-channel cursor: changed threads are UPSERT (replies fetched only for those), the others are
SEEN, so ``emits_deletes`` stays False and the pipeline reconciles deletions itself.

Limitations: a document disappears from the index when its thread leaves the window (rolling
retention) or when its root message is deleted; deleted replies/messages inside an unchanged
thread are only noticed on a full sync. Slack rate limits (Tier 3, and far lower for
non-Marketplace apps) are handled through ``Retry-After``; tune ``rate_limit_per_sec``/``page_size``.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragkit.connectors._common import (
    LocalConnector,
    decode_json_cursor,
    encode_json_cursor,
    parse_options,
)
from ragkit.connectors._http import HttpClient, raise_for_status
from ragkit.connectors._markdown import MarkdownDoc
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

_CHANNEL_ID_RE = re.compile(r"^[CGD][A-Z0-9]{8,}$")
_USER_MENTION_RE = re.compile(r"<@([UW][A-Z0-9]+)(?:\|[^>]*)?>")
_ANGLE_RE = re.compile(r"<([^<>]+)>")
_BOLD_RE = re.compile(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])")
# Channel-level problems we log and skip; anything else (auth, scopes, HTTP) aborts the sync.
_CHANNEL_ERRORS = {"channel_not_found", "not_in_channel", "is_archived", "access_denied"}
_NOISE_SUBTYPES = [
    "channel_join", "channel_leave", "channel_topic", "channel_purpose", "channel_name",
    "channel_archive", "channel_unarchive", "group_join", "group_leave", "pinned_item",
    "tombstone",
]  # fmt: skip


class SlackOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    channels: list[str] = Field(min_length=1)  # ids (C0123...) or names (#general)
    include_threads: bool = True
    since_days: int = Field(90, ge=1)
    min_thread_replies: int = Field(0, ge=0)  # group_by=thread only
    group_by: Literal["thread", "day"] = "thread"
    public_channel_principal: str = "public"
    channel_acl: dict[str, list[str]] = Field(default_factory=dict)  # id | name -> principals
    workspace_url: str | None = None  # permalinks; default from auth.test
    timezone: str = "UTC"  # day boundaries for group_by=day
    skip_subtypes: list[str] = Field(default_factory=lambda: list(_NOISE_SUBTYPES))
    include_bots: bool = True
    max_replies: int = Field(500, ge=1)
    page_size: int = Field(200, ge=1, le=1000)
    base_url: str = "https://slack.com/api"
    rate_limit_per_sec: float | None = None
    verify_ssl: bool = True

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone '{v}'") from exc
        return v


class SlackError(ConnectorError):
    """``ok: false`` answer from the Slack Web API."""

    def __init__(self, method: str, code: str):
        super().__init__(f"Slack {method} failed: {code}")
        self.code = code


class _Channel:
    def __init__(self, info: dict[str, Any]):
        self.id = str(info["id"])
        self.name = str(info.get("name") or info["id"])
        self.private = bool(info.get("is_private") or info.get("is_group") or info.get("is_mpim"))


@register("connector", "slack")
class SlackConnector(LocalConnector):
    """Slack threads / daily digests as documents."""

    source_system: ClassVar[str] = "slack"
    emits_deletes: ClassVar[bool] = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(SlackOptions, config)
        self._http = HttpClient(
            self.opts.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {self.opts.token}"},
            rate_limit_per_sec=self.opts.rate_limit_per_sec,
            verify=self.opts.verify_ssl,
            transport=transport,
        )
        self._tz = ZoneInfo(self.opts.timezone)
        self._users: dict[str, str] = {}
        self._workspace_url = (self.opts.workspace_url or "").rstrip("/")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def healthcheck(self) -> bool:
        try:
            await self._call("auth.test")
        except ConnectorError:
            return False
        return True

    # ------------------------------------------------------------------ API

    async def _call(self, method: str, **params: Any) -> dict[str, Any]:
        resp = await self._http.get(
            f"/{method}", params={k: v for k, v in params.items() if v is not None}
        )
        raise_for_status(resp)
        data = resp.json()
        if not data.get("ok"):
            raise SlackError(method, str(data.get("error", "unknown_error")))
        return data

    async def _pages(self, method: str, key: str, **params: Any) -> AsyncIterator[dict[str, Any]]:
        cursor: str | None = None
        while True:
            data = await self._call(method, cursor=cursor, **params)
            for item in data.get(key) or []:
                yield item
            cursor = (data.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                return

    async def _resolve_channels(self) -> list[_Channel]:
        listed: list[dict[str, Any]] | None = None
        out: list[_Channel] = []
        for ref in self.opts.channels:
            try:
                if _CHANNEL_ID_RE.match(ref):
                    info = (await self._call("conversations.info", channel=ref))["channel"]
                else:
                    if listed is None:
                        listed = [
                            c
                            async for c in self._pages(
                                "conversations.list",
                                "channels",
                                types="public_channel,private_channel",
                                exclude_archived="true",
                                limit=1000,
                            )
                        ]
                    name = ref.lstrip("#").lower()
                    info = next(
                        (c for c in listed if name in (c.get("name"), c.get("name_normalized"))),
                        None,
                    )  # type: ignore[assignment]
                    if info is None:
                        log.error("slack %s: channel '%s' not found / bot not a member", self.name, ref)
                        continue
            except SlackError as exc:
                if exc.code not in _CHANNEL_ERRORS:
                    raise
                log.error("slack %s: channel %s unavailable: %s", self.name, ref, exc)
                continue
            if info.get("is_im"):
                log.error("slack %s: direct messages are never indexed (%s)", self.name, ref)
                continue
            out.append(_Channel(info))
        if not out:
            raise ConnectorError(f"Slack connector '{self.name}': none of the channels is accessible")
        return out

    async def _user_name(self, user_id: str) -> str:
        if user_id not in self._users:
            try:
                user = (await self._call("users.info", user=user_id))["user"]
            except ConnectorError as exc:
                log.warning("slack %s: cannot resolve user %s: %s", self.name, user_id, exc)
                return user_id
            profile = user.get("profile") or {}
            self._users[user_id] = (
                user.get("real_name")
                or profile.get("real_name")
                or profile.get("display_name")
                or user.get("name")
                or user_id
            )
        return self._users[user_id]

    # ------------------------------------------------------------------ sync

    def _signature(self) -> dict[str, Any]:
        o = self.opts
        return {
            "g": o.group_by, "d": o.since_days, "m": o.min_thread_replies,
            "t": o.include_threads, "z": o.timezone,
        }  # fmt: skip

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        auth = await self._call("auth.test")  # fatal on bad credentials
        if not self._workspace_url:
            self._workspace_url = str(auth.get("url") or "").rstrip("/")
        state = decode_json_cursor(cursor)
        # options that change document identity/grouping invalidate the cursor -> full sync
        known = (state.get("channels") or {}) if state.get("sig") == self._signature() else {}
        oldest = time.time() - self.opts.since_days * 86400
        next_channels: dict[str, str] = {}

        for chan in await self._resolve_channels():
            try:
                messages = [
                    m
                    async for m in self._pages(
                        "conversations.history",
                        "messages",
                        channel=chan.id,
                        oldest=f"{oldest:.6f}",
                        limit=self.opts.page_size,
                    )
                ]
            except SlackError as exc:
                if exc.code not in _CHANNEL_ERRORS:
                    raise
                log.error("slack %s: channel %s skipped: %s", self.name, chan.name, exc)
                continue
            last = float(known[chan.id]) if known.get(chan.id) else None
            latest = last or 0.0
            floor: float | None = None
            async for event, activity, ok in self._channel_events(chan, messages, last):
                if ok:
                    latest = max(latest, activity)
                elif floor is None or activity < floor:
                    floor = activity
                yield event
            if floor is not None:  # something failed: retry from just before it next time
                latest = min(latest, floor - 0.000001) if latest else floor - 0.000001
            if latest:
                next_channels[chan.id] = f"{latest:.6f}"
        self._next_cursor = encode_json_cursor({"sig": self._signature(), "channels": next_channels})

    def _roots(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        skip = set(self.opts.skip_subtypes)
        roots = []
        for m in messages:
            if m.get("subtype") in skip or not m.get("ts"):
                continue
            if m.get("thread_ts") and m["thread_ts"] != m["ts"]:
                continue  # a reply (e.g. broadcast): belongs to its thread
            if not self.opts.include_bots and (m.get("bot_id") or m.get("subtype") == "bot_message"):
                continue
            roots.append(m)
        roots.sort(key=lambda m: float(m["ts"]))
        return roots

    @staticmethod
    def _activity(m: dict[str, Any]) -> float:
        return max(
            float(m["ts"]),
            float(m.get("latest_reply") or 0),
            float((m.get("edited") or {}).get("ts") or 0),
        )

    async def _channel_events(
        self, chan: _Channel, messages: list[dict[str, Any]], last: float | None
    ) -> AsyncIterator[tuple[ConnectorEvent, float, bool]]:
        """Yields (event, activity, ok). ``ok`` False = the document failed (SEEN emitted)."""
        roots = self._roots(messages)
        groups: list[tuple[str, list[dict[str, Any]]]]
        if self.opts.group_by == "thread":
            groups = [
                (str(m["ts"]), [m])
                for m in roots
                if int(m.get("reply_count") or 0) >= self.opts.min_thread_replies
            ]
        else:
            by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for m in roots:
                day = datetime.fromtimestamp(float(m["ts"]), self._tz).date().isoformat()
                by_day[day].append(m)
            groups = sorted(by_day.items())

        for key, members in groups:
            source_id = f"{chan.id}:{key}"
            activity = max(self._activity(m) for m in members)
            if last is not None and activity <= last:
                yield self._seen(source_id), activity, True
                continue
            try:
                doc = await self._document(chan, key, members, activity)
            except Exception as exc:
                log.error("slack %s: skipping %s: %s", self.name, source_id, exc)
                yield self._seen(source_id), activity, False
            else:
                yield self._upsert(doc), activity, True

    # ------------------------------------------------------------------ documents

    def _acl(self, chan: _Channel) -> list[str]:
        for key in (chan.id, chan.name, f"#{chan.name}"):
            if key in self.opts.channel_acl:
                return list(self.opts.channel_acl[key])
        if chan.private:
            return [f"slack-channel:{chan.id}"]
        return [self.opts.public_channel_principal]

    async def _replies(self, chan: _Channel, root: dict[str, Any]) -> list[dict[str, Any]]:
        if not self.opts.include_threads or not int(root.get("reply_count") or 0):
            return []
        replies: list[dict[str, Any]] = []
        skip = set(self.opts.skip_subtypes)
        async for m in self._pages(
            "conversations.replies", "messages", channel=chan.id, ts=root["ts"], limit=200
        ):
            if m.get("ts") == root["ts"] or m.get("subtype") in skip:
                continue
            replies.append(m)
            if len(replies) >= self.opts.max_replies:
                break
        return replies

    async def _author(self, m: dict[str, Any]) -> str:
        if m.get("user"):
            return await self._user_name(str(m["user"]))
        return str(m.get("username") or (m.get("bot_profile") or {}).get("name") or "bot")

    async def _text(self, m: dict[str, Any]) -> str:
        text = str(m.get("text") or "")
        if not text.strip():
            text = "\n".join(
                str(a.get("text") or a.get("fallback") or "") for a in m.get("attachments") or []
            )
        for uid in dict.fromkeys(_USER_MENTION_RE.findall(text)):
            await self._user_name(uid)
        files = [f"[fichier : {f.get('name') or f.get('title')}]" for f in m.get("files") or []]
        return "\n".join(p for p in (self._mrkdwn(text), *files) if p).strip()

    def _mrkdwn(self, text: str) -> str:
        text = _USER_MENTION_RE.sub(lambda mo: f"@{self._users.get(mo.group(1), mo.group(1))}", text)

        def angle(mo: re.Match[str]) -> str:
            body = mo.group(1)
            target, _, label = body.partition("|")
            if target.startswith("#C"):
                return f"#{label or target[1:]}"
            if target.startswith("!"):
                return label or "@" + target[1:].split("^")[0]
            if target.startswith(("http://", "https://", "mailto:")):
                return f"[{label}]({target})" if label and label != target else target
            return mo.group(0)

        text = _ANGLE_RE.sub(angle, text)
        text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        return _BOLD_RE.sub(r"**\1**", text)

    def _when(self, ts: str | float) -> datetime:
        return datetime.fromtimestamp(float(ts), UTC)

    def _permalink(self, chan: _Channel, ts: str) -> str | None:
        if not self._workspace_url:
            return None
        return f"{self._workspace_url}/archives/{chan.id}/p{ts.replace('.', '')}"

    async def _document(
        self, chan: _Channel, key: str, roots: list[dict[str, Any]], activity: float
    ) -> SourceDocument:
        thread = self.opts.group_by == "thread"
        first = roots[0]
        participants: dict[str, None] = {}
        reply_total = 0
        if thread:
            replies = await self._replies(chan, first)
            body_text = await self._text(first)
            author = await self._author(first)
            participants[author] = None
            parts = []
            for r in replies:
                name = await self._author(r)
                participants[name] = None
                parts.append(
                    f"### {name} — {self._when(r['ts']):%Y-%m-%d %H:%M}\n\n{await self._text(r)}"
                )
            reply_total = len(replies)
            headline = _headline(body_text)
            title = f"#{chan.name} — {headline}"
            md = MarkdownDoc(title).table(
                [
                    ("Canal", f"#{chan.name}"),
                    ("Date", f"{self._when(first['ts']):%Y-%m-%d %H:%M} UTC"),
                    ("Auteur", author),
                    ("Réponses", reply_total or None),
                ]
            )
            md.section("Message", body_text)
            md.section("Réponses", "\n\n".join(parts))
            owner = author
        else:
            day = key
            title = f"#{chan.name} — {day}"
            sections: list[str] = []
            for root in roots:
                name = await self._author(root)
                participants[name] = None
                stamp = self._when(root["ts"]).astimezone(self._tz)
                block = [f"## {stamp:%H:%M} — {name}\n\n{await self._text(root)}"]
                for r in await self._replies(chan, root):
                    rname = await self._author(r)
                    participants[rname] = None
                    reply_total += 1
                    block.append(
                        f"### Réponse de {rname} ({self._when(r['ts']).astimezone(self._tz):%H:%M})"
                        f"\n\n{await self._text(r)}"
                    )
                sections.append("\n\n".join(block))
            md = MarkdownDoc(title).table(
                [
                    ("Canal", f"#{chan.name}"),
                    ("Jour", day),
                    ("Messages", len(roots)),
                    ("Participants", list(participants)),
                ]
            )
            md.add("\n\n".join(sections))
            owner = None

        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{chan.id}:{key}",
            title=title,
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"slack-{chan.name}-{key}.md",
            url=self._permalink(chan, str(first["ts"])),
            version=f"{activity:.6f}",
            owner=owner,
            acl=self._acl(chan),
            source_updated_at=self._when(activity),
            metadata={
                **self.config.metadata,
                "channel": chan.name,
                "channel_id": chan.id,
                "visibility": "private" if chan.private else "public",
                "kind": "thread" if thread else "day",
                "reply_count": reply_total,
                "participants": list(participants),
            },
        )


def _headline(text: str, limit: int = 80) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "message")
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)  # [label](url) -> label
    line = re.sub(r"[*_`>#]", "", line)
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"
