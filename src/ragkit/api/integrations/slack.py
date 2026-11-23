"""Slack Events API integration (app mentions and direct messages)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from ragkit.api.deps import get_rag
from ragkit.api.integrations import _common
from ragkit.core.models import ChatResponse, User
from ragkit.core.observability import get_logger

log = get_logger(__name__)

REPLAY_WINDOW_SECONDS = 300
MAX_TEXT = 2900  # Slack section blocks accept 3000 chars


@dataclass
class SlackConfig:
    signing_secret: str
    bot_token: str | None = None
    user_mapping_file: str | None = None
    api_base: str = "https://slack.com/api"

    @classmethod
    def from_env(cls) -> SlackConfig:
        return cls(
            signing_secret=os.environ["SLACK_SIGNING_SECRET"],
            bot_token=os.environ.get("SLACK_BOT_TOKEN"),
            user_mapping_file=os.environ.get("SLACK_USER_MAPPING_FILE"),
        )


def verify_signature(
    secret: str,
    timestamp: str | None,
    signature: str | None,
    body: bytes,
    *,
    now: float | None = None,
    window: int = REPLAY_WINDOW_SECONDS,
) -> bool:
    """Slack v0 signature with replay protection."""
    if not timestamp or not signature:
        return False
    try:
        ts = int(timestamp)
    except ValueError:
        return False
    if abs((now if now is not None else time.time()) - ts) > window:
        return False
    base = f"v0:{timestamp}:".encode() + body
    expected = "v0=" + hmac.new(secret.encode(), base, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def to_mrkdwn(text: str) -> str:
    """Escape Slack control characters and convert the common markdown constructs."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    text = re.sub(r"^#{1,6}\s+(.+)$", r"*\1*", text, flags=re.MULTILINE)
    return text[:MAX_TEXT]


def _link(c) -> str:
    label = _common.citation_label(c).replace("|", "/")
    label = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if c.url and c.url.startswith(("http://", "https://")):
        return f"<{c.url}|{label}>"
    return label


def build_message(response: ChatResponse) -> dict[str, Any]:
    text = to_mrkdwn(response.answer)
    blocks: list[dict[str, Any]] = [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]
    if response.answered:
        cites = _common.unique_citations(response)
        if cites:
            sources = "  ".join(f"[{c.index}] {_link(c)}" for c in cites)
            blocks.append(
                {"type": "context", "elements": [{"type": "mrkdwn", "text": f"Sources : {sources}"}]}
            )
    return {"text": text, "blocks": blocks}


class SlackBot:
    def __init__(self, config: SlackConfig) -> None:
        self.config = config
        self.mapping = _common.load_user_mapping(config.user_mapping_file)
        self._users: dict[str, User] = {}

    async def _call(self, http: httpx.AsyncClient, method: str, **kwargs: Any) -> dict[str, Any]:
        resp = await http.request(
            kwargs.pop("verb", "POST"),
            f"{self.config.api_base}/{method}",
            headers={"Authorization": f"Bearer {self.config.bot_token}"},
            **kwargs,
        )
        data = resp.json()
        if not data.get("ok"):
            log.warning("Slack API %s failed: %s", method, data.get("error"))
        return data

    async def resolve_user(self, http: httpx.AsyncClient, slack_user: str) -> User:
        if slack_user in self._users:
            return self._users[slack_user]
        email: str | None = None
        try:
            data = await self._call(http, "users.info", verb="GET", params={"user": slack_user})
            email = (data.get("user") or {}).get("profile", {}).get("email")
        except httpx.HTTPError:
            log.warning("Slack users.info failed", exc_info=True)
        identity = email or f"slack:{slack_user}"
        user = _common.make_user(identity, self.mapping)
        if email:  # don't cache degraded identities: the lookup may succeed next time
            self._users[slack_user] = user
        return user

    async def handle_event(self, rag, event: dict[str, Any], max_chars: int) -> None:
        channel, slack_user = event.get("channel"), event.get("user")
        thread_ts = event.get("thread_ts") or event.get("ts")
        question = re.sub(r"<@[A-Z0-9]+>", "", event.get("text", "")).strip()
        if not (channel and slack_user and self.config.bot_token):
            log.warning("Slack event ignored (missing channel/user/SLACK_BOT_TOKEN)")
            return
        async with httpx.AsyncClient(timeout=30) as http:
            payload: dict[str, Any]
            if not question:
                payload = {"text": "Posez-moi une question sur la documentation."}
            elif len(question) > max_chars:
                payload = {"text": f"Question trop longue (maximum {max_chars} caractères)."}
            else:
                try:
                    user = await self.resolve_user(http, slack_user)
                    payload = build_message(await _common.ask(rag, question, user))
                except Exception:
                    log.exception("Slack answer failed")
                    payload = {"text": _common.ERROR_MESSAGE}
            try:
                await self._call(
                    http,
                    "chat.postMessage",
                    json={"channel": channel, "thread_ts": thread_ts, **payload},
                )
            except httpx.HTTPError:
                log.exception("Slack chat.postMessage failed")


def _is_relevant(event: dict[str, Any]) -> bool:
    if event.get("bot_id") or event.get("subtype"):
        return False
    kind = event.get("type")
    return kind == "app_mention" or (kind == "message" and event.get("channel_type") == "im")


def build_slack_router(config: SlackConfig) -> APIRouter:
    router = APIRouter(prefix="/integrations/slack", tags=["integrations"], include_in_schema=False)
    bot = SlackBot(config)
    seen_events: dict[str, float] = {}

    @router.post("/events")
    async def slack_events(request: Request, background: BackgroundTasks) -> dict[str, Any]:
        body = await request.body()
        if not verify_signature(
            config.signing_secret,
            request.headers.get("x-slack-request-timestamp"),
            request.headers.get("x-slack-signature"),
            body,
        ):
            raise HTTPException(status_code=401, detail="Signature Slack invalide")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Corps invalide") from exc

        if payload.get("type") == "url_verification":
            return {"challenge": payload.get("challenge", "")}
        if request.headers.get("x-slack-retry-num"):  # already being handled
            return {"ok": True}
        if payload.get("type") == "event_callback":
            event = payload.get("event") or {}
            event_id = payload.get("event_id")
            now = time.monotonic()
            for k in [k for k, t in seen_events.items() if now - t > 600]:
                del seen_events[k]
            if _is_relevant(event) and not (event_id and event_id in seen_events):
                if event_id:
                    seen_events[event_id] = now
                max_chars = request.app.state.settings.api.max_question_chars
                background.add_task(bot.handle_event, get_rag(request), event, max_chars)
        return {"ok": True}

    return router
