"""Microsoft Teams (Bot Framework) integration."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx
import jwt
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from ragkit.api.auth import ALLOWED_ALGORITHMS, JWKSKeyResolver, KeyResolver
from ragkit.api.deps import get_rag
from ragkit.api.integrations import _common
from ragkit.core.models import ChatResponse, User
from ragkit.core.observability import get_logger

log = get_logger(__name__)

OPENID_URL = "https://login.botframework.com/v1/.well-known/openidconfiguration"
TOKEN_URL = "https://login.microsoftonline.com/botframework.com/oauth2/v2.0/token"
BOT_ISSUER = "https://api.botframework.com"
CARD_CONTENT_TYPE = "application/vnd.microsoft.card.adaptive"


@dataclass
class TeamsConfig:
    app_id: str | None = None
    app_password: str | None = None
    skip_auth: bool = False
    user_mapping_file: str | None = None
    openid_url: str = OPENID_URL
    token_url: str = TOKEN_URL

    @classmethod
    def from_env(cls) -> TeamsConfig:
        return cls(
            app_id=os.environ.get("TEAMS_APP_ID"),
            app_password=os.environ.get("TEAMS_APP_PASSWORD"),
            skip_auth=os.environ.get("TEAMS_SKIP_AUTH") == "1",
            user_mapping_file=os.environ.get("TEAMS_USER_MAPPING_FILE"),
        )


class BotFrameworkValidator:
    """Validates the JWT Bot Framework attaches to every activity."""

    def __init__(self, config: TeamsConfig, key_resolver: KeyResolver | None = None) -> None:
        self.config = config
        self._resolve_key = key_resolver or JWKSKeyResolver(discovery_url=config.openid_url)

    async def validate(self, token: str, service_url: str) -> None:
        try:
            key = await self._resolve_key(token)
            claims = jwt.decode(
                token,
                key,
                algorithms=ALLOWED_ALGORITHMS,
                audience=self.config.app_id,
                issuer=BOT_ISSUER,
                leeway=300,
                options={"require": ["exp", "iss", "aud"]},
            )
        except (jwt.PyJWTError, httpx.HTTPError, KeyError, OSError) as exc:
            raise ValueError(f"invalid Bot Framework token: {exc}") from exc
        claimed = claims.get("serviceurl")
        if claimed and claimed.rstrip("/") != service_url.rstrip("/"):
            raise ValueError("serviceUrl does not match the token")


def build_card(response: ChatResponse) -> dict[str, Any]:
    body: list[dict[str, Any]] = [{"type": "TextBlock", "text": response.answer, "wrap": True}]
    actions: list[dict[str, Any]] = []
    cites = _common.unique_citations(response) if response.answered else []
    if cites:
        body.append(
            {"type": "TextBlock", "text": "Sources", "weight": "Bolder", "separator": True}
        )
        for c in cites:
            label = f"[{c.index}] {_common.citation_label(c)}"
            body.append(
                {"type": "TextBlock", "text": label, "wrap": True, "isSubtle": True, "spacing": "None"}
            )
            if c.url and c.url.startswith(("http://", "https://")):
                actions.append({"type": "Action.OpenUrl", "title": label[:60], "url": c.url})
    card: dict[str, Any] = {
        "type": "AdaptiveCard",
        "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
        "version": "1.4",
        "body": body,
    }
    if actions:
        card["actions"] = actions
    return card


class TeamsBot:
    def __init__(self, config: TeamsConfig) -> None:
        self.config = config
        self.mapping = _common.load_user_mapping(config.user_mapping_file)
        self._token: tuple[str, float] | None = None

    async def _auth_headers(self, http: httpx.AsyncClient) -> dict[str, str]:
        if not (self.config.app_id and self.config.app_password):
            return {}  # local emulator (TEAMS_SKIP_AUTH=1)
        if self._token is None or self._token[1] < time.time() + 60:
            resp = await http.post(
                self.config.token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.config.app_id,
                    "client_secret": self.config.app_password,
                    "scope": "https://api.botframework.com/.default",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            self._token = (data["access_token"], time.time() + int(data.get("expires_in", 3600)))
        return {"Authorization": f"Bearer {self._token[0]}"}

    async def resolve_user(
        self, http: httpx.AsyncClient, activity: dict[str, Any], headers: dict[str, str]
    ) -> User:
        sender = activity.get("from") or {}
        identity = sender.get("aadObjectId") or sender.get("id") or "unknown"
        service_url = activity["serviceUrl"].rstrip("/")
        try:
            resp = await http.get(
                f"{service_url}/v3/conversations/{quote(activity['conversation']['id'], safe='')}"
                f"/members/{quote(sender.get('id', ''), safe='')}",
                headers=headers,
            )
            if resp.status_code == 200:
                member = resp.json()
                identity = member.get("email") or member.get("userPrincipalName") or identity
        except (httpx.HTTPError, KeyError, ValueError):
            log.warning("Teams member lookup failed", exc_info=True)
        return _common.make_user(identity, self.mapping, name=sender.get("name"))

    async def handle_activity(self, rag, activity: dict[str, Any], max_chars: int) -> None:
        question = re.sub(r"<at>.*?</at>", "", activity.get("text") or "").strip()
        async with httpx.AsyncClient(timeout=30) as http:
            try:
                headers = await self._auth_headers(http)
                reply: dict[str, Any]
                if not question:
                    reply = {"text": "Posez-moi une question sur la documentation."}
                elif len(question) > max_chars:
                    reply = {"text": f"Question trop longue (maximum {max_chars} caractères)."}
                else:
                    try:
                        user = await self.resolve_user(http, activity, headers)
                        response = await _common.ask(rag, question, user)
                        reply = {
                            "attachments": [
                                {"contentType": CARD_CONTENT_TYPE, "content": build_card(response)}
                            ]
                        }
                    except Exception:
                        log.exception("Teams answer failed")
                        reply = {"text": _common.ERROR_MESSAGE}
                url = (
                    f"{activity['serviceUrl'].rstrip('/')}/v3/conversations/"
                    f"{quote(activity['conversation']['id'], safe='')}/activities/"
                    f"{quote(activity['id'], safe='')}"
                )
                resp = await http.post(
                    url,
                    headers=headers,
                    json={
                        "type": "message",
                        "from": activity.get("recipient"),
                        "recipient": activity.get("from"),
                        "conversation": activity.get("conversation"),
                        "replyToId": activity["id"],
                        **reply,
                    },
                )
                if resp.status_code >= 300:
                    log.warning("Teams reply rejected: HTTP %s", resp.status_code)
            except Exception:
                log.exception("Teams reply failed")


def build_teams_router(
    config: TeamsConfig, validator: BotFrameworkValidator | None = None
) -> APIRouter:
    router = APIRouter(prefix="/integrations/teams", tags=["integrations"], include_in_schema=False)
    bot = TeamsBot(config)
    if config.skip_auth:
        log.warning("TEAMS_SKIP_AUTH=1: Bot Framework token validation is DISABLED (local use only)")
    elif validator is None:
        validator = BotFrameworkValidator(config)

    @router.post("/messages")
    async def teams_messages(request: Request, background: BackgroundTasks) -> dict[str, str]:
        try:
            activity = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Corps invalide") from exc
        if not isinstance(activity, dict):
            raise HTTPException(status_code=400, detail="Corps invalide")
        service_url = str(activity.get("serviceUrl") or "")

        if not config.skip_auth:
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not token or validator is None:
                raise HTTPException(status_code=401, detail="Authentification requise")
            try:
                await validator.validate(token, service_url)
            except ValueError as exc:
                log.info("Rejected Teams request: %s", exc)
                raise HTTPException(status_code=401, detail="Jeton invalide") from exc
            if not service_url.startswith("https://"):
                raise HTTPException(status_code=400, detail="serviceUrl invalide")
        elif not service_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="serviceUrl invalide")

        required = ("id", "conversation")
        if activity.get("type") == "message" and all(k in activity for k in required):
            max_chars = request.app.state.settings.api.max_question_chars
            background.add_task(bot.handle_activity, get_rag(request), activity, max_chars)
        return {"status": "ok"}

    return router
