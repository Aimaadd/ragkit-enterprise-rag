from __future__ import annotations

import hashlib
import hmac
import json
import time

import httpx
import jwt
import pytest
import respx
from cryptography.hazmat.primitives.asymmetric import rsa

from ragkit.api.app import create_app
from ragkit.api.integrations.slack import verify_signature
from ragkit.api.integrations.teams import (
    BOT_ISSUER,
    BotFrameworkValidator,
    TeamsConfig,
    build_teams_router,
)

SECRET = "slack-signing-secret"


def sign(body: bytes, *, secret: str = SECRET, ts: int | None = None) -> dict[str, str]:
    stamp = str(ts if ts is not None else int(time.time()))
    digest = hmac.new(secret.encode(), f"v0:{stamp}:".encode() + body, hashlib.sha256).hexdigest()
    return {
        "X-Slack-Request-Timestamp": stamp,
        "X-Slack-Signature": f"v0={digest}",
        "Content-Type": "application/json",
    }


@pytest.fixture
def slack_app(monkeypatch, settings, services, rag, pipeline):
    monkeypatch.setenv("SLACK_SIGNING_SECRET", SECRET)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    return create_app(settings, services=services, rag=rag, pipeline=pipeline)


def mention(text="<@UBOT> Combien de congés ?", **extra) -> dict:
    event = {"type": "app_mention", "user": "U123", "channel": "C1", "ts": "1700000000.1", "text": text}
    return {"type": "event_callback", "event_id": extra.pop("event_id", "Ev1"), "event": {**event, **extra}}


def test_signature_verification_unit():
    body = b'{"a":1}'
    h = sign(body)
    assert verify_signature(SECRET, h["X-Slack-Request-Timestamp"], h["X-Slack-Signature"], body)
    assert not verify_signature("other", h["X-Slack-Request-Timestamp"], h["X-Slack-Signature"], body)
    assert not verify_signature(SECRET, h["X-Slack-Request-Timestamp"], h["X-Slack-Signature"], b"{}")
    assert not verify_signature(SECRET, None, None, body)
    assert not verify_signature(SECRET, "abc", "v0=x", body)


async def test_routers_only_when_env_set(app, make_client, monkeypatch):
    monkeypatch.delenv("SLACK_SIGNING_SECRET", raising=False)
    monkeypatch.delenv("TEAMS_APP_ID", raising=False)
    monkeypatch.delenv("TEAMS_SKIP_AUTH", raising=False)
    async with make_client(app) as c:
        assert (await c.post("/integrations/slack/events", json={})).status_code == 404
        assert (await c.post("/integrations/teams/messages", json={})).status_code == 404


async def test_slack_url_verification(slack_app, make_client):
    body = json.dumps({"type": "url_verification", "challenge": "xyz"}).encode()
    async with make_client(slack_app) as c:
        r = await c.post("/integrations/slack/events", content=body, headers=sign(body))
    assert r.json() == {"challenge": "xyz"}


async def test_slack_rejects_bad_signature_and_replay(slack_app, make_client):
    body = b'{"type":"url_verification","challenge":"x"}'
    async with make_client(slack_app) as c:
        bad = await c.post("/integrations/slack/events", content=body, headers=sign(body, secret="nope"))
        old = await c.post("/integrations/slack/events", content=body,
                           headers=sign(body, ts=int(time.time()) - 3600))
        unsigned = await c.post("/integrations/slack/events", content=body)
    assert (bad.status_code, old.status_code, unsigned.status_code) == (401, 401, 401)


@respx.mock
async def test_slack_mention_answers_in_thread_with_sources(slack_app, rag, make_client):
    users = respx.get("https://slack.com/api/users.info").mock(
        return_value=httpx.Response(200, json={"ok": True, "user": {"profile": {"email": "alice@corp.com"}}})
    )
    post = respx.post("https://slack.com/api/chat.postMessage").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    body = json.dumps(mention()).encode()
    async with make_client(slack_app) as c:
        r = await c.post("/integrations/slack/events", content=body, headers=sign(body))
    assert r.status_code == 200
    assert users.calls.last.request.headers["authorization"] == "Bearer xoxb-test"

    assert ("answer", "alice@corp.com") in rag.calls
    assert rag.requests[-1].question == "Combien de congés ?"  # mention stripped
    sent = json.loads(post.calls.last.request.content)
    assert sent["channel"] == "C1" and sent["thread_ts"] == "1700000000.1"
    assert "25 jours" in sent["text"]
    assert "<https://wiki.example/rh|Politique RH" in json.dumps(sent["blocks"])


@respx.mock
async def test_slack_ignores_bots_retries_and_duplicates(slack_app, rag, make_client):
    respx.get("https://slack.com/api/users.info").mock(return_value=httpx.Response(200, json={"ok": False}))
    post = respx.post("https://slack.com/api/chat.postMessage").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    async with make_client(slack_app) as c:
        for payload, extra in [
            (mention(bot_id="B1", event_id="E-bot"), {}),
            (mention(event_id="E-retry"), {"X-Slack-Retry-Num": "1"}),
            (mention(event_id="E-ok"), {}),
            (mention(event_id="E-ok"), {}),  # duplicate delivery
            ({"type": "event_callback", "event": {"type": "message", "channel_type": "channel",
                                                    "user": "U1", "channel": "C", "text": "hi"}}, {}),
        ]:
            body = json.dumps(payload).encode()
            r = await c.post("/integrations/slack/events", content=body, headers={**sign(body), **extra})
            assert r.status_code == 200
    assert len([c for c in rag.calls if c[0] == "answer"]) == 1
    assert post.call_count == 1
    # users.info failed -> degraded identity, public group only
    assert rag.calls[-1] == ("answer", "slack:U123")


@respx.mock
async def test_slack_direct_message_and_group_mapping(monkeypatch, tmp_path, settings, services, rag,
                                                      pipeline, make_client):
    mapping = tmp_path / "users.yaml"
    mapping.write_text('"alice@corp.com": [rh, finance]\n"*": [public]\n')
    monkeypatch.setenv("SLACK_SIGNING_SECRET", SECRET)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_USER_MAPPING_FILE", str(mapping))
    seen_users = []

    async def answer(request, user):
        seen_users.append(user)
        return await type(rag).answer(rag, request, user)

    rag.answer = answer
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)
    respx.get("https://slack.com/api/users.info").mock(
        return_value=httpx.Response(200, json={"ok": True, "user": {"profile": {"email": "alice@corp.com"}}})
    )
    respx.post("https://slack.com/api/chat.postMessage").mock(return_value=httpx.Response(200, json={"ok": True}))
    payload = {"type": "event_callback", "event_id": "E9", "event": {
        "type": "message", "channel_type": "im", "user": "U1", "channel": "D1", "ts": "1.2", "text": "Salut"}}
    body = json.dumps(payload).encode()
    async with make_client(app) as c:
        await c.post("/integrations/slack/events", content=body, headers=sign(body))
    assert seen_users[0].groups == ["rh", "finance"] and seen_users[0].is_admin is False


# ---------------------------------------------------------------- Teams


def activity(text="<at>Bot</at> Combien de congés ?") -> dict:
    return {
        "type": "message", "id": "act1", "text": text, "serviceUrl": "https://smba.example/emea/",
        "from": {"id": "29:abc", "name": "Alice", "aadObjectId": "oid-1"},
        "recipient": {"id": "28:bot", "name": "Bot"}, "conversation": {"id": "conv1"},
    }


@pytest.fixture
def teams_skip_app(monkeypatch, settings, services, rag, pipeline):
    monkeypatch.setenv("TEAMS_SKIP_AUTH", "1")
    monkeypatch.delenv("TEAMS_APP_ID", raising=False)
    return create_app(settings, services=services, rag=rag, pipeline=pipeline)


@respx.mock
async def test_teams_skip_auth_replies_with_adaptive_card(teams_skip_app, rag, make_client):
    respx.get("https://smba.example/emea/v3/conversations/conv1/members/29%3Aabc").mock(
        return_value=httpx.Response(200, json={"email": "alice@corp.com"})
    )
    reply = respx.post("https://smba.example/emea/v3/conversations/conv1/activities/act1").mock(
        return_value=httpx.Response(201, json={})
    )
    async with make_client(teams_skip_app) as c:
        r = await c.post("/integrations/teams/messages", json=activity())
    assert r.status_code == 200
    assert ("answer", "alice@corp.com") in rag.calls
    assert rag.requests[-1].question == "Combien de congés ?"
    sent = json.loads(reply.calls.last.request.content)
    assert sent["type"] == "message" and sent["replyToId"] == "act1"
    assert sent["recipient"]["id"] == "29:abc"
    attachment = sent["attachments"][0]
    assert attachment["contentType"] == "application/vnd.microsoft.card.adaptive"
    card = attachment["content"]
    assert card["type"] == "AdaptiveCard" and "25 jours" in card["body"][0]["text"]
    assert card["actions"][0]["url"] == "https://wiki.example/rh"


@respx.mock
async def test_teams_ignores_non_message_activities(teams_skip_app, rag, make_client):
    async with make_client(teams_skip_app) as c:
        r = await c.post("/integrations/teams/messages", json={**activity(), "type": "conversationUpdate"})
    assert r.status_code == 200 and rag.calls == []


async def test_teams_requires_valid_token(monkeypatch, settings, services, rag, pipeline, make_client):
    monkeypatch.delenv("TEAMS_SKIP_AUTH", raising=False)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    async def resolver(token):
        return key.public_key()

    config = TeamsConfig(app_id="app-1", app_password="pw")
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)
    app.include_router(build_teams_router(config, BotFrameworkValidator(config, resolver)))

    def token(**overrides):
        claims = {"iss": BOT_ISSUER, "aud": "app-1", "exp": int(time.time()) + 300,
                  "serviceurl": "https://smba.example/emea/", **overrides}
        return jwt.encode(claims, key, algorithm="RS256")

    with respx.mock:
        respx.post(config.token_url).mock(
            return_value=httpx.Response(200, json={"access_token": "bot-token", "expires_in": 3600})
        )
        respx.get(url__startswith="https://smba.example/").mock(return_value=httpx.Response(404))
        reply = respx.post("https://smba.example/emea/v3/conversations/conv1/activities/act1").mock(
            return_value=httpx.Response(200, json={})
        )
        async with make_client(app) as c:
            post = lambda t: c.post(  # noqa: E731
                "/integrations/teams/messages", json=activity(),
                headers={"Authorization": f"Bearer {t}"} if t else {},
            )
            assert (await post(None)).status_code == 401
            assert (await post(token(aud="other"))).status_code == 401
            assert (await post(token(iss="https://evil"))).status_code == 401
            assert (await post(token(serviceurl="https://attacker.example/"))).status_code == 401
            assert not reply.called
            assert (await post(token())).status_code == 200
    assert reply.calls.last.request.headers["authorization"] == "Bearer bot-token"


async def test_teams_rejects_non_https_service_url_when_authenticated(monkeypatch, settings, services,
                                                                       rag, pipeline, make_client):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    async def resolver(token):
        return key.public_key()

    config = TeamsConfig(app_id="app-1")
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)
    app.include_router(build_teams_router(config, BotFrameworkValidator(config, resolver)))
    bad = {**activity(), "serviceUrl": "http://169.254.169.254/"}
    t = jwt.encode({"iss": BOT_ISSUER, "aud": "app-1", "exp": int(time.time()) + 300,
                    "serviceurl": bad["serviceUrl"]}, key, algorithm="RS256")
    async with make_client(app) as c:
        r = await c.post("/integrations/teams/messages", json=bad, headers={"Authorization": f"Bearer {t}"})
    assert r.status_code == 400
