import time
from datetime import UTC, datetime

import httpx
import pytest

from ragkit.connectors.slack import SlackConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.registry import resolve

API = "/api"
PUBLIC, PRIVATE = "C0GENERAL1", "G0SECRET01"
# 10:00 UTC, five days ago: inside any reasonable window, and all messages share one UTC day
T0 = (int(time.time()) // 86400 - 5) * 86400 + 36000
DAY = datetime.fromtimestamp(T0, UTC).date().isoformat()


def ts(offset: int = 0, micro: int = 1) -> str:
    return f"{T0 + offset}.{micro:06d}"


def slack_msg(offset, user, text, **extra):
    return {"type": "message", "ts": ts(offset), "user": user, "text": text, **extra}


ROOT = slack_msg(
    0, "U1", "Comment reset le <https://vpn.acme.com|VPN> ? cc <@U2> *urgent* &amp; vite",
    thread_ts=ts(0), reply_count=2, latest_reply=ts(300),
)  # fmt: skip
PLAIN = slack_msg(600, "U2", "Déploiement à 18h")
JOIN = slack_msg(700, "U3", "has joined", subtype="channel_join")
BOT = {
    "type": "message", "subtype": "bot_message", "ts": ts(900), "username": "alertbot",
    "text": "Alerte CPU", "thread_ts": ts(900), "reply_count": 1, "latest_reply": ts(950),
}  # fmt: skip
REPLIES = {
    ts(0): [
        ROOT,
        slack_msg(120, "U2", "Redémarre le concentrateur", thread_ts=ts(0)),
        slack_msg(300, "U1", "Merci, <#C0GENERAL1|general> ok", thread_ts=ts(0)),
    ]
}
HISTORY = {PUBLIC: [BOT, JOIN, PLAIN, ROOT], PRIVATE: [slack_msg(60, "U1", "Budget confidentiel")]}
USERS = {"U1": "Alice Martin", "U2": "Bob Durand"}


def setup_slack(router, history=None, replies=None, page=2):
    history = history or HISTORY
    replies = REPLIES if replies is None else replies
    router.add(f"{API}/auth.test", {"ok": True, "url": "https://acme.slack.com/", "team": "Acme"})
    router.add(
        f"{API}/conversations.list",
        {
            "ok": True,
            "channels": [
                {"id": PUBLIC, "name": "general", "is_channel": True, "is_private": False},
                {"id": PRIVATE, "name": "secret", "is_group": True, "is_private": True},
            ],
            "response_metadata": {"next_cursor": ""},
        },
    )

    def info(request):
        cid = request.url.params["channel"]
        if cid == "C0MISSING1":
            return {"ok": False, "error": "channel_not_found"}
        if cid == "D0DIRECT01":
            return {"ok": True, "channel": {"id": cid, "is_im": True}}
        return {"ok": True, "channel": {"id": cid, "name": "general", "is_channel": True}}

    router.add(f"{API}/conversations.info", info)

    def hist(request):
        p = request.url.params
        msgs = history[p["channel"]]  # already newest first
        start = int(p.get("cursor") or 0)
        chunk = msgs[start : start + page]
        nxt = str(start + page) if start + page < len(msgs) else ""
        return {"ok": True, "messages": chunk, "response_metadata": {"next_cursor": nxt}}

    router.add(f"{API}/conversations.history", hist)

    def reps(request):
        thread = request.url.params["ts"]
        if thread == ts(900):
            return {"ok": False, "error": "internal_error"}
        return {"ok": True, "messages": replies[thread], "response_metadata": {"next_cursor": ""}}

    router.add(f"{API}/conversations.replies", reps)

    def user(request):
        uid = request.url.params["user"]
        if uid not in USERS:
            return {"ok": False, "error": "user_not_found"}
        return {"ok": True, "user": {"id": uid, "real_name": USERS[uid], "name": uid.lower()}}

    router.add(f"{API}/users.info", user)


def connector(cfg, router, **opts):
    options = {"token": "xoxb-1", "channels": [PUBLIC], **opts}
    return SlackConnector(cfg("slack", **options), transport=router.transport)


def test_registered():
    assert resolve("connector", "slack") is SlackConnector


async def test_thread_mode_full_sync(cfg, router, collect, h):
    setup_slack(router)
    events, cursor = await collect(connector(cfg, router))
    ev = h.by_id(events)

    assert router.requests[0].headers["Authorization"] == "Bearer xoxb-1"
    assert h.kinds(events) == {
        f"{PUBLIC}:{ts(0)}": "upsert",
        f"{PUBLIC}:{ts(600)}": "upsert",
        f"{PUBLIC}:{ts(900)}": "seen",  # replies failed: kept, sync goes on
    }  # channel_join ignored; history was paginated (4 messages, page 2)
    assert len(router.calls(f"{API}/conversations.history")) == 2

    doc = ev[f"{PUBLIC}:{ts(0)}"].document
    md = doc.content.decode()
    assert doc.title == "#general — Comment reset le VPN ? cc @Bob Durand urgent & vite"
    assert md.startswith("# #general — Comment reset le VPN")
    assert "| Auteur | Alice Martin |" in md and "| Réponses | 2 |" in md
    assert "## Message\n\nComment reset le [VPN](https://vpn.acme.com) ? cc @Bob Durand **urgent** & vite" in md
    assert "### Bob Durand — " in md and "Redémarre le concentrateur" in md
    assert "Merci, #general ok" in md
    assert doc.url == f"https://acme.slack.com/archives/{PUBLIC}/p{T0}000001"
    assert doc.acl == ["public"] and doc.mime_type == "text/markdown"
    assert doc.version == f"{float(ts(300)):.6f}" and doc.owner == "Alice Martin"
    assert doc.metadata["channel"] == "general" and doc.metadata["kind"] == "thread"
    assert doc.metadata["participants"] == ["Alice Martin", "Bob Durand"] and doc.metadata["env"] == "test"
    assert len([r for r in router.calls(f"{API}/users.info") if r.url.params["user"] == "U2"]) == 1  # cached

    # cursor = latest successful activity; the failing thread (ts 900) caps it
    state = h.cursor_of(cursor)
    assert float(state["channels"][PUBLIC]) < float(ts(900))
    assert state["sig"]["g"] == "thread"


async def test_incremental_only_changed_threads_are_refetched(cfg, router, collect, h):
    setup_slack(router)
    conn = connector(cfg, router)
    _, cursor = await collect(conn)

    new_reply = slack_msg(5000, "U2", "Un dernier point", thread_ts=ts(0))
    updated_root = dict(ROOT, reply_count=3, latest_reply=ts(5000))
    good_history = {PUBLIC: [PLAIN, updated_root]}
    setup_slack(router, good_history, {ts(0): [*REPLIES[ts(0)][:-1], REPLIES[ts(0)][-1], new_reply]})
    router.requests.clear()
    events, cursor2 = await collect(connector(cfg, router), cursor)

    assert h.kinds(events) == {f"{PUBLIC}:{ts(0)}": "upsert", f"{PUBLIC}:{ts(600)}": "seen"}
    assert "Un dernier point" in h.text(h.by_id(events)[f"{PUBLIC}:{ts(0)}"])
    assert len(router.calls(f"{API}/conversations.replies")) == 1  # unchanged threads: no fetch
    assert float(h.cursor_of(cursor2)["channels"][PUBLIC]) == pytest.approx(float(ts(5000)))


async def test_changed_options_invalidate_cursor(cfg, router, collect, h):
    setup_slack(router)
    _, cursor = await collect(connector(cfg, router))
    events, _ = await collect(connector(cfg, router, since_days=30), cursor)
    assert {e.kind.value for e in events} <= {"upsert", "seen"}
    assert h.kinds(events)[f"{PUBLIC}:{ts(600)}"] == "upsert"  # treated as a full sync


async def test_min_thread_replies_and_no_threads(cfg, router, collect, h):
    setup_slack(router)
    events, _ = await collect(connector(cfg, router, min_thread_replies=2))
    assert list(h.kinds(events)) == [f"{PUBLIC}:{ts(0)}"]

    router.requests.clear()
    events, _ = await collect(connector(cfg, router, include_threads=False))
    assert not router.calls(f"{API}/conversations.replies")
    assert "Redémarre" not in h.text(h.by_id(events)[f"{PUBLIC}:{ts(0)}"])


async def test_day_digest_mode(cfg, router, collect, h):
    setup_slack(router, {PUBLIC: [PLAIN, ROOT]})
    conn = connector(cfg, router, group_by="day")
    events, cursor = await collect(conn)
    assert h.kinds(events) == {f"{PUBLIC}:{DAY}": "upsert"}
    doc = events[0].document
    md = doc.content.decode()
    assert doc.title == f"#general — {DAY}" and md.startswith(f"# #general — {DAY}")
    assert "| Messages | 2 |" in md and "| Participants | Alice Martin, Bob Durand |" in md
    assert md.index("10:00 — Alice Martin") < md.index("10:10 — Bob Durand")  # chronological
    assert "### Réponse de Bob Durand (10:02)" in md and "Déploiement à 18h" in md
    assert doc.metadata["kind"] == "day" and doc.metadata["reply_count"] == 2

    events2, _ = await collect(connector(cfg, router, group_by="day"), cursor)
    assert h.kinds(events2) == {f"{PUBLIC}:{DAY}": "seen"}


async def test_acl_private_channel_and_mapping(cfg, router, collect):
    setup_slack(router)
    conn = connector(cfg, router, channels=["#general", "secret"], public_channel_principal="group:all-staff")
    events, _ = await collect(conn)
    acls = {e.document.metadata["channel"]: e.document.acl for e in events if e.document}
    assert acls == {"general": ["group:all-staff"], "secret": [f"slack-channel:{PRIVATE}"]}

    mapped = connector(cfg, router, channels=["secret"], channel_acl={"secret": ["group:finance"]})
    events, _ = await collect(mapped)
    assert events[0].document.acl == ["group:finance"]


async def test_unavailable_channels_are_skipped_or_fatal(cfg, router, collect, h):
    setup_slack(router)
    conn = connector(cfg, router, channels=["C0MISSING1", "D0DIRECT01", PUBLIC, "#nope"])
    events, _ = await collect(conn)
    assert {e.source_id.split(":")[0] for e in events} == {PUBLIC}  # DMs are never indexed

    with pytest.raises(ConnectorError, match="none of the channels"):
        await collect(connector(cfg, router, channels=["C0MISSING1"]))


async def test_invalid_auth_is_fatal(cfg, router, collect):
    router.add(f"{API}/auth.test", {"ok": False, "error": "invalid_auth"})
    with pytest.raises(ConnectorError, match="invalid_auth"):
        await collect(connector(cfg, router))
    assert await connector(cfg, router).healthcheck() is False


async def test_rate_limit_retry_after_is_honoured(cfg, router, collect):
    setup_slack(router, {PUBLIC: [PLAIN]})
    state = {"n": 0}

    def limited(request):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"ok": False, "error": "ratelimited"})
        return {"ok": True, "messages": [PLAIN], "response_metadata": {"next_cursor": ""}}

    router.add(f"{API}/conversations.history", limited)
    events, _ = await collect(connector(cfg, router))
    assert len(events) == 1 and state["n"] == 2


def test_option_validation(cfg):
    with pytest.raises(ConnectorError, match="channels"):
        SlackConnector(cfg("slack", token="x", channels=[]))
    with pytest.raises(ConnectorError, match="group_by"):
        SlackConnector(cfg("slack", token="x", channels=["C0GENERAL1"], group_by="week"))
