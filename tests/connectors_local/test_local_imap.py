from __future__ import annotations

import imaplib
from email.message import EmailMessage
from typing import Any

import pytest

from ragkit.connectors import imap as imap_module
from ragkit.connectors.imap import ImapConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import EventKind


def build_mail(
    subject: str,
    body: str = "Bonjour",
    *,
    sender: str = "Alice <alice@example.com>",
    attachments: list[tuple[str, bytes, str]] | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = "me@example.com"
    msg["Date"] = "Mon, 01 Jan 2024 10:00:00 +0000"
    msg["Message-ID"] = f"<{abs(hash(subject))}@example.com>"
    msg.set_content(body)
    for filename, data, mime in attachments or []:
        maintype, _, subtype = mime.partition("/")
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
    return msg.as_bytes()


class FakeServer:
    """In-memory mailbox shared by FakeIMAP connections."""

    def __init__(self) -> None:
        self.folders: dict[str, dict[int, bytes]] = {"INBOX": {}}
        self.uidvalidity: dict[str, int] = {"INBOX": 7}
        self.fail_fetch: set[int] = set()
        self.login_error: str | None = None
        self.searches: list[tuple[Any, ...]] = []
        self.fetches: list[int] = []
        self.logins = 0
        self.logouts = 0


def install(monkeypatch, server: FakeServer) -> None:
    class FakeIMAP:
        def __init__(self, host: str, port: int = 993) -> None:
            self.host, self.port = host, port
            self.current: str | None = None

        def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
            if server.login_error:
                raise imaplib.IMAP4.error(server.login_error)
            server.logins += 1
            return "OK", [b"logged in"]

        def select(self, mailbox: str, readonly: bool = False) -> tuple[str, list[bytes]]:
            assert readonly, "the connector must never modify the mailbox"
            name = mailbox.strip('"')
            if name not in server.folders:
                return "NO", [b"no such folder"]
            self.current = name
            return "OK", [str(len(server.folders[name])).encode()]

        def response(self, code: str) -> tuple[str, list[bytes]]:
            assert code == "UIDVALIDITY" and self.current
            return code, [str(server.uidvalidity[self.current]).encode()]

        def uid(self, command: str, *args: Any) -> tuple[str, list[Any]]:
            assert self.current
            messages = server.folders[self.current]
            if command == "SEARCH":
                server.searches.append(args)
                assert args[1] == "SINCE"
                day, month, year = args[2].split("-")
                assert month in imap_module._MONTHS and len(year) == 4
                return "OK", [" ".join(str(u) for u in sorted(messages)).encode()]
            if command == "FETCH":
                uid = int(args[0])
                server.fetches.append(uid)
                if uid in server.fail_fetch:
                    return "NO", [None]
                raw = messages[uid]
                return "OK", [(f"1 (UID {uid} BODY[] {{{len(raw)}}}".encode(), raw), b")"]
            raise AssertionError(command)

        def noop(self) -> tuple[str, list[bytes]]:
            return "OK", [b""]

        def logout(self) -> tuple[str, list[bytes]]:
            server.logouts += 1
            return "BYE", [b""]

    monkeypatch.setattr(imaplib, "IMAP4_SSL", FakeIMAP)
    monkeypatch.setattr(imaplib, "IMAP4", type("IMAP4", (FakeIMAP,), {"error": imaplib.IMAP4.error}))


@pytest.fixture
def server(monkeypatch) -> FakeServer:
    fake = FakeServer()
    install(monkeypatch, fake)
    return fake


def make(make_config, **options) -> ImapConnector:
    base = {"host": "imap.example.com", "username": "me@example.com", "password": "pw"}
    return ImapConnector(make_config("imap", options={**base, **options}))


async def test_messages_and_attachments(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {
        1: build_mail("Facture mars"),
        2: build_mail(
            "Contrat",
            attachments=[
                ("contrat.pdf", b"%PDF-1.4", "application/pdf"),
                ("notes.bin", b"\x00\x01", "application/octet-stream"),
            ],
        ),
    }
    connector = make(make_config)
    events = await collect(connector)
    upserts = events[EventKind.UPSERT]
    assert set(upserts) == {"INBOX/1", "INBOX/2", "INBOX/2#att-1", "INBOX/2#att-2"}
    mail = upserts["INBOX/1"].document
    assert mail.mime_type == "message/rfc822"
    assert mail.title == "Facture mars"
    assert mail.owner == "alice@example.com"
    assert mail.acl == ["user:me@example.com"]
    assert mail.content == server.folders["INBOX"][1]
    assert mail.filename == "1.eml"
    assert mail.source_updated_at is not None and mail.source_updated_at.year == 2024
    assert mail.metadata["folder"] == "INBOX"
    assert mail.metadata["uidvalidity"] == 7
    assert mail.metadata["from"] == "Alice <alice@example.com>"
    assert mail.url == "imap://imap.example.com/INBOX;UIDVALIDITY=7;UID=1"
    att = upserts["INBOX/2#att-1"].document
    assert att.title == "contrat.pdf"
    assert att.mime_type == "application/pdf"
    assert att.content == b"%PDF-1.4"
    assert att.metadata["parent"] == "INBOX/2"
    assert att.acl == ["user:me@example.com"]
    assert upserts["INBOX/2"].document.metadata["attachments"] == 2
    assert upserts["INBOX/2#att-2"].document.mime_type == "application/octet-stream"
    assert server.logins == server.logouts == 1
    assert not ImapConnector.emits_deletes


async def test_attachments_disabled_and_custom_acl(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {
        1: build_mail("Contrat", attachments=[("a.pdf", b"x", "application/pdf")])
    }
    connector = make(make_config, include_attachments=False, acl=["group:legal"])
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"INBOX/1"}
    assert events[EventKind.UPSERT]["INBOX/1"].document.acl == ["group:legal"]


async def test_incremental_sync_uses_cursor(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {
        1: build_mail("Old"),
        2: build_mail("With att", attachments=[("a.txt", b"hello", "text/plain")]),
    }
    connector = make(make_config)
    await collect(connector)
    cursor = connector.next_cursor()
    assert cursor and '"last_uid":2' in cursor.replace(" ", "")

    server.fetches.clear()
    server.folders["INBOX"][3] = build_mail("New")
    events = await collect(connector, cursor)
    assert server.fetches == [3]  # only the new message is downloaded
    assert set(events[EventKind.UPSERT]) == {"INBOX/3"}
    assert set(events[EventKind.SEEN]) == {"INBOX/1", "INBOX/2", "INBOX/2#att-1"}

    del server.folders["INBOX"][1]
    events = await collect(connector, connector.next_cursor())
    seen = set(events[EventKind.SEEN]) | set(events[EventKind.UPSERT])
    assert "INBOX/1" not in seen  # deleted mail is not reported -> reconciled by the pipeline


async def test_since_days_window(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {1: build_mail("x")}
    await collect(make(make_config, since_days=30))
    assert server.searches and server.searches[0][0] is None and server.searches[0][1] == "SINCE"


async def test_uidvalidity_change_refetches(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {1: build_mail("a"), 2: build_mail("b")}
    connector = make(make_config)
    await collect(connector)
    cursor = connector.next_cursor()
    server.uidvalidity["INBOX"] = 99
    server.folders["INBOX"] = {1: build_mail("other mailbox a"), 2: build_mail("other b")}
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"INBOX/1", "INBOX/2"}
    assert events[EventKind.UPSERT]["INBOX/1"].document.title == "other mailbox a"
    assert events[EventKind.UPSERT]["INBOX/1"].document.metadata["uidvalidity"] == 99


async def test_multiple_folders_have_independent_cursors(
    make_config, collect, server: FakeServer
) -> None:
    server.folders = {"INBOX": {1: build_mail("a")}, "Archives 2024": {1: build_mail("b")}}
    server.uidvalidity = {"INBOX": 1, "Archives 2024": 2}
    connector = make(make_config, folders=["INBOX", "Archives 2024"])
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"INBOX/1", "Archives 2024/1"}
    server.folders["Archives 2024"][2] = build_mail("c")
    events = await collect(connector, connector.next_cursor())
    assert set(events[EventKind.UPSERT]) == {"Archives 2024/2"}
    assert set(events[EventKind.SEEN]) == {"INBOX/1", "Archives 2024/1"}


async def test_failed_message_is_retried_and_does_not_abort(
    make_config, collect, server: FakeServer
) -> None:
    server.folders["INBOX"] = {1: build_mail("a"), 2: build_mail("b"), 3: build_mail("c")}
    server.fail_fetch = {2}
    connector = make(make_config)
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"INBOX/1", "INBOX/3"}
    server.fail_fetch = set()
    events = await collect(connector, connector.next_cursor())
    assert "INBOX/2" in events[EventKind.UPSERT]
    assert "INBOX/1" in events[EventKind.SEEN]


async def test_oversized_message_skipped(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {1: build_mail("a"), 2: build_mail("big", body="x" * 5000)}
    events = await collect(make(make_config, max_message_mb=0.002))
    assert set(events[EventKind.UPSERT]) == {"INBOX/1"}


async def test_missing_folder_is_fatal(make_config, collect, server: FakeServer) -> None:
    with pytest.raises(ConnectorError, match="Nope"):
        await collect(make(make_config, folders=["Nope"]))
    assert server.logouts == 1  # connection is always closed


async def test_login_failure(make_config, collect, server: FakeServer) -> None:
    server.login_error = "AUTHENTICATIONFAILED"
    connector = make(make_config)
    with pytest.raises(ConnectorError, match="AUTHENTICATIONFAILED"):
        await collect(connector)
    assert not await connector.healthcheck()


async def test_healthcheck_ok(make_config, server: FakeServer) -> None:
    assert await make(make_config).healthcheck()


async def test_plain_imap_when_ssl_disabled(make_config, collect, server: FakeServer) -> None:
    server.folders["INBOX"] = {1: build_mail("a")}
    events = await collect(make(make_config, ssl=False, port=143))
    assert set(events[EventKind.UPSERT]) == {"INBOX/1"}


def test_option_validation(make_config) -> None:
    with pytest.raises(ConnectorError, match="host"):
        ImapConnector(make_config("imap", options={"username": "u", "password": "p"}))
    with pytest.raises(ConnectorError, match="folders"):
        make(make_config, folders=[])
