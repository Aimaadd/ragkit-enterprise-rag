from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ragkit.connectors.notion import NotionConnector, property_text, rich_text
from ragkit.core.errors import ConnectorError
from ragkit.core.registry import resolve

A = "aaaaaaaa-0000-0000-0000-000000000001"  # root page
B = "bbbbbbbb-0000-0000-0000-000000000002"  # sub-page of A
C = "cccccccc-0000-0000-0000-000000000003"  # row of database D
D = "dddddddd-0000-0000-0000-000000000004"  # database
E = "eeeeeeee-0000-0000-0000-000000000005"  # unrelated page
F = "ffffffff-0000-0000-0000-000000000006"  # archived page
G = "99999999-0000-0000-0000-000000000007"  # page nested in a toggle block of A
TOGGLE = "11111111-0000-0000-0000-00000000000a"


def rt(text: str, **ann: Any) -> list[dict[str, Any]]:
    return [{"type": "text", "plain_text": text, "annotations": ann, "href": None}]


def npage(pid: str, title: str, parent: dict[str, Any], edited: str, **extra: Any) -> dict[str, Any]:
    return {
        "object": "page",
        "id": pid,
        "url": f"https://www.notion.so/{pid.replace('-', '')}",
        "created_time": "2024-12-01T00:00:00.000Z",
        "last_edited_time": edited,
        "created_by": {"id": "user-1"},
        "archived": False,
        "parent": parent,
        "properties": {"Name": {"type": "title", "title": rt(title)}},
        **extra,
    }


PAGES = {
    A: npage(A, "Handbook", {"type": "workspace", "workspace": True}, "2025-01-10T10:00:00.000Z"),
    B: npage(B, "Onboarding", {"type": "page_id", "page_id": A}, "2025-01-05T09:00:00.000Z"),
    C: npage(
        C,
        "Ticket 42",
        {"type": "database_id", "database_id": D},
        "2025-01-12T12:00:00.000Z",
        properties={
            "Name": {"type": "title", "title": rt("Ticket 42")},
            "Status": {"type": "status", "status": {"name": "Open"}},
            "Tags": {"type": "multi_select", "multi_select": [{"name": "a"}, {"name": "b"}]},
            "Empty": {"type": "rich_text", "rich_text": []},
        },
    ),
    E: npage(E, "Random", {"type": "workspace", "workspace": True}, "2025-01-11T00:00:00.000Z"),
    F: npage(F, "Gone", {"type": "page_id", "page_id": A}, "2025-01-11T00:00:00.000Z", archived=True),
    G: npage(G, "Nested", {"type": "block_id", "block_id": TOGGLE}, "2025-01-01T00:00:00.000Z"),
}
DATABASE = {
    "object": "database",
    "id": D,
    "title": rt("Tickets"),
    "parent": {"type": "page_id", "page_id": A},
    "archived": False,
}


def block(kind: str, bid: str = "", has_children: bool = False, **data: Any) -> dict[str, Any]:
    return {"object": "block", "id": bid or f"blk-{kind}", "type": kind, "has_children": has_children, kind: data}


BLOCKS: dict[str, list[dict[str, Any]]] = {
    A: [
        block("heading_1", rich_text=rt("Welcome")),
        block("paragraph", rich_text=[
            {"type": "text", "plain_text": "Read ", "annotations": {}, "href": None},
            {"type": "text", "plain_text": "the guide", "annotations": {"bold": True}, "href": "https://x.io/g"},
            {"type": "text", "plain_text": " now", "annotations": {"italic": True}, "href": None},
        ]),
        block("bulleted_list_item", "li1", True, rich_text=rt("First")),
        block("bulleted_list_item", rich_text=rt("Second")),
        block("numbered_list_item", rich_text=rt("One")),
        block("numbered_list_item", rich_text=rt("Two")),
        block("to_do", rich_text=rt("Ship"), checked=True),
        block("code", rich_text=rt("print('hi')"), language="python", caption=[]),
        block("callout", rich_text=rt("Careful"), icon={"type": "emoji", "emoji": "⚠️"}),
        block("quote", rich_text=rt("Be kind")),
        block("toggle", TOGGLE, True, rich_text=rt("More")),
        block("divider"),
        block("table", "tbl", True, table_width=2, has_column_header=True),
        block("child_page", B, title="Onboarding"),
        block("image", external={"url": "https://img/x.png"}, caption=rt("Logo")),
        block("column_list", "cols", True),
        block("synced_block", "sync", True, synced_from=None),
        block("unsupported_thing"),
    ],
    "li1": [block("bulleted_list_item", rich_text=rt("Nested"))],
    TOGGLE: [block("paragraph", rich_text=rt("Hidden text"))],
    "tbl": [
        {"type": "table_row", "table_row": {"cells": [rt("Col A"), rt("Col|B")]}, "id": "r1", "object": "block"},
        {"type": "table_row", "table_row": {"cells": [rt("1"), rt("2")]}, "id": "r2", "object": "block"},
    ],
    "cols": [block("column", "col1", True)],
    "col1": [block("paragraph", rich_text=rt("In column"))],
    "sync": [block("paragraph", rich_text=rt("Synced"))],
    B: [block("paragraph", rich_text=rt("Day one"))],
    C: [block("paragraph", rich_text=rt("Printer broken"))],
    E: [block("paragraph", rich_text=rt("secret"))],
    G: [block("paragraph", rich_text=rt("deep"))],
}
BLOCK_PARENTS = {TOGGLE: {"type": "page_id", "page_id": A}}


def _setup(router, *, search=None, blocks=None):  # noqa: ANN001
    objects = [PAGES[A], PAGES[B], PAGES[C], PAGES[E], PAGES[F], PAGES[G], DATABASE]

    def default_search(request: httpx.Request) -> Any:
        body = json.loads(request.content)
        if not body.get("start_cursor"):
            return {"results": objects[:3], "has_more": True, "next_cursor": "c2"}
        return {"results": objects[3:], "has_more": False, "next_cursor": None}

    router.post(r"/v1/search", search or default_search)
    store = blocks or BLOCKS

    def children(request: httpx.Request) -> Any:
        bid = request.url.path.split("/")[-2]
        if bid not in store:
            return httpx.Response(404, json={"object": "error", "code": "object_not_found"})
        return {"results": store[bid], "has_more": False}

    router.get(r"/v1/blocks/[^/]+/children", children)
    router.get(
        r"/v1/blocks/[^/]+",
        lambda r: {"id": r.url.path.split("/")[-1], "parent": BLOCK_PARENTS[r.url.path.split("/")[-1]]},
    )
    router.get(r"/v1/pages/[^/]+", lambda r: PAGES.get(r.url.path.split("/")[-1]) or httpx.Response(404, json={}))
    router.get(r"/v1/databases/[^/]+", lambda r: DATABASE if r.url.path.endswith(D) else httpx.Response(404, json={}))


def _connector(make_config, router, **options):  # noqa: ANN001
    options.setdefault("token", "secret_x")
    options.setdefault("rate_limit_per_sec", None)  # no throttling in tests
    cfg = make_config("notion", options=options, default_acl=["group:notion"], metadata={"team": "wiki"})
    return NotionConnector(cfg, transport=router.transport)


async def test_full_sync_markdown_conversion_and_search_paging(router, make_config, collect, by_kind):
    _setup(router)
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn))
    docs = {e.source_id: e.document for e in events["upsert"]}
    assert set(docs) == {A, B, C, E, G}  # F is archived
    assert [e.source_id for e in events["delete"]] == [F]
    assert not events["seen"]

    doc = docs[A]
    md = doc.content.decode()
    assert doc.mime_type == "text/markdown" and doc.title == "Handbook"
    assert md.startswith("# Handbook\n\n# Welcome\n\n")
    assert "Read [**the guide**](https://x.io/g) *now*" in md
    assert "- First\n  - Nested\n- Second" in md
    assert "1. One\n2. Two" in md
    assert "- [x] Ship" in md
    assert "```python\nprint('hi')\n```" in md
    assert "> ⚠️ Careful" in md and "> Be kind" in md
    assert "- More\n  Hidden text" in md
    assert "---" in md
    assert "| Col A | Col\\|B |\n| --- | --- |\n| 1 | 2 |" in md
    assert f"[Onboarding](https://www.notion.so/{B.replace('-', '')})" in md
    assert "![Logo](https://img/x.png)" in md
    assert "In column" in md and "Synced" in md
    assert "unsupported" not in md
    assert doc.url.startswith("https://www.notion.so/") and doc.version == "2025-01-10T10:00:00.000Z"
    assert doc.acl == [] and doc.metadata["team"] == "wiki"  # default_acl applies downstream
    assert docs[B].metadata["breadcrumb"] == "Handbook" and docs[B].metadata["parent_id"] == A

    row = docs[C].content.decode()
    assert "- **Status:** Open" in row and "- **Tags:** a, b" in row and "Empty" not in row
    assert "Printer broken" in row
    assert docs[C].metadata["breadcrumb"] == "Handbook > Tickets"

    search_calls = [r for r in router.calls if r.url.path == "/v1/search"]
    assert len(search_calls) == 2
    assert search_calls[0].headers["Notion-Version"] == "2022-06-28"
    assert search_calls[0].headers["Authorization"] == "Bearer secret_x"
    assert conn.emits_deletes is False
    assert json.loads(conn.next_cursor())["since"] == "2025-01-12T12:00:00.000Z"


async def test_scope_roots_follow_parent_chain_including_block_parents(router, make_config, collect, by_kind):
    _setup(router)
    conn = _connector(make_config, router, root_page_ids=[A.replace("-", "")], database_ids=[D])
    events = by_kind(await collect(conn))
    assert {e.source_id for e in events["upsert"]} == {A, B, C, G}  # not E (workspace-level)
    assert E not in {e.source_id for e in events["seen"]}


async def test_incremental_seen_for_unchanged_and_delete_for_archived(router, make_config, collect, by_kind):
    _setup(router)
    conn = _connector(make_config, router)
    cursor = json.dumps({"since": "2025-01-08T00:00:00.000Z"})
    events = by_kind(await collect(conn, cursor))
    assert sorted(e.source_id for e in events["upsert"]) == sorted([A, C, E])
    assert sorted(e.source_id for e in events["seen"]) == sorted([B, G])
    assert [e.source_id for e in events["delete"]] == [F]
    fetched = {r.url.path.split("/")[-2] for r in router.calls if r.url.path.endswith("/children")}
    assert B not in fetched and G not in fetched  # unchanged pages' blocks are not re-read


async def test_failing_page_does_not_abort_and_is_retried(router, make_config, collect, by_kind):
    blocks = {k: v for k, v in BLOCKS.items() if k != C}  # children of C -> 404
    _setup(router, blocks=blocks)
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn, json.dumps({"since": "2025-01-08T00:00:00.000Z"})))
    assert sorted(e.source_id for e in events["upsert"]) == sorted([A, E])
    assert C in {e.source_id for e in events["seen"]}  # stale copy kept, not reconciled away
    state = json.loads(conn.next_cursor())
    assert state["retry"] == {C: 1}

    # C is unchanged since the cursor, yet it is retried; once readable it is upserted.
    router.routes = [r for r in router.routes if "children" not in r[1].pattern]
    _setup_children = lambda r: {"results": BLOCKS[r.url.path.split("/")[-2]], "has_more": False}  # noqa: E731
    router.get(r"/v1/blocks/[^/]+/children", _setup_children)
    conn2 = _connector(make_config, router)
    cursor = json.dumps({"since": "2025-01-20T00:00:00.000Z", "retry": {C: 1}})
    events2 = by_kind(await collect(conn2, cursor))
    assert [e.source_id for e in events2["upsert"]] == [C]
    assert json.loads(conn2.next_cursor())["retry"] == {}


async def test_listing_failure_raises(router, make_config, collect):
    router.post(r"/v1/search", (500, {"message": "down"}))
    with pytest.raises(ConnectorError):
        await collect(_connector(make_config, router))


async def test_block_children_pagination(router, make_config, collect):
    _setup(router, search=lambda r: {"results": [PAGES[B]], "has_more": False})
    pages = {
        None: {"results": [block("paragraph", rich_text=rt("p1"))], "has_more": True, "next_cursor": "n"},
        "n": {"results": [block("paragraph", rich_text=rt("p2"))], "has_more": False},
    }
    router.routes = [r for r in router.routes if "children" not in r[1].pattern]
    router.get(r"/v1/blocks/[^/]+/children", lambda r: pages[r.url.params.get("start_cursor")])
    (event,) = await collect(_connector(make_config, router))
    assert event.document.content.decode().endswith("p1\n\np2\n")


async def test_depth_limit_and_healthcheck(router, make_config, collect):
    deep = {B: [block("toggle", "t1", True, rich_text=rt("L1"))], "t1": [block("paragraph", rich_text=rt("too deep"))]}
    _setup(router, search=lambda r: {"results": [PAGES[B]], "has_more": False}, blocks=deep)
    (event,) = await collect(_connector(make_config, router, max_block_depth=1))
    md = event.document.content.decode()
    assert "L1" in md and "too deep" not in md
    router.get(r"/v1/users/me", {"object": "user"})
    assert await _connector(make_config, router).healthcheck() is True
    router.routes.clear()
    assert await _connector(make_config, router).healthcheck() is False


def test_rich_text_and_property_helpers():
    assert rich_text([{"type": "text", "plain_text": " x ", "annotations": {"code": True}}]) == " `x` "
    assert rich_text([{"type": "equation", "plain_text": "E", "equation": {"expression": "a^2"}}]) == "$a^2$"
    assert property_text({"type": "date", "date": {"start": "2025-01-01", "end": "2025-01-02"}}) == "2025-01-01 → 2025-01-02"
    assert property_text({"type": "people", "people": [{"name": "Ann"}]}) == "Ann"
    assert property_text({"type": "formula", "formula": {"type": "number", "number": 3}}) == "3"
    assert property_text({"type": "unique_id", "unique_id": {"prefix": "TK", "number": 7}}) == "TK-7"
    assert property_text({"type": "relation", "relation": [{"id": "x"}]}) == ""


def test_options_and_registry(make_config):
    with pytest.raises(ConnectorError, match="token"):
        NotionConnector(make_config("notion", options={}))
    assert resolve("connector", "notion") is NotionConnector
    default = NotionConnector(make_config("notion", options={"token": "t"}))
    assert default.http.limiter.interval == pytest.approx(1 / 3)
