import base64
import re

import pytest

from ragkit.connectors import servicenow
from ragkit.connectors.servicenow import ServiceNowConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus
from ragkit.core.registry import resolve

INSTANCE = "https://acme.service-now.com"
KB = "/api/now/table/kb_knowledge"


def val(value, display=None):
    return {"value": value, "display_value": display if display is not None else value}


def kb(number, state, updated, *, text="<p>body</p>", criteria="", base=("kb1", "IT Knowledge"), **extra):
    return {
        "sys_id": val(f"id-{number}"),
        "number": val(number),
        "short_description": val(f"Article {number}"),
        "text": val(text),
        "wiki": val(""),
        "workflow_state": val(state, state.capitalize()),
        "valid_to": val(extra.pop("valid_to", "")),
        "kb_knowledge_base": val(*base),
        "kb_category": val("cat1", "VPN"),
        "author": val("u1", "Alice Martin"),
        "language": val("fr"),
        "active": val(extra.pop("active", "true")),
        "published": val("2026-10-01"),
        "can_read_user_criteria": val(criteria),
        "sys_updated_on": val(updated),
        **extra,
    }


RECORDS = [
    kb(
        "KB0010001", "published", "2026-11-18 09:00:00",
        text="<h1>Reset VPN</h1><p>Ouvrir le <b>portail</b>.</p><ul><li>étape A</li></ul>",
        criteria="crit-it,crit-unknown", valid_to="2027-01-31",
    ),  # fmt: skip
    kb("KB0010002", "retired", "2026-11-19 09:00:00"),
    kb("KB0010003", "draft", "2026-11-20 09:00:00", base=("kb2", "HR")),
    kb("KB0010004", "published", "2026-11-21 09:00:00", text="<p>BOOM</p>"),
    kb("KB0010005", "published", "2026-11-22 09:00:00", active="false"),
]


def table_handler(records, calls=None):
    def handler(request):
        p = request.url.params
        query = p["sysparm_query"]
        selected = records
        m = re.search(r"sys_updated_on>=([\d\- :]+?)\^", query + "^")
        if m:
            selected = [r for r in records if r["sys_updated_on"]["value"] >= m.group(1)]
        if calls is not None:
            calls.append(query)
        offset, limit = int(p["sysparm_offset"]), int(p["sysparm_limit"])
        fields = p["sysparm_fields"].split(",")
        page = [{k: v for k, v in r.items() if k in fields} for r in selected[offset : offset + limit]]
        return {"result": page}

    return handler


def connector(cfg, router, **opts):
    options = {
        "instance_url": INSTANCE,
        "username": "svc",
        "password": "pw",
        "page_size": 2,
        "user_criteria_acl": {"crit-it": ["group:it"]},
        "knowledge_base_acl": {"HR": ["group:hr"]},
        **opts,
    }
    return ServiceNowConnector(cfg("servicenow", **options), transport=router.transport)


@pytest.fixture
def patched_html(monkeypatch):
    real = servicenow.html_to_markdown

    def maybe_boom(html, heading_offset=0):
        if html and "BOOM" in html:
            raise RuntimeError("cannot render")
        return real(html, heading_offset)

    monkeypatch.setattr(servicenow, "html_to_markdown", maybe_boom)


def test_registered():
    assert resolve("connector", "servicenow") is ServiceNowConnector


async def test_full_sync_kb_with_pagination(cfg, router, collect, h, patched_html):
    router.add(KB, table_handler(RECORDS))
    events, cursor = await collect(connector(cfg, router))
    ev = h.by_id(events)

    assert len(router.calls(KB)) == 3  # 5 records / page_size 2, offsets 0, 2, 4
    assert [router.param(r, "sysparm_offset") for r in router.calls(KB)] == ["0", "2", "4"]
    assert router.requests[0].headers["Authorization"] == "Basic " + base64.b64encode(b"svc:pw").decode()
    assert router.param(router.requests[0], "sysparm_query") == "ORDERBYsys_updated_on^ORDERBYsys_id"
    assert h.kinds(events) == {
        "kb_knowledge:id-KB0010001": "upsert",
        "kb_knowledge:id-KB0010002": "upsert",
        "kb_knowledge:id-KB0010003": "upsert",
        "kb_knowledge:id-KB0010004": "seen",  # failing item: kept, sync goes on
        "kb_knowledge:id-KB0010005": "upsert",
    }

    d1 = ev["kb_knowledge:id-KB0010001"].document
    md = d1.content.decode()
    assert md.startswith("# KB0010001 Article KB0010001")
    assert "| Base de connaissances | IT Knowledge |" in md and "| Catégorie | VPN |" in md
    assert "## Reset VPN" in md and "**portail**" in md and "- étape A" in md
    assert d1.status is DocumentStatus.ACTIVE and d1.valid_to.isoformat() == "2027-01-31"
    assert d1.url == f"{INSTANCE}/kb_view.do?sysparm_article=KB0010001"
    # mapped criteria -> principals; unmapped criteria -> placeholder (never public)
    assert d1.acl == ["group:it", "servicenow-criteria:crit-unknown"]
    assert d1.metadata["knowledge_base"] == "IT Knowledge" and d1.metadata["env"] == "test"
    assert d1.language == "fr" and d1.owner == "Alice Martin"

    assert ev["kb_knowledge:id-KB0010002"].document.status is DocumentStatus.OBSOLETE
    d3 = ev["kb_knowledge:id-KB0010003"].document
    assert d3.status is DocumentStatus.DRAFT and d3.acl == ["group:hr"]  # KB-level fallback
    assert ev["kb_knowledge:id-KB0010005"].document.status is DocumentStatus.OBSOLETE  # inactive
    assert ev["kb_knowledge:id-KB0010002"].document.acl == ["group:everyone"]  # default_acl

    # cursor stops before the failed article so it is retried
    assert h.cursor_of(cursor) == {"kb_knowledge": "2026-11-21 09:00:00"}


async def test_incremental_uses_cursor_and_lists_ids(cfg, router, collect, h):
    queries: list[str] = []
    router.add(KB, table_handler(RECORDS[:3] + RECORDS[4:], queries))
    cursor = '{"kb_knowledge":"2026-11-20 09:00:00"}'
    events, new_cursor = await collect(connector(cfg, router), cursor)

    assert queries[0] == "sys_updated_on>=2026-11-20 08:55:00^ORDERBYsys_updated_on^ORDERBYsys_id"
    assert queries[-1] == "ORDERBYsys_id"  # reconciliation listing, no date filter
    kinds = h.kinds(events)
    assert kinds["kb_knowledge:id-KB0010003"] == "upsert"
    assert kinds["kb_knowledge:id-KB0010005"] == "upsert"
    assert kinds["kb_knowledge:id-KB0010001"] == "seen" and kinds["kb_knowledge:id-KB0010002"] == "seen"
    assert len(events) == 4
    assert h.cursor_of(new_cursor) == {"kb_knowledge": "2026-11-22 09:00:00"}


async def test_oauth_client_credentials_token_cached(cfg, router, collect):
    router.add(
        "/oauth_token.do",
        {"access_token": "T0K", "expires_in": 1800},
        method="POST",
    )
    router.add(KB, table_handler(RECORDS[:1]))
    conn = ServiceNowConnector(
        cfg("servicenow", instance_url=INSTANCE, client_id="cid", client_secret="sec", page_size=1),
        transport=router.transport,
    )
    events, _ = await collect(conn)
    assert len(events) == 1
    assert all(r.headers["Authorization"] == "Bearer T0K" for r in router.calls(KB))
    assert len(router.calls("/oauth_token.do")) == 1
    assert b"grant_type=client_credentials" in router.calls("/oauth_token.do")[0].content


async def test_incident_and_problem_tables(cfg, router, collect, h):
    inc = {
        "sys_id": val("inc1"), "number": val("INC001"), "short_description": val("Imprimante HS"),
        "description": val("L'imprimante <b>ne répond plus</b>"), "close_notes": val("Remplacé le toner"),
        "state": val("7", "Closed"), "category": val("hw", "Matériel"), "priority": val("3", "Moyenne"),
        "assignment_group": val("g1", "Support N1"), "opened_at": val("2026-11-01 08:00:00"),
        "resolved_at": val("2026-11-02 08:00:00"), "sys_updated_on": val("2026-11-02 08:00:00"),
    }  # fmt: skip
    cancelled = dict(inc, sys_id=val("inc2"), number=val("INC002"), state=val("8", "Canceled"))
    queries: list[str] = []
    router.add("/api/now/table/incident", table_handler([inc, cancelled], queries))
    router.add("/api/now/table/problem", table_handler([]))
    conn = connector(
        cfg, router, tables=["incident", "problem"], query="active=true",
        table_queries={"problem": "state=107"}, table_acl={"incident": ["group:support"]},
        fields=["u_site"],
    )  # fmt: skip
    events, cursor = await collect(conn)
    ev = h.by_id(events)
    assert queries[0].startswith("active=true^ORDERBY")
    doc = ev["incident:inc1"].document
    md = doc.content.decode()
    assert "# INC001 Imprimante HS" in md and "| Groupe d'affectation | Support N1 |" in md
    assert "## Notes de résolution\n\nRemplacé le toner" in md and "**ne répond plus**" in md
    assert doc.acl == ["group:support"] and doc.status is DocumentStatus.ACTIVE
    assert doc.url == f"{INSTANCE}/nav_to.do?uri=incident.do?sys_id=inc1"
    assert ev["incident:inc2"].document.status is DocumentStatus.OBSOLETE
    assert "state=107" in router.param(router.calls("/api/now/table/problem")[0], "sysparm_query")
    assert "u_site" in router.param(router.calls("/api/now/table/incident")[0], "sysparm_fields")
    assert set(h.cursor_of(cursor)) == {"incident", "problem"}


async def test_http_error_is_fatal(cfg, router, collect):
    router.add(KB, {"error": {"message": "User Not Authenticated"}}, status=401)
    with pytest.raises(ConnectorError, match="401"):
        await collect(connector(cfg, router))


async def test_healthcheck(cfg, router):
    router.add(KB, {"result": []})
    assert await connector(cfg, router).healthcheck() is True
    router.add(KB, {}, status=403)
    assert await connector(cfg, router).healthcheck() is False


def test_option_validation(cfg):
    with pytest.raises(ConnectorError, match="username"):
        ServiceNowConnector(cfg("servicenow", instance_url=INSTANCE))
    with pytest.raises(ConnectorError, match="tables"):
        ServiceNowConnector(cfg("servicenow", instance_url=INSTANCE, access_token="t", tables=[]))
