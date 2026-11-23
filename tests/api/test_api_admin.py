from __future__ import annotations

import asyncio

from ragkit.core.models import IngestionFailure, utcnow


async def wait_job(client, job_id: str, headers, *, until=("succeeded", "failed")) -> dict:
    for _ in range(100):
        job = (await client.get(f"/v1/admin/jobs/{job_id}", headers=headers)).json()
        if job["status"] in until:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job stuck: {job}")


async def test_admin_endpoints_require_admin(client, hdr):
    calls = [
        ("post", "/v1/admin/sync", {"json": {}}),
        ("post", "/v1/admin/reindex", {"json": {}}),
        ("get", "/v1/admin/connectors", {}),
        ("get", "/v1/admin/failures", {}),
        ("get", "/v1/admin/jobs/abc", {}),
        ("post", "/v1/admin/purge-conversations", {"json": {}}),
    ]
    for method, url, kwargs in calls:
        r = await getattr(client, method)(url, headers=hdr.alice, **kwargs)
        assert r.status_code == 403, url


async def test_sync_connector_runs_as_job(client, pipeline, services, hdr):
    pipeline.gate = asyncio.Event()
    r = await client.post("/v1/admin/sync", json={"connector": "wiki", "full": True}, headers=hdr.admin)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    running = await wait_job(client, job_id, hdr.admin, until=("running",))
    assert running["finished_at"] is None
    pipeline.gate.set()
    job = await wait_job(client, job_id, hdr.admin)
    assert job["status"] == "succeeded" and job["result"]["upserted"] == 2
    assert pipeline.calls == [("sync_connector", ("wiki", True, False))]
    assert "admin_sync" in services.metadata.actions()


async def test_sync_all_and_unknown_connector(client, pipeline, hdr):
    r = await client.post("/v1/admin/sync", json={}, headers=hdr.admin)
    job = await wait_job(client, r.json()["job_id"], hdr.admin)
    assert job["status"] == "succeeded" and job["result"][0]["connector"] == "wiki"
    assert ("sync_all", False) in pipeline.calls
    bad = await client.post("/v1/admin/sync", json={"connector": "nope"}, headers=hdr.admin)
    assert bad.status_code == 404


async def test_failed_job_reports_error(client, pipeline, hdr):
    pipeline.fail = True
    r = await client.post("/v1/admin/sync", json={"connector": "wiki"}, headers=hdr.admin)
    job = await wait_job(client, r.json()["job_id"], hdr.admin)
    assert job["status"] == "failed" and "sync exploded" in job["error"]
    assert (await client.get("/v1/admin/jobs/unknown", headers=hdr.admin)).status_code == 404


async def test_reindex_job(client, pipeline, hdr, doc_ids):
    r = await client.post("/v1/admin/reindex", json={"document_ids": [str(doc_ids.public)]},
                          headers=hdr.admin)
    assert r.status_code == 202
    job = await wait_job(client, r.json()["job_id"], hdr.admin)
    assert job["result"] == {"reindexed": 42}
    assert pipeline.calls[-1] == ("reindex", [doc_ids.public])
    jobs = (await client.get("/v1/admin/jobs", headers=hdr.admin)).json()
    assert [j["id"] for j in jobs] == [job["id"]]


async def test_connectors_listing(client, services, hdr):
    services.metadata.cursors["wiki"] = "cursor-1"
    services.connectors["wiki"].healthy = False
    rows = {c["name"]: c for c in (await client.get("/v1/admin/connectors", headers=hdr.admin)).json()}
    assert rows["wiki"] == {
        "name": "wiki", "type": "filesystem", "enabled": True, "schedule": "15m",
        "cursor": "cursor-1", "healthcheck": False,
    }
    assert rows["off"]["enabled"] is False and rows["off"]["healthcheck"] is None


async def test_failures_listing(client, services, hdr):
    services.metadata.failures = [
        IngestionFailure(connector="wiki", source_id="a", stage="parse", error="bad pdf"),
        IngestionFailure(connector="other", source_id="b", stage="embed", error="timeout"),
    ]
    rows = (await client.get("/v1/admin/failures?connector=wiki", headers=hdr.admin)).json()
    assert [r["source_id"] for r in rows] == ["a"]


async def test_purge_conversations_uses_retention_setting(client, services, settings, hdr):
    settings.api.conversation_retention_days = 30
    before = utcnow()
    r = await client.post("/v1/admin/purge-conversations", json={}, headers=hdr.admin)
    assert r.json() == {"purged": 3, "retention_days": 30}
    delta = before - services.metadata.purged_before
    assert 29.9 < delta.total_seconds() / 86400 < 30.1
    r = await client.post("/v1/admin/purge-conversations", json={"days": 7}, headers=hdr.admin)
    assert r.json()["retention_days"] == 7


async def test_erase_my_data(client, services, seed_conversation, hdr):
    await seed_conversation(services.metadata, "alice@corp.com")
    await seed_conversation(services.metadata, "bob@corp.com")
    r = await client.delete("/v1/me/data", headers=hdr.alice)
    assert r.json() == {"deleted": 1}
    assert all(c.user_id == "bob@corp.com" for c in services.metadata.conversations.values())
    event = next(e for e in services.metadata.audit_events if e.action == "gdpr_erasure")
    assert "alice" not in event.model_dump_json()
