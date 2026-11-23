from __future__ import annotations

from uuid import uuid4

from ragkit.core.errors import IngestionError


async def test_document_metadata_with_access(client, services, hdr, doc_ids):
    r = await client.get(f"/v1/documents/{doc_ids.public}", headers=hdr.alice)
    body = r.json()
    assert r.status_code == 200 and body["title"] == "Politique RH"
    assert "acl" not in body or body["acl"] is None  # ACL only exposed to admins
    assert "raw_object_key" not in body and "content_hash" not in body
    assert "document_view" in services.metadata.actions()


async def test_admin_sees_acl(client, hdr, doc_ids):
    body = (await client.get(f"/v1/documents/{doc_ids.public}", headers=hdr.admin)).json()
    assert body["acl"] == ["public"] and body["connector"] == "wiki"


async def test_forbidden_and_unknown_are_indistinguishable(client, hdr, doc_ids):
    forbidden = await client.get(f"/v1/documents/{doc_ids.private}", headers=hdr.alice)
    unknown = await client.get(f"/v1/documents/{uuid4()}", headers=hdr.alice)
    assert forbidden.status_code == unknown.status_code == 404
    forbidden_body = forbidden.json()["error"]
    unknown_body = unknown.json()["error"]
    assert forbidden_body["message"] == unknown_body["message"]
    allowed = await client.get(f"/v1/documents/{doc_ids.private}", headers=hdr.bob)
    assert allowed.status_code == 200


async def test_raw_download_acl_and_audit(client, services, hdr, doc_ids):
    ok = await client.get(f"/v1/documents/{doc_ids.public}/raw", headers=hdr.alice)
    assert ok.status_code == 200 and ok.content == b"contenu RH"
    assert ok.headers["content-type"].startswith("text/plain")
    assert "attachment" in ok.headers["content-disposition"] and "rh.txt" in ok.headers["content-disposition"]
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert "document_download" in services.metadata.actions()

    denied = await client.get(f"/v1/documents/{doc_ids.private}/raw", headers=hdr.alice)
    assert denied.status_code == 404 and b"finance" not in denied.content


async def test_raw_missing_object_is_404(client, services, hdr, doc_ids):
    del services.objects.data["raw/rh.txt"]
    r = await client.get(f"/v1/documents/{doc_ids.public}/raw", headers=hdr.alice)
    assert r.status_code == 404


async def test_upload_defaults_to_private_acl(client, pipeline, services, hdr):
    r = await client.post(
        "/v1/documents", files={"file": ("../../etc/note.txt", b"bonjour", "text/plain")},
        data={"title": "Ma note"}, headers=hdr.alice,
    )
    assert r.status_code == 201 and r.json()["title"] == "Ma note"
    call = next(c for n, c in pipeline.calls if n == "ingest_bytes")
    assert call["acl"] == ["user:alice@corp.com"]
    assert call["filename"] == "note.txt"  # path components stripped
    assert call["metadata"]["uploaded_by"] == "alice@corp.com"
    assert "document_upload" in services.metadata.actions()


async def test_upload_acl_requires_admin(client, pipeline, hdr):
    files = {"file": ("a.txt", b"x", "text/plain")}
    denied = await client.post("/v1/documents", files=files, data={"acl": "public"}, headers=hdr.alice)
    assert denied.status_code == 403
    ok = await client.post("/v1/documents", files=files, data={"acl": "public, finance"}, headers=hdr.admin)
    assert ok.status_code == 201
    assert next(c for n, c in pipeline.calls if n == "ingest_bytes")["acl"] == ["public", "finance"]


async def test_upload_rejects_empty_oversized_and_unparseable(client, pipeline, hdr, monkeypatch):
    from ragkit.api.routes import documents

    empty = await client.post("/v1/documents", files={"file": ("a.txt", b"", "text/plain")}, headers=hdr.alice)
    assert empty.status_code == 422

    monkeypatch.setattr(documents, "MAX_UPLOAD_BYTES", 10)
    big = await client.post("/v1/documents", files={"file": ("a.txt", b"x" * 50, "text/plain")}, headers=hdr.alice)
    assert big.status_code == 413

    async def boom(**kwargs):
        raise IngestionError("cannot parse /tmp/secret")

    pipeline.ingest_bytes = boom
    bad = await client.post("/v1/documents", files={"file": ("a.txt", b"xx", "text/plain")}, headers=hdr.alice)
    assert bad.status_code == 422 and "secret" not in bad.text
