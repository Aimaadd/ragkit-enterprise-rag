from __future__ import annotations

from uuid import uuid4

from ragkit.core.models import Chunk


async def test_list_and_read_own_conversation(client, services, seed_conversation, hdr):
    conv, _ = await seed_conversation(services.metadata, "alice@corp.com")
    await seed_conversation(services.metadata, "bob@corp.com")

    listed = (await client.get("/v1/conversations", headers=hdr.alice)).json()
    assert [c["id"] for c in listed] == [str(conv.id)]

    msgs = (await client.get(f"/v1/conversations/{conv.id}/messages", headers=hdr.alice)).json()
    assert {m["role"] for m in msgs} == {"user", "assistant"}


async def test_foreign_conversation_is_404(client, services, seed_conversation, hdr):
    conv, _ = await seed_conversation(services.metadata, "bob@corp.com")
    foreign = await client.get(f"/v1/conversations/{conv.id}/messages", headers=hdr.alice)
    unknown = await client.get(f"/v1/conversations/{uuid4()}/messages", headers=hdr.alice)
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.json()["error"]["message"] == unknown.json()["error"]["message"]
    deleted = await client.delete(f"/v1/conversations/{conv.id}", headers=hdr.alice)
    assert deleted.status_code == 404 and conv.id in services.metadata.conversations


async def test_delete_conversation(client, services, seed_conversation, hdr):
    conv, _ = await seed_conversation(services.metadata, "alice@corp.com")
    r = await client.delete(f"/v1/conversations/{conv.id}", headers=hdr.alice)
    assert r.status_code == 204
    assert conv.id not in services.metadata.conversations
    assert "conversation_delete" in services.metadata.actions()


async def test_delete_foreign_conversation_is_hidden(client, services, seed_conversation, hdr):
    conv, _ = await seed_conversation(services.metadata, "alice@corp.com")
    r = await client.delete(f"/v1/conversations/{conv.id}", headers=hdr.bob)
    assert r.status_code == 404
    assert conv.id in services.metadata.conversations


async def test_feedback_rating(client, services, seed_conversation, hdr):
    _, msg = await seed_conversation(services.metadata, "alice@corp.com")
    r = await client.post("/v1/feedback", json={"message_id": str(msg.id), "score": 1, "comment": "top"},
                          headers=hdr.alice)
    assert r.status_code == 200
    user_id, fb = services.metadata.feedback[0]
    assert user_id == "alice@corp.com" and fb.score == 1 and fb.comment == "top"
    assert "documentation_gap" not in services.metadata.actions()


async def test_feedback_on_foreign_or_unknown_message_is_404(client, services, seed_conversation, hdr):
    _, msg = await seed_conversation(services.metadata, "bob@corp.com")
    for message_id in (msg.id, uuid4()):
        r = await client.post("/v1/feedback", json={"message_id": str(message_id), "score": -1},
                              headers=hdr.alice)
        assert r.status_code == 404
    assert services.metadata.feedback == []


async def test_feedback_user_message_rejected_and_comment_capped(client, services, seed_conversation, hdr):
    conv, msg = await seed_conversation(services.metadata, "alice@corp.com")
    user_msg = next(m for m in services.metadata.messages.values()
                    if m.conversation_id == conv.id and m.role == "user")
    r = await client.post("/v1/feedback", json={"message_id": str(user_msg.id)}, headers=hdr.alice)
    assert r.status_code == 422
    r = await client.post("/v1/feedback",
                          json={"message_id": str(msg.id), "comment": "x" * 2001}, headers=hdr.alice)
    assert r.status_code == 422


async def test_obsolete_source_creates_documentation_gap(client, services, seed_conversation, hdr, doc_ids, caplog):
    _, msg = await seed_conversation(services.metadata, "alice@corp.com")
    chunk_id = msg.citations[0].chunk_id
    with caplog.at_level("WARNING"):
        r = await client.post(
            "/v1/feedback",
            json={"message_id": str(msg.id), "kind": "obsolete_source", "chunk_id": str(chunk_id),
                  "score": -1, "comment": "périmé"},
            headers=hdr.alice,
        )
    assert r.status_code == 200
    gap = next(e for e in services.metadata.audit_events if e.action == "documentation_gap")
    assert gap.resource_ids == [str(doc_ids.public)]
    assert gap.details["owner"] == "rh@corp.com" and gap.details["kind"] == "obsolete_source"
    assert "documentation gap" in caplog.text and "rh@corp.com" in caplog.text


async def test_wrong_source_resolves_document_through_chunk_store(client, services, seed_conversation,
                                                                  hdr, doc_ids):
    _, msg = await seed_conversation(services.metadata, "alice@corp.com", with_citation=False)
    orphan = Chunk(document_id=doc_ids.private, chunk_index=0, content="x")
    services.metadata.chunks[orphan.id] = orphan
    r = await client.post(
        "/v1/feedback",
        json={"message_id": str(msg.id), "kind": "wrong_source", "chunk_id": str(orphan.id)},
        headers=hdr.alice,
    )
    assert r.status_code == 200
    gap = next(e for e in services.metadata.audit_events if e.action == "documentation_gap")
    assert gap.resource_ids == [str(doc_ids.private)] and gap.details["owner"] == "cfo@corp.com"
