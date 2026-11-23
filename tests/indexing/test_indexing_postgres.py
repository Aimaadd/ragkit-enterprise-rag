"""pgvector / pg_fts specifics (needs the docker postgres: RAGKIT_INTEGRATION=1)."""

import re
import uuid

import pytest

from ragkit.core.models import SearchFilters
from ragkit.indexing.lexical.pg_fts import PgFtsIndex, strip_stopwords
from ragkit.indexing.vector.pgvector import PgVectorIndex, table_name

F = SearchFilters(principals=["public"])


def test_table_name_slug_and_length():
    assert table_name("BAAI/bge-m3", 1024) == "chunk_embeddings_baai_bge_m3_1024"
    long = table_name("a" * 200 + "/model", 3072)
    assert len(long) <= 63 and re.fullmatch(r"[a-z0-9_]+", long) and long.endswith("_3072")
    assert table_name("a" * 200 + "x", 8) != table_name("a" * 200 + "y", 8)  # hash keeps them apart


def test_strip_stopwords_keeps_operators():
    assert strip_stopwords("les politiques de la sécurité") == "politiques sécurité"
    assert strip_stopwords('"de la" -le budget or finance') == '"de la" -le budget or finance'
    assert strip_stopwords("the policy") == "policy"


@pytest.mark.integration
async def test_per_model_tables_for_blue_green(pg_db, chunk_factory):
    a = PgVectorIndex(dsn=pg_db.dsn)
    b = PgVectorIndex(dsn=pg_db.dsn)
    await a.ensure_schema(4, "model-a")
    await a.ensure_schema(4, "model-a")  # idempotent
    await b.ensure_schema(6, "Model B/v2")
    assert (a.table, b.table) == ("chunk_embeddings_model_a_4", "chunk_embeddings_model_b_v2_6")
    pg_db.tables += [a.table, b.table]
    c = chunk_factory("contenu commun")
    await pg_db.write([c])
    await a.upsert([c.model_copy(update={"embedding": [1, 0, 0, 0]})])
    await b.upsert([c.model_copy(update={"embedding": [0, 1, 0, 0, 0, 0]})])
    assert [r.chunk_id for r in await a.search([1, 0, 0, 0], F, 5)] == [c.id]
    assert (await b.search([0, 1, 0, 0, 0, 0], F, 5))[0].score == pytest.approx(1.0)
    await a.aclose()
    await b.aclose()


@pytest.mark.integration
async def test_embeddings_follow_the_chunk_lifecycle(pg_db, chunk_factory):
    idx = PgVectorIndex(dsn=pg_db.dsn)
    await idx.ensure_schema(4, "model-a")
    pg_db.tables.append(idx.table)
    c1, c2 = chunk_factory("un"), chunk_factory("deux")
    await pg_db.write([c1, c2])
    await idx.upsert([c.model_copy(update={"embedding": [1, 1, 0, 0]}) for c in (c1, c2)])

    async def count() -> int:
        async with idx.pg.connection() as conn:
            cur = await conn.execute(
                f"SELECT count(*) FROM {idx.table} WHERE chunk_id = ANY(%s)", ([c1.id, c2.id],)
            )
            return (await cur.fetchone())[0]

    assert await count() == 2
    await idx.delete_document(c1.document_id)  # explicit delete, chunk rows still there
    assert await count() == 1
    await pg_db.delete_rows(c2.document_id)  # ON DELETE CASCADE from the metadata tables
    assert await count() == 0
    await idx.aclose()


@pytest.mark.integration
async def test_more_than_2000_dims_uses_halfvec_hnsw(pg_db, chunk_factory):
    idx = PgVectorIndex(dsn=pg_db.dsn)
    await idx.ensure_schema(2560, "big-model")
    pg_db.tables.append(idx.table)
    near, far = chunk_factory("proche"), chunk_factory("loin")
    await pg_db.write([near, far])
    v1, v2 = [0.0] * 2560, [0.0] * 2560
    v1[0], v2[1] = 1.0, 1.0
    await idx.upsert(
        [near.model_copy(update={"embedding": v1}), far.model_copy(update={"embedding": v2})]
    )
    res = await idx.search(v1, F, 2)
    assert [r.chunk_id for r in res] == [near.id, far.id] and res[0].score == pytest.approx(
        1.0, abs=1e-3
    )
    async with idx.pg.connection() as conn:
        cur = await conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = %s", (f"{idx.table}_hnsw",)
        )
        assert "halfvec_cosine_ops" in (await cur.fetchone())[0]
    await idx.aclose()


@pytest.mark.integration
async def test_selective_filter_keeps_recall_with_iterative_scan(
    pg_db, chunk_factory, embed_chunks
):
    """300 forbidden neighbours closer than the only allowed chunk, tiny ef_search."""
    idx = PgVectorIndex(dsn=pg_db.dsn, ef_search=10)
    await idx.ensure_schema(64, "hash-contract")
    pg_db.tables.append(idx.table)
    forbidden = [
        chunk_factory(f"rapport annuel ventes région {i}", acl=["group:x"]) for i in range(300)
    ]
    allowed = chunk_factory("sujet totalement différent: cantine menu", acl=["public"])
    all_chunks = await embed_chunks([*forbidden, allowed])
    await pg_db.write(all_chunks)
    await idx.upsert(all_chunks)
    from ragkit.indexing.embedders.hash import HashEmbedder

    q = await HashEmbedder(dimension=64).embed_query("rapport annuel ventes région")
    assert [r.chunk_id for r in await idx.search(q, F, 1)] == [allowed.id]
    await idx.aclose()


@pytest.mark.integration
async def test_fts_schema_idempotent_unaccent_and_config_switch(pg_db):
    fts = PgFtsIndex(dsn=pg_db.dsn)
    await fts.ensure_schema()
    await fts.ensure_schema()
    assert fts.config == "french_unaccent"
    async with fts.pg.connection() as conn:
        cur = await conn.execute("SELECT unaccent('électricité')")
        assert (await cur.fetchone())[0] == "electricite"
    plain = PgFtsIndex(dsn=pg_db.dsn, unaccent=False)
    await plain.ensure_schema()  # content_tsv is rebuilt for the other config
    assert plain.config == "french"
    await fts.ensure_schema()
    async with fts.pg.connection() as conn:
        cur = await conn.execute(
            "SELECT pg_get_expr(adbin, adrelid) FROM pg_attrdef WHERE adrelid = 'chunks'::regclass"
            " AND adnum = (SELECT attnum FROM pg_attribute WHERE attrelid = 'chunks'::regclass"
            " AND attname = 'content_tsv')"
        )
        assert "french_unaccent" in (await cur.fetchone())[0]
    await fts.aclose()
    await plain.aclose()


@pytest.mark.integration
async def test_fts_rejects_unsafe_config_name():
    from ragkit.core.errors import ConfigError

    with pytest.raises(ConfigError):
        PgFtsIndex(text_search_config="french; drop table chunks")


@pytest.mark.integration
async def test_fts_trigram_fallback_for_partial_codes(pg_db, chunk_factory):
    fts = PgFtsIndex(dsn=pg_db.dsn)
    await fts.ensure_schema()
    hit = chunk_factory("Voir le ticket x9PRC042y dans le registre")
    other = chunk_factory("Rien à voir avec ce sujet")
    await pg_db.write([hit, other])
    res = await fts.search("PRC042", F, 5)
    assert [r.chunk_id for r in res] == [hit.id]
    off = PgFtsIndex(dsn=pg_db.dsn, trigram_fallback=False)
    await off.ensure_schema()
    assert await off.search("PRC042", F, 5) == []
    await fts.aclose()
    await off.aclose()


@pytest.mark.integration
async def test_fts_synonym_variants_and_and_then_or(pg_db, chunk_factory):
    fts = PgFtsIndex(dsn=pg_db.dsn, synonyms={"sso": ["authentification unique"]})
    await fts.ensure_schema()
    full = chunk_factory("configurer l'authentification unique avec le portail interne")
    part = chunk_factory("portail interne des fournisseurs")
    await pg_db.write([full, part])
    assert [r.chunk_id for r in await fts.search("SSO portail", F, 5)][:1] == [full.id]
    both = await fts.search(
        "portail interne authentification", F, 5
    )  # AND hit ranks first, OR adds
    assert both[0].chunk_id == full.id and {r.chunk_id for r in both} == {full.id, part.id}
    await fts.aclose()


@pytest.mark.integration
async def test_search_before_ensure_schema_raises_for_vector(pg_db):
    idx = PgVectorIndex(dsn=pg_db.dsn)
    with pytest.raises(RuntimeError, match="ensure_schema"):
        await idx.search([0.1], F, 1)
    assert uuid.UUID(int=0)  # keep import used
