"""Shared fixtures for the storage tests."""

from __future__ import annotations

import os
import uuid

import pytest

PG_ADMIN_DSN = os.environ.get("RAGKIT_PG_DSN", "postgresql://rag:dev@localhost:5432/rag")
REDIS_URL = os.environ.get("RAGKIT_REDIS_URL", "redis://localhost:6379/0")


@pytest.fixture(scope="module")
def pg_dsn() -> str:
    """A throw-away database, so integration tests never touch data of other components."""
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    name = f"ragkit_storage_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(PG_ADMIN_DSN, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    params = conninfo_to_dict(PG_ADMIN_DSN)
    params["dbname"] = name
    yield make_conninfo(**params)
    with psycopg.connect(PG_ADMIN_DSN, autocommit=True) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )
