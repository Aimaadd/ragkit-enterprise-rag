-- Base schema (PostgreSQL 16). Applied in order by the postgres metadata store,
-- tracked in schema_migrations. Vector columns/tables and the tsvector column are
-- created by the vector/lexical index implementations (dimension and text search
-- configuration depend on settings).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS documents (
  id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  connector         TEXT,
  source_system     TEXT NOT NULL,
  source_id         TEXT NOT NULL,
  title             TEXT NOT NULL,
  url               TEXT,
  version           TEXT,
  status            TEXT NOT NULL DEFAULT 'active',   -- active | obsolete | draft | deleted
  valid_from        DATE,
  valid_to          DATE,
  owner             TEXT,
  language          TEXT,
  mime_type         TEXT,
  content_hash      TEXT NOT NULL,
  raw_object_key    TEXT NOT NULL,
  metadata          JSONB NOT NULL DEFAULT '{}',
  source_updated_at TIMESTAMPTZ,
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT documents_source_version_uq UNIQUE NULLS NOT DISTINCT (source_system, source_id, version)
);
CREATE INDEX IF NOT EXISTS docs_status_idx ON documents (status);
CREATE INDEX IF NOT EXISTS docs_connector_idx ON documents (connector);
CREATE INDEX IF NOT EXISTS docs_source_idx ON documents (source_system, source_id);

CREATE TABLE IF NOT EXISTS document_acl (
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  principal   TEXT NOT NULL,
  PRIMARY KEY (document_id, principal)
);
CREATE INDEX IF NOT EXISTS acl_principal_idx ON document_acl (principal);

CREATE TABLE IF NOT EXISTS chunks (
  id             UUID PRIMARY KEY,
  document_id    UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index    INT NOT NULL,
  kind           TEXT NOT NULL DEFAULT 'chunk',     -- chunk | summary | question
  parent_id      UUID,
  section_path   TEXT,
  page           INT,
  content        TEXT NOT NULL,
  embedding_text TEXT,
  token_count    INT,
  metadata       JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (document_id);

CREATE TABLE IF NOT EXISTS sync_state (
  connector  TEXT PRIMARY KEY,
  cursor     TEXT,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ingestion_failures (
  id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  connector  TEXT NOT NULL,
  source_id  TEXT NOT NULL,
  stage      TEXT NOT NULL,
  error      TEXT NOT NULL,
  attempts   INT NOT NULL DEFAULT 1,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS failures_connector_idx ON ingestion_failures (connector, created_at DESC);

CREATE TABLE IF NOT EXISTS conversations (
  id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    TEXT NOT NULL,
  title      TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_user_idx ON conversations (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS messages (
  id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  conversation_id     UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role                TEXT NOT NULL,                 -- user | assistant
  content             TEXT NOT NULL,
  retrieved_chunk_ids UUID[] NOT NULL DEFAULT '{}',
  citations           JSONB NOT NULL DEFAULT '[]',
  model               TEXT,
  latency_ms          INT,
  tokens_in           INT,
  tokens_out          INT,
  feedback            SMALLINT,                      -- -1, 0, 1
  feedback_comment    TEXT,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conv_idx ON messages (conversation_id, created_at);

CREATE TABLE IF NOT EXISTS feedback_events (
  id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  message_id UUID NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  user_id    TEXT NOT NULL,
  kind       TEXT NOT NULL,                          -- rating | obsolete_source | wrong_source
  score      SMALLINT,
  comment    TEXT,
  chunk_id   UUID,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Append-only audit log: revoke UPDATE/DELETE from the application role in production.
CREATE TABLE IF NOT EXISTS audit_events (
  id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id      TEXT NOT NULL,
  action       TEXT NOT NULL,
  resource_ids TEXT[] NOT NULL DEFAULT '{}',
  details      JSONB NOT NULL DEFAULT '{}',
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS audit_user_idx ON audit_events (user_id, created_at DESC);
