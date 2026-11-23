-- Deterministic message ordering (messages created in the same instant keep insertion order)
-- and indexes for GDPR erasure / retention purges. Additive: 001 tables keep their meaning.

ALTER TABLE messages ADD COLUMN IF NOT EXISTS seq BIGINT GENERATED ALWAYS AS IDENTITY;

CREATE INDEX IF NOT EXISTS conversations_created_idx ON conversations (created_at);
CREATE INDEX IF NOT EXISTS feedback_message_idx ON feedback_events (message_id);
CREATE INDEX IF NOT EXISTS feedback_user_idx ON feedback_events (user_id);
CREATE INDEX IF NOT EXISTS docs_source_updated_idx ON documents (source_system, source_id, updated_at DESC);
