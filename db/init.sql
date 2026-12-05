CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Medical knowledge base (cleaned MedQuAD chunks for Hybrid Search)
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_name     TEXT NOT NULL,
    focus_entity    TEXT,
    question_type   TEXT,
    umls_cui        TEXT,
    question        TEXT NOT NULL,
    answer          TEXT NOT NULL,
    combined_text   TEXT NOT NULL,
    content_hash    TEXT UNIQUE NOT NULL,
    embedding       vector(1536) NOT NULL,
    tsv             tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(focus_entity, '') || ' ' || combined_text)
                    ) STORED,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kc_embedding
    ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_kc_tsv
    ON knowledge_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_kc_qtype
    ON knowledge_chunks (question_type);
CREATE INDEX IF NOT EXISTS idx_kc_focus
    ON knowledge_chunks (lower(focus_entity));

-- 2. User persistent health profile (reduces repetitive intake questions)
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id             TEXT PRIMARY KEY,
    age_group           TEXT,
    sex                 TEXT,
    allergies           TEXT[] DEFAULT '{}',
    chronic_conditions  TEXT[] DEFAULT '{}',
    current_medications TEXT[] DEFAULT '{}',
    updated_at          TIMESTAMPTZ DEFAULT now()
);

-- 3. Symptom triage session audit log (for observability and offline evals)
CREATE TABLE IF NOT EXISTS symptom_sessions (
    session_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id             TEXT REFERENCES user_profiles(user_id),
    thread_id           TEXT NOT NULL,
    intake_state        JSONB NOT NULL,
    triage_outcome      TEXT NOT NULL,
    clarification_turns INT DEFAULT 0,
    retrieved_chunk_ids UUID[] DEFAULT '{}',
    created_at          TIMESTAMPTZ DEFAULT now()
);
