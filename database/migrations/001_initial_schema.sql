-- SAS2Py Database Schema
-- PostgreSQL 16+ with pgvector extension
--
-- Tables:
--   code_translations  — RAG examples with vector embeddings
--   audit_logs          — Translation history for compliance
--   feedback            — User ratings (thumbs up/down)

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ── RAG Examples ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS code_translations (
    id SERIAL PRIMARY KEY,
    sas_code TEXT NOT NULL,
    python_code TEXT NOT NULL,
    embedding vector(768),
    sas_code_tsv TSVECTOR,
    sas_category TEXT,
    complexity TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Audit Logs ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS audit_logs (
    id SERIAL PRIMARY KEY,
    sas_code TEXT NOT NULL,
    python_code TEXT,
    success BOOLEAN,
    error_message TEXT,
    processing_time_ms INTEGER,
    model_used TEXT,
    rag_examples_used INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── User Feedback ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS feedback (
    id SERIAL PRIMARY KEY,
    translation_id INTEGER REFERENCES audit_logs(id),
    helpful BOOLEAN NOT NULL,
    comment TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Indexes ──────────────────────────────────────────────────

-- HNSW index for fast vector similarity search
CREATE INDEX IF NOT EXISTS idx_code_translations_embedding
    ON code_translations USING hnsw (embedding vector_cosine_ops);

-- GIN index for full-text search
CREATE INDEX IF NOT EXISTS idx_code_translations_tsv
    ON code_translations USING gin (sas_code_tsv);

-- Timestamp indexes for range queries
CREATE INDEX IF NOT EXISTS idx_code_translations_created
    ON code_translations (created_at);
CREATE INDEX IF NOT EXISTS idx_audit_logs_created
    ON audit_logs (created_at);

-- ── Auto-update tsvector on INSERT/UPDATE ────────────────────
CREATE OR REPLACE FUNCTION update_sas_code_tsv()
RETURNS TRIGGER AS $$
BEGIN
    NEW.sas_code_tsv := to_tsvector('english', COALESCE(NEW.sas_code, ''));
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_update_sas_code_tsv ON code_translations;
CREATE TRIGGER trg_update_sas_code_tsv
    BEFORE INSERT OR UPDATE ON code_translations
    FOR EACH ROW
    EXECUTE FUNCTION update_sas_code_tsv();

-- Verify
SELECT 'Database schema created successfully!' AS status;

-- Database schema by Akshata Hate
