-- Migration: Add GIN full-text search index on document_chunks.content using 'simple' dictionary
-- Preserves exact biomedical gene/protein symbols (e.g., EBNA2, CD70, WFS1, CD274) without English stemming.
CREATE INDEX IF NOT EXISTS idx_document_chunks_content_fts
    ON document_chunks USING GIN (to_tsvector('simple', COALESCE(content, '')));
