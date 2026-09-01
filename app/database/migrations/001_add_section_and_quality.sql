-- Migration: Add section column to document_chunks and quality columns to documents
-- Safe to run multiple times (IF NOT EXISTS / ADD COLUMN IF NOT EXISTS)

ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS section VARCHAR(64) DEFAULT NULL;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS quality_score DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS extraction_tier VARCHAR(16) DEFAULT NULL;
