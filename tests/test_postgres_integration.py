"""Integration tests executed against a live PostgreSQL 16 instance when EBV_KG_TEST_PG_DSN is set."""

import os
import pytest
import psycopg

from app.database.schema import init_db_schema, apply_migrations
from app.processing.entity_mapper import EntityMapper
from app.processing.synonym_resolver import SynonymResolver
from app.retrieval.hybrid import HybridRetriever

EBV_KG_TEST_PG_DSN = os.getenv("EBV_KG_TEST_PG_DSN")

pytestmark = pytest.mark.skipif(
    not EBV_KG_TEST_PG_DSN,
    reason="EBV_KG_TEST_PG_DSN not set; skipping live PostgreSQL integration tests.",
)


def test_postgres_schema_migrations_entity_mapper_and_fts():
    assert EBV_KG_TEST_PG_DSN is not None
    with psycopg.connect(EBV_KG_TEST_PG_DSN) as conn:
        init_db_schema(conn)
        applied_first = apply_migrations(conn)
        applied_second = apply_migrations(conn)

        assert "001_add_section_and_quality.sql" in applied_first
        assert "002_add_chunks_fts_index.sql" in applied_first
        assert applied_second == applied_first

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'documents'
                """
            )
            doc_cols = {row[0] for row in cur.fetchall()}
            assert {"quality_score", "extraction_tier"}.issubset(doc_cols)

            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'document_chunks'
                """
            )
            chunk_cols = {row[0] for row in cur.fetchall()}
            assert "section" in chunk_cols

            cur.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'public' AND tablename = 'document_chunks'
                """
            )
            idx_names = {row[0] for row in cur.fetchall()}
            assert "idx_document_chunks_content_fts" in idx_names

        resolver = SynonymResolver(
            dictionaries={
                "hgnc": [
                    {"term": "CD70", "canonical_id": "HGNC:11937", "symbol": "CD70", "aliases": []},
                    {"term": "CD27", "canonical_id": "HGNC:11922", "symbol": "CD27", "aliases": []},
                    {"term": "PRDM1", "canonical_id": "HGNC:9346", "symbol": "PRDM1", "aliases": ["BLIMP-1", "BLIMP1"]},
                ]
            },
            ols_enabled=False,
        )
        mapper = EntityMapper(resolver=resolver)

        doc_metadata = {
            "doi": "10.1000/test.pg.integration.2026",
            "pmid": "999000111",
            "title": "Integration test of EBNA2, LMP1, CD70, and PRDM1",
            "journal": "Journal of Virology",
            "published_date": "2026-10-01",
        }
        text_chunks = [
            {
                "chunk_index": 0,
                "section": "Results",
                "text": "EBNA2 activates CD70 while LMP1 and BLIMP-1 / CD27 diverge across plasmablasts.",
                "token_count": 12,
            }
        ]
        ner_results = [
            {"text": "EBNA2", "entity_type": "GENE", "confidence": 0.99, "chunk_index": 0},
            {"text": "LMP1", "entity_type": "PROTEIN", "confidence": 0.99, "chunk_index": 0},
            {"text": "CD70", "entity_type": "GENE", "confidence": 0.98, "chunk_index": 0},
            {"text": "BLIMP-1", "entity_type": "GENE", "confidence": 0.95, "chunk_index": 0},
            {"text": "CD27", "entity_type": "GENE", "confidence": 0.95, "chunk_index": 0},
        ]

        doc_id = mapper.map_document_content(conn, doc_metadata, text_chunks, ner_results)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT section FROM document_chunks WHERE document_id = %s AND chunk_index = 0",
                (doc_id,),
            )
            row = cur.fetchone()
            assert row is not None and row[0] == "Results"

            cur.execute(
                "SELECT canonical_id, entity_type, synonyms FROM normalized_entities"
            )
            ents = {r[0]: (r[1], r[2] or []) for r in cur.fetchall()}

            assert ents["UniProt:P12978"][0] == "viral"
            assert ents["UniProt:P03230"][0] == "viral"
            assert "BLIMP-1" not in ents["UniProt:P03230"][1]
            assert ents["HGNC:9346"][0] == "hgnc"
            assert "CD27" in ents["HGNC:11922"][1]
            assert "HGNC:17635" not in ents

            cur.execute(
                """
                SELECT c.id, c.section
                FROM document_chunks c
                WHERE c.document_id = %s
                  AND to_tsvector('simple', COALESCE(c.content, '')) @@ to_tsquery('simple', %s)
                """,
                (doc_id, "EBNA2 & CD70"),
            )
            fts_rows = cur.fetchall()
            assert len(fts_rows) == 1
            assert fts_rows[0][1] == "Results"

        hybrid_hits = HybridRetriever._query_pg_fts(EBV_KG_TEST_PG_DSN, "ebna2 & cd70", 5)
        assert any(h.get("pmid") == "999000111" for h in hybrid_hits)
