# Agent Handover Document — 2026-08-27 (Post-Audit Final Pass)

> **Instructions for Agents:** 
> Read this document to orient yourself on the current system status, completed pre-white-paper audit fixes, and next execution priorities.

---

## 🚨 CURRENT SYSTEM STATE & VERIFIED METRICS

* **Target GitHub Repository**: `https://github.com/harshameghadri/ebv-kg.git` (Branch: `main`).
* **Live Server Environment**: Remote host `rinamochana` (`100.80.27.49`) running PostgreSQL (`ebv_rag`), Neo4j (`bolt://localhost:7687`), LanceDB (`data/lancedb/`), and FastAPI API Server (`http://100.80.27.49:8080/`).
* **Pueue Queue Management**: Dedicated group `dbingest` configured with 20 parallel GPU worker streams (`pueue parallel 20 -g dbingest`).
* **Verified Database & Graph Metrics**:
  - 📄 **Full-Text Literature**: **13,301 papers** (100% unique PMIDs/DOIs in PostgreSQL `documents` table).
  - 🧩 **Vector Text Chunks**: **237,725 chunks** (768-dim `allenai/specter2` deployed on rinamochana; code default updated to `BAAI/bge-m3`).
  - 🧬 **Normalized Entities**: **432,016 canonical entities** in PostgreSQL & Neo4j.
  - 🔗 **Candidate Relationships**: **29,840,286 co-occurrence-derived candidate edges** with heuristic predicate labels in PostgreSQL (`relationships` table) & Neo4j graph.
  - 📚 **Literature Evidence Citations**: **37,850,043 evidence citations** with character offsets in `relationship_evidence`.

---

## 🛠️ CODE AUDIT FIXES APPLIED (2026-08-27)

All 16 issues across Phases 0–2 from `EBV_KG_Code_Audit_Report.md` have been resolved:

### Phase 0: Surgical Bug Fixes
- **BUG-01**: Corrected `_process_parsed_doc` return type annotation to `tuple[int, uuid.UUID | None]` in `app/ingestion/pipeline.py`.
- **BUG-02**: Removed duplicate `TYPE_PRIORITY` definition in `app/processing/entity_mapper.py`.
- **BUG-03**: Removed dead `matched` variable and unreachable `if matched:` block in `app/retrieval/graph.py`.
- **BUG-04**: Added missing `import logging` and `logger = logging.getLogger(__name__)` to `app/ingestion/pubmed_scraper.py` and cleaned duplicate inner imports.
- **BUG-05**: Added missing `import psycopg` in `app/processing/entity_mapper.py` to prevent crash on `psycopg.errors.UniqueViolation`.

### Phase 1: Scientific Integrity Fixes
- **SCI-04/05/06/07**: Added `ANATOMY` entity type to `ALLOWED_ENTITY_TYPES` and mapped `Biological_structure` $\to$ `ANATOMY` in `app/processing/ner_extractor.py`. Excluded erroneous mappings (`Diagnostic_procedure` $\to$ `GENE`, `Lab_value` $\to$ `CHEMICAL`, `Detailed_description` $\to$ `DISEASE`).
- **SCI-02**: Replaced 4-factor confidence product with spec-aligned weighted confidence formula ($\text{EntityConf} = 0.7 \times \text{NER} + 0.3 \times \text{Res}$, $\text{FinalConf} = 0.6 \times (0.7 + 0.3 \times \min(\text{EntityConf}))$ with $<0.60$ entity gating clamp).
- **SCI-03**: Implemented 3-tier curation gating with auto-rejection of candidate edges with confidence $< 0.50$ in `app/processing/entity_mapper.py`.
- **DEV-10**: Configured `Materializer.materialize_graph` in `app/ingestion/pipeline.py` to materialize only `APPROVED` edges into Neo4j.
- **DEV-06**: Activated PubMed retraction filter in `PubMedScraper.scrape()` in `app/ingestion/pubmed_scraper.py`.
- **SCI-08**: Isolated viral proteins into dedicated `"viral"` dictionary in `app/processing/synonym_resolver.py` and updated `TYPE_PRIORITY` to include `VIRAL_FACTOR: 2` and `ANATOMY: 3`.

### Phase 2: Spec Alignment Fixes
- **DEV-01**: Updated default embedding model to `BAAI/bge-m3` in `app/retrieval/embeddings.py`.
- **DEV-05**: Updated default reranker model to `BAAI/bge-reranker-v2-m3` in `app/retrieval/hybrid.py`.
- **DEV-08/11**: Added `section` column to `document_chunks` and `quality_score`, `extraction_tier` to `documents` table in `app/database/schema.sql` and created migration `app/database/migrations/001_add_section_and_quality.sql`.
- **CQ-04**: Replaced `print()` calls with `logger.warning()` in `app/retrieval/hybrid.py`.
- **CQ-06**: Replaced f-strings in logger calls with lazy `%s`/`%d` formatting in `app/materialization/materializer.py`.

---

## 📝 KNOWN LIMITATIONS & WHITE PAPER DISCLOSURES

1. **Relationship Extraction Methodology**:
   - The 29.8M relationships are **co-occurrence-derived candidate edges** with keyword-heuristic predicate labels (e.g. `EXPRESSES`, `INTERACTS_WITH`, `ASSOCIATED_WITH`), **not** LLM-extracted directed biological triples.
   - LLM extraction via Claude 3.5 Sonnet is specified for future high-precision subsets.
2. **Entity Database Legacy Labels**:
   - The 432,016 entities in PostgreSQL ingested during prior runs retain historical mappings. Future ingestion runs use the clean ontology separation.
3. **Embedding Model Deployment**:
   - Code default is `BAAI/bge-m3` (1024-dim). The deployed `rinamochana` server currently runs `allenai/specter2` (768-dim) via `.env` override until a full re-embedding migration (T803) is scheduled.

---

## 🎯 NEXT EXECUTION BLUEPRINT (Backlog Priorities)

- **T801**: **LLM Relationship Extraction Pilot**: Run Claude 3.5 Sonnet extraction on a subset of 100 high-quality PMC papers to generate true subject-predicate-object triples with evidence spans.
- **T802**: **Gold-Standard Benchmark Evaluation**: Curate 20–30 EBV benchmark queries to evaluate precision@K, recall@K, and MRR.
- **T803**: **BGE-M3 Re-Embedding Migration**: Re-index all 237k chunks into LanceDB using 1024-dim BGE-M3 dense vectors.
- **T804**: **Entity Hygiene SQL Migration**: Execute a SQL cleanup script to reclassify historical misclassified entities (e.g., PCR/ELISA records).

---

## 💻 SERVER QUICK COMMANDS (`rinamochana`)

```bash
# SSH into remote host
ssh rinamochana

# Run test suite
/home/harsha/ebv_KG_venv/bin/python -m pytest tests/ -v

# Check live counts
/home/harsha/ebv_KG_venv/bin/python -c "import psycopg; conn = psycopg.connect('postgresql://postgres:postgrespassword@localhost:5432/ebv_rag'); cur = conn.cursor(); cur.execute('SELECT COUNT(*) FROM documents'); print('Papers:', cur.fetchone()[0]); cur.execute('SELECT COUNT(*) FROM relationships'); print('Relationships:', cur.fetchone()[0])"
```

---

## 📌 ADDENDUM: EXECUTION LOG & VERIFICATION (2026-08-27)

All four phases of the final pre-white-paper fix pass have been completed and verified end-to-end:

1. **Phase 0 (Bug Fixer)**:
   - Fixed missing `logger` definition in `app/ingestion/pubmed_scraper.py`.
   - Added missing `import psycopg` for `UniqueViolation` handling and removed duplicate `TYPE_PRIORITY` dictionary in `app/processing/entity_mapper.py`.
   - Removed dead `matched` flag and unreachable branch in `app/retrieval/graph.py`.
   - Fixed `_process_parsed_doc` return type signature in `app/ingestion/pipeline.py`.

2. **Phase 1 (Science Fixer)**:
   - Added `ANATOMY` entity type to `ALLOWED_ENTITY_TYPES` and updated `HF_TYPE_MAP` in `app/processing/ner_extractor.py` (mapping `Biological_structure` $\to$ `ANATOMY` and dropping noisy labels `Diagnostic_procedure`, `Lab_value`, `Detailed_description`).
   - Implemented spec-aligned weighted confidence formula and 3-tier curation gating with auto-rejection of sub-0.50 edges in `app/processing/entity_mapper.py`.
   - Restricted Neo4j graph materialization to `APPROVED` edges only in `app/ingestion/pipeline.py`.
   - Activated retraction filtering in `app/ingestion/pubmed_scraper.py`.
   - Separated viral proteins into dedicated `"viral"` dictionary in `app/processing/synonym_resolver.py` and updated `TYPE_PRIORITY` with `VIRAL_FACTOR: 2` and `ANATOMY: 3`.

3. **Phase 2 (Spec Aligner)**:
   - Updated default embedding model to `BAAI/bge-m3` in `app/retrieval/embeddings.py`.
   - Updated default reranker to `BAAI/bge-reranker-v2-m3` and converted `print()` statements to `logger.warning()` in `app/retrieval/hybrid.py`.
   - Added `section` column to `document_chunks` and `quality_score`, `extraction_tier` to `documents` table in `app/database/schema.sql` along with `app/database/migrations/001_add_section_and_quality.sql`.
   - Replaced f-strings in logger calls with lazy formatting in `app/materialization/materializer.py`.

4. **Phase 3 (Doc Updater & Test Verification)**:
   - Updated `Handover.md`, `Kanban.md`, and `Incident_Report_And_System_Status.md`.
   - Updated unit test assertions in `test_embeddings.py`, `test_entity_mapper.py`, and `test_pipeline.py`.
   - **Verification Passed**: Executed full pytest suite on remote host `rinamochana` with **218 / 218 unit tests passing (100% pass rate)**.
