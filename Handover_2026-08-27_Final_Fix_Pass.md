# Agent Handover — Final Pre-White-Paper Fix Pass

> **Date**: 2026-08-27  
> **Author**: Antigravity AI (prior agent session)  
> **Purpose**: This document is a complete, self-contained handover for a **fresh Gemini agent** to execute all remaining code fixes before white paper submission.  
> **Context**: A full code audit was completed (see `EBV_KG_Code_Audit_Report.md` in this repo). This handover contains **every exact code change** needed, organized into independent agent tasks.

---

## MANDATORY: Read These Files First

1. `GEMINI.md` — Your behavioral rules
2. `AgentBehavior.md` — Editing constraints
3. `EBV_KG_Code_Audit_Report.md` — Full audit findings with rationale
4. `Final_Pass_Fix_Plan.md` — Phased plan overview
5. `ebv-rag-engineering-spec.md` — The living engineering specification (source of truth for design)

---

## Agent Design

Spawn **4 independent agents**, one per phase. Each agent's task is fully self-contained. They can run in parallel since they touch different files (except Agent 3 which depends on Agent 1 and Agent 2 completing first for test verification).

```
Agent 1: "Bug Fixer"        → Phase 0 (5 surgical fixes, ~10 min)
Agent 2: "Science Fixer"    → Phase 1 (6 scientific integrity fixes, ~2 hrs)
Agent 3: "Spec Aligner"     → Phase 2 (5 spec alignment fixes, ~2 hrs)  
Agent 4: "Doc Updater"      → Phase 3 (documentation + test verification, ~1 hr)
                               ↑ runs AFTER Agents 1-3 finish
```

---

## AGENT 1: Bug Fixer

**Scope**: 5 surgical fixes across 4 files. Pure bug fixes, no logic changes.  
**Risk**: Zero. These are missing imports, dead code, and wrong type annotations.  
**Commit message**: `fix: critical bugs from code audit (BUG-01 through BUG-05)`

### Task 1.1 — Add missing `logger` to `pubmed_scraper.py`

**File**: `app/ingestion/pubmed_scraper.py`  
**Problem**: Line 139 calls `logger.error(...)` but `logger` is never defined. Will crash with `NameError` when a batch API call fails.

**Current code (lines 1–19)**:
```python
"""PubMed API Scraper.

Interacts with NCBI Entrez E-utilities API to query PubMed articles,
fetch metadata, and download PMC full-text JATS XMLs (or store metadata).
"""

import json
import os
import subprocess
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
```

**Fix**: Add `import logging` and `logger = logging.getLogger(__name__)` after the existing imports. The file already imports `logging` indirectly, but never creates a module logger. Insert after line 15 (`import requests`):

```python
import logging

logger = logging.getLogger(__name__)
```

Also remove the duplicate `import subprocess` and `import shutil` inside `fetch_via_paperclip()` at lines 263-265 since they're already at the top.

---

### Task 1.2 — Add missing `import psycopg` to `entity_mapper.py`

**File**: `app/processing/entity_mapper.py`  
**Problem**: Line 169 catches `psycopg.errors.UniqueViolation` but `psycopg` is never imported. Will crash with `NameError` during concurrent document upsert race conditions.

**Current imports (lines 1–11)**:
```python
"""Entity Mapping module for processing raw NER entities and storing them in PostgreSQL."""

import datetime
import json
import logging
import uuid
import itertools
from collections import defaultdict
from typing import Any

from app.processing.synonym_resolver import SynonymResolver, normalize_term
```

**Fix**: Add `import psycopg` after line 8:

```python
import datetime
import json
import logging
import uuid
import itertools
import psycopg
from collections import defaultdict
from typing import Any
```

---

### Task 1.3 — Remove duplicate `TYPE_PRIORITY` in `entity_mapper.py`

**File**: `app/processing/entity_mapper.py`  
**Problem**: `TYPE_PRIORITY` is defined identically at line 16 and again at line 74. The second silently overwrites the first.

**Current code at lines 73-80**:
```python
# priorities continue below...
TYPE_PRIORITY: dict[str, int] = {
    "CHEMICAL": 1,
    "GENE": 2,
    "PROTEIN": 2,
    "CELL_TYPE": 3,
    "DISEASE": 4,
}
```

**Fix**: Delete lines 73-80 entirely (the comment and the duplicate dict). The first definition at line 16-22 is sufficient.

---

### Task 1.4 — Remove dead `matched` variable in `graph.py`

**File**: `app/retrieval/graph.py`  
**Problem**: Variable `matched` at line 129 is set to `False` but never set to `True`. The `if matched:` block at lines 139-140 is dead code.

**Current code (lines 127-141)**:
```python
                    # Check for exact word or phrase match of name or synonyms
                    terms_to_check = [name] + list(synonyms)
                    matched = False
                    for term in terms_to_check:
                        if not term:
                            continue
                        escaped = re.escape(term.strip().lower())
                        pattern = rf"\b{escaped}\b"
                        if re.search(pattern, lowered_query):
                            canonical_ids.add(canonical_id)
                            break

                    if matched:
                        canonical_ids.add(canonical_id)
```

**Fix**: Remove line 129 (`matched = False`) and lines 139-140 (`if matched:` block). The `canonical_ids.add()` inside the loop at line 136 already correctly handles matches. Result:

```python
                    # Check for exact word or phrase match of name or synonyms
                    terms_to_check = [name] + list(synonyms)
                    for term in terms_to_check:
                        if not term:
                            continue
                        escaped = re.escape(term.strip().lower())
                        pattern = rf"\b{escaped}\b"
                        if re.search(pattern, lowered_query):
                            canonical_ids.add(canonical_id)
                            break
```

---

### Task 1.5 — Fix return type annotation in `pipeline.py`

**File**: `app/ingestion/pipeline.py`  
**Problem**: Line 274 declares `-> int` but the function returns `(int, UUID)` tuples.

**Current (line 274)**:
```python
    ) -> int:
```

**Fix**: Change to:
```python
    ) -> tuple[int, uuid.UUID | None]:
```

---

## AGENT 2: Science Fixer

**Scope**: 6 fixes to scientific correctness. These affect KG data quality.  
**Risk**: Medium. Changes NER output and confidence scoring for future ingestion runs. Existing data is unaffected.  
**Commit message**: `fix: scientific integrity — NER labels, confidence formula, curation gates`

### Task 2.1 — Fix NER label mappings in `ner_extractor.py`

**File**: `app/processing/ner_extractor.py`

**Problem**: Four HuggingFace NER labels are mapped to wrong biological entity types:
- `Diagnostic_procedure` → `GENE` (PCR, ELISA become gene entities)
- `Biological_structure` → `CELL_TYPE` (lymph nodes become cell types)
- `Lab_value` → `CHEMICAL` (CD4 counts become chemicals)
- `Detailed_description` → `DISEASE` (generic text becomes diseases)

**Step A**: Update `ALLOWED_ENTITY_TYPES` at line 15:

```python
# CURRENT (line 15):
ALLOWED_ENTITY_TYPES = {"GENE", "PROTEIN", "CELL_TYPE", "DISEASE", "CHEMICAL"}

# REPLACE WITH:
ALLOWED_ENTITY_TYPES = {"GENE", "PROTEIN", "CELL_TYPE", "DISEASE", "CHEMICAL", "ANATOMY"}
```

**Step B**: Update `HF_TYPE_MAP` at lines 286-304:

```python
# CURRENT (lines 286-304):
        HF_TYPE_MAP = {
            "Gene_or_genome": "GENE",
            "Disease_disorder": "DISEASE",
            "Chemical": "CHEMICAL",
            "Cell": "CELL_TYPE",
            "Organism_substance": "CHEMICAL",
            "Sign_or_symptom": "DISEASE",
            "Sign_symptom": "DISEASE",
            "Diagnostic_procedure": "GENE",
            "Medication": "CHEMICAL",
            "Biological_structure": "CELL_TYPE",
            "Lab_value": "CHEMICAL",
            "Detailed_description": "DISEASE",
            "GENE": "GENE",
            "PROTEIN": "PROTEIN",
            "CELL_TYPE": "CELL_TYPE",
            "DISEASE": "DISEASE",
            "CHEMICAL": "CHEMICAL",
        }

# REPLACE WITH:
        HF_TYPE_MAP = {
            "Gene_or_genome": "GENE",
            "Disease_disorder": "DISEASE",
            "Chemical": "CHEMICAL",
            "Cell": "CELL_TYPE",
            "Organism_substance": "CHEMICAL",
            "Sign_or_symptom": "DISEASE",
            "Sign_symptom": "DISEASE",
            # "Diagnostic_procedure" excluded — lab techniques (PCR, ELISA) are not genes
            "Medication": "CHEMICAL",
            "Biological_structure": "ANATOMY",
            # "Lab_value" excluded — quantitative measurements are not chemicals
            # "Detailed_description" excluded — generic text spans are not diseases
            "GENE": "GENE",
            "PROTEIN": "PROTEIN",
            "CELL_TYPE": "CELL_TYPE",
            "DISEASE": "DISEASE",
            "CHEMICAL": "CHEMICAL",
            "ANATOMY": "ANATOMY",
        }
```

---

### Task 2.2 — Fix confidence formula in `entity_mapper.py`

**File**: `app/processing/entity_mapper.py`

**Problem**: The confidence formula at lines 396-401 uses a 4-factor product which produces systematically low scores. The spec defines a weighted sum formula.

**Current code (lines 396-401)**:
```python
                        combined_confidence = (
                            source_ent["ner_confidence"]
                            * source_ent["resolution_confidence"]
                            * target_ent["ner_confidence"]
                            * target_ent["resolution_confidence"]
                        )
```

**Replace with**:
```python
                        # Spec-aligned weighted confidence formula
                        # Entity Conf = 0.7 × NER + 0.3 × Resolution
                        entity_conf_src = (
                            0.7 * source_ent["ner_confidence"]
                            + 0.3 * source_ent["resolution_confidence"]
                        )
                        entity_conf_tgt = (
                            0.7 * target_ent["ner_confidence"]
                            + 0.3 * target_ent["resolution_confidence"]
                        )
                        min_entity_conf = min(entity_conf_src, entity_conf_tgt)

                        # Co-occurrence base (no LLM component yet)
                        co_occurrence_base = 0.6

                        # Apply entity confidence gate per spec
                        if min_entity_conf < 0.60:
                            combined_confidence = 0.0
                        else:
                            combined_confidence = co_occurrence_base * (
                                0.7 + 0.3 * min_entity_conf
                            )
```

---

### Task 2.3 — Add auto-rejection tier (confidence < 0.50)

**File**: `app/processing/entity_mapper.py`

**Problem**: Lines 434-438 only have 2 tiers (APPROVED/PENDING). The spec requires 3 tiers with auto-rejection below 0.50.

**Current code (lines 434-438)**:
```python
                    # Determine 3-tier curation status
                    if combined_confidence >= 0.80:
                        curation_status = "APPROVED"
                    else:
                        curation_status = "PENDING"
```

**Replace with**:
```python
                    # 3-tier curation gate per spec
                    if combined_confidence >= 0.80:
                        curation_status = "APPROVED"
                    elif combined_confidence >= 0.50:
                        curation_status = "PENDING"
                    else:
                        # Auto-reject low-confidence edges — skip DB write entirely
                        continue
```

---

### Task 2.4 — Stop materializing PENDING edges to Neo4j

**File**: `app/ingestion/pipeline.py`

**Problem**: Lines 249-253 materialize both APPROVED and PENDING edges. The spec says only approved edges enter the graph view.

**Current code (lines 249-253)**:
```python
            materialized_stats = materializer.materialize_graph(
                pg_conn=pg_conn_neo4j,
                curation_statuses=["APPROVED", "PENDING"],
                doc_ids=processed_doc_ids if processed_doc_ids else None
            )
```

**Replace with**:
```python
            materialized_stats = materializer.materialize_graph(
                pg_conn=pg_conn_neo4j,
                curation_statuses=["APPROVED"],
                doc_ids=processed_doc_ids if processed_doc_ids else None
            )
```

---

### Task 2.5 — Activate retraction filtering in PubMed scraper

**File**: `app/ingestion/pubmed_scraper.py`

**Problem**: The `fetch_metadata()` method correctly detects retractions (line 167: `retracted = any("retract" in pt ...)`), but `scrape()` never checks the flag.

**Current code in `scrape()` (lines 369-393)**:
```python
        for pmid in pmids:
            xml_path = self.xml_dir / f"{pmid}.xml"
            meta_path = self.metadata_dir / f"{pmid}.json"
            if xml_path.exists():
                xml_saved.append(str(xml_path))
                continue
            if meta_path.exists():
                metadata_saved.append(str(meta_path))
                continue

            meta = metadata_map.get(
                pmid,
                {
                    "pmid": pmid,
                    "pmcid": None,
                    ...
                },
            )

            pmc_id = meta.get("pmcid") or pmid
            xml_content = self.fetch_pmc_xml(pmc_id)
```

**Fix**: Add retraction check after the `meta = metadata_map.get(...)` block (after line 390, before line 392):

```python
            meta = metadata_map.get(
                pmid,
                {
                    "pmid": pmid,
                    "pmcid": None,
                    "doi": None,
                    "title": "",
                    "journal": "",
                    "publication_date": "",
                    "authors": [],
                },
            )

            # Skip retracted papers — do not ingest into knowledge graph
            if meta.get("retracted"):
                logger.info("Skipping retracted paper PMID:%s — '%s'", pmid, meta.get("title", ""))
                continue

            pmc_id = meta.get("pmcid") or pmid
```

---

### Task 2.6 — Separate viral proteins from HGNC namespace

**File**: `app/processing/synonym_resolver.py`

**Problem**: EBV viral proteins (EBNA1, LMP1, etc.) are loaded into both `hgnc` and `uniprot` dictionaries. Viral proteins are NOT human genes; they should be in a `viral` category.

**Current code (lines 98-111)**:
```python
        DEFAULT_BIOMEDICAL_DICT: dict[str, list[dict[str, Any]]] = {
            "hgnc": ebv_protein_entries + [
                {"term": "CD21", ...},
                ...
            ],
            "uniprot": ebv_protein_entries,
            "cl": [...],
            "doid": [...],
        }
```

**Replace with**:
```python
        DEFAULT_BIOMEDICAL_DICT: dict[str, list[dict[str, Any]]] = {
            "viral": ebv_protein_entries,
            "hgnc": [
                {"term": "CD21", "canonical_id": "HGNC:2333", "symbol": "CR2", "aliases": ["CD21", "CR2", "Complement Receptor 2"]},
                {"term": "CD19", "canonical_id": "HGNC:1633", "symbol": "CD19", "aliases": ["B-lymphocyte antigen CD19"]},
                {"term": "CD20", "canonical_id": "HGNC:7436", "symbol": "MS4A1", "aliases": ["CD20", "MS4A1"]},
                {"term": "CD40", "canonical_id": "HGNC:1193", "symbol": "CD40", "aliases": ["TNFRSF5"]},
                {"term": "MYC", "canonical_id": "HGNC:7553", "symbol": "MYC", "aliases": ["c-Myc", "c-MYC"]},
                {"term": "BCL2", "canonical_id": "HGNC:990", "symbol": "BCL2", "aliases": ["Bcl-2"]},
                {"term": "TP53", "canonical_id": "HGNC:11998", "symbol": "TP53", "aliases": ["p53", "P53"]},
                {"term": "PD-L1", "canonical_id": "HGNC:17635", "symbol": "CD274", "aliases": ["PDL1", "PD-L1", "CD274"]},
                {"term": "NFKB1", "canonical_id": "HGNC:7794", "symbol": "NFKB1", "aliases": ["NF-kB", "NFKB", "p50"]},
                {"term": "STAT3", "canonical_id": "HGNC:11364", "symbol": "STAT3", "aliases": ["Signal transducer and activator of transcription 3"]},
            ],
            "uniprot": [],
            "cl": [...],   # keep existing cell type entries unchanged
            "doid": [...],  # keep existing disease entries unchanged
        }
```

Also update `TYPE_PRIORITY` in `entity_mapper.py` (at line 16) to include viral:
```python
TYPE_PRIORITY: dict[str, int] = {
    "CHEMICAL": 1,
    "GENE": 2,
    "PROTEIN": 2,
    "VIRAL_FACTOR": 2,
    "ANATOMY": 3,
    "CELL_TYPE": 3,
    "DISEASE": 4,
}
```

---

## AGENT 3: Spec Aligner

**Scope**: 5 fixes to align code defaults with the published engineering specification.  
**Risk**: Low-Medium. Embedding model change requires awareness of existing vector dimensions.  
**Commit message**: `refactor: spec alignment — BGE-M3, reranker, schema columns`

### Task 3.1 — Change default embedding model to BGE-M3

**File**: `app/retrieval/embeddings.py`

**Current (line 29)**:
```python
        self.model_name = model_name or os.getenv("EMBEDDINGS_MODEL", "allenai/specter2")
```

**Replace with**:
```python
        self.model_name = model_name or os.getenv("EMBEDDINGS_MODEL", "BAAI/bge-m3")
```

> **IMPORTANT**: The deployed server on `rinamochana` has 237k chunks embedded with Specter2 (768-dim). To avoid dimension mismatch, ALSO add `EMBEDDINGS_MODEL=allenai/specter2` to the `.env` file on the server until a full re-embedding is done. The code default should match the spec; the deployed override is temporary.

---

### Task 3.2 — Change default reranker to biomedical model

**File**: `app/retrieval/hybrid.py`

**Current (lines 31-33)**:
```python
        self.reranker_model_name = reranker_model_name or os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
```

**Replace with**:
```python
        self.reranker_model_name = reranker_model_name or os.getenv(
            "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
        )
```

---

### Task 3.3 — Add `section` and `quality_score` columns to schema

**File**: `app/database/schema.sql`

Add these columns to the existing table definitions:

**In `document_chunks` table (after `token_count INT,` on line 24)**, add:
```sql
    section VARCHAR(64),
```

**In `documents` table (after `parsed_json JSONB` on line 11)**, add:
```sql
    quality_score DOUBLE PRECISION,
    extraction_tier VARCHAR(16),
```

Also create a migration SQL file at `app/database/migrations/001_add_section_and_quality.sql`:
```sql
-- Migration: Add section column to document_chunks and quality columns to documents
-- Safe to run multiple times (IF NOT EXISTS / ADD COLUMN IF NOT EXISTS)

ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS section VARCHAR(64) DEFAULT NULL;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS quality_score DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS extraction_tier VARCHAR(16) DEFAULT NULL;
```

---

### Task 3.4 — Replace `print()` with `logger` in `hybrid.py`

**File**: `app/retrieval/hybrid.py`

Find any `print(...)` calls and replace with `logger.warning(...)` or `logger.info(...)`. If `logger` is not defined in this file, add `logger = logging.getLogger(__name__)` and `import logging` to imports.

---

### Task 3.5 — Use lazy `%s` formatting in logger calls

**File**: `app/materialization/materializer.py`

Find f-string logger calls like:
```python
logger.info(f"Upserting {len(entity_nodes)} entities...")
```

Replace with lazy formatting:
```python
logger.info("Upserting %d entities...", len(entity_nodes))
```

---

## AGENT 4: Doc Updater

**Scope**: Update project documentation to reflect audit outcomes. Run tests.  
**Depends on**: Agents 1-3 must complete first.  
**Commit message**: `docs: update handover and kanban with audit outcomes`

### Task 4.1 — Update `Handover.md`

Rewrite `Handover.md` with:

1. **Date header**: `2026-08-27 — Post-Audit Final Pass`
2. **System state**: Same metrics but update terminology:
   - Change "SPOKE relationship edges" → "Co-occurrence-derived candidate edges with heuristic predicate labels"
   - Change "Extracted Relationships" → "Candidate relationships (co-occurrence method, not LLM-extracted)"
3. **Audit fixes applied**: List all Phase 0-2 fixes with commit hashes
4. **Known limitations for white paper**:
   - Relationships are co-occurrence-based, not LLM-validated triples
   - Existing entities ingested before NER fix retain old labels
   - Deployed server still uses Specter2 embeddings (BGE-M3 is code default)
5. **Next steps**: Gold-standard evaluation set, LLM extraction pilot, re-embedding migration

### Task 4.2 — Update `Kanban.md`

1. Remove the claim in P01 that `Diagnostic_procedure → GENE` is correct
2. Mark all Phase 0-2 fixes as completed tasks
3. Add backlog items:
   - `T801`: LLM relationship extraction pilot (100 papers via Claude)
   - `T802`: Gold-standard evaluation benchmark (20-30 queries)
   - `T803`: Full re-embedding migration to BGE-M3
   - `T804`: Entity hygiene audit (SQL cleanup of misclassified entities)

### Task 4.3 — Run test suite

Execute on the codebase:
```bash
python -m pytest tests/ -v
```

All tests must pass. If any fail due to the NER label changes (Task 2.1) or confidence formula changes (Task 2.2), update the test expectations to match the new correct behavior.

### Task 4.4 — Update `Incident_Report_And_System_Status.md`

Add a new section:
```markdown
## 2026-08-27 — Code Audit Fixes

### Findings
- 3 critical bugs (missing imports, dead code)
- 4 incorrect NER label mappings creating false gene/disease/chemical entities
- Confidence formula producing systematically low scores (4-factor product vs. spec's weighted sum)
- PENDING edges materializing to Neo4j graph view (should be APPROVED only)
- Retracted papers not filtered during ingestion

### Fixes Applied
- [commit hash]: Phase 0 — 5 surgical bug fixes
- [commit hash]: Phase 1 — 6 scientific integrity fixes
- [commit hash]: Phase 2 — 5 spec alignment fixes
- [commit hash]: Phase 3 — Documentation updates
```

---

## Files Modified Summary

| File | Agent | Changes |
|---|---|---|
| `app/ingestion/pubmed_scraper.py` | 1, 2 | Add logger, retraction filtering, remove duplicate imports |
| `app/processing/entity_mapper.py` | 1, 2 | Add psycopg import, remove dup TYPE_PRIORITY, fix confidence formula, add auto-reject |
| `app/retrieval/graph.py` | 1 | Remove dead `matched` variable |
| `app/ingestion/pipeline.py` | 1, 2 | Fix return type, materialize only APPROVED edges |
| `app/processing/ner_extractor.py` | 2 | Fix 4 NER label mappings, add ANATOMY type |
| `app/processing/synonym_resolver.py` | 2 | Separate viral proteins from HGNC dict |
| `app/retrieval/embeddings.py` | 3 | Default to BGE-M3 |
| `app/retrieval/hybrid.py` | 3 | Default to bge-reranker-v2-m3, logger fix |
| `app/database/schema.sql` | 3 | Add section, quality_score, extraction_tier columns |
| `app/materialization/materializer.py` | 3 | Lazy logger formatting |
| `Handover.md` | 4 | Full rewrite with audit outcomes |
| `Kanban.md` | 4 | Fix P01, add T801-T804 |
| `Incident_Report_And_System_Status.md` | 4 | Add audit fix section |

---

## Verification Checklist

After all agents complete:

- [ ] `python -m pytest tests/ -v` — 100% pass rate
- [ ] `grep -rn "Diagnostic_procedure.*GENE" app/` — returns zero results
- [ ] `grep -rn "PENDING" app/ingestion/pipeline.py` — no PENDING in materialize call
- [ ] `grep -rn "allenai/specter2" app/retrieval/embeddings.py` — not in default (only in env override)
- [ ] `git diff --stat` — confirms only the 13 files above are modified

---

## APPENDIX A: Project Directory Map

```
ebv_KG/
├── .env                          # Environment variables (HF_TOKEN, NCBI_KEY, etc.)
├── GEMINI.md                     # Agent instructions (READ FIRST)
├── AgentBehavior.md              # Coding rules: surgical edits, simplicity, no speculation
├── Handover.md                   # Current system state (to be updated by Agent 4)
├── Kanban.md                     # Task tracker (to be updated by Agent 4)
├── EBV_KG_Code_Audit_Report.md   # Full audit report (rationale for all fixes)
├── Final_Pass_Fix_Plan.md        # Phased execution plan
├── Incident_Report_And_System_Status.md  # Historical incident log
├── ebv-rag-engineering-spec.md   # LIVING SPEC — the source of truth for architecture
├── ebv-rag-engineering-doc-v2.md # Supplementary design doc (v2.0)
├── run_pipeline.py               # CLI entrypoint: `python run_pipeline.py --query "..."`
├── queue_searches.sh             # Pueue batch job launcher (51 search terms)
├── run_server.sh                 # FastAPI server launcher
├── pyproject.toml                # Python 3.12+, hatchling build
├── docker-compose.yml            # PostgreSQL + Neo4j containers
│
├── app/
│   ├── main.py                   # FastAPI app factory
│   ├── api/
│   │   ├── routes.py             # Main REST endpoints (/query/hybrid, /graph/explore)
│   │   ├── hypothesis_routes.py  # Niche overlap hypothesis generation
│   │   ├── health_routes.py      # /health and /metrics endpoints
│   │   └── auth_routes.py        # PBKDF2-HMAC auth, sign-up, login
│   ├── database/
│   │   ├── schema.sql            # PostgreSQL DDL (8 tables)
│   │   └── schema.py             # Schema initializer
│   ├── ingestion/
│   │   ├── pipeline.py           # Main ETL orchestrator (search→parse→NER→embed→materialize)
│   │   ├── pubmed_scraper.py     # PubMed E-utilities API client
│   │   ├── pmc_parser.py         # JATS XML full-text parser
│   │   ├── pdf_extractor.py      # Grobid + PyMuPDF fallback
│   │   ├── geo_crawler.py        # GEO/SRA metadata crawler
│   │   ├── anndata_parser.py     # .h5ad / marker CSV parser
│   │   ├── anndata_cli.py        # CLI for single-cell data ingestion
│   │   └── embeddings_pipeline.py # Chunk → LanceDB vector indexing
│   ├── processing/
│   │   ├── ner_extractor.py      # BERN2 API + SciSpacy + HuggingFace NER  ← FIX NEEDED
│   │   ├── synonym_resolver.py   # Local dictionary + OLS API fallback     ← FIX NEEDED
│   │   ├── entity_mapper.py      # Normalize, upsert, co-occurrence rels   ← FIX NEEDED
│   │   └── ebv_scorer.py         # ELAS relevance scoring engine
│   ├── materialization/
│   │   ├── neo4j_client.py       # Neo4j driver wrapper
│   │   ├── materializer.py       # PostgreSQL → Neo4j graph sync
│   │   ├── kuzu_engine.py        # Kùzu embedded graph engine
│   │   ├── age_engine.py         # Apache AGE PostgreSQL extension
│   │   └── benchmark_graph_engines.py  # Graph engine comparison
│   ├── retrieval/
│   │   ├── embeddings.py         # SentenceTransformer client              ← FIX NEEDED
│   │   ├── vector.py             # LanceDB client wrapper
│   │   ├── hybrid.py             # Dense + sparse + cross-encoder rerank   ← FIX NEEDED
│   │   ├── graph.py              # Neo4j multi-hop graph retriever         ← FIX NEEDED
│   │   ├── subgraph_pruner.py    # SPOKE-style path ranking
│   │   ├── fact_serializer.py    # Graph facts → LLM prompt text
│   │   └── graph_rag_pipeline.py # Unified retrieval orchestrator
│   ├── synthesis/
│   │   ├── llm.py                # Claude API synthesis client
│   │   └── prompts.py            # System/user prompt templates
│   ├── discovery/
│   │   ├── lightrag_runner.py    # LightRAG batch indexing (not wired in)
│   │   └── harvest.py            # Discovery candidate harvester
│   └── evaluation/
│       └── benchmark.py          # Retrieval metrics (P@K, R@K, MRR)
│
├── tests/                        # 33 test files, 218+ unit tests
│   ├── conftest.py               # Shared fixtures
│   ├── test_entity_mapper.py     # ← will need test updates after confidence formula change
│   ├── test_ner_extractor.py     # ← will need test updates after NER label change
│   ├── test_synonym_resolver.py  # ← will need test updates after viral namespace change
│   └── ... (30 more test files)
│
├── data/
│   ├── staging/                  # Scraped XML + metadata JSONs
│   ├── lancedb/                  # LanceDB vector store
│   └── ebv_single_cell_markers.csv  # Single-cell marker data
│
└── design_directions/            # Architecture exploration docs
```

---

## APPENDIX B: Environment & Infrastructure

### Local `.env` Configuration
```
HF_TOKEN=<REDACTED_HF_TOKEN>
NCBI_KEY=<REDACTED_NCBI_KEY>
email_id=harshameghadri@gmail.com
FAST_STAGING_DIR=/mnt/scratch/ebv_KG_staging
ENABLE_OLS=false        # EBI OLS API disabled during bulk ingestion
ENABLE_BERN2=false      # KAIST BERN2 API disabled (endpoint was down)
CUDA_VISIBLE_DEVICES=0
USE_GPU=true
```

### Missing from `.env` (should be added for full spec compliance)
```
EMBEDDINGS_MODEL=allenai/specter2    # Temporary override until re-embedding to BGE-M3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
ANTHROPIC_API_KEY=<needed for Claude synthesis>
```

### Remote Server (`rinamochana`)
- **SSH**: `ssh rinamochana` (Tailscale IP: `100.80.27.49`)
- **Python venv**: `/home/harsha/ebv_KG_venv/bin/python`
- **Pueue binary**: `/storage/harsha_projects/server_environments/bin/pueue`
- **Pueue group**: `dbingest` (20 parallel GPU workers)
- **PostgreSQL**: `postgresql://postgres:postgrespassword@localhost:5432/ebv_rag`
- **Neo4j**: `bolt://localhost:7687` (user: `neo4j`)
- **FastAPI**: `http://100.80.27.49:8080/`
- **GPU**: CUDA device 0 (MPS hardware queuing, OMP/MKL threads capped at 2)

### Python Version
- **Requires**: Python ≥ 3.12
- **Build**: hatchling
- **Linting**: ruff (line-length 88, py312 target)
- **Testing**: pytest ≥ 8.2.0

---

## APPENDIX C: Test Suite Details

### Running Tests Locally
```bash
python -m pytest tests/ -v
```

### Running Tests on rinamochana
```bash
ssh rinamochana
cd /path/to/ebv_KG
/home/harsha/ebv_KG_venv/bin/python -m pytest tests/ -v
```

### Tests That Will Need Updates After Fixes
These test files assert behavior that will change:

1. **`tests/test_entity_mapper.py`** (24.9 KB, largest test file)
   - Confidence formula assertions will produce different scores
   - May assert PENDING status where auto-reject now skips the write
   
2. **`tests/test_ner_extractor.py`** (5.4 KB)
   - If any test sends `Diagnostic_procedure` labels and expects `GENE` output, update to expect filtering
   
3. **`tests/test_synonym_resolver.py`** (6.5 KB)
   - Tests that lookup viral proteins via `category="HGNC"` will fail — update to `category="viral"` or `category=None`

### Test Conftest Fixtures
`tests/conftest.py` (830 bytes) contains shared fixtures. Read it before modifying tests.

---

## APPENDIX D: Anti-Patterns — What NOT To Do

These mistakes were made in previous sessions. **Do not repeat them.**

### ❌ DO NOT set up recurring Pueue monitor cron jobs
A 2-hour recurring cron was set up to SSH into rinamochana and check queue status. It ran **366 iterations over 24 days** without being killed. This is exactly the "infinite loop" pattern the user hates. If you need to check something on the server, do it once, report, and stop.

### ❌ DO NOT use `pueue restart --all-failed` without checking why they failed
Previous sessions blindly restarted failed jobs, which caused task ID duplication (29,777 orphaned task clones). Always diagnose the failure first.

### ❌ DO NOT claim jobs are "running" without verifying
Previous sessions reported optimistic queue statuses to the user without actually checking. The user caught this and was extremely frustrated ("you are bullshitting right?"). **Verify before reporting.**

### ❌ DO NOT run full-table scans on the 29M-row `relationships` table
Previous sessions caused lock contention by running `SELECT *` or unscoped `MERGE` operations. Always scope to `doc_ids` or `LIMIT`.

### ❌ DO NOT add speculative code or "future-proofing"
`AgentBehavior.md` rule #2: "No features beyond what was asked. No abstractions for single-use code." The user enforces this strictly.

### ❌ DO NOT modify code adjacent to your fix
`AgentBehavior.md` rule #3: "Don't 'improve' adjacent code, comments, or formatting." Only touch what the fix requires.

### ❌ DO NOT run the ingestion pipeline (`run_pipeline.py`) during this session
This session is a code-fix pass, not an ingestion run. Do not trigger any database writes to PostgreSQL, Neo4j, or LanceDB.

---

## APPENDIX E: Key Design Decisions (ADR Summary)

These decisions are documented in `ebv-rag-engineering-spec.md` and must be respected:

| ADR | Decision | Rationale |
|---|---|---|
| ADR-001 | Graph: Apache AGE (PostgreSQL extension) | Kùzu archived after Apple acqui-hire; Neo4j kept as fallback |
| ADR-002 | Vectors: LanceDB (Arrow-native) | Replaced ChromaDB for rich scalar metadata pre-filtering |
| ADR-003 | Embeddings: BGE-M3 (1024-dim) + bge-reranker-v2 | Replaced Specter2; code default should match this |
| ADR-004 | Dual graph: Canonical KG + LightRAG Discovery Layer | LightRAG feeds weekly harvest queue, does not replace curated KG |

### Confidence Scoring (from spec, §4)
```
Entity Conf = 0.7 × NER Score + 0.3 × Normalization Conf
Rel Conf = 0.5 × LLM Extraction + 0.3 × Co-occurrence + 0.2 × Citation Overlap
Final = Rel Conf × (0.7 + 0.3 × min(Entity₁ Conf, Entity₂ Conf))

Gates:
  > 0.80 → Auto-APPROVED
  0.50–0.80 → PENDING (human review)
  < 0.50 → Auto-REJECTED (not written to DB)
  min(entity conf) < 0.60 → clamp final to 0.0
```

### Materialization Rule
Only relationships with `curation_status = 'APPROVED'` enter the Neo4j graph view. PENDING edges stay in PostgreSQL only.

---

## APPENDIX F: Database Current State

These are the verified counts as of 2026-08-27:

| Metric | Count |
|---|---|
| Documents (papers) | 13,301 |
| Document chunks | 237,725 |
| Normalized entities | 432,016 |
| Candidate relationships | 29,840,286 |
| Evidence citations | 37,850,043 |

The relationships are **co-occurrence-derived candidates** with heuristic keyword-based predicate labels (EXPRESSES, INTERACTS_WITH, ASSOCIATED_WITH, etc.), **not** LLM-extracted biological triples. The white paper must describe them accurately.
