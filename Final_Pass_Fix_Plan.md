# EBV Knowledge System — Final-Pass Fix Plan

> **Purpose**: Last engineering pass before white paper submission  
> **Estimated Total**: ~6-8 hours of focused work  
> **Reference**: [EBV_KG_Code_Audit_Report.md](file:///Volumes/Projects/ebv_KG/EBV_KG_Code_Audit_Report.md)

---

## Phase 0: Surgical Bug Fixes (30 min)

Quick, safe fixes. Zero risk of data corruption. Can be done in one commit.

| # | Fix | File | Lines | Effort |
|---|---|---|---|---|
| F0.1 | Add `logger = logging.getLogger(__name__)` | `app/ingestion/pubmed_scraper.py` | After L15 | 1 min |
| F0.2 | Add `import psycopg` to imports | `app/processing/entity_mapper.py` | L1-L9 | 1 min |
| F0.3 | Remove duplicate `TYPE_PRIORITY` at L74-L80 | `app/processing/entity_mapper.py` | L73-L80 | 1 min |
| F0.4 | Remove dead `matched` variable and unreachable `if matched:` | `app/retrieval/graph.py` | L129-L141 | 2 min |
| F0.5 | Fix return type annotation `-> int` to `-> tuple[int, uuid.UUID | None]` | `app/ingestion/pipeline.py` | L274 | 1 min |

---

## Phase 1: Scientific Integrity Fixes (2-3 hrs)

These directly affect the correctness of the knowledge graph and must be fixed before any publication claims.

### F1.1 — Fix NER Label Mappings (SCI-04, SCI-05, SCI-06, SCI-07)
**File**: `app/processing/ner_extractor.py` (L286-L304)  
**Effort**: 15 min

```diff
 HF_TYPE_MAP = {
     "Gene_or_genome": "GENE",
     "Disease_disorder": "DISEASE",
     "Chemical": "CHEMICAL",
     "Cell": "CELL_TYPE",
     "Organism_substance": "CHEMICAL",
     "Sign_or_symptom": "DISEASE",
     "Sign_symptom": "DISEASE",
-    "Diagnostic_procedure": "GENE",
+    # Excluded: "Diagnostic_procedure" — lab techniques are not genes
     "Medication": "CHEMICAL",
-    "Biological_structure": "CELL_TYPE",
+    "Biological_structure": "ANATOMY",
-    "Lab_value": "CHEMICAL",
+    # Excluded: "Lab_value" — quantitative measurements are not chemicals
-    "Detailed_description": "DISEASE",
+    # Excluded: "Detailed_description" — generic text spans are not diseases
     "GENE": "GENE",
     "PROTEIN": "PROTEIN",
     "CELL_TYPE": "CELL_TYPE",
     "DISEASE": "DISEASE",
     "CHEMICAL": "CHEMICAL",
+    "ANATOMY": "ANATOMY",
 }
```

Also add `"ANATOMY"` to `ALLOWED_ENTITY_TYPES` and update `TYPE_PRIORITY` with `"ANATOMY": 3`.

> **IMPORTANT**: This changes NER output for future ingestion runs. Existing entities from prior runs will retain their old labels. Consider a one-time SQL cleanup to reclassify affected entities, or note this as a limitation.

### F1.2 — Implement Spec-Aligned Confidence Formula (SCI-02)
**File**: `app/processing/entity_mapper.py` (L396-L401)  
**Effort**: 30 min

Replace the 4-factor product with the spec's weighted formula:

```python
# Current (wrong):
combined_confidence = src_ner * src_res * tgt_ner * tgt_res

# Spec formula:
entity_conf_src = 0.7 * src_ner + 0.3 * src_res
entity_conf_tgt = 0.7 * tgt_ner + 0.3 * tgt_res
min_entity_conf = min(entity_conf_src, entity_conf_tgt)

# Since we don't have LLM extraction yet, use co-occurrence as base:
co_occurrence_strength = 0.6  # fixed for co-occurrence method
rel_conf = co_occurrence_strength  # no LLM component yet

# Apply entity confidence gate
if min_entity_conf < 0.60:
    combined_confidence = 0.0
else:
    combined_confidence = rel_conf * (0.7 + 0.3 * min_entity_conf)
```

### F1.3 — Add 3-Tier Curation Gate with Auto-Rejection (SCI-03)
**File**: `app/processing/entity_mapper.py` (L434-L438)  
**Effort**: 10 min

```diff
 # Determine 3-tier curation status
 if combined_confidence >= 0.80:
     curation_status = "APPROVED"
-else:
+elif combined_confidence >= 0.50:
     curation_status = "PENDING"
+else:
+    # Auto-reject low-confidence edges — don't write to DB
+    continue
```

### F1.4 — Stop Materializing PENDING Edges to Neo4j (DEV-10)
**File**: `app/ingestion/pipeline.py` (L249-L253)  
**Effort**: 5 min

```diff
 materialized_stats = materializer.materialize_graph(
     pg_conn=pg_conn_neo4j,
-    curation_statuses=["APPROVED", "PENDING"],
+    curation_statuses=["APPROVED"],
     doc_ids=processed_doc_ids if processed_doc_ids else None
 )
```

### F1.5 — Activate Retraction Filtering (DEV-06)
**File**: `app/ingestion/pubmed_scraper.py` (L369-L409)  
**Effort**: 15 min

In the `scrape()` method, skip retracted papers:

```python
meta = metadata_map.get(pmid, {...})

# Skip retracted papers
if meta.get("retracted"):
    logger.info("Skipping retracted paper PMID:%s", pmid)
    continue
```

### F1.6 — Separate Viral Protein Namespace from HGNC (SCI-08)
**File**: `app/processing/synonym_resolver.py` (L86-L111)  
**Effort**: 20 min

Move EBV viral protein entries out of the `hgnc` dictionary into a new `viral` category:

```diff
 DEFAULT_BIOMEDICAL_DICT: dict[str, list[dict[str, Any]]] = {
-    "hgnc": ebv_protein_entries + [
+    "viral": ebv_protein_entries,
+    "hgnc": [
         {"term": "CD21", ...},
         ...
     ],
-    "uniprot": ebv_protein_entries,
+    "uniprot": [],  # viral proteins already in "viral" category
 }
```

---

## Phase 2: Spec Alignment and Quality (2-3 hrs)

These make the system match its own published specification.

### F2.1 — Default Embedding Model to BGE-M3 (DEV-01)
**File**: `app/retrieval/embeddings.py` (L29)  
**Effort**: 5 min

```diff
-self.model_name = model_name or os.getenv("EMBEDDINGS_MODEL", "allenai/specter2")
+self.model_name = model_name or os.getenv("EMBEDDINGS_MODEL", "BAAI/bge-m3")
```

> **WARNING**: Changing the default model means new embeddings will be 1024-dim while existing LanceDB vectors are 768-dim (Specter2). Options:
> 1. **Re-embed all chunks** (clean but expensive — ~237k chunks)
> 2. **Keep Specter2 deployed** and set `EMBEDDINGS_MODEL=allenai/specter2` in `.env` on rinamochana, then note in the white paper that BGE-M3 is the target model pending migration

### F2.2 — Upgrade Cross-Encoder Reranker (DEV-05)
**File**: `app/retrieval/hybrid.py` (L31-L33)  
**Effort**: 5 min

```diff
 self.reranker_model_name = reranker_model_name or os.getenv(
-    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
+    "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
 )
```

### F2.3 — Add `section` Column to `document_chunks` (DEV-08)
**File**: `app/database/schema.sql`  
**Effort**: 20 min

```sql
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS section VARCHAR(64) DEFAULT NULL;
```

Then update chunk insertion in `entity_mapper.py` to populate `section` from parsed chunk metadata (PMC parser already extracts section names).

### F2.4 — Add `quality_score` Column to Documents (DEV-11)
**File**: `app/database/schema.sql`  
**Effort**: 15 min

```sql
ALTER TABLE documents ADD COLUMN IF NOT EXISTS quality_score FLOAT DEFAULT NULL;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS extraction_tier VARCHAR(16) DEFAULT NULL;
```

Update pipeline to set:
- `quality_score=0.95, extraction_tier='pmc_xml'` for PMC XML
- `quality_score=0.85, extraction_tier='grobid'` for Grobid
- `quality_score=0.60, extraction_tier='pymupdf'` for PyMuPDF/OCR

### F2.5 — Minor Code Quality Cleanup
**Effort**: 15 min total

| Fix | File | Action |
|---|---|---|
| Remove duplicate `subprocess`/`shutil` imports | `app/ingestion/pubmed_scraper.py` | Remove inner imports at L263-265 |
| Replace `print()` with `logger.warning()` | `app/retrieval/hybrid.py` L74 | Use logger |
| Use lazy `%s` formatting in logger calls | `app/materialization/materializer.py` L105 | Replace f-strings in logger |

---

## Phase 3: White Paper Readiness (1-2 hrs)

### F3.1 — Honest Relationship Extraction Description
**Action**: Update `Handover.md` and `Kanban.md`

Change terminology from "SPOKE relationship edges" / "Extracted Relationships" to:
- "**Co-occurrence-derived candidate edges** with heuristic predicate labels"
- Note that LLM-based triple extraction (Claude 3.5 Sonnet) is specified but not yet deployed

### F3.2 — Update Handover.md with Audit Outcomes
**Action**: Rewrite the Priority Execution Blueprint to reflect the completed audit findings and Phase 0-2 fixes.

### F3.3 — Clean Up Kanban.md
**Action**: 
- Remove the incorrect claim that `Diagnostic_procedure -> GENE` mapping is correct (P01)
- Add new tasks for any Phase 1-2 fixes that aren't completed in this session

### F3.4 — Verify Test Suite Still Passes
**Action**: Run `pytest tests/ -v` after all changes to confirm no regressions.

---

## What Else Would Make This Project Solid

Beyond the fixes above, these would strengthen the white paper:

### High-Value Additions (if time permits)

1. **Gold-Standard Evaluation Set**: Create 20-30 curated EBV queries with known-correct answers and run retrieval precision/recall/NDCG metrics. Without quantitative evaluation, the white paper has no benchmark numbers.

2. **LLM Relationship Extraction Pilot**: Run Claude 3.5 Sonnet extraction on a subset of 100 high-quality PMC papers to generate true subject-predicate-object triples with evidence spans. This would:
   - Validate the spec's design  
   - Provide a comparison baseline (LLM vs. co-occurrence)
   - Give publishable precision/recall numbers

3. **Entity Count Hygiene Audit**: Run a SQL query to count how many `normalized_entities` have `entity_type = 'GENE'` but canonical IDs that don't match HGNC format. This reveals the downstream impact of the `Diagnostic_procedure -> GENE` mapping.

4. **Graph Density Analysis**: Calculate the average degree, clustering coefficient, and connected component statistics of the Neo4j graph. This gives publishable network topology metrics.

5. **ELAS Scoring Validation**: Run the EBV scorer against a held-out set of known-EBV and known-non-EBV papers. Report precision/recall of the relevance gate.

### Architecture Diagram
A clean Mermaid diagram showing the ETL pipeline, data stores, and query flow would be essential for the white paper's methods section.

---

## Execution Order

```
Phase 0 (F0.1-F0.5) -> commit "fix: critical bugs from audit"
    |
Phase 1 (F1.1-F1.6) -> commit "fix: scientific integrity — NER labels, confidence formula, curation gates"
    |
Phase 2 (F2.1-F2.5) -> commit "refactor: spec alignment — BGE-M3, reranker, schema columns"
    |
Phase 3 (F3.1-F3.4) -> commit "docs: update handover and kanban with audit outcomes"
    |
pytest tests/ -v -> verify 100% pass rate
```

> **Recommendation**: Execute Phase 0 and Phase 1 immediately — they're the critical-path fixes. Phase 2 and 3 can follow in a second pass.
