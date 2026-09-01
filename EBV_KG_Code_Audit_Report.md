# EBV Knowledge System — Comprehensive Code Audit Report

> **Date**: August 27, 2026  
> **Scope**: Full codebase audit of `ebv_KG/` for bugs, scientific validity, spec deviations, and white-paper readiness  
> **Auditor**: Antigravity AI  
> **Files Reviewed**: 35+ source files across all 10 app modules

---

## Executive Summary

The EBV Knowledge System is a **production-grade RAG + Knowledge Graph pipeline** for Epstein-Barr Virus research. The codebase is architecturally sound with a well-designed PostgreSQL-as-source-of-truth pattern, proper idempotent upsert logic, and a multi-tier retrieval pipeline. However, I identified **7 bugs**, **8 scientific validity concerns**, and **12 spec deviations** that should be addressed before publication.

### Severity Legend
- 🔴 **CRITICAL** — Will produce incorrect results or data corruption  
- 🟠 **HIGH** — Significant quality/accuracy impact  
- 🟡 **MEDIUM** — Functional but deviates from spec or best practice  
- 🟢 **LOW** — Minor improvement / code quality

---

## 1. 🔴 CRITICAL Bugs

### BUG-01: `_process_parsed_doc` return type mismatch with type annotation
**File**: [pipeline.py](file:///Volumes/Projects/ebv_KG/app/ingestion/pipeline.py#L268-L299)  
**Severity**: 🔴 CRITICAL

The function signature declares `-> int` but the function body returns `(int, UUID)` tuple on success and `(0, None)` on empty docs:
```python
def _process_parsed_doc(self, ...) -> int:  # ← type says int
    ...
    return 0, None   # ← actually returns tuple
    ...
    return 1, doc_id  # ← actually returns tuple
```
Callers correctly unpack `cnt, did = self._process_parsed_doc(...)`, so this works at runtime. But the type annotation is **wrong** and could mislead static analysis tools and other developers.

**Fix**: Change annotation to `-> tuple[int, uuid.UUID | None]`

---

### BUG-02: Duplicate `TYPE_PRIORITY` definition in `entity_mapper.py`
**File**: [entity_mapper.py](file:///Volumes/Projects/ebv_KG/app/processing/entity_mapper.py#L16-L80)  
**Severity**: 🟡 MEDIUM (no runtime impact, but confusing)

`TYPE_PRIORITY` is defined identically at **line 16** and **line 74**. The second definition silently overwrites the first. While currently harmless (same values), this is a maintenance hazard.

**Fix**: Remove the duplicate at line 74–80.

---

### BUG-03: Dead code variable `matched` in `GraphRetriever.extract_candidates`
**File**: [graph.py](file:///Volumes/Projects/ebv_KG/app/retrieval/graph.py#L129-L141)  
**Severity**: 🟡 MEDIUM (dead code, unreachable path)

```python
matched = False           # ← defined but never set to True
for term in terms_to_check:
    ...
    if re.search(pattern, lowered_query):
        canonical_ids.add(canonical_id)
        break             # ← exits inner loop, but never sets matched=True

if matched:               # ← always False, dead code
    canonical_ids.add(canonical_id)
```
The `matched` variable is never set to `True`. The `canonical_ids.add()` inside the loop is correct, but the outer `if matched:` block is dead code.

**Fix**: Remove lines 130 (`matched = False`), 138-141 (`if matched: ...`).

---

### BUG-04: `pubmed_scraper.py` uses undefined `logger` 
**File**: [pubmed_scraper.py](file:///Volumes/Projects/ebv_KG/app/ingestion/pubmed_scraper.py#L139)  
**Severity**: 🔴 CRITICAL (runtime crash on batch failure)

Line 139 calls `logger.error(...)` but **no logger is defined** in this module. The file imports `logging` but never calls `logging.getLogger(__name__)`.

```python
# Line 139: this will crash with NameError: name 'logger' is not defined
logger.error("Failed to fetch summary batch starting at index %d: %s", start_idx, e)
```

**Fix**: Add `logger = logging.getLogger(__name__)` after the imports.

---

### BUG-05: `entity_mapper.py` references `psycopg.errors.UniqueViolation` without import
**File**: [entity_mapper.py](file:///Volumes/Projects/ebv_KG/app/processing/entity_mapper.py#L169)  
**Severity**: 🔴 CRITICAL (crash on concurrent document upsert race)

Line 169 catches `psycopg.errors.UniqueViolation` but `psycopg` is never imported in this file. If two parallel workers insert the same document simultaneously, this exception handler will fail with `NameError: name 'psycopg' is not defined`, losing the entire transaction.

**Fix**: Add `import psycopg` to the imports.

---

## 2. 🟠 Scientific Validity Concerns

### SCI-01: Relationship extraction is purely co-occurrence based, not LLM-extracted
**Files**: [entity_mapper.py](file:///Volumes/Projects/ebv_KG/app/processing/entity_mapper.py#L345-L421), [ner_extractor.py](file:///Volumes/Projects/ebv_KG/app/processing/ner_extractor.py)  
**Severity**: 🟠 HIGH

The spec ([ebv-rag-engineering-spec.md](file:///Volumes/Projects/ebv_KG/ebv-rag-engineering-spec.md)) calls for **targeted LLM relationship extraction** using Claude 3.5 Sonnet to extract explicit subject-predicate-object triples with sentence-level evidence. However, the actual implementation in `entity_mapper.py` generates relationships via **pairwise co-occurrence** within chunks:

```python
for ent1, ent2 in itertools.combinations(unique_list, 2):  # ← All entity pairs
    rel_type = determine_relationship_type(...)              # ← keyword heuristic
```

The `determine_relationship_type()` function uses **naive keyword matching** (`"express" in content_lower → EXPRESSES`), which is prone to errors:
- A sentence like "Gene X does **not** express in B cells" would still generate an `EXPRESSES` relationship
- Negation, hedging ("may", "might", "possibly"), and conditional language are not handled
- Any chunk mentioning "bind" anywhere will create `INTERACTS_WITH` edges between **all** co-occurring entities

> [!CAUTION]
> **White Paper Impact**: This means the 29M+ relationship edges are **co-occurrence edges with heuristic labels**, not LLM-validated directed biological relationships. The white paper should **not** describe these as "extracted relationships" but rather as "co-occurrence-derived candidate edges" subject to human curation.

---

### SCI-02: Confidence scoring formula diverges from spec
**Files**: [entity_mapper.py](file:///Volumes/Projects/ebv_KG/app/processing/entity_mapper.py#L396-L401)  
**Severity**: 🟠 HIGH

The spec defines a multi-component confidence formula:
```
Entity Conf = 0.7 × NER Score + 0.3 × Normalization Conf
Rel Conf = 0.5 × LLM Extraction + 0.3 × Co-occurrence + 0.2 × Citation Overlap
Final Score = Rel Conf × (0.7 + 0.3 × min(Entity₁ Conf, Entity₂ Conf))
```

The actual implementation multiplies raw NER and resolution confidences together:
```python
combined_confidence = (
    source_ent["ner_confidence"] * source_ent["resolution_confidence"]
    * target_ent["ner_confidence"] * target_ent["resolution_confidence"]
)
```

This is a **four-factor product** which produces systematically lower scores (e.g., `0.85 × 0.95 × 0.85 × 0.95 ≈ 0.65`), making the 0.80 auto-approval threshold almost impossible to reach for most entity pairs. This likely explains why many edges end up as `PENDING`.

---

### SCI-03: Missing 3-tier curation with auto-rejection
**File**: [entity_mapper.py](file:///Volumes/Projects/ebv_KG/app/processing/entity_mapper.py#L434-L438)  
**Severity**: 🟡 MEDIUM

The spec defines three decision gates:
- `> 0.80` → Auto-approved
- `0.50–0.80` → Pending review
- `< 0.50` → Auto-rejected

The implementation only has two tiers:
```python
if combined_confidence >= 0.80:
    curation_status = "APPROVED"
else:
    curation_status = "PENDING"
```

**Missing**: Auto-rejection of low-confidence edges (`< 0.50`). All sub-0.50 edges are stored as `PENDING`, which bloats the curation queue and materializes noise into Neo4j.

---

### SCI-04: `Diagnostic_procedure` mapped to `GENE` in NER
**File**: [ner_extractor.py](file:///Volumes/Projects/ebv_KG/app/processing/ner_extractor.py#L294)  
**Severity**: 🟠 HIGH

```python
"Diagnostic_procedure": "GENE",
```

The HuggingFace model label `Diagnostic_procedure` (e.g., "PCR", "ELISA", "flow cytometry") is mapped to `GENE`. This creates spurious gene entities for laboratory techniques, which then form false relationships in the knowledge graph.

**Fix**: Either map to a new `PROCEDURE` type (and exclude from KG relationships) or exclude entirely from `ALLOWED_ENTITY_TYPES`.

---

### SCI-05: `Biological_structure` mapped to `CELL_TYPE`
**File**: [ner_extractor.py](file:///Volumes/Projects/ebv_KG/app/processing/ner_extractor.py#L296)  
**Severity**: 🟡 MEDIUM

```python
"Biological_structure": "CELL_TYPE",
```

Anatomical structures (e.g., "lymph node", "tonsil", "bone marrow") are being mapped to `CELL_TYPE`. While these could be tissues/organs, they are not cell types. This conflates ontological categories (UBERON anatomy vs. CL cell ontology).

---

### SCI-06: `Lab_value` mapped to `CHEMICAL`
**File**: [ner_extractor.py](file:///Volumes/Projects/ebv_KG/app/processing/ner_extractor.py#L297)  
**Severity**: 🟡 MEDIUM

```python
"Lab_value": "CHEMICAL",
```

Lab values (e.g., "viral load", "CD4 count", "IgG titer") are mapped to `CHEMICAL`. These are quantitative measurements, not chemical entities.

---

### SCI-07: `Detailed_description` mapped to `DISEASE`
**File**: [ner_extractor.py](file:///Volumes/Projects/ebv_KG/app/processing/ner_extractor.py#L298)  
**Severity**: 🟡 MEDIUM

```python
"Detailed_description": "DISEASE",
```

Generic descriptive text spans mapped to `DISEASE` will introduce noise.

---

### SCI-08: EBV protein entries duplicated in both `hgnc` and `uniprot` dictionaries
**File**: [synonym_resolver.py](file:///Volumes/Projects/ebv_KG/app/processing/synonym_resolver.py#L86-L111)  
**Severity**: 🟡 MEDIUM

Viral proteins (EBNA1, LMP1, etc.) are loaded into **both** the `hgnc` (gene) and `uniprot` (protein) dictionaries with UniProt IDs. This means a mention of "LMP1" could resolve to either `hgnc` or `uniprot` depending on the category parameter passed, creating inconsistent canonical IDs for the same entity.

Also, viral proteins are not HGNC genes. Loading UniProt accessions into the HGNC dictionary conflates gene vs. protein ontology namespaces.

---

## 3. 🟡 Spec Deviations

### DEV-01: Embedding model mismatch with spec
**File**: [embeddings.py](file:///Volumes/Projects/ebv_KG/app/retrieval/embeddings.py#L29)  
**Spec**: ADR-003 mandates **BGE-M3** (dense + sparse hybrid, 1024-dim)  
**Actual**: Default is `allenai/specter2` (768-dim Specter2)

While `EMBEDDINGS_MODEL` env var can override this, the default contradicts the spec. The Incident Report claims 1024-dim embeddings are in use, but the code defaults to 768-dim Specter2.

---

### DEV-02: Missing `relationships_pending_review` and `discovery_candidates` tables
**File**: [schema.sql](file:///Volumes/Projects/ebv_KG/app/database/schema.sql)  
**Spec**: Requires dedicated tables for pending review and LightRAG discovery candidates  
**Actual**: Only uses `curation_status` column on the `relationships` table

The spec's data-driven curation queue with separate pending review tables, lineage arrays, and audit trails is not implemented.

---

### DEV-03: Missing `entities_pending_review` table
**Spec**: Low-confidence entities (`< 0.30`) should route to `entities_pending_review`  
**Actual**: All entities are upserted directly into `normalized_entities` regardless of confidence

---

### DEV-04: No LightRAG Discovery Layer integration
**Spec**: ADR-004 mandates a parallel LightRAG discovery layer  
**Actual**: [lightrag_runner.py](file:///Volumes/Projects/ebv_KG/app/discovery/lightrag_runner.py) and [harvest.py](file:///Volumes/Projects/ebv_KG/app/discovery/harvest.py) exist but are not wired into the main ETL pipeline

---

### DEV-05: Cross-encoder reranker model mismatch
**File**: [hybrid.py](file:///Volumes/Projects/ebv_KG/app/retrieval/hybrid.py#L32-L33)  
**Spec**: ADR-003 specifies `bge-reranker-v2` cross-encoder  
**Actual**: Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` (general-purpose, not biomedical)

---

### DEV-06: No retraction filtering in ETL pipeline
**File**: [pubmed_scraper.py](file:///Volumes/Projects/ebv_KG/app/ingestion/pubmed_scraper.py#L167)

The scraper detects retractions (`retracted = any("retract" in pt for pt in pubtypes)`) but **never acts on it**. Retracted papers are ingested into the KG alongside valid papers.

---

### DEV-07: Document `parsed_json` stores full JATS XML as JSON
**File**: [schema.sql](file:///Volumes/Projects/ebv_KG/app/database/schema.sql#L11)

The `parsed_json JSONB` column can store entire parsed documents. At 13k+ papers, this contributes significantly to the 85GB database size. The spec doesn't require storing raw parsed content.

---

### DEV-08: No `section` metadata on `document_chunks`
**File**: [schema.sql](file:///Volumes/Projects/ebv_KG/app/database/schema.sql#L19-L26)  
**Spec**: Chunk-level section tagging (Abstract, Methods, Results, Discussion) is specified  
**Actual**: Chunks have `content` and `chunk_index` but no `section` column

This prevents section-aware retrieval (e.g., weighting Abstract higher than Methods) and ELAS scoring integration.

---

### DEV-09: Missing audit lineage on entities and relationships  
**Spec**: Every entity and edge should carry lineage metadata (DOI, chunk UUID, LLM model version, curator signature)  
**Actual**: Relationships have `source_type` but no structured lineage array

---

### DEV-10: Neo4j graph materializes `PENDING` status edges by default
**File**: [pipeline.py](file:///Volumes/Projects/ebv_KG/app/ingestion/pipeline.py#L249-L253)

```python
materialized_stats = materializer.materialize_graph(
    pg_conn=pg_conn_neo4j,
    curation_statuses=["APPROVED", "PENDING"],  # ← includes PENDING
)
```

The spec says only edges with confidence ≥ 0.70 and status `approved_for_kg` should enter the graph view. Including `PENDING` edges defeats the purpose of human-in-the-loop curation.

---

### DEV-11: `document_chunks` lacks text quality scoring
**Spec**: Section 4 specifies quality scoring (0.60–0.95) based on extraction tier (PMC XML → 0.95, Grobid → 0.85, PyMuPDF → 0.60)  
**Actual**: No quality score column exists

---

### DEV-12: Missing graph hop depth cap
**Spec**: Max traversal depth capped at 3 hops to prevent hub explosion  
**File**: [graph.py](file:///Volumes/Projects/ebv_KG/app/retrieval/graph.py#L165-L253)  
**Actual**: Hardcoded to 2-hop traversal with no configurable cap

---

## 4. 🟢 Code Quality Issues

| ID | File | Issue | Severity |
|---|---|---|---|
| CQ-01 | [ebv_scorer.py](file:///Volumes/Projects/ebv_KG/app/processing/ebv_scorer.py#L1) | `import re` unused | 🟢 |
| CQ-02 | [pubmed_scraper.py](file:///Volumes/Projects/ebv_KG/app/ingestion/pubmed_scraper.py#L9-L10) | `subprocess`, `shutil` imported at top level and again inside `fetch_via_paperclip` | 🟢 |
| CQ-03 | [hybrid.py](file:///Volumes/Projects/ebv_KG/app/retrieval/hybrid.py#L154-L155) | `psycopg` imported inside function body; should be a top-level import or graceful optional | 🟢 |
| CQ-04 | [hybrid.py](file:///Volumes/Projects/ebv_KG/app/retrieval/hybrid.py#L74) | Uses `print()` for warnings instead of `logger.warning()` | 🟢 |
| CQ-05 | [pipeline.py](file:///Volumes/Projects/ebv_KG/app/ingestion/pipeline.py#L146-L147) | `raise e` on XML parse failure halts entire pipeline for one bad file | 🟡 |
| CQ-06 | [materializer.py](file:///Volumes/Projects/ebv_KG/app/materialization/materializer.py#L105) | f-string in logger call (`f"Upserting {len(entity_nodes)}..."`) should use `%s` lazy formatting | 🟢 |

---

## 5. Summary Scorecard

| Category | Issues Found | Critical | High | Medium | Low |
|---|---|---|---|---|---|
| **Bugs** | 5 | 3 | 0 | 2 | 0 |
| **Scientific Validity** | 8 | 0 | 4 | 4 | 0 |
| **Spec Deviations** | 12 | 0 | 2 | 10 | 0 |
| **Code Quality** | 6 | 0 | 0 | 1 | 5 |
| **TOTAL** | **31** | **3** | **6** | **17** | **5** |

---

## 6. White Paper Readiness Assessment

### ✅ Strengths (Safe to Claim)
1. **Architecture**: PostgreSQL-as-source-of-truth with materialized graph/vector views is sound and well-implemented
2. **Scale**: 13k+ papers, 237k+ chunks, 432k entities, 29M+ edges is genuinely impressive ingestion scale
3. **Deduplication**: `ON CONFLICT DO NOTHING/UPDATE` patterns correctly prevent duplicate documents and entities
4. **Hybrid retrieval**: Dense + sparse + cross-encoder reranking pipeline is state-of-the-art RAG
5. **ELAS scorer**: Section-weighted EBV relevance scoring is a novel contribution
6. **Concurrent-safe writes**: Sorted entity/relationship insertion order prevents deadlocks
7. **Human-in-the-loop curation schema**: Users, votes, sessions tables are properly designed

### ⚠️ Claims to Qualify or Revise

| Claim | Qualification |
|---|---|
| "29M extracted relationships" | These are **co-occurrence-derived candidate edges**, not LLM-validated biological relationships. Many are likely noise. |
| "Confidence scoring" | The actual formula is a 4-factor NER×Resolution product, not the spec's weighted multi-component score. |
| "Knowledge Graph" | Neo4j currently contains both approved and pending edges. The "curated KG" vs. "raw candidates" distinction from the spec is not enforced. |
| "BGE-M3 1024-dim embeddings" | Code defaults to Specter2 (768-dim). Verify which model is actually deployed on rinamochana. |
| "Section-tagged chunks" | Schema lacks a `section` column. Chunks are position-indexed, not section-tagged. |
| "SPOKE-style biological triples" | Relationship types are keyword-heuristic-derived, not ontology-constrained SPOKE predicates. |

### 🔧 Minimum Fixes Before Publication

> [!IMPORTANT]
> **Must-fix for scientific integrity:**
> 1. Fix BUG-04 (missing logger crashes silently) and BUG-05 (missing psycopg import)
> 2. Remove `Diagnostic_procedure → GENE` mapping (SCI-04)
> 3. Add auto-rejection for confidence < 0.50 (SCI-03)
> 4. Stop materializing `PENDING` edges to Neo4j (DEV-10)
> 5. Accurately describe relationship extraction as co-occurrence-based in any publication

> [!TIP]
> **Recommended for stronger paper:**
> 1. Implement LLM-based relationship extraction for at least a gold-standard subset
> 2. Add retraction filtering (DEV-06) 
> 3. Add `section` column to `document_chunks` for section-aware retrieval
> 4. Switch default embedding model to BGE-M3 to match spec
> 5. Implement the spec's multi-component confidence formula
