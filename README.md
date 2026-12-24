# EBV Knowledge System 🧬📊

> **A Multi-Scale Knowledge Graph & Retrieval-Augmented Generation (Graph-RAG) Platform for Epstein-Barr Virus Research**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![LanceDB](https://img.shields.io/badge/LanceDB-VectorStore-orange.svg)](https://lancedb.github.io/lancedb/)
[![Neo4j](https://img.shields.io/badge/Neo4j-GraphDB-45818e.svg)](https://neo4j.com/)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-yellow.svg)](LICENSE)

---

## 📌 Executive Summary & Motivation

Epstein-Barr Virus (EBV) research is historically fragmented across isolated biological domain silos:
* **Virology**: Mechanistic viral gene regulation (e.g., `LMP1`, `EBNA2`, `EBNA3C`).
* **Oncology**: Pathogenesis of Burkitt Lymphoma (BL), Nasopharyngeal Carcinoma (NPC), and Hodgkin Lymphoma.
* **Immunology**: Latent membrane proteins and B cell fate (e.g., Atypical B cells, Germinal Center niches).
* **Neurology**: Strong epidemiologic and mechanistic links to Multiple Sclerosis (MS).

The **EBV Knowledge System** bridges these research silos by serving as a unified, queryable reference layer. It integrates multi-scale biomedical data—from full-text scientific literature and single-cell RNA-seq marker datasets to structured ontology graphs—into a **Graph-RAG platform**.

---

## 🚀 Key Features

* **Literature Knowledge Graph**: Links 7 entity types (`GENE`, `PROTEIN`, `VIRAL_FACTOR`, `CELL_TYPE`, `DISEASE`, `CHEMICAL`, `ANATOMY`) through co-occurrence edges that keep their supporting passages and a confidence score. See [How the graph is built](#-how-the-graph-is-built-and-its-limits).
* **Hybrid Subgraph Vector RAG**: Combines dense semantic vector retrieval (**LanceDB**, with `BAAI/bge-m3` embeddings by default and `allenai/specter2` as an option) with multi-hop graph traversal.
* **SPOKE-Inspired Path Pruning**: Features a vector-similarity 2-hop neighborhood pruner (`SubgraphPruner`) and path-to-text fact serializer (`FactSerializer`) to fit long graph contexts into LLM prompts without noise.
* **Single-Cell Omics Funnel**: Includes an `AnnData` parser (`.h5ad` & marker CSVs) that extracts cell-type marker genes and calculates edge confidence from $log_2\text{FC}$ and $p_{\text{adj}}$ values.
* **Cross-Silo Hypothesis Engine**: Surfaces shared biological niches and cellular phenotypes (e.g., $TBX21^+$ Atypical B cells overlapping between Multiple Sclerosis and Burkitt Lymphoma).
* **Pluggable Graph Engines**: Built-in support for **Neo4j** (primary graph store), embedded C++ **KùzuDB** (zero-dependency local execution), and **PostgreSQL Apache AGE** (relational graph extension).
* **Interactive Visual Dashboard**: Includes a responsive web interface powered by **Cytoscape.js** for visual 2-hop subgraph navigation and dual literature provenance citations.

---

## 📐 System Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │      Literature & Multi-Omics Sources        │
                    │   (PubMed JATS XML, Single-Cell Omics)       │
                    └──────────────────────┬───────────────────────┘
                                           │
                                           ▼
                    ┌──────────────────────────────────────────────┐
                    │     Ingestion & Bio-NER Extraction           │
                    │  (Hugging Face NER, optional BERN2)          │
                    └──────────────────────┬───────────────────────┘
                                           │
                    ┌──────────────────────┴───────────────────────┐
                    │                                              │
                    ▼                                              ▼
    ┌───────────────────────────────┐              ┌───────────────────────────────┐
    │     Dense Vector Store        │              │  Relational & Graph Storage   │
    │  (LanceDB + text embeddings)  │              │ (PostgreSQL + Neo4j / KùzuDB) │
    └───────────────┬───────────────┘              └───────────────┬───────────────┘
                    │                                              │
                    └──────────────────────┬───────────────────────┘
                                           │
                                           ▼
                    ┌──────────────────────────────────────────────┐
                    │           Graph-RAG Subgraph Engine          │
                    │  (2-Hop Pruning -> Fact Serialization)       │
                    └──────────────────────┬───────────────────────┘
                                           │
                                           ▼
                    ┌──────────────────────────────────────────────┐
                    │      FastAPI Server & Visual UI Dashboard    │
                    │  (Cytoscape.js Graph View & Dual Citations)  │
                    └──────────────────────────────────────────────┘
```

---

## 📊 Scale

Snapshot of the working database, August 2026:

| Component | Count | Description |
| :--- | :--- | :--- |
| **Papers** | ~13,300 | PMC full-text articles and PubMed records |
| **Text chunks** | ~237,700 | Embedded passages in LanceDB |
| **Entities** | ~432,000 | Normalized biomedical entities |
| **Candidate edges** | ~29.8 million | Co-occurrence edges, not curated facts |

---

## 🔬 How the Graph Is Built, and Its Limits

1. **Entities** are found in each text chunk by a biomedical NER model and normalized to canonical identifiers.
2. **Edges** join entities that appear in the same chunk. They are **literature co-occurrence, not relationships extracted by a language model**.
3. **Edge labels** (`EXPRESSES`, `INHIBITS`, `INTERACTS_WITH`, `TREATS`, `ASSOCIATED_WITH`, `CO_OCCURRING`) come from keywords in the chunk and the entity types. They do not account for negation, hedging or direction.
4. **Confidence** combines a fixed co-occurrence weight with the NER and normalization scores. Co-occurrence alone scores at most 0.60, below the 0.80 needed for automatic approval, so new literature edges are dropped (below 0.50) or wait for review.

Treat an edge as a pointer to papers worth reading, not as evidence of a mechanism. Entities ingested by earlier versions of the pipeline may also carry less precise type labels.

---

## 🛠️ Quickstart Guide

### Prerequisites
* **Python**: 3.12 or higher
* **[uv](https://docs.astral.sh/uv/)** for dependencies
* **Docker**, or your own PostgreSQL 14+ and Neo4j 5.x

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/harshameghadri/ebv-kg.git
cd ebv-kg

uv sync
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

docker compose up -d       # Local PostgreSQL and Neo4j
```

### 2. Environment Configuration
Create a `.env` file in the root directory. The database passwords below match the local `docker-compose.yml`; change both for anything beyond local use.
```env
DATABASE_URL="postgresql://postgres:postgrespassword@localhost:5432/ebv_rag"
NEO4J_URI="bolt://localhost:7687"
NEO4J_USER="neo4j"
NEO4J_PASSWORD="neo4jpassword"
LANCEDB_URI="data/lancedb/"
HF_TOKEN="your_huggingface_token_here"
NCBI_EMAIL="you@example.org"        # Contact address NCBI asks API users for

# Optional: create first accounts for the curation interface
SEED_REVIEWER_PASSWORD=""
SEED_ADMIN_PASSWORD=""
```

### 3. Run the Web Application & REST API
Start the FastAPI server:
```bash
uvicorn app.main:app --port 8000
```
Open your browser and navigate to:
* **Interactive UI Dashboard**: `http://localhost:8000/`
* **OpenAPI Documentation**: `http://localhost:8000/docs`

---

## 💻 Usage & CLI Tools

### Execute Graph-RAG Pipeline
Run an end-to-end multi-hop Graph-RAG query from the command line:
```bash
python run_pipeline.py --query "How does EBV LMP1 interact with TRAF proteins in B cell transformation?"
```

### Ingest Single-Cell Omics Datasets
Parse single-cell RNA-seq marker datasets into the knowledge graph:
```bash
python -m app.ingestion.anndata_cli \
  --input data/ebv_single_cell_markers.csv \
  --pg-dsn postgresql://postgres:postgrespassword@localhost:5432/ebv_rag
```

### Benchmark Graph Engines
Exercise the Neo4j, KùzuDB and Apache AGE interfaces. The command line uses mock engines, so its timings are not real database performance:
```bash
python -m app.materialization.benchmark_graph_engines --nodes 1000 --edges 5000
```

---

## 🌐 REST API Specification

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/v1/search` | `POST` | Executes hybrid semantic vector + multi-hop graph RAG search. |
| `/api/v1/hypothesis/niche-overlap` | `POST` | Identifies shared cellular states & marker genes across disease outcomes. |
| `/api/v1/graph/explore/{entity_id}` | `GET` | Retrieves the neighborhood of an entity for Cytoscape.js rendering. |
| `/api/v1/health` | `GET` | System health check for PostgreSQL, LanceDB, Neo4j, and KùzuDB. |
| `/api/v1/metrics` | `GET` | Real-time counts of ingested documents, chunks, entities, and edges. |

---

## 🧪 Running Unit Tests

```bash
uv run pytest
```
The curation endpoint tests need the PostgreSQL database from `docker-compose.yml` to be running.

---

## 📜 License

This project is licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**. Personal, educational, and academic research use is permitted; commercial use is restricted.

