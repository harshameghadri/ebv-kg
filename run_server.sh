#!/bin/bash
# Start the API server. Every setting below can be overridden from the environment.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
export DATABASE_URL="${DATABASE_URL:-postgresql://postgres:postgrespassword@localhost:5432/ebv_rag}"
export NEO4J_URI="${NEO4J_URI:-bolt://localhost:7687}"
export NEO4J_USER="${NEO4J_USER:-neo4j}"
export NEO4J_PASSWORD="${NEO4J_PASSWORD:-neo4jpassword}"
export LANCEDB_URI="${LANCEDB_URI:-$PWD/data/lancedb/}"
export EMBEDDINGS_MODEL="${EMBEDDINGS_MODEL:-BAAI/bge-m3}"
export USE_LOCAL_LLM="${USE_LOCAL_LLM:-true}"
exec "${PYTHON_BIN:-python3}" -m uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8080}"
