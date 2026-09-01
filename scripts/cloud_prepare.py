"""Cloud Deployment Preparation Script for the EBV Knowledge System.

This script exports essential database tables, seeds reviewer curation tasks,
and packages LanceDB vector search files for deployment to cloud instances.
"""

import os
import sys
import json
import shutil
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CLOUD_BUNDLE_DIR = os.path.join(BASE_DIR, "cloud_bundle")


def prepare_cloud_bundle():
    """Prepare light deployment bundle for cloud deployment."""
    logger.info("Preparing Cloud Deployment Bundle in: %s", CLOUD_BUNDLE_DIR)
    os.makedirs(CLOUD_BUNDLE_DIR, exist_ok=True)

    # 1. Verify schema.sql exists
    schema_file = os.path.join(BASE_DIR, "app", "database", "schema.sql")
    if os.path.exists(schema_file):
        shutil.copy(schema_file, os.path.join(CLOUD_BUNDLE_DIR, "schema.sql"))
        logger.info("Copied database schema.sql to cloud bundle.")
    else:
        logger.warning("schema.sql not found at: %s", schema_file)

    # 2. Check LanceDB vector data
    lancedb_dir = os.path.join(DATA_DIR, "lancedb")
    if os.path.exists(lancedb_dir):
        bundle_lance = os.path.join(CLOUD_BUNDLE_DIR, "lancedb")
        if os.path.exists(bundle_lance):
            shutil.rmtree(bundle_lance)
        shutil.copytree(lancedb_dir, bundle_lance)
        logger.info("Packaged LanceDB vector database to cloud bundle.")
    else:
        logger.warning("LanceDB directory not found at: %s", lancedb_dir)

    # 3. Create Cloud Deployment Configuration
    config = {
        "app_name": "EBV Knowledge System (SPOKE-GraphRAG v2.0)",
        "cloud_provider": "Oracle Cloud Always Free (Ampere A1 ARM)",
        "memory_allocation": "24 GB RAM",
        "cpu_cores": 4,
        "database": "PostgreSQL 16 + Neo4j 5 Community + LanceDB",
        "llm_provider": "Groq API / HuggingFace Inference API (Free Tier)",
        "version": "2.0.0"
    }

    with open(os.path.join(CLOUD_BUNDLE_DIR, "cloud_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    logger.info("Cloud bundle preparation complete!")


if __name__ == "__main__":
    prepare_cloud_bundle()
