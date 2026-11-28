#!/usr/bin/env python3
"""Clean document + chunk-only FTS refresh into live PostgreSQL ebv_rag.

Ingests new PubMed/PMC papers from a delta TSV directly into `documents` and
`document_chunks` (preserving `section`, setting `extraction_tier =
'chunk_fts_only'`, and populating the GIN `simple` FTS index) while strictly
skipping NER, normalized entities, relationships, Neo4j, and LanceDB.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ingestion.pmc_parser import (  # noqa: E402
    PMCXMLParser,
    _find_all_local,
    _find_child_local,
    _find_descendant_local,
    _get_text,
    _local_name,
    _parse_xml_bytes,
)
from app.ingestion.pubmed_scraper import PubMedScraper  # noqa: E402

logger = logging.getLogger("refresh_delta_chunks")

DEFAULT_TSV = Path(
    "/storage/harsha_projects/ebv_singlecell/10_Literature/ebv_kg_delta_since_2026_08_11.tsv"
)
DEFAULT_STAGING = REPO_ROOT / "data" / "staging_delta_2026_11"
DEFAULT_DSN = "postgresql://postgres:postgrespassword@127.0.0.1:5432/ebv_rag"

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
    "winter": 1, "spring": 4, "summer": 7, "fall": 10, "autumn": 10,
}


def _clean_opt(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def parse_pubmed_date(date_val: str | datetime.date | None) -> datetime.date | None:
    """Parse PubMed esummary or JATS publication dates into datetime.date."""
    if not date_val:
        return None
    if isinstance(date_val, datetime.date):
        return date_val
    s = str(date_val).strip()
    if not s:
        return None

    # ISO formats: YYYY-MM-DD or YYYY-MM
    m_iso = re.match(r"^(\d{4})-(\d{1,2})(?:-(\d{1,2}))?$", s)
    if m_iso:
        y = int(m_iso.group(1))
        mo = min(12, max(1, int(m_iso.group(2))))
        d = min(28, max(1, int(m_iso.group(3)))) if m_iso.group(3) else 1
        try:
            return datetime.date(y, mo, int(m_iso.group(3)) if m_iso.group(3) else 1)
        except ValueError:
            return datetime.date(y, mo, d)

    # PubMed esummary formats: "2026 Nov", "2026 Oct 6", "2026 Nov-Dec", "2026"
    m_pm = re.match(r"^(\d{4})(?:\s+([A-Za-z]+)(?:-[A-Za-z]+)?(?:\s+(\d{1,2})(?:-\d{1,2})?)?)?", s)
    if m_pm:
        y = int(m_pm.group(1))
        mo_tok = (m_pm.group(2) or "").lower()
        mo = MONTH_MAP.get(mo_tok, 1)
        day_tok = m_pm.group(3)
        d = int(day_tok) if day_tok else 1
        try:
            return datetime.date(y, mo, d)
        except ValueError:
            return datetime.date(y, mo, 1)

    return None


def extract_pmc_abstract_and_body_chunks(
    xml_text: str,
    parser: PMCXMLParser | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Parse PMC JATS XML into metadata plus ordered Abstract + Body chunks."""
    parser = parser or PMCXMLParser()
    parsed = parser.parse(xml_text)
    metadata = parsed.get("metadata", {})
    body_chunks = parsed.get("text_chunks", [])

    root = _parse_xml_bytes(xml_text.encode("utf-8"))
    if _local_name(root.tag) != "article":
        article_elem = _find_descendant_local(root, "article")
        if article_elem is not None:
            root = article_elem

    front_cand = _find_descendant_local(root, "front")
    front = front_cand if front_cand is not None else root
    article_meta_cand = _find_descendant_local(front, "article-meta")
    article_meta = article_meta_cand if article_meta_cand is not None else front

    abstract_chunks: list[dict[str, str]] = []
    for abs_elem in _find_all_local(article_meta, "abstract"):
        abs_type = str(abs_elem.attrib.get("abstract-type", "")).lower()
        if abs_type in ("toc", "web-summary", "teaser"):
            continue

        sec_elems = [ch for ch in abs_elem if _local_name(ch.tag) == "sec"]
        if sec_elems:
            for sec in sec_elems:
                title_el = _find_child_local(sec, "title")
                sec_title = _get_text(title_el).rstrip(":") if title_el is not None else ""
                p_elems = _find_all_local(sec, "p")
                if p_elems:
                    for p in p_elems:
                        txt = _get_text(p)
                        if txt:
                            sec_lbl = f"Abstract > {sec_title}" if sec_title else "Abstract"
                            abstract_chunks.append({"section": sec_lbl[:64], "text": txt})
                else:
                    txt = _get_text(sec)
                    if txt:
                        sec_lbl = f"Abstract > {sec_title}" if sec_title else "Abstract"
                        abstract_chunks.append({"section": sec_lbl[:64], "text": txt})
        else:
            p_elems = _find_all_local(abs_elem, "p")
            if p_elems:
                for p in p_elems:
                    txt = _get_text(p)
                    if txt:
                        abstract_chunks.append({"section": "Abstract", "text": txt})
            else:
                txt = _get_text(abs_elem)
                if txt:
                    abstract_chunks.append({"section": "Abstract", "text": txt})

    combined: list[dict[str, str]] = []
    for ch in abstract_chunks + body_chunks:
        text = str(ch.get("text") or ch.get("content") or "").strip()
        if not text:
            continue
        raw_sec = ch.get("section")
        sec = str(raw_sec).strip()[:64] if raw_sec else "Body"
        combined.append({"section": sec, "text": text})

    return metadata, combined


def compute_document_uuid(doi: str | None, pmid: str | None) -> uuid.UUID:
    """Match EntityMapper deterministic UUID convention."""
    clean_doi = _clean_opt(doi)
    clean_pmid = _clean_opt(pmid)
    if clean_doi:
        return uuid.uuid5(uuid.NAMESPACE_DNS, f"doi:{clean_doi}")
    if clean_pmid:
        return uuid.uuid5(uuid.NAMESPACE_DNS, f"pmid:{clean_pmid}")
    return uuid.uuid4()


def upsert_document_and_chunks_only(
    conn: Any,
    doc_metadata: dict[str, Any],
    chunks: list[dict[str, str]],
) -> tuple[uuid.UUID, int]:
    """Upsert strictly into `documents` and `document_chunks` inside one transaction."""
    doc_id = compute_document_uuid(doc_metadata.get("doi"), doc_metadata.get("pmid"))
    doi = _clean_opt(doc_metadata.get("doi"))
    pmid = _clean_opt(doc_metadata.get("pmid"))
    title = _clean_opt(doc_metadata.get("title"))
    journal = _clean_opt(doc_metadata.get("journal"))
    pub_date = parse_pubmed_date(doc_metadata.get("published_date"))
    parsed_json = doc_metadata.get("parsed_json")
    parsed_json_str = json.dumps(parsed_json) if parsed_json is not None else None
    quality_score = doc_metadata.get("quality_score")
    extraction_tier = str(doc_metadata.get("extraction_tier") or "chunk_fts_only")[:16]

    inserted_chunks = 0
    try:
        with conn.cursor() as cur:
            existing_id = None
            if doi:
                cur.execute("SELECT id FROM documents WHERE LOWER(doi) = LOWER(%s)", (doi,))
                r = cur.fetchone()
                if r:
                    existing_id = r[0]
            if existing_id is None and pmid:
                cur.execute("SELECT id FROM documents WHERE pmid = %s", (pmid,))
                r = cur.fetchone()
                if r:
                    existing_id = r[0]
            if existing_id is not None:
                doc_id = existing_id

            try:
                cur.execute(
                    """
                    INSERT INTO documents (
                        id, doi, pmid, title, journal, published_date,
                        parsed_json, quality_score, extraction_tier
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE
                    SET doi = COALESCE(EXCLUDED.doi, documents.doi),
                        pmid = COALESCE(EXCLUDED.pmid, documents.pmid),
                        title = COALESCE(EXCLUDED.title, documents.title),
                        journal = COALESCE(EXCLUDED.journal, documents.journal),
                        published_date = COALESCE(EXCLUDED.published_date, documents.published_date),
                        parsed_json = COALESCE(EXCLUDED.parsed_json, documents.parsed_json),
                        quality_score = COALESCE(EXCLUDED.quality_score, documents.quality_score),
                        extraction_tier = COALESCE(documents.extraction_tier, EXCLUDED.extraction_tier)
                    RETURNING id;
                    """,
                    (
                        doc_id,
                        doi,
                        pmid,
                        title,
                        journal,
                        pub_date,
                        parsed_json_str,
                        quality_score,
                        extraction_tier,
                    ),
                )
                row = cur.fetchone()
                if row:
                    doc_id = row[0]
            except psycopg.errors.UniqueViolation:
                conn.rollback()
                with conn.cursor() as retry_cur:
                    resolved_id = None
                    if doi:
                        retry_cur.execute("SELECT id FROM documents WHERE LOWER(doi) = LOWER(%s)", (doi,))
                        r = retry_cur.fetchone()
                        if r:
                            resolved_id = r[0]
                    if resolved_id is None and pmid:
                        retry_cur.execute("SELECT id FROM documents WHERE pmid = %s", (pmid,))
                        r = retry_cur.fetchone()
                        if r:
                            resolved_id = r[0]
                    if resolved_id is not None:
                        doc_id = resolved_id

            with conn.cursor() as chunk_cur:
                for idx, chunk in enumerate(chunks):
                    content = str(chunk.get("text") or chunk.get("content") or "").strip()
                    if not content:
                        continue
                    section_raw = chunk.get("section")
                    section = str(section_raw).strip()[:64] if section_raw else None
                    token_count = len(content.split())
                    chunk_id = uuid.uuid5(doc_id, f"chunk:{idx}")
                    chunk_cur.execute(
                        """
                        INSERT INTO document_chunks (id, document_id, chunk_index, content, token_count, section)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (document_id, chunk_index) DO UPDATE
                        SET content = EXCLUDED.content,
                            token_count = EXCLUDED.token_count,
                            section = COALESCE(EXCLUDED.section, document_chunks.section);
                        """,
                        (chunk_id, doc_id, idx, content, token_count, section),
                    )
                    inserted_chunks += 1

        conn.commit()
    except Exception:
        conn.rollback()
        raise

    return doc_id, inserted_chunks


def ingest_delta_tsv(
    tsv_path: Path,
    pg_dsn: str,
    staging_dir: Path,
    scraper: PubMedScraper,
    parser: PMCXMLParser,
    sleep_sec: float = 0.2,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest missing papers from TSV into PostgreSQL documents + document_chunks."""
    t_start = time.monotonic()
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if limit is not None:
        rows = rows[: max(0, int(limit))]

    stats: dict[str, Any] = {
        "total_rows": len(rows),
        "already_present": 0,
        "would_fetch_pmc": 0,
        "would_fetch_abstract": 0,
        "ingested_pmc_fulltext": 0,
        "ingested_pubmed_abstract": 0,
        "ingested_title_only": 0,
        "failed": 0,
        "total_chunks_inserted": 0,
        "failed_pmids": [],
    }

    with psycopg.connect(pg_dsn, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pmid, doi FROM documents WHERE pmid IS NOT NULL OR doi IS NOT NULL")
            existing_pmids: set[str] = set()
            existing_dois: set[str] = set()
            for pmid_val, doi_val in cur.fetchall():
                if pmid_val:
                    existing_pmids.add(str(pmid_val).strip())
                if doi_val:
                    existing_dois.add(str(doi_val).strip().lower())

        for i, row in enumerate(rows, start=1):
            pmid = _clean_opt(row.get("pmid"))
            pmcid = _clean_opt(row.get("pmcid"))
            embargo_date = _clean_opt(row.get("embargo_date"))
            doi = _clean_opt(row.get("doi"))
            pubdate = _clean_opt(row.get("pubdate"))
            journal = _clean_opt(row.get("journal"))
            title = _clean_opt(row.get("title"))
            matched_keywords = _clean_opt(row.get("matched_keywords")) or ""
            rel_score_raw = _clean_opt(row.get("relevance_score"))
            rel_score = float(rel_score_raw) if rel_score_raw is not None else 0.0

            if (pmid and pmid in existing_pmids) or (doi and doi.lower() in existing_dois):
                stats["already_present"] += 1
                continue

            can_try_pmc = bool(pmcid and not embargo_date)
            if dry_run:
                if can_try_pmc:
                    stats["would_fetch_pmc"] += 1
                else:
                    stats["would_fetch_abstract"] += 1
                continue

            source_mode = "title_only"
            chunks: list[dict[str, str]] = []
            xml_meta: dict[str, Any] = {}

            try:
                if can_try_pmc and pmcid:
                    xml_path = scraper.xml_dir / f"{pmid or pmcid}.xml"
                    xml_text: str | None = None
                    if xml_path.exists() and xml_path.stat().st_size > 100:
                        xml_text = xml_path.read_text(encoding="utf-8", errors="replace")
                    else:
                        xml_text = scraper.fetch_pmc_xml(pmcid)
                        if sleep_sec > 0:
                            time.sleep(sleep_sec)
                        if xml_text:
                            xml_path.write_text(xml_text, encoding="utf-8")
                    if xml_text:
                        try:
                            xml_meta, pmc_chunks = extract_pmc_abstract_and_body_chunks(xml_text, parser)
                            if pmc_chunks:
                                chunks = pmc_chunks
                                source_mode = "pmc_fulltext"
                        except Exception as exc:
                            logger.warning("PMC XML parse failed for %s (%s): %s", pmid, pmcid, exc)

                if not chunks and pmid:
                    abstract = scraper.fetch_pubmed_abstract(pmid)
                    if sleep_sec > 0:
                        time.sleep(sleep_sec)
                    if abstract:
                        text_val = f"{title}\n\n{abstract}" if title else abstract
                        chunks = [{"section": "Abstract", "text": text_val}]
                        source_mode = "pubmed_abstract"
                    elif title:
                        chunks = [{"section": "Title", "text": title}]
                        source_mode = "title_only"

                if not chunks and title:
                    chunks = [{"section": "Title", "text": title}]
                    source_mode = "title_only"

                if not chunks:
                    stats["failed"] += 1
                    stats["failed_pmids"].append(pmid or doi or f"row_{i}")
                    continue

                final_doi = _clean_opt(xml_meta.get("doi")) or doi
                final_pmid = _clean_opt(xml_meta.get("pmid")) or pmid
                final_title = _clean_opt(xml_meta.get("title")) or title
                final_journal = _clean_opt(xml_meta.get("journal")) or journal
                final_pubdate = parse_pubmed_date(xml_meta.get("publication_date")) or parse_pubmed_date(pubdate)

                doc_metadata = {
                    "doi": final_doi,
                    "pmid": final_pmid,
                    "title": final_title,
                    "journal": final_journal,
                    "published_date": final_pubdate,
                    "quality_score": rel_score,
                    "extraction_tier": "chunk_fts_only",
                    "parsed_json": {
                        "source_mode": source_mode,
                        "pmcid": pmcid,
                        "embargo_date": embargo_date,
                        "matched_keywords": matched_keywords,
                        "tsv_pubdate": pubdate,
                    },
                }

                _, n_chunks = upsert_document_and_chunks_only(conn, doc_metadata, chunks)
                stats["total_chunks_inserted"] += n_chunks
                if source_mode == "pmc_fulltext":
                    stats["ingested_pmc_fulltext"] += 1
                elif source_mode == "pubmed_abstract":
                    stats["ingested_pubmed_abstract"] += 1
                else:
                    stats["ingested_title_only"] += 1

                if final_pmid:
                    existing_pmids.add(final_pmid)
                if final_doi:
                    existing_dois.add(final_doi.lower())

                if i % 25 == 0:
                    logger.info(
                        "Progress %d/%d | pmc=%d abs=%d title=%d skip=%d chunks=%d",
                        i,
                        len(rows),
                        stats["ingested_pmc_fulltext"],
                        stats["ingested_pubmed_abstract"],
                        stats["ingested_title_only"],
                        stats["already_present"],
                        stats["total_chunks_inserted"],
                    )
            except Exception as exc:
                logger.exception("Failed row %d (PMID=%s): %s", i, pmid, exc)
                stats["failed"] += 1
                stats["failed_pmids"].append(pmid or doi or f"row_{i}")

        newly_ingested = (
            stats["ingested_pmc_fulltext"]
            + stats["ingested_pubmed_abstract"]
            + stats["ingested_title_only"]
        )
        if not dry_run and newly_ingested > 0:
            with conn.cursor() as cur:
                cur.execute("ANALYZE documents;")
                cur.execute("ANALYZE document_chunks;")
            conn.commit()

    stats["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    load_dotenv(REPO_ROOT / ".env")

    argp = argparse.ArgumentParser(description="Chunk-only FTS refresh of delta papers into ebv_rag.")
    argp.add_argument("--input-tsv", type=Path, default=DEFAULT_TSV)
    argp.add_argument(
        "--pg-dsn",
        default=os.getenv("DATABASE_URL") or os.getenv("POSTGRES_DSN") or DEFAULT_DSN,
    )
    argp.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING)
    argp.add_argument("--sleep", type=float, default=None)
    argp.add_argument("--limit", type=int, default=None)
    argp.add_argument("--dry-run", action="store_true")
    args = argp.parse_args()

    api_key = os.getenv("NCBI_KEY") or os.getenv("NCBI_API_KEY")
    email = os.getenv("email_id") or os.getenv("NCBI_EMAIL") or "harshameghadri@gmail.com"
    sleep_sec = args.sleep if args.sleep is not None else (0.18 if api_key else 0.4)

    scraper = PubMedScraper(staging_dir=args.staging_dir, email=email, api_key=api_key)
    parser = PMCXMLParser()
    stats = ingest_delta_tsv(
        tsv_path=args.input_tsv,
        pg_dsn=args.pg_dsn,
        staging_dir=args.staging_dir,
        scraper=scraper,
        parser=parser,
        sleep_sec=sleep_sec,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
