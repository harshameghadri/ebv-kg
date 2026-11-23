#!/usr/bin/env python3
"""Read-only PubMed delta audit against live ebv_rag.documents since a cutoff date."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

PRIORITY_KEYWORDS = [
    "single-cell",
    "single cell",
    "scrna",
    "multiome",
    "scatac",
    "atac",
    "chromatin",
    "episome",
    "latency",
    "latent",
    "sle",
    "lupus",
    "multiple sclerosis",
    "plasmablast",
    "plasma cell",
    "spatial",
    "dlbcl",
    "visium",
    "b cell",
    "b-cell",
    "ebna",
    "lmp1",
    "lmp2",
    "cd70",
    "cd274",
]


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    full_url = f"{url}?{qs}"
    req = urllib.request.Request(full_url, headers={"User-Agent": "ebv_KG_delta_audit/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (2**attempt))
    return {}


def esearch_all(term: str, email: str | None, api_key: str | None, retmax: int = 1000) -> tuple[int, list[str]]:
    res = _get_json(
        ESEARCH_URL,
        {
            "db": "pubmed",
            "term": term,
            "retmode": "json",
            "retmax": retmax,
            "sort": "pub+date",
            "email": email,
            "api_key": api_key,
        },
    ).get("esearchresult", {})
    count = int(res.get("count", 0))
    idlist = [str(x).strip() for x in res.get("idlist", [])]
    return count, idlist


def fetch_esummary(pmids: list[str], email: str | None, api_key: str | None) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for i in range(0, len(pmids), 100):
        batch = pmids[i : i + 100]
        if i > 0:
            time.sleep(0.35)
        data = _get_json(
            ESUMMARY_URL,
            {
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "json",
                "email": email,
                "api_key": api_key,
            },
        ).get("result", {})
        for pmid in batch:
            item = data.get(pmid)
            if not isinstance(item, dict):
                continue
            doi = ""
            pmcid = ""
            embargo_date = ""
            for aid in item.get("articleids", []):
                if not isinstance(aid, dict):
                    continue
                idtype = str(aid.get("idtype", "")).lower()
                val = str(aid.get("value", "")).strip()
                if idtype == "doi":
                    doi = val
                elif idtype in ("pmc", "pmcid"):
                    m_pmc = re.search(r"PMC\d+", val)
                    if m_pmc:
                        pmcid = m_pmc.group(0)
                    m_emb = re.search(r"embargo-date:\s*([^;]+)", val)
                    if m_emb:
                        embargo_date = m_emb.group(1).strip()
            title = str(item.get("title", "")).strip()
            journal = str(item.get("fulljournalname") or item.get("source") or "").strip()
            pubdate = str(item.get("pubdate", "")).strip()
            records.append(
                {
                    "pmid": pmid,
                    "pmcid": pmcid,
                    "embargo_date": embargo_date,
                    "doi": doi,
                    "pubdate": pubdate,
                    "journal": journal,
                    "title": title,
                }
            )
    return records


def score_relevance(title: str) -> tuple[int, list[str]]:
    low = title.lower()
    hits = [kw for kw in PRIORITY_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", low)]
    return len(hits), hits


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description="Read-only PubMed delta audit vs ebv_rag.")
    parser.add_argument(
        "--pg-dsn",
        default=os.getenv("DATABASE_URL")
        or os.getenv("POSTGRES_DSN")
        or "postgresql://postgres:postgrespassword@127.0.0.1:5432/ebv_rag",
    )
    parser.add_argument("--since", default="2026/08/11", help="PubMed PDAT start (YYYY/MM/DD)")
    parser.add_argument(
        "--out-tsv",
        default="/storage/harsha_projects/ebv_singlecell/10_Literature/ebv_kg_delta_since_2026_08_11.tsv",
    )
    args = parser.parse_args()

    email = os.getenv("NCBI_EMAIL") or os.getenv("email_id") or "harshameghadri@gmail.com"
    api_key = os.getenv("NCBI_KEY") or os.getenv("NCBI_API_KEY")

    with psycopg.connect(args.pg_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pmid, doi FROM documents WHERE pmid IS NOT NULL OR doi IS NOT NULL")
            existing_pmids: set[str] = set()
            existing_dois: set[str] = set()
            for pmid_val, doi_val in cur.fetchall():
                if pmid_val:
                    existing_pmids.add(str(pmid_val).strip())
                if doi_val:
                    existing_dois.add(str(doi_val).strip().lower())

    broad_q = (
        '("Epstein-Barr Virus"[Title/Abstract] OR "EBV"[Title/Abstract] OR "Human herpesvirus 4"[Title/Abstract]) '
        f'AND ("{args.since}"[PDAT] : "2026/12/31"[PDAT])'
    )
    prio_q = (
        '("Epstein-Barr"[Title/Abstract] OR "EBV"[Title/Abstract]) '
        'AND ("B cell"[Title/Abstract] OR "B-cell"[Title/Abstract] OR "single-cell"[Title/Abstract] '
        'OR "multiome"[Title/Abstract] OR "ATAC"[Title/Abstract] OR "chromatin"[Title/Abstract] '
        'OR "episome"[Title/Abstract] OR "lymphoma"[Title/Abstract] OR "lupus"[Title/Abstract] '
        'OR "multiple sclerosis"[Title/Abstract]) '
        f'AND ("{args.since}"[PDAT] : "2026/12/31"[PDAT])'
    )

    broad_count, _ = esearch_all(broad_q, email=email, api_key=api_key, retmax=5)
    time.sleep(0.35)
    prio_count, prio_pmids = esearch_all(prio_q, email=email, api_key=api_key, retmax=1000)
    time.sleep(0.35)

    missing_by_pmid = [p for p in prio_pmids if p not in existing_pmids]
    summaries = fetch_esummary(missing_by_pmid, email=email, api_key=api_key)

    truly_new: list[dict[str, Any]] = []
    already_by_doi = 0
    for rec in summaries:
        doi_low = rec["doi"].lower()
        if doi_low and doi_low in existing_dois:
            already_by_doi += 1
            continue
        score, matched_kws = score_relevance(rec["title"])
        rec["relevance_score"] = score
        rec["matched_keywords"] = ";".join(matched_kws)
        truly_new.append(rec)

    truly_new.sort(key=lambda r: (-r["relevance_score"], -int(r["pmid"]) if r["pmid"].isdigit() else 0))

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["pmid", "pmcid", "embargo_date", "doi", "pubdate", "journal", "relevance_score", "matched_keywords", "title"]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(truly_new)

    n_in_db = (len(prio_pmids) - len(missing_by_pmid)) + already_by_doi
    n_pmcid = sum(1 for r in truly_new if r["pmcid"])
    print(f"Existing ebv_rag registry: {len(existing_pmids)} PMIDs, {len(existing_dois)} DOIs")
    print(f"Broad EBV PubMed hits since {args.since}: {broad_count}")
    print(f"High-priority B-cell/sc/multiome/chromatin/autoimmune/lymphoma hits: {prio_count} (fetched {len(prio_pmids)})")
    print(f"Already in ebv_rag (by PMID/DOI): {n_in_db}")
    print(f"Truly new/missing high-priority papers: {len(truly_new)} (with PMCID full-text XML: {n_pmcid})")
    print(f"Saved delta TSV -> {out_path}")
    print("\nTop 15 relevant new papers:")
    for idx, r in enumerate(truly_new[:15], 1):
        print(
            f"{idx:2d}. [score={r['relevance_score']}] PMID:{r['pmid']} | PMCID:{r['pmcid'] or '-'} | "
            f"{r['pubdate']} | {r['journal']} | {r['title']}"
        )


if __name__ == "__main__":
    main()
