"""Tests for scripts/refresh_delta_chunks.py."""

from __future__ import annotations

import csv
import datetime
from pathlib import Path

from scripts.refresh_delta_chunks import (
    extract_pmc_abstract_and_body_chunks,
    ingest_delta_tsv,
    parse_pubmed_date,
)

SAMPLE_JATS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<pmc-articleset>
  <article>
    <front>
      <journal-meta>
        <journal-title-group>
          <journal-title>Journal of Virology</journal-title>
        </journal-title-group>
      </journal-meta>
      <article-meta>
        <article-id pub-id-type="pmid">43099901</article-id>
        <article-id pub-id-type="pmc">13999901</article-id>
        <article-id pub-id-type="doi">10.1128/jvi.test.2026.1</article-id>
        <title-group>
          <article-title>MacroH2A and CTCF regulate EBV episome chromatin</article-title>
        </title-group>
        <pub-date pub-type="epub">
          <year>2026</year><month>10</month><day>14</day>
        </pub-date>
        <abstract>
          <sec>
            <title>Background</title>
            <p>Epigenetic bookmarking controls EBV latency stability.</p>
          </sec>
        </abstract>
      </article-meta>
    </front>
    <body>
      <sec>
        <title>Results</title>
        <p>MacroH2A restricts Cp and oriP accessibility across infected B cells.</p>
      </sec>
    </body>
  </article>
</pmc-articleset>
"""


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn
        self._rows: list[tuple] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args) -> None:
        return None

    def execute(self, sql: str, params=None) -> None:
        sql_low = " ".join(sql.lower().split())
        self.conn.executed_sql.append((sql_low, params))
        if "normalized_entities" in sql_low or "relationships" in sql_low:
            raise AssertionError(f"Unexpected entity/relationship SQL: {sql_low}")

        if sql_low.startswith("select pmid, doi from documents"):
            self._rows = [("99999999", "10.0000/existing")]
        elif sql_low.startswith("select id from documents"):
            self._rows = []
        elif sql_low.startswith("insert into documents"):
            doc_id = params[0]
            self.conn.docs.append(params)
            self._rows = [(doc_id,)]
        elif sql_low.startswith("insert into document_chunks"):
            self.conn.chunks.append(params)
            self._rows = []
        else:
            self._rows = []

    def fetchall(self) -> list[tuple]:
        return list(self._rows)

    def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self) -> None:
        self.executed_sql: list[tuple[str, tuple | None]] = []
        self.docs: list[tuple] = []
        self.chunks: list[tuple] = []
        self.commits = 0

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *args) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        return None


def test_parse_pubmed_date_variants():
    assert parse_pubmed_date("2026 Nov") == datetime.date(2026, 11, 1)
    assert parse_pubmed_date("2026 Oct 6") == datetime.date(2026, 10, 6)
    assert parse_pubmed_date("2026 Nov-Dec") == datetime.date(2026, 11, 1)
    assert parse_pubmed_date("2026-09-15") == datetime.date(2026, 9, 15)
    assert parse_pubmed_date("2026-08") == datetime.date(2026, 8, 1)
    assert parse_pubmed_date("2026") == datetime.date(2026, 1, 1)
    assert parse_pubmed_date("") is None
    assert parse_pubmed_date(None) is None


def test_extract_pmc_abstract_and_body_chunks():
    meta, chunks = extract_pmc_abstract_and_body_chunks(SAMPLE_JATS_XML)
    assert meta["pmid"] == "43099901"
    assert len(chunks) == 2
    assert chunks[0]["section"].startswith("Abstract")
    assert "Epigenetic bookmarking" in chunks[0]["text"]
    assert chunks[1]["section"] == "Results"
    assert "MacroH2A restricts Cp" in chunks[1]["text"]


def test_ingest_delta_tsv_writes_documents_and_chunks_only(tmp_path: Path, monkeypatch):
    tsv_path = tmp_path / "delta.tsv"
    fieldnames = [
        "pmid", "pmcid", "embargo_date", "doi", "pubdate",
        "journal", "relevance_score", "matched_keywords", "title",
    ]
    rows = [
        {
            "pmid": "99999999",
            "pmcid": "PMC10000001",
            "embargo_date": "",
            "doi": "10.0000/existing",
            "pubdate": "2026 Oct",
            "journal": "J Virol",
            "relevance_score": "1",
            "matched_keywords": "ebna",
            "title": "Existing paper should be skipped",
        },
        {
            "pmid": "43099901",
            "pmcid": "PMC13999901",
            "embargo_date": "",
            "doi": "10.1128/jvi.test.2026.1",
            "pubdate": "2026 Oct 14",
            "journal": "J Virol",
            "relevance_score": "3",
            "matched_keywords": "chromatin;episome;b cell",
            "title": "MacroH2A and CTCF regulate EBV episome chromatin",
        },
        {
            "pmid": "43099902",
            "pmcid": "PMC13999902",
            "embargo_date": "2027/04/01",
            "doi": "10.1073/pnas.test.2026.2",
            "pubdate": "2026 Oct 6",
            "journal": "PNAS",
            "relevance_score": "2",
            "matched_keywords": "b cell;ebna",
            "title": "Embargoed paper falls back to PubMed abstract",
        },
    ]
    with tsv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    fake_conn = _FakeConn()
    monkeypatch.setattr(
        "scripts.refresh_delta_chunks.psycopg.connect",
        lambda *args, **kwargs: fake_conn,
    )

    xml_dir = tmp_path / "staging" / "xml"
    xml_dir.mkdir(parents=True)
    fetched_pmc: list[str] = []
    fetched_abs: list[str] = []

    class _FakeScraper:
        def __init__(self) -> None:
            self.xml_dir = xml_dir

        def fetch_pmc_xml(self, pmcid: str) -> str | None:
            fetched_pmc.append(pmcid)
            return SAMPLE_JATS_XML if pmcid == "PMC13999901" else None

        def fetch_pubmed_abstract(self, pmid: str) -> str | None:
            fetched_abs.append(pmid)
            return "Abstract describing tonsil organoid GC B states." if pmid == "43099902" else None

    from app.ingestion.pmc_parser import PMCXMLParser

    stats = ingest_delta_tsv(
        tsv_path=tsv_path,
        pg_dsn="postgresql://fake/db",
        staging_dir=tmp_path / "staging",
        scraper=_FakeScraper(),  # type: ignore[arg-type]
        parser=PMCXMLParser(),
        sleep_sec=0.0,
    )

    assert stats["already_present"] == 1
    assert stats["ingested_pmc_fulltext"] == 1
    assert stats["ingested_pubmed_abstract"] == 1
    assert stats["failed"] == 0
    assert stats["total_chunks_inserted"] == 3
    assert fetched_pmc == ["PMC13999901"]
    assert fetched_abs == ["43099902"]
    assert len(fake_conn.docs) == 2
    assert all(doc[8] == "chunk_fts_only" for doc in fake_conn.docs)
    assert [c[5] for c in fake_conn.chunks] == ["Abstract > Background", "Results", "Abstract"]
    assert not any(
        "normalized_entities" in sql or "relationships" in sql
        for sql, _ in fake_conn.executed_sql
    )
