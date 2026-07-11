"""Europe PMC ingestion pipeline for the local Chroma vector database."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Iterable, Iterator, Optional

import requests

from .chroma_store import CHROMA_PATH, get_collection

EUROPE_PMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
REQUEST_DELAY_SEC = 0.34
PAGE_SIZE = 100
MAX_RECORDS_PER_QUERY = 5000
RAW_CORPUS_PATH = Path(__file__).resolve().parents[1] / "raw_corpus.jsonl"

DEFAULT_DOMAIN_QUERIES = [
    "QSAR molecular descriptor toxicity",
    "ADMET prediction drug discovery",
    "hepatotoxicity drug induced liver injury molecular descriptor",
    "hERG cardiotoxicity structure activity",
    "drug likeness lipophilicity permeability",
    "molecular descriptor machine learning drug design",
    "toxicophore structural alert",
    "physicochemical property drug metabolism",
]


def make_document_id(pmid: Optional[str], doi: Optional[str], title: Optional[str]) -> str:
    if pmid:
        return f"pmid:{pmid}"
    if doi:
        return f"doi:{doi}"
    digest = hashlib.md5((title or "").encode("utf-8")).hexdigest()[:12]
    return f"title:{digest}"


def europepmc_iter(query: str, max_records: int = MAX_RECORDS_PER_QUERY) -> Iterator[dict]:
    """Yield Europe PMC records using cursorMark pagination."""
    cursor = "*"
    fetched = 0
    while fetched < max_records:
        params = {
            "query": query,
            "format": "json",
            "pageSize": min(PAGE_SIZE, max_records - fetched),
            "resultType": "core",
            "cursorMark": cursor,
        }
        response = requests.get(f"{EUROPE_PMC_BASE}/search", params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        records = data.get("resultList", {}).get("result", [])
        if not records:
            break

        yield from records
        fetched += len(records)

        next_cursor = data.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(REQUEST_DELAY_SEC)


def _flush(collection, ids: list[str], docs: list[str], metas: list[dict]) -> int:
    if not ids:
        return 0
    collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(ids)


def fetch_and_ingest(
    queries: Optional[Iterable[str]] = None,
    max_per_query: int = MAX_RECORDS_PER_QUERY,
    batch_size: int = 128,
    chroma_path: Path = CHROMA_PATH,
    raw_out_path: Path = RAW_CORPUS_PATH,
    write_raw: bool = True,
) -> int:
    """Collect literature from Europe PMC and upsert title/abstract chunks into Chroma."""
    query_list = list(queries or DEFAULT_DOMAIN_QUERIES)
    collection = get_collection(chroma_path)
    existing_ids = set(collection.get(include=[])["ids"])
    total_new = 0

    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_file = raw_out_path.open("a", encoding="utf-8") if write_raw else None
    try:
        for query in query_list:
            ids: list[str] = []
            docs: list[str] = []
            metas: list[dict] = []

            for record in europepmc_iter(query, max_records=max_per_query):
                title = record.get("title") or ""
                abstract = record.get("abstractText") or ""
                text = f"{title}. {abstract}".strip(". ")
                if not text:
                    continue

                uid = make_document_id(record.get("pmid"), record.get("doi"), title)
                if uid in existing_ids:
                    continue
                existing_ids.add(uid)

                ids.append(uid)
                docs.append(text[:2500])
                metas.append(
                    {
                        "pmid": record.get("pmid") or "",
                        "doi": record.get("doi") or "",
                        "title": title[:240],
                        "journal": record.get("journalTitle") or "",
                        "pubYear": record.get("pubYear") or "",
                        "source_query": query,
                    }
                )
                if raw_file is not None:
                    raw_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                if len(ids) >= batch_size:
                    total_new += _flush(collection, ids, docs, metas)
                    ids, docs, metas = [], [], []

            total_new += _flush(collection, ids, docs, metas)
    finally:
        if raw_file is not None:
            raw_file.close()

    return total_new


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Europe PMC -> Chroma ingestion")
    parser.add_argument("--queries", nargs="*", help="Domain literature queries")
    parser.add_argument("--max_per_query", type=int, default=MAX_RECORDS_PER_QUERY)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--no_raw", action="store_true", help="Do not append raw JSONL")
    args = parser.parse_args()

    inserted = fetch_and_ingest(
        queries=args.queries,
        max_per_query=args.max_per_query,
        batch_size=args.batch_size,
        write_raw=not args.no_raw,
    )
    print(f"Inserted {inserted} new literature records into Chroma.")

