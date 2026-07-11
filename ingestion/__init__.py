"""Literature ingestion and Chroma retrieval utilities."""

from .pipeline import DEFAULT_DOMAIN_QUERIES, fetch_and_ingest
from .retriever import SearchResult, search, search_batch

__all__ = [
    "DEFAULT_DOMAIN_QUERIES",
    "SearchResult",
    "fetch_and_ingest",
    "search",
    "search_batch",
]

