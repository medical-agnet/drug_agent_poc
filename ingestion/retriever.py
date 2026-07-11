"""Chroma-backed literature retrieval for descriptor decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from .chroma_store import CHROMA_PATH, get_collection


@dataclass
class SearchResult:
    id: str
    pmid: str
    title: str
    snippet: str
    distance: float
    relevance_score: float
    journal: str
    pub_year: str
    source_query: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def build_query(
    descriptor: str,
    endpoint: str,
    drug_class: str = "small_molecule",
    intent: str = "descriptor endpoint relevance",
) -> str:
    """Build a chemistry-aware query instead of relying on a bare keyword pair."""
    return (
        f"{intent}. Molecular descriptor '{descriptor}' for {drug_class} "
        f"{endpoint} prediction, ADMET QSAR toxicity mechanism, chemical property, "
        "structure activity relationship, feature engineering."
    )


def search(
    descriptor: str,
    endpoint: str,
    drug_class: str = "small_molecule",
    n_results: int = 10,
    max_distance: float = 1.5,
    chroma_path: Optional[Path] = None,
) -> List[SearchResult]:
    """Search Chroma for literature relevant to a descriptor/endpoint pair."""
    path = chroma_path or CHROMA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"ChromaDB path does not exist: {path}. "
            "Run drug_agent.ingestion.pipeline first."
        )

    collection = get_collection(path)
    total = collection.count()
    if total == 0:
        return []

    query_text = build_query(descriptor, endpoint, drug_class)
    results = collection.query(
        query_texts=[query_text],
        n_results=min(n_results, total),
        include=["documents", "metadatas", "distances"],
    )

    hits: List[SearchResult] = []
    for i, doc_id in enumerate(results["ids"][0]):
        distance = float(results["distances"][0][i])
        if distance > max_distance:
            continue

        metadata = results["metadatas"][0][i] or {}
        document = results["documents"][0][i] or ""
        hits.append(
            SearchResult(
                id=doc_id,
                pmid=str(metadata.get("pmid") or ""),
                title=str(metadata.get("title") or ""),
                snippet=document[:700],
                distance=distance,
                relevance_score=max(0.0, 1.0 - distance / 2.0),
                journal=str(metadata.get("journal") or ""),
                pub_year=str(metadata.get("pubYear") or ""),
                source_query=str(metadata.get("source_query") or ""),
            )
        )
    return hits


def search_batch(
    descriptor_endpoint_pairs: Iterable[tuple[str, str]],
    drug_class: str = "small_molecule",
    n_results: int = 5,
) -> dict[tuple[str, str], List[SearchResult]]:
    """Search several descriptor/endpoint pairs."""
    return {
        (descriptor, endpoint): search(
            descriptor=descriptor,
            endpoint=endpoint,
            drug_class=drug_class,
            n_results=n_results,
        )
        for descriptor, endpoint in descriptor_endpoint_pairs
    }

