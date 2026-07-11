"""Shared ChromaDB collection wiring for literature RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = PACKAGE_ROOT / "chroma_db"
COLLECTION_NAME = "drug_literature"
EMBED_MODEL = "all-MiniLM-L6-v2"


def get_collection(chroma_path: Optional[Path] = None):
    """Return the persistent Chroma collection used by ingestion and workflow."""
    path = chroma_path or CHROMA_PATH
    client = chromadb.PersistentClient(path=str(path))
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )


def chroma_exists(chroma_path: Optional[Path] = None) -> bool:
    """Return whether the local Chroma store has been created."""
    path = chroma_path or CHROMA_PATH
    return path.exists()

