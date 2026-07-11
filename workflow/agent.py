"""Thin CLI wrapper around the LangGraph descriptor workflow."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

try:
    from drug_agent.ingestion.chroma_store import CHROMA_PATH, chroma_exists
    from drug_agent.ingestion.pipeline import fetch_and_ingest
except ModuleNotFoundError:
    from ingestion.chroma_store import CHROMA_PATH, chroma_exists
    from ingestion.pipeline import fetch_and_ingest

from .agent_defaults import DEFAULT_DESCRIPTORS
from .env import load_local_env
from .graph import run_graph
from .state import DescriptorWorkflowState


@dataclass
class DescriptorAgentConfig:
    drug_class: str = "small_molecule"
    endpoint: str = "hepatotoxicity"
    model: str = "gpt-4o-mini"
    max_rounds: int = 3
    top_k: int = 8
    max_distance: float = 1.5
    ttl_days: int = 90
    state_path: Optional[Path] = None
    load_existing: bool = True
    ingest_if_missing: bool = False
    ingest_max_per_query: int = 100
    ingest_batch_size: int = 64


def _ensure_vdb_ready(
    ingest_if_missing: bool = False,
    ingest_max_per_query: int = 100,
    ingest_batch_size: int = 64,
) -> None:
    if chroma_exists(CHROMA_PATH):
        return

    if ingest_if_missing:
        print(
            f"ChromaDB가 없어 문헌 VDB를 먼저 적재합니다: {CHROMA_PATH} "
            f"(max_per_query={ingest_max_per_query})"
        )
        inserted = fetch_and_ingest(
            max_per_query=ingest_max_per_query,
            batch_size=ingest_batch_size,
        )
        print(f"문헌 VDB 적재 완료: 신규 {inserted}건")
        return

    raise FileNotFoundError(
        "문헌 VDB가 아직 없습니다.\n"
        f"필요 경로: {CHROMA_PATH}\n\n"
        "먼저 아래 명령으로 ChromaDB를 생성하세요:\n"
        "  python -m ingestion.pipeline --max_per_query 100 --batch_size 64\n\n"
        "또는 Agent 실행 시 자동 적재 옵션을 붙이세요:\n"
        "  python -m workflow.agent --drug_class small_molecule "
        "--endpoint hepatotoxicity --rounds 1 --ingest_if_missing"
    )


def run_agent(
    drug_class: str = "small_molecule",
    endpoint: str = "hepatotoxicity",
    descriptors: Optional[List[str]] = None,
    max_rounds: int = 3,
    model: str = "gpt-4o-mini",
    state_path: Optional[Path] = None,
    load_existing: bool = True,
    ttl_days: int = 90,
    top_k: int = 8,
    max_distance: float = 1.5,
    ingest_if_missing: bool = False,
    ingest_max_per_query: int = 100,
    ingest_batch_size: int = 64,
) -> DescriptorWorkflowState:
    """Run the LangGraph descriptor workflow and return the workflow state."""
    load_local_env()
    _ensure_vdb_ready(
        ingest_if_missing=ingest_if_missing,
        ingest_max_per_query=ingest_max_per_query,
        ingest_batch_size=ingest_batch_size,
    )
    result = run_graph(
        drug_class=drug_class,
        endpoint=endpoint,
        descriptors=descriptors,
        model=model,
        max_rounds=max_rounds,
        state_path=state_path,
        load_existing=load_existing,
        ttl_days=ttl_days,
        top_k=top_k,
        max_distance=max_distance,
    )
    return result["workflow_state"]


def main() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(
        description="LangGraph RAG descriptor generation/elimination agent"
    )
    parser.add_argument("--drug_class", default="small_molecule")
    parser.add_argument("--endpoint", default="hepatotoxicity")
    parser.add_argument("--descriptors", nargs="*")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--state_path", type=Path)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--ttl_days", type=int, default=90)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--max_distance", type=float, default=1.5)
    parser.add_argument(
        "--ingest_if_missing",
        action="store_true",
        help="ChromaDB가 없으면 Europe PMC 문헌을 먼저 적재",
    )
    parser.add_argument("--ingest_max_per_query", type=int, default=100)
    parser.add_argument("--ingest_batch_size", type=int, default=64)
    args = parser.parse_args()

    try:
        run_agent(
            drug_class=args.drug_class,
            endpoint=args.endpoint,
            descriptors=args.descriptors,
            max_rounds=args.rounds,
            model=args.model,
            state_path=args.state_path,
            load_existing=not args.no_resume,
            ttl_days=args.ttl_days,
            top_k=args.top_k,
            max_distance=args.max_distance,
            ingest_if_missing=args.ingest_if_missing,
            ingest_max_per_query=args.ingest_max_per_query,
            ingest_batch_size=args.ingest_batch_size,
        )
    except FileNotFoundError as exc:
        parser.exit(status=2, message=f"{exc}\n")


if __name__ == "__main__":
    main()

