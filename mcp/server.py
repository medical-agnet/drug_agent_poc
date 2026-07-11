"""MCP server exposing descriptor RAG and workflow tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import pandas as pd

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover - exercised only without optional dep
    raise RuntimeError(
        "The MCP server requires the optional `mcp` package. "
        "Install requirements.txt before running this module."
    ) from exc

try:
    from drug_agent.descriptors.compute import compute_descriptors as compute_rdkit_descriptors
    from drug_agent.ingestion.pipeline import fetch_and_ingest
    from drug_agent.ingestion.retriever import search
    from drug_agent.stats.prefilter import classify_descriptors
    from drug_agent.workflow.agent import run_agent
    from drug_agent.workflow.graph import load_or_create_state, run_graph_round as invoke_graph_round
except ModuleNotFoundError:
    from descriptors.compute import compute_descriptors as compute_rdkit_descriptors
    from ingestion.pipeline import fetch_and_ingest
    from ingestion.retriever import search
    from stats.prefilter import classify_descriptors
    from workflow.agent import run_agent
    from workflow.graph import load_or_create_state, run_graph_round as invoke_graph_round

mcp = FastMCP("drug-descriptor-agent")


@mcp.tool()
def search_literature(
    descriptor: str,
    endpoint: str,
    drug_class: str = "small_molecule",
    top_k: int = 5,
) -> list[dict]:
    """Search the Chroma literature VDB for descriptor-endpoint evidence."""
    return [
        item.to_dict()
        for item in search(
            descriptor=descriptor,
            endpoint=endpoint,
            drug_class=drug_class,
            n_results=top_k,
        )
    ]


@mcp.tool()
def ingest_literature(
    queries: Optional[List[str]] = None,
    max_per_query: int = 100,
    batch_size: int = 64,
) -> dict:
    """Collect Europe PMC literature and upsert it into Chroma."""
    inserted = fetch_and_ingest(
        queries=queries,
        max_per_query=max_per_query,
        batch_size=batch_size,
    )
    return {"inserted": inserted}


@mcp.tool()
def run_descriptor_agent(
    drug_class: str = "small_molecule",
    endpoint: str = "hepatotoxicity",
    descriptors: Optional[List[str]] = None,
    rounds: int = 1,
    model: str = "gpt-4o-mini",
    state_path: Optional[str] = None,
) -> dict:
    """Run the LangGraph descriptor agent and return the resulting state summary."""
    state = run_agent(
        drug_class=drug_class,
        endpoint=endpoint,
        descriptors=descriptors,
        max_rounds=rounds,
        model=model,
        state_path=Path(state_path) if state_path else None,
    )
    return {
        "state_path": str(state.state_path),
        "round_number": state.round_number,
        "active_descriptors": state.active_descriptors(),
        "generated_descriptors": state.generated_descriptors(),
        "summary": state.to_llm_summary(),
    }


@mcp.tool()
def compute_descriptors(
    smiles: List[str],
    descriptor_names: List[str],
) -> dict:
    """Compute RDKit descriptor values from SMILES."""
    df = compute_rdkit_descriptors(smiles, descriptor_names)
    return {
        "columns": list(df.columns),
        "records": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@mcp.tool()
def run_prefilter(
    descriptor_matrix_records: List[dict],
    endpoint_labels: List[float],
    descriptor_names: Optional[List[str]] = None,
) -> dict:
    """Run stat_prefilter without an LLM call."""
    matrix = pd.DataFrame(descriptor_matrix_records)
    labels = pd.Series(endpoint_labels)
    return {
        "classification": classify_descriptors(
            descriptor_matrix=matrix,
            endpoint_labels=labels,
            descriptor_names=descriptor_names,
        )
    }


@mcp.tool()
def run_graph_round(
    drug_class: str = "small_molecule",
    endpoint: str = "hepatotoxicity",
    descriptors: Optional[List[str]] = None,
    model: str = "gpt-4o-mini",
    state_path: Optional[str] = None,
    descriptor_matrix_records: Optional[List[dict[str, Any]]] = None,
    endpoint_labels: Optional[List[float]] = None,
) -> dict:
    """Run one LangGraph descriptor workflow round."""
    workflow_state = load_or_create_state(
        drug_class=drug_class,
        endpoint=endpoint,
        descriptors=descriptors,
        state_path=Path(state_path) if state_path else None,
    )
    matrix = pd.DataFrame(descriptor_matrix_records) if descriptor_matrix_records else None
    labels = pd.Series(endpoint_labels) if endpoint_labels else None
    result = invoke_graph_round(
        workflow_state=workflow_state,
        model=model,
        descriptor_matrix=matrix,
        endpoint_labels=labels,
    )
    state = result["workflow_state"]
    return {
        "state_path": str(state.state_path),
        "round_number": state.round_number,
        "classification": result.get("classification", {}),
        "decisions": result.get("decisions", {}),
        "active_descriptors": state.active_descriptors(),
        "generated_descriptors": state.generated_descriptors(),
        "generated_errors": result.get("generated_errors", []),
    }


if __name__ == "__main__":
    mcp.run()

