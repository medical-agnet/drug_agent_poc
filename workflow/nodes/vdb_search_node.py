"""Retrieve literature only for descriptors that need LLM review."""

from __future__ import annotations

try:
    from drug_agent.ingestion.retriever import search
    from drug_agent.workflow.graph_state import GraphState
except ModuleNotFoundError:
    from ingestion.retriever import search
    from workflow.graph_state import GraphState


def vdb_search_node(state: GraphState) -> dict:
    workflow_state = state["workflow_state"]
    top_k = state.get("top_k", 8)
    max_distance = state.get("max_distance", 1.5)

    for descriptor in state.get("borderline_queue", []):
        hits = search(
            descriptor=descriptor,
            endpoint=workflow_state.endpoint,
            drug_class=workflow_state.drug_class,
            n_results=top_k,
            max_distance=max_distance,
        )
        workflow_state.add_evidence(descriptor, hits)

    return {"workflow_state": workflow_state}

