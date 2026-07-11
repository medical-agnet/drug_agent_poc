"""LangGraph StateGraph for descriptor generation and elimination."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd
from langgraph.graph import END, START, StateGraph

from .agent_defaults import DEFAULT_DESCRIPTORS
from .graph_state import GraphState
from .nodes.apply_decision_node import apply_decision_node
from .nodes.check_refresh import check_refresh
from .nodes.generate_descriptor_node import generate_descriptor_node
from .nodes.llm_review_node import llm_review_node
from .nodes.routers import route_by_confidence, route_generated, route_next_round
from .nodes.stat_prefilter_node import stat_prefilter_node
from .nodes.vdb_search_node import vdb_search_node
from .state import DescriptorWorkflowState


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("check_refresh", check_refresh)
    graph.add_node("stat_prefilter", stat_prefilter_node)
    graph.add_node("vdb_search", vdb_search_node)
    graph.add_node("llm_review", llm_review_node)
    graph.add_node("generate_descriptor", generate_descriptor_node)
    graph.add_node("apply_decision", apply_decision_node)

    graph.add_edge(START, "check_refresh")
    graph.add_edge("check_refresh", "stat_prefilter")
    graph.add_conditional_edges(
        "stat_prefilter",
        route_by_confidence,
        {
            "needs_review": "vdb_search",
            "decide_now": "apply_decision",
        },
    )
    graph.add_edge("vdb_search", "llm_review")
    graph.add_conditional_edges(
        "llm_review",
        route_generated,
        {
            "generate": "generate_descriptor",
            "apply": "apply_decision",
        },
    )
    graph.add_edge("generate_descriptor", "apply_decision")
    graph.add_conditional_edges(
        "apply_decision",
        route_next_round,
        {
            "continue": "check_refresh",
            "done": END,
        },
    )
    return graph.compile()


def load_or_create_state(
    drug_class: str,
    endpoint: str,
    descriptors: Optional[List[str]] = None,
    state_path: Optional[Path] = None,
    load_existing: bool = True,
    ttl_days: int = 90,
) -> DescriptorWorkflowState:
    path = state_path or Path(f"state_{drug_class}_{endpoint}.json")
    if load_existing and path.exists():
        state = DescriptorWorkflowState.load(path)
        state.register_descriptors(descriptors or DEFAULT_DESCRIPTORS)
        return state

    state = DescriptorWorkflowState(
        drug_class=drug_class,
        endpoint=endpoint,
        ttl_days=ttl_days,
        state_path=path,
    )
    state.register_descriptors(descriptors or DEFAULT_DESCRIPTORS)
    return state


def make_initial_graph_state(
    workflow_state: DescriptorWorkflowState,
    max_rounds: int = 3,
    descriptor_matrix: Optional[pd.DataFrame] = None,
    endpoint_labels: Optional[pd.Series] = None,
    top_k: int = 8,
    max_distance: float = 1.5,
    model: str = "gpt-4o-mini",
) -> GraphState:
    return {
        "workflow_state": workflow_state,
        "pending": [],
        "classification": {},
        "classification_reasons": {},
        "borderline_queue": [],
        "decisions": {},
        "generated_specs": [],
        "generated_errors": [],
        "max_rounds": max_rounds,
        "descriptor_matrix": descriptor_matrix,
        "endpoint_labels": endpoint_labels,
        "top_k": top_k,
        "max_distance": max_distance,
        "model": model,
    }


def run_graph(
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
    descriptor_matrix: Optional[pd.DataFrame] = None,
    endpoint_labels: Optional[pd.Series] = None,
) -> GraphState:
    workflow_state = load_or_create_state(
        drug_class=drug_class,
        endpoint=endpoint,
        descriptors=descriptors,
        state_path=state_path,
        load_existing=load_existing,
        ttl_days=ttl_days,
    )
    graph = build_graph()
    return graph.invoke(
        make_initial_graph_state(
            workflow_state=workflow_state,
            max_rounds=max_rounds,
            descriptor_matrix=descriptor_matrix,
            endpoint_labels=endpoint_labels,
            top_k=top_k,
            max_distance=max_distance,
            model=model,
        )
    )


def run_graph_round(
    workflow_state: DescriptorWorkflowState,
    model: str = "gpt-4o-mini",
    descriptor_matrix: Optional[pd.DataFrame] = None,
    endpoint_labels: Optional[pd.Series] = None,
    top_k: int = 8,
    max_distance: float = 1.5,
) -> GraphState:
    graph = build_graph()
    return graph.invoke(
        make_initial_graph_state(
            workflow_state=workflow_state,
            max_rounds=workflow_state.round_number + 1,
            descriptor_matrix=descriptor_matrix,
            endpoint_labels=endpoint_labels,
            top_k=top_k,
            max_distance=max_distance,
            model=model,
        )
    )

