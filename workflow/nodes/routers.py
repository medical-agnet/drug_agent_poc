"""Conditional routing for the descriptor LangGraph."""

from __future__ import annotations

try:
    from drug_agent.workflow.graph_state import GraphState
except ModuleNotFoundError:
    from workflow.graph_state import GraphState


def route_by_confidence(state: GraphState) -> str:
    if state.get("borderline_queue"):
        return "needs_review"
    return "decide_now"


def route_next_round(state: GraphState) -> str:
    workflow_state = state["workflow_state"]
    if not workflow_state.active_descriptors():
        return "done"
    if workflow_state.round_number >= state.get("max_rounds", 1):
        return "done"
    if not state.get("pending"):
        return "done"
    return "continue"


def route_generated(state: GraphState) -> str:
    if state.get("generated_specs"):
        return "generate"
    return "apply"

