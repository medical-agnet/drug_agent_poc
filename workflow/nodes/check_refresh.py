"""Select descriptors that need work in the current graph round."""

from __future__ import annotations

try:
    from drug_agent.workflow.graph_state import GraphState
except ModuleNotFoundError:
    from workflow.graph_state import GraphState


def check_refresh(state: GraphState) -> dict:
    workflow_state = state["workflow_state"]
    pending = workflow_state.get_descriptors_needing_refresh()
    if not pending:
        pending = workflow_state.active_descriptors()
    return {
        "pending": pending,
        "classification": {},
        "classification_reasons": {},
        "borderline_queue": [],
        "decisions": {},
        "generated_specs": [],
        "generated_errors": [],
    }

