"""Apply graph decisions to the persistent workflow state."""

from __future__ import annotations

try:
    from drug_agent.workflow.graph_state import GraphState
except ModuleNotFoundError:
    from workflow.graph_state import GraphState


def apply_decision_node(state: GraphState) -> dict:
    workflow_state = state["workflow_state"]
    decisions = state.get("decisions", {})

    for descriptor, decision in decisions.items():
        action = decision.get("action")
        reason = decision.get("reason", "")
        if action == "eliminate":
            workflow_state.eliminate_descriptor(descriptor, reason)
        elif action == "keep":
            workflow_state.keep_descriptor(descriptor, reason)

    workflow_state.advance_round()
    workflow_state.save()
    return {"workflow_state": workflow_state}

