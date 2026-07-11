"""Apply generated descriptor formulas to the descriptor matrix."""

from __future__ import annotations

try:
    from drug_agent.descriptors.generate import (
        GeneratedDescriptorSpec,
        append_generated_descriptor,
    )
    from drug_agent.workflow.graph_state import GraphState
except ModuleNotFoundError:
    from descriptors.generate import (
        GeneratedDescriptorSpec,
        append_generated_descriptor,
    )
    from workflow.graph_state import GraphState


def generate_descriptor_node(state: GraphState) -> dict:
    matrix = state.get("descriptor_matrix")
    workflow_state = state["workflow_state"]
    generated_errors = list(state.get("generated_errors", []))

    if matrix is None:
        for spec in state.get("generated_specs", []):
            workflow_state.add_generated_descriptor(
                name=spec["name"],
                parents=spec.get("parents", []),
                rationale=f"{spec.get('rationale', '')} | formula={spec.get('formula', '')}",
            )
        return {
            "workflow_state": workflow_state,
            "generated_errors": generated_errors,
        }

    updated = matrix
    for raw_spec in state.get("generated_specs", []):
        spec = GeneratedDescriptorSpec(
            name=raw_spec["name"],
            formula=raw_spec["formula"],
            parents=raw_spec.get("parents", []),
            rationale=raw_spec.get("rationale", ""),
        )
        try:
            updated = append_generated_descriptor(updated, spec)
            workflow_state.add_generated_descriptor(
                name=spec.name,
                parents=spec.parents,
                rationale=f"{spec.rationale} | formula={spec.formula}",
            )
        except Exception as exc:
            generated_errors.append(f"{spec.name}: {exc}")

    return {
        "workflow_state": workflow_state,
        "descriptor_matrix": updated,
        "generated_errors": generated_errors,
    }

