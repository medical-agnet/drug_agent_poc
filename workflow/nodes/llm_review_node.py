"""OpenAI-powered narrow review node for borderline descriptors."""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

try:
    from drug_agent.workflow.env import load_local_env
    from drug_agent.workflow.graph_state import GraphState
    from drug_agent.workflow.prompts import LLM_REVIEW_SYSTEM_PROMPT
    from drug_agent.workflow.tools import get_chemical_knowledge_text
except ModuleNotFoundError:
    from workflow.env import load_local_env
    from workflow.graph_state import GraphState
    from workflow.prompts import LLM_REVIEW_SYSTEM_PROMPT
    from workflow.tools import get_chemical_knowledge_text


class ReviewDecision(BaseModel):
    descriptor: str = Field(..., description="Descriptor being reviewed.")
    action: Literal["keep", "eliminate"] = Field(..., description="Final action.")
    reason: str = Field(..., description="Korean evidence-grounded rationale.")


class GeneratedSuggestion(BaseModel):
    name: str = Field(..., description="New descriptor column name.")
    formula: str = Field(..., description="Formula using existing descriptor columns.")
    parents: list[str] = Field(default_factory=list)
    rationale: str = Field(..., description="Korean rationale.")


class ReviewResponse(BaseModel):
    decisions: list[ReviewDecision] = Field(default_factory=list)
    generated_descriptors: list[GeneratedSuggestion] = Field(default_factory=list)


def _descriptor_context(state: GraphState, descriptor: str) -> dict:
    workflow_state = state["workflow_state"]
    descriptor_state = workflow_state.descriptors.get(descriptor)
    evidence = []
    if descriptor_state is not None:
        for item in descriptor_state.valid_evidence(workflow_state.ttl_days)[:5]:
            evidence.append(
                {
                    "pmid": item.pmid,
                    "title": item.title,
                    "score": item.relevance_score,
                    "snippet": item.snippet[:500],
                }
            )
    return {
        "descriptor": descriptor,
        "classification": state.get("classification", {}).get(descriptor),
        "stat_reason": state.get("classification_reasons", {}).get(descriptor),
        "chemical_knowledge": get_chemical_knowledge_text(descriptor),
        "evidence": evidence,
    }


def llm_review_node(state: GraphState) -> dict:
    queue = state.get("borderline_queue", [])
    if not queue:
        return {}

    workflow_state = state["workflow_state"]
    model = state.get("model", "gpt-4o-mini")
    load_local_env()
    llm = ChatOpenAI(model=model, temperature=0.1).with_structured_output(ReviewResponse)

    contexts = [_descriptor_context(state, descriptor) for descriptor in queue]
    response = llm.invoke(
        [
            SystemMessage(content=LLM_REVIEW_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "다음 descriptor만 검토하세요.\n"
                    f"drug_class={workflow_state.drug_class}\n"
                    f"endpoint={workflow_state.endpoint}\n"
                    f"active_descriptors={workflow_state.active_descriptors()}\n"
                    f"context={json.dumps(contexts, ensure_ascii=False, indent=2)}"
                )
            ),
        ]
    )

    decisions = dict(state.get("decisions", {}))
    for decision in response.decisions:
        if decision.descriptor in queue:
            decisions[decision.descriptor] = {
                "action": decision.action,
                "reason": decision.reason,
            }

    generated_specs = list(state.get("generated_specs", []))
    for suggestion in response.generated_descriptors:
        generated_specs.append(suggestion.model_dump())

    return {
        "decisions": decisions,
        "generated_specs": generated_specs,
    }

