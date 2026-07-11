"""LangChain tools used by the descriptor workflow agent."""

from __future__ import annotations

import json
from typing import List

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

try:
    from drug_agent.ingestion.retriever import search
except ModuleNotFoundError:
    from ingestion.retriever import search

from .state import DescriptorWorkflowState

CHEMICAL_KNOWLEDGE = {
    "MolWt": "Molecular weight influences permeability, clearance, oral exposure, and toxicity risk through size-dependent transport.",
    "ExactMolWt": "Exact molecular weight is usually collinear with MolWt and should be kept only when isotope-level precision is meaningful.",
    "LogP": "Lipophilicity affects membrane permeability, plasma protein binding, metabolic liability, and many ADMET endpoints.",
    "MolLogP": "MolLogP is an RDKit lipophilicity estimate and can duplicate LogP-like information.",
    "TPSA": "Topological polar surface area is tied to permeability, BBB penetration, oral absorption, and hydrogen bonding exposure.",
    "HBD": "Hydrogen bond donor count affects solubility, permeability, and target/off-target binding patterns.",
    "HBA": "Hydrogen bond acceptor count affects polarity, binding, and absorption behavior.",
    "RotatableBonds": "Rotatable bond count approximates molecular flexibility and can influence entropy, permeability, and oral bioavailability.",
    "AromaticRings": "Aromatic ring count can capture planarity, hydrophobic contact, metabolic aromatic oxidation, and hERG-like risks.",
    "MR": "Molar refractivity approximates polarizability and volume, often overlapping with size and lipophilicity descriptors.",
    "FractionCSP3": "Fraction sp3 captures saturation and 3D shape; higher values may relate to solubility and developability.",
    "HeavyAtomCount": "Heavy atom count is a broad size proxy and can overlap strongly with molecular weight.",
    "RingCount": "Ring count captures scaffold rigidity and topology, useful for SAR but often correlated with aromatic ring count.",
    "NumStereocenters": "Stereocenter count captures 3D complexity and may matter for target selectivity and metabolism.",
    "qed": "QED is an aggregate drug-likeness score, useful as a high-level composite but less mechanistically specific.",
}


def get_chemical_knowledge_text(descriptor: str) -> str:
    """Return compact local chemistry knowledge for a descriptor."""
    exact = CHEMICAL_KNOWLEDGE.get(descriptor)
    if exact:
        return exact
    related = [
        text
        for name, text in CHEMICAL_KNOWLEDGE.items()
        if descriptor.lower() in name.lower() or name.lower() in descriptor.lower()
    ]
    if related:
        return " ".join(related)
    return "No local chemistry note. Use retrieved literature and general chemistry reasoning."


class LiteratureSearchInput(BaseModel):
    descriptor: str = Field(..., description="Descriptor name to evaluate.")
    intent: str = Field(
        default="descriptor endpoint relevance",
        description="Why the agent is searching literature for this descriptor.",
    )


class DescriptorDecisionInput(BaseModel):
    descriptor: str = Field(..., description="Descriptor name.")
    reason: str = Field(..., description="Evidence-grounded decision rationale.")


class GenerateDescriptorInput(BaseModel):
    name: str = Field(..., description="New derived descriptor name.")
    parents: List[str] = Field(
        default_factory=list,
        description="Descriptors or concepts used to derive the new descriptor.",
    )
    rationale: str = Field(..., description="Why this derived variable should exist.")


class ChemicalKnowledgeInput(BaseModel):
    descriptor: str = Field(..., description="Descriptor name or concept.")


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def create_descriptor_tools(
    state: DescriptorWorkflowState,
    top_k: int = 8,
    max_distance: float = 1.5,
):
    """Create stateful tools for a single agent run."""

    def search_literature(descriptor: str, intent: str = "descriptor endpoint relevance") -> str:
        hits = search(
            descriptor=descriptor,
            endpoint=state.endpoint,
            drug_class=state.drug_class,
            n_results=top_k,
            max_distance=max_distance,
        )
        added = state.add_evidence(descriptor, hits)
        return _json(
            {
                "descriptor": descriptor,
                "added_to_state": added,
                "hits": [hit.to_dict() for hit in hits],
            }
        )

    def get_chemical_knowledge(descriptor: str) -> str:
        exact = CHEMICAL_KNOWLEDGE.get(descriptor)
        if exact:
            return _json({"descriptor": descriptor, "knowledge": exact})
        related = {
            name: text
            for name, text in CHEMICAL_KNOWLEDGE.items()
            if descriptor.lower() in name.lower() or name.lower() in descriptor.lower()
        }
        return _json(
            {
                "descriptor": descriptor,
                "knowledge": related or "No local chemistry note. Use retrieved literature and general chemistry reasoning.",
            }
        )

    def generate_descriptor(name: str, parents: List[str], rationale: str) -> str:
        state.add_generated_descriptor(name=name, parents=parents, rationale=rationale)
        return _json(
            {
                "status": "generated_descriptor_registered",
                "name": name,
                "parents": parents,
                "rationale": rationale,
            }
        )

    def eliminate_descriptor(descriptor: str, reason: str) -> str:
        state.eliminate_descriptor(descriptor, reason)
        return _json(
            {
                "status": "descriptor_eliminated",
                "descriptor": descriptor,
                "reason": reason,
            }
        )

    def keep_descriptor(descriptor: str, reason: str) -> str:
        state.keep_descriptor(descriptor, reason)
        return _json(
            {
                "status": "descriptor_kept",
                "descriptor": descriptor,
                "reason": reason,
            }
        )

    def descriptor_state_summary() -> str:
        return state.to_llm_summary()

    return [
        StructuredTool.from_function(
            func=search_literature,
            name="search_literature",
            description=(
                "Search the Chroma RAG corpus for literature evidence about a "
                "descriptor and the current endpoint. Also writes evidence into state."
            ),
            args_schema=LiteratureSearchInput,
        ),
        StructuredTool.from_function(
            func=get_chemical_knowledge,
            name="get_chemical_knowledge",
            description="Return local chemistry knowledge for a descriptor or concept.",
            args_schema=ChemicalKnowledgeInput,
        ),
        StructuredTool.from_function(
            func=generate_descriptor,
            name="generate_descriptor",
            description="Register a derived descriptor proposed by the LLM.",
            args_schema=GenerateDescriptorInput,
        ),
        StructuredTool.from_function(
            func=eliminate_descriptor,
            name="eliminate_descriptor",
            description="Mark a descriptor as eliminated with literature/chemistry rationale.",
            args_schema=DescriptorDecisionInput,
        ),
        StructuredTool.from_function(
            func=keep_descriptor,
            name="keep_descriptor",
            description="Mark a descriptor as retained with literature/chemistry rationale.",
            args_schema=DescriptorDecisionInput,
        ),
        StructuredTool.from_function(
            func=descriptor_state_summary,
            name="descriptor_state_summary",
            description="Return the current descriptor workflow state summary.",
        ),
    ]

