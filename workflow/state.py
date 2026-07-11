"""Persistent state for the descriptor generation/elimination workflow."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

TTL_DAYS_DEFAULT = 90


@dataclass
class EvidenceItem:
    pmid: str
    source: str
    title: str
    snippet: str
    relevance_score: float
    retrieved_at: float
    last_validated_at: float
    drug_class: str
    endpoint: str

    def is_stale(self, ttl_days: int = TTL_DAYS_DEFAULT) -> bool:
        return (time.time() - self.last_validated_at) / 86400 > ttl_days

    def touch(self) -> None:
        self.last_validated_at = time.time()


@dataclass
class DescriptorState:
    name: str
    active: bool = True
    generated: bool = False
    parent_descriptors: List[str] = field(default_factory=list)
    rationale: str = ""
    evidence: List[EvidenceItem] = field(default_factory=list)
    elimination_reason: Optional[str] = None
    elimination_round: Optional[int] = None

    def valid_evidence(self, ttl_days: int = TTL_DAYS_DEFAULT) -> List[EvidenceItem]:
        return [item for item in self.evidence if not item.is_stale(ttl_days)]

    def needs_refresh(self, ttl_days: int = TTL_DAYS_DEFAULT) -> bool:
        return self.active and not self.valid_evidence(ttl_days)

    def best_relevance(self, ttl_days: int = TTL_DAYS_DEFAULT) -> float:
        return max(
            (item.relevance_score for item in self.valid_evidence(ttl_days)),
            default=0.0,
        )


@dataclass
class DecisionLogEntry:
    round_number: int
    action: str
    descriptor_name: str
    reason: str
    evidence_pmids: List[str]
    timestamp: float


class DescriptorWorkflowState:
    """State store exposed to the LLM as summaries and updated through tools."""

    def __init__(
        self,
        drug_class: str,
        endpoint: str,
        ttl_days: int = TTL_DAYS_DEFAULT,
        state_path: Optional[Path] = None,
    ) -> None:
        self.drug_class = drug_class
        self.endpoint = endpoint
        self.ttl_days = ttl_days
        self.round_number = 0
        self.descriptors: Dict[str, DescriptorState] = {}
        self.decision_log: List[DecisionLogEntry] = []
        self.state_path = state_path or Path(f"state_{drug_class}_{endpoint}.json")

    def register_descriptors(
        self,
        names: List[str],
        generated: bool = False,
        parents: Optional[List[str]] = None,
        rationale: str = "",
    ) -> None:
        for name in names:
            normalized = name.strip()
            if not normalized:
                continue
            if normalized not in self.descriptors:
                self.descriptors[normalized] = DescriptorState(
                    name=normalized,
                    generated=generated,
                    parent_descriptors=parents or [],
                    rationale=rationale,
                )

    def active_descriptors(self) -> List[str]:
        return [name for name, state in self.descriptors.items() if state.active]

    def generated_descriptors(self) -> List[str]:
        return [
            name
            for name, state in self.descriptors.items()
            if state.generated and state.active
        ]

    def get_descriptors_needing_refresh(self) -> List[str]:
        return [
            name
            for name, state in self.descriptors.items()
            if state.needs_refresh(self.ttl_days)
        ]

    def add_evidence(self, descriptor_name: str, search_results) -> int:
        descriptor = self.descriptors.get(descriptor_name)
        if descriptor is None:
            self.register_descriptors([descriptor_name])
            descriptor = self.descriptors[descriptor_name]

        now = time.time()
        existing_pmids = {item.pmid for item in descriptor.evidence if item.pmid}
        added = 0
        for result in search_results:
            if result.pmid and result.pmid in existing_pmids:
                for item in descriptor.evidence:
                    if item.pmid == result.pmid:
                        item.touch()
                        item.relevance_score = max(
                            item.relevance_score,
                            result.relevance_score,
                        )
                continue

            descriptor.evidence.append(
                EvidenceItem(
                    pmid=result.pmid,
                    source="europepmc",
                    title=result.title,
                    snippet=result.snippet,
                    relevance_score=result.relevance_score,
                    retrieved_at=now,
                    last_validated_at=now,
                    drug_class=self.drug_class,
                    endpoint=self.endpoint,
                )
            )
            if result.pmid:
                existing_pmids.add(result.pmid)
            added += 1
        return added

    def add_generated_descriptor(
        self,
        name: str,
        parents: List[str],
        rationale: str,
    ) -> None:
        self.register_descriptors(
            [name],
            generated=True,
            parents=parents,
            rationale=rationale,
        )
        self._log("generate", name, rationale)

    def keep_descriptor(self, name: str, reason: str) -> None:
        if name in self.descriptors:
            self.descriptors[name].active = True
        self._log("keep", name, reason)

    def eliminate_descriptor(self, name: str, reason: str) -> None:
        descriptor = self.descriptors.get(name)
        if descriptor is None or not descriptor.active:
            return
        descriptor.active = False
        descriptor.elimination_reason = reason
        descriptor.elimination_round = self.round_number
        self._log("eliminate", name, reason)

    def advance_round(self) -> None:
        self.round_number += 1

    def _log(self, action: str, name: str, reason: str) -> None:
        descriptor = self.descriptors.get(name)
        evidence_pmids: List[str] = []
        if descriptor is not None:
            evidence_pmids = [
                item.pmid
                for item in descriptor.valid_evidence(self.ttl_days)
                if item.pmid
            ]
        self.decision_log.append(
            DecisionLogEntry(
                round_number=self.round_number,
                action=action,
                descriptor_name=name,
                reason=reason,
                evidence_pmids=evidence_pmids,
                timestamp=time.time(),
            )
        )

    def to_llm_summary(self) -> str:
        active = self.active_descriptors()
        lines = [
            f"drug_class={self.drug_class}; endpoint={self.endpoint}; round={self.round_number}",
            f"active_descriptors={active}",
            f"generated_active={self.generated_descriptors()}",
        ]
        for name, descriptor in self.descriptors.items():
            status = "active" if descriptor.active else f"eliminated@R{descriptor.elimination_round}"
            lines.append(
                f"- {name}: {status}, generated={descriptor.generated}, "
                f"best_relevance={descriptor.best_relevance(self.ttl_days):.3f}, "
                f"valid_evidence={len(descriptor.valid_evidence(self.ttl_days))}, "
                f"rationale={descriptor.rationale[:180]}"
            )
        return "\n".join(lines)

    def save(self) -> None:
        data = {
            "drug_class": self.drug_class,
            "endpoint": self.endpoint,
            "ttl_days": self.ttl_days,
            "round_number": self.round_number,
            "descriptors": {
                name: {
                    "name": descriptor.name,
                    "active": descriptor.active,
                    "generated": descriptor.generated,
                    "parent_descriptors": descriptor.parent_descriptors,
                    "rationale": descriptor.rationale,
                    "evidence": [asdict(item) for item in descriptor.evidence],
                    "elimination_reason": descriptor.elimination_reason,
                    "elimination_round": descriptor.elimination_round,
                }
                for name, descriptor in self.descriptors.items()
            },
            "decision_log": [asdict(entry) for entry in self.decision_log],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, state_path: Path) -> "DescriptorWorkflowState":
        with state_path.open(encoding="utf-8") as file:
            data = json.load(file)

        state = cls(
            drug_class=data["drug_class"],
            endpoint=data["endpoint"],
            ttl_days=data.get("ttl_days", TTL_DAYS_DEFAULT),
            state_path=state_path,
        )
        state.round_number = data.get("round_number", 0)

        for name, descriptor_data in data.get("descriptors", {}).items():
            state.descriptors[name] = DescriptorState(
                name=descriptor_data["name"],
                active=descriptor_data.get("active", True),
                generated=descriptor_data.get("generated", False),
                parent_descriptors=descriptor_data.get("parent_descriptors", []),
                rationale=descriptor_data.get("rationale", ""),
                evidence=[
                    EvidenceItem(**item)
                    for item in descriptor_data.get("evidence", [])
                ],
                elimination_reason=descriptor_data.get("elimination_reason"),
                elimination_round=descriptor_data.get("elimination_round"),
            )

        for entry in data.get("decision_log", []):
            state.decision_log.append(DecisionLogEntry(**entry))
        return state

