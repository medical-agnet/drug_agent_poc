"""Deterministic statistical prefilter node."""

from __future__ import annotations

import pandas as pd

try:
    from drug_agent.stats.prefilter import classify_descriptor, descriptor_metrics
    from drug_agent.workflow.graph_state import GraphState
except ModuleNotFoundError:
    from stats.prefilter import classify_descriptor, descriptor_metrics
    from workflow.graph_state import GraphState


def stat_prefilter_node(state: GraphState) -> dict:
    pending = state.get("pending", [])
    matrix = state.get("descriptor_matrix")
    labels = state.get("endpoint_labels")

    classification: dict[str, str] = {}
    reasons: dict[str, str] = {}
    borderline_queue: list[str] = []
    decisions: dict[str, dict[str, str]] = {}

    if matrix is None or labels is None or not isinstance(matrix, pd.DataFrame):
        for descriptor in pending:
            classification[descriptor] = "borderline"
            reasons[descriptor] = "descriptor matrix/endpoint labels 없음: 문헌+LLM 리뷰 필요"
            borderline_queue.append(descriptor)
        return {
            "classification": classification,
            "classification_reasons": reasons,
            "borderline_queue": borderline_queue,
            "decisions": decisions,
        }

    active_columns = [name for name in pending if name in matrix.columns]
    active_matrix = matrix[active_columns] if active_columns else matrix

    for descriptor in pending:
        if descriptor not in matrix.columns:
            classification[descriptor] = "borderline"
            reasons[descriptor] = "데이터셋에 descriptor 컬럼 없음: 문헌+LLM 리뷰 필요"
            borderline_queue.append(descriptor)
            continue

        label = classify_descriptor(
            values=matrix[descriptor].rename(descriptor),
            endpoint_labels=labels,
            active_matrix=active_matrix,
        )
        metrics = descriptor_metrics(
            descriptor,
            matrix[descriptor],
            labels,
            active_matrix,
        )
        classification[descriptor] = label
        reasons[descriptor] = (
            f"variance={metrics.variance:.6g}, "
            f"endpoint_corr={metrics.endpoint_corr:.4f}, "
            f"vif={metrics.vif if metrics.vif is not None else 'NA'}"
        )

        if label == "strong_keep":
            decisions[descriptor] = {
                "action": "keep",
                "reason": f"통계적 strong_keep: {reasons[descriptor]}",
            }
        elif label == "strong_eliminate":
            decisions[descriptor] = {
                "action": "eliminate",
                "reason": f"near-zero variance로 자동 소거: {reasons[descriptor]}",
            }
        else:
            borderline_queue.append(descriptor)

    return {
        "classification": classification,
        "classification_reasons": reasons,
        "borderline_queue": borderline_queue,
        "decisions": decisions,
    }

