"""Typed state passed through the LangGraph workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from typing_extensions import NotRequired, TypedDict

from .state import DescriptorWorkflowState


class GraphState(TypedDict):
    workflow_state: DescriptorWorkflowState
    pending: List[str]
    classification: Dict[str, str]
    classification_reasons: Dict[str, str]
    borderline_queue: List[str]
    decisions: Dict[str, Dict[str, str]]
    generated_specs: List[Dict[str, Any]]
    max_rounds: int
    descriptor_matrix: NotRequired[Optional[pd.DataFrame]]
    endpoint_labels: NotRequired[Optional[pd.Series]]
    top_k: NotRequired[int]
    max_distance: NotRequired[float]
    model: NotRequired[str]
    generated_errors: NotRequired[List[str]]

