"""Deterministic descriptor prefiltering before literature/LLM review."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
except ImportError:  # pragma: no cover - depends on optional local environment
    variance_inflation_factor = None

DescriptorClassification = Literal[
    "strong_keep",
    "strong_eliminate",
    "borderline",
    "redundant_pair",
]


@dataclass
class PrefilterMetrics:
    variance: float
    endpoint_corr: float
    vif: float | None


def _numeric_pair(values: pd.Series, labels: pd.Series) -> tuple[pd.Series, pd.Series]:
    pair = pd.concat(
        [
            pd.to_numeric(values, errors="coerce"),
            pd.to_numeric(labels, errors="coerce"),
        ],
        axis=1,
    ).dropna()
    if pair.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    return pair.iloc[:, 0], pair.iloc[:, 1]


def _safe_corr(values: pd.Series, labels: pd.Series) -> float:
    x, y = _numeric_pair(values, labels)
    if len(x) < 3 or x.nunique(dropna=True) <= 1 or y.nunique(dropna=True) <= 1:
        return 0.0
    corr = x.corr(y)
    if pd.isna(corr):
        return 0.0
    return float(corr)


def _safe_vif(descriptor_name: str, active_matrix: pd.DataFrame) -> float | None:
    if descriptor_name not in active_matrix.columns or active_matrix.shape[1] < 2:
        return None

    matrix = active_matrix.apply(pd.to_numeric, errors="coerce")
    matrix = matrix.replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    matrix = matrix.loc[:, matrix.var(numeric_only=True) > 0]
    if descriptor_name not in matrix.columns or matrix.shape[1] < 2:
        return None

    try:
        idx = list(matrix.columns).index(descriptor_name)
        values = matrix.values.astype(float)
        if variance_inflation_factor is not None:
            return float(variance_inflation_factor(values, idx))

        y = values[:, idx]
        x = np.delete(values, idx, axis=1)
        x = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        predicted = x @ beta
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            return None
        r_squared = 1.0 - ss_res / ss_tot
        if r_squared >= 1.0:
            return float("inf")
        return float(1.0 / max(1e-12, 1.0 - r_squared))
    except Exception:
        return None


def classify_descriptor(
    values: pd.Series,
    endpoint_labels: pd.Series,
    active_matrix: pd.DataFrame,
    corr_keep_threshold: float = 0.15,
    corr_eliminate_threshold: float = 0.03,
    vif_threshold: float = 10.0,
    near_zero_variance: float = 1e-12,
) -> DescriptorClassification:
    """Classify one descriptor by variance, endpoint correlation, and VIF."""
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    variance = float(numeric.var(skipna=True) or 0.0)
    if variance <= near_zero_variance:
        return "strong_eliminate"

    corr = abs(_safe_corr(numeric, endpoint_labels))
    if corr >= corr_keep_threshold:
        return "strong_keep"

    vif = _safe_vif(values.name or "", active_matrix)
    if vif is not None and vif >= vif_threshold:
        return "redundant_pair"

    if corr <= corr_eliminate_threshold:
        return "borderline"

    return "borderline"


def descriptor_metrics(
    descriptor_name: str,
    values: pd.Series,
    endpoint_labels: pd.Series,
    active_matrix: pd.DataFrame,
) -> PrefilterMetrics:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return PrefilterMetrics(
        variance=float(numeric.var(skipna=True) or 0.0),
        endpoint_corr=_safe_corr(numeric, endpoint_labels),
        vif=_safe_vif(descriptor_name, active_matrix),
    )


def classify_descriptors(
    descriptor_matrix: pd.DataFrame,
    endpoint_labels: pd.Series,
    descriptor_names: list[str] | None = None,
    **kwargs,
) -> dict[str, DescriptorClassification]:
    """Classify several descriptors from a numeric matrix."""
    names = descriptor_names or list(descriptor_matrix.columns)
    classifications: dict[str, DescriptorClassification] = {}
    existing_names = [name for name in names if name in descriptor_matrix.columns]
    active_matrix = descriptor_matrix[existing_names] if existing_names else descriptor_matrix
    for name in names:
        if name not in descriptor_matrix.columns:
            classifications[name] = "borderline"
            continue
        series = descriptor_matrix[name].rename(name)
        classifications[name] = classify_descriptor(
            values=series,
            endpoint_labels=endpoint_labels,
            active_matrix=active_matrix,
            **kwargs,
        )
    return classifications

