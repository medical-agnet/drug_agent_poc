"""Safe evaluation for generated descriptor formulas."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

ALLOWED_FUNCTIONS = {"abs", "log1p", "sqrt"}
ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Load,
    ast.Name,
    ast.Constant,
    ast.Call,
)


@dataclass
class GeneratedDescriptorSpec:
    name: str
    formula: str
    parents: list[str]
    rationale: str = ""


def _validate_formula(formula: str, allowed_columns: Iterable[str]) -> None:
    allowed = set(allowed_columns)
    tree = ast.parse(formula, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"허용되지 않은 수식 요소입니다: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id not in allowed and node.id not in ALLOWED_FUNCTIONS:
                raise ValueError(f"허용되지 않은 컬럼/함수입니다: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
                raise ValueError("허용되지 않은 함수 호출입니다.")


def evaluate_generated_descriptor(
    df: pd.DataFrame,
    spec: GeneratedDescriptorSpec,
) -> pd.Series:
    """Evaluate a generated descriptor formula against an existing matrix."""
    _validate_formula(spec.formula, df.columns)
    safe_locals = {
        "abs": abs,
        "log1p": pd.Series.map,
    }
    # pandas exposes math functions through eval with python engine less safely
    # than plain column arithmetic, so keep function support minimal.
    if any(fn in spec.formula for fn in {"log1p", "sqrt"}):
        import numpy as np

        safe_locals = {"abs": abs, "log1p": np.log1p, "sqrt": np.sqrt}
        return pd.eval(
            spec.formula,
            engine="python",
            parser="pandas",
            local_dict={**{col: df[col] for col in df.columns}, **safe_locals},
        )

    return df.eval(spec.formula, engine="python")


def append_generated_descriptor(
    df: pd.DataFrame,
    spec: GeneratedDescriptorSpec,
) -> pd.DataFrame:
    """Return a copy of df with the generated descriptor column appended."""
    out = df.copy()
    out[spec.name] = evaluate_generated_descriptor(out, spec)
    return out

