"""Model training and MLflow logging for active descriptor sets."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import List, Optional

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PACKAGE_ROOT / "models"
MLFLOW_EXPERIMENT = "descriptor_elimination_agent"


def scaffold_split(
    df: pd.DataFrame,
    smiles_col: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
):
    """Split data by Murcko scaffold, falling back to random split without RDKit."""
    if not RDKIT_AVAILABLE:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(df))
        n_test = int(len(df) * test_size)
        n_val = int(len(df) * val_size)
        return (
            df.iloc[idx[n_test + n_val :]],
            df.iloc[idx[n_test : n_test + n_val]],
            df.iloc[idx[:n_test]],
        )

    scaffold_to_indices: dict[str, list[int]] = {}
    for i, smiles in enumerate(df[smiles_col]):
        try:
            mol = Chem.MolFromSmiles(str(smiles))
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol,
                includeChirality=False,
            )
        except Exception:
            scaffold = str(smiles)
        scaffold_to_indices.setdefault(scaffold, []).append(i)

    scaffolds = sorted(
        scaffold_to_indices.items(),
        key=lambda item: len(item[1]),
        reverse=True,
    )
    n = len(df)
    n_test = int(n * test_size)
    n_val = int(n * val_size)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for _, indices in scaffolds:
        if len(test_idx) < n_test:
            test_idx.extend(indices)
        elif len(val_idx) < n_val:
            val_idx.extend(indices)
        else:
            train_idx.extend(indices)

    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]


def _data_hash(df: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(df).values.tobytes()
    return hashlib.md5(values).hexdigest()[:12]


def _decision_log(state) -> list[dict]:
    entries = getattr(state, "decision_log", getattr(state, "elimination_log", []))
    return [
        {
            "round": entry.round_number,
            "action": getattr(entry, "action", "eliminate"),
            "descriptor": entry.descriptor_name,
            "reason": entry.reason,
        }
        for entry in entries
    ]


def train_and_log(
    df: pd.DataFrame,
    descriptor_cols: List[str],
    target_col: str,
    smiles_col: str,
    state,
    model_type: str = "xgboost",
    params: Optional[dict] = None,
    mlflow_tracking_uri: Optional[str] = None,
) -> str:
    """Train on the active descriptor set and log model metadata to MLflow."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
    else:
        mlflow.set_tracking_uri(f"file:///{MODEL_DIR.as_posix()}/mlruns")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    active_cols = [
        col
        for col in descriptor_cols
        if col in state.active_descriptors() and col in df.columns
    ]
    if not active_cols:
        raise ValueError("활성 descriptor가 없습니다. Agent 결과와 데이터 컬럼을 확인하세요.")

    df_clean = df[active_cols + [target_col, smiles_col]].dropna()
    if len(df_clean) < 10:
        raise ValueError(f"학습 데이터가 너무 적습니다: {len(df_clean)}건")

    train_df, val_df, test_df = scaffold_split(df_clean, smiles_col)
    X_train, y_train = train_df[active_cols].values, train_df[target_col].values
    X_val, y_val = val_df[active_cols].values, val_df[target_col].values
    X_test, y_test = test_df[active_cols].values, test_df[target_col].values

    defaults = {
        "xgboost": {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        },
        "random_forest": {
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_leaf": 3,
            "random_state": 42,
        },
    }
    model_params = {**defaults.get(model_type, {}), **(params or {})}

    with mlflow.start_run() as run:
        mlflow.log_params(model_params)
        mlflow.log_params(
            {
                "model_type": model_type,
                "drug_class": state.drug_class,
                "endpoint": state.endpoint,
                "agent_round": state.round_number,
                "n_active_descriptors": len(active_cols),
                "n_train": len(X_train),
                "n_val": len(X_val),
                "n_test": len(X_test),
                "training_data_hash": _data_hash(df_clean),
                "descriptor_set_hash": hashlib.md5(
                    ",".join(sorted(active_cols)).encode("utf-8")
                ).hexdigest()[:8],
            }
        )

        if model_type == "xgboost" and XGBOOST_AVAILABLE:
            model = XGBClassifier(**model_params, eval_metric="logloss", verbosity=0)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model = RandomForestClassifier(**model_params)
            model.fit(X_train, y_train)

        for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
            if len(y) > 0 and len(np.unique(y)) > 1:
                prob = model.predict_proba(X)[:, 1]
                mlflow.log_metric(f"auc_{split_name}", roc_auc_score(y, prob))
                mlflow.log_metric(f"auprc_{split_name}", average_precision_score(y, prob))

        mlflow.sklearn.log_model(model, artifact_path="model")
        descriptor_meta = {
            "descriptor_set": active_cols,
            "agent_round": state.round_number,
            "drug_class": state.drug_class,
            "endpoint": state.endpoint,
            "decision_log": _decision_log(state),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as file:
            json.dump(descriptor_meta, file, ensure_ascii=False, indent=2)
            meta_path = Path(file.name)
        mlflow.log_artifact(str(meta_path), artifact_path="metadata")
        meta_path.unlink(missing_ok=True)

        return run.info.run_id

