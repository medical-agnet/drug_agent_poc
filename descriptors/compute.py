"""RDKit descriptor calculation from SMILES."""

from __future__ import annotations

import logging
from typing import Iterable, List

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
except ImportError:  # pragma: no cover - depends on optional local environment
    Chem = None
    Descriptors = None

LOGGER = logging.getLogger(__name__)


def auto_rdkit_descriptor_names() -> list[str]:
    """Return descriptor names exposed by RDKit."""
    if Descriptors is None:
        return []
    return [name for name, _ in Descriptors._descList]


def _descriptor_functions() -> dict[str, callable]:
    if Descriptors is None:
        raise ImportError(
            "RDKit is required for SMILES descriptor calculation. "
            "Install requirements.txt or use an environment with rdkit."
        )
    return {name: fn for name, fn in Descriptors._descList}


def compute_descriptors(
    smiles_list: Iterable[str],
    descriptor_names: List[str],
) -> pd.DataFrame:
    """Compute requested RDKit descriptors for each SMILES.

    Unknown descriptor names are kept as columns filled with NaN so downstream
    filters can fail softly while preserving the requested schema.
    """
    descriptor_fns = _descriptor_functions()
    rows: list[dict[str, float]] = []

    unknown = [name for name in descriptor_names if name not in descriptor_fns]
    if unknown:
        LOGGER.warning("Unknown RDKit descriptors will be NaN-filled: %s", unknown)

    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(str(smiles)) if smiles is not None else None
        row: dict[str, float] = {}
        for name in descriptor_names:
            fn = descriptor_fns.get(name)
            if mol is None or fn is None:
                row[name] = np.nan
                continue
            try:
                row[name] = float(fn(mol))
            except Exception:
                LOGGER.exception("Descriptor calculation failed: %s", name)
                row[name] = np.nan
        rows.append(row)

    return pd.DataFrame(rows, columns=descriptor_names)

