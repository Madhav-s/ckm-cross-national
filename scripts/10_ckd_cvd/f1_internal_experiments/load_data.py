"""Load NHANES CKD-lab bundle with inherited Phase 4 67/33 split."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from outcome_definitions import construct_outcomes  # noqa: E402
from phase4_runner import _weights, load_primary_split_indices  # noqa: E402
from run_nhanes import NHANES_CONFIG  # noqa: E402

from f1_internal_experiments.constants import OUTCOME  # noqa: E402


def load_nhanes_ckd_lab() -> dict[str, Any]:
    cfg = NHANES_CONFIG
    df = pd.read_parquet(ROOT / "data" / "processed" / cfg.parquet)
    outcomes = construct_outcomes(df, cohort=cfg.name)
    train_idx, test_idx = load_primary_split_indices(cfg, df)
    y = outcomes[OUTCOME].fillna(0).astype(int).to_numpy()
    sw_test = _weights(cfg, df, test_idx, weighted=True)
    return {
        "cfg": cfg,
        "df": df,
        "outcomes": outcomes,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "y": y,
        "sw_test": sw_test,
        "outcome": OUTCOME,
        "cohort": "nhanes",
    }
