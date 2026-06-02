"""Load harmonized cohorts with inherited Phase 4 67/33 splits."""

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
from phase4_runner import load_primary_split_indices  # noqa: E402
from run_knhanes import KNHANES_CONFIG  # noqa: E402
from run_nhanes import NHANES_CONFIG  # noqa: E402

CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}


def load_cohorts() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for prefix, cfg in CONFIGS.items():
        df = pd.read_parquet(ROOT / "data" / "processed" / cfg.parquet)
        outcomes = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        out[prefix] = {
            "cfg": cfg,
            "df": df,
            "outcomes": outcomes,
            "train_idx": train_idx,
            "test_idx": test_idx,
        }
    return out


def get_cell_bundle(cohorts: dict, cohort: str, outcome: str) -> dict[str, Any]:
    b = cohorts[cohort]
    y = b["outcomes"][outcome].fillna(0).astype(int).to_numpy()
    return {
        "cfg": b["cfg"],
        "df": b["df"],
        "train_idx": b["train_idx"],
        "test_idx": b["test_idx"],
        "y": y,
        "outcome": outcome,
        "cohort": cohort,
    }
