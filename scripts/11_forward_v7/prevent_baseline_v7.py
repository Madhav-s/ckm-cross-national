"""PREVENT-based stage baseline vs ML ordinal model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))

from derived_variables import assign_ckm_stage  # noqa: E402
from labels_v6_3 import map_to_4class  # noqa: E402

STAGES = [0, 1, 2, 3]


def assign_prevent_4class(df: pd.DataFrame) -> pd.Series:
    stages5 = df.apply(
        lambda row: assign_ckm_stage(
            sex=row.get("sex"),
            is_asian=row.get("is_asian"),
            bmi=row.get("bmi"),
            waist=row.get("waist"),
            hba1c=row.get("hba1c"),
            fasting_glucose=row.get("fasting_glucose"),
            triglycerides=row.get("triglycerides"),
            has_diabetes=row.get("has_diabetes"),
            has_hypertension=row.get("has_hypertension"),
            egfr=row.get("egfr_ckd_epi_2021"),
            uacr=row.get("uacr"),
            has_mi=row.get("self_reported_mi"),
            has_angina=row.get("self_reported_angina"),
            has_stroke=row.get("self_reported_stroke"),
            has_chd=row.get("self_reported_chd"),
            has_hf=row.get("self_reported_hf"),
            prevent_10yr_risk=row.get("prevent_10yr_total_cvd"),
        ),
        axis=1,
    )
    return map_to_4class(pd.to_numeric(stages5, errors="coerce"))


def compare_prevent_vs_ml(
    df: pd.DataFrame,
    idx: np.ndarray,
    y_ref: np.ndarray,
    y_ml: np.ndarray,
    *,
    cohort: str,
    label_col: str,
) -> tuple[dict, pd.DataFrame]:
    sub = df.iloc[idx]
    y_prevent = assign_prevent_4class(sub).astype("Int64")
    valid = y_prevent.notna().to_numpy()
    y_ref_v = y_ref[valid].astype(int)
    y_ml_v = y_ml[valid].astype(int)
    y_prev_v = y_prevent[valid].astype(int).to_numpy()

    row = {
        "cohort": cohort,
        "label_col": label_col,
        "n": int(valid.sum()),
        "qwk_prevent": float(cohen_kappa_score(y_ref_v, y_prev_v, weights="quadratic")),
        "qwk_ml": float(cohen_kappa_score(y_ref_v, y_ml_v, weights="quadratic")),
        "qwk_delta_ml_minus_prevent": float(
            cohen_kappa_score(y_ref_v, y_ml_v, weights="quadratic")
            - cohen_kappa_score(y_ref_v, y_prev_v, weights="quadratic")
        ),
        "macro_f1_prevent": float(f1_score(y_ref_v, y_prev_v, average="macro", zero_division=0)),
        "macro_f1_ml": float(f1_score(y_ref_v, y_ml_v, average="macro", zero_division=0)),
    }
    for s in STAGES:
        mask = y_ref_v == s
        if mask.any():
            row[f"recall_stage{s}_prevent"] = float((y_prev_v[mask] == s).mean())
            row[f"recall_stage{s}_ml"] = float((y_ml_v[mask] == s).mean())

    delta_rows = []
    for s in STAGES:
        mask = y_ref_v == s
        n_true = int(mask.sum())
        delta_rows.append(
            {
                "cohort": cohort,
                "true_stage": s,
                "n_true": n_true,
                "ml_correct_prevent_wrong": int((mask & (y_ml_v == s) & (y_prev_v != s)).sum()),
                "prevent_correct_ml_wrong": int((mask & (y_prev_v == s) & (y_ml_v != s)).sum()),
                "both_correct": int((mask & (y_ml_v == s) & (y_prev_v == s)).sum()),
                "both_wrong": int((mask & (y_ml_v != s) & (y_prev_v != s)).sum()),
            }
        )
    return row, pd.DataFrame(delta_rows)
