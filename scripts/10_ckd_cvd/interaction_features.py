"""Interaction feature terms for LR F1 improvement pass."""

from __future__ import annotations

import pandas as pd

INTERACTION_SPECS = [
    ("age_x_egfr", "age", "egfr_ckd_epi_2021", {"cvd", "stage4_ckm"}),
    ("bmi_x_fasting_glucose", "bmi", "fasting_glucose", None),
    ("sbp_x_tc", "sbp_mean", "total_cholesterol", None),
    ("age_x_sbp", "age", "sbp_mean", None),
    ("smoking_x_tc", "smoking_current", "total_cholesterol", None),
]


def add_interaction_columns(
    X: pd.DataFrame,
    outcome: str,
) -> pd.DataFrame:
    """Append product interaction columns to imputed feature matrix."""
    out = X.copy()
    for name, a, b, outcomes in INTERACTION_SPECS:
        if outcomes is not None and outcome not in outcomes:
            continue
        if a not in out.columns or b not in out.columns:
            continue
        out[name] = out[a].astype(float) * out[b].astype(float)
    return out


def interaction_column_names(outcome: str) -> list[str]:
    names = []
    for name, _, _, outcomes in INTERACTION_SPECS:
        if outcomes is not None and outcome not in outcomes:
            continue
        names.append(name)
    return names
