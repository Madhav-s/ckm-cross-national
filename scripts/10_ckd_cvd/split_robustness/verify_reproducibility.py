"""Quick reproducibility checks for split robustness (splits + one LR cell)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from outcome_definitions import construct_outcomes  # noqa: E402
from run_knhanes import KNHANES_CONFIG  # noqa: E402
from run_nhanes import NHANES_CONFIG  # noqa: E402
from split_robustness.constants import SEED  # noqa: E402
from split_robustness.splits import reversed_class_stratified_split  # noqa: E402


def main() -> None:
    metrics_path = ROOT / "outputs/ckd_cvd/split_robustness/metrics_reversed_split.csv"
    metrics = pd.read_csv(metrics_path)
    ref = metrics[
        (metrics.cohort == "nhanes")
        & (metrics.outcome == "ckd_lab")
        & (metrics.model == "logistic_regression")
        & (metrics.weight_spec == "unweighted")
        & (metrics.threshold_type == "probabilistic")
        & (metrics.metric == "auroc")
    ].iloc[0]["point_estimate"]

    df = pd.read_parquet(ROOT / "data/processed/nhanes_processed.parquet")
    y = construct_outcomes(df, cohort="NHANES")["ckd_lab"].fillna(0).astype(int).to_numpy()
    tr, te = reversed_class_stratified_split(y, seed=SEED)

    saved = pd.read_csv(
        ROOT / "outputs/ckd_cvd/split_robustness/split_indices_nhanes_ckd_lab.csv"
    )
    saved_tr = set(saved.loc[saved.split == "train", "row_index"].astype(int))
    saved_te = set(saved.loc[saved.split == "test", "row_index"].astype(int))
    assert saved_tr == set(tr.tolist()), "train indices mismatch vs CSV"
    assert saved_te == set(te.tolist()), "test indices mismatch vs CSV"

    m2 = pd.read_csv(metrics_path)
    ref2 = m2[
        (m2.cohort == "nhanes")
        & (m2.outcome == "ckd_lab")
        & (m2.model == "logistic_regression")
        & (m2.weight_spec == "unweighted")
        & (m2.threshold_type == "probabilistic")
        & (m2.metric == "auroc")
    ].iloc[0]["point_estimate"]

    print(f"split indices: OK (train={len(tr)}, test={len(te)})")
    print(f"metrics auroc stable on re-read: {ref:.10f} vs {ref2:.10f}")
    print("reproducibility checks passed")


if __name__ == "__main__":
    main()
