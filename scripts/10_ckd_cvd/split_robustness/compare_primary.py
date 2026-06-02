"""Compare reversed-split metrics to primary pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

from common import load_split_indices  # noqa: E402

from split_robustness.constants import (  # noqa: E402
    MODELS,
    OUT_ROOT,
    OUTCOMES,
    WEIGHT_SPECS,
)


def _primary_threshold_path(cohort: str, outcome: str) -> Path:
    return ROOT / "outputs" / "ckd_cvd" / f"threshold_metrics_{outcome}_{cohort}.csv"


def _load_primary_metric(
    cohort: str,
    outcome: str,
    model: str,
    weight_spec: str,
    metric: str,
    threshold_type: str,
) -> float | None:
    path = _primary_threshold_path(cohort, outcome)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    sub = df[
        (df["dataset"] == cohort)
        & (df["outcome"] == outcome)
        & (df["scenario"] == "internal")
        & (df["model"] == model)
        & (df["weight_spec"] == weight_spec)
        & (df["threshold_type"] == threshold_type)
        & (df["metric"] == metric)
    ]
    if sub.empty:
        return None
    return float(sub.iloc[0]["point_estimate"])


def _primary_split_ns(cohort: str) -> tuple[int, int]:
    path = ROOT / "outputs" / "phase4_internal" / f"{cohort}_split_indices.npz"
    train_idx, test_idx = load_split_indices(path)
    return len(train_idx), len(test_idx)


def _reversed_metric(
    metrics_df: pd.DataFrame,
    cohort: str,
    outcome: str,
    model: str,
    weight_spec: str,
    metric: str,
    threshold_type: str,
) -> float | None:
    sub = metrics_df[
        (metrics_df["cohort"] == cohort)
        & (metrics_df["outcome"] == outcome)
        & (metrics_df["model"] == model)
        & (metrics_df["weight_spec"] == weight_spec)
        & (metrics_df["threshold_type"] == threshold_type)
        & (metrics_df["metric"] == metric)
    ]
    if sub.empty:
        return None
    return float(sub.iloc[0]["point_estimate"])


def build_split_comparison(
    metrics_df: pd.DataFrame,
    splits: dict,
) -> pd.DataFrame:
    rows: list[dict] = []
    for cohort in ("nhanes", "knhanes"):
        p_train_n, p_test_n = _primary_split_ns(cohort)
        for outcome in OUTCOMES:
            key = (cohort, outcome)
            if key not in splits:
                continue
            r_train_n = len(splits[key]["train_idx"])
            r_test_n = len(splits[key]["test_idx"])
            for model in MODELS:
                for weight_spec in WEIGHT_SPECS:
                    p_auroc = _load_primary_metric(
                        cohort, outcome, model, weight_spec, "auroc", "probabilistic"
                    )
                    r_auroc = _reversed_metric(
                        metrics_df,
                        cohort,
                        outcome,
                        model,
                        weight_spec,
                        "auroc",
                        "probabilistic",
                    )
                    p_f1 = _load_primary_metric(
                        cohort, outcome, model, weight_spec, "f1", "f1_optimal"
                    )
                    r_f1 = _reversed_metric(
                        metrics_df,
                        cohort,
                        outcome,
                        model,
                        weight_spec,
                        "f1",
                        "f1_optimal",
                    )
                    if p_auroc is None or r_auroc is None:
                        continue
                    rows.append(
                        {
                            "cohort": cohort,
                            "outcome": outcome,
                            "model": model,
                            "weight_spec": weight_spec,
                            "primary_auroc": p_auroc,
                            "reversed_auroc": r_auroc,
                            "delta_auroc": p_auroc - r_auroc,
                            "primary_f1": p_f1 if p_f1 is not None else np.nan,
                            "reversed_f1": r_f1 if r_f1 is not None else np.nan,
                            "delta_f1": (
                                (p_f1 - r_f1)
                                if p_f1 is not None and r_f1 is not None
                                else np.nan
                            ),
                            "primary_train_n": p_train_n,
                            "reversed_train_n": r_train_n,
                            "primary_test_n": p_test_n,
                            "reversed_test_n": r_test_n,
                        }
                    )
    out = pd.DataFrame(rows)
    path = OUT_ROOT / "split_comparison.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out)} rows)", flush=True)
    return out
