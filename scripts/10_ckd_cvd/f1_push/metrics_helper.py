"""Bootstrap metrics and primary LR baseline loading."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from f1_threshold_utils import f1_optimal_threshold  # noqa: E402
from metrics_utils import bootstrap_confusion_cis, bootstrap_probabilistic_cis  # noqa: E402
from phase4_runner import _weights  # noqa: E402

from f1_push.constants import F1_WIN_DELTA, AUROC_MAX_DROP, N_BOOT, SEED  # noqa: E402


def load_primary_lr_row(cohort: str, outcome: str, metric: str) -> dict[str, float]:
    path = ROOT / f"outputs/ckd_cvd/threshold_metrics_{outcome}_{cohort}.csv"
    df = pd.read_csv(path)
    if metric in ("auroc", "auprc", "brier"):
        row = df[
            (df["model"] == "logistic_regression")
            & (df["weight_spec"] == "unweighted")
            & (df["threshold_type"] == "probabilistic")
            & (df["metric"] == metric)
        ].iloc[0]
    else:
        row = df[
            (df["model"] == "logistic_regression")
            & (df["weight_spec"] == "unweighted")
            & (df["threshold_type"] == "f1_optimal")
            & (df["metric"] == metric)
        ].iloc[0]
    return {
        "point": float(row["point_estimate"]),
        "ci_lower": float(row["ci_lower"]) if pd.notna(row.get("ci_lower")) else np.nan,
        "ci_upper": float(row["ci_upper"]) if pd.notna(row.get("ci_upper")) else np.nan,
    }


def evaluate_probs(
    y_train: np.ndarray,
    p_train: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    *,
    cfg,
    df,
    test_idx: np.ndarray,
    threshold: float | None = None,
    threshold_type: str = "f1_optimal",
) -> dict[str, Any]:
    """Probabilistic + threshold metrics with naive_weighted bootstrap on test."""
    sw_test = _weights(cfg, df, test_idx, weighted=True)
    if threshold is None:
        tval, _ = f1_optimal_threshold(y_train, p_train, sample_weight=None)
        threshold_type = "f1_optimal"
    else:
        tval = float(threshold)

    prob_cis = bootstrap_probabilistic_cis(
        y_test, p_test, n_boot=N_BOOT, seed=SEED, sample_weight=sw_test
    )
    conf_cis = bootstrap_confusion_cis(
        y_test, p_test, tval, n_boot=N_BOOT, seed=SEED, sample_weight=sw_test
    )

    out: dict[str, Any] = {
        "threshold_type": threshold_type,
        "threshold_value": tval,
    }
    for k, (pt, lo, hi) in prob_cis.items():
        out[f"{k}"] = pt
        out[f"{k}_ci_lower"] = lo
        out[f"{k}_ci_upper"] = hi
    for k, (pt, lo, hi) in conf_cis.items():
        if k in ("tp", "fp", "tn", "fn"):
            out[k] = pt
        else:
            out[f"{k}"] = pt
            out[f"{k}_ci_lower"] = lo
            out[f"{k}_ci_upper"] = hi
    return out


def metrics_to_rows(
    cohort: str,
    outcome: str,
    strategy: str,
    m: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    base = {"cohort": cohort, "outcome": outcome, "strategy": strategy, "weight_spec": "unweighted"}
    if extra:
        base.update(extra)
    rows = []
    for metric in [
        "auroc",
        "auprc",
        "f1",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
    ]:
        if metric not in m:
            continue
        rows.append(
            {
                **base,
                "metric": metric,
                "point_estimate": m[metric],
                "ci_lower": m.get(f"{metric}_ci_lower", np.nan),
                "ci_upper": m.get(f"{metric}_ci_upper", np.nan),
                "threshold_type": m.get("threshold_type", ""),
                "threshold_value": m.get("threshold_value", np.nan),
            }
        )
    return rows


def assess_win(cohort: str, outcome: str, strategy: str, f1: float, auroc: float) -> dict[str, Any]:
    prim_f1 = load_primary_lr_row(cohort, outcome, "f1")
    prim_auroc = load_primary_lr_row(cohort, outcome, "auroc")
    delta_f1 = f1 - prim_f1["point"]
    delta_auroc = auroc - prim_auroc["point"]
    outside_ci = f1 > prim_f1["ci_upper"] if pd.notna(prim_f1["ci_upper"]) else False
    works = (
        delta_f1 >= F1_WIN_DELTA
        and delta_auroc >= -AUROC_MAX_DROP
        and outside_ci
    )
    return {
        "primary_f1": prim_f1["point"],
        "primary_f1_ci_lower": prim_f1["ci_lower"],
        "primary_f1_ci_upper": prim_f1["ci_upper"],
        "primary_auroc": prim_auroc["point"],
        "delta_f1": delta_f1,
        "delta_auroc": delta_auroc,
        "f1_outside_primary_ci": outside_ci,
        "strategy_works": works,
    }
