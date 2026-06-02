"""Unified evaluation for v3 checkpoint runners."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    cohort: str,
    label: str = "",
    stages: list[int] | None = None,
) -> dict:
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    stages = stages or sorted(set(yt) | set(yp))
    sp, _ = spearmanr(yt, yp)
    kt, _ = kendalltau(yt, yp, variant="b")
    cm = confusion_matrix(yt, yp, labels=stages)
    report = classification_report(yt, yp, labels=stages, output_dict=True, zero_division=0)
    recalls = {int(s): report[str(s)]["recall"] for s in stages if str(s) in report}
    row = {
        "cohort": cohort,
        "label": label,
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
        "within_one_accuracy": float((np.abs(yt - yp) <= 1).mean()),
        "spearman_rho": float(sp) if np.isfinite(sp) else np.nan,
        "kendall_tau_b": float(kt) if np.isfinite(kt) else np.nan,
        "exact_accuracy": float((yt == yp).mean()),
        "two_stage_error_rate": float((np.abs(yt - yp) == 2).mean()),
        "pct_pred_stage2": float((yp == 2).mean()) if 2 in stages else np.nan,
        "recall_stage3": recalls.get(3, np.nan),
        "n_test": len(yt),
    }
    for s in stages:
        row[f"recall_stage{s}"] = recalls.get(s, np.nan)
    row["_confusion"] = cm
    row["_recalls"] = recalls
    return row


def metrics_to_dataframe(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
