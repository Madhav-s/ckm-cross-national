"""Forward v2 metric stack."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def prevalence(y: np.ndarray) -> float:
    y = np.asarray(y)
    return float(np.nanmean(y))


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) else np.nan
    return {
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        "auprc": float(average_precision_score(y, p)) if y.sum() else np.nan,
        "prevalence": prevalence(y),
        "brier": float(brier_score_loss(y, p)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "f1": float(f1),
        "threshold": float(threshold),
    }


def calibration_stats(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=500)
    lr.fit(logit, y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def threshold_at_sensitivity(
    y_true: np.ndarray, y_prob: np.ndarray, target_sens: float = 0.80
) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target_sens)[0]
    if len(ok) == 0:
        return 0.5
    return float(thr[ok[0]])


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    return {
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
        "mae": float(np.mean(np.abs(yt - yp))),
        "exact_accuracy": float((yt == yp).mean()),
        "within_one_accuracy": float((np.abs(yt - yp) <= 1).mean()),
    }


def net_benefit(y_true: np.ndarray, y_prob: np.ndarray, pt: float) -> float:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_prob) >= pt).astype(int)
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    n = len(y)
    if n == 0 or pt >= 1:
        return np.nan
    return (tp / n) - (fp / n) * (pt / (1 - pt))


def bootstrap_ci(
    values: list[float],
    *,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(arr)), float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2))
