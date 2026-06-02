"""Threshold metrics, DCA, and plotting utilities for Phase 6 manuscript analyses."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

METRIC_NAMES = [
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "f1",
    "balanced_accuracy",
]


def _ci_from_boots(
    point: float,
    arr: np.ndarray,
    *,
    use_bootstrap_median_point: bool,
) -> tuple[float, float, float]:
    """Percentile CI from bootstrap replicates.

    When ``use_bootstrap_median_point`` is True (survey-weighted metrics), the reported
    point estimate is the median of bootstrap replicates so point and interval refer to
    the same estimand.
    """
    if arr.size == 0:
        return point, np.nan, np.nan
    lo = float(np.quantile(arr, 0.025))
    hi = float(np.quantile(arr, 0.975))
    lo, hi = min(lo, hi), max(lo, hi)
    est = float(np.median(arr)) if use_bootstrap_median_point else point
    return est, lo, hi


def bootstrap_paired_auroc_delta_cis(
    y_true: np.ndarray,
    y_prob_baseline: np.ndarray,
    y_prob_augmented: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for AUROC(augmented) - AUROC(baseline) on the same resamples."""
    y = np.asarray(y_true).astype(int)
    p0 = np.asarray(y_prob_baseline, dtype=float)
    p1 = np.asarray(y_prob_augmented, dtype=float)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    def _delta(yt: np.ndarray, p_b: np.ndarray, p_a: np.ndarray, w: np.ndarray | None) -> float:
        return float(roc_auc_score(yt, p_a, sample_weight=w) - roc_auc_score(yt, p_b, sample_weight=w))

    full_delta = _delta(y, p0, p1, sw)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return full_delta, np.nan, np.nan

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        if sw is None:
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ]
            )
            w_b = None
        else:
            wp = sw[pos_idx] / sw[pos_idx].sum()
            wn = sw[neg_idx] / sw[neg_idx].sum()
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True, p=wp),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True, p=wn),
                ]
            )
            w_b = sw[idx]
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(_delta(y[idx], p0[idx], p1[idx], w_b))

    arr = np.array(diffs, dtype=float)
    return _ci_from_boots(full_delta, arr, use_bootstrap_median_point=sw is not None)


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y, p)
    j = tpr - fpr
    idx = int(np.argmax(j))
    t = float(thresholds[idx])
    if not np.isfinite(t):
        return 0.5
    return float(np.clip(t, 0.0, 1.0))


def confusion_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_prob) >= threshold).astype(int)
    if sample_weight is None:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / max(w.sum(), 1e-12)
        tp = float(w[(y == 1) & (pred == 1)].sum())
        fn = float(w[(y == 1) & (pred == 0)].sum())
        fp = float(w[(y == 0) & (pred == 1)].sum())
        tn = float(w[(y == 0) & (pred == 0)].sum())
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) else 0.0
    bal = 0.5 * (sens + spec)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float(bal),
    }


def bootstrap_confusion_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    n_boot: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> dict[str, tuple[float, float, float]]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    base = confusion_metrics(y, p, threshold, sample_weight=sw)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        nan = (np.nan, np.nan, np.nan)
        return {k: nan for k in METRIC_NAMES + ["tp", "fp", "tn", "fn"]}

    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {k: [] for k in METRIC_NAMES + ["tp", "fp", "tn", "fn"]}
    for _ in range(n_boot):
        if sw is None:
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ]
            )
            m = confusion_metrics(y[idx], p[idx], threshold)
        else:
            wp = sw[pos_idx] / sw[pos_idx].sum()
            wn = sw[neg_idx] / sw[neg_idx].sum()
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True, p=wp),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True, p=wn),
                ]
            )
            m = confusion_metrics(y[idx], p[idx], threshold, sample_weight=sw[idx])
        for k in boots:
            boots[k].append(m[k])

    out: dict[str, tuple[float, float, float]] = {}
    use_med = sw is not None
    for k in boots:
        arr = np.array(boots[k])
        out[k] = _ci_from_boots(base[k], arr, use_bootstrap_median_point=use_med)
    return out


def bootstrap_probabilistic_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> dict[str, tuple[float, float, float]]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    def _pm(yt: np.ndarray, yp: np.ndarray, w: np.ndarray | None) -> dict[str, float]:
        icpt, slope = _calibration_stats_w(yt, yp, w)
        return {
            "auroc": float(roc_auc_score(yt, yp, sample_weight=w)),
            "auprc": float(average_precision_score(yt, yp, sample_weight=w)),
            "brier": float(brier_score_loss(yt, yp, sample_weight=w)),
            "calibration_intercept": icpt,
            "calibration_slope": slope,
        }

    base = _pm(y, p, sw)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        nan = (np.nan, np.nan, np.nan)
        keys = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]
        return {k: nan for k in keys}

    rng = np.random.default_rng(seed)
    keys = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]
    boots: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        if sw is None:
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ]
            )
            w_b = None
        else:
            wp = sw[pos_idx] / sw[pos_idx].sum()
            wn = sw[neg_idx] / sw[neg_idx].sum()
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True, p=wp),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True, p=wn),
                ]
            )
            w_b = sw[idx]
        yt, yp = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = _pm(yt, yp, w_b)
        for k in keys:
            boots[k].append(m[k])

    out: dict[str, tuple[float, float, float]] = {}
    use_med = sw is not None
    for k in keys:
        arr = np.array(boots[k], dtype=float)
        out[k] = _ci_from_boots(base[k], arr, use_bootstrap_median_point=use_med)
    return out


def design_bootstrap_available(
    stratum: np.ndarray | None,
    psu: np.ndarray | None,
    *,
    min_psus: int = 2,
) -> bool:
    if stratum is None or psu is None:
        return False
    s = np.asarray(stratum)
    p = np.asarray(psu)
    if len(s) == 0 or np.any(pd.isna(s)) or np.any(pd.isna(p)):
        return False
    return len(np.unique(p)) >= min_psus


def psu_stratum_bootstrap_indices(
    stratum: np.ndarray,
    psu: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample PSUs within each stratum; include all individuals in selected PSUs."""
    s = np.asarray(stratum)
    p = np.asarray(psu)
    parts: list[np.ndarray] = []
    for stratum_val in np.unique(s):
        mask_s = s == stratum_val
        psus_in = np.unique(p[mask_s])
        resampled = rng.choice(psus_in, size=len(psus_in), replace=True)
        for psu_val in resampled:
            parts.append(np.flatnonzero(mask_s & (p == psu_val)))
    return np.concatenate(parts) if parts else np.arange(len(s))


def bootstrap_confusion_cis_design(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    stratum: np.ndarray,
    psu: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> tuple[dict[str, tuple[float, float, float]], str]:
    if not design_bootstrap_available(stratum, psu):
        return bootstrap_confusion_cis(
            y_true, y_prob, threshold, n_boot=n_boot, seed=seed, sample_weight=sample_weight
        ), "naive_row_stratified"

    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    base = confusion_metrics(y, p, threshold, sample_weight=sw)
    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {k: [] for k in METRIC_NAMES + ["tp", "fp", "tn", "fn"]}
    for _ in range(n_boot):
        idx = psu_stratum_bootstrap_indices(stratum, psu, rng)
        w_b = sw[idx] if sw is not None else None
        m = confusion_metrics(y[idx], p[idx], threshold, sample_weight=w_b)
        for k in boots:
            boots[k].append(m[k])

    out: dict[str, tuple[float, float, float]] = {}
    use_med = sw is not None
    for k in boots:
        arr = np.array(boots[k])
        out[k] = _ci_from_boots(base[k], arr, use_bootstrap_median_point=use_med)
    return out, "psu_within_stratum"


def bootstrap_probabilistic_cis_design(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    stratum: np.ndarray,
    psu: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> tuple[dict[str, tuple[float, float, float]], str]:
    if not design_bootstrap_available(stratum, psu):
        return bootstrap_probabilistic_cis(
            y_true, y_prob, n_boot=n_boot, seed=seed, sample_weight=sample_weight
        ), "naive_row_stratified"

    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    def _pm(yt: np.ndarray, yp: np.ndarray, w: np.ndarray | None) -> dict[str, float]:
        icpt, slope = _calibration_stats_w(yt, yp, w)
        return {
            "auroc": float(roc_auc_score(yt, yp, sample_weight=w)),
            "auprc": float(average_precision_score(yt, yp, sample_weight=w)),
            "brier": float(brier_score_loss(yt, yp, sample_weight=w)),
            "calibration_intercept": icpt,
            "calibration_slope": slope,
        }

    base = _pm(y, p, sw)
    keys = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]
    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = psu_stratum_bootstrap_indices(stratum, psu, rng)
        w_b = sw[idx] if sw is not None else None
        yt, yp = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = _pm(yt, yp, w_b)
        for k in keys:
            boots[k].append(m[k])

    out: dict[str, tuple[float, float, float]] = {}
    use_med = sw is not None
    for k in keys:
        arr = np.array(boots[k], dtype=float)
        out[k] = _ci_from_boots(base[k], arr, use_bootstrap_median_point=use_med)
    return out, "psu_within_stratum"


def _calibration_stats_w(
    y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray | None
) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    eps = 1e-6
    p = np.clip(y_prob, eps, 1 - eps)
    logit_p = np.log(p / (1 - p)).reshape(-1, 1)
    y = y_true.astype(float)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e10, solver="liblinear", max_iter=200, tol=1e-4)
    lr.fit(logit_p, y, sample_weight=sample_weight)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def metrics_to_rows(
    dataset: str,
    model: str,
    threshold_type: str,
    threshold_value: float,
    cis: dict[str, tuple[float, float, float]],
    *,
    scenario: str = "internal",
    outcome: str = "",
    weight_spec: str = "unweighted",
) -> list[dict]:
    counts = {k: cis[k][0] for k in ["tp", "fp", "tn", "fn"]}
    rows = []
    for metric in METRIC_NAMES:
        point, lo, hi = cis[metric]
        rows.append(
            {
                "dataset": dataset,
                "outcome": outcome,
                "scenario": scenario,
                "model": model,
                "weight_spec": weight_spec,
                "threshold_type": threshold_type,
                "threshold_value": threshold_value,
                "metric": metric,
                "point_estimate": point,
                "ci_lower": lo,
                "ci_upper": hi,
                "tp": counts["tp"],
                "fp": counts["fp"],
                "tn": counts["tn"],
                "fn": counts["fn"],
            }
        )
    return rows


def decision_curve_net_benefits(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    if sample_weight is None:
        w = np.ones(len(y), dtype=float) / len(y)
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / max(w.sum(), 1e-12)
    prev = float((w * y).sum())
    rows = []
    for pt in thresholds:
        pred = (p >= pt).astype(int)
        tp = float((w * ((pred == 1) & (y == 1))).sum())
        fp = float((w * ((pred == 1) & (y == 0))).sum())
        wpt = pt / (1.0 - pt)
        nb_model = tp - fp * wpt
        nb_all = prev - (1.0 - prev) * wpt
        rows.append(
            {
                "threshold_prob": float(pt),
                "net_benefit_model": float(nb_model),
                "net_benefit_all": float(nb_all),
                "net_benefit_none": 0.0,
                "n_test": len(y),
                "prevalence": prev,
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    title: str,
    path: Path,
) -> None:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    ax.set_title(f"{title}\nth={threshold:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_dca(
    df: pd.DataFrame,
    scenario: str,
    path: Path,
) -> None:
    sub = df[df["scenario"] == scenario]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        sub["threshold_prob"],
        sub["net_benefit_model"],
        label="Model",
        linewidth=2,
    )
    ax.plot(
        sub["threshold_prob"],
        sub["net_benefit_all"],
        "--",
        label="Treat all",
    )
    ax.plot(
        sub["threshold_prob"],
        [0.0] * len(sub),
        ":",
        label="Treat none",
    )
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(scenario)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def comorbidity_count(df: pd.DataFrame) -> pd.Series:
    ckd = df["kdigo_category"].fillna("low").ne("low").astype(int)
    return (
        df["has_diabetes"].fillna(0).astype(int)
        + df["has_hypertension"].fillna(0).astype(int)
        + ckd
    )
