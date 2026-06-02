"""Forward v6.2 ordinal subgroup metrics with paired-bootstrap p-values and BH-FDR."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v5"))

from cardio_metabolic_v5 import merge_self_report_diabetes  # noqa: E402

STAGES = [0, 1, 2, 3]
N_BOOT_SUB = 1000
MIN_SUBGROUP_N = 30


def _age_tercile(age: pd.Series) -> pd.Series:
    q1, q2 = age.quantile([1 / 3, 2 / 3])
    out = pd.Series(index=age.index, dtype="object")
    out[age < q1] = f"<{q1:.0f}"
    out[(age >= q1) & (age < q2)] = f"{q1:.0f}-{q2:.0f}"
    out[age >= q2] = f">={q2:.0f}"
    return out


def build_stratifiers(df: pd.DataFrame, cohort: str) -> dict[str, pd.Series]:
    sr_dm = merge_self_report_diabetes(df, cohort)
    diabetes = sr_dm.map({1.0: "yes", 0.0: "no"})
    sex = pd.to_numeric(df["sex"], errors="coerce").map({0: "female", 1: "male"})
    age = pd.to_numeric(df["age"], errors="coerce")
    htn_sr = pd.to_numeric(df.get("has_hypertension"), errors="coerce").fillna(0) == 1
    htn_med = pd.to_numeric(df.get("on_antihypertensive"), errors="coerce").fillna(0) == 1
    hypertension = (htn_sr | htn_med).map({True: "yes", False: "no"})
    return {
        "diabetes_status": diabetes,
        "sex": sex,
        "age_tercile": _age_tercile(age),
        "hypertension_status": hypertension,
    }


def _qwk(y: np.ndarray, p: np.ndarray) -> float:
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def _within_one(y: np.ndarray, p: np.ndarray) -> float:
    return float((np.abs(y.astype(int) - p.astype(int)) <= 1).mean())


def _recall_stage(k: int) -> Callable[[np.ndarray, np.ndarray], float]:
    def fn(y: np.ndarray, p: np.ndarray) -> float:
        rep = classification_report(
            y.astype(int), p.astype(int), labels=STAGES, output_dict=True, zero_division=0
        )
        return float(rep.get(str(k), {}).get("recall", np.nan))

    return fn


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = y.astype(int)
    pred = pred.astype(int)
    rep = classification_report(y, pred, labels=STAGES, output_dict=True, zero_division=0)
    out = {
        "qwk": _qwk(y, pred),
        "within_one_accuracy": _within_one(y, pred),
    }
    for s in STAGES:
        out[f"recall_stage{s}"] = float(rep.get(str(s), {}).get("recall", np.nan))
    return out


def paired_delta_metric(
    y: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    seed: int,
    n_boot: int = N_BOOT_SUB,
) -> tuple[float, float, float, float]:
    """Paired bootstrap: metric(subgroup) - metric(overall) on same resamples."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    m = np.asarray(mask).astype(bool)
    n = len(y)
    if m.sum() < MIN_SUBGROUP_N or len(np.unique(y[m])) < 2:
        return np.nan, np.nan, np.nan, np.nan

    def _delta(idx: np.ndarray) -> float:
        y_b, p_b = y[idx], pred[idx]
        m_b = m[idx]
        if m_b.sum() < 10 or len(np.unique(y_b)) < 2 or len(np.unique(y_b[m_b])) < 2:
            return np.nan
        return float(metric_fn(y_b[m_b], p_b[m_b]) - metric_fn(y_b, p_b))

    point = _delta(np.arange(n))
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d = _delta(idx)
        if np.isfinite(d):
            boots.append(d)
    if not boots:
        return point, np.nan, np.nan, np.nan
    arr = np.array(boots)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    p_two = float(2 * min((arr >= 0).mean(), (arr <= 0).mean()))
    return point, lo, hi, p_two


def bh_fdr(pvals: np.ndarray, q: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    from statsmodels.stats.multitest import multipletests

    valid = np.isfinite(pvals)
    qvals = np.full_like(pvals, np.nan, dtype=float)
    reject = np.zeros_like(pvals, dtype=bool)
    if valid.sum() == 0:
        return reject, qvals
    rej_v, q_v, _, _ = multipletests(pvals[valid], alpha=q, method="fdr_bh")
    qvals[valid] = q_v
    reject[valid] = rej_v
    return reject, qvals
