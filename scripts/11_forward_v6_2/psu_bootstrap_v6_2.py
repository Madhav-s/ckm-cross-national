"""PSU-with-replacement bootstrap for ordinal QWK (NHANES survey design)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def psu_bootstrap_qwk(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    psu: pd.Series,
    *,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float, int]:
    """Resample PSUs with replacement; return point QWK, 2.5%, 97.5%, n_successful_boots."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    psu_vals = psu.reset_index(drop=True)
    unique_psu = psu_vals.dropna().unique()
    if len(unique_psu) < 2:
        return np.nan, np.nan, np.nan, 0

    rng = np.random.default_rng(seed)
    qwks: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_psu, size=len(unique_psu), replace=True)
        idx = np.concatenate([np.where(psu_vals.values == u)[0] for u in sampled])
        yb, pb = yt[idx], yp[idx]
        if len(np.unique(yb)) < 2:
            continue
        qwks.append(cohen_kappa_score(yb, pb, weights="quadratic"))

    if not qwks:
        point = float(cohen_kappa_score(yt, yp, weights="quadratic"))
        return point, np.nan, np.nan, 0

    arr = np.array(qwks)
    point = float(cohen_kappa_score(yt, yp, weights="quadratic"))
    return point, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), len(qwks)
