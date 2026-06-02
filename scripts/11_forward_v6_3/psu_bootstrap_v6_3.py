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


def design_adjusted_qwk_ci(
    point: float,
    iid_lo: float,
    iid_hi: float,
    psu_lo: float,
    psu_hi: float,
    *,
    z: float = 1.96,
) -> dict:
    """Design effect from PSU vs i.i.d. bootstrap SE; inflate i.i.d. SE by sqrt(DEFF)."""
    se_iid = (iid_hi - iid_lo) / (2 * z)
    se_psu = (psu_hi - psu_lo) / (2 * z)
    var_iid = se_iid**2
    var_psu = se_psu**2
    deff = var_psu / var_iid if var_iid > 0 else 1.0
    deff = max(float(deff), 1.0)
    se_adj = se_iid * np.sqrt(deff)
    ci_lo = point - z * se_adj
    ci_hi = point + z * se_adj
    return {
        "point": point,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "se_iid": se_iid,
        "se_psu": se_psu,
        "se_adj": se_adj,
        "deff": deff,
        "var_iid": var_iid,
        "var_psu": var_psu,
    }
