"""Forward v3 metric stack (extends v2)."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from paths import ROOT
import sys

sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
from metrics_v2 import (  # noqa: E402
    binary_metrics,
    calibration_stats,
    net_benefit,
    ordinal_metrics,
    youden_threshold,
)


def extended_ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    met = ordinal_metrics(y_true, y_pred)
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    sp, _ = spearmanr(yt, yp)
    kt, _ = kendalltau(yt, yp, variant="b")
    met["spearman_rho"] = float(sp) if np.isfinite(sp) else np.nan
    met["kendall_tau_b"] = float(kt) if np.isfinite(kt) else np.nan
    return met


def ordinal_cut_aurocs(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(float)
    out = {}
    for k in (1, 2, 3, 4):
        binary = (yt >= k).astype(int)
        if len(np.unique(binary)) < 2:
            out[f"auroc_ge{k}"] = np.nan
        else:
            out[f"auroc_ge{k}"] = float(roc_auc_score(binary, yp))
    return out
