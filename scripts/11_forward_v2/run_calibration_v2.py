"""Train-only Platt recalibration for binary secondary models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from metrics_v2 import binary_metrics, calibration_stats, youden_threshold  # noqa: E402
from paths import OUT_CALIBRATION, OUT_SPLITS
from prep_features import FeaturePreparer, load_set_b_v2  # noqa: E402
from run_binary_secondary import features_for_outcome  # noqa: E402


def platt_fit(y: np.ndarray, p: np.ndarray) -> LogisticRegression:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=500)
    lr.fit(logit, y)
    return lr


def platt_apply(cal: LogisticRegression, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return cal.predict_proba(logit)[:, 1]


def main() -> int:
    OUT_CALIBRATION.mkdir(parents=True, exist_ok=True)
    nhanes = load_cohort("NHANES").reset_index(drop=True)
    knhanes = load_cohort("KNHANES").reset_index(drop=True)
    base = load_set_b_v2()
    rows = []

    for cohort, df in (("NHANES", nhanes), ("KNHANES", knhanes)):
        z = np.load(OUT_SPLITS / f"split_{cohort.lower()}_ordinal.npz")
        train_idx, test_idx = z["train_idx"], z["test_idx"]
        for outcome in ("cvd_harmonized_3item", "lab_suggestive_ckd"):
            feats = features_for_outcome(base, outcome)
            y = df[outcome].astype(int).to_numpy()
            prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
            lr = LogisticRegression(max_iter=2000).fit(
                prep.transform(df.iloc[train_idx]), y[train_idx]
            )
            p_tr = lr.predict_proba(prep.transform(df.iloc[train_idx]))[:, 1]
            p_te = lr.predict_proba(prep.transform(df.iloc[test_idx]))[:, 1]
            cal = platt_fit(y[train_idx], p_tr)
            p_te_cal = platt_apply(cal, p_te)
            thr = youden_threshold(y[train_idx], platt_apply(cal, p_tr))
            before = binary_metrics(y[test_idx], p_te, threshold=thr)
            after = binary_metrics(y[test_idx], p_te_cal, threshold=thr)
            ic_b, sl_b = calibration_stats(y[test_idx], p_te)
            ic_a, sl_a = calibration_stats(y[test_idx], p_te_cal)
            rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "brier_before": before["brier"],
                    "brier_after": after["brier"],
                    "brier_reduction_pct": 100 * (before["brier"] - after["brier"]) / before["brier"],
                    "cal_intercept_before": ic_b,
                    "cal_slope_before": sl_b,
                    "cal_intercept_after": ic_a,
                    "cal_slope_after": sl_a,
                }
            )
            pd.DataFrame({"y_prob_raw": p_te, "y_prob_cal": p_te_cal, "y_true": y[test_idx]}).to_csv(
                OUT_CALIBRATION / f"calibrated_{cohort.lower()}_{outcome}.csv", index=False
            )

    pd.DataFrame(rows).to_csv(OUT_CALIBRATION / "calibration_summary_v2.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
