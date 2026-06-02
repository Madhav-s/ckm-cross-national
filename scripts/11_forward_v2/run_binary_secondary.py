"""Binary secondary outcomes: lab_suggestive_ckd and cvd_harmonized_3item."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from metrics_v2 import (
    binary_metrics,
    calibration_stats,
    threshold_at_sensitivity,
    youden_threshold,
)  # noqa: E402
from paths import OUT_METRICS, OUT_MODELS, OUT_SPLITS, ROOT as PROOT
from prep_features import FeaturePreparer, lock_set_b_v2, load_set_b_v2  # noqa: E402

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


def _seeds():
    with (PROOT / "seeds.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["forward_v2"]


def _split(cohort: str):
    z = np.load(OUT_SPLITS / f"split_{cohort.lower()}_ordinal.npz")
    return z["train_idx"], z["test_idx"]


CKD_EXCLUDE = {
    "serum_creatinine", "egfr_ckd_epi_2021", "urine_albumin",
    "urine_creatinine", "uacr", "bun", "bun_creatinine_ratio",
}
CVD_EXCLUDE = {
    "self_reported_mi", "self_reported_angina", "self_reported_stroke",
    "self_reported_chd", "self_reported_hf",
    "on_antihypertensive", "on_lipid_lowering", "on_glucose_lowering",
    "on_ras_blocker", "on_statin", "prevent_10yr_total_cvd",
}


def features_for_outcome(base: list[str], outcome: str) -> list[str]:
    ex = CKD_EXCLUDE if outcome == "lab_suggestive_ckd" else CVD_EXCLUDE
    return [f for f in base if f not in ex]


def main() -> int:
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    nhanes = load_cohort("NHANES")
    knhanes = load_cohort("KNHANES")
    if not (PROOT / "outputs" / "forward_v2" / "set_b_v2_intersection_final.csv").exists():
        lock_set_b_v2(nhanes, knhanes)
    base = load_set_b_v2()
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = (nhanes if cohort == "NHANES" else knhanes).reset_index(drop=True)
        train_idx, test_idx = _split(cohort)
        for outcome in ("lab_suggestive_ckd", "cvd_harmonized_3item"):
            feats = features_for_outcome(base, outcome)
            y = df[outcome].astype(int).to_numpy()
            prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
            X_tr = prep.transform(df.iloc[train_idx])
            X_te = prep.transform(df.iloc[test_idx])
            lr = LogisticRegression(max_iter=2000, C=1.0)
            lr.fit(X_tr, y[train_idx])
            prob = lr.predict_proba(X_te)[:, 1]
            thr = youden_threshold(y[train_idx], lr.predict_proba(X_tr)[:, 1])
            thr80 = threshold_at_sensitivity(y[train_idx], lr.predict_proba(X_tr)[:, 1], 0.80)
            met = binary_metrics(y[test_idx], prob, threshold=thr)
            met80 = binary_metrics(y[test_idx], prob, threshold=thr80)
            intercept, slope = calibration_stats(y[test_idx], prob)
            met.update(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "model": "logistic_regression",
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                    "auprc_baseline": met["prevalence"],
                    "sensitivity_at_80pct_spec_threshold": thr80,
                    "sensitivity_at_80pct_spec": met80["sensitivity"],
                    "specificity_at_80pct_spec": met80["specificity"],
                }
            )
            rows.append(met)
            pd.DataFrame({"y_true": y[test_idx], "y_prob": prob}).to_csv(
                OUT_MODELS / f"binary_{cohort.lower()}_{outcome}_lr.csv", index=False
            )
    pd.DataFrame(rows).to_csv(OUT_METRICS / "binary_secondary_internal.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
