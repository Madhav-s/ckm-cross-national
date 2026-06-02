"""Fix 1: native vs harmonized XGBoost comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from hash_guard import assert_unchanged  # noqa: E402
from metrics_v3 import binary_metrics, calibration_stats, extended_ordinal_metrics  # noqa: E402
from paths import CKD_EXCLUDE, CVD_EXCLUDE, OUT_V3  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import fit_predict_ordinal  # noqa: E402
from v3_feature_sets import build_feature_sets_v3, features_for_cohort  # noqa: E402
from v3_log import log_step  # noqa: E402


def _binary_feats(base: list[str], outcome: str) -> list[str]:
    ex = CKD_EXCLUDE if outcome == "lab_suggestive_ckd" else CVD_EXCLUDE
    return [f for f in base if f not in ex]


def _run_binary(sub, feats, train_idx, test_idx):
    rows = []
    for outcome in ("lab_suggestive_ckd", "cvd_harmonized_3item"):
        f = _binary_feats(feats, outcome)
        y = sub[outcome].astype(int).to_numpy()
        prep = FeaturePreparer(f).fit(sub.iloc[train_idx])
        lr = LogisticRegression(max_iter=2000, C=1.0)
        lr.fit(prep.transform(sub.iloc[train_idx]), y[train_idx])
        prob = lr.predict_proba(prep.transform(sub.iloc[test_idx]))[:, 1]
        met = binary_metrics(y[test_idx], prob, threshold=0.5)
        ic, sl = calibration_stats(y[test_idx], prob)
        rows.append(
            {
                "outcome": outcome,
                "auroc": met["auroc"],
                "auprc": met["auprc"],
                "brier": met["brier"],
                "cal_intercept": ic,
                "cal_slope": sl,
            }
        )
    return rows


def main() -> int:
    build_feature_sets_v3()
    nhanes = load_cohort("NHANES")
    knhanes = load_cohort("KNHANES")
    rows = []

    for cohort, df in (("NHANES", nhanes), ("KNHANES", knhanes)):
        sub = df[df["ckm_stage"].notna()].reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        for model_class in ("harmonized", "native"):
            feats = features_for_cohort(model_class, cohort)
            _, prep, pred, _, _, y_test = fit_predict_ordinal(sub, feats, train_idx, test_idx)
            omet = extended_ordinal_metrics(y_test, pred)
            bmet = _run_binary(sub, feats, train_idx, test_idx)
            ckd = next(x for x in bmet if x["outcome"] == "lab_suggestive_ckd")
            cvd = next(x for x in bmet if x["outcome"] == "cvd_harmonized_3item")
            rows.append(
                {
                    "cohort": cohort,
                    "model_class": model_class,
                    "n_features": prep.n_features_out,
                    "n_features_base": len(feats),
                    "AUROC_ckd": ckd["auroc"],
                    "AUROC_cvd": cvd["auroc"],
                    "AUPRC_ckd": ckd["auprc"],
                    "AUPRC_cvd": cvd["auprc"],
                    "QWK": omet["qwk"],
                    "MAE_stage": omet["mae"],
                    "plus_minus_1_acc": omet["within_one_accuracy"],
                    "brier_ckd": ckd["brier"],
                    "cal_slope": np.nanmean([ckd["cal_slope"], cvd["cal_slope"]]),
                    "cal_intercept": np.nanmean([ckd["cal_intercept"], cvd["cal_intercept"]]),
                }
            )

    out = OUT_V3 / "native_vs_harmonized.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    nhanes_h = [r for r in rows if r["cohort"] == "NHANES" and r["model_class"] == "harmonized"][0]
    if abs(nhanes_h["QWK"] - 0.4732) > 0.005:
        print(f"GATE FAIL: harmonized QWK {nhanes_h['QWK']}")
        return 1

    ok, _ = assert_unchanged()
    log_step("fix1_native_vs_harmonized", {"rows": rows, "hash_pass": ok})
    if not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
