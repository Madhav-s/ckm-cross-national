"""Fix v5.3 — KNHANES cross-national transport."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from cardio_metabolic_v5 import (  # noqa: E402
    LABEL_COL,
    cohort_with_valid_indices,
    eval_row,
    fit_xgb,
    knhanes_cal_eval_split,
    load_threshold,
    load_v5_processed,
    platt_apply,
    platt_fit,
    predict_proba,
    valid_uacr_mask,
)
from checkpoint_v5 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v5 import load_feature_set_v5  # noqa: E402
from paths_v5 import OUT_TRANSPORT  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402

STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"


def main() -> int:
    print("Fix v5.3 — CROSS-NATIONAL TRANSPORT (KNHANES, UACR subset)")
    nhanes, train_idx, _ = cohort_with_valid_indices("NHANES")
    knhanes_full = load_v5_processed("KNHANES").reset_index(drop=True)
    kn_mask = valid_uacr_mask(knhanes_full).to_numpy()
    kn_idx = np.where(kn_mask)[0]
    knhanes = knhanes_full.iloc[kn_idx].reset_index(drop=True)

    features = load_feature_set_v5()
    thr = load_threshold()

    y_nh_tr = nhanes.iloc[train_idx][LABEL_COL].astype(int).to_numpy()
    prep = FeaturePreparer(features).fit(nhanes.iloc[train_idx])
    X_nh_tr = prep.transform(nhanes.iloc[train_idx])

    y_kn = knhanes[LABEL_COL].astype(int).to_numpy()
    X_kn = prep.transform(knhanes)

    model = fit_xgb(X_nh_tr, y_nh_tr)
    prob_kn = predict_proba(model, X_kn)

    strict_row = eval_row(
        y_kn,
        prob_kn,
        thr,
        cohort="KNHANES",
        evaluation="transport_strict",
        bootstrap_metrics=(),
    )

    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    platt = platt_fit(y_kn[cal_idx], prob_kn[cal_idx])
    prob_eval = platt_apply(platt, prob_kn[eval_idx])
    recal_row = eval_row(
        y_kn[eval_idx],
        prob_eval,
        thr,
        cohort="KNHANES",
        evaluation="transport_recalibrated",
        recalibration="platt",
        bootstrap_metrics=(),
    )

    strict_df = pd.DataFrame([strict_row])
    recal_df = pd.DataFrame([recal_row])
    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)

    touched = [STRICT_CSV, RECAL_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    strict_df.to_csv(STRICT_CSV, index=False)
    recal_df.to_csv(RECAL_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = pd.concat(
        [
            strict_df[["evaluation", "auroc", "auprc", "f1", "calibration_intercept", "calibration_slope"]],
            recal_df[["evaluation", "auroc", "auprc", "f1", "calibration_intercept", "calibration_slope"]],
        ],
        ignore_index=True,
    )

    print_checkpoint(
        "v5.3",
        touched,
        hb,
        ha,
        summary,
        True,
        f"Strict + Platt recalibrated transport (cal holdout seed=bootstrap_seed=20260532)",
        [f"KNHANES UACR-complete N={len(knhanes)}"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
