"""Fix v4.4 — KNHANES cross-national transport."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from albuminuria_v4 import (  # noqa: E402
    analytic_frame,
    cohort_with_valid_indices,
    eval_row,
    fit_model,
    isotonic_apply,
    isotonic_fit,
    knhanes_cal_eval_split,
    load_thresholds,
    load_v4_processed,
    platt_apply,
    platt_fit,
    predict_proba,
    valid_albuminuria_mask,
)
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v4 import load_feature_set_v4  # noqa: E402
from paths_v4 import LABEL_COL, OUT_TRANSPORT  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402

STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"


def main() -> int:
    print("Fix v4.4 — CROSS-NATIONAL TRANSPORT (KNHANES)")
    nhanes, train_idx, _ = cohort_with_valid_indices("NHANES")
    knhanes_full = load_v4_processed("KNHANES").reset_index(drop=True)
    kn_mask = valid_albuminuria_mask(knhanes_full).to_numpy()
    kn_idx = np.where(kn_mask)[0]
    knhanes = knhanes_full.iloc[kn_idx].reset_index(drop=True)

    features = load_feature_set_v4()
    thresholds = load_thresholds()

    y_nh_tr = nhanes.iloc[train_idx][LABEL_COL].astype(int).to_numpy()
    prep = FeaturePreparer(features).fit(nhanes.iloc[train_idx])
    X_nh_tr = prep.transform(nhanes.iloc[train_idx])

    y_kn = knhanes[LABEL_COL].astype(int).to_numpy()
    X_kn = prep.transform(knhanes)

    strict_rows = []
    recal_rows = []
    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)

    for model_kind in ("logistic_regression", "xgboost"):
        thr = thresholds[model_kind]
        model = fit_model(X_nh_tr, y_nh_tr, model_kind)
        prob_kn = predict_proba(model, X_kn)

        strict_rows.append(
            eval_row(
                y_kn,
                prob_kn,
                thr,
                cohort="KNHANES",
                evaluation="transport_strict",
                model=model_kind,
            )
        )

        platt = platt_fit(y_kn[cal_idx], prob_kn[cal_idx])
        prob_eval_platt = platt_apply(platt, prob_kn[eval_idx])
        recal_rows.append(
            eval_row(
                y_kn[eval_idx],
                prob_eval_platt,
                thr,
                cohort="KNHANES",
                evaluation="transport_recalibrated",
                model=model_kind,
                recalibration="platt",
            )
        )

        iso = isotonic_fit(y_kn[cal_idx], prob_kn[cal_idx])
        prob_eval_iso = isotonic_apply(iso, prob_kn[eval_idx])
        recal_rows.append(
            eval_row(
                y_kn[eval_idx],
                prob_eval_iso,
                thr,
                cohort="KNHANES",
                evaluation="transport_recalibrated",
                model=model_kind,
                recalibration="isotonic",
            )
        )

    strict_df = pd.DataFrame(strict_rows)
    recal_df = pd.DataFrame(recal_rows)
    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    touched = [STRICT_CSV, RECAL_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    strict_df.to_csv(STRICT_CSV, index=False)
    recal_df.to_csv(RECAL_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = strict_df[["model", "auroc", "auprc", "f1", "calibration_intercept", "calibration_slope"]]

    print_checkpoint(
        "v4.4",
        touched,
        hb,
        ha,
        summary,
        True,
        "Strict + recalibrated transport metrics written",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
