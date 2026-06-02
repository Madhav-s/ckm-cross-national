"""Fix v5.2 — NHANES internal training and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from cardio_metabolic_v5 import (  # noqa: E402
    LABEL_COL,
    boosting_rounds,
    cohort_with_valid_indices,
    eval_row,
    fit_xgb,
    oof_f1_threshold,
    predict_proba,
    save_threshold,
    threshold_sweep_rows,
)
from checkpoint_v5 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v5 import load_feature_set_v5  # noqa: E402
from paths_v5 import OUT_INTERNAL  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from seeds_v5 import load_seeds_v5  # noqa: E402

METRICS_CSV = OUT_INTERNAL / "metrics.csv"
SWEEP_CSV = OUT_INTERNAL / "threshold_sweep.csv"
THRESHOLD_JSON = OUT_INTERNAL / "threshold.json"


def main() -> int:
    print("Fix v5.2 — INTERNAL NHANES TRAINING AND EVALUATION")
    seeds = load_seeds_v5()
    print(
        "XGBoost hyperparameters: objective=binary:logistic, n_estimators=200, "
        f"learning_rate=0.05, random_state={seeds['ordinal_model_seed']}, eval_metric=logloss"
    )

    features = load_feature_set_v5()
    full, train_idx, test_idx = cohort_with_valid_indices("NHANES")

    y_tr = full.iloc[train_idx][LABEL_COL].astype(int).to_numpy()
    y_te = full.iloc[test_idx][LABEL_COL].astype(int).to_numpy()

    prep = FeaturePreparer(features).fit(full.iloc[train_idx])
    X_tr = prep.transform(full.iloc[train_idx])
    X_te = prep.transform(full.iloc[test_idx])

    thr, oof = oof_f1_threshold(X_tr, y_tr)
    print(f"Locked OOF F1-optimal threshold: {thr:.6f}")

    model = fit_xgb(X_tr, y_tr)
    n_rounds = boosting_rounds(model)
    print(f"Boosting rounds run: {n_rounds}")

    prob_te = predict_proba(model, X_te)
    row = eval_row(y_te, prob_te, thr, cohort="NHANES", evaluation="internal")
    sweep = pd.DataFrame(
        threshold_sweep_rows(y_te, prob_te, cohort="NHANES", evaluation="internal", locked_threshold=thr)
    )

    save_threshold(thr)
    metrics_df = pd.DataFrame([row])
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)

    touched = [METRICS_CSV, SWEEP_CSV, THRESHOLD_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    metrics_df.to_csv(METRICS_CSV, index=False)
    sweep.to_csv(SWEEP_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    f1 = row["f1"]
    gate_pass = f1 >= 0.60
    gate_detail = f"NHANES test F1={f1:.4f} at locked threshold (gate >= 0.60)"

    print_checkpoint(
        "v5.2",
        touched,
        hb,
        ha,
        metrics_df[
            [
                "auroc",
                "auprc",
                "f1",
                "sensitivity",
                "specificity",
                "precision",
                "brier",
                "calibration_intercept",
                "calibration_slope",
            ]
        ],
        gate_pass,
        gate_detail,
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
