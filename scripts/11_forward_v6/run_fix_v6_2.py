"""Fix v6.2 — KNHANES cross-national transport (4-class)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6 import hash_file_before_write, print_checkpoint  # noqa: E402
from ordinal_v6 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_baseline_xgb,
    knhanes_cal_eval_split,
    load_analytic,
    load_thresholds,
    predict_from_artifact,
    recalibrate_cumulative_platt,
)
from paths_v6 import OUT_TRANSPORT  # noqa: E402

STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"


def main() -> int:
    print("Fix v6.2 — CROSS-NATIONAL TRANSPORT (4-class, UACR subset)")
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES", uacr_subset=True)
    train_idx, _ = cohort_indices("NHANES", nhanes)
    _, test_idx = cohort_indices("KNHANES", knhanes)

    thresholds = load_thresholds()
    art = fit_baseline_xgb(nhanes, train_idx, tune_thr=False, thresholds=thresholds)

    pred_strict, cum_strict, _ = predict_from_artifact(art, knhanes, test_idx)
    y_te = knhanes.iloc[test_idx]["ckm_stage_4class"].astype(int).to_numpy()

    strict_row = eval_ordinal_row(
        y_te,
        pred_strict,
        cum_strict,
        cohort="KNHANES",
        evaluation="transport_strict",
        model_kind="xgboost_baseline",
    )

    cal_idx, eval_idx = knhanes_cal_eval_split(y_te)
    pred_cal, cum_cal = recalibrate_cumulative_platt(
        y_te[cal_idx], cum_strict[cal_idx], cum_strict[eval_idx], thresholds
    )
    recal_row = eval_ordinal_row(
        y_te[eval_idx],
        pred_cal,
        cum_cal,
        cohort="KNHANES",
        evaluation="transport_recalibrated",
        model_kind="xgboost_baseline",
        recalibration="platt",
    )

    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    touched = [STRICT_CSV, RECAL_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([strict_row]).to_csv(STRICT_CSV, index=False)
    pd.DataFrame([recal_row]).to_csv(RECAL_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = pd.DataFrame(
        [
            {"evaluation": "strict", "qwk": strict_row["qwk"], "auroc_ge2": strict_row.get("auroc_ge2")},
            {"evaluation": "recalibrated", "qwk": recal_row["qwk"], "auroc_ge2": recal_row.get("auroc_ge2")},
        ]
    )

    print_checkpoint(
        "v6.2",
        touched,
        hb,
        ha,
        summary,
        True,
        f"KNHANES UACR subset N={len(knhanes)}; Platt cal holdout seed=bootstrap_seed=20260532",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
