"""Fix v6.1.4 — KNHANES cross-national transport (strict + Platt)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from ordinal_v6_1 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    fit_lightgbm,
    fit_tuned_xgb,
    knhanes_cal_eval_split,
    load_analytic,
    load_best_model_kind,
    load_tuned_config,
    predict_cumulative,
    predict_ensemble,
    recalibrate_cumulative_platt,
)
from paths_v6_1 import LABEL_4, OUT_INTERNAL, OUT_TRANSPORT  # noqa: E402

STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"


def _fit_best(nhanes: pd.DataFrame, train_idx, model_kind: str):
    cfg = load_tuned_config()
    if model_kind == "ensemble_xgb_lgb":
        return fit_ensemble(nhanes, train_idx)
    if model_kind == "lightgbm":
        return fit_lightgbm(nhanes, train_idx, alpha=cfg["alpha"], thresholds=cfg["thresholds"])
    return fit_tuned_xgb(nhanes, train_idx, tune=False)


def _predict_best(art, df, idx, model_kind: str):
    if model_kind == "ensemble_xgb_lgb":
        pred, cum = predict_ensemble(art, df, idx)
        return pred, cum
    pred, cum, _ = predict_cumulative(art, df, idx)
    return pred, cum


def main() -> int:
    print("Fix v6.1.4 — CROSS-NATIONAL TRANSPORT")
    model_kind = load_best_model_kind()
    print(f"Best model from v6.1.3: {model_kind}")
    cfg = load_tuned_config()
    thresholds = cfg["thresholds"]

    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES", uacr_subset=True)
    train_idx, _ = cohort_indices("NHANES", nhanes)
    _, test_idx = cohort_indices("KNHANES", knhanes)

    art = _fit_best(nhanes, train_idx, model_kind)
    pred_strict, cum_strict = _predict_best(art, knhanes, test_idx, model_kind)
    y_te = knhanes.iloc[test_idx][LABEL_4].astype(int).to_numpy()

    strict_row = eval_ordinal_row(
        y_te,
        pred_strict,
        cum_strict,
        cohort="KNHANES",
        evaluation="transport_strict",
        model_kind=model_kind,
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
        model_kind=model_kind,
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
            {"evaluation": "strict", "qwk": strict_row["qwk"], "model": model_kind},
            {"evaluation": "recalibrated", "qwk": recal_row["qwk"], "model": model_kind},
        ]
    )
    print_checkpoint(
        "v6.1.4",
        touched,
        hb,
        ha,
        summary,
        True,
        f"KNHANES UACR subset N={len(knhanes)}; Platt cal holdout seed=bootstrap_seed",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
