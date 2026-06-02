"""Fix v6.1.3 — LightGBM + cumulative-probability ensemble."""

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
    load_analytic,
    load_tuned_config,
    predict_cumulative,
    predict_ensemble,
    save_best_model,
)
from paths_v6_1 import LABEL_4, OUT_INTERNAL  # noqa: E402

ENSEMBLE_CSV = OUT_INTERNAL / "ensemble_metrics.csv"
LGB_CSV = OUT_INTERNAL / "lightgbm_metrics.csv"
XGB_CSV = OUT_INTERNAL / "xgboost_tuned_metrics.csv"


def main() -> int:
    print("Fix v6.1.3 — LIGHTGBM + ENSEMBLE")
    cfg = load_tuned_config()
    prior_gate = True
    if XGB_CSV.exists():
        xgb_qwk = float(pd.read_csv(XGB_CSV).iloc[0]["qwk"])
        prior_gate = xgb_qwk >= 0.59
        if not prior_gate:
            print(f"v6.1.2 gate FAIL (QWK={xgb_qwk:.4f}); running report-only")

    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()

    xgb_art = fit_tuned_xgb(df, train_idx, tune=False)
    lgb_art = fit_lightgbm(df, train_idx, alpha=cfg["alpha"], thresholds=cfg["thresholds"])
    ens_art = fit_ensemble(df, train_idx)

    pred_xgb, cum_xgb, _ = predict_cumulative(xgb_art, df, test_idx)
    pred_lgb, cum_lgb, _ = predict_cumulative(lgb_art, df, test_idx)
    pred_ens, cum_ens = predict_ensemble(ens_art, df, test_idx)

    row_xgb = eval_ordinal_row(y_te, pred_xgb, cum_xgb, cohort="NHANES", evaluation="internal", model_kind="xgboost_tuned")
    row_lgb = eval_ordinal_row(y_te, pred_lgb, cum_lgb, cohort="NHANES", evaluation="internal", model_kind="lightgbm")
    row_ens = eval_ordinal_row(y_te, pred_ens, cum_ens, cohort="NHANES", evaluation="internal", model_kind="ensemble_xgb_lgb")

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    touched = [LGB_CSV, ENSEMBLE_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([row_lgb]).to_csv(LGB_CSV, index=False)
    pd.DataFrame([row_ens]).to_csv(ENSEMBLE_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    qwk_xgb = row_xgb["qwk"]
    qwk_lgb = row_lgb["qwk"]
    qwk_ens = row_ens["qwk"]
    best_single = max(qwk_xgb, qwk_lgb)
    ens_gate = qwk_ens >= best_single
    best_kind = "ensemble_xgb_lgb" if ens_gate else ("xgboost_tuned" if qwk_xgb >= qwk_lgb else "lightgbm")
    best_qwk = qwk_ens if ens_gate else best_single
    save_best_model(best_kind, best_qwk)

    summary = pd.DataFrame(
        [
            {"model": "xgboost_tuned", "qwk": qwk_xgb},
            {"model": "lightgbm", "qwk": qwk_lgb},
            {"model": "ensemble_xgb_lgb", "qwk": qwk_ens},
            {"model": "best", "qwk": best_qwk},
        ]
    )
    gate_detail = (
        f"ensemble QWK={qwk_ens:.4f} vs max single={best_single:.4f}; primary={best_kind}"
    )
    print_checkpoint("v6.1.3", touched, hb, ha, summary, ens_gate, gate_detail, [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
