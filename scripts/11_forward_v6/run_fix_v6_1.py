"""Fix v6.1 — baseline 4-class NHANES internal evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from checkpoint_v6 import hash_file_before_write, print_checkpoint  # noqa: E402
from ordinal_v6 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_baseline_xgb,
    load_analytic,
    predict_from_artifact,
    save_thresholds,
)
from paths_v6 import OUT_INTERNAL  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402
from seeds_v6 import load_seeds_v6  # noqa: E402

METRICS_CSV = OUT_INTERNAL / "baseline_metrics.csv"
THRESHOLDS_JSON = OUT_INTERNAL / "thresholds.json"


def main() -> int:
    print("Fix v6.1 — BASELINE 4-CLASS EVALUATION")
    seeds = load_seeds_v6()
    print(
        "XGBoost hyperparameters: objective=multi:softprob, num_class=4, "
        f"n_estimators=200, learning_rate=0.05, random_state={seeds['ordinal_model_seed']}, "
        "eval_metric=mlogloss (identical to v3 except num_class=4)"
    )

    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    art = fit_baseline_xgb(df, train_idx, tune_thr=True)
    thr = art["thresholds"]
    oof_qwk = art["oof_qwk"]
    print(f"Locked OOF thresholds (K-1=3): {thr.tolist()}")
    print(f"OOF QWK on NHANES train: {oof_qwk:.6f}")
    print(f"Boosting rounds: {art['model'].n_estimators}")

    pred, cum, _ = predict_from_artifact(art, df, test_idx)
    y_te = df.iloc[test_idx]["ckm_stage_4class"].astype(int).to_numpy()
    row = eval_ordinal_row(
        y_te, pred, cum, cohort="NHANES", evaluation="internal", model_kind="xgboost_baseline"
    )

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    touched = [METRICS_CSV, THRESHOLDS_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([row]).to_csv(METRICS_CSV, index=False)
    save_thresholds(thr, float(oof_qwk), THRESHOLDS_JSON)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    qwk = row["qwk"]
    gate_pass = qwk >= 0.58
    gate_detail = f"NHANES test QWK={qwk:.4f} (gate >= 0.58)"

    summary = pd.DataFrame(
        [
            {
                "qwk": qwk,
                "qwk_ci_lower": row["qwk_ci_lower"],
                "qwk_ci_upper": row["qwk_ci_upper"],
                "within_one_accuracy": row["within_one_accuracy"],
                "exact_accuracy": row["exact_accuracy"],
            }
        ]
    )

    if not gate_pass:
        print(f"\nGATE FAIL — stopping: {gate_detail}")
        print_checkpoint("v6.1", touched, hb, ha, summary, False, gate_detail, [])
        return 1

    print_checkpoint("v6.1", touched, hb, ha, summary, gate_pass, gate_detail, [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
