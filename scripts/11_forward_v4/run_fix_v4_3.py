"""Fix v4.3 — NHANES train + internal eval."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from albuminuria_v4 import (  # noqa: E402
    load_v4_processed,
    save_thresholds,
    train_eval_nhanes_internal,
)
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v4 import load_feature_set_v4  # noqa: E402
from paths_v4 import OUT_INTERNAL  # noqa: E402

METRICS_CSV = OUT_INTERNAL / "metrics.csv"
SWEEP_CSV = OUT_INTERNAL / "threshold_sweep.csv"
THRESHOLD_JSON = OUT_INTERNAL / "threshold.json"


def main() -> int:
    print("Fix v4.3 — TRAIN + INTERNAL EVAL (NHANES)")
    features = load_feature_set_v4()
    rows = []
    sweeps = []
    thresholds = {}

    for model_kind in ("logistic_regression", "xgboost"):
        row, _, _, thr, sweep, _ = train_eval_nhanes_internal(None, features, model_kind=model_kind)
        rows.append(row)
        sweeps.append(sweep)
        thresholds[model_kind] = thr
        print(f"{model_kind}: locked OOF F1 threshold = {thr:.6f}, test F1 = {row['f1']:.4f}")

    save_thresholds(thresholds)
    metrics_df = pd.DataFrame(rows)
    sweep_df = pd.concat(sweeps, ignore_index=True)

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    touched = [METRICS_CSV, SWEEP_CSV, THRESHOLD_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    metrics_df.to_csv(METRICS_CSV, index=False)
    sweep_df.to_csv(SWEEP_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    xgb_f1 = metrics_df.loc[metrics_df["model"] == "xgboost", "f1"].iloc[0]
    gate_pass = xgb_f1 >= 0.60
    gate_detail = f"XGBoost NHANES test F1={xgb_f1:.4f} (gate >= 0.60)"

    print_checkpoint(
        "v4.3",
        touched,
        hb,
        ha,
        metrics_df[["model", "auroc", "auprc", "f1", "sensitivity", "specificity", "brier"]],
        gate_pass,
        gate_detail,
        [] if gate_pass else ["F1 gate failed — no retuning per spec"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
