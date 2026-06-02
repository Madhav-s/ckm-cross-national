"""Fix v6.3.2 — NHANES internal evaluation with ECG-augmented label."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_3 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_3 import guard_verdict  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    cohort_indices,
    eval_binary_cuts,
    eval_ordinal_row,
    fit_ensemble,
    fit_tuned_xgb,
    load_analytic,
    predict_cumulative,
    predict_ensemble,
    save_tuned_config,
)
from paths_v6_3 import (  # noqa: E402
    LABEL_4_ECG,
    NHANES_V6_3,
    OUT_INTERNAL,
    V6_2_BASELINE_QWK,
    V6_3_GATE_QWK,
)

TUNED_CONFIG = OUT_INTERNAL / "tuned_config.json"
ORDINAL_METRICS_CSV = OUT_INTERNAL / "internal_ordinal_metrics.csv"
BINARY_CUTS_CSV = OUT_INTERNAL / "internal_binary_cuts.csv"


def main() -> int:
    print("Fix v6.3.2 — NHANES INTERNAL EVALUATION (ECG-augmented label)")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"v6.3 processed SHA-256: {file_sha256(NHANES_V6_3)}  {NHANES_V6_3}")
    print(f"Primary label column: {LABEL_4_ECG} (kidney-only fallback when ECG unavailable)")

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    y_te = df.iloc[test_idx][LABEL_4_ECG].astype(int).to_numpy()

    print("\nJoint alpha + threshold OOF tuning on NHANES train...")
    xgb_tuned = fit_tuned_xgb(df, train_idx, tune=True, label_col=LABEL_4_ECG)
    save_tuned_config(xgb_tuned)
    ens = fit_ensemble(
        df,
        train_idx,
        tune=False,
        alpha=xgb_tuned["alpha"],
        thresholds=xgb_tuned["thresholds"],
        label_col=LABEL_4_ECG,
    )

    pred_xgb, cum_xgb, _ = predict_cumulative(xgb_tuned, df, test_idx)
    pred_ens, cum_ens = predict_ensemble(ens, df, test_idx)

    ordinal_rows = [
        eval_ordinal_row(
            y_te, pred_xgb, cum_xgb, cohort="NHANES", evaluation="internal", model_kind="xgboost_tuned"
        ),
        eval_ordinal_row(
            y_te, pred_ens, cum_ens, cohort="NHANES", evaluation="internal", model_kind="ensemble_xgb_lgb"
        ),
    ]
    for row in ordinal_rows:
        row["label_col"] = LABEL_4_ECG
        row["alpha"] = xgb_tuned["alpha"]
        row["thresholds"] = str(xgb_tuned["thresholds"].tolist())
        row["oof_qwk"] = xgb_tuned["oof_qwk"]

    binary_rows = []
    binary_rows.extend(
        eval_binary_cuts(y_te, cum_xgb, cohort="NHANES", evaluation="internal", model_kind="xgboost_tuned")
    )
    binary_rows.extend(
        eval_binary_cuts(y_te, cum_ens, cohort="NHANES", evaluation="internal", model_kind="ensemble_xgb_lgb")
    )

    touched = [TUNED_CONFIG, ORDINAL_METRICS_CSV, BINARY_CUTS_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    pd.DataFrame(ordinal_rows).to_csv(ORDINAL_METRICS_CSV, index=False)
    pd.DataFrame(binary_rows).to_csv(BINARY_CUTS_CSV, index=False)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    ens_qwk = float(ordinal_rows[1]["qwk"])
    gate_primary = ens_qwk >= V6_3_GATE_QWK
    gate_baseline = ens_qwk >= V6_2_BASELINE_QWK
    gate_pass = gate_primary and gate_baseline

    surprises = []
    if not gate_primary:
        surprises.append(
            f"Primary gate QWK {ens_qwk:.4f} < {V6_3_GATE_QWK} (expected when label equals v6.2 kidney-only)."
        )
    if abs(ens_qwk - V6_2_BASELINE_QWK) < 0.005:
        surprises.append(
            f"Ensemble QWK {ens_qwk:.4f} ≈ v6.2 baseline {V6_2_BASELINE_QWK} — confirms identical label/feature stack."
        )

    gate_detail = (
        f"Ensemble QWK={ens_qwk:.4f} (gate >= {V6_3_GATE_QWK}); "
        f"v6.2 baseline >= {V6_2_BASELINE_QWK}: {'PASS' if gate_baseline else 'FAIL'}"
    )

    summary = pd.DataFrame(ordinal_rows)[
        ["model", "qwk", "qwk_ci_lower", "qwk_ci_upper", "within_one_accuracy", "recall_stage3"]
    ]

    print("\nInternal ordinal metrics:")
    print(summary.to_string(index=False))

    print_checkpoint("v6.3.2", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
