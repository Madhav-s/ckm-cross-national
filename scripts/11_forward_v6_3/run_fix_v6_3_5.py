"""Fix v6.3.5 — UACR >=300 severe albuminuria label sensitivity (NHANES internal)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))

from checkpoint_v6_3 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_3 import guard_verdict  # noqa: E402
from labels_v6_3 import (  # noqa: E402
    LABEL_5_SEVERE_ALB,
    attach_severe_albuminuria_labels,
    distribution_tables,
)
from ordinal_v6_3 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    load_analytic,
    predict_ensemble,
)
from paths_v6_3 import (  # noqa: E402
    LABEL_4_ECG,
    LABEL_4_SEVERE_ALB,
    NHANES_V6_3,
    OUT_AUDIT,
    OUT_INTERNAL,
    OUT_SENSITIVITY,
)
from split_io import load_v2_split  # noqa: E402

DIST_CSV = OUT_AUDIT / "severe_alb_stage_distribution.csv"
COMPARISON_CSV = OUT_SENSITIVITY / "severe_alb_vs_primary.csv"
PRIMARY_METRICS = OUT_INTERNAL / "internal_ordinal_metrics.csv"


def main() -> int:
    print("Fix v6.3.5 — UACR >=300 SENSITIVITY (label-noise reduction)")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"NHANES v6.3 parquet SHA-256: {file_sha256(NHANES_V6_3)}")

    df = load_analytic("NHANES")
    df = attach_severe_albuminuria_labels(df)
    train_idx, test_idx = cohort_indices("NHANES", df)

    _, test_idx_split = load_v2_split("NHANES")
    n_demoted = int(
        (
            (df.iloc[test_idx_split]["ckm_stage_option_b"].astype(int) == 3)
            & (df.iloc[test_idx_split][LABEL_5_SEVERE_ALB].astype(int) == 2)
        ).sum()
    )

    dist = pd.concat(
        [
            distribution_tables(df, "NHANES", LABEL_4_ECG, "4class_primary_ecg"),
            distribution_tables(df, "NHANES", LABEL_4_SEVERE_ALB, "4class_severe_alb"),
        ],
        ignore_index=True,
    )

    print("\nTraining ensemble with joint OOF tuning on severe-albuminuria label...")
    ens = fit_ensemble(df, train_idx, tune=True, label_col=LABEL_4_SEVERE_ALB)
    pred, cum = predict_ensemble(ens, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4_SEVERE_ALB].astype(int).to_numpy()

    severe_row = eval_ordinal_row(
        y_te, pred, cum, cohort="NHANES", evaluation="internal", model_kind="ensemble_xgb_lgb"
    )
    severe_row["label_col"] = LABEL_4_SEVERE_ALB
    severe_row["alpha"] = ens["alpha"]
    severe_row["thresholds"] = str(ens["thresholds"].tolist())
    severe_row["oof_qwk"] = ens["oof_qwk"]

    primary_qwk = primary_w1 = None
    surprises = []
    if PRIMARY_METRICS.exists():
        prim = pd.read_csv(PRIMARY_METRICS)
        ens_prim = prim.loc[prim["model"] == "ensemble_xgb_lgb"].iloc[0]
        primary_qwk = float(ens_prim["qwk"])
        primary_w1 = float(ens_prim["within_one_accuracy"])
    else:
        surprises.append("Primary v6.3.2 metrics missing — comparison partial.")

    comparison = pd.DataFrame(
        [
            {
                "label": LABEL_4_ECG,
                "label_description": "primary (kidney Option B, UACR>=30 for A2)",
                "qwk": primary_qwk,
                "within_one_accuracy": primary_w1,
                "recall_stage0": None,
                "recall_stage1": None,
                "recall_stage2": None,
                "recall_stage3": None,
            },
            {
                "label": LABEL_4_SEVERE_ALB,
                "label_description": "sensitivity (very-high CKD requires UACR>=300)",
                "qwk": severe_row["qwk"],
                "within_one_accuracy": severe_row["within_one_accuracy"],
                "recall_stage0": severe_row["recall_stage0"],
                "recall_stage1": severe_row["recall_stage1"],
                "recall_stage2": severe_row["recall_stage2"],
                "recall_stage3": severe_row["recall_stage3"],
                "alpha": ens["alpha"],
                "thresholds": str(ens["thresholds"].tolist()),
                "oof_qwk": ens["oof_qwk"],
            },
        ]
    )
    if primary_qwk is not None:
        comparison["delta_qwk_vs_primary"] = comparison["qwk"] - primary_qwk

    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    OUT_SENSITIVITY.mkdir(parents=True, exist_ok=True)
    touched = [DIST_CSV, COMPARISON_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    dist.to_csv(DIST_CSV, index=False)
    comparison.to_csv(COMPARISON_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    test_primary = dist[
        (dist["split"] == "test") & (dist["label_scheme"] == "4class_primary_ecg")
    ]
    test_severe = dist[
        (dist["split"] == "test") & (dist["label_scheme"] == "4class_severe_alb")
    ]
    merged_primary = int(test_primary.loc[test_primary["stage"] == 2, "n"].sum())
    merged_severe = int(test_severe.loc[test_severe["stage"] == 2, "n"].sum())
    s3_primary = int(test_primary.loc[test_primary["stage"] == 3, "n"].sum())
    s3_severe = int(test_severe.loc[test_severe["stage"] == 3, "n"].sum())

    surprises.append(
        f"NHANES test: {n_demoted} participants demoted from Option B stage 3 -> 2 under UACR>=300 rule."
    )
    surprises.append(
        f"Merged class 2+3 test n: primary={merged_primary}, severe_alb={merged_severe}; "
        f"clinical stage 3 n: primary={s3_primary}, severe_alb={s3_severe}."
    )
    if primary_qwk is not None:
        delta = float(severe_row["qwk"]) - primary_qwk
        surprises.append(f"QWK delta (severe - primary) = {delta:+.4f}")

    gate_pass = True
    gate_detail = (
        f"Severe-alb ensemble QWK={severe_row['qwk']:.4f}, "
        f"±1 accuracy={severe_row['within_one_accuracy']:.4f}; "
        f"primary QWK={(f'{primary_qwk:.4f}' if primary_qwk is not None else 'n/a')}"
    )

    summary = comparison[["label", "qwk", "within_one_accuracy", "recall_stage3"]].copy()
    print("\nLabel comparison (NHANES internal test):")
    print(summary.to_string(index=False))

    print_checkpoint("v6.3.5", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
