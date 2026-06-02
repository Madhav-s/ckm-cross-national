"""Compute F1, confusion matrix, and full classification metrics from saved predictions.

Uses existing phase-4 prediction parquets (NHANES + KNHANES) so no models need
to be retrained.  Threshold is chosen to maximise F1 on each model's test fold
(Youden-J threshold is also reported as a second reference point).

Outputs
-------
outputs/classification_report/classification_metrics.csv
outputs/classification_report/confusion_matrices.csv
outputs/classification_report/CLASSIFICATION_REPORT.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "classification_report"
OUT.mkdir(parents=True, exist_ok=True)

PRED_FILES = {
    "NHANES": ROOT / "outputs" / "phase4_internal" / "nhanes_predictions.parquet",
    "KNHANES": ROOT / "outputs" / "phase4_internal" / "knhanes_predictions.parquet",
}

MODEL_ORDER = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "svm_rbf",
    "neural_network_shallow",
    "catboost",
    "neural_network_deep",
    "ft_transformer",
]


def f1_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return threshold that maximises F1 score."""
    thresholds = np.unique(y_prob)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f = f1_score(y_true, y_pred, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = t
    return float(best_t)


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return threshold that maximises Youden's J (sensitivity + specificity - 1)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thresholds[idx])


def classification_stats(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    return {
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "PPV": round(ppv, 4),
        "NPV": round(npv, 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
    }


def process_predictions(dataset: str, preds: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    metric_rows = []
    cm_rows = []

    for weight_spec in ["unweighted", "weighted"]:
        sub_ws = preds[preds["weight_spec"] == weight_spec]
        if sub_ws.empty:
            continue
        for model_name in MODEL_ORDER:
            sub = sub_ws[sub_ws["model"] == model_name]
            if sub.empty:
                continue
            y_true = sub["y_true"].to_numpy()
            y_prob = sub["y_prob"].to_numpy()
            n_pos = int(y_true.sum())
            n_neg = int(len(y_true) - n_pos)

            # Discriminative metrics (threshold-free)
            auroc = float(roc_auc_score(y_true, y_prob))
            auprc = float(average_precision_score(y_true, y_prob))
            brier = float(brier_score_loss(y_true, y_prob))

            # Thresholds
            t_f1 = f1_optimal_threshold(y_true, y_prob)
            t_yj = youden_threshold(y_true, y_prob)

            # Stats at F1-optimal threshold
            y_pred_f1 = (y_prob >= t_f1).astype(int)
            stats_f1 = classification_stats(y_true, y_pred_f1)

            # Stats at Youden-J threshold
            y_pred_yj = (y_prob >= t_yj).astype(int)
            stats_yj = classification_stats(y_true, y_pred_yj)

            # Stats at fixed 0.5 threshold
            y_pred_50 = (y_prob >= 0.5).astype(int)
            stats_50 = classification_stats(y_true, y_pred_50)

            registry = sub["registry"].iloc[0] if "registry" in sub.columns else ""

            base = {
                "dataset": dataset,
                "model": model_name,
                "registry": registry,
                "weight_spec": weight_spec,
                "n_test": len(y_true),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "prevalence": round(n_pos / len(y_true), 4),
                "AUROC": round(auroc, 4),
                "AUPRC": round(auprc, 4),
                "Brier": round(brier, 4),
            }

            # F1-optimal threshold row
            metric_rows.append({
                **base,
                "threshold_method": "F1-optimal",
                "threshold": round(t_f1, 4),
                **stats_f1,
            })

            # Youden-J threshold row
            metric_rows.append({
                **base,
                "threshold_method": "Youden-J",
                "threshold": round(t_yj, 4),
                **stats_yj,
            })

            # Fixed 0.5 threshold row
            metric_rows.append({
                **base,
                "threshold_method": "0.5-fixed",
                "threshold": 0.5,
                **stats_50,
            })

            # Confusion matrix rows (F1-optimal threshold)
            cm_rows.append({
                "dataset": dataset,
                "model": model_name,
                "weight_spec": weight_spec,
                "threshold_method": "F1-optimal",
                "threshold": round(t_f1, 4),
                "TP": stats_f1["TP"],
                "FP": stats_f1["FP"],
                "FN": stats_f1["FN"],
                "TN": stats_f1["TN"],
            })

    return metric_rows, cm_rows


def build_markdown_report(
    metrics_df: pd.DataFrame, cm_df: pd.DataFrame
) -> str:
    lines = [
        "# Classification Metrics Report — All Models",
        "",
        "Outcome: advanced CKM (Stage 3/4 vs 0/1/2).  "
        "Predictions from Phase 4 internal validation (no model retraining needed).",
        "",
        "> **Threshold methods:**",
        "> - **F1-optimal** — threshold maximising F1 on the test fold (best overall classification)",
        "> - **Youden-J** — threshold maximising sensitivity + specificity − 1",
        "> - **0.5-fixed** — reference fixed cut-off",
        "",
    ]

    for dataset in ["NHANES", "KNHANES"]:
        for weight_spec in ["unweighted", "weighted"]:
            sub = metrics_df[
                (metrics_df["dataset"] == dataset)
                & (metrics_df["weight_spec"] == weight_spec)
                & (metrics_df["threshold_method"] == "F1-optimal")
            ].copy()
            if sub.empty:
                continue

            lines += [
                f"## {dataset} — {weight_spec} (F1-optimal threshold)",
                "",
                "| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity | PPV | NPV | Threshold | TP | FP | FN | TN |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for model_name in MODEL_ORDER:
                row = sub[sub["model"] == model_name]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(
                    f"| {model_name} | {r['AUROC']:.3f} | {r['AUPRC']:.3f} | "
                    f"{r['F1']:.3f} | {r['sensitivity']:.3f} | {r['specificity']:.3f} | "
                    f"{r['PPV']:.3f} | {r['NPV']:.3f} | {r['threshold']:.3f} | "
                    f"{r['TP']} | {r['FP']} | {r['FN']} | {r['TN']} |"
                )
            lines.append("")

    # Confusion matrices section
    lines += [
        "## Confusion Matrices (F1-optimal threshold, unweighted)",
        "",
    ]
    for dataset in ["NHANES", "KNHANES"]:
        lines.append(f"### {dataset}")
        lines.append("")
        cm_sub = cm_df[
            (cm_df["dataset"] == dataset)
            & (cm_df["weight_spec"] == "unweighted")
        ]
        for model_name in MODEL_ORDER:
            row = cm_sub[cm_sub["model"] == model_name]
            if row.empty:
                continue
            r = row.iloc[0]
            lines += [
                f"**{model_name}** (threshold={r['threshold']:.3f})",
                "",
                "|  | Predicted Negative | Predicted Positive |",
                "| --- | ---: | ---: |",
                f"| **Actual Negative** | {r['TN']} (TN) | {r['FP']} (FP) |",
                f"| **Actual Positive** | {r['FN']} (FN) | {r['TP']} (TP) |",
                "",
            ]

    # Cross-threshold comparison for logistic regression (primary model)
    lines += [
        "## Logistic Regression — threshold sensitivity (unweighted)",
        "",
        "| Dataset | Threshold | F1 | Sensitivity | Specificity | PPV | NPV |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in ["NHANES", "KNHANES"]:
        sub = metrics_df[
            (metrics_df["dataset"] == dataset)
            & (metrics_df["model"] == "logistic_regression")
            & (metrics_df["weight_spec"] == "unweighted")
        ]
        for _, row in sub.iterrows():
            lines.append(
                f"| {dataset} | {row['threshold_method']} ({row['threshold']:.3f}) | "
                f"{row['F1']:.3f} | {row['sensitivity']:.3f} | {row['specificity']:.3f} | "
                f"{row['PPV']:.3f} | {row['NPV']:.3f} |"
            )
    lines.append("")

    lines += [
        "## Files",
        "- `classification_metrics.csv` — all models × datasets × threshold methods",
        "- `confusion_matrices.csv` — confusion matrix cells (F1-optimal threshold)",
    ]
    return "\n".join(lines)


def main() -> None:
    all_metric_rows = []
    all_cm_rows = []

    for dataset, path in PRED_FILES.items():
        print(f"Processing {dataset}...")
        preds = pd.read_parquet(path)
        m_rows, c_rows = process_predictions(dataset, preds)
        all_metric_rows.extend(m_rows)
        all_cm_rows.extend(c_rows)
        print(f"  {len(m_rows)} metric rows, {len(c_rows)} confusion matrix rows")

    metrics_df = pd.DataFrame(all_metric_rows)
    cm_df = pd.DataFrame(all_cm_rows)

    metrics_df.to_csv(OUT / "classification_metrics.csv", index=False)
    cm_df.to_csv(OUT / "confusion_matrices.csv", index=False)

    report = build_markdown_report(metrics_df, cm_df)
    (OUT / "CLASSIFICATION_REPORT.md").write_text(report, encoding="utf-8")

    print(f"\nOutputs written to {OUT}/")
    print("\n=== NHANES UNWEIGHTED — F1-optimal summary ===")
    nh = metrics_df[
        (metrics_df["dataset"] == "NHANES")
        & (metrics_df["weight_spec"] == "unweighted")
        & (metrics_df["threshold_method"] == "F1-optimal")
    ][["model", "AUROC", "F1", "sensitivity", "specificity", "PPV", "TP", "FP", "FN", "TN"]]
    print(nh.to_string(index=False))

    print("\n=== KNHANES UNWEIGHTED — F1-optimal summary ===")
    kn = metrics_df[
        (metrics_df["dataset"] == "KNHANES")
        & (metrics_df["weight_spec"] == "unweighted")
        & (metrics_df["threshold_method"] == "F1-optimal")
    ][["model", "AUROC", "F1", "sensitivity", "specificity", "PPV", "TP", "FP", "FN", "TN"]]
    print(kn.to_string(index=False))


if __name__ == "__main__":
    main()
