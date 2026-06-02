"""Build comprehensive markdown + CSV of all model test results across outcomes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MANUSCRIPT = ROOT / "manuscript" / "tables"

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
MODEL_LABEL = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "svm_rbf": "SVM (RBF)",
    "neural_network_shallow": "Neural net (shallow)",
    "catboost": "CatBoost",
    "neural_network_deep": "Neural net (deep)",
    "ft_transformer": "FT-Transformer",
}
OUTCOME_LABEL = {
    "ckd_lab": "CKD (lab-based)",
    "cvd": "CVD",
    "stage4_ckm": "Stage 4 CKM",
    "advanced_ckm": "Advanced CKM (Stage 3–4)",
}
THRESHOLD_PRIORITY = ["f1_optimal", "youden_train", "fixed_0.5", "fixed_0.3", "probabilistic"]


def _load_s1() -> pd.DataFrame:
    return pd.read_csv(MANUSCRIPT / "supplementary_table_s1_all_models.csv")


def _wide_operating(s1: pd.DataFrame, outcome: str, dataset: str, threshold: str) -> pd.DataFrame:
    sub = s1[
        (s1.outcome == outcome)
        & (s1.dataset == dataset)
        & (s1.scenario == "internal")
        & (s1.weight_spec == "unweighted")
        & (s1.threshold_type == threshold)
    ].copy()
    if sub.empty:
        return pd.DataFrame()
    disc_metrics = sub[sub.threshold_type == "probabilistic"].drop_duplicates(
        subset=["model", "metric"]
    )
    disc = (
        disc_metrics[disc_metrics.metric.isin(["auroc", "auprc", "brier"])]
        .pivot_table(
            index="model",
            columns="metric",
            values="point_estimate",
            aggfunc="first",
        )
        .reindex(MODEL_ORDER)
    )
    ops = sub[sub.metric.isin(["f1", "sensitivity", "specificity", "ppv", "npv", "balanced_accuracy"])]
    ops_wide = ops.pivot_table(
        index="model", columns="metric", values="point_estimate", aggfunc="first"
    ).reindex(MODEL_ORDER)
    cm = ops.drop_duplicates(subset=["model"])[
        ["model", "tp", "fp", "tn", "fn", "threshold_value"]
    ].set_index("model").reindex(MODEL_ORDER)
    out = disc.join(ops_wide, rsuffix="_op").join(cm)
    out["model_key"] = out.index
    out["model"] = [MODEL_LABEL.get(m, m) for m in out.index]
    return out.reset_index(drop=True)


def _phase4_classification() -> pd.DataFrame:
    p = OUT / "classification_report" / "classification_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[(df.threshold_method == "F1-optimal") & (df.weight_spec == "unweighted")].copy()
    df["outcome"] = "advanced_ckm"
    df["model"] = df["model"].map(lambda x: MODEL_LABEL.get(x, x))
    return df


def _phase4_metrics() -> pd.DataFrame:
    rows = []
    for ds, path in [
        ("NHANES", OUT / "phase4_internal" / "nhanes_model_metrics.csv"),
        ("KNHANES", OUT / "phase4_internal" / "knhanes_model_metrics.csv"),
    ]:
        if not path.exists():
            continue
        m = pd.read_csv(path)
        m = m[m.weight_spec == "unweighted"]
        m["dataset"] = ds
        rows.append(m)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _transport_summary() -> pd.DataFrame:
    p = OUT / "ckd_cvd" / "transport" / "transport_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def _cross_prediction() -> pd.DataFrame:
    p = OUT / "ckd_cvd" / "cross_prediction" / "cross_prediction_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def _fmt(x, nd=3):
    if pd.isna(x):
        return "—"
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def _table_md(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_No data._\n"
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [hdr, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    s1 = _load_s1()
    lines: list[str] = [
        "# Complete test-set results inventory",
        "",
        "Auto-generated summary of **all 9 models × outcomes × cohorts** stored in the repo.",
        "Includes metrics not in the manuscript primary tables.",
        "",
        "## Pipelines covered",
        "",
        "| Pipeline | Outcomes | Source |",
        "| --- | --- | --- |",
        "| **CKD/CVD (manuscript)** | `ckd_lab`, `cvd`, `stage4_ckm` | `manuscript/tables/supplementary_table_s1_all_models.csv` |",
        "| **Advanced CKM (Phase 4)** | Stage 3–4 vs 0–2 | `outputs/classification_report/`, `outputs/phase4_internal/` |",
        "| **Transport** | CKD/CVD/Stage4 cross-cohort | `outputs/ckd_cvd/transport/transport_metrics.csv` |",
        "| **Cross-prediction** | Train one outcome, test another | `outputs/ckd_cvd/cross_prediction/` |",
        "",
        "---",
        "",
    ]

    # CKD/CVD per outcome, dataset, threshold
    for outcome in ["ckd_lab", "cvd", "stage4_ckm"]:
        lines.append(f"## {OUTCOME_LABEL[outcome]} (`{outcome}`)")
        lines.append("")
        for dataset in ["nhanes", "knhanes"]:
            ds_label = dataset.upper()
            for thresh in ["f1_optimal", "youden_train", "fixed_0.5", "fixed_0.3"]:
                wide = _wide_operating(s1, outcome, dataset, thresh)
                if wide.empty:
                    continue
                lines.append(f"### {ds_label} — threshold: `{thresh}`")
                lines.append("")
                show = [
                    "model",
                    "auroc",
                    "auprc",
                    "brier",
                    "f1",
                    "sensitivity",
                    "specificity",
                    "ppv",
                    "npv",
                    "tp",
                    "fp",
                    "fn",
                    "tn",
                    "threshold_value",
                ]
                show = [c for c in show if c in wide.columns]
                lines.append(_table_md(wide, show))
                lines.append("")

    # Phase 4 advanced CKM
    lines.append("## Advanced CKM — Stage 3–4 vs 0–2 (`advanced_ckm`, Phase 4)")
    lines.append("")
    lines.append(
        "This is the outcome shown in your terminal excerpt (`outputs/classification_report/`). "
        "Distinct from CKD/CVD manuscript outcomes above."
    )
    lines.append("")
    clf = _phase4_classification()
    if not clf.empty:
        for dataset in ["NHANES", "KNHANES"]:
            sub = clf[clf.dataset == dataset]
            lines.append(f"### {dataset} — F1-optimal threshold (unweighted)")
            lines.append("")
            cols = [
                "model",
                "AUROC",
                "AUPRC",
                "Brier",
                "F1",
                "sensitivity",
                "specificity",
                "PPV",
                "NPV",
                "TP",
                "FP",
                "FN",
                "TN",
                "threshold",
            ]
            lines.append(_table_md(sub, cols))
            lines.append("")

    # Export flat CSV for CKD/CVD F1-optimal only
    flat_rows = []
    for outcome in ["ckd_lab", "cvd", "stage4_ckm"]:
        for dataset in ["nhanes", "knhanes"]:
            wide = _wide_operating(s1, outcome, dataset, "f1_optimal")
            if wide.empty:
                continue
            wide["outcome"] = outcome
            wide["dataset"] = dataset
            wide["threshold_type"] = "f1_optimal"
            flat_rows.append(wide)
    if flat_rows:
        flat = pd.concat(flat_rows, ignore_index=True)
        # Join probabilistic discrimination metrics
        disc_flat = s1[
            (s1.scenario == "internal")
            & (s1.weight_spec == "unweighted")
            & (s1.threshold_type == "probabilistic")
            & (s1.metric.isin(["auroc", "auprc", "brier"]))
        ][["dataset", "outcome", "model", "metric", "point_estimate"]]
        disc_wide = disc_flat.pivot_table(
            index=["dataset", "outcome", "model"],
            columns="metric",
            values="point_estimate",
            aggfunc="first",
        ).reset_index()
        flat = flat.merge(
            disc_wide,
            left_on=["dataset", "outcome", "model_key"],
            right_on=["dataset", "outcome", "model"],
            how="left",
            suffixes=("", "_disc"),
        )
        flat_path = OUT / "COMPLETE_RESULTS_F1_OPTIMAL_ALL_OUTCOMES.csv"
        flat.to_csv(flat_path, index=False)
        lines.append(f"**Flat CSV (F1-optimal, all CKD/CVD outcomes):** `{flat_path}`")
        lines.append("")

    # Transport
    tr = _transport_summary()
    if not tr.empty:
        lines.append("## Cross-national transport (logistic regression, primary outcomes)")
        lines.append("")
        lines.append(_table_md(tr.head(50), list(tr.columns[:12])))
        lines.append("")

    xp = _cross_prediction()
    if not xp.empty:
        lines.append("## Cross-prediction (sample)")
        lines.append("")
        lines.append(_table_md(xp.head(30), list(xp.columns[:10])))
        lines.append("")

    report_path = OUT / "COMPLETE_ALL_RESULTS_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    if flat_rows:
        print(f"Wrote {flat_path}")


if __name__ == "__main__":
    main()
