"""Generate PDF-style performance Tables 1–4 with supplementary ML extensions.

Reads all metrics from source CSVs (no hardcoded performance numbers).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml" / "tables" / "formatted"

# Primary threshold metrics (Tables 1–3)
THRESHOLD_FILES = {
    "ckd_lab": {
        "nhanes": ROOT / "outputs" / "ckd_cvd" / "threshold_metrics_ckd_lab_nhanes.csv",
        "knhanes": ROOT / "outputs" / "ckd_cvd" / "threshold_metrics_ckd_lab_knhanes.csv",
    },
    "cvd": {
        "nhanes": ROOT / "outputs" / "ckd_cvd" / "threshold_metrics_cvd_nhanes.csv",
        "knhanes": ROOT / "outputs" / "ckd_cvd" / "threshold_metrics_cvd_knhanes.csv",
    },
    "stage4_ckm": {
        "nhanes": ROOT / "outputs" / "ckd_cvd" / "threshold_metrics_stage4_ckm_nhanes.csv",
        "knhanes": ROOT / "outputs" / "ckd_cvd" / "threshold_metrics_stage4_ckm_knhanes.csv",
    },
}

SUPP_SML6 = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml" / "tables" / "S-ML-6_deep_vs_lr_vs_knn.csv"
SUPP_SML1 = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml" / "tables" / "S-ML-1_smote_strategies.csv"
SUPP_KNN_METRICS = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml" / "knn" / "knn_baseline_metrics.csv"
SUPP_DEEP_METRICS = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml" / "deep_mtl" / "deep_mtl_metrics.csv"

# Table 4: advanced CKM (Stage 3–4) — Phase 4 classification report (not in CKD/CVD threshold CSVs)
TABLE4_SOURCE = ROOT / "outputs" / "classification_report" / "classification_metrics.csv"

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
TABLE4_MODELS = [
    "logistic_regression",
    "random_forest",
    "svm_rbf",
    "ft_transformer",
]

PANEL_N = {"nhanes": 2331, "knhanes": 5673}
EVENT_COUNTS = {
    ("nhanes", "ckd_lab"): 442,
    ("knhanes", "ckd_lab"): 542,
    ("nhanes", "cvd"): 281,
    ("knhanes", "cvd"): 279,
    ("nhanes", "stage4_ckm"): 293,
    ("knhanes", "stage4_ckm"): 293,
    ("nhanes", "advanced_ckm"): 416,
    ("knhanes", "advanced_ckm"): 657,
}

TABLE_SPECS = [
    {
        "num": 1,
        "outcome": "ckd_lab",
        "csv_name": "table1_ckd.csv",
        "title": "Table 1: CKD (laboratory-suggestive)",
        "include_supplementary": True,
    },
    {
        "num": 2,
        "outcome": "cvd",
        "csv_name": "table2_cvd.csv",
        "title": "Table 2: CVD (self-reported)",
        "include_supplementary": True,
    },
    {
        "num": 3,
        "outcome": "stage4_ckm",
        "csv_name": "table3_stage4.csv",
        "title": "Table 3: Stage 4 CKM (composite)",
        "include_supplementary": True,
    },
    {
        "num": 4,
        "outcome": "advanced_ckm",
        "csv_name": "table4_advanced_ckm.csv",
        "title": "Table 4: Advanced CKM (Stage 3–4)",
        "include_supplementary": False,
    },
]

LR_VALIDATION = {
    ("nhanes", "ckd_lab"): {"auroc": 0.802, "f1": 0.514, "sensitivity": 0.588, "specificity": 0.836},
    ("knhanes", "ckd_lab"): {"auroc": 0.812, "f1": 0.443, "sensitivity": 0.463, "specificity": 0.934},
    ("nhanes", "cvd"): {"auroc": 0.824, "f1": 0.432, "sensitivity": 0.651, "specificity": 0.813},
    ("knhanes", "cvd"): {"auroc": 0.846, "f1": 0.268, "sensitivity": 0.380, "specificity": 0.925},
    ("nhanes", "stage4_ckm"): {"auroc": 0.820, "f1": 0.424, "sensitivity": 0.644, "specificity": 0.809},
    ("knhanes", "stage4_ckm"): {"auroc": 0.842, "f1": 0.256, "sensitivity": 0.344, "specificity": 0.930},
}

METRIC_COLS = ["auroc", "f1", "sensitivity", "specificity", "tp"]


def _panel_header(cohort: str, outcome: str) -> str:
    n = PANEL_N[cohort]
    events = EVENT_COUNTS[(cohort, outcome)]
    label = "NHANES" if cohort == "nhanes" else "KNHANES"
    return f"{label} (n={n}, events={events})"


def _metric_value(sub: pd.DataFrame, metric: str) -> float:
    row = sub[sub["metric"] == metric]
    if row.empty:
        raise KeyError(f"Missing metric {metric}")
    return float(row.iloc[0]["point_estimate"])


def _tp_from_f1_block(sub: pd.DataFrame) -> int:
    row = sub[sub["metric"] == "f1"].iloc[0]
    if pd.notna(row.get("tp")):
        return int(round(float(row["tp"])))
    raise KeyError("No tp in f1_optimal block")


def load_primary_nine(cohort: str, outcome: str) -> list[dict]:
    path = THRESHOLD_FILES[outcome][cohort]
    df = pd.read_csv(path)
    df = df[
        (df["dataset"].str.lower() == cohort)
        & (df["scenario"] == "internal")
        & (df["weight_spec"] == "unweighted")
        & (df["model"].isin(MODEL_ORDER))
    ]
    rows: list[dict] = []
    for model in MODEL_ORDER:
        disc = df[(df["model"] == model) & (df["threshold_type"] == "probabilistic")]
        ops = df[(df["model"] == model) & (df["threshold_type"] == "f1_optimal")]
        if disc.empty or ops.empty:
            raise KeyError(f"Missing primary metrics for {cohort} {outcome} {model} in {path}")
        rows.append(
            {
                "row_type": "model",
                "model": MODEL_LABEL[model],
                "auroc": _metric_value(disc, "auroc"),
                "f1": _metric_value(ops, "f1"),
                "sensitivity": _metric_value(ops, "sensitivity"),
                "specificity": _metric_value(ops, "specificity"),
                "tp": _tp_from_f1_block(ops),
            }
        )
    return rows


def load_table4_primary(cohort: str) -> list[dict]:
    df = pd.read_csv(TABLE4_SOURCE)
    ds = "NHANES" if cohort == "nhanes" else "KNHANES"
    df = df[
        (df["dataset"] == ds)
        & (df["threshold_method"] == "F1-optimal")
        & (df["weight_spec"] == "unweighted")
        & (df["model"].isin(TABLE4_MODELS))
    ]
    rows: list[dict] = []
    for model in TABLE4_MODELS:
        sub = df[df["model"] == model]
        if sub.empty:
            raise KeyError(f"Missing Table 4 row for {cohort} {model}")
        r = sub.iloc[0]
        rows.append(
            {
                "row_type": "model",
                "model": MODEL_LABEL[model],
                "auroc": float(r["AUROC"]),
                "f1": float(r["F1"]),
                "sensitivity": float(r["sensitivity"]),
                "specificity": float(r["specificity"]),
                "tp": int(r["TP"]),
            }
        )
    return rows


def _pivot_long_metrics(df: pd.DataFrame, cohort: str, outcome: str, strategy_col: str) -> pd.DataFrame:
    sub = df[(df["cohort"] == cohort) & (df["outcome"] == outcome)]
    wide = sub.pivot_table(
        index=strategy_col,
        columns="metric",
        values="point_estimate",
        aggfunc="first",
    )
    return wide


def load_supplementary(cohort: str, outcome: str) -> list[dict]:
    sml6 = pd.read_csv(SUPP_SML6)
    row6 = sml6[(sml6["cohort"] == cohort) & (sml6["outcome"] == outcome)].iloc[0]

    # Deep MTL
    deep_variant = row6["best_deep_variant"]
    deep_df = pd.read_csv(SUPP_DEEP_METRICS)
    deep_sub = deep_df[
        (deep_df["cohort"] == cohort)
        & (deep_df["outcome"] == outcome)
        & (deep_df["variant"] == deep_variant)
    ]
    deep_wide = deep_sub.pivot_table(
        index="variant", columns="metric", values="point_estimate", aggfunc="first"
    )
    deep_auroc = float(row6["deep_auroc"])
    events = EVENT_COUNTS[(cohort, outcome)]
    deep_sens = float(deep_wide.loc[deep_variant, "sensitivity"])
    deep_row = {
        "row_type": "model",
        "model": "Deep MTL (best variant)",
        "auroc": deep_auroc,
        "f1": float(deep_wide.loc[deep_variant, "f1"]),
        "sensitivity": deep_sens,
        "specificity": float(deep_wide.loc[deep_variant, "specificity"]),
        "tp": int(round(deep_sens * events)),
    }

    # KNN — detailed metrics in knn_baseline_metrics (S-ML-5 is AUROC comparison only)
    knn_strategy = row6["best_knn_strategy"]
    knn_df = pd.read_csv(SUPP_KNN_METRICS)
    knn_wide = _pivot_long_metrics(knn_df, cohort, outcome, "strategy")
    if knn_strategy not in knn_wide.index:
        raise KeyError(f"KNN strategy {knn_strategy} not in knn_baseline_metrics for {cohort} {outcome}")
    knn_sens = float(knn_wide.loc[knn_strategy, "sensitivity"])
    knn_row = {
        "row_type": "model",
        "model": "KNN (best strategy)",
        "auroc": float(row6["knn_auroc"]),
        "f1": float(knn_wide.loc[knn_strategy, "f1"]),
        "sensitivity": knn_sens,
        "specificity": float(knn_wide.loc[knn_strategy, "specificity"]),
        "tp": int(round(knn_sens * events)),
    }

    # SMOTE — best AUROC strategy per cohort/outcome
    smote_df = pd.read_csv(SUPP_SML1)
    smote_sub = smote_df[(smote_df["cohort"] == cohort) & (smote_df["outcome"] == outcome)]
    smote_auroc = smote_sub[smote_sub["metric"] == "auroc"].copy()
    best_strategy = smote_auroc.loc[smote_auroc["point_estimate"].idxmax(), "strategy"]
    smote_wide = _pivot_long_metrics(smote_df, cohort, outcome, "strategy")
    smote_sens = float(smote_wide.loc[best_strategy, "sensitivity"])
    smote_row = {
        "row_type": "model",
        "model": "Best SMOTE strategy",
        "auroc": float(smote_wide.loc[best_strategy, "auroc"]),
        "f1": float(smote_wide.loc[best_strategy, "f1"]),
        "sensitivity": smote_sens,
        "specificity": float(smote_wide.loc[best_strategy, "specificity"]),
        "tp": int(round(smote_sens * events)),
    }

    return [deep_row, knn_row, smote_row]


def _apply_bold_flags(original: list[dict], supplementary: list[dict]) -> None:
    for col in METRIC_COLS:
        if col == "tp":
            best = max(r[col] for r in original)
        else:
            best = max(r[col] for r in original)
        for r in supplementary:
            r[f"bold_{col}"] = r[col] > best + 1e-9
    for r in original:
        for col in METRIC_COLS:
            r[f"bold_{col}"] = False


def _format_cell(value: float | int, nd: int = 3) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.{nd}f}"


def build_panel_rows(
    cohort: str, outcome: str, include_supplementary: bool
) -> list[dict]:
    panel = _panel_header(cohort, outcome)
    if outcome == "advanced_ckm":
        original = load_table4_primary(cohort)
    else:
        original = load_primary_nine(cohort, outcome)

    rows: list[dict] = [{"row_type": "panel", "panel": panel, "model": ""}]
    for r in original:
        rows.append({"row_type": "model", "panel": panel, **r})

    if include_supplementary:
        rows.append(
            {
                "row_type": "divider",
                "panel": panel,
                "model": "Supplementary methods",
            }
        )
        supp = load_supplementary(cohort, outcome)
        _apply_bold_flags(original, supp)
        for r in supp:
            rows.append({"row_type": "model", "panel": panel, **r})

    return rows


def validate_lr() -> None:
    for (cohort, outcome), expected in LR_VALIDATION.items():
        rows = load_primary_nine(cohort, outcome)
        lr = next(r for r in rows if r["model"] == "Logistic regression")
        for metric, exp in expected.items():
            got = round(lr[metric], 3)
            if abs(got - exp) > 0.001:
                path = THRESHOLD_FILES[outcome][cohort]
                print(
                    f"LR VALIDATION FAILED: {cohort} {outcome} {metric}: "
                    f"expected {exp}, got {got} (raw {lr[metric]})",
                    file=sys.stderr,
                )
                print(f"Source: {path}", file=sys.stderr)
                sys.exit(1)
    print("LR validation: all assertions passed.", flush=True)


def rows_to_display_df(rows: list[dict]) -> pd.DataFrame:
    out_rows = []
    for r in rows:
        if r["row_type"] == "panel":
            out_rows.append(
                {
                    "panel": r["panel"],
                    "row_type": "panel",
                    "Model": "",
                    "AUROC": "",
                    "F1": "",
                    "Sensitivity": "",
                    "Specificity": "",
                    "TP": "",
                }
            )
            continue
        if r["row_type"] == "divider":
            out_rows.append(
                {
                    "panel": r["panel"],
                    "row_type": "divider",
                    "Model": r["model"],
                    "AUROC": "",
                    "F1": "",
                    "Sensitivity": "",
                    "Specificity": "",
                    "TP": "",
                }
            )
            continue
        disp = {
            "panel": r["panel"],
            "row_type": "model",
            "Model": r["model"],
            "AUROC": _format_cell(r["auroc"]),
            "F1": _format_cell(r["f1"]),
            "Sensitivity": _format_cell(r["sensitivity"]),
            "Specificity": _format_cell(r["specificity"]),
            "TP": _format_cell(r["tp"], nd=0),
        }
        col_to_header = {
            "auroc": "AUROC",
            "f1": "F1",
            "sensitivity": "Sensitivity",
            "specificity": "Specificity",
            "tp": "TP",
        }
        for col, header in col_to_header.items():
            if r.get(f"bold_{col}"):
                disp[header] = f"**{disp[header]}**"
        out_rows.append(disp)
    return pd.DataFrame(out_rows)


def rows_to_raw_df(rows: list[dict]) -> pd.DataFrame:
    """Machine-readable export with numeric values and bold flags."""
    records = []
    for r in rows:
        rec = {k: v for k, v in r.items() if k != "panel" or r["row_type"] == "panel"}
        if "panel" not in rec and r["row_type"] != "panel":
            rec["panel"] = r.get("panel", "")
        records.append(rec)
    return pd.DataFrame(records)


def _pdf_panel_table(df: pd.DataFrame, col_headers: list[str]):
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.platypus import Table, TableStyle

    table_data = [col_headers]
    divider_rows: list[int] = []
    bold_cells: list[tuple[int, int]] = []

    for _, row in df.iterrows():
        if row["row_type"] == "panel":
            continue
        if row["row_type"] == "divider":
            divider_rows.append(len(table_data))
            table_data.append([str(row["Model"]), "", "", "", "", ""])
            continue
        ri = len(table_data)
        cells = []
        for ci, h in enumerate(col_headers):
            val = str(row[h]) if pd.notna(row[h]) else ""
            if val.startswith("**") and val.endswith("**"):
                bold_cells.append((ci, ri))
                val = val[2:-2]
            cells.append(val)
        table_data.append(cells)

    if len(table_data) <= 1:
        return None

    t = Table(
        table_data,
        colWidths=[2.2 * inch, 0.85 * inch, 0.7 * inch, 1.0 * inch, 1.0 * inch, 0.55 * inch],
    )
    style_cmds = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    for dr in divider_rows:
        style_cmds.append(("LINEABOVE", (0, dr), (-1, dr), 1, colors.HexColor("#888888")))
        style_cmds.append(("FONTNAME", (0, dr), (0, dr), "Helvetica-Oblique"))
    for ci, ri in bold_cells:
        style_cmds.append(("FONTNAME", (ci, ri), (ci, ri), "Helvetica-Bold"))
    t.setStyle(TableStyle(style_cmds))
    return t


def write_pdf(all_tables: list[tuple[str, pd.DataFrame]]) -> None:
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    pdf_path = OUT_DIR / "all_tables.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=landscape(letter),
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )
    title_style = ParagraphStyle(
        "TableTitle",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=13,
        spaceAfter=6,
    )
    panel_style = ParagraphStyle(
        "PanelHeader",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        spaceBefore=4,
        spaceAfter=2,
    )
    elements = []
    col_headers = ["Model", "AUROC", "F1", "Sensitivity", "Specificity", "TP"]

    for title, df in all_tables:
        elements.append(Paragraph(title, title_style))
        panels = df[df["row_type"] == "panel"]["panel"].unique()
        for panel in panels:
            panel_df = df[df["panel"] == panel]
            elements.append(Paragraph(str(panel), panel_style))
            tbl = _pdf_panel_table(panel_df, col_headers)
            if tbl is not None:
                elements.append(tbl)
            elements.append(Spacer(1, 0.1 * inch))
        elements.append(Spacer(1, 0.15 * inch))

    doc.build(elements)
    print(f"Wrote {pdf_path}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validate_lr()

    pdf_tables: list[tuple[str, pd.DataFrame]] = []
    for spec in TABLE_SPECS:
        all_rows: list[dict] = []
        for cohort in ["nhanes", "knhanes"]:
            all_rows.extend(
                build_panel_rows(cohort, spec["outcome"], spec["include_supplementary"])
            )
        display_df = rows_to_display_df(all_rows)
        raw_df = rows_to_raw_df(all_rows)

        csv_path = OUT_DIR / spec["csv_name"]
        display_df.to_csv(csv_path, index=False)
        raw_path = OUT_DIR / spec["csv_name"].replace(".csv", "_raw.csv")
        raw_df.to_csv(raw_path, index=False)
        print(f"Wrote {csv_path} ({len(display_df)} rows)", flush=True)

        pdf_tables.append((spec["title"], display_df))

    write_pdf(pdf_tables)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
