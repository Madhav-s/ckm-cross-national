"""Scan outputs/ and build a unified long-form results manifest."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
MANIFEST = OUT / "MASTER_RESULTS_MANIFEST.csv"
SUMMARY = OUT / "MASTER_RESULTS_SUMMARY.md"

SKIP_DIRS = {"predictions", "additional_models_confusion_matrices"}
SKIP_PATTERNS = re.compile(r"\.(log|npz|parquet|png|yaml|json)$", re.I)

# column aliases -> canonical names
METRIC_COLS = {"metric", "Metric"}
POINT_COLS = {"point_estimate", "value", "point", "estimate"}
LO_COLS = {"ci_lower", "ci_lo", "ci_lower_design"}
HI_COLS = {"ci_upper", "ci_hi", "ci_upper_design"}
COHORT_COLS = {"cohort", "dataset", "train_dataset", "test_dataset"}
MODEL_COLS = {"model", "model_spec", "model_name"}
OUTCOME_COLS = {"outcome", "target_outcome", "target", "outcome_label"}


def _first_col(df: pd.DataFrame, names: set[str]) -> str | None:
    for c in df.columns:
        if c in names or c.lower() in {n.lower() for n in names}:
            return c
    return None


def _infer_from_path(path: Path) -> dict:
    rel = path.relative_to(OUT).as_posix()
    parts = rel.lower()
    info = {
        "source_file": rel,
        "phase": rel.split("/")[0] if "/" in rel else rel,
        "cohort": "",
        "model": "",
        "outcome": "",
        "scenario": "",
        "weight_spec": "",
        "definition": "",
    }
    name = path.stem.lower()
    for c in ("nhanes", "knhanes"):
        if c in name or c in parts:
            if not info["cohort"]:
                info["cohort"] = c
    if "nhanes_to_knhanes" in name or "nhanes_to_knhanes" in parts:
        info["scenario"] = "nhanes_to_knhanes"
    elif "knhanes_to_nhanes" in name or "knhanes_to_nhanes" in parts:
        info["scenario"] = "knhanes_to_nhanes"
    elif "internal" in name or "internal" in parts:
        info["scenario"] = "internal"
    for o in ("ckd_lab", "cvd", "stage4_ckm", "advanced_ckm", "ckm_stage2"):
        if o in name:
            info["outcome"] = o
    models = [
        "logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost",
        "svm_rbf", "neural_network_deep", "neural_network_shallow", "ft_transformer",
        "bilstm", "gru", "mlp_batchnorm", "stacking_ensemble", "transformer_encoder",
        "direct_stage4", "or_combined", "stacked_meta", "baseline", "ckd_augmented",
    ]
    for m in models:
        if m in name:
            info["model"] = m
    if "weighted" in name and "unweighted" not in name:
        info["weight_spec"] = "weighted"
    elif "unweighted" in name:
        info["weight_spec"] = "unweighted"
    if "pre_composite" in name or "pre_ndumele" in name:
        info["definition"] = "pre_Ndumele"
    elif "composite" in name or "post_composite" in name:
        info["definition"] = "post_composite"
    return info


def _method_note(path: Path, df: pd.DataFrame) -> str:
    rel = path.relative_to(OUT).as_posix()
    notes = []
    if "phase4_internal" in rel:
        notes.append("Phase4 advanced CKM; 67/33 split; bootstrap CIs")
    elif "phase5_transportability" in rel:
        notes.append("Phase5 cross-cohort transport (Phase4 models)")
    elif "phase6" in rel:
        notes.append("Phase6 official analyses (advanced CKM)")
    elif "phase7" in rel:
        notes.append("Phase7 eGFR equation sensitivity (staging, not ML)")
    elif "private_exploration" in rel:
        notes.append("Private/exploratory (not pre-registered primary)")
    elif "ckd_cvd" in rel:
        notes.append("CKD/CVD pipeline")
        if "manuscript_primary" in rel or "naive_weighted" in rel:
            notes.append("primary CI: naive_weighted bootstrap B=2000 median point")
        elif "design_aware" in rel:
            notes.append("PSU-within-stratum design bootstrap")
        elif "comparative" in rel:
            notes.append("Phase F: direct vs OR-combined vs stacked Stage4")
        elif "cross_prediction" in rel:
            notes.append("LR baseline vs CKD-augmented; paired bootstrap delta")
        elif "transport" in rel:
            notes.append("LR cross-national transport")
        elif "smote" in rel:
            notes.append("SMOTE oversampling sensitivity")
        elif "threshold_metrics" in rel:
            notes.append("Threshold comparison (fixed 0.3/0.5, Youden, F1-optimal)")
        elif "confusion" in rel or "f1_improvement" in rel:
            notes.append("F1/threshold optimization experiments")
    elif "joint_qa" in rel or "staging_diagnostics" in rel:
        notes.append("Descriptive/QA (no ML test metrics)")
    elif "descriptive" in rel and "ckd_cvd" in rel:
        notes.append("CKD/CVD descriptive QA")
    if "ci_method" in df.columns:
        cm = df["ci_method"].dropna().unique()
        if len(cm):
            notes.append(f"ci_method={cm[0]}")
    if "bootstrap_method" in df.columns:
        bm = df["bootstrap_method"].dropna().unique()
        if len(bm):
            notes.append(f"bootstrap={bm[0]}")
    if "registry" in df.columns:
        notes.append("pre_registered registry")
    if "weight_spec" in df.columns:
        ws = df["weight_spec"].dropna().unique()
        if len(ws) == 1:
            notes.append(f"weight_spec={ws[0]}")
    return "; ".join(notes) if notes else "see source_file"


def flatten_csv(path: Path) -> list[dict]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    if df.empty or len(df.columns) < 2:
        return []
    base = _infer_from_path(path)
    method = _method_note(path, df)

    mcol = _first_col(df, METRIC_COLS)
    pcol = _first_col(df, POINT_COLS)
    if not mcol or not pcol:
        # wide format e.g. transportability_auroc_summary
        if "model" in df.columns or "Model" in str(df.columns[0]):
            rows = []
            model_c = "model" if "model" in df.columns else df.columns[0]
            for _, r in df.iterrows():
                model = r[model_c]
                for c in df.columns:
                    if c == model_c:
                        continue
                    rows.append({
                        **base,
                        "model": str(model),
                        "metric": "auroc",
                        "scenario": c,
                        "point_estimate": r[c],
                        "ci_lower": "",
                        "ci_upper": "",
                        "threshold_type": "",
                        "threshold_value": "",
                        "method_notes": method,
                    })
            return rows
        return []

    ccol = _first_col(df, COHORT_COLS)
    mocol = _first_col(df, MODEL_COLS)
    ocol = _first_col(df, OUTCOME_COLS)
    lcol = _first_col(df, LO_COLS)
    hcol = _first_col(df, HI_COLS)
    ttype = "threshold_type" if "threshold_type" in df.columns else None
    tval = "threshold_value" if "threshold_value" in df.columns else None
    scen = "scenario" if "scenario" in df.columns else None
    wspec = "weight_spec" if "weight_spec" in df.columns else None
    defin = "definition" if "definition" in df.columns else None

    rows = []
    for _, r in df.iterrows():
        row = {
            **base,
            "cohort": str(r[ccol]) if ccol and pd.notna(r.get(ccol)) else base["cohort"],
            "model": str(r[mocol]) if mocol and pd.notna(r.get(mocol)) else base["model"],
            "outcome": str(r[ocol]) if ocol and pd.notna(r.get(ocol)) else base["outcome"],
            "scenario": str(r[scen]) if scen and pd.notna(r.get(scen)) else base["scenario"],
            "weight_spec": str(r[wspec]) if wspec and pd.notna(r.get(wspec)) else base["weight_spec"],
            "definition": str(r[defin]) if defin and pd.notna(r.get(defin)) else base["definition"],
            "metric": str(r[mcol]),
            "point_estimate": r[pcol],
            "ci_lower": r[lcol] if lcol and pd.notna(r.get(lcol)) else "",
            "ci_upper": r[hcol] if hcol and pd.notna(r.get(hcol)) else "",
            "threshold_type": str(r[ttype]) if ttype and pd.notna(r.get(ttype)) else "",
            "threshold_value": r[tval] if tval and pd.notna(r.get(tval)) else "",
            "method_notes": method,
        }
        rows.append(row)
    return rows


def main() -> None:
    all_rows: list[dict] = []
    csv_paths = sorted(OUT.rglob("*.csv"))
    for p in csv_paths:
        if p.name.startswith("MASTER_RESULTS"):
            continue
        if any(s in p.parts for s in SKIP_DIRS):
            continue
        if SKIP_PATTERNS.search(p.name):
            continue
        all_rows.extend(flatten_csv(p))

    manifest = pd.DataFrame(all_rows)
    manifest.to_csv(MANIFEST, index=False)

    # Build summary markdown
    lines = [
        "# Master results inventory",
        "",
        f"**Total metric rows:** {len(manifest):,}",
        f"**Source CSV files scanned:** {len(csv_paths)}",
        f"**Full long-form data:** `outputs/MASTER_RESULTS_MANIFEST.csv`",
        "",
        "## Phases / pipelines",
        "",
    ]
    if len(manifest):
        phase_counts = manifest.groupby("phase").size().sort_values(ascending=False)
        for ph, n in phase_counts.items():
            lines.append(f"- `{ph}`: {n:,} metric rows")
        lines.extend(["", "## Metric types recorded", ""])
        for m in sorted(manifest["metric"].dropna().unique()):
            lines.append(f"- `{m}`")
        lines.extend(["", "## Unique models", ""])
        for m in sorted(manifest["model"].dropna().unique()):
            if m:
                lines.append(f"- `{m}`")

    SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {MANIFEST} ({len(manifest)} rows)")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
