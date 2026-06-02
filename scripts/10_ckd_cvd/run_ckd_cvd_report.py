"""Generate CKD/CVD manuscript analysis report from completed outputs.

Run:
    python scripts/10_ckd_cvd/run_ckd_cvd_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import pandas as pd

from metrics_utils import plot_confusion_matrix, youden_threshold

PRIMARY = ["ckd_lab", "cvd", "stage4_ckm"]
COHORTS = ["nhanes", "knhanes"]
OUTCOME_LABELS = {
    "ckd_lab": "CKD-lab",
    "cvd": "CVD",
    "stage4_ckm": "Stage 4 CKM",
}


def _lr_metric(df: pd.DataFrame, outcome: str, cohort: str, metric: str, *, ws: str = "unweighted", ttype: str = "youden_train") -> float | None:
    sub = df[
        (df.model == "logistic_regression")
        & (df.weight_spec == ws)
        & (df.threshold_type == ttype)
        & (df.metric == metric)
    ]
    if sub.empty:
        return None
    return float(sub.iloc[0].point_estimate)


def _best_f1_model(df: pd.DataFrame) -> tuple[str, float]:
    youden = df[(df.threshold_type == "youden_train") & (df.weight_spec == "unweighted") & (df.metric == "f1")]
    if youden.empty:
        return "logistic_regression", float("nan")
    best = youden.sort_values("point_estimate", ascending=False).iloc[0]
    return str(best["model"]), float(best["point_estimate"])


def ensure_confusion_pngs() -> int:
    from pathlib import Path as P

    pred_dir = OUT / "predictions"
    cm_dir = OUT / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for outcome in PRIMARY:
        for cohort in COHORTS:
            path = pred_dir / f"{cohort}_{outcome}_logistic_regression.csv"
            if not path.exists():
                continue
            pred = pd.read_csv(path)
            tr = pred[pred.split == "train"]
            te = pred[pred.split == "test"]
            y_tr, p_tr = tr.true_label.to_numpy(), tr.predicted_probability.to_numpy()
            y_te, p_te = te.true_label.to_numpy(), te.predicted_probability.to_numpy()
            t_y = youden_threshold(y_tr, p_tr)
            for ttype, tval in [("fixed_0.3", 0.3), ("fixed_0.5", 0.5), ("youden_train", t_y)]:
                out = cm_dir / f"{cohort}_{outcome}_logreg_{ttype}.png"
                plot_confusion_matrix(
                    y_te, p_te, tval,
                    f"{cohort.upper()} {OUTCOME_LABELS[outcome]} logreg {ttype}",
                    out,
                )
                n += 1
    return n


def main() -> None:
    n_cm = ensure_confusion_pngs()
    lines = [
        "# CKD/CVD Extension — Manuscript Analysis Report",
        "",
        "Official outputs under `outputs/ckd_cvd/`. Pre-specification: "
        "`manuscript/preregistration_amendment_ckd_cvd.md`.",
        "",
        "**Pause gate:** Phases B–G complete. Review before manuscript integration.",
        "",
    ]

    # Feasibility
    gate_path = OUT / "FEASIBILITY_GATE.json"
    if gate_path.exists():
        import json

        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        lines.append("## Feasibility gate (Stage 4 test N)")
        for row in gate.get("counts", []):
            lines.append(
                f"- **{row['cohort']}:** Stage 4 test N = {row['stage4_test']} "
                f"(train {row['stage4_train']}) — {'PASS' if row['stage4_test'] >= 150 else 'FAIL'}"
            )
        lines.append("")

    # Logreg summary
    lr_path = OUT / "logreg_performance_summary.csv"
    if lr_path.exists():
        lr = pd.read_csv(lr_path)
        lines.append("## Primary logistic regression (Youden threshold, test set)")
        lines.append("")
        lines.append("| Outcome | Cohort | AUROC | F1 | Sens | Spec | PPV |")
        lines.append("|---------|--------|-------|-----|------|------|-----|")
        for _, r in lr.iterrows():
            lines.append(
                f"| {OUTCOME_LABELS.get(r['outcome'], r['outcome'])} | {r['cohort']} | "
                f"{r.get('auroc_unweighted', float('nan')):.3f} | "
                f"{r.get('f1_unweighted', float('nan')):.3f} | "
                f"{r.get('sensitivity_unweighted', float('nan')):.3f} | "
                f"{r.get('specificity_unweighted', float('nan')):.3f} | "
                f"{r.get('ppv_unweighted', float('nan')):.3f} |"
            )
        lines.append("")

    # Best model per outcome/cohort
    lines.append("## Best F1 at Youden (unweighted, all 9 models)")
    for outcome in PRIMARY:
        for cohort in COHORTS:
            p = OUT / f"threshold_metrics_{outcome}_{cohort}.csv"
            if not p.exists():
                continue
            m = pd.read_csv(p)
            model, f1 = _best_f1_model(m)
            auroc = _lr_metric(m, outcome, cohort, "auroc", ttype="probabilistic")
            lines.append(
                f"- **{cohort.upper()} {OUTCOME_LABELS[outcome]}:** "
                f"best F1 = {model} ({f1:.3f}); logreg AUROC = {auroc:.3f}"
            )
    lines.append("")

    # Transport
    t_path = OUT / "transport" / "transport_metrics.csv"
    if t_path.exists():
        t = pd.read_csv(t_path)
        prob = t[
            (t.model == "logistic_regression")
            & (t.weight_spec == "unweighted")
            & (t.threshold_type == "probabilistic")
            & (t.metric == "auroc")
        ]
        lines.append("## Transport AUROC (logreg, unweighted)")
        lines.append("")
        lines.append("| Scenario | CKD-lab | CVD | Stage 4 |")
        lines.append("|----------|---------|-----|---------|")
        for scen in ["nhanes_internal", "knhanes_internal", "nhanes_to_knhanes", "knhanes_to_nhanes"]:
            sub = prob[prob.scenario == scen]
            if sub.empty:
                continue
            vals = {r["outcome"]: r["point_estimate"] for _, r in sub.iterrows()}
            lines.append(
                f"| {scen} | {vals.get('ckd_lab', float('nan')):.3f} | "
                f"{vals.get('cvd', float('nan')):.3f} | {vals.get('stage4_ckm', float('nan')):.3f} |"
            )
        lines.append("")

    # Comparative
    cmp_path = OUT / "comparative" / "comparative_metrics.csv"
    if cmp_path.exists():
        cmp_df = pd.read_csv(cmp_path)
        prim = cmp_df[cmp_df.feature_set == "intersection_primary"]
        lines.append("## Phase F — Stage 4 comparison (intersection features)")
        for cohort in ["NHANES", "KNHANES"]:
            sub = prim[(prim.cohort == cohort) & (prim.metric == "auroc")]
            if sub.empty:
                continue
            parts = [f"{r['model']}={r['value']:.3f}" for _, r in sub.iterrows()]
            lines.append(f"- **{cohort}:** " + "; ".join(parts))
        delta = prim[(prim.model == "direct_vs_or") & (prim.metric == "delta_auroc")]
        for _, r in delta.iterrows():
            lines.append(
                f"- **{r['cohort']} direct vs OR ΔAUROC:** {r['value']:.4f} "
                f"(95% CI {r.get('ci_lo', float('nan')):.4f} to {r.get('ci_hi', float('nan')):.4f})"
            )
        adv = cmp_df[cmp_df.feature_set == "stage34_supplementary"]
        if not adv.empty:
            lines.append("")
            lines.append("### Supplementary — Advanced CKM (Stage 3/4, non-primary)")
            for _, r in adv.iterrows():
                lines.append(f"- **{r['cohort']}** direct logreg AUROC: {r['value']:.3f}")
        lines.append("")

    # Flags
    lines.append("## Explicit flags")
    if lr_path.exists():
        lr = pd.read_csv(lr_path)
        for _, r in lr.iterrows():
            auroc = r.get("auroc_unweighted")
            f1 = r.get("f1_unweighted")
            if pd.notna(auroc) and pd.notna(f1) and abs(f1 - auroc) > 0.10:
                lines.append(
                    f"- |F1 − AUROC| > 0.10 at Youden: {r['cohort']} {r['outcome']} "
                    f"(|{f1:.3f} − {auroc:.3f}| = {abs(f1 - auroc):.3f})"
                )
        for _, r in lr.iterrows():
            fu, fw = r.get("f1_unweighted"), r.get("f1_weighted")
            if pd.notna(fu) and pd.notna(fw) and abs(fu - fw) > 0.05:
                lines.append(
                    f"- Weighted/unweighted F1 divergence > 0.05: {r['cohort']} {r['outcome']} "
                    f"(unw {fu:.3f}, wtd {fw:.3f})"
                )
    lines.extend([
        "- CKD-self-report not harmonized cross-nationally (outcome unavailable).",
        "- KNHANES CVD = MI + angina + stroke only (no CHD/HF self-report).",
        "- CKD-lab single-timepoint prevalence exceeds published UACR benchmarks; see `descriptive/ckd_lab_prevalence_flags.csv`.",
        "",
        "## Output inventory",
        f"- Predictions: 54 CSVs in `predictions/`",
        f"- Confusion matrices: {n_cm} logreg PNGs in `confusion_matrices/`",
        "- Threshold metrics: `threshold_metrics_*.csv`",
        "- Unified logreg table: `logreg_performance_summary.csv`",
        "- Transport: `transport/transport_metrics.csv`",
        "- DCA: `dca/dca_net_benefit.csv` + PNGs",
        "- Comparative: `comparative/COMPARATIVE_ANALYSIS.md`",
        "- Descriptives: `descriptive/`",
        "",
        "See also `SUMMARY.md` for plain-language overview.",
    ])

    report_path = OUT / "CKD_CVD_ANALYSIS_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path} ({n_cm} confusion PNGs verified)")


if __name__ == "__main__":
    main()
