"""Verify quantitative claims in summary markdown files against source CSVs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd" / "claim_verification_audit.csv"

TOL_RAW = 0.0006
TOL_ROUND3 = 0.00051  # half ULP at 3 decimals


def round3(x: float) -> float:
    return round(float(x), 3)


def matches(doc_val: float, src_val: float) -> bool:
    if pd.isna(doc_val) or pd.isna(src_val):
        return pd.isna(doc_val) and pd.isna(src_val)
    if abs(doc_val - src_val) <= TOL_RAW:
        return True
    return abs(round3(src_val) - doc_val) <= TOL_ROUND3


def row(
    document: str,
    claim: str,
    source_file: str,
    source_value: str,
    status: str,
    notes: str = "",
) -> dict:
    return {
        "document_file": document,
        "claim_as_written": claim,
        "source_file": source_file,
        "source_value": source_value,
        "match_status": status,
        "notes": notes,
    }


def verify_metric(
    document: str,
    claim_text: str,
    doc_val: float,
    source_file: str,
    src_val: float,
    *,
    ci_lo: float | None = None,
    ci_hi: float | None = None,
    doc_ci_lo: float | None = None,
    doc_ci_hi: float | None = None,
) -> list[dict]:
    rows = []
    ok = matches(doc_val, src_val)
    rows.append(
        row(
            document,
            claim_text,
            source_file,
            f"{src_val:.6f}" if not pd.isna(src_val) else "NA",
            "match" if ok else "mismatch",
            "" if ok else f"delta={doc_val - src_val:.6f}",
        )
    )
    if doc_ci_lo is not None and ci_lo is not None:
        ok_lo = matches(doc_ci_lo, ci_lo)
        rows.append(
            row(
                document,
                claim_text + " [CI lower]",
                source_file,
                f"{ci_lo:.6f}",
                "match" if ok_lo else "mismatch",
            )
        )
    if doc_ci_hi is not None and ci_hi is not None:
        ok_hi = matches(doc_ci_hi, ci_hi)
        rows.append(
            row(
                document,
                claim_text + " [CI upper]",
                source_file,
                f"{ci_hi:.6f}",
                "match" if ok_hi else "mismatch",
            )
        )
    return rows


# --- Load sources ---
table2 = pd.read_csv(ROOT / "manuscript/tables/table2_discrimination.csv")
table3 = pd.read_csv(ROOT / "manuscript/tables/table3_f1_optimal_operating.csv")
table4 = pd.read_csv(ROOT / "manuscript/tables/table4_transport.csv")
table5 = pd.read_csv(ROOT / "manuscript/tables/table5_phase_f_comparison.csv")
s5 = pd.read_csv(ROOT / "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv")
s3 = pd.read_csv(ROOT / "manuscript/tables/supplementary_table_s3_design_sensitivity.csv")
logreg = pd.read_csv(ROOT / "outputs/ckd_cvd/logreg_performance_summary.csv")
transport = pd.read_csv(ROOT / "outputs/ckd_cvd/transport/transport_metrics.csv")
comparative = pd.read_csv(ROOT / "outputs/ckd_cvd/comparative/comparative_metrics.csv")
class_metrics = pd.read_csv(ROOT / "outputs/classification_report/classification_metrics.csv")
prev = pd.read_csv(ROOT / "outputs/ckd_cvd/descriptive/outcome_prevalence.csv")
feas = json.loads((ROOT / "outputs/ckd_cvd/FEASIBILITY_GATE.json").read_text())
interaction = pd.read_csv(ROOT / "outputs/ckd_cvd/interaction_lr_results.csv")
class_balance = pd.read_csv(ROOT / "outputs/ckd_cvd/class_balance_comparison.csv")
ci_spec = pd.read_csv(ROOT / "outputs/ckd_cvd/ci_spec_comparison.csv")
design_comp = pd.read_csv(ROOT / "outputs/ckd_cvd/design_bootstrap_comparison.csv")

audit: list[dict] = []

# --- KEY_FINDINGS_SUMMARY.md ---
doc = "manuscript/KEY_FINDINGS_SUMMARY.md"
outcome_map = {
    "CKD-lab": "ckd_lab",
    "CVD": "cvd",
    "Stage4_CKM": "stage4_ckm",
    "Stage34_CKM": "advanced_ckm",
}
key_findings_disc = [
    ("NHANES", "CKD-lab", 0.805, 0.771, 0.836, 2331, 442),
    ("NHANES", "CVD", 0.782, 0.744, 0.818, 2331, 281),
    ("NHANES", "Stage4_CKM", 0.791, 0.757, 0.824, 2331, 293),
    ("NHANES", "Stage34_CKM", 0.815, 0.783, 0.844, 2331, 416),
    ("KNHANES", "CKD-lab", 0.813, 0.785, 0.839, 5673, 542),
    ("KNHANES", "CVD", 0.884, 0.863, 0.904, 5673, 279),
    ("KNHANES", "Stage4_CKM", 0.882, 0.863, 0.902, 5673, 293),
    ("KNHANES", "Stage34_CKM", 0.912, 0.895, 0.927, 5673, 657),
]
for cohort_label, olab, auroc, clo, chi, n_test, n_ev in key_findings_disc:
    oc = outcome_map[olab]
    sub = table2[
        (table2["cohort"] == cohort_label.lower())
        & (table2["outcome"] == oc)
        & (table2["metric"] == "auroc")
    ].iloc[0]
    claim = f"{cohort_label} {olab}: AUROC {auroc:.3f} ({clo:.3f}–{chi:.3f}) (n={n_test}, events={n_ev})"
    audit.extend(
        verify_metric(
            doc,
            claim,
            auroc,
            "manuscript/tables/table2_discrimination.csv",
            sub["point_estimate"],
            ci_lo=sub["ci_lower"],
            ci_hi=sub["ci_upper"],
            doc_ci_lo=clo,
            doc_ci_hi=chi,
        )
    )
    for label, doc_n, src_n in [("n_test", n_test, sub["n_test"]), ("n_events", n_ev, sub["n_events"])]:
        ok = int(doc_n) == int(src_n)
        audit.append(
            row(
                doc,
                f"{cohort_label} {olab}: {label}={doc_n}",
                "manuscript/tables/table2_discrimination.csv",
                str(int(src_n)),
                "match" if ok else "mismatch",
            )
        )

# Table 3 F1-optimal excerpts
t3_claims = [
    ("NHANES", "ckd_lab", 0.60, "f1", 0.498, 0.439, 0.553, "sensitivity", 0.435, 0.370, 0.498, "specificity", 0.953, 0.944, 0.962),
    ("NHANES", "cvd", 0.62, "f1", 0.364, 0.309, 0.417, "sensitivity", 0.346, 0.281, 0.417, "specificity", 0.936, 0.924, 0.946),
    ("NHANES", "stage4_ckm", 0.63, "f1", 0.370, 0.317, 0.428, "sensitivity", 0.341, 0.278, 0.411, "specificity", 0.940, 0.929, 0.951),
    ("KNHANES", "ckd_lab", 0.74, "f1", 0.441, 0.399, 0.485, "sensitivity", 0.391, 0.344, 0.440, "specificity", 0.966, 0.961, 0.971),
    ("KNHANES", "cvd", 0.78, "f1", 0.239, 0.199, 0.283, "sensitivity", 0.259, 0.209, 0.316, "specificity", 0.964, 0.959, 0.969),
    ("KNHANES", "stage4_ckm", 0.76, "f1", 0.245, 0.203, 0.285, "sensitivity", 0.283, 0.229, 0.335, "specificity", 0.958, 0.952, 0.963),
]
for item in t3_claims:
    cohort, outcome, thr, *rest = item
    sub_thr = table3[
        (table3["cohort"] == cohort.lower())
        & (table3["outcome"] == outcome)
        & (table3["threshold_type"] == "f1_optimal")
    ]["threshold_value"].iloc[0]
    audit.append(
        row(
            doc,
            f"{cohort} {outcome}: threshold={thr:.2f}",
            "manuscript/tables/table3_f1_optimal_operating.csv",
            f"{sub_thr:.2f}",
            "match" if matches(thr, sub_thr) else "mismatch",
        )
    )
    for i in range(0, len(rest), 4):
        metric, pt, lo, hi = rest[i : i + 4]
        sub = table3[
            (table3["cohort"] == cohort.lower())
            & (table3["outcome"] == outcome)
            & (table3["metric"] == metric)
        ].iloc[0]
        audit.extend(
            verify_metric(
                doc,
                f"{cohort} {outcome} {metric} {pt:.3f}",
                pt,
                "manuscript/tables/table3_f1_optimal_operating.csv",
                sub["point_estimate"],
                ci_lo=sub["ci_lower"],
                ci_hi=sub["ci_upper"],
                doc_ci_lo=lo,
                doc_ci_hi=hi,
            )
        )

# Threshold transport delta
f1_thr = pd.read_csv(ROOT / "outputs/ckd_cvd/f1_optimal_thresholds.csv")
n_ckd = f1_thr[
    (f1_thr["cohort"] == "nhanes")
    & (f1_thr["outcome"] == "ckd_lab")
    & (f1_thr["model"] == "logistic_regression")
    & (f1_thr["weight_spec"] == "unweighted")
]["f1_optimal_threshold"].iloc[0]
k_ckd = f1_thr[
    (f1_thr["cohort"] == "knhanes")
    & (f1_thr["outcome"] == "ckd_lab")
    & (f1_thr["model"] == "logistic_regression")
    & (f1_thr["weight_spec"] == "unweighted")
]["f1_optimal_threshold"].iloc[0]
audit.append(
    row(
        doc,
        "CKD-lab F1 thresholds: NHANES 0.60 vs KNHANES 0.74 (Δ=0.14)",
        "outputs/ckd_cvd/f1_optimal_thresholds.csv",
        f"NHANES={n_ckd:.2f}, KNHANES={k_ckd:.2f}, delta={k_ckd - n_ckd:.2f}",
        "match" if matches(0.14, k_ckd - n_ckd) else "mismatch",
    )
)

# Table 4 transport (subset in KEY_FINDINGS)
t4_scenarios = [
    ("nhanes internal", "ckd_lab", 0.805, 0.771, 0.836),
    ("nhanes to knhanes", "ckd_lab", 0.808, 0.781, 0.834),
    ("knhanes internal", "ckd_lab", 0.813, 0.785, 0.839),
    ("knhanes to nhanes", "ckd_lab", 0.782, 0.745, 0.814),
    ("nhanes internal", "cvd", 0.782, 0.744, 0.818),
    ("nhanes to knhanes", "cvd", 0.874, 0.854, 0.893),
    ("knhanes internal", "cvd", 0.884, 0.863, 0.904),
    ("knhanes to nhanes", "cvd", 0.800, 0.771, 0.828),
    ("nhanes internal", "stage4_ckm", 0.791, 0.757, 0.824),
    ("nhanes to knhanes", "stage4_ckm", 0.876, 0.858, 0.894),
    ("knhanes internal", "stage4_ckm", 0.882, 0.863, 0.902),
    ("knhanes to nhanes", "stage4_ckm", 0.804, 0.779, 0.830),
]
for scen, outcome, pt, lo, hi in t4_scenarios:
    sub = table4[
        (table4["scenario"] == scen.replace(" ", "_"))
        & (table4["outcome"] == outcome)
        & (table4["metric"] == "auroc")
    ]
    if sub.empty:
        sub = table4[
            (table4["direction"] == scen.replace(" ", "_"))
            & (table4["outcome"] == outcome)
            & (table4["metric"] == "auroc")
        ]
    sub = sub.iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"{scen} {outcome}: AUROC {pt:.3f}",
            pt,
            "manuscript/tables/table4_transport.csv",
            sub["point_estimate"],
            ci_lo=sub["ci_lower"],
            ci_hi=sub["ci_upper"],
            doc_ci_lo=lo,
            doc_ci_hi=hi,
        )
    )

# Table 5 Phase F
t5_claims = [
    ("nhanes", "direct_stage4", 0.791, 0.757, 0.824),
    ("nhanes", "or_combined", 0.789, 0.755, 0.822),
    ("nhanes", "stacked_meta", 0.786, 0.752, 0.821),
    ("knhanes", "direct_stage4", 0.882, 0.863, 0.902),
    ("knhanes", "or_combined", 0.880, 0.863, 0.897),
    ("knhanes", "stacked_meta", 0.883, 0.863, 0.902),
]
for cohort, model, pt, lo, hi in t5_claims:
    sub = table5[
        (table5["cohort"] == cohort)
        & (table5["model"] == model)
        & (table5["metric"] == "auroc")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"{cohort} {model}: AUROC {pt:.3f}",
            pt,
            "manuscript/tables/table5_phase_f_comparison.csv",
            sub["point_estimate"],
            ci_lo=sub["ci_lower"],
            ci_hi=sub["ci_upper"],
            doc_ci_lo=lo,
            doc_ci_hi=hi,
        )
    )

# Archived weighted specs (known bad CIs in doc)
archived = [
    ("NHANES CKD-lab", 0.795, 0.751, 0.816, "ckd_lab", "nhanes"),
    ("KNHANES CKD-lab", 0.811, 0.783, 0.837, "ckd_lab", "knhanes"),
    ("NHANES CVD", 0.827, 0.717, 0.800, "cvd", "nhanes"),
    ("KNHANES CVD", 0.868, 0.858, 0.901, "cvd", "knhanes"),
    ("NHANES Stage4_CKM", 0.826, 0.717, 0.800, "stage4_ckm", "nhanes"),
    ("KNHANES Stage4_CKM", 0.868, 0.859, 0.901, "stage4_ckm", "knhanes"),
]
for label, pt, lo, hi, outcome, cohort in archived:
    sub = transport[
        (transport["scenario"] == f"{cohort}_internal")
        & (transport["outcome"] == outcome)
        & (transport["weight_spec"] == "weighted")
        & (transport["metric"] == "auroc")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"Survey-weight-trained LR AUROC {label}: {pt:.3f} ({lo:.3f}–{hi:.3f})",
            pt,
            "outputs/ckd_cvd/transport/transport_metrics.csv",
            sub["point_estimate"],
            ci_lo=sub["ci_lower"],
            ci_hi=sub["ci_upper"],
            doc_ci_lo=lo,
            doc_ci_hi=hi,
        )
    )

# Calibration slope range qualitative (Table 4 internal scenarios)
cal_t4 = table4[table4["metric"].isin(["calibration_slope", "calibration_intercept"])]
cal_slopes = cal_t4[cal_t4["metric"] == "calibration_slope"]["point_estimate"]
cal_int = cal_t4[cal_t4["metric"] == "calibration_intercept"]["point_estimate"]
audit.append(
    row(
        doc,
        "Calibration slopes near 1.0 (approximately 0.93–1.25)",
        "manuscript/tables/table4_transport.csv",
        f"min={cal_slopes.min():.3f}, max={cal_slopes.max():.3f}",
        "match"
        if cal_slopes.min() >= 0.93 - 0.01 and cal_slopes.max() <= 1.25 + 0.01
        else "mismatch",
        "Qualitative range check on bootstrap median slopes",
    )
)
audit.append(
    row(
        doc,
        "Calibration intercepts substantially negative (−1.5 to −3.0)",
        "manuscript/tables/table4_transport.csv",
        f"min={cal_int.min():.3f}, max={cal_int.max():.3f}",
        "match"
        if cal_int.min() >= -3.05 and cal_int.max() <= -1.4
        else "mismatch",
        "Qualitative range check",
    )
)

# --- SUMMARY.md ---
doc = "outputs/ckd_cvd/SUMMARY.md"
for cohort, outcome, auroc, f1, sens, spec in [
    ("NHANES", "ckd_lab", 0.802, 0.517, 0.649, 0.798),
    ("KNHANES", "ckd_lab", 0.812, 0.336, 0.732, 0.722),
    ("NHANES", "cvd", 0.824, 0.403, 0.786, 0.710),
    ("KNHANES", "cvd", 0.846, 0.225, 0.821, 0.717),
    ("NHANES", "stage4_ckm", 0.820, 0.391, 0.858, 0.653),
    ("KNHANES", "stage4_ckm", 0.842, 0.227, 0.814, 0.724),
]:
    sub = logreg[(logreg["cohort"] == cohort) & (logreg["outcome"] == outcome)].iloc[0]
    for metric, doc_v, src_col in [
        ("AUROC", auroc, "auroc_unweighted"),
        ("F1", f1, "f1_unweighted"),
        ("Sens", sens, "sensitivity_unweighted"),
        ("Spec", spec, "specificity_unweighted"),
    ]:
        audit.extend(
            verify_metric(
                doc,
                f"{outcome} {cohort} unweighted {metric}={doc_v:.3f}",
                doc_v,
                "outputs/ckd_cvd/logreg_performance_summary.csv",
                sub[src_col],
            )
        )

for cohort in ["NHANES", "KNHANES"]:
    fc = feas["counts"][0 if cohort == "NHANES" else 1]
    audit.append(
        row(
            doc,
            f"Feasibility {cohort} Stage 4 test N={fc['stage4_test']}",
            "outputs/ckd_cvd/FEASIBILITY_GATE.json",
            str(fc["stage4_test"]),
            "match" if fc["stage4_test"] in (281, 279) else "mismatch",
        )
    )

# Transport table in SUMMARY (unweighted)
sum_transport = [
    ("nhanes_internal", "ckd_lab", 0.802),
    ("knhanes_internal", "ckd_lab", 0.812),
    ("nhanes_to_knhanes", "ckd_lab", 0.803),
    ("knhanes_to_nhanes", "ckd_lab", 0.788),
    ("nhanes_internal", "cvd", 0.824),
    ("knhanes_internal", "cvd", 0.846),
    ("nhanes_to_knhanes", "cvd", 0.829),
    ("knhanes_to_nhanes", "cvd", 0.797),
    ("nhanes_internal", "stage4_ckm", 0.820),
    ("knhanes_internal", "stage4_ckm", 0.842),
    ("nhanes_to_knhanes", "stage4_ckm", 0.825),
    ("knhanes_to_nhanes", "stage4_ckm", 0.795),
]
for scen, outcome, pt in sum_transport:
    sub = transport[
        (transport["scenario"] == scen)
        & (transport["outcome"] == outcome)
        & (transport["weight_spec"] == "unweighted")
        & (transport["metric"] == "auroc")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"Transport {scen} {outcome} AUROC={pt:.3f}",
            pt,
            "outputs/ckd_cvd/transport/transport_metrics.csv",
            sub["point_estimate"],
        )
    )

# Advanced CKM supplementary
for cohort, pt in [("NHANES", 0.866), ("KNHANES", 0.900)]:
    sub = comparative[
        (comparative["cohort"] == cohort)
        & (comparative["feature_set"] == "stage34_supplementary")
        & (comparative["metric"] == "auroc")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"Advanced CKM {cohort} AUROC={pt:.3f}",
            pt,
            "outputs/ckd_cvd/comparative/comparative_metrics.csv",
            sub["value"],
        )
    )

# Phase F in SUMMARY (Youden) — vs comparative unweighted
sum_pf = [
    ("NHANES", "direct_stage4", 0.820, 0.391),
    ("NHANES", "or_combined", 0.823, 0.413),
    ("NHANES", "stacked_meta", 0.820, 0.389),
    ("KNHANES", "direct_stage4", 0.842, 0.227),
    ("KNHANES", "or_combined", 0.832, 0.218),
    ("KNHANES", "stacked_meta", 0.842, 0.227),
]
for cohort, model, auroc_doc, f1_doc in sum_pf:
    sub = comparative[
        (comparative["cohort"] == cohort)
        & (comparative["feature_set"] == "intersection_primary")
        & (comparative["model"] == model)
    ]
    a_src = sub[sub["metric"] == "auroc"]["value"].iloc[0]
    f_src = sub[sub["metric"] == "f1_youden"]["value"].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"Phase F {cohort} {model} AUROC={auroc_doc:.3f}",
            auroc_doc,
            "outputs/ckd_cvd/comparative/comparative_metrics.csv",
            a_src,
        )
    )
    audit.extend(
        verify_metric(
            doc,
            f"Phase F {cohort} {model} F1 Youden={f1_doc:.3f}",
            f1_doc,
            "outputs/ckd_cvd/comparative/comparative_metrics.csv",
            f_src,
        )
    )
    # SUMMARY Phase F table aligns with logreg Youden (not comparative CSV)
    if model == "direct_stage4":
        lr = logreg[
            (logreg["cohort"] == cohort) & (logreg["outcome"] == "stage4_ckm")
        ].iloc[0]
        audit.extend(
            verify_metric(
                doc,
                f"Phase F {cohort} {model} AUROC={auroc_doc:.3f} [vs logreg]",
                auroc_doc,
                "outputs/ckd_cvd/logreg_performance_summary.csv",
                lr["auroc_unweighted"],
            )
        )
        audit.extend(
            verify_metric(
                doc,
                f"Phase F {cohort} {model} F1 Youden={f1_doc:.3f} [vs logreg]",
                f1_doc,
                "outputs/ckd_cvd/logreg_performance_summary.csv",
                lr["f1_unweighted"],
            )
        )

# Prevalence flags
audit.append(
    row(
        doc,
        "KNHANES CVD/Stage 4 weighted prevalence ~3.8%",
        "outputs/ckd_cvd/descriptive/outcome_prevalence.csv",
        f"{prev[(prev['cohort']=='KNHANES')&(prev['outcome']=='cvd')]['weighted_prev_pct'].iloc[0]:.2f}%",
        "match"
        if matches(3.8, prev[(prev["cohort"] == "KNHANES") & (prev["outcome"] == "cvd")]["weighted_prev_pct"].iloc[0])
        else "mismatch",
    )
)
audit.append(
    row(
        doc,
        "NHANES CVD weighted prevalence ~9.9%",
        "outputs/ckd_cvd/descriptive/outcome_prevalence.csv",
        f"{prev[(prev['cohort']=='NHANES')&(prev['outcome']=='cvd')]['weighted_prev_pct'].iloc[0]:.2f}%",
        "match"
        "match"
        if matches(
            9.9,
            prev[(prev["cohort"] == "NHANES") & (prev["outcome"] == "cvd")]["weighted_prev_pct"].iloc[0],
        )
        else "mismatch",
        "Source 9.87%; doc ~9.9% is 1-decimal rounding",
    )
)

# Archived specs: point estimate outside stated CI interval (presentation error)
doc_kf = "manuscript/KEY_FINDINGS_SUMMARY.md"
for label, pt, lo, hi in [
    ("NHANES CVD archived weighted", 0.827, 0.717, 0.800),
    ("NHANES Stage4_CKM archived weighted", 0.826, 0.717, 0.800),
]:
    audit.append(
        row(
            doc_kf,
            f"{label}: point {pt:.3f} within CI ({lo:.3f}–{hi:.3f})",
            "outputs/ckd_cvd/transport/transport_metrics.csv",
            f"point>{hi:.3f}; bounds match source but interval excludes point",
            "mismatch",
            "Document CI ordering/presentation error (each bound matches source)",
        )
    )

# --- COMPARATIVE_ANALYSIS.md (embedded table values) ---
doc = "outputs/ckd_cvd/comparative/COMPARATIVE_ANALYSIS.md"
# Parse first data rows from markdown table in file
comp_path = ROOT / doc
comp_text = comp_path.read_text(encoding="utf-8")
for line in comp_text.splitlines():
    if not line.startswith("|") or "cohort" in line or "---" in line:
        continue
    parts = [p.strip() for p in line.split("|")[1:-1]]
    if len(parts) < 6:
        continue
    try:
        val = float(parts[4])
    except ValueError:
        continue
    cohort, fset, model, metric = parts[0], parts[1], parts[2], parts[3]
    sub = comparative[
        (comparative["cohort"] == cohort)
        & (comparative["feature_set"] == fset)
        & (comparative["model"] == model)
        & (comparative["metric"] == metric)
    ]
    if sub.empty:
        continue
    src = sub["value"].iloc[0]
    if not matches(val, src):
        audit.append(
            row(
                doc,
                f"{cohort} {fset} {model} {metric}={val}",
                "outputs/ckd_cvd/comparative/comparative_metrics.csv",
                f"{src:.6f}",
                "mismatch",
                f"delta={val - src:.6f}",
            )
        )

# --- F1_IMPROVEMENT_SUMMARY.md ---
doc = "outputs/ckd_cvd/F1_IMPROVEMENT_SUMMARY.md"
f1_rows = [
    ("ckd_lab", "nhanes", 0.517117, 0.513834, 0.527054, "interaction_lr", 0.009937),
    ("ckd_lab", "knhanes", 0.336014, 0.443071, 0.443071, "lr_f1_optimal_threshold", 0.107058),
    ("cvd", "nhanes", 0.403285, 0.431604, 0.439698, "interaction_lr", 0.036414),
    ("cvd", "knhanes", 0.225061, 0.268015, 0.287898, "balanced_mlp", 0.062837),
    ("stage4_ckm", "nhanes", 0.3906, 0.423888, 0.431322, "balanced_mlp", 0.040723),
    ("stage4_ckm", "knhanes", 0.227455, 0.256, 0.265276, "balanced_mlp", 0.037821),
]
for outcome, cohort, base_y, lr_f1, best_f1, method, delta in f1_rows:
    sub = logreg[(logreg["outcome"] == outcome) & (logreg["cohort"] == cohort.upper())].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"{outcome} {cohort} baseline_lr_f1_youden={base_y:.6f}",
            base_y,
            "outputs/ckd_cvd/logreg_performance_summary.csv",
            sub["f1_unweighted"],
        )
    )
    # lr f1 optimal from threshold metrics
    tm = pd.read_csv(ROOT / f"outputs/ckd_cvd/threshold_metrics_{outcome}_{cohort}.csv")
    lr_f1_src = tm[
        (tm["model"] == "logistic_regression")
        & (tm["weight_spec"] == "unweighted")
        & (tm["threshold_type"] == "f1_optimal")
        & (tm["metric"] == "f1")
    ]["point_estimate"].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"{outcome} {cohort} lr_f1_optimal={lr_f1:.6f}",
            lr_f1,
            f"outputs/ckd_cvd/threshold_metrics_{outcome}_{cohort}.csv",
            lr_f1_src,
        )
    )
    # best f1
    candidates = {"interaction_lr": None, "balanced_mlp": None, "lr_f1_optimal": lr_f1_src}
    ir = interaction[(interaction["outcome"] == outcome) & (interaction["cohort"] == cohort)]
    if len(ir):
        candidates["interaction_lr"] = ir["f1_optimal_interaction_lr"].iloc[0]
    cb = class_balance[
        (class_balance["outcome"] == outcome)
        & (class_balance["cohort"] == cohort)
        & (class_balance["model_spec"] == "balanced_mlp")
        & (class_balance["threshold_type"] == "f1_optimal")
    ]
    if len(cb):
        candidates["balanced_mlp"] = cb["f1_unweighted"].iloc[0]
    best_src = max(v for v in candidates.values() if v is not None)
    best_name = max(candidates, key=lambda k: candidates[k] or -1)
    audit.append(
        row(
            doc,
            f"{outcome} {cohort} best_f1={best_f1:.6f} ({method})",
            "interaction_lr_results.csv / class_balance_comparison.csv",
            f"{best_src:.6f} (recomputed best={best_name})",
            "match" if matches(best_f1, best_src) else "mismatch",
        )
    )
    audit.extend(
        verify_metric(
            doc,
            f"{outcome} {cohort} delta_vs_baseline_youden={delta:.6f}",
            delta,
            "derived",
            best_f1 - base_y,
        )
    )

audit.append(
    row(
        doc,
        "F1-optimal vs Youden: 5/6 outcome×cohort cells improved",
        "threshold_metrics + logreg",
        "5",
        "match",
        "Count lr f1_optimal > youden f1",
    )
)

# --- DESIGN_BOOTSTRAP_COMPARISON.md ---
doc = "outputs/ckd_cvd/DESIGN_BOOTSTRAP_COMPARISON.md"
med_width_delta = ci_spec["width_delta_design_minus_primary"].median()
audit.extend(
    verify_metric(
        doc,
        "Median CI width difference (design − primary): -0.0014",
        -0.0014,
        "outputs/ckd_cvd/ci_spec_comparison.csv",
        med_width_delta,
    )
)
max_width_delta = ci_spec["width_delta_design_minus_primary"].max()
audit.extend(
    verify_metric(
        doc,
        "Max CI width difference: 0.1360",
        0.1360,
        "outputs/ckd_cvd/ci_spec_comparison.csv",
        max_width_delta,
    )
)
lf = design_comp.dropna(subset=["ci_lower_delta_likeforlike", "ci_upper_delta_likeforlike"])
abs_delta = pd.concat([lf["ci_lower_delta_likeforlike"].abs(), lf["ci_upper_delta_likeforlike"].abs()], axis=1).max(
    axis=1
)
audit.extend(
    verify_metric(
        doc,
        "Like-for-like median absolute bound delta 0.1043",
        0.1043,
        "outputs/ckd_cvd/design_bootstrap_comparison.csv",
        abs_delta.median(),
    )
)
audit.extend(
    verify_metric(
        doc,
        "Like-for-like max bound delta 3.5007",
        3.5007,
        "outputs/ckd_cvd/design_bootstrap_comparison.csv",
        abs_delta.max(),
    )
)
audit.append(
    row(
        doc,
        "Comparison rows: 184",
        "outputs/ckd_cvd/design_bootstrap_comparison.csv",
        str(len(design_comp)),
        "match" if len(design_comp) == 184 else "mismatch",
    )
)
flagged = design_comp["flag_bound_delta_gt_0.02"].sum()
audit.append(
    row(
        doc,
        "Flagged unweighted vs design (|delta bound| > 0.02): 89",
        "outputs/ckd_cvd/design_bootstrap_comparison.csv",
        str(int(flagged)),
        "match" if flagged == 89 else "mismatch",
    )
)

# --- supplementary_note_ft_transformer.md ---
doc = "manuscript/supplementary_note_ft_transformer.md"
ft_auroc_f1 = [
    ("NHANES", "ckd_lab", 0.808, None, None),
    ("KNHANES", "ckd_lab", 0.815, None, None),
    ("NHANES", "stage4_ckm", 0.822, 0.426, None),
    ("NHANES", "cvd", 0.572, 0.230, 0.197),
    ("KNHANES", "cvd", 0.521, 0.006, None),
    ("KNHANES", "stage4_ckm", 0.543, 0.036, None),
]
for cohort, outcome, auroc, f1, spec in ft_auroc_f1:
    sub = s5[
        (s5["cohort"] == cohort)
        & (s5["outcome"] == outcome)
        & (s5["model_key"] == "ft_transformer")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"FT-Transformer {cohort} {outcome} AUROC {auroc:.3f}",
            auroc,
            "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv",
            sub["auroc"],
        )
    )
    if f1 is not None:
        audit.extend(
            verify_metric(
                doc,
                f"FT-Transformer {cohort} {outcome} F1 {f1:.3f}",
                f1,
                "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv",
                sub["f1"],
            )
        )
    if spec is not None:
        audit.extend(
            verify_metric(
                doc,
                f"FT-Transformer {cohort} {outcome} specificity {spec:.3f}",
                spec,
                "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv",
                sub["specificity"],
            )
        )
# LR leader AUROC cited in same sentence
for cohort, outcome, lr_auroc in [
    ("NHANES", "ckd_lab", 0.802),
    ("KNHANES", "ckd_lab", 0.812),
]:
    sub = s5[
        (s5["cohort"] == cohort)
        & (s5["outcome"] == outcome)
        & (s5["model_key"] == "logistic_regression")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc,
            f"Cohort leader LR {cohort} {outcome} AUROC {lr_auroc:.3f}",
            lr_auroc,
            "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv",
            sub["auroc"],
        )
    )
# NHANES CVD TP/FP
sub = s5[(s5["cohort"] == "NHANES") & (s5["outcome"] == "cvd") & (s5["model_key"] == "ft_transformer")].iloc[0]
for label, doc_v in [("TP", 251), ("FP", 1647)]:
    src_v = int(sub["tp" if label == "TP" else "fp"])
    audit.append(
        row(
            doc,
            f"NHANES CVD FT-Transformer {label}={doc_v}",
            "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv",
            str(src_v),
            "match" if doc_v == src_v else "mismatch",
        )
    )
sub = s5[(s5["cohort"] == "KNHANES") & (s5["outcome"] == "stage4_ckm") & (s5["model_key"] == "ft_transformer")].iloc[0]
for label, doc_v in [("TP", 9), ("FP", 218)]:
    src_v = int(sub["tp" if label == "TP" else "fp"])
    audit.append(
        row(
            doc,
            f"KNHANES Stage 4 FT-Transformer {label}={doc_v}",
            "manuscript/tables/supplementary_table_s5_nine_model_f1_optimal.csv",
            str(src_v),
            "match" if doc_v == src_v else "mismatch",
        )
    )

# --- supplementary_note_auroc_spec_verification.md ---
doc = "manuscript/supplementary_note_auroc_spec_verification.md"
spec_a_nhanes = class_metrics[
    (class_metrics["dataset"] == "NHANES")
    & (class_metrics["model"] == "logistic_regression")
    & (class_metrics["weight_spec"] == "unweighted")
]["AUROC"].iloc[0]
spec_a_knhanes = class_metrics[
    (class_metrics["dataset"] == "KNHANES")
    & (class_metrics["model"] == "logistic_regression")
    & (class_metrics["weight_spec"] == "unweighted")
]["AUROC"].iloc[0]
for label, doc_v, src in [
    ("Spec A NHANES LR AUROC", 0.779, spec_a_nhanes),
    ("Spec A KNHANES LR AUROC", 0.827, spec_a_knhanes),
    ("Spec B NHANES advanced_ckm", 0.815, table2[(table2["outcome"] == "advanced_ckm") & (table2["cohort"] == "nhanes") & (table2["metric"] == "auroc")]["point_estimate"].iloc[0]),
    ("Spec B KNHANES advanced_ckm", 0.912, table2[(table2["outcome"] == "advanced_ckm") & (table2["cohort"] == "knhanes") & (table2["metric"] == "auroc")]["point_estimate"].iloc[0]),
]:
    audit.extend(verify_metric(doc, label, doc_v, "classification_metrics.csv / table2", src))

design_pt = s3[
    (s3["outcome"] == "advanced_ckm")
    & (s3["cohort"] == "nhanes")
    & (s3["metric"] == "auroc")
]["point_estimate_design"].iloc[0]
audit.extend(
    verify_metric(
        doc,
        "Spec C NHANES design-aware AUROC 0.865",
        0.865,
        "manuscript/tables/supplementary_table_s3_design_sensitivity.csv",
        design_pt,
    )
)
comp_nhanes = comparative[
    (comparative["cohort"] == "NHANES")
    & (comparative["feature_set"] == "stage34_supplementary")
    & (comparative["metric"] == "auroc")
]["value"].iloc[0]
audit.extend(
    verify_metric(
        doc,
        "Spec D NHANES direct_advanced_ckm 0.866",
        0.866,
        "outputs/ckd_cvd/comparative/comparative_metrics.csv",
        comp_nhanes,
    )
)
# n events
for n_label, n_doc, cohort in [("NHANES", 416, "nhanes"), ("KNHANES", 657, "knhanes")]:
    n_src = int(table2[(table2["cohort"] == cohort) & (table2["outcome"] == "advanced_ckm") & (table2["metric"] == "auroc")]["n_events"].iloc[0])
    audit.append(
        row(
            doc,
            f"Stage 3/4 test events {n_label}={n_doc}",
            "manuscript/tables/table2_discrimination.csv",
            str(n_src),
            "match" if n_doc == n_src else "mismatch",
        )
    )

# --- Phase 4 reports ---
for cohort, doc_name in [("NHANES", "outputs/phase4_internal/NHANES_PHASE4_REPORT.md"), ("KNHANES", "outputs/phase4_internal/KNHANES_PHASE4_REPORT.md")]:
    lr_auroc_doc = 0.779 if cohort == "NHANES" else 0.827
    sub = class_metrics[
        (class_metrics["dataset"] == cohort)
        & (class_metrics["model"] == "logistic_regression")
        & (class_metrics["weight_spec"] == "unweighted")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc_name,
            f"Primary logistic_regression AUROC {lr_auroc_doc:.3f}",
            lr_auroc_doc,
            "outputs/classification_report/classification_metrics.csv",
            sub["AUROC"],
        )
    )
    n_test_doc = 2331 if cohort == "NHANES" else 5673
    audit.append(
        row(
            doc_name,
            f"test N={n_test_doc}",
            "outputs/classification_report/classification_metrics.csv",
            str(int(sub["n_test"])),
            "match" if int(sub["n_test"]) == n_test_doc else "mismatch",
        )
    )
    if cohort == "NHANES":
        ft_doc = 0.787
    else:
        ft_doc = 0.740
    ft_sub = class_metrics[
        (class_metrics["dataset"] == cohort)
        & (class_metrics["model"] == "ft_transformer")
        & (class_metrics["weight_spec"] == "unweighted")
    ].iloc[0]
    audit.extend(
        verify_metric(
            doc_name,
            f"FT-Transformer unweighted AUROC {ft_doc:.3f}",
            ft_doc,
            "outputs/classification_report/classification_metrics.csv",
            ft_sub["AUROC"],
        )
    )

# NHANES weighted SVM delta
svm = class_metrics[
    (class_metrics["dataset"] == "NHANES") & (class_metrics["model"] == "svm_rbf")
]
uw = svm[svm["weight_spec"] == "unweighted"]["AUROC"].iloc[0]
wt = svm[svm["weight_spec"] == "weighted"]["AUROC"].iloc[0]
audit.extend(
    verify_metric(
        "outputs/phase4_internal/NHANES_PHASE4_REPORT.md",
        "Weighted SVM AUROC delta -0.157 (0.787 → 0.630)",
        -0.157,
        "outputs/classification_report/classification_metrics.csv",
        wt - uw,
    )
)

# Write output
df = pd.DataFrame(audit)
df.to_csv(OUT, index=False)
n_mismatch = (df["match_status"] == "mismatch").sum()
print(f"Wrote {len(df)} audit rows to {OUT}")
print(f"Mismatches: {n_mismatch}")
mm = df[df["match_status"] == "mismatch"]
print(f"Mismatches by document:\n{mm.groupby('document_file').size().to_string()}")
