#!/usr/bin/env python3
"""Build manuscript/EXPANDED_METHODOLOGY.md from verified CSV outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from expanded_narrative_blocks import (
    all_expansions,
    calibration_deep_dive,
    cvd_error_extended,
    debiasing_extended,
    fix2_extended,
    knn_sections_16_5_1_to_3,
    part18_extended,
    part19_extended,
    smote_cell_commentary,
    subgroup_narrative,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "manuscript" / "EXPANDED_METHODOLOGY.md"


def cite(path: str, detail: str = "") -> str:
    p = f"`{path}`"
    return f"{p}{' — ' + detail if detail else ''}"


def load_smote_table() -> pd.DataFrame:
    sm = pd.read_csv(ROOT / "outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv")
    rows = []
    for (c, o, s), g in sm.groupby(["cohort", "outcome", "strategy"]):
        d = {r["metric"]: r["point_estimate"] for _, r in g.iterrows()}
        rows.append(
            {
                "cohort": c.upper(),
                "outcome": o,
                "strategy": s,
                "auroc": d.get("auroc"),
                "auprc": d.get("auprc"),
                "f1": d.get("f1"),
                "sensitivity": d.get("sensitivity"),
                "specificity": d.get("specificity"),
            }
        )
    return pd.DataFrame(rows)


def smote_md_table(df: pd.DataFrame) -> str:
    lines = [
        "| Cohort | Outcome | Strategy | AUROC | AUPRC | F1 | Sensitivity | Specificity |",
        "|--------|---------|----------|-------|-------|-----|-------------|---------------|",
    ]
    for _, r in df.sort_values(["cohort", "outcome", "strategy"]).iterrows():
        lines.append(
            f"| {r['cohort']} | {r['outcome']} | {r['strategy']} | "
            f"{r['auroc']:.4f} | {r['auprc']:.4f} | {r['f1']:.4f} | "
            f"{r['sensitivity']:.4f} | {r['specificity']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"*Source: {cite('outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv')} "
        "(one row per cohort × outcome × strategy × metric; table aggregates point_estimate)."
    )
    return "\n".join(lines)


def debias_best_table() -> str:
    db = pd.read_csv(
        ROOT / "outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv"
    )
    lines = [
        "| Cohort | Outcome | Strategy | AUROC | F1 | Sensitivity |",
        "|--------|---------|----------|-------|-----|-------------|",
    ]
    for (c, o), g in db.groupby(["cohort", "outcome"]):
        for strat in g["strategy"].unique():
            sub = g[g["strategy"] == strat]
            m = {r["metric"]: r["point_estimate"] for _, r in sub.iterrows()}
            lines.append(
                f"| {c.upper()} | {o} | {strat} | {m.get('auroc', float('nan')):.4f} | "
                f"{m.get('f1', float('nan')):.4f} | {m.get('sensitivity', float('nan')):.4f} |"
            )
    lines.append("")
    lines.append(f"*Source: {cite('outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv')}*")
    return "\n".join(lines)


def main() -> None:
    smote_df = load_smote_table()
    lr_ref = pd.read_csv(ROOT / "outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv")[
        ["cohort", "outcome", "lr_auroc"]
    ].drop_duplicates()

    parts: list[str] = []

    parts.append(
        """# Expanded Internal Methodology (Parts 16–19)

**Document type:** Internal source-of-truth — not for journal submission.  
**Extends:** `CKD_CVD_CKM_Methodology_Documentation.docx` (Parts 1–15).  
**Audience:** (1) project owner / student without prior ML background; (2) supervising professor needing a complete, honest record of what was tried.  
**Generated:** programmatically from on-disk CSV outputs; numeric claims trace to paths below.

---

## How this document relates to Parts 1–15

Parts 1–15 of the original methodology document explain cohort construction, outcomes, the nine-model primary sweep, transport, Phase F (advanced CKM), calibration limitations, and pre-registered decisions. **This file does not repeat those sections.** When you see “see Part 4” or “see Part 11,” open the original `.docx`.

Parts 16–19 document work completed **after** that document was written:

| Part | Topic |
|------|--------|
| **16** | Supplementary machine learning pass (SMOTE variants, CVD error analysis, debiasing, KNN diagnostic, deep multi-task learning) |
| **17** | Methodological fixes pass (cystatin C audit, KNHANES self-report kidney, calibration, PSU bootstrap, CVD subtypes, expanded subgroups) |
| **18** | Honest synthesis — what worked, what failed, what we will not claim |
| **19** | Reproducibility and file map |

**Voice rule:** Every technical term is defined the first time it appears **in this file**, even if Parts 1–15 already defined it — you may jump to a single section.

"""
    )

    # ==================== PART 16 ====================
    parts.append("# PART 16 — The supplementary machine learning pass\n")

    parts.append(
        """## Section 16.0 — How to read this part

After the primary analysis trained nine models (logistic regression plus eight challengers) on three outcomes in two national surveys, we ran a **supplementary ML pass** — extra experiments that do **not** replace the primary results. The pass asked: Can we improve rare-disease detection (SMOTE, debiasing)? Can we understand *why* CVD predictions fail (error analysis)? Can distance to similar patients flag unreliable predictions (KNN)? Can one deep network learn all three outcomes together (multi-task learning)? Everything lives under `outputs/ckd_cvd/supplementary_ml/` and was orchestrated by `scripts/10_ckd_cvd/run_supplementary_ml.py`. Primary outputs were hash-checked unchanged afterward (see Part 19).

---

## Section 16.1 — Background concepts you need for this part

### 16.1.1 What is oversampling, and why might we need it?

**Class imbalance** means one outcome label is much rarer than the other. In our data, only a few percent of patients have CVD or Stage 4 CKM on the test set. A model that always predicts “no disease” can look **accurate** (high accuracy) while missing almost every sick patient — useless clinically.

**Oversampling** artificially increases the number of training examples for the rare class so the model pays more attention to them.

**Why we did this:** Primary logistic regression already uses `class_weight='balanced'`; SMOTE tests whether *synthetic* minority patients help further.  
**Alternative:** Do nothing — accept that AUROC may be fine while sensitivity at a fixed threshold stays low.

### 16.1.2 What is SMOTE?

**SMOTE** (Synthetic Minority Over-sampling Technique; Chawla et al., *Journal of Artificial Intelligence Research*, 2002) builds fake minority patients:

1. Pick a real patient who has the disease (minority class).
2. Find their *k* nearest neighbors among other minority patients (here *k* = 5).
3. Draw a new point on the line segment between the patient and a chosen neighbor.

The synthetic patient is **not** a duplicate — it blends features — so the model sees new combinations.

**Analogy:** If you only have photos of ten rare birds, SMOTE creates blended images between similar birds to teach the classifier more variety.

**Why we did this:** Part 11 of the original document found basic SMOTE on LR did not help; this pass retested with harder variants.  
**Alternative:** ADASYN, random oversampling, or no oversampling.

### 16.1.3 What is multi-task learning?

**Multi-task learning (MTL)** trains one model with a shared hidden “trunk” and separate output “heads” for CKD-lab, CVD, and Stage 4 CKM. The hope: shared biology (e.g., diabetes, blood pressure) helps all tasks.

**Analogy:** One student studies math, physics, and chemistry together — shared study skills may help each exam.

**Why we did this:** CKM diseases co-occur; joint training might learn better internal representations than three separate LRs.  
**Alternative:** Three independent models (what the primary sweep does).

### 16.1.4 What is k-nearest neighbors (KNN)?

**KNN classification:** For a new patient, find the *k* closest patients in the training set (default *k* = 25 here) and vote by their labels.

Here KNN served **two** roles:

1. **Baseline classifier** — expected to lose to LR on high-dimensional survey data.  
2. **Distance diagnostic** — measure how far a test patient sits from training data; large distance may mean “the model is extrapolating.”

**Euclidean distance** is straight-line distance in feature space. **Manhattan** sums absolute coordinate differences (city-block). **Mahalanobis** scales by correlations between features (elliptical neighborhoods).

**Why Mahalanobis shrinkage:** With dozens of features, the sample covariance matrix is unstable; **Ledoit–Wolf shrinkage** pulls it toward a diagonal matrix so distances do not explode.

### 16.1.5 What is calibration, again?

**Calibration** means predicted probabilities match reality: among patients the model calls “30% risk,” about 30% should have the disease.

**Analogy:** A weather forecaster who says “70% chance of rain” should be right about 70% of those days. Saying 70% when it only rains 40% of the time is **overconfident**.

See also **Part 1** and **Part 11** of the original document. Part 17 Fix 3 addresses calibration quantitatively.

---

"""
    )

    parts.append("## Section 16.2 — SMOTE strategies in detail\n")
    parts.append(
        """### 16.2.1 Why we revisited SMOTE despite the prior null result

**Part 11** concluded: basic per-label SMOTE on logistic regression improved **0 of 6** cohort×outcome cells for AUROC. That conclusion stands for *that* specification.

This supplementary pass added:

- **SMOTE-NC** — handles mixed numeric/categorical features.  
- **MLSMOTE** — respects multi-label structure when outcomes correlate.

All SMOTE steps sit inside an `imblearn` **Pipeline** fit **only on training folds** — test data never see synthetic points (`k_neighbors=5`).

### 16.2.2 The three strategies, one by one

| Strategy | What it does | Why it might help here |
|----------|--------------|------------------------|
| `per_label_smote` | Standard SMOTE per outcome separately | Simple baseline; matches Part 11 spirit |
| `smote_nc` | SMOTE-NC for heterogeneous feature types | Survey variables mix continuous labs and coded fields |
| `mlsmote` | Multi-label SMOTE | CKD, CVD, Stage 4 co-occur; joint augmentation |

**Implementation:** `scripts/10_ckd_cvd/run_supplementary_ml.py`; metrics in """
        + cite("outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv")
        + """.

**Citations:** Chawla et al. 2002 (SMOTE); Chawla et al. 2002 / subsequent SMOTE-NC extensions; Gao et al. and MLSMOTE literature for multi-label variants (as implemented in imblearn/custom code in-repo).

### 16.2.3 Validating synthetic samples — why this matters

Synthetic patients can be **unphysical** (e.g., impossible lab combinations). We audit:

1. **Standard deviation shift** — synthetic features should not wildly inflate variance.  
2. **Mean shift** — synthetic means should stay near real minority means.

Early runs **hard-failed** on these checks; we softened to **warnings** when investigation showed small minority classes naturally trigger large but benign shifts under SMOTE.

Full row-level flags: """
        + cite("outputs/ckd_cvd/supplementary_ml/smote/synthetic_quality_flags.csv", "large file")
        + """. Summary narrative: """
        + cite("outputs/ckd_cvd/supplementary_ml/smote/SUMMARY.md")
        + """.

### 16.2.4 Results, every cell

"""
    )
    parts.append(smote_md_table(smote_df))
    parts.append("\n")
    parts.append(smote_cell_commentary())
    parts.append("\n### 16.2.5 What we found, honestly\n\n")

  # compute deltas vs LR
    merged = smote_df.merge(lr_ref, left_on=["cohort", "outcome"], right_on=["cohort", "outcome"], how="left")
    merged["delta_auroc"] = merged["auroc"] - merged["lr_auroc"]

    for label, filt in [
        ("NHANES CVD MLSMOTE regression", (merged.cohort == "NHANES") & (merged.outcome == "cvd") & (merged.strategy == "mlsmote")),
        ("KNHANES CVD MLSMOTE gain", (merged.cohort == "KNHANES") & (merged.outcome == "cvd") & (merged.strategy == "mlsmote")),
        ("KNHANES Stage 4 MLSMOTE gain", (merged.cohort == "KNHANES") & (merged.outcome == "stage4_ckm") & (merged.strategy == "mlsmote")),
    ]:
        r = merged.loc[filt].iloc[0]
        parts.append(
            f"- **{label}:** AUROC {r['auroc']:.4f} vs LR {r['lr_auroc']:.4f} "
            f"(Δ = {r['delta_auroc']:+.4f}), F1 = {r['f1']:.4f}. "
            f"Verify: {cite('outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv')} "
            f"and LR reference in {cite('outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv')}.\n"
        )

    parts.append(
        """
**Cohort-dependent story:**

- **NHANES:** Mostly confirms Part 11. CVD AUROC **falls** under MLSMOTE (about −0.080 vs LR). CKD-lab can look slightly better under `smote_nc` (+0.023 AUROC) but not uniformly across metrics.  
- **KNHANES:** MLSMOTE helps **CVD** (AUROC about +0.039, F1 about +0.042 vs LR) and **Stage 4** (AUROC about +0.042, F1 about +0.059).

**Clinical/statistical reading:** AUROC near 0.88 for KNHANES CVD under MLSMOTE is **good discrimination** in-sample, but transport and calibration were not re-run for SMOTE models — treat as exploratory.

**Hypothesis for asymmetry:** KNHANES has **lower prevalence** and **larger N**, giving SMOTE more minority neighbors and more room to improve without overfitting noise.

### 16.2.6 What this updates from Part 11

Part 11: “SMOTE on LR — 0/6 improvements.” **Still true** for basic per-label SMOTE on LR. **New:** cohort-dependent MLSMOTE gains in KNHANES do not contradict Part 11; they extend it with a different algorithm and cohort behavior.

---

"""
    )

    # 16.3 CVD error analysis
    parts.append("## Section 16.3 — CVD prediction error analysis\n")
    parts.append(
        """### 16.3.1 What we were trying to understand

When the **CVD** logistic model is wrong, **why**? This is diagnostic, not a new predictor.

### 16.3.2 The four error types (confusion matrix)

Fix a probability **threshold** (F1-optimal for NHANES CVD ≈ 0.62 in this pass):

| Code | Name | Meaning | Tiny example |
|------|------|---------|--------------|
| **TP** | True positive | Sick patient flagged sick | Model 0.8, has CVD |
| **TN** | True negative | Healthy patient flagged healthy | Model 0.1, no CVD |
| **FP** | False positive | Healthy flagged sick | Model 0.7, no CVD |
| **FN** | False negative | Sick missed | Model 0.4, has CVD |

### 16.3.3 Method: Jensen–Shannon divergence on features

For each feature we compare distributions between error groups (e.g., TP vs FN). **Jensen–Shannon (JS) divergence** ranges 0 (identical) to 1 (completely separated). Higher JS ⇒ the feature’s values differ more between groups.

**NHANES — top features distinguishing TP vs FN (missed CVD):**

| Feature | JS (TP vs FN) | Source row |
|---------|---------------|------------|
| age | 0.666 | """
        + cite("outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_overlap_ranking_nhanes.csv")
        + """ |
| egfr_ckd_epi_2021 | 0.559 | same file |
| serum_creatinine | 0.481 | same file |

**Interpretation:** Missed CVD cases tend to be **younger** with **better kidney labs** — the model associates CVD with older, CKD-like profiles. That is **plausible** for silent or atypical CVD but bad for screening younger patients.

**NHANES — TN vs FP (false alarms):** age JS = 0.736; eGFR JS = 0.576 — false alarms also skew younger/healthier-kidney than true negatives in aggregate.

**KNHANES rankings:** """
        + cite("outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_overlap_ranking_knhanes.csv")
        + """.

### 16.3.4 Threshold sensitivity sweep

We swept thresholds from 0.05 to 0.95 and recorded sensitivity, specificity, PPV, NPV, F1.

**Example (NHANES, threshold 0.62 near operating point):** see full curve in """
        + cite("outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/threshold_sweep_nhanes.csv")
        + """ and """
        + cite("outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/threshold_sweep_knhanes.csv")
        + """.

**Reading:** Lower thresholds ↑ sensitivity but flood false positives; higher thresholds do the opposite. No single threshold optimizes everything — clinical context picks the trade-off.

### 16.3.5 Near miss vs deep miss bucketing

Each FN/FP is labeled by how far `pred_prob` sits from the threshold:

| Bucket | Rule (conceptually) |
|--------|---------------------|
| near_miss / near_false_alarm | probability within a narrow band below/above threshold |
| mid_* | moderate gap |
| deep_* | probability far from threshold |

**NHANES counts** ("""
        + cite("outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_buckets_nhanes.csv")
        + """):

- FN: 28 near, 24 mid, 46 deep  
- FP: 147 near, 131 mid, 106 deep  

**KNHANES counts** ("""
        + cite("outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_buckets_knhanes.csv")
        + """):

- FN: 61 near, 39 mid, 73 deep  
- FP: 274 near, 130 mid, 2 deep  

**What this means:** Many errors are **borderline** (especially KNHANES false positives near threshold) — consistent with label noise and threshold choice mattering as much as feature failure. Deep FN still exist (73 in KNHANES) — not *only* noise.

---

"""
    )
    parts.append(cvd_error_extended())

    # 16.4 debiasing
    parts.append("## Section 16.4 — Debiasing experiments\n")
    parts.append(
        """### 16.4.1 What “debiasing” means here

**Not** demographic fairness debiasing (equalizing predictions across race/sex). Here it means **class-imbalance handling**: reweighting training so minority disease cases count more.

### 16.4.2 The four strategies tested

| Strategy | Plain language |
|----------|----------------|
| `baseline_none` | No special weighting |
| `class_weight_balanced` | sklearn auto-weights inversely to class frequency |
| `cost_sensitive_fn_inv_prev` | False negatives cost ~ 1/prevalence |
| `cv_tuned_sample_reweight` | Cross-validated custom weights |

### 16.4.3 Results

"""
    )
    parts.append(debias_best_table())
    parts.append(debiasing_extended())
    parts.append(
        """
**Honest summary:** For NHANES CKD-lab, `class_weight_balanced` AUROC 0.8044 vs baseline 0.8062 — **no meaningful gain**; balanced weights mainly move **F1** (0.5219 vs 0.4875) at the cost of tiny AUROC changes. No alternative strategy consistently beats `class_weight_balanced` across all six primary cells.

### 16.4.4 Minority class alerts

When minority-class **sensitivity < 0.5**, a flag fires ("""
        + cite("outputs/ckd_cvd/supplementary_ml/debiasing/minority_class_alerts.csv")
        + """):

- **KNHANES CVD:** all four strategies flagged (sensitivity 0.35–0.44) — **bad** for screening at default thresholds; expected with ~5% prevalence.  
- **KNHANES Stage 4:** all strategies flagged except `cv_tuned_sample_reweight` (0.454) — still marginal.

**Meaning:** Even after reweighting, catching rare events is hard; do not claim “balanced training fixes sensitivity.”

### 16.4.5 Subgroup performance reporting (initial pass)

Age tercile and sex only; no FDR correction. Outputs: """
        + cite("outputs/ckd_cvd/supplementary_ml/debiasing/subgroup_performance.csv")
        + """ and table """
        + cite("outputs/ckd_cvd/supplementary_ml/tables/S-ML-4_subgroup_performance.csv")
        + """.

**Limitation:** Two stratifiers only; multiple testing uncorrected. **Expanded** analysis is **Section 17.7** (Fix 6).

---

"""
    )

    # 16.5 KNN
    knn = pd.read_csv(ROOT / "outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv")
    dist = pd.read_csv(ROOT / "outputs/ckd_cvd/supplementary_ml/knn/distance_vs_error.csv")
    dom = pd.read_csv(ROOT / "outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv")

    parts.append("## Section 16.5 — KNN as a diagnostic tool\n")
    parts.append(knn_sections_16_5_1_to_3())
    parts.append("### 16.5.4 KNN as classifier — results (Euclidean, k=25)\n\n")
    parts.append("| Cohort | Outcome | KNN AUROC | LR AUROC | Δ (KNN−LR) |\n|--------|---------|-----------|----------|------------|\n")
    for _, r in knn[knn.distance_metric == "euclidean"].iterrows():
        parts.append(
            f"| {r['cohort'].upper()} | {r['outcome']} | {r['knn_auroc']:.4f} | {r['lr_auroc']:.4f} | {r['delta_auroc_knn_minus_lr']:.4f} |\n"
        )
    parts.append(f"\n*Source: {cite('outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv')}*\n\n")

    parts.append("### 16.5.5 Distance to training support as uncertainty signal\n\n")
    parts.append("| Cohort | Outcome | Spearman ρ (d5 vs |error|) | p-value |\n|--------|---------|---------------------------|----------|\n")
    for _, r in dist.iterrows():
        parts.append(
            f"| {r['cohort'].upper()} | {r['outcome']} | {r['spearman_rho_d5_vs_abs_error']:.4f} | {r['spearman_pvalue']:.2e} |\n"
        )
    parts.append(
        f"\n*Source: {cite('outputs/ckd_cvd/supplementary_ml/knn/distance_vs_error.csv')}*\n\n"
        "**Reading:** ρ ≈ 0.17–0.22 (NHANES) and 0.31–0.33 (KNHANES), all p ≪ 0.001 — patients far from training neighbors tend to have larger absolute prediction errors. **Deployable idea:** flag atypical patients for manual review.\n\n"
        "### 16.5.6 Cross-cohort distance distributions\n\n"
    )
    for _, r in dom.iterrows():
        parts.append(
            f"- **{r['cohort'].upper()} {r['metric']}:** KS statistic = {r['ks_stat']:.4f}, "
            f"p = {r['ks_pvalue']:.2e}, mean cross/within = {r['mean_cross_over_within']:.3f} "
            f"({cite('outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv')}).\n"
        )
    parts.append(
        """
**Mahalanobis on NHANES:** KS ≈ 0.99, p ≈ 0 — distributions of within-cohort vs cross-cohort distances are wildly different; Mahalanobis is sensitive to covariance mismatch. Euclidean/Manhattan shifts are modest (KS 0.05–0.35).

### 16.5.7 Why KNHANES correlations are roughly twice NHANES

**Hypothesis:** Lower disease prevalence ⇒ positive cases are sparser in feature space ⇒ distance from training support becomes a stronger signal of model struggle.

---

"""
    )

    # 16.6 Deep MTL
    mtl = pd.read_csv(ROOT / "outputs/ckd_cvd/supplementary_ml/deep_mtl/deep_mtl_vs_lr.csv")
    parts.append("## Section 16.6 — The multi-task deep neural network\n")
    parts.append(
        """### 16.6.1 What we built

**Architecture (plain language):**  
Input (all features) → shared trunk (128 neurons, then 64) → three sigmoid heads (CKD-lab, CVD, Stage 4). **Dropout** 0.3 and **BatchNorm** reduce overfitting. **AdamW** optimizer, learning rate 1×10⁻³, batch size 256.

**Early stopping:** Training pauses when validation **AUROC** stops improving for several epochs — prevents memorizing the training set.

### 16.6.3 Three imbalance-handling variants

| Variant | Idea |
|---------|------|
| `weighted_bce` | Weight positive examples more in the loss |
| `focal_loss` | Down-weight easy examples, focus on hard ones |
| SMOTE-augmented | Synthetic minority points during training |

### 16.6.5 Results, cohort by cohort

| Cohort | Outcome | Best deep variant | Deep AUROC | LR AUROC | Δ |
|--------|---------|-------------------|------------|----------|-----|
"""
    )
    for _, r in mtl.iterrows():
        parts.append(
            f"| {r['cohort'].upper()} | {r['outcome']} | {r['best_deep_variant']} | "
            f"{r['deep_auroc']:.4f} | {r['lr_auroc']:.4f} | {r['delta_deep_minus_lr']:+.4f} |\n"
        )
    parts.append(f"\n*Source: {cite('outputs/ckd_cvd/supplementary_ml/deep_mtl/deep_mtl_vs_lr.csv')}*\n\n")
    parts.append(
        """
**KNHANES:** Real gains (+0.018 to +0.054 AUROC) — **good** in-sample discrimination improvement over LR.  
**NHANES:** CKD-lab roughly tied (+0.010); **CVD −0.060** and **Stage 4 −0.059** — **meaningful regression**, not noise.

### 16.6.6 Why the cohort asymmetry — honest hypothesis

The same winning variant (`weighted_bce_survey_weighted` on KNHANES, mixed on NHANES) rules out “wrong hyperparameter on one side.” Likely the shared trunk learned interactions that fit the **larger Korean sample** and **hurt** the smaller US sample on correlated outcomes.

### 16.6.7 What this means for the paper

**Internal recommendation:** Report cohort-asymmetric results honestly (option (a) in the original brief) rather than headline deep MTL. Primary manuscript remains LR-based.

---

## Section 16.7 — How section 16 results integrate

| Experiment | Verdict | Evidence |
|--------------|---------|----------|
| SMOTE | Cohort-dependent; KNHANES MLSMOTE helps CVD/Stage4; NHANES CVD hurts | SMOTE CSV |
| CVD error analysis | Informative; age/eGFR dominate miss patterns | error_overlap_ranking_* |
| Debiasing | No clear beat of `class_weight_balanced` | imbalance_strategies_comparison |
| KNN classifier | Expected loss vs LR | knn_vs_lr |
| KNN distance | **Real finding** — uncertainty signal | distance_vs_error |
| Deep MTL | KNHANES win, NHANES hurt on CVD/Stage4 | deep_mtl_vs_lr |

---

"""
    )

    # ==================== PART 17 ====================
    parts.append("# PART 17 — The methodological fixes pass\n")
    parts.append(
        """## Section 17.0 — How to read this part

Part 17 implements **six fixes** targeting limitations listed in **Part 12** of the original document. Orchestrator: `scripts/10_ckd_cvd/run_methodological_fixes.py`. Outputs: `outputs/ckd_cvd/methodological_fixes/`. Primary outputs were hash-verified unchanged (`methodological_fixes/_artifacts/primary_hash_snapshot_after.csv`).

---

## Section 17.1 — Background concepts

### 17.1.1 Calibration (again)

See Section 16.1.5 and Part 11. Fix 3 applies **post-hoc** calibration.

### 17.1.2 PSUs and strata in survey sampling

National health surveys sample **clusters** (primary sampling units, PSUs), not purely random individuals. **Strata** group similar PSUs. Ignoring design when resampling can underestimate uncertainty.

**Analogy:** If you survey entire schools, students within a school resemble each other — effective sample size is smaller than head count.

### 17.1.3 FDR correction

Running many subgroup tests risks **false discoveries**. **False discovery rate (FDR)** control limits the expected fraction of “significant” results that are flukes. We use **Benjamini–Hochberg (BH)** at **q = 0.10**: sort p-values, compare to (rank/N)×q, find largest rank passing.

### 17.1.4 Laboratory-suggestive vs KDIGO-confirmed CKD

See **Part 1**. Our `ckd_lab` outcome uses eGFR and albuminuria thresholds on a single visit — **laboratory-suggestive**, not longitudinal KDIGO confirmation.

---

"""
    )

    # Fix 1
    parts.append(
        """## Section 17.2 — Fix 1: cystatin C investigation

### 17.2.1 Why cystatin C matters

**Cystatin C** is a blood marker of kidney function less affected by muscle mass than creatinine. When creatinine and cystatin C **both** show low eGFR, transient lab error is less likely.

### 17.2.3 The audit and the abort

| Cohort | n_with_cystatin_c | Source |
|--------|-------------------|--------|
| NHANES (2017–Mar 2020) | **0** | """
        + cite("outputs/ckd_cvd/methodological_fixes/cystatin_c/availability_audit.csv")
        + """ |
| KNHANES VIII 19–21 | **0** | same file |

**Branch C (pre-specified):** abort dual-marker analysis; do not impute cystatin C.

### 17.2.4 What this means

The **single-timepoint creatinine-only CKD limitation** from Part 12 remains. Literature (Coresh et al. JAMA 2007; Eriksen & Ingebretsen Kidney Int 2006) suggests creatinine-only labels may **undercount CKD by ~20–30%** — directional bound only, not measured in our data.

### 17.2.5 Honest reflection

**Documented null effort.** The audit converts a vague limitation into a citable fact: cystatin C was unavailable in harmonized data, not forgotten.

Full narrative: """
        + cite("outputs/ckd_cvd/methodological_fixes/cystatin_c/SUMMARY.md")
        + """.

---

"""
    )

    # Fix 2
    nhanes_join = 6981 / 6992 * 100
    knhanes_join = 16007 / 17019 * 100
    tr = pd.read_csv(ROOT / "outputs/ckd_cvd/methodological_fixes/knhanes_self_report/transport_results.csv")
    lab_cmp = pd.read_csv(
        ROOT / "outputs/ckd_cvd/methodological_fixes/knhanes_self_report/lab_vs_self_report_comparison.csv"
    )
    parts.append(fix2_extended())
    parts.append(
        f"""## Section 17.3 — Fix 2: KNHANES self-report kidney variable

### 17.3.2 The codebook search

Variable **`DN1_dg`** (physician-diagnosed kidney disease) in HN19/HN20/HN21 `.sav` files was loaded by the harmonizer but **not** exported to processed parquet. NHANES uses **`KIQ022`** from `P_KIQ_U.XPT`.

### 17.3.3 Build-from-raw approach

Re-harmonizing all parquets would risk changing primary outputs. Fix 2 merges labels at analysis time only.

### 17.3.4 Join rates

| Cohort | Analytic N | Non-null self-report | Rate |
|--------|------------|----------------------|------|
| NHANES | 6992 | 6981 | **{nhanes_join:.1f}%** |
| KNHANES | 17019 | 16007 | **{knhanes_join:.1f}%** |

Computed from """
        + cite("outputs/ckd_cvd/methodological_fixes/knhanes_self_report/ckd_self_report_labels_nhanes.csv")
        + " and "
        + cite("outputs/ckd_cvd/methodological_fixes/knhanes_self_report/ckd_self_report_labels_knhanes.csv")
        + """.

### 17.3.5 Results — internal and transport

**Internal AUROC (weighted LR, test set):**

| Cohort | AUROC | 95% CI | Source |
|--------|-------|--------|--------|
| NHANES | 0.760 | 0.715–0.805 | """
        + cite("outputs/ckd_cvd/methodological_fixes/knhanes_self_report/metrics.csv", "row cohort=NHANES, weight_spec=weighted")
        + """ |
| KNHANES | 0.672 | 0.591–0.746 | same file, KNHANES weighted |

**Cross-national transport (self-report CKD):**

| Direction | AUROC | 95% CI |
|-----------|-------|--------|
| NHANES → KNHANES | **0.661** | 0.591–0.728 |
| KNHANES → NHANES | **0.605** | 0.540–0.665 |

Source: """
        + cite("outputs/ckd_cvd/methodological_fixes/knhanes_self_report/transport_results.csv")
        + """.

**Lab-defined CKD transport (primary, for contrast):**

| Direction | AUROC |
|-----------|-------|
| NHANES → KNHANES | **0.808** |
| KNHANES → NHANES | **0.782** |

Source: """
        + cite("manuscript/tables/table4_transport.csv", "naive_weighted rows, outcome=ckd_lab")
        + """.

### 17.3.6 The big finding

Self-reported CKD **transports poorly** (AUROC ~0.61–0.66) vs lab CKD (~0.78–0.81). **Plain English:** lab CKD reflects biology measurable in both countries; self-report reflects **awareness** (access, education, diagnosis), which differs by health system.

**Lab vs self-report agreement:**

| Cohort | Spearman ρ (probabilities) | Jaccard (binary flags) |
|--------|---------------------------|------------------------|
| NHANES | 0.808 | 0.237 |
| KNHANES | 0.329 | 0.022 |

Source: """
        + cite("outputs/ckd_cvd/methodological_fixes/knhanes_self_report/lab_vs_self_report_comparison.csv")
        + """.

Low Jaccard despite moderate NHANES correlation means ranking aligns somewhat but **who is flagged positive** differs a lot.

### 17.3.7 Awareness-selection analysis

Patients positive by **lab only** vs **self-report only** stratified by education, income, diabetes proxy ("""
        + cite("outputs/ckd_cvd/methodological_fixes/knhanes_self_report/awareness_selection_analysis.csv")
        + """):

- NHANES `sr_only` (self-report only) is enriched in **college_plus** vs `<=HS` (34 vs 43 among thousands).  
- Lab-only positives are more common in lower-education strata.

**Pattern:** Self-report–only flags concentrate in higher-access groups — consistent with **awareness selection**, not random noise.

---

"""
    )

    # Fix 3 calibration
    cal = pd.read_csv(ROOT / "outputs/ckd_cvd/methodological_fixes/calibration/calibration_metrics.csv")
    parts.append("## Section 17.4 — Fix 3: post-hoc calibration\n\n")
    parts.append("| Cohort | Outcome | Brier pre | Brier post | Method | % reduction | AUROC pre = post |\n")
    parts.append("|--------|---------|-----------|------------|--------|-------------|------------------|\n")
    for _, r in cal.iterrows():
        pct = (r.brier_pre - r.brier_post) / r.brier_pre * 100
        parts.append(
            f"| {r['cohort']} | {r['outcome']} | {r.brier_pre:.4f} | {r.brier_post:.4f} | {r['method']} | {pct:.0f}% | {r.auroc_pre:.4f} |\n"
        )
    parts.append(
        f"\n*Sources: {cite('outputs/ckd_cvd/methodological_fixes/calibration/calibration_metrics.csv')}, "
        f"method choice {cite('outputs/ckd_cvd/methodological_fixes/calibration/calibration_method_comparison.csv')}*\n\n"
        "**KNHANES CVD example:** mean predicted pre 0.329 vs observed 0.049 — severe overprediction fixed post-hoc (mean predicted post 0.049). **Good** for interpreting probabilities clinically.\n\n"
        "**AUROC unchanged** by design (monotone calibration cannot reorder patients).\n\n"
    )
    parts.append(calibration_deep_dive())

    # Fix 4 PSU
    psu = pd.read_csv(ROOT / "outputs/ckd_cvd/methodological_fixes/psu_bootstrap/psu_vs_naive_comparison.csv")
    auroc_psu = psu[(psu.metric == "auroc") & (psu.weight_spec == "weighted")]
    parts.append("## Section 17.5 — Fix 4: PSU-level bootstrap sensitivity\n\n")
    parts.append("KNHANES weighted AUROC CI width (naive vs PSU):\n\n")
    for _, r in auroc_psu.iterrows():
        parts.append(
            f"- **{r['outcome']}:** naive width {r['naive_width']:.4f}, PSU width {r['psu_width']:.4f}, "
            f"Δ = {r['width_delta_psu_minus_naive']:+.4f} ({cite('outputs/ckd_cvd/methodological_fixes/psu_bootstrap/psu_vs_naive_comparison.csv')})\n"
        )
    parts.append(
        "\n**Reading:** Differences ~0.005–0.02 — **modest**. Supports keeping **naive_weighted bootstrap** primary (Part 4) while documenting PSU sensitivity.\n\n"
        "**Caveat:** Train/test split already fractured PSUs; PSU bootstrap is best-effort under available structure.\n\n"
    )

    # Fix 5 subtypes
    st_int = pd.read_csv(
        ROOT / "outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv"
    )
    st_tr = pd.read_csv(
        ROOT / "outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv"
    )
    parts.append("## Section 17.6 — Fix 5: CVD subtype-stratified prediction\n\n")
    parts.append(
        "**Pooled vs subtype consistency:** 0 disagreements in 6992 NHANES and 17019 KNHANES rows ("
        + cite("outputs/ckd_cvd/methodological_fixes/cvd_subtypes/consistency_check.csv")
        + ").\n\n"
        "**Internal AUROC (selected):**\n\n"
    )
    for _, r in st_int.iterrows():
        parts.append(
            f"- {r['cohort']} {r['outcome']}: AUROC {r['auroc_point']:.3f} "
            f"({cite('outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv')})\n"
        )
    parts.append("\n**Transport AUROC:**\n\n")
    pooled_n2k = 0.8743588708504542  # from table4
    for _, r in st_tr.iterrows():
        delta = ""
        if r["source"] == "KNHANES" and r["target"] == "NHANES" and r["outcome"] == "cvd_stroke":
            delta = " (largest drop vs pooled CVD transport ~0.800)"
        parts.append(
            f"- {r['source']} → {r['target']} {r['outcome']}: {r['auroc_point']:.3f}{delta} "
            f"({cite('outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv')})\n"
        )
    parts.append(
        f"\nPooled CVD NHANES→KNHANES transport AUROC = {pooled_n2k:.3f} ("
        + cite("manuscript/tables/table4_transport.csv")
        + ") — **higher** than any single subtype, likely **power** (more pooled positives).\n\n"
        "**Angina** transport KNHANES→NHANES AUROC 0.772 — smallest subtype drop (~0.018 vs pooled).\n\n"
        "Exploratory; BH FDR at q=0.10: "
        + cite("outputs/ckd_cvd/methodological_fixes/cvd_subtypes/fdr_results.csv")
        + " (all transport/internal AUROC>0.5 tests reject at q=0.10 — expected with large N).\n\n"
    )

    # Fix 6 subgroups
    sg = pd.read_csv(ROOT / "outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv")
    n_valid = int(sg["valid"].sum())
    n_fdr = int((sg["reject_fdr"] == True).sum())  # noqa: E712
    parts.append(
        f"""## Section 17.7 — Fix 6: expanded subgroup reporting

**102 rows** in subgroup file; **{n_valid}** cells met inclusion (n≥30, ≥10 positives, ≥2 outcome values). **{n_fdr}** subgroup-vs-overall ΔAUROC tests **FDR-significant** at q=0.10 (global BH).

Source: """
        + cite("outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv")
        + """.

**Examples of large ΔAUROC (NHANES CKD-lab, younger tercile vs overall):** ΔAUROC ≈ −0.149 (worse in youngest third). **Interpretation:** hypothesis-generating; **do not** deploy subgroup-specific thresholds without prospective validation.

**Subgroup calibration:** Uses Fix-3 recalibrated probabilities — AUROC can match while **calibration intercept** differs by subgroup (see calibration_intercept_subgroup column in same CSV).

**Heatmaps:** """
        + cite("outputs/ckd_cvd/methodological_fixes/subgroups/", "figures in subfolders if generated by section7")
        + """ — look for systematic patterns, not single-cell cherry-picks.

"""
    )
    parts.append(subgroup_narrative())
    parts.append(
        """
---

## Section 17.8 — How section 17 results integrate

| Fix | Status |
|-----|--------|
| 1 Cystatin C | **Blocked** — data absent |
| 2 Self-report CKD | **Success** — cross-national transport finding |
| 3 Calibration | **Success** — Brier ↓ 34–74%, AUROC preserved |
| 4 PSU bootstrap | **Documented** — modest CI impact |
| 5 CVD subtypes | **Exploratory** — stroke transport weakest |
| 6 Subgroups | **Expanded** — FDR-controlled descriptive |

---

"""
    )

    # PART 18
    parts.append(
        """# PART 18 — Honest synthesis

## Section 18.1 — What we found: three publishable findings

### 18.1.1 Pre-registered CKM Stage 4 null result (Phase F)

Direct Stage 4 prediction vs OR-combined models: ΔAUROC near zero (e.g., KNHANES direct_vs_or ΔAUROC +0.0051, CI includes 0). Source: """
        + cite("outputs/ckd_cvd/comparative/comparative_metrics.csv", "intersection_primary rows")
        + """. See **Part 14** in original document.

### 18.1.2 Self-reported vs lab CKD cross-national transport (Fix 2)

Lab CKD transports (AUROC ~0.78–0.81); self-report transports (AUROC ~0.61–0.66). **New, interpretable** finding about awareness vs biology.

### 18.1.3 KNN distance uncertainty signal (Section 16.5)

Spearman ρ 0.17–0.33 between distance-to-training and absolute error — **actionable** quality flag.

---

## Section 18.2 — What didn't work and why

### 18.2.1 FT-Transformer instability

NHANES CVD internal AUROC **0.572** vs LR **0.824** ("""
        + cite("outputs/ckd_cvd/threshold_metrics_cvd_nhanes.csv", "model=ft_transformer vs logistic_regression")
        + """). KNHANES Stage 4 FT-Transformer AUROC **0.544** vs LR **~0.84**. **Bad** — likely miscalibration + small-event instability; **not** claimed in primary paper.

### 18.2.2 Deep MTL NHANES regression

CVD ΔAUROC **−0.060**, Stage 4 **−0.059** (deep_mtl_vs_lr.csv). **Do not** headline deep learning superiority.

### 18.2.3 NHANES SMOTE largely flat or worse

Especially CVD MLSMOTE ΔAUROC **−0.080**.

### 18.2.4 KNN as classifier

ΔAUROC **−0.03 to −0.11** vs LR — expected.

### 18.2.5 Cystatin C blocked

Zero measurements — cannot strengthen CKD label.

---

## Section 18.3 — What we deliberately didn't do

See **Part 13** of original document, plus:

| Item | Reason |
|------|--------|
| Cluster-respecting train/test split | Would break comparability with Phase F splits |
| Adversarial debiasing | Not pre-registered |
| Subgroup-specific retraining | Multiplicity / overfitting |
| Longitudinal validation | Data not available |
| Cystatin C imputation | Would fabricate biology |

---

## Section 18.4 — Manuscript framing

| Finding | Headline? | Notes |
|---------|-----------|-------|
| Lab CKD transport + Phase F null | Yes | Pre-registered core |
| Self-report vs lab transport | Yes | New Fix 2 |
| KNN distance flag | Supplementary / discussion | Deployable idea |
| Calibration fix | Methods + revised probabilities | Fix 3 |
| Deep MTL / SMOTE / FT-Transformer | Supplementary only | Mixed or null |
| CVD subtypes | Exploratory supplement | Fix 5 |

"""
    )
    parts.append(part18_extended())
    parts.append(
        """
---

"""
    )

    # PART 19
    parts.append(
        """# PART 19 — Reproducibility and file map appendix

## Random seeds (`seeds.yaml` at repo root)

| Purpose | Seed value |
|---------|------------|
| Global / derived / QC | 20260521 |
| NHANES train/test split | 20260521 |
| KNHANES train/test split | 20260526 |
| CV folds | 20260522 |
| Bootstrap | 20260523 |
| PyTorch | 20260524 |
| MI (L2 sensitivity only) | 20260525 |

## How to re-run

```bash
# Supplementary ML pass (does not touch primary outputs)
python scripts/10_ckd_cvd/run_supplementary_ml.py

# Methodological fixes pass (hash-checks primary after)
python scripts/10_ckd_cvd/run_methodological_fixes.py

# Primary pipeline (unchanged by above if successful)
python scripts/10_ckd_cvd/run_all.py
```

Resume methodological fixes from step N: `CKM_METHFIX_FROM=N` (documented in orchestrator header).

## Integrity snapshots

| Snapshot | Path |
|----------|------|
| Before/after supplementary ML | `outputs/ckd_cvd/supplementary_ml/_artifacts/primary_output_hash_snapshot.csv` |
| After methodological fixes | `outputs/ckd_cvd/methodological_fixes/_artifacts/primary_hash_snapshot_after.csv` |

## Supplementary ML output index

| Subfolder | Key CSVs |
|-----------|----------|
| `smote/` | smote_comparison_metrics.csv, synthetic_quality_flags.csv |
| `cvd_error_analysis/` | error_overlap_ranking_*.csv, error_buckets_*.csv, threshold_sweep_*.csv |
| `debiasing/` | imbalance_strategies_comparison.csv, minority_class_alerts.csv, subgroup_performance.csv |
| `knn/` | knn_vs_lr.csv, distance_vs_error.csv, domain_shift_summary.csv |
| `deep_mtl/` | deep_mtl_vs_lr.csv, deep_mtl_metrics.csv |
| `tables/` | S-ML-1 … S-ML-6, formatted/table*.csv |

## Methodological fixes output index

| Subfolder | Key CSVs |
|-----------|----------|
| `cystatin_c/` | availability_audit.csv |
| `knhanes_self_report/` | metrics.csv, transport_results.csv, lab_vs_self_report_comparison.csv |
| `calibration/` | calibration_metrics.csv, calibration_method_comparison.csv |
| `psu_bootstrap/` | psu_vs_naive_comparison.csv |
| `cvd_subtypes/` | subtype_internal_metrics.csv, subtype_transport_metrics.csv, consistency_check.csv |
| `subgroups/` | subgroup_metrics_full.csv |
| `tables/` | S-FIX-1 … S-FIX-10 |

## Formatted performance tables (pre-fixes pass)

`python scripts/10_ckd_cvd/generate_formatted_performance_tables.py` → `outputs/ckd_cvd/supplementary_ml/tables/formatted/` and PDF `all_tables.pdf`.

"""
    )
    parts.append(part19_extended())
    parts.append(all_expansions())
    parts.append(
        """
---

*End of Parts 16–19. Return to `CKD_CVD_CKM_Methodology_Documentation.docx` for Parts 1–15.*
"""
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(parts)
    OUT.write_text(text, encoding="utf-8")
    lines = text.count("\n") + 1
    words = len(text.split())
    print(f"Wrote {OUT} ({lines} lines, ~{words} words)")


if __name__ == "__main__":
    main()
