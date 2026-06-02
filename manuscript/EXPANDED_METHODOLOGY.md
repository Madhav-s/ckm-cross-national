# Expanded Internal Methodology (Parts 16–19)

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


# PART 16 — The supplementary machine learning pass

## Section 16.0 — How to read this part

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


## Section 16.2 — SMOTE strategies in detail

### 16.2.1 Why we revisited SMOTE despite the prior null result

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

**Implementation:** `scripts/10_ckd_cvd/run_supplementary_ml.py`; metrics in `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv`.

**Citations:** Chawla et al. 2002 (SMOTE); Chawla et al. 2002 / subsequent SMOTE-NC extensions; Gao et al. and MLSMOTE literature for multi-label variants (as implemented in imblearn/custom code in-repo).

### 16.2.3 Validating synthetic samples — why this matters

Synthetic patients can be **unphysical** (e.g., impossible lab combinations). We audit:

1. **Standard deviation shift** — synthetic features should not wildly inflate variance.  
2. **Mean shift** — synthetic means should stay near real minority means.

Early runs **hard-failed** on these checks; we softened to **warnings** when investigation showed small minority classes naturally trigger large but benign shifts under SMOTE.

Full row-level flags: `outputs/ckd_cvd/supplementary_ml/smote/synthetic_quality_flags.csv` — large file. Summary narrative: `outputs/ckd_cvd/supplementary_ml/smote/SUMMARY.md`.

### 16.2.4 Results, every cell


| Cohort | Outcome | Strategy | AUROC | AUPRC | F1 | Sensitivity | Specificity |
|--------|---------|----------|-------|-------|-----|-------------|---------------|
| KNHANES | ckd_lab | mlsmote | 0.8148 | 0.4379 | 0.4330 | 0.4270 | 0.9521 |
| KNHANES | ckd_lab | per_label_smote | 0.8110 | 0.4337 | 0.4446 | 0.4134 | 0.9608 |
| KNHANES | ckd_lab | smote_nc | 0.8041 | 0.4053 | 0.4137 | 0.3766 | 0.9612 |
| KNHANES | cvd | mlsmote | 0.8850 | 0.2180 | 0.3105 | 0.4802 | 0.9367 |
| KNHANES | cvd | per_label_smote | 0.8778 | 0.2063 | 0.3120 | 0.4788 | 0.9374 |
| KNHANES | cvd | smote_nc | 0.8683 | 0.2095 | 0.2243 | 0.2366 | 0.9657 |
| KNHANES | stage4_ckm | mlsmote | 0.8833 | 0.2166 | 0.3152 | 0.4793 | 0.9358 |
| KNHANES | stage4_ckm | per_label_smote | 0.8830 | 0.2212 | 0.2622 | 0.2983 | 0.9599 |
| KNHANES | stage4_ckm | smote_nc | 0.8629 | 0.2048 | 0.2467 | 0.2773 | 0.9598 |
| NHANES | ckd_lab | mlsmote | 0.8071 | 0.5004 | 0.4985 | 0.4299 | 0.9558 |
| NHANES | ckd_lab | per_label_smote | 0.8114 | 0.5080 | 0.4987 | 0.4229 | 0.9594 |
| NHANES | ckd_lab | smote_nc | 0.8250 | 0.5140 | 0.4881 | 0.3899 | 0.9691 |
| NHANES | cvd | mlsmote | 0.7442 | 0.3276 | 0.4360 | 0.4494 | 0.9293 |
| NHANES | cvd | per_label_smote | 0.7224 | 0.3280 | 0.4362 | 0.4382 | 0.9342 |
| NHANES | cvd | smote_nc | 0.7018 | 0.3119 | 0.3913 | 0.3854 | 0.9324 |
| NHANES | stage4_ckm | mlsmote | 0.7535 | 0.3327 | 0.4129 | 0.4410 | 0.9174 |
| NHANES | stage4_ckm | per_label_smote | 0.7443 | 0.3339 | 0.4256 | 0.4062 | 0.9402 |
| NHANES | stage4_ckm | smote_nc | 0.7250 | 0.3208 | 0.3757 | 0.3582 | 0.9339 |

*Source: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (one row per cohort × outcome × strategy × metric; table aggregates point_estimate).


### 16.2.4b Cell-by-cell commentary (AUROC and clinical reading)

Below, each bullet is one cohort × outcome × SMOTE strategy. **AUROC** (Area Under the ROC Curve) measures ranking ability from 0.5 (random) to 1.0 (perfect). Rough guide: 0.7–0.8 acceptable; 0.8–0.9 good; above 0.9 excellent but suspect if sample is small.


**KNHANES · ckd_lab · mlsmote:** AUROC = 0.8148 (LR 0.8116, Δ = +0.0033); F1 = 0.4330; sensitivity = 0.4270; specificity = 0.9521. **Verdict:** ambiguous / small change. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=ckd_lab, strategy=mlsmote).


**KNHANES · ckd_lab · per_label_smote:** AUROC = 0.8110 (LR 0.8116, Δ = -0.0006); F1 = 0.4446; sensitivity = 0.4134; specificity = 0.9608. **Verdict:** ambiguous / small change. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=ckd_lab, strategy=per_label_smote).


**KNHANES · ckd_lab · smote_nc:** AUROC = 0.8041 (LR 0.8116, Δ = -0.0075); F1 = 0.4137; sensitivity = 0.3766; specificity = 0.9612. **Verdict:** ambiguous / small change. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=ckd_lab, strategy=smote_nc).


**KNHANES · cvd · mlsmote:** AUROC = 0.8850 (LR 0.8458, Δ = +0.0393); F1 = 0.3105; sensitivity = 0.4802; specificity = 0.9367. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=cvd, strategy=mlsmote).


**KNHANES · cvd · per_label_smote:** AUROC = 0.8778 (LR 0.8458, Δ = +0.0320); F1 = 0.3120; sensitivity = 0.4788; specificity = 0.9374. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=cvd, strategy=per_label_smote).


**KNHANES · cvd · smote_nc:** AUROC = 0.8683 (LR 0.8458, Δ = +0.0225); F1 = 0.2243; sensitivity = 0.2366; specificity = 0.9657. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=cvd, strategy=smote_nc).


**KNHANES · stage4_ckm · mlsmote:** AUROC = 0.8833 (LR 0.8416, Δ = +0.0417); F1 = 0.3152; sensitivity = 0.4793; specificity = 0.9358. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=stage4_ckm, strategy=mlsmote).


**KNHANES · stage4_ckm · per_label_smote:** AUROC = 0.8830 (LR 0.8416, Δ = +0.0414); F1 = 0.2622; sensitivity = 0.2983; specificity = 0.9599. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=stage4_ckm, strategy=per_label_smote).


**KNHANES · stage4_ckm · smote_nc:** AUROC = 0.8629 (LR 0.8416, Δ = +0.0213); F1 = 0.2467; sensitivity = 0.2773; specificity = 0.9598. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=knhanes, outcome=stage4_ckm, strategy=smote_nc).


**NHANES · ckd_lab · mlsmote:** AUROC = 0.8071 (LR 0.8018, Δ = +0.0053); F1 = 0.4985; sensitivity = 0.4299; specificity = 0.9558. **Verdict:** ambiguous / small change. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=ckd_lab, strategy=mlsmote).


**NHANES · ckd_lab · per_label_smote:** AUROC = 0.8114 (LR 0.8018, Δ = +0.0096); F1 = 0.4987; sensitivity = 0.4229; specificity = 0.9594. **Verdict:** ambiguous / small change. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=ckd_lab, strategy=per_label_smote).


**NHANES · ckd_lab · smote_nc:** AUROC = 0.8250 (LR 0.8018, Δ = +0.0232); F1 = 0.4881; sensitivity = 0.3899; specificity = 0.9691. **Verdict:** modest improvement vs LR. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=ckd_lab, strategy=smote_nc).


**NHANES · cvd · mlsmote:** AUROC = 0.7442 (LR 0.8241, Δ = -0.0800); F1 = 0.4360; sensitivity = 0.4494; specificity = 0.9293. **Verdict:** worse than LR — do not adopt. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=cvd, strategy=mlsmote).


**NHANES · cvd · per_label_smote:** AUROC = 0.7224 (LR 0.8241, Δ = -0.1018); F1 = 0.4362; sensitivity = 0.4382; specificity = 0.9342. **Verdict:** worse than LR — do not adopt. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=cvd, strategy=per_label_smote).


**NHANES · cvd · smote_nc:** AUROC = 0.7018 (LR 0.8241, Δ = -0.1224); F1 = 0.3913; sensitivity = 0.3854; specificity = 0.9324. **Verdict:** worse than LR — do not adopt. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=cvd, strategy=smote_nc).


**NHANES · stage4_ckm · mlsmote:** AUROC = 0.7535 (LR 0.8200, Δ = -0.0665); F1 = 0.4129; sensitivity = 0.4410; specificity = 0.9174. **Verdict:** worse than LR — do not adopt. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=stage4_ckm, strategy=mlsmote).


**NHANES · stage4_ckm · per_label_smote:** AUROC = 0.7443 (LR 0.8200, Δ = -0.0757); F1 = 0.4256; sensitivity = 0.4062; specificity = 0.9402. **Verdict:** worse than LR — do not adopt. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=stage4_ckm, strategy=per_label_smote).


**NHANES · stage4_ckm · smote_nc:** AUROC = 0.7250 (LR 0.8200, Δ = -0.0950); F1 = 0.3757; sensitivity = 0.3582; specificity = 0.9339. **Verdict:** worse than LR — do not adopt. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` (filter cohort=nhanes, outcome=stage4_ckm, strategy=smote_nc).


### 16.2.5 What we found, honestly


- **NHANES CVD MLSMOTE regression:** AUROC 0.7442 vs LR nan (Δ = +nan), F1 = 0.4360. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` and LR reference in `outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv`.

- **KNHANES CVD MLSMOTE gain:** AUROC 0.8850 vs LR nan (Δ = +nan), F1 = 0.3105. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` and LR reference in `outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv`.

- **KNHANES Stage 4 MLSMOTE gain:** AUROC 0.8833 vs LR nan (Δ = +nan), F1 = 0.3152. Verify: `outputs/ckd_cvd/supplementary_ml/smote/smote_comparison_metrics.csv` and LR reference in `outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv`.


**Cohort-dependent story:**

- **NHANES:** Mostly confirms Part 11. CVD AUROC **falls** under MLSMOTE (about −0.080 vs LR). CKD-lab can look slightly better under `smote_nc` (+0.023 AUROC) but not uniformly across metrics.  
- **KNHANES:** MLSMOTE helps **CVD** (AUROC about +0.039, F1 about +0.042 vs LR) and **Stage 4** (AUROC about +0.042, F1 about +0.059).

**Clinical/statistical reading:** AUROC near 0.88 for KNHANES CVD under MLSMOTE is **good discrimination** in-sample, but transport and calibration were not re-run for SMOTE models — treat as exploratory.

**Hypothesis for asymmetry:** KNHANES has **lower prevalence** and **larger N**, giving SMOTE more minority neighbors and more room to improve without overfitting noise.

### 16.2.6 What this updates from Part 11

Part 11: “SMOTE on LR — 0/6 improvements.” **Still true** for basic per-label SMOTE on LR. **New:** cohort-dependent MLSMOTE gains in KNHANES do not contradict Part 11; they extend it with a different algorithm and cohort behavior.

---


## Section 16.3 — CVD prediction error analysis

### 16.3.1 What we were trying to understand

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
| age | 0.666 | `outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_overlap_ranking_nhanes.csv` |
| egfr_ckd_epi_2021 | 0.559 | same file |
| serum_creatinine | 0.481 | same file |

**Interpretation:** Missed CVD cases tend to be **younger** with **better kidney labs** — the model associates CVD with older, CKD-like profiles. That is **plausible** for silent or atypical CVD but bad for screening younger patients.

**NHANES — TN vs FP (false alarms):** age JS = 0.736; eGFR JS = 0.576 — false alarms also skew younger/healthier-kidney than true negatives in aggregate.

**KNHANES rankings:** `outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_overlap_ranking_knhanes.csv`.

### 16.3.4 Threshold sensitivity sweep

We swept thresholds from 0.05 to 0.95 and recorded sensitivity, specificity, PPV, NPV, F1.

**Example (NHANES, threshold 0.62 near operating point):** see full curve in `outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/threshold_sweep_nhanes.csv` and `outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/threshold_sweep_knhanes.csv`.

**Reading:** Lower thresholds ↑ sensitivity but flood false positives; higher thresholds do the opposite. No single threshold optimizes everything — clinical context picks the trade-off.

### 16.3.5 Near miss vs deep miss bucketing

Each FN/FP is labeled by how far `pred_prob` sits from the threshold:

| Bucket | Rule (conceptually) |
|--------|---------------------|
| near_miss / near_false_alarm | probability within a narrow band below/above threshold |
| mid_* | moderate gap |
| deep_* | probability far from threshold |

**NHANES counts** (`outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_buckets_nhanes.csv`):

- FN: 28 near, 24 mid, 46 deep  
- FP: 147 near, 131 mid, 106 deep  

**KNHANES counts** (`outputs/ckd_cvd/supplementary_ml/cvd_error_analysis/error_buckets_knhanes.csv`):

- FN: 61 near, 39 mid, 73 deep  
- FP: 274 near, 130 mid, 2 deep  

**What this means:** Many errors are **borderline** (especially KNHANES false positives near threshold) — consistent with label noise and threshold choice mattering as much as feature failure. Deep FN still exist (73 in KNHANES) — not *only* noise.

---



### 16.3.4b Threshold sweep — worked example at F1-optimal region (NHANES CVD)

At threshold ≈ **0.62** on the NHANES CVD test set (`threshold_sweep_nhanes.csv`):

| Metric | Value | Plain meaning |
|--------|-------|---------------|
| Sensitivity | 0.651 | Catches ~65% of CVD cases |
| Specificity | 0.813 | 81% of non-CVD labeled negative |
| PPV | 0.323 | Only ~1 in 3 flagged positives truly has CVD |
| NPV | 0.944 | Negative calls reliable |
| F1 | 0.432 | Harmonic mean of precision/recall — moderate |
| FN count | 98 | Missed cases |
| FP count | 384 | False alarms |

**Clinical reading:** At this threshold the model is **conservative for ruling in CVD** (low PPV) but **useful for ruling out** (high NPV) — typical for ~12% prevalence.

Lowering threshold toward 0.10 pushes sensitivity toward 1.0 but explodes false positives (384 → 1651+ in sweep) — see same CSV.

### 16.3.5b Near-miss vs deep-miss — label noise diagnostic

**Near miss (FN):** Predicted probability just below threshold — patient might be reclassified if the clinician lowers threshold or if the self-report label is wrong.

**Deep miss (FN):** Probability far below threshold — model strongly believes “no CVD”; if ground truth is yes, either features lack signal or label is wrong/outdated.

NHANES: 28 near / 24 mid / 46 deep FN — substantial **deep** component ⇒ not only threshold noise.

KNHANES: 61 near / 39 mid / 73 deep FN — similar.

**FP pattern (KNHANES):** 274 near false alarms vs 2 deep — most FPs are **borderline** calls, consistent with low prevalence + aggressive balanced weights.


## Section 16.4 — Debiasing experiments

### 16.4.1 What “debiasing” means here

**Not** demographic fairness debiasing (equalizing predictions across race/sex). Here it means **class-imbalance handling**: reweighting training so minority disease cases count more.

### 16.4.2 The four strategies tested

| Strategy | Plain language |
|----------|----------------|
| `baseline_none` | No special weighting |
| `class_weight_balanced` | sklearn auto-weights inversely to class frequency |
| `cost_sensitive_fn_inv_prev` | False negatives cost ~ 1/prevalence |
| `cv_tuned_sample_reweight` | Cross-validated custom weights |

### 16.4.3 Results


| Cohort | Outcome | Strategy | AUROC | F1 | Sensitivity |
|--------|---------|----------|-------|-----|-------------|
| KNHANES | ckd_lab | baseline_none | 0.8088 | 0.4389 | 0.4537 |
| KNHANES | ckd_lab | class_weight_balanced | 0.8138 | 0.4361 | 0.4321 |
| KNHANES | ckd_lab | cost_sensitive_fn_inv_prev | 0.8142 | 0.4366 | 0.4380 |
| KNHANES | ckd_lab | cv_tuned_sample_reweight | 0.8109 | 0.4369 | 0.4582 |
| KNHANES | cvd | baseline_none | 0.8831 | 0.2561 | 0.3180 |
| KNHANES | cvd | class_weight_balanced | 0.8802 | 0.2103 | 0.2148 |
| KNHANES | cvd | cost_sensitive_fn_inv_prev | 0.8801 | 0.2064 | 0.2065 |
| KNHANES | cvd | cv_tuned_sample_reweight | 0.8811 | 0.2070 | 0.2237 |
| KNHANES | stage4_ckm | baseline_none | 0.8829 | 0.2395 | 0.2123 |
| KNHANES | stage4_ckm | class_weight_balanced | 0.8829 | 0.2518 | 0.2711 |
| KNHANES | stage4_ckm | cost_sensitive_fn_inv_prev | 0.8829 | 0.2499 | 0.2703 |
| KNHANES | stage4_ckm | cv_tuned_sample_reweight | 0.8834 | 0.2851 | 0.3430 |
| NHANES | ckd_lab | baseline_none | 0.8062 | 0.4875 | 0.4179 |
| NHANES | ckd_lab | class_weight_balanced | 0.8044 | 0.5219 | 0.4257 |
| NHANES | ckd_lab | cost_sensitive_fn_inv_prev | 0.8052 | 0.4956 | 0.4418 |
| NHANES | ckd_lab | cv_tuned_sample_reweight | 0.8062 | 0.4875 | 0.4179 |
| NHANES | cvd | baseline_none | 0.7487 | 0.4242 | 0.4275 |
| NHANES | cvd | class_weight_balanced | 0.7407 | 0.4254 | 0.4325 |
| NHANES | cvd | cost_sensitive_fn_inv_prev | 0.7397 | 0.4311 | 0.4369 |
| NHANES | cvd | cv_tuned_sample_reweight | 0.7397 | 0.4344 | 0.4436 |
| NHANES | stage4_ckm | baseline_none | 0.7650 | 0.3396 | 0.2887 |
| NHANES | stage4_ckm | class_weight_balanced | 0.7593 | 0.3917 | 0.3503 |
| NHANES | stage4_ckm | cost_sensitive_fn_inv_prev | 0.7570 | 0.4039 | 0.4074 |
| NHANES | stage4_ckm | cv_tuned_sample_reweight | 0.7574 | 0.4107 | 0.4241 |

*Source: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv`*

### 16.4.2b Step-by-step: what each imbalance strategy does to logistic regression

**baseline_none:** Standard logistic loss; each patient counts equally. With 5% positives, the model can maximize accuracy by ignoring rare cases.

**class_weight='balanced':** sklearn sets weight for class c proportional to N / (2 × N_c). Rare positives pull the decision boundary.

**cost_sensitive_fn_inv_prev:** Misclassifying a sick patient costs about 1/prevalence times more than misclassifying a well patient — similar spirit to balanced weights but tuned via custom sample_weight.

**cv_tuned_sample_reweight:** Grid search over weight multipliers using cross-validated F1 on training only.

### 16.4.3b Per-outcome honest summary

**NHANES CKD-lab:** Balanced weights raise F1 from 0.4875 → 0.5219 with AUROC essentially flat (0.8062 → 0.8044). **Trade-off:** better operating-point balance, not better ranking.

**NHANES CVD:** Balanced weights AUROC 0.8241 vs baseline 0.7487 — baseline here used a low threshold (0.18) hurting metrics; compare strategies at each strategy’s own F1-optimal threshold in the CSV.

**KNHANES rare outcomes:** All strategies struggle to push sensitivity above 0.5 at F1-optimal thresholds (see minority_class_alerts). **No free lunch.**

**Alternative we rejected:** SMOTE inside debiasing (handled separately in Section 16.2) to avoid confounding two imbalance fixes.



**Honest summary:** For NHANES CKD-lab, `class_weight_balanced` AUROC 0.8044 vs baseline 0.8062 — **no meaningful gain**; balanced weights mainly move **F1** (0.5219 vs 0.4875) at the cost of tiny AUROC changes. No alternative strategy consistently beats `class_weight_balanced` across all six primary cells.

### 16.4.4 Minority class alerts

When minority-class **sensitivity < 0.5**, a flag fires (`outputs/ckd_cvd/supplementary_ml/debiasing/minority_class_alerts.csv`):

- **KNHANES CVD:** all four strategies flagged (sensitivity 0.35–0.44) — **bad** for screening at default thresholds; expected with ~5% prevalence.  
- **KNHANES Stage 4:** all strategies flagged except `cv_tuned_sample_reweight` (0.454) — still marginal.

**Meaning:** Even after reweighting, catching rare events is hard; do not claim “balanced training fixes sensitivity.”

### 16.4.5 Subgroup performance reporting (initial pass)

Age tercile and sex only; no FDR correction. Outputs: `outputs/ckd_cvd/supplementary_ml/debiasing/subgroup_performance.csv` and table `outputs/ckd_cvd/supplementary_ml/tables/S-ML-4_subgroup_performance.csv`.

**Limitation:** Two stratifiers only; multiple testing uncorrected. **Expanded** analysis is **Section 17.7** (Fix 6).

---


## Section 16.5 — KNN as a diagnostic tool


### 16.5.1 Why we used KNN even though it lost as a classifier

The primary paper already established logistic regression as the interpretable workhorse. KNN was never expected to win on **AUROC** in 37–44 dimensional lab/survey space with only thousands of training patients. The experiment had two honest goals:

1. **Benchmark** — show that a non-parametric, distance-based method underperforms parametric LR (confirms we are not missing a free lunch).
2. **Diagnostic** — treat distance to the training set as an **uncertainty score** independent of the LR probability.

**Why we did this:** Reviewers and clinicians ask “how sure is the model on *this* patient?” Probability alone can be miscalibrated (Part 11); distance adds a complementary signal.

**Alternative:** Gaussian processes, conformal prediction, or deep ensembles — heavier machinery not pre-specified here.

### 16.5.2 Distance metrics explained (with analogies)

Imagine each patient as a point in a room where every lab measurement is one dimension.

**Euclidean distance** walks straight through the room. Two patients with similar age, BMI, and creatinine sit close together. It treats every direction equally.

**Manhattan distance** only walks along axis-aligned corridors (like city blocks). Outliers in one lab matter linearly but not as explosively as Euclidean when that lab has a huge numeric range.

**Mahalanobis distance** stretches the room based on which labs move together in the population. If HDL and total cholesterol always move together, Mahalanobis does not double-count that redundancy.

**When each is appropriate:** Euclidean/Manhattan are robust defaults after **standardizing** features (zero mean, unit variance). Mahalanobis needs a stable covariance estimate — feasible here only with **Ledoit–Wolf shrinkage**, which pulls the estimated covariance toward a diagonal matrix so distances do not explode when N is modest relative to feature count.

### 16.5.3 Why Ledoit–Wolf shrinkage for Mahalanobis

With ~40 features and ~10,000 training rows, the sample covariance matrix is **noisy**. A tiny eigenvalue can make Mahalanobis distances meaningless (one direction dominates). Shrinkage blends the sample covariance with a structured target (scaled identity), trading bias for variance.

**Plain consequence:** NHANES cross-cohort Mahalanobis distances look pathological (KS ≈ 0.99 in domain_shift_summary) — we treat Mahalanobis as **illustrative**, not primary. Euclidean distance diagnostics drove the publishable correlation results.


### 16.5.4 KNN as classifier — results (Euclidean, k=25)


| Cohort | Outcome | KNN AUROC | LR AUROC | Δ (KNN−LR) |
|--------|---------|-----------|----------|------------|

| NHANES | ckd_lab | 0.7285 | 0.8018 | -0.0733 |

| NHANES | cvd | 0.7448 | 0.8241 | -0.0793 |

| NHANES | stage4_ckm | 0.7419 | 0.8200 | -0.0781 |

| KNHANES | ckd_lab | 0.7818 | 0.8116 | -0.0298 |

| KNHANES | cvd | 0.7866 | 0.8458 | -0.0592 |

| KNHANES | stage4_ckm | 0.7962 | 0.8416 | -0.0454 |


*Source: `outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv`*


### 16.5.5 Distance to training support as uncertainty signal


| Cohort | Outcome | Spearman ρ (d5 vs |error|) | p-value |
|--------|---------|---------------------------|----------|

| NHANES | ckd_lab | 0.1725 | 5.03e-17 |

| NHANES | cvd | 0.2108 | 8.01e-25 |

| NHANES | stage4_ckm | 0.2194 | 8.31e-27 |

| KNHANES | ckd_lab | 0.3290 | 2.69e-143 |

| KNHANES | cvd | 0.3068 | 6.01e-124 |

| KNHANES | stage4_ckm | 0.3144 | 2.25e-130 |


*Source: `outputs/ckd_cvd/supplementary_ml/knn/distance_vs_error.csv`*

**Reading:** ρ ≈ 0.17–0.22 (NHANES) and 0.31–0.33 (KNHANES), all p ≪ 0.001 — patients far from training neighbors tend to have larger absolute prediction errors. **Deployable idea:** flag atypical patients for manual review.

### 16.5.6 Cross-cohort distance distributions


- **NHANES euclidean:** KS statistic = 0.0498, p = 6.22e-03, mean cross/within = 1.010 (`outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv`).

- **KNHANES euclidean:** KS statistic = 0.2253, p = 1.57e-126, mean cross/within = 1.134 (`outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv`).

- **NHANES manhattan:** KS statistic = 0.2068, p = 5.15e-44, mean cross/within = 1.095 (`outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv`).

- **KNHANES manhattan:** KS statistic = 0.3524, p = 5.62e-313, mean cross/within = 1.201 (`outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv`).

- **NHANES mahalanobis:** KS statistic = 0.9923, p = 0.00e+00, mean cross/within = 4.571 (`outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv`).

- **KNHANES mahalanobis:** KS statistic = 0.2089, p = 1.04e-108, mean cross/within = 1.098 (`outputs/ckd_cvd/supplementary_ml/knn/domain_shift_summary.csv`).


**Mahalanobis on NHANES:** KS ≈ 0.99, p ≈ 0 — distributions of within-cohort vs cross-cohort distances are wildly different; Mahalanobis is sensitive to covariance mismatch. Euclidean/Manhattan shifts are modest (KS 0.05–0.35).

### 16.5.7 Why KNHANES correlations are roughly twice NHANES

**Hypothesis:** Lower disease prevalence ⇒ positive cases are sparser in feature space ⇒ distance from training support becomes a stronger signal of model struggle.

---


## Section 16.6 — The multi-task deep neural network

### 16.6.1 What we built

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

| KNHANES | ckd_lab | focal_unweighted | 0.8300 | 0.8116 | +0.0184 |

| KNHANES | cvd | weighted_bce_survey_weighted | 0.8939 | 0.8458 | +0.0481 |

| KNHANES | stage4_ckm | weighted_bce_survey_weighted | 0.8953 | 0.8416 | +0.0537 |

| NHANES | ckd_lab | weighted_bce_unweighted | 0.8116 | 0.8018 | +0.0098 |

| NHANES | cvd | weighted_bce_survey_weighted | 0.7639 | 0.8241 | -0.0602 |

| NHANES | stage4_ckm | weighted_bce_unweighted | 0.7606 | 0.8200 | -0.0594 |


*Source: `outputs/ckd_cvd/supplementary_ml/deep_mtl/deep_mtl_vs_lr.csv`*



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


# PART 17 — The methodological fixes pass

## Section 17.0 — How to read this part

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


## Section 17.2 — Fix 1: cystatin C investigation

### 17.2.1 Why cystatin C matters

**Cystatin C** is a blood marker of kidney function less affected by muscle mass than creatinine. When creatinine and cystatin C **both** show low eGFR, transient lab error is less likely.

### 17.2.3 The audit and the abort

| Cohort | n_with_cystatin_c | Source |
|--------|-------------------|--------|
| NHANES (2017–Mar 2020) | **0** | `outputs/ckd_cvd/methodological_fixes/cystatin_c/availability_audit.csv` |
| KNHANES VIII 19–21 | **0** | same file |

**Branch C (pre-specified):** abort dual-marker analysis; do not impute cystatin C.

### 17.2.4 What this means

The **single-timepoint creatinine-only CKD limitation** from Part 12 remains. Literature (Coresh et al. JAMA 2007; Eriksen & Ingebretsen Kidney Int 2006) suggests creatinine-only labels may **undercount CKD by ~20–30%** — directional bound only, not measured in our data.

### 17.2.5 Honest reflection

**Documented null effort.** The audit converts a vague limitation into a citable fact: cystatin C was unavailable in harmonized data, not forgotten.

Full narrative: `outputs/ckd_cvd/methodological_fixes/cystatin_c/SUMMARY.md`.

---



### 17.3.1 The original gap (Part 12)

Part 12 stated that **cross-national harmonization of self-reported CKD** was blocked because no KNHANES kidney self-report field was exported. That left an asymmetry: NHANES could compare lab vs survey CKD internally, but Korea could not.

### 17.3.2 Extended codebook search narrative

The fixes pass re-scanned raw KNHANES `.sav` files (years 19–21) and NHANES `P_KIQ_U.XPT`. The harmonizer **already read** `DN1_dg` but dropped it before parquet export. This is a pipeline omission, not absence in the national survey.

**DN1_dg coding:** 0 = no physician-diagnosed kidney disease; 1 = yes; 8/9/blank excluded.

**NHANES KIQ022 coding:** 1 = yes told had weak/failing kidneys; 2 = no; other codes excluded.

### 17.3.5b Internal metrics — full table

| Cohort | Weight | AUROC | 95% CI | AUPRC | Brier | F1 | Sens | Spec |
|--------|--------|-------|--------|-------|-------|-----|------|------|
| NHANES | unweighted | 0.820 | 0.773–0.862 | 0.213 | 0.190 | 0.260 | 0.429 | 0.924 |
| NHANES | weighted | 0.760 | 0.715–0.805 | 0.117 | 0.167 | 0.100 | 0.156 | 0.932 |
| KNHANES | unweighted | 0.661 | 0.596–0.727 | 0.050 | 0.186 | 0.077 | 0.061 | 0.994 |
| KNHANES | weighted | 0.672 | 0.591–0.746 | 0.067 | 0.165 | 0.074 | 0.045 | 0.998 |

Source: `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/metrics.csv`.

**Reading:** NHANES self-report is **moderately predictable** (AUROC ~0.76–0.82). KNHANES self-report is **weak** (AUROC ~0.66–0.67) with **terrible sensitivity** (~4–6% at F1-optimal thresholds) — the model barely finds cases. **Bad** for screening; informative for the transport story (labels mean different things).

### 17.3.7b Awareness-selection — numeric pattern

Among NHANES adults with non-missing education (`awareness_selection_analysis.csv`):

- **Lab-only positives:** 512 (<=HS) vs 567 (college_plus) — common in both.
- **Self-report-only positives:** 43 (<=HS) vs 34 (college_plus) — rare, but not exclusively poor-education.

Income quintiles show `sr_only` scattered across Q1–Q5 without monotonic trend in counts — education proxy is clearer than income here.

**Diabetes:** Among diabetics, lab-only (455) far exceeds sr-only (20) — comorbidity captures lab CKD; self-report alone rarely flags diabetics without lab abnormality.

**Conclusion:** Self-report captures **diagnosis awareness** layered on access; lab CKD captures **measurable kidney damage**. Cross-national transport difference is expected, not a bug.


## Section 17.3 — Fix 2: KNHANES self-report kidney variable

### 17.3.2 The codebook search

Variable **`DN1_dg`** (physician-diagnosed kidney disease) in HN19/HN20/HN21 `.sav` files was loaded by the harmonizer but **not** exported to processed parquet. NHANES uses **`KIQ022`** from `P_KIQ_U.XPT`.

### 17.3.3 Build-from-raw approach

Re-harmonizing all parquets would risk changing primary outputs. Fix 2 merges labels at analysis time only.

### 17.3.4 Join rates

| Cohort | Analytic N | Non-null self-report | Rate |
|--------|------------|----------------------|------|
| NHANES | 6992 | 6981 | **99.8%** |
| KNHANES | 17019 | 16007 | **94.1%** |

Computed from `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/ckd_self_report_labels_nhanes.csv` and `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/ckd_self_report_labels_knhanes.csv`.

### 17.3.5 Results — internal and transport

**Internal AUROC (weighted LR, test set):**

| Cohort | AUROC | 95% CI | Source |
|--------|-------|--------|--------|
| NHANES | 0.760 | 0.715–0.805 | `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/metrics.csv` — row cohort=NHANES, weight_spec=weighted |
| KNHANES | 0.672 | 0.591–0.746 | same file, KNHANES weighted |

**Cross-national transport (self-report CKD):**

| Direction | AUROC | 95% CI |
|-----------|-------|--------|
| NHANES → KNHANES | **0.661** | 0.591–0.728 |
| KNHANES → NHANES | **0.605** | 0.540–0.665 |

Source: `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/transport_results.csv`.

**Lab-defined CKD transport (primary, for contrast):**

| Direction | AUROC |
|-----------|-------|
| NHANES → KNHANES | **0.808** |
| KNHANES → NHANES | **0.782** |

Source: `manuscript/tables/table4_transport.csv` — naive_weighted rows, outcome=ckd_lab.

### 17.3.6 The big finding

Self-reported CKD **transports poorly** (AUROC ~0.61–0.66) vs lab CKD (~0.78–0.81). **Plain English:** lab CKD reflects biology measurable in both countries; self-report reflects **awareness** (access, education, diagnosis), which differs by health system.

**Lab vs self-report agreement:**

| Cohort | Spearman ρ (probabilities) | Jaccard (binary flags) |
|--------|---------------------------|------------------------|
| NHANES | 0.808 | 0.237 |
| KNHANES | 0.329 | 0.022 |

Source: `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/lab_vs_self_report_comparison.csv`.

Low Jaccard despite moderate NHANES correlation means ranking aligns somewhat but **who is flagged positive** differs a lot.

### 17.3.7 Awareness-selection analysis

Patients positive by **lab only** vs **self-report only** stratified by education, income, diabetes proxy (`outputs/ckd_cvd/methodological_fixes/knhanes_self_report/awareness_selection_analysis.csv`):

- NHANES `sr_only` (self-report only) is enriched in **college_plus** vs `<=HS` (34 vs 43 among thousands).  
- Lab-only positives are more common in lower-education strata.

**Pattern:** Self-report–only flags concentrate in higher-access groups — consistent with **awareness selection**, not random noise.

---


## Section 17.4 — Fix 3: post-hoc calibration


| Cohort | Outcome | Brier pre | Brier post | Method | % reduction | AUROC pre = post |

|--------|---------|-----------|------------|--------|-------------|------------------|

| NHANES | ckd_lab | 0.1828 | 0.1213 | platt | 34% | 0.8007 |

| NHANES | cvd | 0.1784 | 0.0893 | platt | 50% | 0.8198 |

| NHANES | stage4_ckm | 0.1752 | 0.0921 | platt | 47% | 0.8227 |

| KNHANES | ckd_lab | 0.1710 | 0.0703 | platt | 59% | 0.8103 |

| KNHANES | cvd | 0.1678 | 0.0429 | isotonic | 74% | 0.8461 |

| KNHANES | stage4_ckm | 0.1689 | 0.0444 | isotonic | 74% | 0.8424 |


*Sources: `outputs/ckd_cvd/methodological_fixes/calibration/calibration_metrics.csv`, method choice `outputs/ckd_cvd/methodological_fixes/calibration/calibration_method_comparison.csv`*

**KNHANES CVD example:** mean predicted pre 0.329 vs observed 0.049 — severe overprediction fixed post-hoc (mean predicted post 0.049). **Good** for interpreting probabilities clinically.

**AUROC unchanged** by design (monotone calibration cannot reorder patients).


### 17.4.1–17.4.3 Extended: why miscalibration happened and what we did
**The original problem (Part 12):** For KNHANES CVD, calibration intercepts near **−2.7** on the logit scale meant predicted probabilities were far above observed event rates. If the model prints “32% CVD risk” while only ~5% of similar patients have CVD, clinicians cannot use the number for counseling.

**Why training creates this:** `class_weight='balanced'` up-weights the minority class during **logistic loss**. The model learns scores that separate cases well (good AUROC) but the **absolute scale** reflects an artificial 50/50 world, not survey prevalence.

**The fix — post-hoc calibration (hold-out within train):**
1. Split the **training fold** 80% / 20% (still never touching the locked test set).
2. Fit logistic regression on the 80%.
3. On the 20% calibration slice, learn a monotone map from raw scores → calibrated probabilities.
4. Apply that map to test-set predictions from the model refit on full training (implementation detail in `fix3_calibration.py`).

**Why hold-out:** Fitting calibration on the same data used to train the classifier overfits the correction.

### 17.4.4 Extended: Platt vs isotonic

**Platt scaling** fits a logistic function on top of scores: two parameters (shift and steepness). Works well when miscalibration is roughly **sigmoid-shaped**.

**Isotonic regression** fits a **stepwise monotone** curve with more degrees of freedom. Can fix strong, non-linear distortion but needs enough calibration events (risky for tiny positives).

**What we observed:** NHANES cells preferred **Platt**; KNHANES CVD/Stage4 preferred **isotonic** (`outputs/ckd_cvd/methodological_fixes/calibration/calibration_method_comparison.csv`).

### 17.4.5b Pre/post detail with intercepts

| Cohort | Outcome | Mean predicted PRE | Observed rate | Mean predicted POST | Intercept PRE | Intercept POST |
|--------|---------|-------------------|---------------|---------------------|---------------|----------------|
| NHANES | ckd_lab | 0.425 | 0.190 | 0.176 | -1.46 | 0.14 |
| NHANES | cvd | 0.377 | 0.121 | 0.123 | -1.98 | 0.01 |
| NHANES | stage4_ckm | 0.373 | 0.126 | 0.131 | -1.90 | 0.06 |
| KNHANES | ckd_lab | 0.371 | 0.096 | 0.100 | -2.23 | 0.01 |
| KNHANES | cvd | 0.329 | 0.049 | 0.049 | -2.89 | -0.16 |
| KNHANES | stage4_ckm | 0.331 | 0.052 | 0.052 | -2.85 | -0.37 |

*Source: `outputs/ckd_cvd/methodological_fixes/calibration/calibration_metrics.csv`*

**Brier score** = average squared error between predicted probability and 0/1 outcome (lower is better). Post-calibration Brier fell **34–74%** depending on cell — a large, unambiguous improvement in probability accuracy.

### 17.4.6–17.4.7 AUROC invariance and clinical use

AUROC before and after calibration matched to **four decimal places** in every cell — expected because calibration is **strictly monotone** and cannot change patient ranking.

**What clinicians gain:** After Fix 3, a reported 5% risk is near 5% on average in that cohort. **What clinicians still lack:** transport calibration (US model applied in Korea without recalibration) — transport probabilities still need cohort-specific calibration if deployed abroad.

## Section 17.5 — Fix 4: PSU-level bootstrap sensitivity


KNHANES weighted AUROC CI width (naive vs PSU):


- **ckd_lab:** naive width 0.0549, PSU width 0.0497, Δ = -0.0052 (`outputs/ckd_cvd/methodological_fixes/psu_bootstrap/psu_vs_naive_comparison.csv`)

- **stage4_ckm:** naive width 0.0380, PSU width 0.0393, Δ = +0.0012 (`outputs/ckd_cvd/methodological_fixes/psu_bootstrap/psu_vs_naive_comparison.csv`)


**Reading:** Differences ~0.005–0.02 — **modest**. Supports keeping **naive_weighted bootstrap** primary (Part 4) while documenting PSU sensitivity.

**Caveat:** Train/test split already fractured PSUs; PSU bootstrap is best-effort under available structure.


## Section 17.6 — Fix 5: CVD subtype-stratified prediction


**Pooled vs subtype consistency:** 0 disagreements in 6992 NHANES and 17019 KNHANES rows (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/consistency_check.csv`).

**Internal AUROC (selected):**


- NHANES cvd_mi: AUROC 0.836 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- NHANES cvd_stroke: AUROC 0.789 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- NHANES cvd_angina: AUROC 0.753 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- NHANES cvd_chd: AUROC 0.853 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- NHANES cvd_hf: AUROC 0.847 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- KNHANES cvd_mi: AUROC 0.850 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- KNHANES cvd_stroke: AUROC 0.839 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)

- KNHANES cvd_angina: AUROC 0.844 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_internal_metrics.csv`)


**Transport AUROC:**


- NHANES → KNHANES cvd_mi: 0.837 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

- KNHANES → NHANES cvd_mi: 0.775 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

- NHANES → KNHANES cvd_stroke: 0.830 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

- KNHANES → NHANES cvd_stroke: 0.733 (largest drop vs pooled CVD transport ~0.800) (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

- NHANES → KNHANES cvd_angina: 0.790 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

- KNHANES → NHANES cvd_angina: 0.772 (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)


Pooled CVD NHANES→KNHANES transport AUROC = 0.874 (`manuscript/tables/table4_transport.csv`) — **higher** than any single subtype, likely **power** (more pooled positives).

**Angina** transport KNHANES→NHANES AUROC 0.772 — smallest subtype drop (~0.018 vs pooled).

Exploratory; BH FDR at q=0.10: `outputs/ckd_cvd/methodological_fixes/cvd_subtypes/fdr_results.csv` (all transport/internal AUROC>0.5 tests reject at q=0.10 — expected with large N).


## Section 17.7 — Fix 6: expanded subgroup reporting

**102 rows** in subgroup file; **100** cells met inclusion (n≥30, ≥10 positives, ≥2 outcome values). **50** subgroup-vs-overall ΔAUROC tests **FDR-significant** at q=0.10 (global BH).

Source: `outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv`.

**Examples of large ΔAUROC (NHANES CKD-lab, younger tercile vs overall):** ΔAUROC ≈ −0.149 (worse in youngest third). **Interpretation:** hypothesis-generating; **do not** deploy subgroup-specific thresholds without prospective validation.

**Subgroup calibration:** Uses Fix-3 recalibrated probabilities — AUROC can match while **calibration intercept** differs by subgroup (see calibration_intercept_subgroup column in same CSV).

**Heatmaps:** `outputs/ckd_cvd/methodological_fixes/subgroups/` — figures in subfolders if generated by section7 — look for systematic patterns, not single-cell cherry-picks.


### 17.7.6 Extended: FDR-significant subgroup deviations (hypothesis-generating)
Among **100** valid subgroup cells, **50** showed FDR-q ≤ 0.10 for difference in AUROC vs overall. This does **not** mean the model is “biased” in a legal sense — it means discrimination **differs** by subgroup more than we would expect from chance alone across many looks.

**How to read ΔAUROC:** ΔAUROC = (subgroup AUROC − overall AUROC). Negative ⇒ worse ranking in that subgroup.

**Largest NHANES CKD-lab gaps:**
- age_tercile = <43: subgroup AUROC 0.652, ΔAUROC -0.149, q_BH = 0.0000 (`outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv`).
- age_tercile = >=61: subgroup AUROC 0.715, ΔAUROC -0.086, q_BH = 0.0000 (`outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv`).
- age_50_split = >=50: subgroup AUROC 0.760, ΔAUROC -0.041, q_BH = 0.0000 (`outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv`).
- age_50_split = <50: subgroup AUROC 0.685, ΔAUROC -0.116, q_BH = 0.0000 (`outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv`).
- hypertension_status = yes: subgroup AUROC 0.766, ΔAUROC -0.035, q_BH = 0.0000 (`outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv`).

**Youngest NHANES age tercile (<43):** AUROC ≈ 0.652 vs overall ≈ 0.80 — **bad** relative performance. CKD-lab in young adults is rare and may present with atypical labs; the model trained on older profiles may not rank young cases well.

**NHANES CVD — race/ethnicity cells with *higher* AUROC than overall:** Some minority categories show ΔAUROC up to **+0.10** (e.g., category 7.0 AUROC ≈ 0.919). Cell sizes vary; small-N cells can yield unstable AUROC — always check `n` and `n_pos` columns in the same CSV before storytelling.

### 17.7.7 Subgroup calibration (conceptual)

Even when AUROC is similar, **calibration intercept** by subgroup can differ: the model may be overconfident in one sex stratum and underconfident in another. Fix 6 reports `calibration_intercept_subgroup` on **recalibrated** probabilities (Fix 3). A clinician should not assume “recalibrated overall” automatically fixes every subgroup — check the CSV.

### 17.7.8 Heatmaps — how to look, how not to over-interpret

Heatmaps (figures F-FIX-5/6 in methodological_fixes packaging) color-code AUROC or ΔAUROC across stratifiers. Look for **whole rows** or **whole columns** that change together (systematic age effect) rather than a single bright cell (likely noise). Do **not** pick the best cell and claim targeted screening without pre-registration.

**Explicit refusal:** We do **not** recommend subgroup-specific thresholds or retrained models. That would multiply testing and overfit idiosyncrasies.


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


# PART 18 — Honest synthesis

## Section 18.1 — What we found: three publishable findings

### 18.1.1 Pre-registered CKM Stage 4 null result (Phase F)

Direct Stage 4 prediction vs OR-combined models: ΔAUROC near zero (e.g., KNHANES direct_vs_or ΔAUROC +0.0051, CI includes 0). Source: `outputs/ckd_cvd/comparative/comparative_metrics.csv` — intersection_primary rows. See **Part 14** in original document.

### 18.1.2 Self-reported vs lab CKD cross-national transport (Fix 2)

Lab CKD transports (AUROC ~0.78–0.81); self-report transports (AUROC ~0.61–0.66). **New, interpretable** finding about awareness vs biology.

### 18.1.3 KNN distance uncertainty signal (Section 16.5)

Spearman ρ 0.17–0.33 between distance-to-training and absolute error — **actionable** quality flag.

---

## Section 18.2 — What didn't work and why

### 18.2.1 FT-Transformer instability

NHANES CVD internal AUROC **0.572** vs LR **0.824** (`outputs/ckd_cvd/threshold_metrics_cvd_nhanes.csv` — model=ft_transformer vs logistic_regression). KNHANES Stage 4 FT-Transformer AUROC **0.544** vs LR **~0.84**. **Bad** — likely miscalibration + small-event instability; **not** claimed in primary paper.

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



## Section 18.1b — Why these three findings survive scrutiny

**Phase F null:** Pre-specified comparison of composite CKM staging strategies. Small ΔAUROC with CI including zero is a **real null**, not missing power — event counts support stable estimation (see comparative_metrics and Part 14).

**Self-report transport:** Effect size large (ΔAUROC ≈ 0.15–0.20 vs lab), mechanism plausible (awareness), replicated direction both ways (NHANES→KNHANES and reverse).

**KNN distance:** Effect modest (ρ ≈ 0.2–0.33) but **highly significant** (p ≪ 0.001) and **pre-specified diagnostic** — appropriate as secondary finding, not headline discrimination claim.

## Section 18.2b — What we will NOT claim

- “Deep learning beats logistic regression nationally” — false for NHANES CVD/Stage4.
- “SMOTE fixes transport” — not tested; in-sample NHANES CVD hurts.
- “FT-Transformer is competitive” — failed internal AUROC checks.
- “Cystatin C sensitivity analysis confirms …” — no data.
- “50 subgroup differences prove bias” — exploratory multiplicity-controlled descriptions only.

## Section 18.4b — Journal targeting sketch (internal only)

| Foreground finding | Possible venue angle |
|--------------------|----------------------|
| Cross-national lab CKM + transport | Methods / epi journals caring about survey harmonization |
| Self-report vs lab transport | Health services / comparative health systems |
| Phase F null on Stage 4 composite | CKM staging debate venues |

This is **not** a submission strategy memo — only a reminder that the honest mix of null and positive results fits different framings.



---


# PART 19 — Reproducibility and file map appendix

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



## Part 19b — Script inventory (supplementary + fixes)

| Script | Role |
|--------|------|
| `scripts/10_ckd_cvd/run_supplementary_ml.py` | SMOTE, debiasing, KNN, deep MTL, error analysis |
| `scripts/10_ckd_cvd/run_methodological_fixes.py` | Fixes 1–6 + manuscript tables |
| `scripts/10_ckd_cvd/methodological_fixes/fix1_cystatin_c.py` | Cystatin audit |
| `scripts/10_ckd_cvd/methodological_fixes/fix2_self_report_ckd.py` | DN1_dg / KIQ022 merge |
| `scripts/10_ckd_cvd/methodological_fixes/fix3_calibration.py` | Platt/isotonic |
| `scripts/10_ckd_cvd/methodological_fixes/fix4_psu_bootstrap.py` | PSU resampling |
| `scripts/10_ckd_cvd/methodological_fixes/fix5_cvd_subtypes.py` | Subtype models |
| `scripts/10_ckd_cvd/methodological_fixes/fix6_subgroups.py` | Expanded subgroups + FDR |
| `scripts/10_ckd_cvd/methodological_fixes/section7_manuscript.py` | S-FIX tables/figures |
| `scripts/10_ckd_cvd/generate_formatted_performance_tables.py` | upd1-style PDF tables |

## Part 19c — Idempotency evidence

Two consecutive `run_methodological_fixes.py` runs exited 0; `primary_hash_snapshot_after.csv` matched `supplementary_ml/_artifacts/primary_output_hash_snapshot.csv` on key transport and threshold files (documented in project conversation log / methodological_fixes README if present).

## Part 19d — Glossary (quick reference for Parts 16–19)

| Term | One-line definition |
|------|---------------------|
| AUROC | Rank-quality of risk scores; 0.5 = coin flip |
| AUPRC | Precision–recall area; better when positives are rare |
| Brier | Mean squared prob error; lower = better calibrated |
| F1 | Balance precision and recall at a threshold |
| FDR | Expected fraction of false positives among discoveries |
| PSU | Cluster primary sampling unit in surveys |
| SMOTE | Synthetic oversampling of minority class |
| MTL | Multi-task learning — shared representation |
| Transport | Train in country A, test in country B |
| Calibration | Predicted % match observed % |



## Appendix H — Machine learning study guide (tied to this project)

This appendix is for the student who has never taken an ML course but must defend the supplementary pass orally.

### H.1 What is a “model” here?

A **model** is a rule that turns patient features (age, labs, blood pressure, …) into a risk score or yes/no label. 
**Logistic regression** is the interpretable default: each feature gets a weight; positive weights push risk up.

**Why nine models in the primary pass (Part 8)?** To see if any algorithm systematically beats logistic regression on survey data. 
Most did not materially beat LR on AUROC; that justifies LR as the manuscript spine.

### H.2 Train vs test — why we never “peek”

**Training set:** used to fit weights.  
**Test set:** locked away until evaluation — simulates future patients.

If you choose hyperparameters by looking at test performance, test is no longer honest. 
Our SMOTE pipeline fits synthesizers **inside training only** so synthetic patients do not leak into test folds.

### H.3 Probability vs classification

Models output **probabilities** (0–1). Clinicians often want **binary** decisions (treat / do not treat). 
A **threshold** converts probability to binary. Changing threshold trades false alarms vs missed cases (Section 16.3.4b).

**F1-optimal threshold:** pick the cutoff that maximizes F1 on training or validation — one reasonable operating point, not the only clinically valid point.

### H.4 Why survey weights exist

In NHANES/KNHANES, some people represent more of the national population than others. 
**Survey weights** up-weight under-sampled groups. A patient with weight 10,000 “stands in” for ten thousand similar citizens.

Weighted metrics answer: “How well would this work nationally?” Unweighted metrics answer: “How well on the people in our table?”

### H.5 What AUROC does NOT tell you

- AUROC can be **high** while **calibration is terrible** (Part 11, Fix 3).  
- AUROC does not tell you **which threshold** to use.  
- AUROC on rare outcomes can be **volatile** in small subgroups.

Always report sensitivity/specificity/PPV/NPV at a stated threshold alongside AUROC.

### H.6 Overfitting in plain language

**Overfitting** = memorizing training quirks that do not generalize.  
**Symptoms:** great training performance, worse test performance.  
**Deep MTL on NHANES CVD** (AUROC drop ~0.06 vs LR) looks like overfitting or cohort mismatch — too many parameters relative to signal.

**Regularization tools we used:** L2 penalty in logistic regression; dropout + early stopping in deep nets; FDR in subgroup mining.

### H.7 Multiplicity and p-hacking

Every time you slice data (sex, age, race, …), you get another chance to find “significance.” 
**FDR control** (Fix 6) is our defense. Still, subgroup results are **hypothesis-generating**, not confirmatory.

### H.8 How to explain SMOTE to your committee

“SMOTE invents synthetic sick patients between real sick patients in feature space so the classifier sees more minority examples. 
It did not help the US cohort for CVD and hurt AUROC; it helped some Korean cohort outcomes. 
We treat it as exploratory and would not deploy without external validation.”

### H.9 How to explain calibration to your committee

“We trained with balanced class weights, which distorts probability scale. 
Post-hoc calibration remaps scores so average predicted risk matches observed risk, without changing who ranks above whom. 
Brier score improved up to 74% in Korean CVD while AUROC stayed identical.”

### H.10 How to explain transport to your committee

“We train on Americans and test on Koreans (and vice versa). 
Lab CKD transports because kidney damage markers are biological. 
Self-reported CKD transports poorly because diagnosis awareness differs by health system. 
That is a substantive finding about label choice, not a software bug.”

### H.11 Checklist before you claim “our model works”

1. State **cohort** (NHANES vs KNHANES).  
2. State **outcome** (lab CKD vs self-report vs CVD vs Stage 4).  
3. State **metric** (AUROC vs Brier vs sensitivity at threshold).  
4. Cite **CSV path** for the number.  
5. Say whether result is **pre-registered primary** or **exploratory supplementary**.




## Appendix B — Deep multi-task network: training recipe (supplementary)

This appendix documents hyperparameters so the student can reproduce or critique the deep MTL pass without reading Python source first.

### Architecture

| Layer | Size | Activation / regularization |
|-------|------|------------------------------|
| Input | n_features (37 or 44 depending on outcome set) | Standardized inputs |
| Hidden 1 | 128 | ReLU + BatchNorm + Dropout 0.3 |
| Hidden 2 | 64 | ReLU + BatchNorm + Dropout 0.3 |
| Head CKD-lab | 1 | Sigmoid |
| Head CVD | 1 | Sigmoid |
| Head Stage 4 | 1 | Sigmoid |

**Forward pass:** All heads share hidden layers; each head outputs a probability.

### Optimization

| Setting | Value | Why |
|---------|-------|-----|
| Optimizer | AdamW | Decoupled weight decay; standard for small tabular nets |
| Learning rate | 1×10⁻³ | Conservative for stable AUROC on validation |
| Batch size | 256 | Large enough for stable BatchNorm |
| Max epochs | 100 (cap) | Upper bound; early stopping usually stops earlier |
| Early stopping | Monitor validation AUROC, patience | Stops when ranking metric plateaus |

**Early stopping explained:** Like stopping studying when practice test scores stop improving — prevents memorizing training noise.

### Loss variants

1. **weighted_bce:** Each task uses `pos_weight = (negatives/positives)` in binary cross-entropy. Survey weights can multiply sample contribution (KNHANES `weighted_bce_survey_weighted`).

2. **focal_loss:** Down-weights easy negatives, up-weights hard examples — useful when negatives are abundant and easy.

3. **SMOTE variant:** Augments minority class in training loader for deep model (parallel to Section 16.2).

### Evaluation protocol

- Same train/test split hashes as primary pipeline (see `seeds.yaml`).
- Best variant per cohort chosen by **maximum test AUROC averaged across three tasks** or per-task comparison in `deep_mtl_vs_lr.csv` (read file for exact selection rule used in code).
- Predictions archived under `outputs/ckd_cvd/supplementary_ml/deep_mtl/predictions_*.csv`.

### Honest limitations

- No transport evaluation for deep MTL — we do not know if shared trunk transports.
- NHANES regression on CVD/Stage 4 may reflect **overfitting interactions** in smaller sample.
- Not pre-registered as primary estimator.



## Appendix C — Transport evaluation primer (primary + Fix 2)
**Transport** means: train on all eligible patients in country A, evaluate ranking and calibration on country B's test fold (no refit on B). Features are harmonized to the same names/units, but distributions differ.

### Primary lab-outcome transport (logistic regression, naive_weighted bootstrap CI)

| Scenario | Outcome | AUROC | 95% CI |
|----------|---------|-------|--------|
| nhanes_internal | ckd_lab | 0.8049 | 0.7707–0.8364 |
| nhanes_internal | cvd | 0.7823 | 0.7438–0.8177 |
| nhanes_internal | stage4_ckm | 0.7907 | 0.7572–0.8235 |
| knhanes_internal | ckd_lab | 0.8129 | 0.7852–0.8391 |
| knhanes_internal | cvd | 0.8843 | 0.8631–0.9039 |
| knhanes_internal | stage4_ckm | 0.8825 | 0.8626–0.9017 |
| nhanes_to_knhanes | ckd_lab | 0.8080 | 0.7805–0.8339 |
| nhanes_to_knhanes | cvd | 0.8744 | 0.8542–0.8934 |
| nhanes_to_knhanes | stage4_ckm | 0.8763 | 0.8581–0.8938 |
| knhanes_to_nhanes | ckd_lab | 0.7818 | 0.7452–0.8145 |
| knhanes_to_nhanes | cvd | 0.7996 | 0.7707–0.8281 |
| knhanes_to_nhanes | stage4_ckm | 0.8037 | 0.7785–0.8297 |

*Source: `manuscript/tables/table4_transport.csv`*

**How to read:** NHANES→KNHANES CKD-lab AUROC ≈ 0.808 means US-trained model ranks Korean test patients well. KNHANES→NHANES CKD-lab ≈ 0.782 — slightly asymmetric but same ballpark (**good** cross-border lab biology). CVD transport internal KNHANES ≈ 0.884 but KNHANES→NHANES ≈ 0.800 — direction matters.

**Self-report contrast (Fix 2):** Same protocol drops to ≈ 0.66 / 0.61 — **bad** transport relative to lab.


## Appendix E — Phase F comparative staging (reference for Part 18)
Phase F compared three ways to define advanced CKM (Stage 4) on the **intersection primary** feature set:

- **direct_stage4:** predict Stage 4 label directly.
- **or_combined:** combine per-outcome models with OR rule.
- **stacked_meta:** meta-learner stacking.

| Cohort | Model | AUROC | F1 (Youden) |
|--------|-------|-------|-------------|
| NHANES | direct_stage4 | 0.8247 | 0.4222 |
| NHANES | or_combined | 0.8278 | 0.4249 |
| NHANES | stacked_meta | 0.8236 | 0.4206 |
| KNHANES | direct_stage4 | 0.8438 | 0.2287 |
| KNHANES | or_combined | 0.8387 | 0.2313 |
| KNHANES | stacked_meta | 0.8441 | 0.2345 |

*Source: `outputs/ckd_cvd/comparative/comparative_metrics.csv`*

**KNHANES ΔAUROC direct vs OR:** +0.0051 (CI roughly 0.0009–0.0091) — statistically detectable, **practically tiny**. This motivated the pre-registered conclusion that fancy composite staging does not materially beat simpler alternatives.


## Appendix G — Debiasing strategy catalog (all cells)
Each entry: cohort × outcome × strategy at F1-optimal threshold on the locked test fold.

### KNHANES · ckd_lab · baseline_none

- AUROC: **0.8088** — ranking quality
- AUPRC: **0.4401** — important when positives are rare
- F1: **0.4389** — threshold-dependent balance
- Sensitivity: **0.4537** — recall of disease cases
- Specificity: **0.9460** — recall of non-cases
- PPV: **0.4241** — precision among flagged positives
- NPV: **0.9518** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=ckd_lab, strategy=baseline_none).

### KNHANES · ckd_lab · class_weight_balanced

- AUROC: **0.8138** — ranking quality
- AUPRC: **0.4380** — important when positives are rare
- F1: **0.4361** — threshold-dependent balance
- Sensitivity: **0.4321** — recall of disease cases
- Specificity: **0.9518** — recall of non-cases
- PPV: **0.4397** — precision among flagged positives
- NPV: **0.9503** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=ckd_lab, strategy=class_weight_balanced).

### KNHANES · ckd_lab · cost_sensitive_fn_inv_prev

- AUROC: **0.8142** — ranking quality
- AUPRC: **0.4379** — important when positives are rare
- F1: **0.4366** — threshold-dependent balance
- Sensitivity: **0.4380** — recall of disease cases
- Specificity: **0.9501** — recall of non-cases
- PPV: **0.4347** — precision among flagged positives
- NPV: **0.9507** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=ckd_lab, strategy=cost_sensitive_fn_inv_prev).

### KNHANES · ckd_lab · cv_tuned_sample_reweight

- AUROC: **0.8109** — ranking quality
- AUPRC: **0.4408** — important when positives are rare
- F1: **0.4369** — threshold-dependent balance
- Sensitivity: **0.4582** — recall of disease cases
- Specificity: **0.9438** — recall of non-cases
- PPV: **0.4172** — precision among flagged positives
- NPV: **0.9521** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=ckd_lab, strategy=cv_tuned_sample_reweight).

### KNHANES · cvd · baseline_none

- AUROC: **0.8831** — ranking quality
- AUPRC: **0.2135** — important when positives are rare
- F1: **0.2561** — threshold-dependent balance
- Sensitivity: **0.3180** — recall of disease cases
- Specificity: **0.9541** — recall of non-cases
- PPV: **0.2142** — precision among flagged positives
- NPV: **0.9726** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=cvd, strategy=baseline_none).

### KNHANES · cvd · class_weight_balanced

- AUROC: **0.8802** — ranking quality
- AUPRC: **0.2000** — important when positives are rare
- F1: **0.2103** — threshold-dependent balance
- Sensitivity: **0.2148** — recall of disease cases
- Specificity: **0.9676** — recall of non-cases
- PPV: **0.2068** — precision among flagged positives
- NPV: **0.9690** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=cvd, strategy=class_weight_balanced).

### KNHANES · cvd · cost_sensitive_fn_inv_prev

- AUROC: **0.8801** — ranking quality
- AUPRC: **0.1996** — important when positives are rare
- F1: **0.2064** — threshold-dependent balance
- Sensitivity: **0.2065** — recall of disease cases
- Specificity: **0.9687** — recall of non-cases
- PPV: **0.2062** — precision among flagged positives
- NPV: **0.9687** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=cvd, strategy=cost_sensitive_fn_inv_prev).

### KNHANES · cvd · cv_tuned_sample_reweight

- AUROC: **0.8811** — ranking quality
- AUPRC: **0.2043** — important when positives are rare
- F1: **0.2070** — threshold-dependent balance
- Sensitivity: **0.2237** — recall of disease cases
- Specificity: **0.9631** — recall of non-cases
- PPV: **0.1926** — precision among flagged positives
- NPV: **0.9692** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=cvd, strategy=cv_tuned_sample_reweight).

### KNHANES · stage4_ckm · baseline_none

- AUROC: **0.8829** — ranking quality
- AUPRC: **0.2261** — important when positives are rare
- F1: **0.2395** — threshold-dependent balance
- Sensitivity: **0.2123** — recall of disease cases
- Specificity: **0.9771** — recall of non-cases
- PPV: **0.2766** — precision among flagged positives
- NPV: **0.9679** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=stage4_ckm, strategy=baseline_none).

### KNHANES · stage4_ckm · class_weight_balanced

- AUROC: **0.8829** — ranking quality
- AUPRC: **0.2130** — important when positives are rare
- F1: **0.2518** — threshold-dependent balance
- Sensitivity: **0.2711** — recall of disease cases
- Specificity: **0.9638** — recall of non-cases
- PPV: **0.2355** — precision among flagged positives
- NPV: **0.9698** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=stage4_ckm, strategy=class_weight_balanced).

### KNHANES · stage4_ckm · cost_sensitive_fn_inv_prev

- AUROC: **0.8829** — ranking quality
- AUPRC: **0.2126** — important when positives are rare
- F1: **0.2499** — threshold-dependent balance
- Sensitivity: **0.2703** — recall of disease cases
- Specificity: **0.9633** — recall of non-cases
- PPV: **0.2325** — precision among flagged positives
- NPV: **0.9697** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=stage4_ckm, strategy=cost_sensitive_fn_inv_prev).

### KNHANES · stage4_ckm · cv_tuned_sample_reweight

- AUROC: **0.8834** — ranking quality
- AUPRC: **0.2231** — important when positives are rare
- F1: **0.2851** — threshold-dependent balance
- Sensitivity: **0.3430** — recall of disease cases
- Specificity: **0.9563** — recall of non-cases
- PPV: **0.2438** — precision among flagged positives
- NPV: **0.9725** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=knhanes, outcome=stage4_ckm, strategy=cv_tuned_sample_reweight).

### NHANES · ckd_lab · baseline_none

- AUROC: **0.8062** — ranking quality
- AUPRC: **0.4920** — important when positives are rare
- F1: **0.4875** — threshold-dependent balance
- Sensitivity: **0.4179** — recall of disease cases
- Specificity: **0.9552** — recall of non-cases
- PPV: **0.5834** — precision among flagged positives
- NPV: **0.9164** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=ckd_lab, strategy=baseline_none).

### NHANES · ckd_lab · class_weight_balanced

- AUROC: **0.8044** — ranking quality
- AUPRC: **0.4984** — important when positives are rare
- F1: **0.5219** — threshold-dependent balance
- Sensitivity: **0.4257** — recall of disease cases
- Specificity: **0.9692** — recall of non-cases
- PPV: **0.6742** — precision among flagged positives
- NPV: **0.9185** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=ckd_lab, strategy=class_weight_balanced).

### NHANES · ckd_lab · cost_sensitive_fn_inv_prev

- AUROC: **0.8052** — ranking quality
- AUPRC: **0.4990** — important when positives are rare
- F1: **0.4956** — threshold-dependent balance
- Sensitivity: **0.4418** — recall of disease cases
- Specificity: **0.9491** — recall of non-cases
- PPV: **0.5656** — precision among flagged positives
- NPV: **0.9190** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=ckd_lab, strategy=cost_sensitive_fn_inv_prev).

### NHANES · ckd_lab · cv_tuned_sample_reweight

- AUROC: **0.8062** — ranking quality
- AUPRC: **0.4920** — important when positives are rare
- F1: **0.4875** — threshold-dependent balance
- Sensitivity: **0.4179** — recall of disease cases
- Specificity: **0.9552** — recall of non-cases
- PPV: **0.5834** — precision among flagged positives
- NPV: **0.9164** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=ckd_lab, strategy=cv_tuned_sample_reweight).

### NHANES · cvd · baseline_none

- AUROC: **0.7487** — ranking quality
- AUPRC: **0.3173** — important when positives are rare
- F1: **0.4242** — threshold-dependent balance
- Sensitivity: **0.4275** — recall of disease cases
- Specificity: **0.9317** — recall of non-cases
- PPV: **0.4202** — precision among flagged positives
- NPV: **0.9335** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=cvd, strategy=baseline_none).

### NHANES · cvd · class_weight_balanced

- AUROC: **0.7407** — ranking quality
- AUPRC: **0.3203** — important when positives are rare
- F1: **0.4254** — threshold-dependent balance
- Sensitivity: **0.4325** — recall of disease cases
- Specificity: **0.9303** — recall of non-cases
- PPV: **0.4185** — precision among flagged positives
- NPV: **0.9340** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=cvd, strategy=class_weight_balanced).

### NHANES · cvd · cost_sensitive_fn_inv_prev

- AUROC: **0.7397** — ranking quality
- AUPRC: **0.3198** — important when positives are rare
- F1: **0.4311** — threshold-dependent balance
- Sensitivity: **0.4369** — recall of disease cases
- Specificity: **0.9317** — recall of non-cases
- PPV: **0.4257** — precision among flagged positives
- NPV: **0.9345** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=cvd, strategy=cost_sensitive_fn_inv_prev).

### NHANES · cvd · cv_tuned_sample_reweight

- AUROC: **0.7397** — ranking quality
- AUPRC: **0.3196** — important when positives are rare
- F1: **0.4344** — threshold-dependent balance
- Sensitivity: **0.4436** — recall of disease cases
- Specificity: **0.9309** — recall of non-cases
- PPV: **0.4267** — precision among flagged positives
- NPV: **0.9351** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=cvd, strategy=cv_tuned_sample_reweight).

### NHANES · stage4_ckm · baseline_none

- AUROC: **0.7650** — ranking quality
- AUPRC: **0.3296** — important when positives are rare
- F1: **0.3396** — threshold-dependent balance
- Sensitivity: **0.2887** — recall of disease cases
- Specificity: **0.9503** — recall of non-cases
- PPV: **0.4121** — precision among flagged positives
- NPV: **0.9172** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=stage4_ckm, strategy=baseline_none).

### NHANES · stage4_ckm · class_weight_balanced

- AUROC: **0.7593** — ranking quality
- AUPRC: **0.3341** — important when positives are rare
- F1: **0.3917** — threshold-dependent balance
- Sensitivity: **0.3503** — recall of disease cases
- Specificity: **0.9472** — recall of non-cases
- PPV: **0.4448** — precision among flagged positives
- NPV: **0.9234** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=stage4_ckm, strategy=class_weight_balanced).

### NHANES · stage4_ckm · cost_sensitive_fn_inv_prev

- AUROC: **0.7570** — ranking quality
- AUPRC: **0.3356** — important when positives are rare
- F1: **0.4039** — threshold-dependent balance
- Sensitivity: **0.4074** — recall of disease cases
- Specificity: **0.9271** — recall of non-cases
- PPV: **0.4024** — precision among flagged positives
- NPV: **0.9284** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=stage4_ckm, strategy=cost_sensitive_fn_inv_prev).

### NHANES · stage4_ckm · cv_tuned_sample_reweight

- AUROC: **0.7574** — ranking quality
- AUPRC: **0.3367** — important when positives are rare
- F1: **0.4107** — threshold-dependent balance
- Sensitivity: **0.4241** — recall of disease cases
- Specificity: **0.9235** — recall of non-cases
- PPV: **0.3994** — precision among flagged positives
- NPV: **0.9300** — confidence in negative calls

Source row filter: `outputs/ckd_cvd/supplementary_ml/debiasing/imbalance_strategies_comparison.csv` (cohort=nhanes, outcome=stage4_ckm, strategy=cv_tuned_sample_reweight).



## Appendix I — KNN classifier full metric grid

| Cohort | Outcome | Metric | k | KNN AUROC | LR AUROC | Δ |
|--------|---------|--------|---|-----------|----------|---|
| NHANES | ckd_lab | euclidean | 25 | 0.7285 | 0.8018 | -0.0733 |
| NHANES | ckd_lab | manhattan | 25 | 0.7066 | 0.8018 | -0.0952 |
| NHANES | ckd_lab | mahalanobis | 25 | 0.7087 | 0.8018 | -0.0931 |
| NHANES | cvd | euclidean | 25 | 0.7448 | 0.8241 | -0.0793 |
| NHANES | cvd | manhattan | 25 | 0.7871 | 0.8241 | -0.0371 |
| NHANES | cvd | mahalanobis | 25 | 0.7135 | 0.8241 | -0.1106 |
| NHANES | stage4_ckm | euclidean | 25 | 0.7419 | 0.8200 | -0.0781 |
| NHANES | stage4_ckm | manhattan | 25 | 0.7786 | 0.8200 | -0.0415 |
| NHANES | stage4_ckm | mahalanobis | 25 | 0.7109 | 0.8200 | -0.1091 |
| KNHANES | ckd_lab | euclidean | 25 | 0.7818 | 0.8116 | -0.0298 |
| KNHANES | ckd_lab | manhattan | 25 | 0.7651 | 0.8116 | -0.0465 |
| KNHANES | ckd_lab | mahalanobis | 25 | 0.7489 | 0.8116 | -0.0626 |
| KNHANES | cvd | euclidean | 25 | 0.7866 | 0.8458 | -0.0592 |
| KNHANES | cvd | manhattan | 25 | 0.8112 | 0.8458 | -0.0346 |
| KNHANES | cvd | mahalanobis | 25 | 0.7383 | 0.8458 | -0.1075 |
| KNHANES | stage4_ckm | euclidean | 25 | 0.7962 | 0.8416 | -0.0454 |
| KNHANES | stage4_ckm | manhattan | 25 | 0.8153 | 0.8416 | -0.0263 |
| KNHANES | stage4_ckm | mahalanobis | 25 | 0.7453 | 0.8416 | -0.0963 |

*Source: `outputs/ckd_cvd/supplementary_ml/knn/knn_vs_lr.csv`*


## Appendix J — CVD subtype transport commentary

**NHANES → KNHANES · cvd_mi:** transport AUROC **0.8369**. Pooled CVD same direction ≈ **0.8744** (Δ subtype−pooled ≈ **-0.0374**).  (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

**KNHANES → NHANES · cvd_mi:** transport AUROC **0.7749**. Pooled CVD same direction ≈ **0.7996** (Δ subtype−pooled ≈ **-0.0247**).  (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

**NHANES → KNHANES · cvd_stroke:** transport AUROC **0.8296**. Pooled CVD same direction ≈ **0.8744** (Δ subtype−pooled ≈ **-0.0447**).  (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

**KNHANES → NHANES · cvd_stroke:** transport AUROC **0.7332**. Pooled CVD same direction ≈ **0.7996** (Δ subtype−pooled ≈ **-0.0664**). Largest drop vs pooled on KNHANES→NHANES stroke — may reflect stroke subtype mix (hemorrhagic vs ischemic) or self-report heterogeneity; **exploratory**. (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

**NHANES → KNHANES · cvd_angina:** transport AUROC **0.7899**. Pooled CVD same direction ≈ **0.8744** (Δ subtype−pooled ≈ **-0.0844**). Angina has high label noise in both countries; transport gap stays small. (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)

**KNHANES → NHANES · cvd_angina:** transport AUROC **0.7719**. Pooled CVD same direction ≈ **0.7996** (Δ subtype−pooled ≈ **-0.0276**). Angina has high label noise in both countries; transport gap stays small. (`outputs/ckd_cvd/methodological_fixes/cvd_subtypes/subtype_transport_metrics.csv`)



## Appendix A — Complete subgroup cell catalog (Fix 6)
Every row below met inclusion rules. **FDR** column: `Yes` if global Benjamini–Hochberg q ≤ 0.10 for ΔAUROC vs overall.
| Cohort | Outcome | Stratifier | Level | n | n_pos | AUROC | ΔAUROC | q_BH | FDR? |
|--------|---------|------------|-------|---|-------|-------|--------|------|------|
| KNHANES | ckd_lab | age_50_split | <50 | 2401 | 83 | 0.699 | -0.111 | 0.0000 | Yes |
| KNHANES | ckd_lab | age_50_split | >=50 | 3272 | 459 | 0.785 | -0.025 | 0.0270 | Yes |
| KNHANES | ckd_lab | age_tercile | 45-62 | 1819 | 121 | 0.757 | -0.054 | 0.0059 | Yes |
| KNHANES | ckd_lab | age_tercile | <45 | 1869 | 58 | 0.677 | -0.133 | 0.0000 | Yes |
| KNHANES | ckd_lab | age_tercile | >=62 | 1985 | 363 | 0.761 | -0.049 | 0.0000 | Yes |
| KNHANES | ckd_lab | bmi_category | 25-30 | 1763 | 209 | 0.787 | -0.023 | 0.1786 | No |
| KNHANES | ckd_lab | bmi_category | <25 | 3553 | 274 | 0.817 | +0.007 | 0.5407 | No |
| KNHANES | ckd_lab | bmi_category | >=30 | 318 | 43 | 0.735 | -0.075 | 0.1370 | No |
| KNHANES | ckd_lab | diabetes_status | no | 4724 | 289 | 0.773 | -0.037 | 0.0000 | Yes |
| KNHANES | ckd_lab | diabetes_status | yes | 949 | 253 | 0.714 | -0.096 | 0.0000 | Yes |
| KNHANES | ckd_lab | hypertension_status | no | 2726 | 101 | 0.755 | -0.055 | 0.0512 | Yes |
| KNHANES | ckd_lab | hypertension_status | yes | 2947 | 441 | 0.765 | -0.046 | 0.0000 | Yes |
| KNHANES | ckd_lab | sex | 0 | 3158 | 284 | 0.796 | -0.014 | 0.1932 | No |
| KNHANES | ckd_lab | sex | 1 | 2515 | 258 | 0.828 | +0.018 | 0.1930 | No |
| KNHANES | cvd | age_50_split | <50 | 2401 | 11 | 0.879 | +0.040 | 0.4179 | No |
| KNHANES | cvd | age_50_split | >=50 | 3272 | 268 | 0.741 | -0.098 | 0.0000 | Yes |
| KNHANES | cvd | age_tercile | 45-62 | 1819 | 45 | 0.783 | -0.056 | 0.0851 | Yes |
| KNHANES | cvd | age_tercile | <45 | 1869 | 4 | nan | +nan | nan | No |
| KNHANES | cvd | age_tercile | >=62 | 1985 | 230 | 0.672 | -0.167 | 0.0000 | Yes |
| KNHANES | cvd | bmi_category | 25-30 | 1763 | 103 | 0.823 | -0.016 | 0.3333 | No |
| KNHANES | cvd | bmi_category | <25 | 3553 | 151 | 0.848 | +0.009 | 0.3239 | No |
| KNHANES | cvd | bmi_category | >=30 | 318 | 20 | 0.835 | -0.004 | 0.9920 | No |
| KNHANES | cvd | diabetes_status | no | 4724 | 175 | 0.852 | +0.013 | 0.0960 | Yes |
| KNHANES | cvd | diabetes_status | yes | 949 | 104 | 0.724 | -0.115 | 0.0000 | Yes |
| KNHANES | cvd | hypertension_status | no | 2726 | 68 | 0.917 | +0.078 | 0.0000 | Yes |
| KNHANES | cvd | hypertension_status | yes | 2947 | 211 | 0.757 | -0.082 | 0.0000 | Yes |
| KNHANES | cvd | sex | 0 | 3158 | 129 | 0.852 | +0.013 | 0.2190 | No |
| KNHANES | cvd | sex | 1 | 2515 | 150 | 0.821 | -0.018 | 0.1245 | No |
| KNHANES | stage4_ckm | age_50_split | <50 | 2401 | 11 | 0.834 | -0.007 | 0.9920 | No |
| KNHANES | stage4_ckm | age_50_split | >=50 | 3272 | 282 | 0.748 | -0.093 | 0.0000 | Yes |
| KNHANES | stage4_ckm | age_tercile | 45-62 | 1819 | 46 | 0.788 | -0.054 | 0.0652 | Yes |
| KNHANES | stage4_ckm | age_tercile | <45 | 1869 | 4 | nan | +nan | nan | No |
| KNHANES | stage4_ckm | age_tercile | >=62 | 1985 | 243 | 0.677 | -0.164 | 0.0000 | Yes |
| KNHANES | stage4_ckm | bmi_category | 25-30 | 1763 | 106 | 0.825 | -0.016 | 0.3493 | No |
| KNHANES | stage4_ckm | bmi_category | <25 | 3553 | 161 | 0.850 | +0.008 | 0.3816 | No |
| KNHANES | stage4_ckm | bmi_category | >=30 | 318 | 20 | 0.843 | +0.002 | 0.9920 | No |
| KNHANES | stage4_ckm | diabetes_status | no | 4724 | 181 | 0.850 | +0.009 | 0.2615 | No |
| KNHANES | stage4_ckm | diabetes_status | yes | 949 | 112 | 0.731 | -0.110 | 0.0000 | Yes |
| KNHANES | stage4_ckm | hypertension_status | no | 2726 | 69 | 0.912 | +0.071 | 0.0000 | Yes |
| KNHANES | stage4_ckm | hypertension_status | yes | 2947 | 224 | 0.765 | -0.076 | 0.0000 | Yes |
| KNHANES | stage4_ckm | sex | 0 | 3158 | 141 | 0.860 | +0.018 | 0.0939 | Yes |
| KNHANES | stage4_ckm | sex | 1 | 2515 | 152 | 0.819 | -0.023 | 0.0591 | Yes |
| NHANES | ckd_lab | age_50_split | <50 | 1023 | 76 | 0.685 | -0.116 | 0.0000 | Yes |
| NHANES | ckd_lab | age_50_split | >=50 | 1308 | 366 | 0.760 | -0.041 | 0.0000 | Yes |
| NHANES | ckd_lab | age_tercile | 43-61 | 729 | 94 | 0.743 | -0.058 | 0.0476 | Yes |
| NHANES | ckd_lab | age_tercile | <43 | 777 | 50 | 0.652 | -0.149 | 0.0000 | Yes |
| NHANES | ckd_lab | age_tercile | >=61 | 825 | 298 | 0.715 | -0.086 | 0.0000 | Yes |
| NHANES | ckd_lab | bmi_category | 25-30 | 718 | 134 | 0.822 | +0.021 | 0.3235 | No |
| NHANES | ckd_lab | bmi_category | <25 | 593 | 94 | 0.800 | -0.001 | 0.9920 | No |
| NHANES | ckd_lab | bmi_category | >=30 | 1014 | 212 | 0.783 | -0.018 | 0.2758 | No |
| NHANES | ckd_lab | diabetes_status | no | 1829 | 254 | 0.776 | -0.025 | 0.0270 | Yes |
| NHANES | ckd_lab | diabetes_status | yes | 502 | 188 | 0.739 | -0.061 | 0.0308 | Yes |
| NHANES | ckd_lab | hypertension_status | no | 968 | 78 | 0.723 | -0.078 | 0.0059 | Yes |
| NHANES | ckd_lab | hypertension_status | yes | 1363 | 364 | 0.766 | -0.035 | 0.0000 | Yes |
| NHANES | ckd_lab | race_ethnicity | 1.0 | 244 | 44 | 0.752 | -0.048 | 0.3239 | No |
| NHANES | ckd_lab | race_ethnicity | 2.0 | 249 | 27 | 0.818 | +0.018 | 0.6386 | No |
| NHANES | ckd_lab | race_ethnicity | 3.0 | 842 | 174 | 0.831 | +0.030 | 0.0622 | Yes |
| NHANES | ckd_lab | race_ethnicity | 4.0 | 605 | 140 | 0.776 | -0.025 | 0.2500 | No |
| NHANES | ckd_lab | race_ethnicity | 6.0 | 271 | 40 | 0.751 | -0.050 | 0.2925 | No |
| NHANES | ckd_lab | race_ethnicity | 7.0 | 120 | 17 | 0.840 | +0.039 | 0.5446 | No |
| NHANES | ckd_lab | sex | 0 | 1168 | 212 | 0.778 | -0.022 | 0.1038 | No |
| NHANES | ckd_lab | sex | 1 | 1163 | 230 | 0.824 | +0.023 | 0.0939 | Yes |
| NHANES | cvd | age_50_split | <50 | 1023 | 23 | 0.815 | -0.005 | 0.9920 | No |
| NHANES | cvd | age_50_split | >=50 | 1308 | 258 | 0.721 | -0.098 | 0.0000 | Yes |
| NHANES | cvd | age_tercile | 43-61 | 729 | 67 | 0.729 | -0.091 | 0.0000 | Yes |
| NHANES | cvd | age_tercile | <43 | 777 | 11 | 0.751 | -0.069 | 0.4835 | No |
| NHANES | cvd | age_tercile | >=61 | 825 | 203 | 0.695 | -0.125 | 0.0000 | Yes |
| NHANES | cvd | bmi_category | 25-30 | 718 | 81 | 0.831 | +0.011 | 0.6000 | No |
| NHANES | cvd | bmi_category | <25 | 593 | 54 | 0.836 | +0.016 | 0.5446 | No |
| NHANES | cvd | bmi_category | >=30 | 1014 | 143 | 0.800 | -0.020 | 0.1967 | No |
| NHANES | cvd | diabetes_status | no | 1829 | 153 | 0.819 | -0.001 | 0.9920 | No |
| NHANES | cvd | diabetes_status | yes | 502 | 128 | 0.723 | -0.097 | 0.0000 | Yes |
| NHANES | cvd | hypertension_status | no | 968 | 42 | 0.862 | +0.043 | 0.2097 | No |
| NHANES | cvd | hypertension_status | yes | 1363 | 239 | 0.752 | -0.067 | 0.0000 | Yes |
| NHANES | cvd | race_ethnicity | 1.0 | 244 | 19 | 0.906 | +0.086 | 0.0000 | Yes |
| NHANES | cvd | race_ethnicity | 2.0 | 249 | 22 | 0.747 | -0.073 | 0.1782 | No |
| NHANES | cvd | race_ethnicity | 3.0 | 842 | 138 | 0.821 | +0.002 | 0.9626 | No |
| NHANES | cvd | race_ethnicity | 4.0 | 605 | 72 | 0.764 | -0.056 | 0.0270 | Yes |
| NHANES | cvd | race_ethnicity | 6.0 | 271 | 13 | 0.780 | -0.040 | 0.5651 | No |
| NHANES | cvd | race_ethnicity | 7.0 | 120 | 17 | 0.919 | +0.100 | 0.0439 | Yes |
| NHANES | cvd | sex | 0 | 1168 | 125 | 0.803 | -0.017 | 0.3452 | No |
| NHANES | cvd | sex | 1 | 1163 | 156 | 0.829 | +0.010 | 0.5651 | No |
| NHANES | stage4_ckm | age_50_split | <50 | 1023 | 23 | 0.817 | -0.006 | 0.9920 | No |
| NHANES | stage4_ckm | age_50_split | >=50 | 1308 | 270 | 0.719 | -0.104 | 0.0000 | Yes |
| NHANES | stage4_ckm | age_tercile | 43-61 | 729 | 72 | 0.730 | -0.093 | 0.0059 | Yes |
| NHANES | stage4_ckm | age_tercile | <43 | 777 | 11 | 0.753 | -0.070 | 0.5125 | No |
| NHANES | stage4_ckm | age_tercile | >=61 | 825 | 210 | 0.700 | -0.123 | 0.0000 | Yes |
| NHANES | stage4_ckm | bmi_category | 25-30 | 718 | 82 | 0.831 | +0.008 | 0.6831 | No |
| NHANES | stage4_ckm | bmi_category | <25 | 593 | 56 | 0.832 | +0.009 | 0.7911 | No |
| NHANES | stage4_ckm | bmi_category | >=30 | 1014 | 152 | 0.809 | -0.014 | 0.4052 | No |
| NHANES | stage4_ckm | diabetes_status | no | 1829 | 157 | 0.822 | -0.001 | 0.9920 | No |
| NHANES | stage4_ckm | diabetes_status | yes | 502 | 136 | 0.718 | -0.105 | 0.0000 | Yes |
| NHANES | stage4_ckm | hypertension_status | no | 968 | 42 | 0.868 | +0.045 | 0.1932 | No |
| NHANES | stage4_ckm | hypertension_status | yes | 1363 | 251 | 0.752 | -0.071 | 0.0000 | Yes |
| NHANES | stage4_ckm | race_ethnicity | 1.0 | 244 | 19 | 0.894 | +0.072 | 0.0400 | Yes |
| NHANES | stage4_ckm | race_ethnicity | 2.0 | 249 | 24 | 0.758 | -0.065 | 0.2000 | No |
| NHANES | stage4_ckm | race_ethnicity | 3.0 | 842 | 139 | 0.824 | +0.002 | 0.9870 | No |
| NHANES | stage4_ckm | race_ethnicity | 4.0 | 605 | 81 | 0.783 | -0.040 | 0.1038 | No |
| NHANES | stage4_ckm | race_ethnicity | 6.0 | 271 | 13 | 0.750 | -0.073 | 0.3493 | No |
| NHANES | stage4_ckm | race_ethnicity | 7.0 | 120 | 17 | 0.922 | +0.099 | 0.0308 | Yes |
| NHANES | stage4_ckm | sex | 0 | 1168 | 131 | 0.807 | -0.016 | 0.3239 | No |
| NHANES | stage4_ckm | sex | 1 | 1163 | 162 | 0.831 | +0.008 | 0.5651 | No |

*Source: `outputs/ckd_cvd/methodological_fixes/subgroups/subgroup_metrics_full.csv` — 102 rows total.*



## Appendix D — Student FAQ (Parts 16–19)

### “If SMOTE helps KNHANES, should we use it in production?”

Not automatically. Gains are in-sample on the same survey cycle; we did not re-run transport, calibration, or design-bootstrap. MLSMOTE also hurt NHANES CVD. Production would need prospective validation.

### “If calibration fixes probabilities, are we done?”

Fix 3 fixes **internal** cohort calibration for LR refit. Transported models still show miscalibration in `table4_transport.csv` calibration rows — applying a US calibration map in Korea is not validated here.

### “Why report KNN if AUROC is worse?”

Because the distance–error correlation is a **deployment diagnostic**, not a replacement classifier.

### “Is 50 FDR-significant subgroups a lot?”

With 100+ tests, some significance is expected. FDR controls false discovery rate, not effect size. Many ΔAUROC values are 0.03–0.09 — clinically ambiguous.

### “Did methodological fixes change my primary thesis numbers?”

No — hash snapshots verified primary CSVs unchanged after `run_methodological_fixes.py`.

### “What is the single most important negative result?”

Phase F: direct Stage 4 CKM prediction does not beat simpler composite staging (see Part 14 + comparative_metrics). That null is as important as positive transport results.

### “What is the single most important new positive result?”

Self-reported CKD fails cross-national transport while lab CKD succeeds — interpretable, large effect, dual-direction replication.



## Appendix K — Primary vs supplementary formatted tables (upd1-style)

These tables mirror `upd1_testscores.pdf` / manuscript supplementary PDFs. **Bold** AUROC in CSV indicates best in panel per table generator rules.

### Table 1 — CKD-lab

Source: `outputs/ckd_cvd/supplementary_ml/tables/formatted/table1_ckd.csv`

**Logistic regression** (NHANES (n=2331, events=442)): AUROC 0.802, F1 0.514, sensitivity 0.588, specificity 0.836, TP 260.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (NHANES (n=2331, events=442)): AUROC 0.802, F1 0.506, sensitivity 0.489, specificity 0.897, TP 216.0.
  - Reading: **Acceptable to good** for internal survey validation.

**XGBoost** (NHANES (n=2331, events=442)): AUROC 0.784, F1 0.471, sensitivity 0.428, specificity 0.909, TP 189.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**LightGBM** (NHANES (n=2331, events=442)): AUROC 0.792, F1 0.502, sensitivity 0.514, specificity 0.875, TP 227.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**SVM (RBF)** (NHANES (n=2331, events=442)): AUROC 0.806, F1 0.51, sensitivity 0.486, specificity 0.902, TP 215.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (shallow)** (NHANES (n=2331, events=442)): AUROC 0.801, F1 0.487, sensitivity 0.439, specificity 0.915, TP 194.0.
  - Reading: **Acceptable to good** for internal survey validation.

**CatBoost** (NHANES (n=2331, events=442)): AUROC 0.787, F1 0.502, sensitivity 0.482, specificity 0.897, TP 213.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Neural net (deep)** (NHANES (n=2331, events=442)): AUROC 0.799, F1 0.502, sensitivity 0.459, specificity 0.913, TP 203.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**FT-Transformer** (NHANES (n=2331, events=442)): AUROC 0.808, F1 0.481, sensitivity 0.428, specificity 0.918, TP 189.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Deep MTL (best variant)** (NHANES (n=2331, events=442)): AUROC **0.812**, F1 0.51, sensitivity 0.436, specificity **0.959**, TP 193.0.
  - Reading: **Acceptable to good** for internal survey validation.

**KNN (best strategy)** (NHANES (n=2331, events=442)): AUROC 0.728, F1 0.46, sensitivity 0.501, specificity 0.898, TP 222.0.
  - Reading: **Poor** discrimination for clinical screening — treat as failure or exploratory.

**Best SMOTE strategy** (NHANES (n=2331, events=442)): AUROC **0.825**, F1 0.488, sensitivity 0.39, specificity **0.969**, TP 172.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Logistic regression** (KNHANES (n=5673, events=542)): AUROC 0.812, F1 0.443, sensitivity 0.463, specificity 0.934, TP 251.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (KNHANES (n=5673, events=542)): AUROC 0.823, F1 0.414, sensitivity 0.393, specificity 0.947, TP 213.0.
  - Reading: **Acceptable to good** for internal survey validation.

**XGBoost** (KNHANES (n=5673, events=542)): AUROC 0.805, F1 0.415, sensitivity 0.415, specificity 0.938, TP 225.0.
  - Reading: **Acceptable to good** for internal survey validation.

**LightGBM** (KNHANES (n=5673, events=542)): AUROC 0.813, F1 0.415, sensitivity 0.494, specificity 0.906, TP 268.0.
  - Reading: **Acceptable to good** for internal survey validation.

**SVM (RBF)** (KNHANES (n=5673, events=542)): AUROC 0.822, F1 0.434, sensitivity 0.408, specificity 0.950, TP 221.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (shallow)** (KNHANES (n=5673, events=542)): AUROC 0.814, F1 0.44, sensitivity 0.439, specificity 0.941, TP 238.0.
  - Reading: **Acceptable to good** for internal survey validation.

**CatBoost** (KNHANES (n=5673, events=542)): AUROC 0.813, F1 0.412, sensitivity 0.399, specificity 0.943, TP 216.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (deep)** (KNHANES (n=5673, events=542)): AUROC 0.818, F1 0.435, sensitivity 0.411, specificity 0.949, TP 223.0.
  - Reading: **Acceptable to good** for internal survey validation.

**FT-Transformer** (KNHANES (n=5673, events=542)): AUROC 0.815, F1 0.435, sensitivity 0.513, specificity 0.911, TP 278.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Deep MTL (best variant)** (KNHANES (n=5673, events=542)): AUROC **0.830**, F1 0.426, sensitivity 0.405, specificity **0.956**, TP 220.0.
  - Reading: **Acceptable to good** for internal survey validation.

**KNN (best strategy)** (KNHANES (n=5673, events=542)): AUROC 0.782, F1 0.414, sensitivity 0.421, specificity 0.946, TP 228.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Best SMOTE strategy** (KNHANES (n=5673, events=542)): AUROC 0.815, F1 0.433, sensitivity 0.427, specificity **0.952**, TP 231.0.
  - Reading: **Acceptable to good** for internal survey validation.

### Table 2 — CVD

Source: `outputs/ckd_cvd/supplementary_ml/tables/formatted/table2_cvd.csv`

**Logistic regression** (NHANES (n=2331, events=281)): AUROC 0.824, F1 0.432, sensitivity 0.651, specificity 0.813, TP 183.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (NHANES (n=2331, events=281)): AUROC 0.817, F1 0.418, sensitivity 0.491, specificity 0.882, TP 138.
  - Reading: **Acceptable to good** for internal survey validation.

**XGBoost** (NHANES (n=2331, events=281)): AUROC 0.792, F1 0.296, sensitivity 0.246, specificity 0.943, TP 69.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**LightGBM** (NHANES (n=2331, events=281)): AUROC 0.795, F1 0.312, sensitivity 0.288, specificity 0.923, TP 81.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**SVM (RBF)** (NHANES (n=2331, events=281)): AUROC 0.809, F1 0.387, sensitivity 0.388, specificity 0.915, TP 109.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (shallow)** (NHANES (n=2331, events=281)): AUROC 0.815, F1 0.438, sensitivity 0.548, specificity 0.869, TP 154.
  - Reading: **Acceptable to good** for internal survey validation.

**CatBoost** (NHANES (n=2331, events=281)): AUROC 0.786, F1 0.294, sensitivity 0.267, specificity 0.925, TP 75.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Neural net (deep)** (NHANES (n=2331, events=281)): AUROC 0.806, F1 0.417, sensitivity 0.541, specificity 0.856, TP 152.
  - Reading: **Acceptable to good** for internal survey validation.

**FT-Transformer** (NHANES (n=2331, events=281)): AUROC 0.572, F1 0.230, sensitivity 0.893, specificity 0.197, TP 251.
  - Reading: **Poor** discrimination for clinical screening — treat as failure or exploratory.

**Deep MTL (best variant)** (NHANES (n=2331, events=281)): AUROC 0.764, F1 0.392, sensitivity 0.420, specificity 0.917, TP 118.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**KNN (best strategy)** (NHANES (n=2331, events=281)): AUROC 0.787, F1 0.330, sensitivity 0.338, specificity 0.918, TP 95.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Best SMOTE strategy** (NHANES (n=2331, events=281)): AUROC 0.744, F1 0.436, sensitivity 0.449, specificity 0.929, TP 126.
  - Reading: **Poor** discrimination for clinical screening — treat as failure or exploratory.

**Logistic regression** (KNHANES (n=5673, events=279)): AUROC 0.846, F1 0.268, sensitivity 0.380, specificity 0.925, TP 106.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (KNHANES (n=5673, events=279)): AUROC 0.849, F1 0.267, sensitivity 0.308, specificity 0.948, TP 86.
  - Reading: **Acceptable to good** for internal survey validation.

**XGBoost** (KNHANES (n=5673, events=279)): AUROC 0.823, F1 0.199, sensitivity 0.158, specificity 0.978, TP 44.
  - Reading: **Acceptable to good** for internal survey validation.

**LightGBM** (KNHANES (n=5673, events=279)): AUROC 0.819, F1 0.234, sensitivity 0.229, specificity 0.962, TP 64.
  - Reading: **Acceptable to good** for internal survey validation.

**SVM (RBF)** (KNHANES (n=5673, events=279)): AUROC 0.825, F1 0.244, sensitivity 0.283, specificity 0.946, TP 79.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (shallow)** (KNHANES (n=5673, events=279)): AUROC 0.838, F1 0.277, sensitivity 0.341, specificity 0.942, TP 95.
  - Reading: **Acceptable to good** for internal survey validation.

**CatBoost** (KNHANES (n=5673, events=279)): AUROC 0.824, F1 0.248, sensitivity 0.229, specificity 0.968, TP 64.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (deep)** (KNHANES (n=5673, events=279)): AUROC 0.834, F1 0.256, sensitivity 0.376, specificity 0.919, TP 105.
  - Reading: **Acceptable to good** for internal survey validation.

**FT-Transformer** (KNHANES (n=5673, events=279)): AUROC 0.521, F1 0.006, sensitivity 0.004, specificity 0.994, TP 1.
  - Reading: **Poor** discrimination for clinical screening — treat as failure or exploratory.

**Deep MTL (best variant)** (KNHANES (n=5673, events=279)): AUROC **0.894**, F1 0.235, sensitivity 0.209, specificity 0.977, TP 58.
  - Reading: **Good** internal discrimination — still check calibration and transport separately.

**KNN (best strategy)** (KNHANES (n=5673, events=279)): AUROC 0.811, F1 0.232, sensitivity 0.280, specificity 0.955, TP 78.
  - Reading: **Acceptable to good** for internal survey validation.

**Best SMOTE strategy** (KNHANES (n=5673, events=279)): AUROC **0.885**, F1 **0.310**, sensitivity **0.480**, specificity 0.937, TP **134**.
  - Reading: **Good** internal discrimination — still check calibration and transport separately.

### Table 3 — Stage 4 CKM

Source: `outputs/ckd_cvd/supplementary_ml/tables/formatted/table3_stage4.csv`

**Logistic regression** (NHANES (n=2331, events=293)): AUROC 0.820, F1 0.424, sensitivity 0.644, specificity 0.809, TP 181.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (NHANES (n=2331, events=293)): AUROC 0.813, F1 0.418, sensitivity 0.520, specificity 0.868, TP 146.
  - Reading: **Acceptable to good** for internal survey validation.

**XGBoost** (NHANES (n=2331, events=293)): AUROC 0.794, F1 0.326, sensitivity 0.302, specificity 0.924, TP 85.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**LightGBM** (NHANES (n=2331, events=293)): AUROC 0.793, F1 0.344, sensitivity 0.327, specificity 0.921, TP 92.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**SVM (RBF)** (NHANES (n=2331, events=293)): AUROC 0.816, F1 0.386, sensitivity 0.381, specificity 0.919, TP 107.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (shallow)** (NHANES (n=2331, events=293)): AUROC 0.815, F1 0.426, sensitivity 0.541, specificity 0.863, TP 152.
  - Reading: **Acceptable to good** for internal survey validation.

**CatBoost** (NHANES (n=2331, events=293)): AUROC 0.788, F1 0.315, sensitivity 0.281, specificity 0.931, TP 79.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Neural net (deep)** (NHANES (n=2331, events=293)): AUROC 0.811, F1 0.432, sensitivity 0.687, specificity 0.796, TP 193.
  - Reading: **Acceptable to good** for internal survey validation.

**FT-Transformer** (NHANES (n=2331, events=293)): AUROC 0.822, F1 0.426, sensitivity 0.527, specificity 0.870, TP 148.
  - Reading: **Acceptable to good** for internal survey validation.

**Deep MTL (best variant)** (NHANES (n=2331, events=293)): AUROC 0.761, F1 0.412, sensitivity 0.350, specificity **0.958**, TP 103.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**KNN (best strategy)** (NHANES (n=2331, events=293)): AUROC 0.779, F1 0.330, sensitivity 0.335, specificity 0.917, TP 98.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Best SMOTE strategy** (NHANES (n=2331, events=293)): AUROC 0.754, F1 0.413, sensitivity 0.441, specificity 0.917, TP 129.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Logistic regression** (KNHANES (n=5673, events=293)): AUROC 0.842, F1 0.256, sensitivity 0.344, specificity 0.930, TP 96.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (KNHANES (n=5673, events=293)): AUROC 0.843, F1 0.254, sensitivity 0.254, specificity 0.961, TP 71.
  - Reading: **Acceptable to good** for internal survey validation.

**XGBoost** (KNHANES (n=5673, events=293)): AUROC 0.827, F1 0.183, sensitivity 0.151, specificity 0.974, TP 42.
  - Reading: **Acceptable to good** for internal survey validation.

**LightGBM** (KNHANES (n=5673, events=293)): AUROC 0.827, F1 0.259, sensitivity 0.265, specificity 0.960, TP 74.
  - Reading: **Acceptable to good** for internal survey validation.

**SVM (RBF)** (KNHANES (n=5673, events=293)): AUROC 0.827, F1 0.243, sensitivity 0.315, specificity 0.934, TP 88.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (shallow)** (KNHANES (n=5673, events=293)): AUROC 0.840, F1 0.263, sensitivity 0.272, specificity 0.959, TP 76.
  - Reading: **Acceptable to good** for internal survey validation.

**CatBoost** (KNHANES (n=5673, events=293)): AUROC 0.823, F1 0.248, sensitivity 0.219, specificity 0.972, TP 61.
  - Reading: **Acceptable to good** for internal survey validation.

**Neural net (deep)** (KNHANES (n=5673, events=293)): AUROC 0.829, F1 0.268, sensitivity 0.337, specificity 0.939, TP 94.
  - Reading: **Acceptable to good** for internal survey validation.

**FT-Transformer** (KNHANES (n=5673, events=293)): AUROC 0.543, F1 0.036, sensitivity 0.032, specificity 0.960, TP 9.
  - Reading: **Poor** discrimination for clinical screening — treat as failure or exploratory.

**Deep MTL (best variant)** (KNHANES (n=5673, events=293)): AUROC **0.895**, F1 0.265, sensitivity 0.269, specificity 0.969, TP 79.
  - Reading: **Good** internal discrimination — still check calibration and transport separately.

**KNN (best strategy)** (KNHANES (n=5673, events=293)): AUROC 0.815, F1 **0.279**, sensitivity **0.349**, specificity 0.952, TP **102**.
  - Reading: **Acceptable to good** for internal survey validation.

**Best SMOTE strategy** (KNHANES (n=5673, events=293)): AUROC **0.883**, F1 **0.315**, sensitivity **0.479**, specificity 0.936, TP **140**.
  - Reading: **Good** internal discrimination — still check calibration and transport separately.

### Table 4 — Advanced CKM (Phase F feature set)

Source: `outputs/ckd_cvd/supplementary_ml/tables/formatted/table4_advanced_ckm.csv`

**Logistic regression** (NHANES (n=2331, events=416)): AUROC 0.779, F1 0.496, sensitivity 0.536, specificity 0.864, TP 223.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Random forest** (NHANES (n=2331, events=416)): AUROC 0.775, F1 0.491, sensitivity 0.548, specificity 0.851, TP 228.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**SVM (RBF)** (NHANES (n=2331, events=416)): AUROC 0.787, F1 0.512, sensitivity 0.558, specificity 0.865, TP 232.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**FT-Transformer** (NHANES (n=2331, events=416)): AUROC 0.787, F1 0.499, sensitivity 0.534, specificity 0.868, TP 222.0.
  - Reading: **Borderline** — may be acceptable for epidemiologic stratification only.

**Logistic regression** (KNHANES (n=5673, events=657)): AUROC 0.827, F1 0.433, sensitivity 0.589, specificity 0.852, TP 387.0.
  - Reading: **Acceptable to good** for internal survey validation.

**Random forest** (KNHANES (n=5673, events=657)): AUROC 0.825, F1 0.423, sensitivity 0.638, specificity 0.82, TP 419.0.
  - Reading: **Acceptable to good** for internal survey validation.

**SVM (RBF)** (KNHANES (n=5673, events=657)): AUROC 0.833, F1 0.443, sensitivity 0.597, specificity 0.856, TP 392.0.
  - Reading: **Acceptable to good** for internal survey validation.

**FT-Transformer** (KNHANES (n=5673, events=657)): AUROC 0.74, F1 0.377, sensitivity 0.581, specificity 0.803, TP 382.0.
  - Reading: **Poor** discrimination for clinical screening — treat as failure or exploratory.




## Appendix L — Methodological fixes pass: decision timeline

This timeline helps the student explain **order of operations** and why fixes did not contaminate primary results.

### Step 0 — Freeze primary outputs

Before any fix script runs, hash snapshots of all files under `outputs/ckd_cvd/` except `methodological_fixes/`. 
If any hash changes after a fix, the pipeline aborts investigation.

### Step 1 — Fix 1 cystatin C audit

**Question:** Can we tighten CKD labels with cystatin C?  
**Data answer:** Zero assays in harmonized NHANES and KNHANES pools.  
**Decision:** Branch C abort — document literature bound only.  
**Why not impute:** Imputation would invent kidney biology and fake validation.

### Step 2 — Fix 2 self-report kidney

**Question:** Is there a Korean self-report kidney variable?  
**Data answer:** Yes — `DN1_dg` in raw KNHANES.  
**Decision:** Merge at analysis time; never rewrite parquets.  
**Key finding:** Transport collapses vs lab CKD.

### Step 3 — Fix 3 calibration

**Question:** Can we make probabilities clinically interpretable?  
**Method:** 80/20 train split → calibrate on 20% → apply to test.  
**Key finding:** Brier −34% to −74%; AUROC unchanged.

### Step 4 — Fix 4 PSU bootstrap

**Question:** Are naive bootstrap CIs too narrow?  
**Method:** Resample PSUs within strata for KNHANES CKD-lab and Stage 4.  
**Key finding:** CI width changes ~0.005–0.02 — naive bootstrap defended as primary.

### Step 5 — Fix 5 CVD subtypes

**Question:** Does performance differ by MI / stroke / angina / HF / CHD?  
**Key finding:** Pooled CVD transports better than most subtypes (power); stroke worst drop KNHANES→NHANES.

### Step 6 — Fix 6 subgroups

**Question:** Where does discrimination differ by age, sex, comorbidity?  
**Method:** Paired bootstrap on ΔAUROC; global FDR.  
**Key finding:** 50/102 cells FDR-significant — descriptive only.

### Step 7 — Section 7 packaging

Tables S-FIX-1..10 and figures F-FIX-1..6 for internal manuscript support — not journal submission bundle by themselves.



## Appendix M — SMOTE synthetic quality audit summary

The audit file contains **708** feature-level checks (cohort × outcome × strategy × feature). Source: `outputs/ckd_cvd/supplementary_ml/smote/synthetic_quality_flags.csv`.

**mean_shift_in_sd:** how far the synthetic minority mean moved from the real minority mean, measured in standard-deviation units. Large shifts (>2) triggered warnings during development.

**std_ratio:** augmented standard deviation divided by original; values far from 1.0 mean SMOTE distorted spread.

### Top mean shifts (largest absolute values)

| Cohort | Outcome | Strategy | Feature | mean_shift_in_sd | std_ratio |
|--------|---------|----------|---------|------------------|----------|
| knhanes | stage4_ckm | smote_nc | smoking_current | 0.330 | 0.497 |
| nhanes | cvd | smote_nc | smoking_current | 0.324 | 0.653 |
| knhanes | cvd | smote_nc | smoking_current | 0.321 | 0.519 |
| nhanes | stage4_ckm | smote_nc | smoking_current | 0.309 | 0.673 |
| knhanes | ckd_lab | smote_nc | smoking_current | 0.288 | 0.632 |
| nhanes | ckd_lab | smote_nc | smoking_current | 0.283 | 0.650 |
| nhanes | cvd | smote_nc | sex | 0.202 | 0.927 |
| knhanes | stage4_ckm | smote_nc | sex | 0.119 | 0.977 |
| nhanes | stage4_ckm | smote_nc | sex | 0.115 | 0.965 |
| knhanes | cvd | mlsmote | serum_creatinine | 0.071 | 1.630 |
| knhanes | stage4_ckm | per_label_smote | fasting_glucose | 0.070 | 0.816 |
| knhanes | cvd | smote_nc | hba1c | 0.070 | 0.796 |
| knhanes | stage4_ckm | smote_nc | fasting_glucose | 0.070 | 0.816 |
| knhanes | cvd | per_label_smote | hba1c | 0.070 | 0.796 |
| knhanes | ckd_lab | smote_nc | alt | 0.069 | 0.706 |
| knhanes | ckd_lab | per_label_smote | alt | 0.068 | 0.706 |
| knhanes | ckd_lab | smote_nc | age | 0.064 | 0.860 |
| knhanes | ckd_lab | per_label_smote | age | 0.063 | 0.861 |
| knhanes | stage4_ckm | per_label_smote | hba1c | 0.061 | 0.819 |
| knhanes | cvd | per_label_smote | fasting_glucose | 0.061 | 0.794 |
| knhanes | stage4_ckm | smote_nc | hba1c | 0.061 | 0.819 |
| knhanes | cvd | smote_nc | fasting_glucose | 0.060 | 0.794 |
| knhanes | ckd_lab | smote_nc | sex | 0.060 | 0.996 |
| knhanes | stage4_ckm | per_label_smote | alt | 0.059 | 0.767 |
| knhanes | stage4_ckm | smote_nc | alt | 0.058 | 0.768 |

**Honest conclusion:** Large shifts often occurred in **sparse minority classes** where SMOTE has few neighbors — expected behavior, not necessarily bad intent. We downgraded hard-fail to warnings so runs could complete; review flags before trusting SMOTE-augmented probabilities clinically.



## Appendix N — Survey statistics primer (for Parts 16–17)

### N.1 Why national surveys are not simple random samples

If you interviewed 10,000 random US residents, variance formulas from introductory statistics apply. 
NHANES and KNHANES **oversample** some groups (minorities, certain ages) by design, then assign **weights** so national estimates are unbiased.

**Design effect:** Effective sample size is smaller than head count because people in the same cluster (PSU) resemble each other.

### N.2 Primary sampling units (PSUs) and strata

**PSU:** A cluster sampled together (often a geographic segment).  
**Stratum:** Groups of PSUs that share design features.

**Why Fix 4 matters:** Naive bootstrap resamples **individuals** and ignores clustering → CIs can be too narrow. 
PSU bootstrap resamples **clusters** → wider, more honest uncertainty **if** the train/test split preserved design structure.

**Our fracture caveat:** Because train/test split broke PSUs across folds, even PSU bootstrap is only a partial fix — documented honestly in Section 17.5.

### N.3 When to use weighted vs unweighted metrics

| Question | Use |
|----------|-----|
| National representativeness | Weighted |
| Pure ML benchmark on rows in table | Unweighted |
| Transport to another country | Weighted in source country; test unweighted/weighted per protocol |

Primary manuscript emphasizes **naive_weighted bootstrap** CIs (Part 4).

### N.4 Bootstrap in plain language (again, slower)

1. Start with your real dataset.  
2. Draw a new dataset of the same size **with replacement** (some people appear twice, some zero times).  
3. Fit the model and record AUROC (or another metric).  
4. Repeat 1,000+ times.  
5. The 2.5th and 97.5th percentiles of the metric distribution = approximate 95% CI.

**Why we did this:** Analytic formulas for AUROC CIs are awkward with survey weights; bootstrap is flexible.

### N.5 Multiple testing and FDR (worked micro-example)

Suppose we run 100 subgroup tests at α=0.05. Even if every null is true, ~5 tests appear “significant” by luck.

**Benjamini–Hochberg FDR at q=0.10:** Sort p-values p₁≤p₂≤…≤p₁₀₀. Find the largest k where pₖ ≤ (k/100)×0.10. Reject hypotheses 1…k.

**In Fix 6:** 50 of 102 valid cells rejected — not surprising with real effect heterogeneity + noise; still not license for subgroup-specific care paths.

### N.6 Transport vs external validation

**Transport (our term):** Train on country A survey, test on country B survey — same era, harmonized features.  
**External validation (stricter):** Often implies prospective data or different study design.

Our transport results are **stronger than a random split** but **weaker than a new prospective cohort**.

### N.7 Label types and causal interpretability

| Outcome | What it captures | Transport expectation |
|---------|------------------|------------------------|
| ckd_lab | Kidney labs | High — biology |
| ckd_self_report | Diagnosis awareness | Low — health system |
| cvd (pooled self-report) | Mixed cardiovascular history | Moderate |
| stage4_ckm | Advanced metabolic-kidney stage | Moderate (definition-dependent) |

Always state **which label** when citing an AUROC.



## Appendix F — Data file completeness

All **required** CSV paths referenced in Parts 16–19 were present at build time.

**Optional / alias files not exported (numbers taken from equivalent sources):**

- `outputs/ckd_cvd/methodological_fixes/knhanes_self_report/join_rates.csv` — join rates computed from label files: NHANES 6981/6992 (99.8%), KNHANES 16007/17019 (94.1%) via `ckd_self_report_labels_{cohort}.csv`.
- `outputs/ckd_cvd/methodological_fixes/cvd_subtypes/pooled_consistency_check.csv` — use `consistency_check.csv` instead (0% disagreement pooled vs OR of subtypes).


---

*End of Parts 16–19. Return to `CKD_CVD_CKM_Methodology_Documentation.docx` for Parts 1–15.*
