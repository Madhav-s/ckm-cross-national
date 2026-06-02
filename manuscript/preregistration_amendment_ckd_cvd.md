# Pre-registration Amendment: CKD / CVD Component Modeling

**Status:** Pre-specified extension to the cross-national CKM analysis.  
**Date:** 2026-05-22  
**Split inheritance:** Reuse Phase 4 train/test indices from `outputs/phase4_internal/{nhanes,knhanes}_split_indices.npz` (67/33 stratified on advanced CKM). Do not regenerate splits.

---

## Rationale

The primary CKM analysis targets advanced CKM (Stages 3–4). This amendment pre-specifies separate prediction of **laboratory-suggestive CKD** and **self-reported CVD**, plus a **Stage 4 CKM composite vs. component-wise** comparison.

---

## Primary outcomes

### CKD-lab (primary)

**Definition:** Laboratory-suggestive CKD at a **single timepoint**:

- `egfr_ckd_epi_2021 < 60` mL/min/1.73 m² (2021 CKD-EPI race-free equation), **OR**
- `uacr >= 30` mg/g.

**Manuscript framing:** Single-timepoint ascertainment does **not** meet the KDIGO 3-month persistence criterion. We describe this as **laboratory-suggestive CKD**, not diagnosed CKM.

### CVD (primary)

**Definition:** Self-reported physician diagnosis of any of:

| Component | NHANES | KNHANES |
|-----------|--------|---------|
| MI | `self_reported_mi` | `self_reported_mi` |
| Angina | `self_reported_angina` | `self_reported_angina` |
| Stroke | `self_reported_stroke` | `self_reported_stroke` |
| CHD | `self_reported_chd` | **Not available** |
| Heart failure | `self_reported_hf` | **Not available** |

CVD = logical OR of available components (3 items KNHANES; 5 items NHANES).

---

## Secondary / sensitivity outcomes

| Outcome | Definition | Cross-national note |
|---------|------------|-------------------|
| CKD-self-report | Physician-diagnosed kidney disease | **Not harmonized** in processed parquets; descriptives only unless harmonized in Phase B |
| CKD-severe | `egfr_ckd_epi_2021 < 30` | Dialysis not available KNHANES; NHANES dialysis excluded upstream |
| CVD-medication-augmented | CVD self-report **OR** `on_antihypertensive` **OR** `on_lipid_lowering` | Antiplatelet/anticoagulant not harmonized; proxy documented |
| Stage4_CKM | `cvd OR egfr_ckd_epi_2021 < 30` (clinical CVD or severe CKD) | Phase F primary target |
| Advanced CKM (Stage 3/4) | `ckm_stage in {3,4}` | **F.6 supplementary only** — not primary hypothesis |

---

## Predictor feature sets (Set A + Set B)

**Base pool:** Set A (demographics, vitals, lipids, glycemia, kidney labs, smoking, comorbidity flags) + Set B (23 locked intersection features). See `outputs/ckd_cvd/feature_sets.yaml`.

### CKD model features

Set A + Set B **minus:** creatinine, eGFR, UACR, urine albumin/creatinine, BUN, BUN/creatinine ratio, KDIGO category, CKM stage labels.

### CVD model features

Set A + Set B **minus:** all CVD self-report flags, antihypertensive/lipid/glucose-lowering meds, PREVENT 10-year risk, CKM stage labels.

**Asymmetry (justified):** Kidney function variables (`egfr_ckd_epi_2021`, `uacr`, related labs) are **retained** for CVD prediction because reduced eGFR is an established cardiovascular risk factor; excluding them would not reflect clinical risk models.

### Stage 4 model features (Phase F)

- **Primary comparison:** intersection of CKD and CVD exclusion lists (fair feature footing).
- **Supplementary:** full per-outcome feature sets (CKD-severe model uses CKD features; CVD model uses CVD features).

---

## Models

Same nine Phase 4 models (`MODEL_ORDER`):

| Model | Registry |
|-------|----------|
| logistic_regression | pre_registered |
| random_forest | pre_registered |
| xgboost | pre_registered |
| lightgbm | pre_registered |
| svm_rbf | pre_registered |
| neural_network_shallow (MLP) | pre_registered |
| catboost | exploratory |
| neural_network_deep | exploratory |
| ft_transformer | exploratory |

Hyperparameters: reuse Phase 4 unweighted selections from `outputs/phase4_internal/*_hyperparameter_selections.csv`.

**Exploratory add-ons (do not replace primary):** class-balanced logistic regression, class-balanced random forest, class-balanced MLP (`neural_network_shallow` with balanced BCE).

---

## Thresholds

0.3, 0.5, Youden-optimal (computed on **training-fold predicted probabilities only**, via `sklearn.metrics.roc_curve`).

---

## Evaluation (weighted and unweighted both primary)

For each outcome × cohort × model × threshold:

- Confusion matrix, F1, sensitivity, specificity, PPV, NPV, balanced accuracy
- AUROC, AUPRC, Brier, calibration intercept/slope
- Bootstrap 95% CIs (B = 2000, `bootstrap_seed` from `seeds.yaml`)

**Weight variables:** NHANES `WTMECPRP`; KNHANES `wt_itvex_3yr`.

**Weighted metrics** = population-relevant (primary for inference). **Unweighted metrics** = transparency and comparability with prior CKM Phase 4/6 literature.

**Cross-national transport:** Primary logistic regression; NHANES→KNHANES and KNHANES→NHANES; thresholds 0.5 and Youden-train.

**Decision curve analysis:** Threshold grid 0.05–0.50 step 0.025 (CKD-lab and CVD primary logreg).

---

## Phase F pre-specified hypothesis (Stage 4 only)

> We hypothesize that a model trained directly on the Stage 4 CKM composite outcome will discriminate **similarly to** (not meaningfully better than) a stacked model combining separate CKD-severe and CVD predictions, because Stage 4 is approximately the logical OR of its components.

**Primary comparison metrics:** ΔAUROC, ΔAUPRC, calibration slope difference, decision-curve net benefit difference at threshold probability **0.20**.

**Combination rules:** (1) OR: `P = 1 − (1 − P_CKD_severe)(1 − P_CVD)`; (2) stacked meta-logistic regression on training-set OOF component probabilities.

**Feasibility gate:** Phase F runs only if Stage 4 test N ≥ 150 in **both** cohorts; KNHANES 150–200 flagged exploratory in reporting.

---

## Explicit non-goals

- No unverified external citations in this amendment
- No edits to Phase 4 artifacts, Phase 6 outputs, or `methods_notes.md` until amendment approved
- No regeneration of train/test splits

---

## Pause gate

**Phases A–G complete** (2026-05-23). Outputs: `outputs/ckd_cvd/`; manuscript report: `outputs/ckd_cvd/CKD_CVD_ANALYSIS_REPORT.md`. Review before integrating into `methods_notes.md` or main manuscript.
