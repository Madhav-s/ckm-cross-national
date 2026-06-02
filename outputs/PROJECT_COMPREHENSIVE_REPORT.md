# Comprehensive Project Report: Cross-National CKM Prediction Study

**Purpose of this document:** A plain-language, end-to-end guide to what this repository does, what data it uses, how data are cleaned and harmonized, which models were trained, how they performed, what went into the manuscript, and what was explored but **not** included in the manuscript.

**Audience:** Someone new to the project who wants to understand it step by step.

---

## 1. What is this project, in one sentence?

We take health survey data from the **United States (NHANES)** and **South Korea (KNHANES)**, put them into the same variable names and units, assign each person a **Cardiovascular-Kidney-Metabolic (CKM) syndrome stage** using the 2023 American Heart Association framework, then train **machine-learning models** to predict kidney disease, heart disease, and advanced CKM—and we compare whether models trained in one country still work in the other.

---

## 2. The two datasets (our “raw ingredients”)

| | **NHANES** | **KNHANES** |
|---|------------|-------------|
| **Full name** | National Health and Nutrition Examination Survey | Korea National Health and Nutrition Examination Survey |
| **Cycle used** | 2017–March 2020 (pre-pandemic continuous) | VIII (2019–2021), cycles VIII-1, VIII-2, VIII-3 combined |
| **Country** | United States | South Korea |
| **Role in study** | Primary development cohort; also used for transport “source” | Larger sample; transport “target” and vice versa |
| **Survey weights** | `WTMECPRP` (MEC exam weight, primary); `WTINTPRP` also kept | `wt_itvex_3yr` (3-year integrated exam weight) |
| **Processed file** | `data/processed/nhanes_processed.parquet` | `data/processed/knhanes_processed.parquet` |

**Important:** These are **cross-sectional** surveys (one visit per person in the analytic file), not long-term follow-up studies. We predict “does this person look like they have X **at this visit**?” not “will they develop X in 10 years?” (except where we use the PREVENT score as a **predictor**, not an outcome).

---

## 3. The big picture: three layers of work

Think of the repo as three stacked layers:

```
Layer 1 — DATA ENGINEERING (no ML)
    Download / place raw files → harmonize variables → derive labs (eGFR, LDL, etc.)
    → assign CKM stage → quality checks → Table 1 descriptives

Layer 2 — PRIMARY CKM & CKD/CVD MODELING (manuscript)
    Phase 4: predict advanced CKM (Stage 3–4) with 9 models, 67/33 split
    CKD/CVD extension: predict CKD-lab, CVD, Stage 4 CKM with same 9 models
    Transport, calibration, DCA, Phase F comparisons

Layer 3 — EXPLORATORY SUPPLEMENTARY ML (NOT manuscript-primary)
    SMOTE, KNN, deep multi-task learning, error analysis, debiasing sweeps
    All outputs under outputs/ckd_cvd/supplementary_ml/ only
```

Layer 1 **never** fits models. Layer 2 is **pre-registered / manuscript**. Layer 3 is **post-hoc** and isolated so it cannot overwrite primary results.

---

## 4. Data cleaning and harmonization (Layer 1, baby steps)

### 4.1 What “harmonization” means here

**Harmonization** = making NHANES and KNHANES columns mean the same thing with the same names, units, and coding rules, so we can train one model architecture on both countries fairly.

Scripts live under `scripts/03_harmonization/`, `scripts/01_nhanes_acquisition/`, `scripts/02_knhanes_acquisition/`.

### 4.2 Key rules we follow (non-negotiable)

- **Set A** = variables used to **define CKM stage** (BMI, blood pressure, lipids, glucose, kidney markers, etc.).
- **Set B** = **extra predictors** for modeling only; never used to assign stage (liver enzymes, blood counts, lifestyle, income, etc.).
- **Friedewald LDL is forbidden**; we use **Martin–Hopkins** LDL only.
- **Kidney function** uses **CKD-EPI 2021 (race-free)** as primary; older race-based eGFR is sensitivity-only elsewhere.
- **PREVENT** = Khan et al. 2024 AHA 10-year total CVD risk (base model, no extensions).
- If a variable is **missing from the real codebook**, we **flag** it in `outputs/codebook_comparison/missing_variables.csv`—we do not invent a substitute silently.

### 4.3 Derived variables (calculated from raw labs)

Implemented in `scripts/03_harmonization/derived_variables.py` (unit-tested):

| Variable | What it is |
|----------|------------|
| `ldl_martin_hopkins` | LDL cholesterol from total cholesterol, HDL, triglycerides (180-cell Martin table) |
| `egfr_ckd_epi_2021` | Kidney filtration rate (mL/min/1.73 m²) |
| `prevent_10yr_total_cvd` | 10-year predicted CVD risk (%) |
| `kdigo_category` | KDIGO heat-map CKD category from eGFR + UACR |
| `ckm_stage` | CKM stage 0–4 (Ndumele et al. 2023 AHA framework) |

### 4.4 Who gets dropped before modeling? (NHANES example)

From `outputs/flow_diagrams/nhanes_flow.csv`:

| Step | N remaining |
|------|-------------|
| All participants | 15,560 |
| Age ≥ 20 | 9,232 |
| Not pregnant | 9,145 |
| Not on dialysis (NHANES only) | 9,106 |
| All 5 staging domains complete (BMI/waist, BP, glucose/HbA1c, lipids, creatinine) | **6,992** |

KNHANES follows the same logic where variables exist; **dialysis cannot be excluded in KNHANES** (variable absent)—documented as a limitation.

### 4.5 Lifestyle and social harmonization (examples)

- **Smoking:** binary `smoking_current` + 3-level `smoking_status`
- **Alcohol:** none / moderate / heavy (sex-specific drink limits)
- **Physical activity:** AHA categories + `pa_met_min_week`
- **Education:** 2-level cross-national (`<=HS` vs `college_plus`) because NHANES cycle lacks separate postgraduate code
- **Income:** raw + population-weighted quintiles per country

### 4.6 Asian-specific thresholds

- **NHANES:** Asian BMI/waist rules only when `RIDRETH3 == 6`
- **KNHANES:** all participants treated as Asian (by design)

---

## 5. How many features do we have?

Features are defined in `outputs/ckd_cvd/feature_sets.yaml` and `scripts/10_ckd_cvd/feature_sets.py`.

### 5.1 Set A (21 features) — staging-related core

`age`, `sex`, `is_asian`, `bmi`, `waist`, `sbp_mean`, `dbp_mean`, `total_cholesterol`, `hdl`, `triglycerides`, `ldl_martin_hopkins`, `fasting_glucose`, `hba1c`, `serum_creatinine`, `egfr_ckd_epi_2021`, `urine_albumin`, `urine_creatinine`, `uacr`, `smoking_current`, `has_diabetes`, `has_hypertension`

### 5.2 Set B (23 features) — modeling extras

`bun`, `bun_creatinine_ratio`, lipid ratios (`tg_hdl_ratio`, `tc_hdl_ratio`, `ldl_hdl_ratio`, `non_hdl`), `alt`, `ast`, `hemoglobin`, `hematocrit`, `rbc`, `wbc`, `platelets`, `alcohol_category`, `pa_met_min_week`, `pa_category`, `education_2level`, `indfmpir`, `income_quintile_harmonized`, `uric_acid`, `mcv`, `mch`, `mchc`

**Set A + Set B combined = 44 features** in the master pool.

### 5.3 How many predictors actually go into each model?

We **remove “leaky” variables** so the model cannot cheat by seeing the answer:

| Model target | Predictors used | Count |
|--------------|-----------------|-------|
| **CKD-lab** | Set A + B minus kidney labs used to define CKD (eGFR, UACR, creatinine, BUN, etc.) | **37** |
| **CVD** | Set A + B minus self-reported CVD and related meds/PREVENT | **44** |
| **Stage 4 CKM** (Phase F primary) | **Intersection** of CKD and CVD exclusion lists | **37** |

**Design choice:** For CVD models we **keep** kidney markers (eGFR, UACR) because low kidney function is a real cardiovascular risk factor—not leakage.

---

## 6. Outcomes: what are we trying to predict?

Defined in `scripts/10_ckd_cvd/outcome_definitions.py`.

### 6.1 Primary manuscript outcomes (CKD/CVD extension)

| Outcome | Plain English | Technical rule |
|---------|---------------|----------------|
| **CKD-lab** | Lab evidence of kidney disease at this visit | eGFR &lt; 60 **OR** UACR ≥ 30 (single timepoint—not KDIGO “persistent 3 months”) |
| **CVD** | Told they had major heart disease | OR of self-reported MI, angina, stroke; NHANES also CHD and heart failure |
| **Stage 4 CKM** | Severe CKM for this analysis | **CVD OR eGFR &lt; 30** (severe CKD), not only `ckm_stage == 4` |

### 6.2 Secondary / sensitivity outcomes (mostly not primary manuscript)

| Outcome | Status |
|---------|--------|
| **CKD-self-report** | Not harmonized—cannot model cross-nationally |
| **CKD-severe** | eGFR &lt; 30 only; used in Phase F OR-combination |
| **CVD-medication-augmented** | CVD OR on BP/lipid meds (no antiplatelet harmonized) |
| **advanced_ckm** | `ckm_stage` in {3, 4}—Phase 4 / supplementary only |
| **stage4_ckm_ndumele** | Strict `ckm_stage == 4`—sensitivity |

### 6.3 Cross-national asymmetry you must remember

- **KNHANES CVD** = 3 self-report items (MI, angina, stroke).
- **NHANES CVD** = 5 items (+ CHD, heart failure).
- Prevalence and transport comparisons for CVD are **not** apples-to-apples for “same disease definition.”

### 6.4 Test-set sample sizes (67/33 split, internal validation)

| Cohort | N (test) | CKD-lab events | CVD events | Stage 4 events |
|--------|----------|----------------|------------|----------------|
| NHANES | 2,331 | 442 | 281 | 293 |
| KNHANES | 5,673 | 542 | 279 | 293 |

**Advanced CKM (Stage 3–4)** on same split: NHANES 416 events; KNHANES 657 events (Phase 4 outcome).

---

## 7. Train/test split (how we avoid cheating)

- **Split:** 67% train / 33% test.
- **Stratification:** By **outcome class** (positive vs negative), inherited from Phase 4 advanced CKM split.
- **Same people** always in the same fold for all models and outcomes.
- **Seeds:** `seeds.yaml` (`nhanes_split_seed`, `knhanes_split_seed`, `bootstrap_seed`, `torch_seed`).
- **Imputation:** Median (continuous) / mode (categorical) fit on **training only**, applied to test.
- **Thresholds** (0.3, 0.5, Youden, F1-optimal): Chosen on **training** predicted probabilities, evaluated on **test**.

---

## 8. Models used in the manuscript (the “nine models”)

All use the same features (per outcome rules), same split, same hyperparameters from Phase 4 where applicable.

| # | Display name | Internal key | Registry |
|---|--------------|--------------|----------|
| 1 | Logistic regression | `logistic_regression` | Pre-registered **primary anchor** |
| 2 | Random forest | `random_forest` | Pre-registered |
| 3 | XGBoost | `xgboost` | Pre-registered |
| 4 | LightGBM | `lightgbm` | Pre-registered |
| 5 | SVM (RBF) | `svm_rbf` | Pre-registered |
| 6 | Neural net (shallow) | `neural_network_shallow` | Pre-registered (1 hidden layer, 16 units) |
| 7 | CatBoost | `catboost` | Exploratory (supplementary table) |
| 8 | Neural net (deep) | `neural_network_deep` | Exploratory |
| 9 | FT-Transformer | `ft_transformer` | Exploratory (tabular transformer) |

**Total model fits (CKD/CVD extension):** 3 outcomes × 2 cohorts × 9 models = **54** training runs per weight spec (unweighted + survey-weighted predictions stored).

### 8.1 Models explicitly **not** run (documented in methods)

KNN, Naive Bayes, single decision trees, AdaBoost, ExtraTrees, sklearn GradientBoosting, 1D-CNN/LSTM/GRU, TabNet—rejected as redundant or inappropriate for tabular epidemiology (see `manuscript/methods_notes.md`).

---

## 9. How we judge models (metrics)

### 9.1 Discrimination (how well probabilities rank risk)

- **AUROC** — primary comparison metric (0.5 = random, 1.0 = perfect ranking).
- **AUPRC** — important when events are rare.
- **Brier score** — overall probability accuracy.

### 9.2 Calibration (are predicted probabilities truthful?)

- Calibration **intercept** and **slope** on test set.
- Finding: models often **overpredict** average risk (negative intercepts), especially KNHANES CVD/Stage 4—**recalibration needed** before clinical use.

### 9.3 Classification at operating thresholds

At **F1-optimal** threshold (maximize F1 on training predictions):

- F1, sensitivity, specificity, PPV, NPV, confusion matrix (TP, FP, FN, TN).

Also report **fixed 0.3 and 0.5** and **Youden** (training-derived).

### 9.4 Uncertainty

- **Bootstrap B = 2000**, stratified by outcome.
- Primary CI method: **naive weighted** bootstrap (median point, 2.5–97.5% CI).
- Sensitivity: design-aware PSU-within-stratum bootstrap (`design_aware_bootstrap_cis.csv`).

### 9.5 Clinical utility

- **Decision curve analysis (DCA)** for primary logistic regression on CKD-lab and CVD (internal + transport scenarios).

---

## 10. How the models look — key results (manuscript)

*Numbers from primary logistic regression and Table 2–5; unweighted test set unless noted.*

### 10.1 Discrimination (AUROC) — logistic regression

| Outcome | NHANES | KNHANES |
|---------|--------|---------|
| CKD-lab | **0.802** | **0.812** |
| CVD | **0.824** | **0.846** |
| Stage 4 CKM | **0.820** | **0.842** |
| Advanced CKM (3–4) | 0.815 | 0.912 |

**Pattern:** KNHANES often shows **equal or higher AUROC** than NHANES for the same outcome, but **F1 is much lower** in KNHANES because events are rarer and models run at high specificity / low sensitivity.

### 10.2 F1-optimal operating point (logistic regression examples)

| | NHANES CKD | KNHANES CKD | NHANES CVD | KNHANES CVD |
|---|------------|-------------|------------|-------------|
| F1 | 0.51 | 0.44 | 0.43 | 0.27 |
| Sensitivity | 0.59 | 0.46 | 0.65 | 0.38 |
| Specificity | 0.84 | 0.93 | 0.81 | 0.93 |
| Threshold | 0.60 | 0.74 | 0.62 | 0.78 |

**Teaching point:** High AUROC does not mean high F1. KNHANES needs a **much higher probability cutoff** (0.74 vs 0.60 for CKD) to balance precision and recall.

### 10.3 Best F1 among nine models (often not logistic regression)

Examples at Youden threshold (see `CKD_CVD_ANALYSIS_REPORT.md`):

- NHANES CKD: FT-Transformer F1 ≈ 0.53 vs LR 0.52 at Youden.
- KNHANES CVD: CatBoost F1 ≈ 0.31 vs LR 0.23.
- FT-Transformer on KNHANES CVD can **collapse** (near-zero sensitivity at some thresholds)—unstable on smaller US training set.

**Primary model designation rule:** Logistic regression stays primary unless another **pre-registered** model beats it by ≥0.02 AUROC with non-overlapping 95% CI on NHANES.

### 10.4 Cross-national transport (logistic regression AUROC)

| Scenario | CKD-lab | CVD | Stage 4 |
|----------|---------|-----|---------|
| NHANES internal | 0.802 | 0.824 | 0.820 |
| NHANES → KNHANES | 0.803 | 0.829 | 0.825 |
| KNHANES internal | 0.812 | 0.846 | 0.842 |
| KNHANES → NHANES | 0.788 | 0.797 | 0.795 |

**Teaching point:** Transport **does not collapse**; largest drop is KNHANES→NHANES CKD-lab (~0.02 AUROC). CVD transport can look **better than internal** in one direction because definitions and prevalence differ.

### 10.5 Phase F — three ways to predict Stage 4

On **intersection features** (fair comparison):

| Cohort | Direct Stage 4 | OR-combined (severe CKD ∨ CVD) | Stacked meta-logreg |
|--------|----------------|--------------------------------|---------------------|
| NHANES AUROC | 0.820 | 0.823 | 0.820 |
| KNHANES AUROC | 0.842 | 0.832 | 0.842 |

Differences are **small**; OR-combination slightly helps F1 on NHANES at Youden.

---

## 11. Manuscript pipeline phases (what went into the paper)

| Phase | What it did |
|-------|-------------|
| **Data engineering** | Harmonize NHANES + KNHANES, derive variables, CKM staging, Table 1 |
| **Phase 4** | Advanced CKM (Stage 3–4), 9 models, hyperparameter tuning, 67/33 split |
| **Phase 5** | Transport advanced CKM models across countries |
| **Phase 6** | Manuscript blocks: thresholds, DCA, FP/FN profiles, imbalance docs, Stage 4 definition sensitivity, KNHANES 2019-only sensitivity |
| **CKD/CVD A–G** | Outcomes CKD-lab, CVD, Stage 4; 54 models; transport; Phase F; DCA |
| **Manuscript tables/figures** | `manuscript/tables/table1–5`, `manuscript/figures/figure1–7` |

**Primary outputs folder:** `outputs/ckd_cvd/` (predictions, threshold metrics, transport, comparative).

---

## 12. Supplementary ML track — explored but NOT manuscript-primary

**Location:** `outputs/ckd_cvd/supplementary_ml/`  
**Orchestrator:** `scripts/10_ckd_cvd/run_supplementary_ml.py`  
**Status:** Post-hoc, **not pre-registered**; cannot change primary `outputs/ckd_cvd/` files.

### Section 1 — SMOTE (synthetic minority oversampling)

- Strategies: **per-label SMOTE**, **SMOTENC** (categorical-aware), **MLSMOTE** (multi-label style).
- Trains logistic regression after oversampling; compares to real data with PCA plots and distribution audits.
- **Finding:** Synthetic samples often fail strict variance audits (expected with few minority cases)—logged as warnings, not hard failures unless data leakage.

### Section 2 — CVD error analysis

- Where logistic regression misclassifies CVD: feature decomposition, threshold sweeps, error buckets, overlap rankings (NHANES and KNHANES).

### Section 3 — Debiasing / imbalance

- Compares class weights, balanced random forest, focal-style ideas, SMOTE guardrails.
- Subgroup performance tables (e.g., by demographics when available).
- **SMOTE integrity audit:** Hard-fail only on train/test leakage or wrong `k_neighbors`; distribution-shape flags are advisory.

### Section 4 — KNN baseline

- k-nearest neighbors with **Euclidean, Manhattan, Mahalanobis** distance; k ∈ {3, 5, 11, 25}.
- Domain shift: internal vs cross-cohort neighbor distances (KS tests).
- Generally **underperforms** logistic regression on AUROC (see S-ML-5/6).

### Section 5 — Deep multi-task learning (PyTorch)

- One neural network predicts **all three outcomes at once** (CKD-lab, CVD, Stage 4).
- Variants: weighted BCE, focal loss, SMOTE-augmented training; survey-weighted vs unweighted.
- Uses **CUDA GPU** when available; 14 weight checkpoints per full run (7 per cohort).
- **Mixed result:** Can beat LR on AUROC for some KNHANES outcomes; **underperforms** on NHANES CVD/Stage 4 vs primary LR.

### Section 6 — Supplementary tables S-ML-1–6 and figure F-ML-4

Packaged comparisons for the supplement, including deep vs LR vs KNN (S-ML-6).

### Formatted performance tables (PDF-style)

`outputs/ckd_cvd/supplementary_ml/tables/formatted/` — Tables 1–4 extended with Deep MTL, KNN, and best SMOTE rows; generator: `scripts/10_ckd_cvd/generate_formatted_performance_tables.py`.

---

## 13. Other analyses in the repo NOT in the main manuscript

| Item | Where | Why not primary |
|------|-------|-----------------|
| **Phase 4 advanced CKM only** (Stage 3–4) | `outputs/phase4_internal/`, `classification_metrics.csv` | Superseded by CKD/CVD extension for component outcomes; advanced CKM still reported as supplementary |
| **Class-balanced LR / RF / MLP** | `outputs/ckd_cvd/class_balance_comparison.csv`, F1 improvement summary | Exploratory; small F1 gains over already-balanced LR |
| **Interaction logistic regression** | `outputs/ckd_cvd/interaction_lr_results.csv` | Sensitivity |
| **Lipid ratio feature drop** | `methods_notes.md` | Sensitivity; AUROC change &lt; 0.02 |
| **Multiple imputation (LR only)** | `outputs/phase4_internal/*_logreg_mi_sensitivity.csv` | Sensitivity |
| **Weighted SVM** | Documented | Large AUROC drop vs unweighted; excluded from primary comparisons |
| **Cross-prediction** (train one outcome, test another) | `outputs/ckd_cvd/cross_prediction/` | Mechanistic supplementary |
| **CKD-severe, CVD-med-augmented** outcomes | Descriptive / Phase F components | Not primary targets |
| **Private exploration metrics** | `outputs/private_exploration/` | Ad-hoc experiments (220 metric rows in inventory) |
| **egfr equation sensitivity** | `outputs/phase7/` | Equation comparison |
| **Claim verification audit** | `outputs/ckd_cvd/claim_verification_audit.csv` | QA tool for text vs numbers |

---

## 14. Important limitations (honest science)

Full list: `manuscript/limitations.md`. Headlines:

1. **CKD-lab is single-visit** — not confirmed persistent CKD.
2. **CVD is self-report** — under-ascertainment; different items in US vs Korea.
3. **KNHANES no dialysis exclusion** — small prevalence impact.
4. **11 Set B variables missing in KNHANES** — locked to 23 shared features.
5. **Calibration poor for deployment** — negative intercepts, slopes ≠ 1.
6. **Bootstrap CIs** use individual resampling, not full complex survey design (PSU sensitivity shows similar widths).
7. **FT-Transformer unstable** on smaller NHANES training set.

---

## 15. Where to find things (file map)

| Question | Path |
|----------|------|
| Clean harmonized data | `data/processed/nhanes_processed.parquet`, `knhanes_processed.parquet` |
| Variable definitions | `data_dictionary.csv`, `data/processed/joint_data_dictionary.csv` |
| Feature lists | `outputs/ckd_cvd/feature_sets.yaml` |
| All model predictions | `outputs/ckd_cvd/predictions/` |
| Threshold / F1-optimal metrics | `outputs/ckd_cvd/threshold_metrics_*.csv` |
| Logistic regression summary | `outputs/ckd_cvd/logreg_performance_summary.csv` |
| Transport | `outputs/ckd_cvd/transport/transport_metrics.csv` |
| Phase F comparison | `outputs/ckd_cvd/comparative/comparative_metrics.csv` |
| Manuscript tables | `manuscript/tables/` |
| Manuscript figures | `manuscript/figures/` |
| Supplementary ML | `outputs/ckd_cvd/supplementary_ml/` |
| Plain key findings | `manuscript/KEY_FINDINGS_SUMMARY.md` |
| Full results inventory | `outputs/MASTER_RESULTS_MANIFEST.csv` |
| This report | `outputs/PROJECT_COMPREHENSIVE_REPORT.md` |

---

## 16. Suggested reading order for a new teammate

1. This report (overview).
2. `README.md` (data engineering scope).
3. `manuscript/preregistration_amendment_ckd_cvd.md` (what we promised for CKD/CVD).
4. `outputs/ckd_cvd/SUMMARY.md` and `manuscript/KEY_FINDINGS_SUMMARY.md` (numbers).
5. `manuscript/limitations.md` (what we must disclose).
6. `outputs/ckd_cvd/supplementary_ml/README.md` + run `run_supplementary_ml.py` only after understanding isolation rules.

---

## 17. One-paragraph abstract-style conclusion

We harmonized US and Korean national health surveys to a shared CKM framework, defined laboratory and self-report outcomes for kidney and cardiovascular disease, and trained nine machine-learning algorithms on **37–44 predictors** per task using a locked **67/33 split**. Logistic regression achieves **AUROC ≈ 0.80–0.85** for primary outcomes, with usable cross-national transport. Operating characteristics are constrained by **rare events in Korea** and **miscalibration** of raw probabilities. Exploratory work added **SMOTE, KNN, and deep multi-task models**—some improve discrimination on specific cells, but none replace the pre-registered logistic regression primary analysis in the manuscript. The project separates **rigorous pre-registered pipelines** from **isolated supplementary experiments** so results stay auditable and reproducible.

---

*Report generated from repository documentation and output files. Re-run feature counts with:*  
`python -c "import sys; sys.path.insert(0,'scripts/06_phase4'); sys.path.insert(0,'scripts/10_ckd_cvd'); from feature_sets import feature_list_for_outcome, base_ab_features; print(base_ab_features()); [print(o, len(feature_list_for_outcome(o))) for o in ['ckd_lab','cvd','stage4_ckm']]"`
