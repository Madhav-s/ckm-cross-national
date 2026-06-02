# Project Master Internal Log — Everything We Did

**Purpose:** Single internal record of data collection, harmonization, problems faced, every analysis pass, models, scores, and outcomes. **Not for journal submission** — the manuscript and `manuscript/EXPANDED_METHODOLOGY.md` are curated subsets of this.

**Audience:** You, your supervisor, or a future you who needs the full honest history.

**Last updated:** 2026-05-29 (includes F1-push, F1-internal five experiments, split robustness, CKD F1 diagnosis).

---

## How to use this document

| If you need… | Go to section | Deep-dive file |
|--------------|---------------|----------------|
| Plain-language overview | §1–§4 | [`PROJECT_COMPREHENSIVE_REPORT.md`](PROJECT_COMPREHENSIVE_REPORT.md) |
| Every numeric result row | §10 | [`MASTER_RESULTS_MANIFEST.csv`](MASTER_RESULTS_MANIFEST.csv) (21,091 rows) |
| Manuscript-primary numbers | §10.1 | [`ckd_cvd/CKD_CVD_ANALYSIS_REPORT.md`](ckd_cvd/CKD_CVD_ANALYSIS_REPORT.md) |
| Methodology detail (Parts 16–19) | §8 | [`manuscript/EXPANDED_METHODOLOGY.md`](../manuscript/EXPANDED_METHODOLOGY.md) |
| Limitations for disclosure | §5 | [`manuscript/limitations.md`](../manuscript/limitations.md) |
| What we tried and failed (F1) | §12–§14 | Summaries below |

---

## §1 — Research question (one paragraph)

Harmonize US (NHANES 2017–Mar2020) and Korean (KNHANES VIII 2019–2021) national health surveys under the 2023 AHA CKM framework; train machine-learning models to predict **CKD (lab-based)**, **CVD (self-report)**, and **Stage 4 CKM** (severe CKD or CVD); compare internal performance and **cross-national transport**; document what works, what fails, and why — without overwriting pre-registered primary outputs.

---

## §2 — Data sources and acquisition

| Dataset | Cycle | Analytic N (post-filters) | Processed file |
|---------|-------|---------------------------|----------------|
| NHANES | 2017–Mar2020 pre-pandemic | 6,992 | `data/processed/nhanes_processed.parquet` |
| KNHANES | VIII (2019–2021) | ~17,019 | `data/processed/knhanes_processed.parquet` |

**Scripts:** `scripts/01_nhanes_acquisition/`, `scripts/02_knhanes_acquisition/`

**Survey design variables retained:**
- NHANES: `SDMVSTRA`, `SDMVPSU`, `WTMECPRP`, `WTINTPRP`
- KNHANES: `kstrata`, `psu`, `wt_itvex_3yr`

**Flow (NHANES):** 15,560 → age ≥20 → not pregnant → not on dialysis → complete staging domains → **6,992** (`outputs/flow_diagrams/nhanes_flow.csv`)

---

## §3 — Harmonization, normalization, and derived variables

**Scripts:** `scripts/03_harmonization/nhanes_harmonize.py`, `knhanes_harmonize.py`, `derived_variables.py`

### 3.1 Core rules (non-negotiable)

- **Set A (21 vars):** used for CKM staging — BMI, BP, lipids, glucose, kidney markers, etc.
- **Set B (23 vars):** modeling extras only — liver enzymes, CBC, lifestyle, income, etc.
- **Friedewald LDL forbidden** → **Martin–Hopkins LDL** only
- **eGFR:** CKD-EPI 2021 race-free (primary)
- **PREVENT:** Khan et al. 2024 10-year total CVD risk (predictor, not outcome)
- Missing real codebook variables → flagged in `outputs/codebook_comparison/missing_variables.csv`, not silently imputed

### 3.2 Key derived variables

| Variable | Method |
|----------|--------|
| `ldl_martin_hopkins` | 180-cell Martin table from TC, HDL, TG |
| `egfr_ckd_epi_2021` | CKD-EPI 2021 |
| `prevent_10yr_total_cvd` | AHA PREVENT base model |
| `kdigo_category` | eGFR + UACR heat map |
| `ckm_stage` | Ndumele 2023 AHA CKM 0–4 |

### 3.3 Lifestyle / social harmonization

- Smoking: `smoking_current` + 3-level status
- Alcohol: none / moderate / heavy (sex-specific limits)
- PA: AHA categories + MET-min/week
- Education: **2-level only** (`<=HS` vs `college_plus`) — NHANES cycle lacks separate postgraduate code
- Income: quintiles per country
- Asian thresholds: NHANES only when `RIDRETH3==6`; KNHANES all Asian by design

### 3.4 Problems faced during harmonization

| Problem | Resolution / status |
|---------|---------------------|
| KNHANES no dialysis variable | Cannot exclude ~0.3% on dialysis; asymmetry vs NHANES | Documented limitation |
| 11 Set B vars absent in KNHANES | Locked to **23 shared Set B** features | `set_b_intersection_final.csv` |
| NHANES no urban/rural | Not emitted; KNHANES `town_t` unused cross-nationally | Limitation |
| NHANES fasting subsample (~50%) | TG, fasting glucose, LDL, PREVENT NaN for non-fasting rows | NHANES-only constraint |
| CVD definition asymmetry | NHANES 5 items vs KNHANES 3 (no CHD/HF) | Transport interpreted cautiously |
| CKD-self-report not harmonized | Outcome unavailable cross-nationally | Dropped from modeling |
| Education 3-level plan | Downgraded to 2-level | Protocol amendment |
| Oscillometric vs auscultatory BP | 2017–2020 uses oscillometric only | Both cohorts consistent |

Full limitation text: [`manuscript/limitations.md`](../manuscript/limitations.md), [`outputs/PROTOCOL_QUESTIONS.md`](PROTOCOL_QUESTIONS.md)

---

## §4 — Outcomes and feature sets

**Outcome definitions:** `scripts/10_ckd_cvd/outcome_definitions.py`  
**Feature registry:** `outputs/ckd_cvd/feature_sets.yaml`, `scripts/10_ckd_cvd/feature_sets.py`

| Outcome | Definition | Primary? |
|---------|------------|----------|
| **ckd_lab** | eGFR <60 OR UACR ≥30 (single visit) | Yes |
| **cvd** | Self-report MI/angina/stroke (+ CHD/HF NHANES) | Yes |
| **stage4_ckm** | CVD OR eGFR <30 | Yes |
| advanced_ckm | CKM stage 3–4 | Phase 4 / supplementary |
| ckd_severe | eGFR <30 only | Phase F component |
| ckd_self_report | — | Not harmonized |

| Model target | # predictors | Notes |
|--------------|-------------|-------|
| CKD-lab | 37 | Kidney labs excluded (no leakage) |
| CVD | 44 | Kidney markers kept as risk factors |
| Stage 4 CKM | 37 | Intersection of CKD/CVD exclusion lists |

**Test-set sizes (67/33 split):**

| Cohort | N test | CKD prev | CVD prev | Stage4 prev |
|--------|--------|----------|----------|-------------|
| NHANES | 2,331 | 19.0% | 12.1% | 12.5% |
| KNHANES | 5,673 | 9.6% | 5.0% | 5.2% |

---

## §5 — Train/test protocol (all primary modeling)

- **Split:** 67% train / 33% test, stratified by outcome, **one split per cohort** inherited from Phase 4
- **Seeds:** `seeds.yaml` (`nhanes_split_seed`, `knhanes_split_seed`, `bootstrap_seed`, `torch_seed` = 42 family)
- **Imputation:** median/mode on **train only**
- **Thresholds:** fixed 0.3, 0.5, Youden, **F1-optimal** — all selected on **train**, evaluated on **test**
- **Bootstrap:** B=2000 naive weighted (primary); design-aware PSU bootstrap as sensitivity
- **Primary anchor model:** logistic regression (`class_weight='balanced'`, C tuned by CV log-loss)

---

## §6 — Models (nine-model sweep)

| # | Model | Registry | Notes |
|---|-------|----------|-------|
| 1 | Logistic regression | Pre-registered **primary** | |
| 2 | Random forest | Pre-registered | |
| 3 | XGBoost | Pre-registered | |
| 4 | LightGBM | Pre-registered | |
| 5 | SVM (RBF) | Pre-registered | Weighted SVM dropped (large AUROC drop) |
| 6 | Shallow NN | Pre-registered | 1×16 hidden |
| 7 | CatBoost | Exploratory | Supplementary table |
| 8 | Deep NN | Exploratory | |
| 9 | FT-Transformer | Exploratory | Unstable on small NHANES training set |

**Not run (documented):** KNN, Naive Bayes, single trees, AdaBoost, ExtraTrees, sklearn GBM, 1D-CNN/LSTM/GRU, TabNet — see `manuscript/methods_notes.md`

**Total CKD/CVD fits:** 3 outcomes × 2 cohorts × 9 models = **54** runs (+ weighted prediction columns)

---

## §7 — Pipeline phases (chronological)

| Phase | What | Output location | Manuscript? |
|-------|------|---------------|-------------|
| Data engineering | Harmonize, derive, CKM stage, Table 1 | `data/processed/`, `outputs/descriptive/` | Yes (methods) |
| Phase 4 | Advanced CKM (stage 3–4), 9 models | `outputs/phase4_internal/` | Supplementary |
| Phase 5 | Transport advanced CKM | `outputs/phase5_transportability/` | Context |
| Phase 6 | DCA, thresholds, FP/FN, Stage4 sensitivity | `outputs/phase6/` | Partial |
| Phase 7 | eGFR equation sensitivity | `outputs/phase7/` | Sensitivity |
| CKD/CVD A–G | Primary extension (54 models, transport, Phase F, DCA) | `outputs/ckd_cvd/` | **Yes** |
| Manuscript tables/figures | Table 1–5, Figure 1–7 | `manuscript/tables/`, `figures/` | **Yes** |
| Supplementary ML | SMOTE, KNN, deep MTL, error analysis | `outputs/ckd_cvd/supplementary_ml/` | Supplement only |
| Methodological fixes | Calibration, PSU bootstrap, subgroups, etc. | `outputs/ckd_cvd/methodological_fixes/` | Supplement only |
| F1 improvement pass | F1-opt threshold, SMOTE, trees, MLP, interaction LR | `outputs/ckd_cvd/F1_IMPROVEMENT_SUMMARY.md` | Internal |
| F1-push (3 strategies) | Cascade, utility threshold, stacking | `outputs/ckd_cvd/f1_push/` | Internal |
| F1-internal (5 exps) | Cluster PSU, SMOTE-NC, TN reduction, cost-sensitive, Balanced RF | `outputs/ckd_cvd/f1_internal_experiments/` | Internal |
| Split robustness | Reversed 33/67 split | `outputs/ckd_cvd/split_robustness/` | Sensitivity |
| CKD F1 diagnosis | Root-cause F1 vs AUROC | `outputs/ckd_cvd/diagnostics/` | Internal |
| Verification audits | PREVENT, triglycerides, self-report literature | `outputs/verification_audit/` | Internal |
| Private exploration | Ad-hoc models | `outputs/private_exploration/` | Not published |

---

## §8 — Primary results (manuscript anchor: logistic regression)

### 8.1 AUROC (unweighted, test set)

| Outcome | NHANES | KNHANES |
|---------|--------|---------|
| CKD-lab | **0.802** | **0.812** |
| CVD | **0.824** | **0.846** |
| Stage 4 CKM | **0.820** | **0.842** |
| Advanced CKM (3–4) | 0.815 | 0.912 |

### 8.2 F1 at F1-optimal threshold (primary LR)

| Outcome | NHANES F1 | KNHANES F1 | NHANES threshold | KNHANES threshold |
|---------|-----------|------------|------------------|-------------------|
| CKD-lab | **0.514** | **0.443** | 0.60 | 0.74 |
| CVD | **0.432** | **0.268** | 0.62 | 0.78 |
| Stage 4 | **0.424** | **0.256** | — | — |

**Key pattern:** KNHANES has **equal or higher AUROC** but **much lower F1** because events are rarer and F1-optimal thresholds are higher (more conservative).

### 8.3 Transport AUROC (LR)

| Scenario | CKD | CVD | Stage 4 |
|----------|-----|-----|---------|
| NHANES internal | 0.802 | 0.824 | 0.820 |
| NHANES → KNHANES | 0.803 | 0.829 | 0.825 |
| KNHANES internal | 0.812 | 0.846 | 0.842 |
| KNHANES → NHANES | 0.788 | 0.797 | 0.795 |

Transport does **not collapse**; largest drop ~0.02 AUROC (KNHANES→NHANES CKD).

### 8.4 Phase F (Stage 4 prediction strategies)

On intersection features: direct Stage 4 ≈ OR-combined ≈ stacked meta (AUROC differences <0.01). OR-combination can help F1 slightly on NHANES at Youden.

### 8.5 Calibration (honest finding)

Models often **overpredict** average risk (negative calibration intercept), especially KNHANES CVD/Stage 4. **Recalibration required** before clinical deployment of raw probabilities.

### 8.6 Nine-model sweep (best F1 at Youden — not always LR)

See [`COMPLETE_ALL_RESULTS_REPORT.md`](COMPLETE_ALL_RESULTS_REPORT.md) for all 9 models × 4 threshold types × 6 cells. Examples:
- NHANES CKD: FT-Transformer F1 0.526 vs LR 0.517 (Youden)
- KNHANES CVD: CatBoost F1 0.305 vs LR 0.225
- **No pre-registered model beats LR AUROC by ≥0.02 with non-overlapping CI on NHANES**

---

## §9 — Supplementary & exploratory passes (outcomes)

### 9.1 Supplementary ML (`supplementary_ml/`)

| Section | What | Outcome |
|---------|------|---------|
| SMOTE (per-label, SMOTE-NC, MLSMOTE) | Oversample + LR | KNHANES marginal wins; NHANES mostly null; NHANES CKD SMOTE-NC F1 ~0.488 |
| CVD error analysis | Misclassification anatomy | Documented feature/threshold drivers |
| Debiasing | Class weights, balanced RF, focal ideas | No primary change |
| KNN | Distance baselines + diagnostics | Underperforms LR on AUROC |
| Deep multi-task learning | 3-outcome joint NN, GPU | Mixed; NHANES CVD/Stage4 underperforms LR |

**Isolation rule:** Hash-check confirmed primary `outputs/ckd_cvd/` unchanged after every supplementary run.

### 9.2 Methodological fixes (`methodological_fixes/`)

| Fix | Topic | Outcome |
|-----|-------|---------|
| 1 | Cystatin C audit | Branch C aborted (insufficient data) |
| 2 | KNHANES self-report CKD | Cross-national feasibility assessed |
| 3 | Calibration (Platt/isotonic) | Quantified miscalibration; recalibration improves reliability |
| 4 | PSU bootstrap | NHANES only **3 masked PSUs** — limited granularity |
| 5 | CVD subtypes | Subtype-stratified metrics |
| 6 | Expanded subgroups | FDR-corrected subgroup tables |

### 9.3 F1 improvement pass (`F1_IMPROVEMENT_SUMMARY.md`)

| Method | Result |
|--------|--------|
| F1-optimal threshold (vs Youden) | **5/6 cells improved** — adopted in primary |
| Interaction LR | 4/6 cells improved F1 |
| Balanced MLP | Partial KNHANES gains; supplementary |
| XGB/LGBM vs LR | 0/6 cells ≥0.03 F1 gain |
| SMOTE LR | 0/6 cells improved |

### 9.4 F1-push (`f1_push/` — 3 new architectures, all 6 cells)

| Strategy | Best finding | Met win criteria? |
|----------|--------------|-------------------|
| Cascaded LR→XGB | Harmful everywhere (F1 −0.05 to −0.19) | No |
| Utility-optimal threshold | No cell beat primary F1 | No |
| Stacked LR+RF+shallow NN | KNHANES CVD/Stage4 +0.02–0.03 F1, +0.05 AUROC | No (inside primary CI) |

**Conclusion:** F1 ceiling confirmed for new architectures without changing the prediction task.

### 9.5 F1-internal — five NHANES CKD-lab experiments (`f1_internal_experiments/`)

| Exp | Method | F1 | ΔF1 vs primary 0.514 | Outcome |
|-----|--------|-----|------------------------|---------|
| — | Primary LR | 0.514 | — | Reference |
| — | Primary RF | 0.506 | −0.007 | Secondary reference |
| 1 | Cluster PSU sampling (30/49 pairs) | 0.489 | −0.024 | Patient-level signal; modest drop with less training data |
| 2 | SMOTE-NC | 0.488 | −0.025 | Reproduces supplementary pass (|Δ|<0.001) |
| 3 | Remove 50% test TNs | 0.596* | +0.083 | *Mechanical inflation — not real improvement |
| 4 | Cost-sensitive LR (best 7:1 FN:FP) | 0.516 | +0.003 | Flat across ratios; peaks away from inverse-prevalence 4.6:1 |
| 5 | Balanced Random Forest | 0.436 | −0.077 | Underperforms both LR and RF |

### 9.6 Split robustness (`split_robustness/`)

- Reversed split: **33% train / 67% test** per (cohort, outcome)
- **Primary outputs unchanged** by design
- Median ΔAUROC (primary − reversed) ≈ +0.004 unweighted; weighted splits more sensitive
- Confirms primary 67/33 split is reasonable; not an F1 optimization exercise

### 9.7 CKD F1 diagnosis (`diagnostics/ckd_f1_diagnosis.md`)

**No bugs found.** NHANES CKD F1 is **98%** of test-set F1 ceiling from threshold sweep; KNHANES **100%**. Root cause: **prevalence caps PPV/F1**; FP:TP > 1 at F1-optimal. High AUROC + moderate F1 is **expected geometry**, not a pipeline error.

---

## §10 — Complete results inventory

| Resource | Rows / files | Path |
|----------|--------------|------|
| Master manifest | 21,091 metric rows | `MASTER_RESULTS_MANIFEST.csv` |
| All 9 models all thresholds | Auto tables | `COMPLETE_ALL_RESULTS_REPORT.md` |
| Per-model predictions | 54 CSVs | `ckd_cvd/predictions/` |
| Threshold metrics | 6 CSVs | `ckd_cvd/threshold_metrics_*.csv` |
| Transport | 1 CSV + report | `ckd_cvd/transport/` |
| Cross-prediction | 1 CSV | `ckd_cvd/cross_prediction/` |
| DCA | CSV + PNGs | `ckd_cvd/dca/` |
| Manuscript tables | S1–S5, Table 1–5 | `manuscript/tables/` |

---

## §11 — Manuscript vs internal-only (what we claim publicly)

**In manuscript / pre-registration:**
- Nine-model sweep, LR primary anchor
- AUROC/AUPRC as primary discrimination claims
- F1 at F1-optimal as **reported operating point**, not headline superiority claim
- Transport, calibration limitations, DCA for CKD/CVD
- Cross-national asymmetries (CVD definition, dialysis, Set B)

**Internal only (this log):**
- All SMOTE/deep MTL/KNN supplementary tracks
- F1-push, F1-internal, split robustness, CKD F1 diagnosis
- Methodological fixes pass (mostly supplementary tables)
- Private exploration, verification audits
- Exp3 test-set manipulation (F1 inflation demo)

---

## §12 — What we tried to improve F1 and failed (honest ledger)

Chronological accumulation:

1. Youden → **F1-optimal threshold** → modest gains (adopted)
2. Per-label SMOTE, SMOTE-NC, MLSMOTE → null or marginal
3. Class-balanced MLP, interaction LR → partial / supplementary
4. XGB/LGBM vs LR → no F1 win
5. F1-push: cascade, utility threshold, stacking → **no win meeting criteria**
6. F1-internal: cluster PSU, SMOTE-NC confirm, cost-sensitive sweep, Balanced RF → **no beat primary LR F1 by meaningful margin**
7. Exp3 TN removal → **proves F1 inflation from prevalence**, not model gain

**Consolidated conclusion:** For these cross-sectional rare-event outcomes, **F1 is structurally capped by prevalence** once AUROC is ~0.80+. Further model architecture changes without changing labels/features/task are unlikely to help.

---

## §13 — Known limitations (must remember)

1. Cross-sectional — not incidence prediction
2. CKD-lab single-visit — not persistent KDIGO CKD
3. CVD self-report — under-ascertainment; US/Korea item asymmetry
4. KNHANES no dialysis exclusion
5. Calibration poor for deployment without recalibration
6. NHANES masked design → only **3 PSUs** (cluster/bootstrap granularity limited)
7. FT-Transformer unstable on NHANES
8. Weighted vs unweighted metrics can diverge (especially F1)
9. F1 and AUROC measure different things — large |AUROC − F1| is expected at rare prevalence

Full text: [`manuscript/limitations.md`](../manuscript/limitations.md)

---

## §14 — File map (quick reference)

```
data/processed/              Harmonized parquets
data_dictionary.csv          Variable definitions
scripts/03_harmonization/    Data cleaning code
scripts/06_phase4/           Phase 4 primary modeling
scripts/10_ckd_cvd/          CKD/CVD extension + all experiment scripts
outputs/ckd_cvd/             Primary CKD/CVD results (DO NOT overwrite casually)
outputs/ckd_cvd/supplementary_ml/     Post-hoc ML
outputs/ckd_cvd/methodological_fixes/ Sensitivity fixes
outputs/ckd_cvd/f1_push/              F1-push (3 strategies)
outputs/ckd_cvd/f1_internal_experiments/  F1-internal (5 experiments)
outputs/ckd_cvd/split_robustness/     Split sensitivity
outputs/ckd_cvd/diagnostics/          CKD F1 root-cause
manuscript/                  Paper tables, figures, methods, limitations
manuscript/EXPANDED_METHODOLOGY.md   Internal methodology Parts 16–19
outputs/PROJECT_COMPREHENSIVE_REPORT.md  Plain-language companion to this log
outputs/PROJECT_MASTER_INTERNAL_LOG.md   THIS FILE
```

---

## §15 — Suggested reading order

1. **This file** — full history and index
2. [`PROJECT_COMPREHENSIVE_REPORT.md`](PROJECT_COMPREHENSIVE_REPORT.md) — readable narrative
3. [`ckd_cvd/CKD_CVD_ANALYSIS_REPORT.md`](ckd_cvd/CKD_CVD_ANALYSIS_REPORT.md) — headline numbers
4. [`manuscript/KEY_FINDINGS_SUMMARY.md`](../manuscript/KEY_FINDINGS_SUMMARY.md) — paper-facing claims
5. [`manuscript/EXPANDED_METHODOLOGY.md`](../manuscript/EXPANDED_METHODOLOGY.md) — supplementary ML + fixes detail
6. [`manuscript/limitations.md`](../manuscript/limitations.md) — disclosure checklist
7. Experiment-specific `SUMMARY.md` files as needed

---

## §16 — Reproducibility

- **Seeds:** 42 everywhere (`seeds.yaml`, experiment constants)
- **Primary hash guards:** supplementary_ml, f1_push, f1_internal_experiments, split_robustness all snapshot `outputs/ckd_cvd/` before/after
- **Re-run primary CKD/CVD:** `scripts/10_ckd_cvd/run_ckd_cvd_models.py` (and evaluation pipeline)
- **Re-run internal experiments:** `scripts/10_ckd_cvd/run_f1_internal_experiments.py`

---

*This log is maintained as the internal source of truth. When adding new experiments, append to §7 and §9, update §12 if F1-related, and keep primary outputs hash-isolated.*
