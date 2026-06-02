b   # Methods notes

Supplementary methods documentation captured during data engineering and
Phase 4 pre-registration.

## PREVENT implementation cross-validation

PREVENT implementation was independently validated against the AHA online
calculator (professional.heart.org/quality-improvement/prevent-calculator,
accessed 2026-05-21) across six patient profiles spanning sex x
age x risk stratum. Maximum absolute difference: 0.05 percentage points.
The Preventr R package and Khan et al. supplement worked examples were
attempted as additional validation references but yielded inconclusive
comparisons due to Rscript unavailability and incomplete worked-example
coverage in the supplement.

## Data integrity findings

During Set B expansion, an inversion in the NHANES variable mapping for
mean corpuscular hemoglobin (LBXMC) and mean corpuscular hemoglobin
concentration (LBXMCHSI) was detected and corrected. The corrected mapping
aligns with NHANES P_CBC documentation (`LBXMCHSI` = MCH in pg;
`LBXMC` = MCHC in g/dL). No downstream analyses had been run with the
inverted mapping; the correction was integrated before Phase 4 began.
Documented in `outputs/verification_audit/proposed_corrections.md`.

## Phase 4 train/test split (professor instruction, 2026-05-21)

The original Phase 4 protocol specified an 80/20 stratified split by outcome,
sex, and 10-year age band. Per professor instruction, both NHANES and KNHANES
Phase 4 internal validation were re-run using a **67/33 split stratified by
outcome class only**:

- **Positive class** (Stage 3 or 4, advanced CKM): random one third → test,
  two thirds → train.
- **Negative class** (Stage 0, 1, or 2, early CKM): random one third → test,
  two thirds → train.

Implementation: `sklearn.model_selection.StratifiedShuffleSplit` with
`test_size=1/3`, `random_state` from `nhanes_split_seed` (NHANES) or
`knhanes_split_seed` (KNHANES) in `seeds.yaml`. Train and test participants
are disjoint; no participant appears in both sets. This preserves the class
ratio in both partitions.

NHANES Phase 4 results under the original 80/20 split are superseded by the
67/33 re-run documented in `outputs/phase4_internal/NHANES_PHASE4_REPORT.md`.

## Phase 4 sensitivity plan

### Lipid ratio features (leakage audit follow-up)

Three Set B features (`tg_hdl_ratio`, `ldl_hdl_ratio`, `non_hdl`) are
mathematically derived from Set A lipid variables (total cholesterol, HDL,
triglycerides, Martin-Hopkins LDL). The leakage audit confirmed
correlations |r| > 0.7 in both datasets, all explainable by construction.
Primary Phase 4 models include these features. A pre-specified sensitivity
analysis drops all three ratio features and refits all models; if
discrimination and feature importance are stable across the two
specifications, the lipid signals are interpreted as biological rather than
ratio-construction artifacts.

### Lipid ratio sensitivity results (20-feature Set B)

Primary logistic regression AUROC drop when removing `tg_hdl_ratio`, `ldl_hdl_ratio`, and `non_hdl`: NHANES **+0.006**, KNHANES **+0.019** (unweighted; positive = lower discrimination without ratios).

**Conclusion:** In both cohorts the primary logistic regression AUROC drop was **< 0.02** when lipid ratio features were removed. Set B discrimination is **not driven by indirect lipid leakage** from ratio construction; signals are interpreted as biological rather than artifacts of `tg_hdl_ratio` / `ldl_hdl_ratio` / `non_hdl` derivation.

### Multiple imputation (L2 logistic regression only)

A multiple-imputation sensitivity analysis is restricted to the primary
L2-regularized logistic regression model. Missing Set B values are imputed
with `sklearn.impute.IterativeImputer` (m = 10 imputations; random seed
from `seeds.yaml`). Each imputed dataset receives the identical 67/33
stratified train/test split (same seeds as the primary analysis). Logistic
regression is fit on each imputed training set; coefficient estimates and
test-set AUROC are pooled via Rubin's rules. Results are compared to the
single-imputation (median/mode, training-fold-only) primary specification.
If pooled MI AUROC differs from single-imputation AUROC by more than 0.02,
the divergence is flagged prominently in the Phase 4 pause report. Outputs:
`outputs/phase4_internal/{nhanes,knhanes}_logreg_mi_sensitivity.csv`.

## Phase 4 model scope

### Pre-registered primary models (six)

1. L2-regularized logistic regression (primary anchor)
2. Random forest
3. XGBoost
4. LightGBM
5. SVM (RBF kernel)
6. Feedforward neural network (1 hidden layer, 16 units)

Full hyperparameter grids, calibration rules, and survey-weight
sensitivity specifications are locked in the Phase 4 approval prompt
(sections 4.5–4.10).

### Exploratory supplementary models (three)

In addition to the six pre-registered models, three exploratory models are
fit on the same train/test split and reported in a supplementary table:

| Model | Rationale for inclusion |
| --- | --- |
| CatBoost | Alternative gradient boosting with native categorical-feature handling; tests whether explicit ordinal encoding in tree models matters for the four categorical Set B variables. |
| Deeper DNN (2–3 hidden layers) | Tests whether the pre-registered shallow NN (16 units, 1 layer) underfits tabular signal. |
| FT-Transformer | Legitimate modern tabular deep-learning architecture (Feature Tokenizer + Transformer); appropriate for mixed continuous/categorical inputs without imposing pseudo-sequential structure. |

### Exploratory models excluded (documented rationale)

The following candidate models were considered but **not** run:

| Excluded model | Rationale |
| --- | --- |
| KNN, Naive Bayes, Decision Tree, AdaBoost | Dominated by the pre-registered tree ensembles (RF, XGBoost, LightGBM) in expected bias–variance trade-offs for tabular prediction; no incremental methodological insight. |
| ExtraTrees, GradientBoosting | Substantial overlap with Random Forest and XGBoost already in the primary set; redundant for discrimination comparison. |
| 1D-CNN, LSTM, GRU | Architecturally inappropriate for 23 tabular features with no sequential or spatial structure; treating the feature vector as a 1D pseudo-sequence is not justified epidemiologically. |
| TabNet | Poor reproducibility in published tabular benchmarks; FT-Transformer provides a more defensible modern tabular DL comparator. |

Exploratory models do not replace the pre-registered primary-model
designation rule (L2 logistic regression unless another pre-registered
model exceeds it by ≥0.02 AUROC with a non-overlapping 95% CI on NHANES).

## Cross-cohort Phase 4 observations

FT-Transformer showed lower performance on the smaller NHANES training set (n=4,661) than on the larger KNHANES training set (n=11,346), with substantially higher prediction variance on NHANES. This is consistent with published benchmarks showing transformer-based tabular models require larger training samples than classical methods. This cross-dataset inconsistency is reported as a supplementary observation.

Weighted SVM showed substantial AUROC drop versus unweighted SVM in both cohorts (NHANES: -0.157; KNHANES: -0.113). The consistency of this effect across independent cohorts confirms it is a model-specific property of weighted SVMs (support vector shifts under re-weighting) rather than noise. All other models showed <0.01 weighted-unweighted divergence. SVM weighted results are excluded from the primary cross-national comparison; unweighted SVM results are retained.

## Phase 5 — Cross-national transportability

Primary model (L2 logistic regression, unweighted) trained on the NHANES training fold and evaluated on the KNHANES test fold using Phase 4 split indices. Imputation statistics (median/mode) were fit on NHANES training data only and applied to KNHANES test participants. Hyperparameters were those selected in Phase 4 (NHANES unweighted).

- NHANES internal test AUROC (Phase 5 re-fit): see `outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`
- NHANES to KNHANES transport AUROC: **0.763**
- Transport degradation (internal − transport): **+0.015**

Weighted SVM results are excluded from the cross-national comparison; reverse transport (KNHANES to NHANES) is reported as supplementary.

## Phase 6 — Manuscript analyses (Blocks 1–6)

Official outputs under `outputs/phase6/`. Summary report:
`outputs/phase6/PHASE6_MANUSCRIPT_ANALYSES_REPORT.md`.

- **Block 1:** Threshold operating characteristics (0.3, 0.5, Youden train) for all nine Phase 4 models; bootstrap CIs for sensitivity, specificity, PPV, NPV, F1.
- **Block 2:** Decision curve analysis (primary logreg; four scenarios).
- **Block 3:** False positive / false negative profiles (primary logreg, Youden threshold).
- **Block 4:** Class imbalance documentation; balanced per-batch BCE sensitivity for PyTorch models.
- **Block 5:** Stricter Stage 4 (self-reported CVD **and** antihypertensive or lipid-lowering); nine-model AUROC refit.
- **Block 6:** KNHANES 2019-only pre-COVID logreg sensitivity (resplit with `knhanes_split_seed`).

Private exploration (Blocks 7–8) under `outputs/private_exploration/` is **not** for manuscript inclusion.

## Phase 7 — eGFR equation sensitivity

Multi-equation robustness for creatinine-based staging: CKD-EPI 2021 (primary),
CKD-EPI 2009 (with NHANES non-Hispanic Black multiplier when `ridreth3 == 4`),
and 4-variable MDRD. KDIGO and CKM stage re-derived per equation; primary logreg
AUROC compared on unchanged Phase 4 splits. Outputs:
`outputs/phase7/egfr_equation_sensitivity.csv`,
`outputs/phase7/PHASE7_EGFR_SENSITIVITY_REPORT.md`.

**Results:** Max |ΔAUROC| vs CKD-EPI 2021 was **0.001** (NHANES) and **0.001** (KNHANES);
advanced CKM prevalence shifted by **≤0.05 percentage points** on KNHANES. Equation
choice does not materially alter discrimination or staging prevalence — supports
robustness to KNHANES creatinine traceability uncertainty pending KDCA confirmation.
