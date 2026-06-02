# KNHANES Phase 4 internal validation report

Combined pause checkpoint (Pre-Phase-4 readiness + KNHANES Phase 4 results). Phase 5 transportability complete — see `outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`.

## Pause 1 — Pre-Phase-4 readiness (confirmed)

| Task | Status | Evidence |
| --- | --- | --- |
| Table 1 weighted sanity spot-check | PASS | `outputs/joint_qa/table1_sanity_spot_check.md` |
| Block C+D joint QA | DONE | `outputs/joint_qa/BLOCK_C_D_REPORT.md` |
| NHANES Phase 4 internal validation | DONE | `outputs/phase4_internal/NHANES_PHASE4_REPORT.md` |

## Pause 2 — KNHANES Phase 4 specification (sections 4.1–4.10)

### 4.1 Outcome
- Primary: advanced CKM (`ckm_stage` in {3,4} vs {0,1,2}), PREVENT >=20% staging.

### 4.2 Features
- 23 locked Set B intersection features only; no Set A predictors.

### 4.3 Train/test split
- 67/33 stratified by outcome class (Stage 3/4 vs 0/1/2); one third of each class held out for test via StratifiedShuffleSplit; train N=11,346, test N=5,673, test positive rate=0.116.

### 4.4 Cross-validation
- 5-fold stratified CV on training data; nested tuning per model.

### 4.5–4.6 Models and calibration
- 6 pre-registered + 3 exploratory (9 total). Platt scaling for tree models.

### 4.7 Survey weights
- Primary: unweighted. Sensitivity: weighted by `wt_itvex_3yr`.

Weighted training implementation:
- **Logistic regression / Random forest / XGBoost / LightGBM / CatBoost:** `sample_weight=wt_itvex_3yr` passed to `.fit()` on the final estimator.
- **SVM (RBF):** `svc__sample_weight` passed through the sklearn Pipeline (StandardScaler step is unweighted; SVC step receives survey weights).
- **PyTorch models (shallow NN, deep NN, FT-Transformer):** survey weights enter the training loss as per-sample multipliers on `BCEWithLogitsLoss` (weighted mean loss); validation early stopping remains unweighted.

### 4.8 Metrics
- AUROC, AUPRC, Brier, calibration slope/intercept; bootstrap B=2000.

### 4.9 Primary model rule
- Local KNHANES rule: L2 logistic regression unless another **pre-registered** model exceeds it by >=0.02 AUROC with non-overlapping 95% CI on KNHANES.

## Runtime and compute
- Device: cuda (RTX 4060) (PHASE4_DEVICE=cuda)
- Wall-clock runtime (this invocation): 48.5 minutes
- Resume: skipped 0 completed model runs from checkpoint
- GPU used for: XGBoost, LightGBM, CatBoost, PyTorch models (when CUDA available)
- CPU only: LogReg, RF, SVM, bootstrap B=2000, MI sensitivity

## Primary model designation (unweighted KNHANES)
- Designated primary (local): **logistic_regression** (AUROC 0.827)
- Logistic regression AUROC: 0.827
- **Study anchor (NHANES):** logistic regression remains the cross-national primary model designated on NHANES (AUROC 0.766) unless KNHANES results motivate a protocol amendment.
- No pre-registered model exceeded logistic regression by >=0.02 AUROC with CI lower bound > 0.

## Model metrics summary (unweighted, test set)

- logistic_regression (pre_registered): AUROC 0.827 (0.812, 0.843)
- random_forest (pre_registered): AUROC 0.825 (0.810, 0.841)
- xgboost (pre_registered): AUROC 0.818 (0.801, 0.834)
- lightgbm (pre_registered): AUROC 0.827 (0.811, 0.843)
- svm_rbf (pre_registered): AUROC 0.833 (0.818, 0.849)
- neural_network_shallow (pre_registered): AUROC 0.836 (0.820, 0.851)
- catboost (exploratory): AUROC 0.823 (0.806, 0.839)
- neural_network_deep (exploratory): AUROC 0.835 (0.820, 0.851)
- ft_transformer (exploratory): AUROC 0.740 (0.720, 0.761)

## Full metrics (unweighted)

- **logistic_regression:** auroc=0.827 (0.812,0.843); auprc=0.394 (0.363,0.428); brier=0.167 (0.162,0.173); calibration_intercept=-1.991 (-2.036,-1.952); calibration_slope=0.874 (0.809,0.947)
- **random_forest:** auroc=0.825 (0.810,0.841); auprc=0.384 (0.353,0.421); brier=0.085 (0.083,0.087); calibration_intercept=0.125 (-0.001,0.256); calibration_slope=1.091 (1.014,1.176)
- **xgboost:** auroc=0.818 (0.801,0.834); auprc=0.374 (0.343,0.410); brier=0.086 (0.084,0.088); calibration_intercept=0.265 (0.112,0.417); calibration_slope=1.152 (1.063,1.247)
- **lightgbm:** auroc=0.827 (0.811,0.843); auprc=0.390 (0.359,0.426); brier=0.085 (0.083,0.087); calibration_intercept=0.282 (0.139,0.431); calibration_slope=1.170 (1.083,1.264)
- **svm_rbf:** auroc=0.833 (0.818,0.849); auprc=0.391 (0.360,0.428); brier=0.084 (0.082,0.087); calibration_intercept=0.103 (-0.022,0.232); calibration_slope=1.050 (0.979,1.130)
- **neural_network_shallow:** auroc=0.836 (0.820,0.851); auprc=0.417 (0.385,0.453); brier=0.083 (0.081,0.085); calibration_intercept=0.067 (-0.062,0.198); calibration_slope=1.035 (0.955,1.127)
- **catboost:** auroc=0.823 (0.806,0.839); auprc=0.385 (0.354,0.421); brier=0.085 (0.083,0.087); calibration_intercept=0.162 (0.023,0.304); calibration_slope=1.118 (1.030,1.208)
- **neural_network_deep:** auroc=0.835 (0.820,0.851); auprc=0.411 (0.379,0.446); brier=0.084 (0.081,0.086); calibration_intercept=-0.020 (-0.141,0.103); calibration_slope=0.976 (0.896,1.063)
- **ft_transformer:** auroc=0.740 (0.720,0.761); auprc=0.269 (0.247,0.297); brier=0.094 (0.092,0.095); calibration_intercept=0.049 (-0.133,0.245); calibration_slope=1.028 (0.926,1.140)

## Weighted vs unweighted AUROC (wt_itvex_3yr sensitivity)

- logistic_regression: unweighted 0.827, weighted 0.824, delta -0.004
- random_forest: unweighted 0.825, weighted 0.820, delta -0.006
- xgboost: unweighted 0.818, weighted 0.813, delta -0.005
- lightgbm: unweighted 0.827, weighted 0.827, delta +0.000
- svm_rbf: unweighted 0.833, weighted 0.770, delta -0.063 **FLAG (>0.03 AUROC)**
- neural_network_shallow: unweighted 0.836, weighted 0.836, delta +0.000
- catboost: unweighted 0.823, weighted 0.815, delta -0.008
- neural_network_deep: unweighted 0.835, weighted 0.832, delta -0.003
- ft_transformer: unweighted 0.740, weighted 0.685, delta -0.054 **FLAG (>0.03 AUROC)**
- Substantive divergence flagged for: svm_rbf, ft_transformer

### SVM weighted sensitivity note

- KNHANES weighted SVM delta = -0.063 (>0.03). Consistent with the NHANES SVM weighted instability interpretation (see `NHANES_PHASE4_REPORT.md`); not treated as a substantive survey-weighting finding.

## FT-Transformer cross-dataset comparison

- NHANES FT-Transformer AUROC (baseline): **0.787** (0.762, 0.812) ← corrected from stale fallback 0.622
- KNHANES FT-Transformer AUROC (unweighted): 0.740 (0.720, 0.761)
- **Cross-dataset inconsistency documented:** On NHANES, FT-Transformer (0.787) matches SVM and the shallow/deep NNs and exceeds logistic regression (0.779) — it does NOT underperform classical methods. On KNHANES, FT-Transformer (0.740) clearly underperforms all other models (next lowest: XGBoost 0.818). Plausible drivers of the inconsistency: (1) larger KNHANES training set may not benefit FT-Transformer architecture at this feature count (n=23); (2) the KNHANES lipid-sensitivity analysis shows anomalous +0.047 AUROC when three lipid-ratio features are removed (0.740 → 0.787), suggesting the FT-Transformer is negatively impacted by the high missingness in lipid ratio features in KNHANES; (3) KNHANES population structure and missingness patterns differ substantially. The FT-Transformer remains classified as exploratory and does not alter primary model designation in either cohort.

⚠️ **DATA-QUALITY NOTE:** The KNHANES lipid-sensitivity table below shows FT-Transformer AUROC *increasing* from 0.740 (23 features) to 0.787 (20 features, Δ=+0.047) when lipid-ratio features are dropped. This is anomalous — removing informative features should not improve performance. Most likely explanation: the three lipid-ratio features (tg_hdl_ratio, ldl_hdl_ratio, non_hdl) have substantially higher missingness in KNHANES and the FT-Transformer architecture handles the resulting imputation noise poorly. This should be noted as a limitation.

## Exploratory models (supplementary)

- catboost: AUROC 0.823 (0.806, 0.839) — does not alter primary designation (exploratory).
- neural_network_deep: AUROC 0.835 (0.820, 0.851) — does not alter primary designation (exploratory).
- ft_transformer: AUROC 0.740 (0.720, 0.761) — does not alter primary designation (exploratory).

## MI sensitivity (L2 logistic regression, m=10)

- unweighted: single-imputation AUROC=0.827, pooled MI AUROC=0.828 (SE=0.008), delta=+0.000
- weighted: single-imputation AUROC=0.824, pooled MI AUROC=0.823 (SE=0.009), delta=-0.000

## Outputs (section 4.10)
- `knhanes_model_metrics.csv`
- `knhanes_hyperparameter_selections.csv`
- `knhanes_predictions.parquet`
- `knhanes_logreg_mi_sensitivity.csv`
- `knhanes_calibration_plots/*.png` (18 PNGs expected: 9 models x 2 weight specs)


## Lipid ratio feature sensitivity (20-feature Set B)

Dropped features: `tg_hdl_ratio`, `ldl_hdl_ratio`, `non_hdl`. Same 67/33 train/test indices, hyperparameters, seeds, and bootstrap (B=2000) as primary 23-feature Phase 4. Unweighted AUROC comparison:

| Model | AUROC (23-feat) | AUROC (20-feat) | Δ (20−23) | Drop >0.02? |
| --- | ---: | ---: | ---: | --- |
| logistic_regression | 0.827 | 0.809 | -0.019 | no |
| random_forest | 0.825 | 0.801 | -0.024 | **YES** |
| xgboost | 0.818 | 0.803 | -0.015 | no |
| lightgbm | 0.827 | 0.810 | -0.017 | no |
| svm_rbf | 0.833 | 0.813 | -0.020 | **YES** |
| neural_network_shallow | 0.836 | 0.817 | -0.018 | no |
| catboost | 0.823 | 0.804 | -0.019 | no |
| neural_network_deep | 0.835 | 0.819 | -0.017 | no |
| ft_transformer | 0.740 | 0.787 | +0.047 | no |

Outputs: `knhanes_lipid_sensitivity_metrics.csv` (9 models × 2 weight specs × 5 metrics).

## Next step
Phase 5 complete. See `outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`.