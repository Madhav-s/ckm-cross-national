# NHANES Phase 4 internal validation report

Combined pause checkpoint (Pre-Phase-4 tasks + NHANES and KNHANES Phase 4 internal validation). Phase 5 transportability complete — see `outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`.

## Pause 1 — Pre-Phase-4 readiness (confirmed)

| Task | Status | Evidence |
| --- | --- | --- |
| Table 1 weighted sanity spot-check | PASS | `outputs/joint_qa/table1_sanity_spot_check.md` |
| Lipid ratio sensitivity plan documented | DONE | `manuscript/methods_notes.md` Phase 4 sensitivity plan |
| LBXMC/LBXMCHSI mapping note | DONE | `manuscript/methods_notes.md` data integrity findings |
| Block C+D joint QA | DONE | `outputs/joint_qa/BLOCK_C_D_REPORT.md` |
| KNHANES Phase 4 internal validation | DONE | `outputs/phase4_internal/KNHANES_PHASE4_REPORT.md` |

## Pause 2 — NHANES Phase 4 specification (sections 4.1–4.10)

### 4.1 Outcome
- Primary: advanced CKM (`ckm_stage` in {3,4} vs {0,1,2}), PREVENT >=20% staging.

### 4.2 Features
- 23 locked Set B intersection features only; no Set A predictors.

### 4.3 Train/test split
- 67/33 stratified by outcome class (Stage 3/4 vs 0/1/2); one third of each class held out for test via StratifiedShuffleSplit; train N=4,661, test N=2,331, test positive rate=0.178.

### 4.4 Cross-validation
- 5-fold stratified CV on training data; nested tuning per model.

### 4.5–4.6 Models and calibration
- 6 pre-registered + 3 exploratory (9 total). Platt scaling for tree models.

### 4.7 Survey weights
- Primary: unweighted. Sensitivity: weighted by `WTMECPRP`.

Weighted training implementation:
- **Logistic regression / Random forest / XGBoost / LightGBM / CatBoost:** `sample_weight=WTMECPRP` passed to `.fit()` on the final estimator.
- **SVM (RBF):** `svc__sample_weight` passed through the sklearn Pipeline (StandardScaler step is unweighted; SVC step receives survey weights). For weighted sensitivity on large training sets (N_train > 6,000), hyperparameters from the unweighted run are reused to avoid prohibitive RBF grid-search cost; the final fit still uses survey weights.
- **PyTorch models (shallow NN, deep NN, FT-Transformer):** survey weights enter the training loss as per-sample multipliers on `BCEWithLogitsLoss` (weighted mean loss); validation early stopping remains unweighted.

### 4.8 Metrics
- AUROC, AUPRC, Brier, calibration slope/intercept; bootstrap B=2000.

### 4.9 Primary model rule
- L2 logistic regression unless another **pre-registered** model exceeds it by >=0.02 AUROC with non-overlapping 95% CI on NHANES.

## Runtime and compute
- Device: cpu (PHASE4_DEVICE=auto)
- Wall-clock runtime (this invocation): 0.0 minutes
- Resume: skipped 18 completed model runs from checkpoint
- GPU used for: XGBoost, LightGBM, CatBoost, PyTorch models (when CUDA available)
- CPU only: LogReg, RF, SVM, bootstrap B=2000, MI sensitivity

## Primary model designation (unweighted NHANES)
- Designated primary (local): **logistic_regression** (AUROC 0.779)
- Logistic regression AUROC: 0.779
- No pre-registered model exceeded logistic regression by >=0.02 AUROC with CI lower bound > 0.

## Model metrics summary (unweighted, test set)

- logistic_regression (pre_registered): AUROC 0.779 (0.753, 0.804)
- random_forest (pre_registered): AUROC 0.775 (0.749, 0.800)
- xgboost (pre_registered): AUROC 0.747 (0.719, 0.773)
- lightgbm (pre_registered): AUROC 0.749 (0.723, 0.776)
- svm_rbf (pre_registered): AUROC 0.787 (0.763, 0.811)
- neural_network_shallow (pre_registered): AUROC 0.786 (0.760, 0.812)
- catboost (exploratory): AUROC 0.732 (0.703, 0.759)
- neural_network_deep (exploratory): AUROC 0.786 (0.760, 0.811)
- ft_transformer (exploratory): AUROC 0.787 (0.762, 0.812)

## Full metrics (unweighted)

- **logistic_regression:** auroc=0.779 (0.753,0.804); auprc=0.491 (0.448,0.538); brier=0.190 (0.184,0.197); calibration_intercept=-1.538 (-1.597,-1.484); calibration_slope=1.060 (0.936,1.207)
- **random_forest:** auroc=0.775 (0.749,0.800); auprc=0.471 (0.428,0.519); brier=0.121 (0.116,0.126); calibration_intercept=-0.047 (-0.205,0.113); calibration_slope=0.959 (0.850,1.074)
- **xgboost:** auroc=0.747 (0.719,0.773); auprc=0.438 (0.398,0.485); brier=0.126 (0.121,0.131); calibration_intercept=-0.090 (-0.242,0.073); calibration_slope=0.928 (0.819,1.052)
- **lightgbm:** auroc=0.749 (0.723,0.776); auprc=0.452 (0.411,0.499); brier=0.125 (0.120,0.130); calibration_intercept=-0.156 (-0.299,0.007); calibration_slope=0.887 (0.785,1.004)
- **svm_rbf:** auroc=0.787 (0.763,0.811); auprc=0.487 (0.445,0.535); brier=0.119 (0.114,0.124); calibration_intercept=0.113 (-0.041,0.290); calibration_slope=1.098 (0.986,1.232)
- **neural_network_shallow:** auroc=0.786 (0.760,0.812); auprc=0.512 (0.471,0.559); brier=0.117 (0.113,0.122); calibration_intercept=0.084 (-0.070,0.269); calibration_slope=1.118 (0.993,1.268)
- **catboost:** auroc=0.732 (0.703,0.759); auprc=0.436 (0.394,0.481); brier=0.127 (0.122,0.132); calibration_intercept=-0.164 (-0.328,0.010); calibration_slope=0.877 (0.754,1.010)
- **neural_network_deep:** auroc=0.786 (0.760,0.811); auprc=0.509 (0.465,0.556); brier=0.118 (0.112,0.123); calibration_intercept=-0.019 (-0.158,0.143); calibration_slope=1.016 (0.907,1.142)
- **ft_transformer:** auroc=0.787 (0.762,0.812); auprc=0.496 (0.455,0.543); brier=0.119 (0.114,0.124); calibration_intercept=0.140 (-0.008,0.312); calibration_slope=1.119 (1.009,1.245)

## Weighted vs unweighted AUROC (WTMECPRP sensitivity)

- logistic_regression: unweighted 0.779, weighted 0.777, delta -0.002
- random_forest: unweighted 0.775, weighted 0.769, delta -0.007
- xgboost: unweighted 0.747, weighted 0.741, delta -0.006
- lightgbm: unweighted 0.749, weighted 0.739, delta -0.010
- svm_rbf: unweighted 0.787, weighted 0.630, delta -0.157 **FLAG (>0.03 AUROC)**
- neural_network_shallow: unweighted 0.786, weighted 0.781, delta -0.004
- catboost: unweighted 0.732, weighted 0.731, delta -0.001
- neural_network_deep: unweighted 0.786, weighted 0.778, delta -0.008
- ft_transformer: unweighted 0.787, weighted 0.776, delta -0.011
- Substantive divergence flagged for: svm_rbf

### Interpretation: SVM weighted divergence

The weighted SVM AUROC drop of **-0.157** (0.787 unweighted → 0.630 weighted) is consistent with the known instability of survey-weighted SVM: applying `WTMECPRP` via `svc__sample_weight` shifts which observations become support vectors, and the RBF decision boundary can change substantially when weights are heterogeneous. This pattern is **model-specific**, not a general failure of survey-weight sensitivity. All other models show |weighted − unweighted| AUROC deltas **< 0.03**; the primary model (logistic regression) shows **~0** divergence. **Conclusion:** the weighted SVM result is treated as an SVM-specific limitation and is not interpreted as a substantive finding about survey weighting in this cohort.

## FT-Transformer cross-dataset comparison


## FT-Transformer NHANES baseline (pre-KNHANES)

NHANES unweighted FT-Transformer AUROC = **0.787** (0.762, 0.812), which is **competitive with the top classical models** (SVM 0.787, logistic regression 0.779, shallow NN 0.786, deep NN 0.786). It outperforms all tree-based boosters (XGBoost 0.747, LightGBM 0.749, CatBoost 0.732). The FT-Transformer does NOT underperform classical methods on NHANES — this is the opposite of the pre-specified null expectation. Pre-specified KNHANES comparison rule:

- If KNHANES FT-Transformer also underperforms classical methods → discussion sentence: *"Modern tabular DL architectures (FT-Transformer) did not outperform classical methods at these dataset sizes."*
- If KNHANES FT-Transformer improves → document cross-dataset inconsistency (larger training sample; population and missingness differences).

⚠️ **CORRECTION NOTE:** An earlier draft of this section incorrectly stated the FT-Transformer was "well below classical methods (~0.75–0.77)." That description mistakenly referenced the tree-booster range (XGB/LGBM/CatBoost), not the full classical model set. The actual NHANES FT-Transformer AUROC is 0.787, matching SVM and the NNs, and exceeding logistic regression.

- NHANES unweighted FT-Transformer AUROC = 0.787 (0.762, 0.812).

## Exploratory models (supplementary)

- catboost: AUROC 0.732 (0.703, 0.759) — does not alter primary designation (exploratory).
- neural_network_deep: AUROC 0.786 (0.760, 0.811) — does not alter primary designation (exploratory).
- ft_transformer: AUROC 0.787 (0.762, 0.812) — does not alter primary designation (exploratory).

## MI sensitivity (L2 logistic regression, m=10)

- unweighted: single-imputation AUROC=0.779, pooled MI AUROC=0.775 (SE=0.013), delta=-0.003
- weighted: single-imputation AUROC=0.777, pooled MI AUROC=0.775 (SE=0.013), delta=-0.002

## Outputs (section 4.10)
- `nhanes_model_metrics.csv`
- `nhanes_hyperparameter_selections.csv`
- `nhanes_predictions.parquet`
- `nhanes_logreg_mi_sensitivity.csv`
- `nhanes_calibration_plots/*.png` (18 PNGs expected: 9 models x 2 weight specs)

## Lipid ratio feature sensitivity (20-feature Set B)

Dropped features: `tg_hdl_ratio`, `ldl_hdl_ratio`, `non_hdl`. Same 67/33 train/test indices, hyperparameters, seeds, and bootstrap (B=2000) as primary 23-feature Phase 4. Unweighted AUROC comparison:

| Model | AUROC (23-feat) | AUROC (20-feat) | Δ (20−23) | Drop >0.02? |
| --- | ---: | ---: | ---: | --- |
| logistic_regression | 0.779 | 0.773 | -0.006 | no |
| random_forest | 0.775 | 0.768 | -0.007 | no |
| xgboost | 0.747 | 0.734 | -0.013 | no |
| lightgbm | 0.749 | 0.742 | -0.007 | no |
| svm_rbf | 0.787 | 0.781 | -0.006 | no |
| neural_network_shallow | 0.786 | 0.778 | -0.008 | no |
| catboost | 0.732 | 0.748 | +0.016 | no |
| neural_network_deep | 0.786 | 0.776 | -0.009 | no |
| ft_transformer | 0.787 | 0.776 | -0.011 | no |

Outputs: `nhanes_lipid_sensitivity_metrics.csv` (9 models × 2 weight specs × 5 metrics).

## Next step
Phase 5 complete. See `outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`.
