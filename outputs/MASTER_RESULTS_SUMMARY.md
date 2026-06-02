# Master results inventory

**Total metric rows:** 21,091
**Source CSV files scanned:** 186
**Full long-form data:** `outputs/MASTER_RESULTS_MANIFEST.csv`

## Phases / pipelines

- `ckd_cvd`: 11,696 metric rows
- `master_results_confusion_summary.csv`: 6,500 metric rows
- `master_results_f1_summary.csv`: 1,336 metric rows
- `phase6`: 565 metric rows
- `phase4_internal`: 504 metric rows
- `phase5_transportability`: 270 metric rows
- `private_exploration`: 220 metric rows

## Metric types recorded

- `auprc`
- `auroc`
- `auroc_delta`
- `balanced_accuracy`
- `brier`
- `calibration_intercept`
- `calibration_slope`
- `dca_nb_0.10`
- `dca_nb_0.20`
- `dca_nb_0.30`
- `delta_auroc`
- `f1`
- `f1_youden`
- `npv`
- `ppv`
- `sensitivity`
- `specificity`

## Unique models

- `baseline`
- `bayesian_logistic_regression`
- `bilstm`
- `catboost`
- `ckd_augmented`
- `cnn_1d`
- `decision_tree`
- `delta_auroc_aug_minus_base`
- `direct_advanced_ckm`
- `direct_stage4`
- `direct_vs_or`
- `ft_transformer`
- `gru`
- `lightgbm`
- `logistic_regression`
- `lstm`
- `mlp_batchnorm`
- `nan`
- `neural_network_deep`
- `neural_network_shallow`
- `or_combined`
- `random_forest`
- `stacked_meta`
- `stacking_ensemble`
- `svm_rbf`
- `transformer_encoder`
- `xgboost`