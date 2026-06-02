# Phase 6 Manuscript Analyses Report

Summarizes official manuscript analyses (Blocks 1-6). Private exploration
(Blocks 7-8) is referenced for discussion only — not for manuscript inclusion.

**Pause gate:** Phase 6 official analyses complete. Phase 7 eGFR sensitivity complete (`outputs/phase7/`). Review before manuscript drafting.

## Block 1 — Threshold operating characteristics
- **NHANES:** 9 model-threshold rows; best F1 at Youden: logistic_regression (0.482). Confusion matrices: `confusion_matrices/` (58 PNGs total including cross-national logreg).
- **KNHANES:** 9 model-threshold rows; best F1 at Youden: logistic_regression (0.419). Confusion matrices: `confusion_matrices/` (58 PNGs total including cross-national logreg).

## Block 2 — Decision curve analysis
- Primary logistic regression, 4 scenarios, thresholds 0.05–0.50 (step 0.025).
- Outputs: `decision_curve_analysis.csv`, plots in `dca_plots/`.

## Block 3 — Misclassification profiles (logreg, Youden threshold)
- **NHANES:** FP n=690, FN n=94.
- **KNHANES:** FP n=1424, FN n=130.

## Block 4 — Class imbalance
- Logreg/SVM/boosted trees already use balanced class weighting (see `class_imbalance_handling.csv`).
- neural_network_deep: ΔAUROC (balanced BCE vs primary) = -0.0021.
- neural_network_shallow: ΔAUROC (balanced BCE vs primary) = -0.0045.
- ft_transformer: ΔAUROC (balanced BCE vs primary) = +0.0020.

## Block 5 — Stricter Stage 4 (dx AND antihypertensive OR lipid-lowering)
- **NHANES:** Stage 4 846 → 653 (77.2% overlap); logreg AUROC under stricter staging: 0.785.
- **KNHANES:** Stage 4 850 → 593 (69.8% overlap); logreg AUROC under stricter staging: 0.824.

## Block 6 — Pre-COVID KNHANES (2019 only, resplit)
- N=6024 (train 4016, test 2008); AUROC 0.831 vs full KNHANES 0.827 (Δ +0.004).

## Explicit flags (manuscript review)
### Threshold sensitivity (|F1 − AUROC| > 0.10 at Youden)
- nhanes logistic_regression: |F1-Youden − AUROC| = 0.296
- nhanes random_forest: |F1-Youden − AUROC| = 0.492
- nhanes xgboost: |F1-Youden − AUROC| = 0.500
- nhanes lightgbm: |F1-Youden − AUROC| = 0.507
- nhanes svm_rbf: |F1-Youden − AUROC| = 0.484
- nhanes neural_network_shallow: |F1-Youden − AUROC| = 0.476
- nhanes catboost: |F1-Youden − AUROC| = 0.483
- nhanes neural_network_deep: |F1-Youden − AUROC| = 0.447
- nhanes ft_transformer: |F1-Youden − AUROC| = 0.514
- knhanes logistic_regression: |F1-Youden − AUROC| = 0.408
- knhanes random_forest: |F1-Youden − AUROC| = 0.676
- knhanes xgboost: |F1-Youden − AUROC| = 0.705
- knhanes lightgbm: |F1-Youden − AUROC| = 0.702
- knhanes svm_rbf: |F1-Youden − AUROC| = 0.644
- knhanes neural_network_shallow: |F1-Youden − AUROC| = 0.705
- knhanes catboost: |F1-Youden − AUROC| = 0.702
- knhanes neural_network_deep: |F1-Youden − AUROC| = 0.622
- knhanes ft_transformer: |F1-Youden − AUROC| = 0.605
### Rank divergence (F1 vs AUROC)
- nhanes: F1-Youden rank order differs from AUROC rank (AUROC top: ft_transformer; F1 top: logistic_regression).
- knhanes: F1-Youden rank order differs from AUROC rank (AUROC top: neural_network_shallow; F1 top: logistic_regression).
### Private models vs logreg (≥0.02 AUROC; discussion only)
- No private model beat primary logreg by ≥0.02 AUROC.
### Feature addition sensitivity (≥0.02 AUROC; discussion only)
- No eligible cross-cohort features (hs-CRP, insulin, FH, cystatin C, ApoB not harmonized).
## Phase 7 eGFR sensitivity (post–Phase 6)
- See `outputs\phase7\PHASE7_EGFR_SENSITIVITY_REPORT.md` (max |ΔAUROC| ≤0.001 both cohorts).


## Private exploration outputs
- Models: `outputs/private_exploration/additional_models_metrics.csv`
- Feature audit: `outputs/private_exploration/additional_features_audit.csv`
- Notes: `ADDITIONAL_MODELS_NOTES.md`
