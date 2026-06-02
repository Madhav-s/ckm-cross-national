# F1 Improvement Summary (CKD/CVD)

Focused optimization pass using saved predictions, F1-optimal thresholds,
balanced MLP refit, tree comparison, interaction LR, and SMOTE LR.

## Results table

| outcome    | cohort   |   baseline_lr_f1_youden |   lr_f1_optimal |   best_f1 | best_method             |   delta_vs_baseline_youden | flags                      |
|:-----------|:---------|------------------------:|----------------:|----------:|:------------------------|---------------------------:|:---------------------------|
| CKD-lab    | NHANES   |                0.517117 |        0.513834 |  0.527054 | interaction_lr          |                 0.00993699 |                            |
| CKD-lab    | KNHANES  |                0.336014 |        0.443071 |  0.443071 | lr_f1_optimal_threshold |                 0.107058   | f1_optimal_beats_youden_lr |
| CVD        | NHANES   |                0.403285 |        0.431604 |  0.439698 | interaction_lr          |                 0.0364138  | f1_optimal_beats_youden_lr |
| CVD        | KNHANES  |                0.225061 |        0.268015 |  0.287898 | balanced_mlp            |                 0.0628367  | f1_optimal_beats_youden_lr |
| Stage4_CKM | NHANES   |                0.3906   |        0.423888 |  0.431322 | balanced_mlp            |                 0.0407225  | f1_optimal_beats_youden_lr |
| Stage4_CKM | KNHANES  |                0.227455 |        0.256    |  0.265276 | balanced_mlp            |                 0.0378208  | f1_optimal_beats_youden_lr |

## Interpretation

- **F1-optimal vs Youden (LR):** 5/6 outcome×cohort cells improved with train F1-optimal thresholding.
- **Balanced MLP:** 0 cells with ≥0.03 F1 gain over primary MLP at F1-optimal. Primary LR/RF already use sklearn `class_weight='balanced'`.
- **Trees vs LR:** 0 cells where XGB/LGBM beat LR F1-optimal by ≥0.03 (feature importance PNGs in `feature_importance/` when triggered).
- **Interaction LR:** 4/6 cells improved F1 vs baseline LR.
- **SMOTE LR:** 0/6 cells improved F1 vs baseline LR.

- **Survey-weighted F1** is often lower than unweighted; threshold optimization uses separate specs per weight type.

## Output files
- `f1_optimal_thresholds.csv` — cached optimal thresholds
- `class_balance_comparison.csv`
- `tree_vs_lr_comparison.csv`
- `interaction_lr_results.csv`
- `smote_results.csv`
- Appended `f1_optimal` rows in `threshold_metrics_*.csv`