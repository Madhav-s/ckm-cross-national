# Split robustness — reversed 33% train / 67% test
**Sensitivity analysis only.** Primary 67/33 cohort-level splits and all headline results are unchanged.
## Pre-commitment
This analysis is reported **regardless of outcome direction** per pre-commitment to avoid selective reporting.
## Design note
- **Primary:** one split per cohort (~67% train) from Phase 4; same train/test rows for all outcomes.
- **This experiment:** new split **per (cohort, outcome)** with exactly **1/3 train, 2/3 test** per class (`random_state=42`).
- Test data never used for imputation, tuning, threshold selection, or CV.

## Split verification
- **knhanes / ckd_lab:** train n=5672 (0.333), test n=11347, prevalence train=0.1012 test=0.1013 (`outputs/ckd_cvd/split_robustness/split_indices_knhanes_ckd_lab.csv`)
- **knhanes / cvd:** train n=5672 (0.333), test n=11347, prevalence train=0.0499 test=0.0500 (`outputs/ckd_cvd/split_robustness/split_indices_knhanes_cvd.csv`)
- **knhanes / stage4_ckm:** train n=5673 (0.333), test n=11346, prevalence train=0.0524 test=0.0524 (`outputs/ckd_cvd/split_robustness/split_indices_knhanes_stage4_ckm.csv`)
- **nhanes / ckd_lab:** train n=2330 (0.333), test n=4662, prevalence train=0.1815 test=0.1815 (`outputs/ckd_cvd/split_robustness/split_indices_nhanes_ckd_lab.csv`)
- **nhanes / cvd:** train n=2330 (0.333), test n=4662, prevalence train=0.1210 test=0.1210 (`outputs/ckd_cvd/split_robustness/split_indices_nhanes_cvd.csv`)
- **nhanes / stage4_ckm:** train n=2330 (0.333), test n=4662, prevalence train=0.1245 test=0.1244 (`outputs/ckd_cvd/split_robustness/split_indices_nhanes_stage4_ckm.csv`)

## Primary vs reversed — AUROC / F1 deltas
`delta_auroc = primary_auroc - reversed_auroc` (positive ⇒ primary 67/33 split better).
- Cells with |ΔAUROC| > 0.03: **6** / 36 (`outputs/ckd_cvd/split_robustness/split_comparison.csv`)
- **unweighted:** median ΔAUROC=+0.0037, mean ΔAUROC=+0.0048
- **weighted:** median ΔAUROC=+0.0195, mean ΔAUROC=+0.0229

### Largest |ΔAUROC| (top 5)
- nhanes ckd_lab logistic_regression (weighted): primary=0.7950, reversed=0.7103, Δ=+0.0847
- nhanes ckd_lab xgboost (weighted): primary=0.7872, reversed=0.7082, Δ=+0.0790
- nhanes ckd_lab random_forest (weighted): primary=0.8053, reversed=0.7461, Δ=+0.0593
- nhanes stage4_ckm xgboost (weighted): primary=0.8113, reversed=0.7658, Δ=+0.0455
- knhanes cvd xgboost (weighted): primary=0.8496, reversed=0.8143, Δ=+0.0353

## Cross-national transport (LR)
- NHANES->KNHANES ckd_lab (unweighted): primary=0.8080, reversed=0.8025, Δ=+0.0055
- NHANES->KNHANES ckd_lab (weighted): primary=0.8080, reversed=0.7912, Δ=+0.0168
- NHANES->KNHANES cvd (unweighted): primary=0.8744, reversed=0.8296, Δ=+0.0448
- NHANES->KNHANES cvd (weighted): primary=0.8744, reversed=0.8365, Δ=+0.0379
- NHANES->KNHANES stage4_ckm (unweighted): primary=0.8763, reversed=0.8270, Δ=+0.0493
- NHANES->KNHANES stage4_ckm (weighted): primary=0.8763, reversed=0.8511, Δ=+0.0253
- KNHANES->NHANES ckd_lab (unweighted): primary=0.7818, reversed=0.7393, Δ=+0.0425
- KNHANES->NHANES ckd_lab (weighted): primary=0.7818, reversed=0.6033, Δ=+0.1784
- KNHANES->NHANES cvd (unweighted): primary=0.7996, reversed=0.7531, Δ=+0.0465
- KNHANES->NHANES cvd (weighted): primary=0.7996, reversed=0.8109, Δ=-0.0113
- KNHANES->NHANES stage4_ckm (unweighted): primary=0.8037, reversed=0.7605, Δ=+0.0432
- KNHANES->NHANES stage4_ckm (weighted): primary=0.8037, reversed=0.7700, Δ=+0.0337

## Learning curves (10% holdout, LR)
Holdout is disjoint from every training subset. Source: `outputs/ckd_cvd/split_robustness/learning_curve_data.csv`.
- **knhanes ckd_lab:** AUROC@~33% train=0.8189, @~67%=0.8238, @~90%=0.8255 — plateau suggests limited gain from more data
- **knhanes cvd:** AUROC@~33% train=0.8376, @~67%=0.8363, @~90%=0.8393 — plateau suggests limited gain from more data
- **knhanes stage4_ckm:** AUROC@~33% train=0.8617, @~67%=0.8590, @~90%=0.8597 — plateau suggests limited gain from more data
- **nhanes ckd_lab:** AUROC@~33% train=0.7904, @~67%=0.7918, @~90%=0.7919 — plateau suggests limited gain from more data
- **nhanes cvd:** AUROC@~33% train=0.8326, @~67%=0.8282, @~90%=0.8288 — plateau suggests limited gain from more data
- **nhanes stage4_ckm:** AUROC@~33% train=0.8242, @~67%=0.8240, @~90%=0.8260 — plateau suggests limited gain from more data

## Interpretation guide
Most cells show |ΔAUROC| ≤ 0.03: performance is relatively **stable** when training size is halved — supports the view that **feature/signal quality**, not raw N alone, limits gains (consistent with Part 5: tree models did not beat LR by ≥0.03 F1).
