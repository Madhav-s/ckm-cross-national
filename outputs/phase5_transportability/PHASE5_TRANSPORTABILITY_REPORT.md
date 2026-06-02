# Phase 5 — Cross-national transportability

Study anchor: **NHANES** (US). Primary model: **L2 logistic regression** (unweighted). Weighted SVM excluded from cross-national comparison per `manuscript/methods_notes.md`.

## Scenarios

| Scenario | Train | Test | Role |
| --- | --- | --- | --- |
| `nhanes_internal` | NHANES train | NHANES test | Source-cohort internal validation |
| `nhanes_to_knhanes` | NHANES train | KNHANES test | **Primary transportability** |
| `knhanes_to_nhanes` | KNHANES train | NHANES test | Reverse transport (supplementary) |
| `nhanes_internal_phase4` | — | — | Phase 4 reference (same as internal) |
| `knhanes_internal_phase4` | — | — | KNHANES Phase 4 internal reference |

Imputation: median/mode fit on **source training fold only**, applied to target test. Hyperparameters: unweighted Phase 4 selections. Bootstrap B=2000.

## Primary model — logistic regression AUROC

| Scenario | AUROC | 95% CI |
| --- | ---: | --- |
| KNHANES internal (Phase 4 reference) | 0.827 | (0.812, 0.843) |
| KNHANES train -> NHANES test (reverse transport) | 0.740 | (0.711, 0.766) |
| NHANES train -> NHANES test | 0.779 | (0.753, 0.802) |
| NHANES internal (Phase 4 reference) | 0.779 | (0.753, 0.804) |
| NHANES train -> KNHANES test (transportability) | 0.763 | (0.744, 0.782) |

**Transport degradation (NHANES internal - NHANES to KNHANES):** +0.015 AUROC.

## All models — AUROC by scenario (unweighted)

| Model | nhanes_internal | nhanes_to_knhanes | knhanes_internal_phase4 | knhanes_to_nhanes |
| --- | ---: | ---: | ---: | ---: |
| logistic_regression | 0.779 | 0.763 | 0.827 | 0.740 |
| random_forest | 0.773 | 0.754 | 0.825 | 0.730 |
| xgboost | 0.747 | 0.741 | 0.818 | 0.734 |
| lightgbm | 0.753 | 0.737 | 0.827 | 0.734 |
| svm_rbf | 0.787 | 0.778 | 0.833 | 0.745 |
| neural_network_shallow | 0.783 | 0.781 | 0.836 | 0.756 |
| catboost | 0.748 | 0.727 | 0.823 | 0.735 |
| neural_network_deep | 0.780 | 0.779 | 0.835 | 0.753 |
| ft_transformer | 0.784 | 0.755 | 0.740 | 0.710 |

## Outputs
- `cross_cohort_metrics.csv` — all scenarios × models × metrics
- `transportability_auroc_summary.csv` — AUROC pivot table
- `PHASE5_TRANSPORTABILITY_REPORT.md`

## Status
Phase 5 complete. Lipid-ratio sensitivity and Phase 4 internal validation prerequisites satisfied.