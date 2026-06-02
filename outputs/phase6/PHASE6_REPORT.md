# Phase 6 report

## Cross-national calibration (NHANES-trained logistic regression)

Advanced CKM outcome (Stage 3/4 vs 0/1/2). Imputation fit on NHANES train only.

| Scenario | AUROC | Calibration intercept | Calibration slope |
| --- | ---: | ---: | ---: |
| nhanes_internal | 0.779 | -1.538 | 1.057 |
| knhanes_transport | 0.763 | -2.150 | 0.981 |
| knhanes_transport_platt_on_knhanes_train | 0.763 | 0.104 | 1.038 |

Calibration plots: `outputs/phase6/calibration_plots/`.

## Stage 2 secondary outcome (Stage 2 vs all other stages)

| Cohort | AUROC | 95% CI | Test N (Stage 2) |
| --- | ---: | --- | ---: |
| nhanes_internal | 0.630 | (0.607, 0.653) | 1170 |
| knhanes_internal | 0.746 | (0.733, 0.758) | 3202 |
