# Experiment 1: Cluster sampling (30 PSUs)

## Masked-design caveat

NHANES 2017–Mar2020 uses a **masked variance design** with **49 unique (stratum, PSU) pairs**
in the training set (3 masked PSU codes overall; see `outputs/ckd_cvd/design_variables_audit.md`).
The algorithm targeted 30 pairs and selected **30 of 49**.
Training N = 2771 vs primary 4661.

## Results (test set unchanged, n=2331)

| Metric | Value | Delta vs primary |
|--------|-------|------------------|
| F1 | 0.489 | -0.024 |
| AUROC | 0.810 | +0.009 |
| Sensitivity | 0.382 | — |
| Specificity | 0.973 | — |

## Interpretation

F1 change -0.024 (within 0.05) — modest drop when training on 30/49 (stratum, PSU) pairs; signal largely patient-level.

Primary reference F1 = 0.514.
