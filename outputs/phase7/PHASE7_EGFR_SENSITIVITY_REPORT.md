# Phase 7 eGFR Equation Sensitivity Report

Primary CKM staging uses **CKD-EPI 2021** (race-free). Sensitivity:
**CKD-EPI 2009** (NHB multiplier when NHANES `ridreth3 == 4`; none on KNHANES)
and **4-variable MDRD** (IDMS coefficients).

KDIGO category and CKM stage were re-derived per equation; primary unweighted
logistic regression was refit on unchanged Phase 4 splits.

## NHANES
- **ckd_epi_2021:** AUROC 0.779 (Δ vs 2021 +0.000); advanced CKM 17.9% (Δ +0.00 pp).
- **ckd_epi_2009:** AUROC 0.778 (Δ vs 2021 -0.001); advanced CKM 17.8% (Δ -0.01 pp).
- **mdrd:** AUROC 0.778 (Δ vs 2021 -0.001); advanced CKM 17.9% (Δ +0.00 pp).
- Max |ΔAUROC|: **0.001**.

## KNHANES
- **ckd_epi_2021:** AUROC 0.827 (Δ vs 2021 +0.000); advanced CKM 11.6% (Δ +0.00 pp).
- **ckd_epi_2009:** AUROC 0.829 (Δ vs 2021 +0.001); advanced CKM 11.6% (Δ +0.05 pp).
- **mdrd:** AUROC 0.828 (Δ vs 2021 +0.001); advanced CKM 11.6% (Δ +0.05 pp).
- Max |ΔAUROC|: **0.001**.

