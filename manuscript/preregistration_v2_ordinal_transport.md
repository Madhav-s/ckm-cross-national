# Pre-registration V2: Ordinal CKM Stage Transportability (US ↔ Korea)

**Date:** 2026-05-30  
**Supersedes headline metrics only;** CKD/CVD amendment (`preregistration_amendment_ckd_cvd.md`) remains historical record.

## Locked decisions

| Item | Specification |
|------|----------------|
| Primary outcome | Ordinal `ckm_stage` 0–4 |
| Primary predictors | Set B (+ v2 intersection additions) |
| Primary models | Ordinal logistic (cumulative link), LightGBM multiclass, XGBoost multiclass |
| Transport CVD outcome | `cvd_harmonized_3item` only |
| CKD label | `lab_suggestive_ckd` (not "diagnosed CKD") |
| Split | 67/33 stratified on `ckm_stage`; new seeds in `seeds.yaml` |
| Bootstrap | B=2000; PSU-with-replacement for survey-weighted CIs |
| Calibration | Platt/isotonic fit on **train**; evaluate on test |
| Forbidden | SMOTE, F1-optimal test thresholds |

## Success criteria

- Ordinal QWK ≥ 0.60 (go); < 0.50 (pause — expand features)
- ±1-stage accuracy ≥ 0.85
- Transport ΔAUROC ≤ 0.05 vs internal (binary secondary)
- Calibration slope 0.85–1.15 after recalibration

## NHANES-only extensions (not cross-national claims)

- NDI-linked CVD mortality (1999–2018 cycles)
- Causal RAS-blocker CATE in stage 3–4 (pre-specified)
- P_LUX FibroScan, cystatin C (1999–2004)

## KNHANES limitations

- No cystatin C; no public NDI — descriptive treatment patterns only for causal layer
