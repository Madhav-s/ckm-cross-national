# Forward Plan v2 — Implementation Summary

## Completed

- **Governance:** `PROTOCOL_V2.md`, `manuscript/preregistration_v2_ordinal_transport.md`, baseline snapshot under `baseline_snapshot/`
- **Codebook gates:** `codebook_gates.csv` (hsCRP/insulin NHANES files not on disk; KNHANES has `HE_insulin`)
- **Outcomes:** `lab_suggestive_ckd`, `cvd_harmonized_3item`, `stage4_ndumele` in `outcome_definitions.py`; `leakage_audit.csv`
- **Features:** KNHANES re-harmonized with v2 columns (`homa_ir`, BP SD, med proxies); NHANES partial v2 via `enrich_processed.py`
- **Set B v2 lock:** 21 cross-national features (`set_b_v2_intersection_final.csv`) — excludes NHANES-only uric_acid/mcv/mch/mchc
- **Models:** Ordinal (LR + LightGBM + XGBoost), binary secondary, transport, Platt calibration, DCA, PSU bootstrap
- **Manuscript tables:** `manuscript_tables/table1_ordinal_discrimination.csv` through `table4_calibration.csv` (F1 in `table_s1_f1_supplementary.csv` only)
- **NDI/causal scaffolds:** `outputs/forward_v2/ndi/NDI_README.md`, `outputs/forward_v2/causal/knhanes_treatment_by_ckm_stage.csv`

## Headline results (test set)

| Cohort | Outcome | AUROC | AUPRC | Prevalence (AUPRC baseline) |
|--------|---------|-------|-------|----------------------------|
| NHANES | cvd_harmonized_3item | 0.73 | 0.22 | 0.09 |
| KNHANES | cvd_harmonized_3item | 0.79 | 0.19 | 0.05 |
| KNHANES | Ordinal QWK (XGBoost) | 0.53 | — | ±1-stage acc 0.89 |

Transport ΔAUROC for harmonized CVD is within ±0.11 (KNHANES→NHANES larger drop — document calibration shift).

## Next steps (data-dependent)

1. Download NHANES `P_HSCRP`, `P_INS`, `P_RXQ_RX`, `P_LUX` and re-run `nhanes_harmonize.py`
2. Acquire NDI LMF → `merge_mortality.py` → Cox + RAS CATE

## Run command

```bash
python scripts/11_forward_v2/run_all_v2.py
```
