# ECG label augmentation status (Fix v6.3.1)

## v6.3.0 gate outcome
- ECG data unavailable for NHANES 2017–March 2020 and KNHANES VIII public files.
- `ecg_subclinical_cvd` set to NaN for all participants; **not used as a predictor**.

## Label asymmetry (documented)
- **NHANES training/evaluation label (`ckm_stage_4class_ecg`):** kidney-only Option B
  (identical to v6.2 `ckm_stage_4class`) because ECG augmentation was skipped.
- **KNHANES transport evaluation label:** kidney-only Option B (unchanged from v6.2).
- No cross-cohort label asymmetry beyond the planned ECG-enriched-NHANES design; both
  cohorts use kidney-defined Stage 3 in this run.

## Stage 3 uplift from ECG
- NHANES test participants promoted from Option B stage 2 → stage 3 by ECG: **0**
- Required for full ECG gate: >= 50

## NHANES test merged class (stage 2+3)
- n = **1320** (gate >= 1200)
