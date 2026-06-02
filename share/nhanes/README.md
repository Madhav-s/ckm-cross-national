# NHANES Processed Dataset (CKM Cross-National Study)

## Project

**The Cardiorenal-Metabolic Risk Phenotype Across Populations: A Cross-National
Machine Learning Analysis of Cardiovascular Disease and Chronic Kidney Disease
Staging in US (NHANES) and Korean (KNHANES) Adults.**

This bundle contains the harmonized US (NHANES) half of the cross-national CKM
study dataset. The Korean (KNHANES) half is being prepared in a separate
pipeline branch and is not included in this share.

## Source data

- **Cycle:** NHANES 2017-March 2020 pre-pandemic continuous release (the `P_`
  prefixed SAS XPT files at
  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/).
- **Acquisition:** programmatic HTTPS download with per-file SHA-256
  verification (`scripts/01_nhanes_acquisition/download_nhanes.py`).
- **Survey weights kept on every row:** `WTMECPRP` (primary; MEC examined
  participants under the pre-pandemic adjustment) and `WTINTPRP`
  (interview-only). Variance design columns `SDMVSTRA` and `SDMVPSU` are also
  emitted.

## Eligibility (applied in order; CONSORT counts in `nhanes_flow.csv`)

1. All NHANES P_ participants
2. Age >= 20 years (RIDAGEYR)
3. Not pregnant (RIDEXPRG != 1)
4. Not on dialysis in past 12 months (KIQ025 != 1)
5. All five staging domains have at least one non-missing component:
   BMI/waist, BP, glucose/HbA1c, lipids, creatinine.

Resulting analytic sample: **6,992 participants x 71 columns**.

## Variables

Variables are tagged as Set A (stage-defining), Set B (non-stage-defining /
modeling), or Survey design. Set A and Set B are kept logically separated per
the pre-registered protocol.

| Variable | Set | Description | Unit |
| --- | --- | --- | --- |
| `SEQN` | Survey design | NHANES participant identifier |  |
| `WTMECPRP` | Survey design | Pre-pandemic MEC examination weight; primary analytic weight |  |
| `WTINTPRP` | Survey design | Pre-pandemic interview weight |  |
| `SDMVSTRA` | Survey design | Masked variance stratum |  |
| `SDMVPSU` | Survey design | Masked variance PSU |  |
| `age` | Set A | Age at survey | years |
| `sex` | Set A | Sex (0=female, 1=male) | binary |
| `is_asian` | Set A | 1 if RIDRETH3 == 6 (Non-Hispanic Asian), else 0 | binary |
| `ridreth3` | Set A | NHANES RIDRETH3 race/ethnicity code (1-7) | categorical |
| `bmi` | Set A | Body mass index | kg/m^2 |
| `waist` | Set A | Waist circumference | cm |
| `sbp_mean` | Set A | Mean systolic BP using drop-first-of-3 rule on BPXOSY1-3 | mmHg |
| `dbp_mean` | Set A | Mean diastolic BP using drop-first-of-3 rule on BPXODI1-3 | mmHg |
| `bp_rule_used` | Set A | Per-row BP averaging rule applied | categorical |
| `total_cholesterol` | Set A | Total cholesterol (LBXTC) | mg/dL |
| `hdl` | Set A | HDL cholesterol (LBDHDD) | mg/dL |
| `triglycerides` | Set A | Fasting triglycerides (LBXTR; fasting subsample only) | mg/dL |
| `ldl_martin_hopkins` | Set A | LDL via Martin-Hopkins 180-cell adjustable factor | mg/dL |
| `fasting_glucose` | Set A | Fasting plasma glucose (LBXGLU; fasting subsample only) | mg/dL |
| `hba1c` | Set A | Glycohemoglobin (LBXGH) | % |
| `serum_creatinine` | Set A | Serum creatinine (LBXSCR) | mg/dL |
| `egfr_ckd_epi_2021` | Set A | eGFR via CKD-EPI 2021 race-free creatinine equation | mL/min/1.73 m^2 |
| `urine_albumin` | Set A | Urine albumin (URXUMA) | mg/L |
| `urine_creatinine` | Set A | Urine creatinine (URXUCR) | mg/dL |
| `uacr` | Set A | Urine albumin/creatinine ratio | mg/g |
| `kdigo_category` | Set A | KDIGO 2024 heat-map risk category | low/moderate/high/very high |
| `smoking_current` | Set A | 1 if current smoker (every/some days), else 0 | binary |
| `smoking_status` | Set A | Three-level smoking status | never/former/current |
| `has_diabetes` | Set A | Composite diabetes flag (self-report, HbA1c, FG, or meds) | binary |
| `has_hypertension` | Set A | Composite hypertension flag (self-report, BP, or meds) | binary |
| `on_antihypertensive` | Set A | Antihypertensive medication use with NHANES skip-pattern recode | binary |
| `on_lipid_lowering` | Set A | Lipid-lowering medication use with skip-pattern recode using BPQ080/090D/100D | binary |
| `on_glucose_lowering` | Set A | Insulin or oral hypoglycemic use with skip-pattern recode | binary |
| `self_reported_mi` | Set A | Self-reported heart attack (MCQ160E) | binary |
| `self_reported_angina` | Set A | Self-reported angina (MCQ160D) | binary |
| `self_reported_stroke` | Set A | Self-reported stroke (MCQ160F) | binary |
| `self_reported_chd` | Set A | Self-reported coronary heart disease (MCQ160C) | binary |
| `self_reported_hf` | Set A | Self-reported heart failure (MCQ160B) | binary |
| `prevent_10yr_total_cvd` | Set A | AHA PREVENT 10-year total CVD risk, base model | % |
| `ckm_stage` | Set A | Primary CKM stage (PREVENT >=20% Stage 3 threshold) | 0-4 |
| `ckm_stage_sensitivity_prevent10` | Set A | Sensitivity CKM stage (PREVENT >=10% Stage 3 threshold) | 0-4 |
| `bun` | Set B | Blood urea nitrogen (LBXSBU) | mg/dL |
| `bun_creatinine_ratio` | Set B | BUN / serum creatinine | unitless |
| `tg_hdl_ratio` | Set B | Triglycerides / HDL | unitless |
| `tc_hdl_ratio` | Set B | Total cholesterol / HDL | unitless |
| `ldl_hdl_ratio` | Set B | LDL (Martin-Hopkins) / HDL | unitless |
| `non_hdl` | Set B | Non-HDL cholesterol = TC - HDL | mg/dL |
| `alt` | Set B | Alanine aminotransferase (LBXSATSI) | U/L |
| `ast` | Set B | Aspartate aminotransferase (LBXSASSI) | U/L |
| `alp` | Set B | Alkaline phosphatase (LBXSAPSI) | U/L |
| `ggt` | Set B | Gamma-glutamyl transferase (LBXSGTSI) | U/L |
| `total_bilirubin` | Set B | Total bilirubin (LBXSTB) | mg/dL |
| `serum_albumin` | Set B | Serum albumin (LBXSAL) | g/dL |
| `total_protein` | Set B | Total protein (LBXSTP) | g/dL |
| `sodium` | Set B | Serum sodium (LBXSNASI) | mmol/L |
| `potassium` | Set B | Serum potassium (LBXSKSI) | mmol/L |
| `calcium` | Set B | Serum calcium (LBXSCA) | mg/dL |
| `phosphate` | Set B | Serum phosphate (LBXSPH) | mg/dL |
| `hemoglobin` | Set B | Hemoglobin (LBXHGB) | g/dL |
| `hematocrit` | Set B | Hematocrit (LBXHCT) | % |
| `rbc` | Set B | Red blood cell count (LBXRBCSI) | million cells/uL |
| `wbc` | Set B | White blood cell count (LBXWBCSI) | thousand cells/uL |
| `platelets` | Set B | Platelet count (LBXPLTSI) | thousand cells/uL |
| `neutrophils_pct` | Set B | Neutrophil percent (LBXNEPCT) | % |
| `lymphocytes_pct` | Set B | Lymphocyte percent (LBXLYPCT) | % |
| `alcohol_category` | Set B | Three-level alcohol category from ALQ121/130 | none/moderate/heavy |
| `pa_met_min_week` | Set B | Total MET-minutes/week from PAQ | MET-min/week |
| `pa_category` | Set B | AHA physical activity category | inactive/meets/exceeds |
| `education_2level` | Set B | Harmonized 2-level education | <=HS / college_plus |
| `indfmpir` | Set B | Family income to poverty ratio (INDFMPIR) | ratio |
| `income_quintile_harmonized` | Set B | Population-weighted income quintile within NHANES | 1-5 |

## Derived variable formulas

- **`ldl_martin_hopkins`** -- Martin et al. JAMA 2013 180-cell adjustable-factor
  table. LDL = TC - HDL - TG / factor.
- **`egfr_ckd_epi_2021`** -- Inker et al. NEJM 2021 race-free creatinine
  equation (kappa = 0.7/0.9, alpha = -0.241/-0.302, 0.9938^age, female 1.012).
- **`prevent_10yr_total_cvd`** -- AHA PREVENT 2024 base 10-year total CVD model
  (Khan et al. Circulation 2024). NaN for participants outside model-validated
  input ranges (see limitations below).
- **`kdigo_category`** -- KDIGO 2024 heat map combining eGFR category and
  albuminuria category into low / moderate / high / very high.
- **`ckm_stage`** -- Ndumele et al. Circulation 2023; Asian-specific BMI (>=23)
  and waist (>=80 F / >=90 M) thresholds applied to participants with
  `is_asian == 1`. Stage 3 primary threshold is PREVENT >=20%;
  `ckm_stage_sensitivity_prevent10` uses the >=10% sensitivity cut.

## Known limitations

- **Blood pressure substitution.** NHANES 2017-March 2020 uses automated
  oscillometric blood pressure (P_BPXO: BPXOSY1-3 / BPXODI1-3). The original
  protocol referenced auscultatory BPXSY1-4 / BPXDI1-4; those are absent in
  this cycle and the documented oscillometric variables were used with the
  same "drop first of 3" averaging rule. KNHANES VIII also uses automated
  oscillometric BP, so the cross-national comparison is measurement-mode-
  consistent. See `nhanes_codebook_substitutions.csv`.
- **Fasting subsample.** `triglycerides`, `fasting_glucose`,
  `ldl_martin_hopkins`, the TG/LDL ratios, and `prevent_10yr_total_cvd` are
  derived from NHANES's fasting subsample (about 50% of analytic rows).
  PREVENT-based Stage 3 classification and fasting-glucose-based prediabetes
  classification rely on the fasting subsample; equivalent restrictions apply
  to downstream analyses requiring those variables.
- **Education granularity.** NHANES DMDEDUC2 in the 2017-March 2020 cycle does
  not separate postgraduate from college-grad. The harmonized column is
  therefore two-level (`<=HS` vs `college_plus`); the originally planned
  3-level mapping is not achievable from these data.
- **Urban/rural unavailable.** NHANES public-use files do not reliably code
  participant-level urban/rural residence; the column is intentionally not
  emitted here. Cross-national comparisons involving urban/rural will be
  KNHANES-only.
- **PREVENT validated ranges.** `prevent_10yr_total_cvd` is NaN for
  participants outside age 30-79, BMI 18.5-39.9, eGFR 15-140, SBP 90-200, TC
  130-320, or HDL 20-100. The breakdown is reproducible in
  `nhanes_staging_diagnostics/prevent_missingness_breakdown_nhanes.csv`.
- **No imputation, modeling, or inferential statistics in this pipeline
  phase.** Multiple imputation and downstream modeling live in separate
  pipeline branches.

## Files in this bundle

- `nhanes_processed.parquet` -- canonical analytic dataset
- `nhanes_processed.csv` -- same data in portable CSV form
- `nhanes_data_dictionary.csv` -- per-variable metadata (NHANES portion of
  the joint dictionary)
- `nhanes_flow.csv` -- CONSORT-style sample exclusion counts
- `nhanes_missingness.csv` -- per-variable missingness audit
- `nhanes_range_violations.csv` -- logged but not-dropped outliers
- `nhanes_codebook_substitutions.csv` -- variables expected by the original
  protocol that required cycle-specific substitution (BP only)
- `nhanes_staging_diagnostics/` -- four investigator-requested diagnostics:
  Stage 1 composition, prediabetes-rule sensitivity, Stage 4 composition,
  PREVENT-missingness breakdown
- `reproducibility/` -- everything needed to re-derive the dataset from
  publicly available NHANES files

## Citations

- Ndumele CE et al. *Circulation* 2023 (CKM staging framework)
- Khan SS et al. *Circulation* 2024 (AHA PREVENT equations)
- Inker LA et al. *NEJM* 2021 (CKD-EPI 2021 race-free)
- Martin SS et al. *JAMA* 2013 (Martin-Hopkins LDL estimation)
- KDIGO 2024 CKD Evaluation and Management Guideline (heat map)

This dataset was derived entirely from publicly available NHANES files. The
full derivation script is included under `reproducibility/`.
