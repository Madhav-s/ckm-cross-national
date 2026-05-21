# CKM Cross-National Data Pipeline

Data engineering pipeline for a cross-national epidemiology study applying the
AHA 2023 Cardiovascular-Kidney-Metabolic (CKM) syndrome staging framework to:

- **NHANES 2017-March 2020** (US, pre-pandemic continuous cycle)
- **KNHANES VIII (2019-2021)** (Korea, combined VIII-1, VIII-2, VIII-3)

This phase produces clean, harmonized analysis-ready datasets and a full audit
trail. **No modeling, imputation, balancing, or inferential statistics happen
here** - those steps live in separate downstream pipelines.

## Scope guardrails

- Set A (stage-defining) and Set B (modeling) features are kept logically
  separate in the output schema.
- Friedewald LDL is forbidden; Martin-Hopkins only.
- CKD-EPI 2021 race-free is primary; the 2009 race-based equation is reserved
  for a separate sensitivity script.
- Variables absent from the actual codebook are flagged to
  `outputs/codebook_comparison/missing_variables.csv` - never silently
  substituted.
- Any unresolved ambiguity halts the affected branch and is logged in
  `outputs/PROTOCOL_QUESTIONS.md`.

## Project layout

```
/data
  /raw           # raw downloads / placed files (gitignored)
    /nhanes
    /knhanes
  /interim       # intermediate per-step artifacts (gitignored)
  /processed     # final harmonized datasets (gitignored)
/scripts
  /00_setup
  /01_nhanes_acquisition
  /02_knhanes_acquisition
  /03_harmonization
  /04_staging
  /05_quality_checks
/outputs
  /missingness_reports
  /codebook_comparison
  /flow_diagrams
/tests           # pytest suite for derived variables
/manuscript
README.md
environment.yml
seeds.yaml
data_dictionary.csv
```

## Setup

```bash
conda env create -f environment.yml
conda activate ckm-cross-national
pytest tests/
```

`pytest tests/` must pass before any acquisition script is run.

## Execution sequence

1. `scripts/00_setup/` - directory + env (this commit).
2. `scripts/03_harmonization/derived_variables.py` + `tests/` - implement and
   unit-test Martin-Hopkins LDL, CKD-EPI 2021, AHA PREVENT 10-year total CVD,
   KDIGO heat map, and `assign_ckm_stage`.
3. `scripts/01_nhanes_acquisition/` - programmatic download of NHANES P_ cycle
   `.XPT` files with SHA-256 manifest in `data/raw/nhanes/manifest.sha256`,
   then harmonization. **Pause for user review.**
4. `scripts/02_knhanes_acquisition/` - read user-placed KNHANES VIII files,
   combine cycles, harmonize. **Pause for user review.**
5. `scripts/04_staging/` + `scripts/05_quality_checks/` - CKM stage assignment,
   joint range / unit / cross-dataset / prevalence sanity checks, weighted +
   unweighted `tableone` Table 1, and `joint_data_dictionary.csv`.

## Confirmed protocol decisions

These are pre-registered (see chat thread). Changing any of them requires a
protocol amendment in `outputs/PROTOCOL_QUESTIONS.md`.

- Project root: this directory.
- NHANES acquisition: programmatic HTTPS download with SHA-256 manifest.
- Outputs: Parquet canonical + CSV portability for processed data; CSV for the
  data dictionary.
- Smoking: binary `smoking_current` + secondary 3-level `smoking_status`.
- Alcohol: none = 0, moderate <=7 (F) / <=14 (M) drinks/week, heavy above.
- Physical activity: AHA categories plus continuous `pa_met_min_week`.
- Education: 3-level (<=HS / college / postgrad). NHANES DMDEDUC2 5 -> college.
- Income: keep raw + `income_quintile_harmonized` (population-weighted
  quintiles, per dataset).
- PREVENT: Khan 2024 base total-CVD 10-year, no extensions. Stage 3 primary
  >=20%, sensitivity >=10%.
- Asian thresholds: NHANES RIDRETH3 == 6 only; all KNHANES rows.
- KNHANES weight: prefer pre-computed 3-year integrated weight in the pooled
  file; otherwise `wt_itvex / 3`.
- NHANES weights: emit both `WTMECPRP` (primary) and `WTINTPRP`.
- Eligibility (strict): exclude rows missing any of the five staging domains
  (BMI/waist, BP, glucose/HbA1c, lipids, creatinine).
- Unit-test tolerances: Martin-Hopkins +/-2 mg/dL, CKD-EPI 2021 +/-0.5
  mL/min/1.73 m^2, PREVENT +/-0.5 percentage points.

## Outputs

| Path | Description |
| --- | --- |
| `data/processed/nhanes_processed.parquet` (+ `.csv`) | Harmonized NHANES |
| `data/processed/knhanes_processed.parquet` (+ `.csv`) | Harmonized KNHANES |
| `data/processed/joint_data_dictionary.csv` | Cross-dataset variable map |
| `outputs/codebook_comparison/missing_variables.csv` | Flagged absent variables |
| `outputs/flow_diagrams/{nhanes,knhanes}_flow.csv` | CONSORT count tables |
| `outputs/missingness_reports/` | Per-variable missingness audits |
| `outputs/staging_sanity_check.txt` | CKM prevalence vs published benchmarks |
| `outputs/PROTOCOL_QUESTIONS.md` | Open protocol questions |
| `outputs/table1_unweighted.csv` / `table1_weighted.csv` | Descriptive Table 1 |

## Citations

- Ndumele CE et al. *Circulation* 2023 (CKM staging).
- Khan SS et al. *Circulation* 2024 (AHA PREVENT).
- Inker LA et al. *NEJM* 2021 (CKD-EPI 2021 race-free).
- Martin SS et al. *JAMA* 2013 (Martin-Hopkins LDL).
- KDIGO 2024 CKD Evaluation and Management Guideline.
- Aggarwal R et al. (NHANES CKM prevalence reference).
- Park et al. 2025 (KNHANES CKM prevalence reference).
