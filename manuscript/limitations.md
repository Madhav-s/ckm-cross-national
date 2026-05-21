# Cross-national CKM study — limitations

This file accumulates limitations identified during data engineering that
should be transparently disclosed in the manuscript. Each entry is tagged
with the affected branch and the dataset(s) involved.

## Eligibility / sample construction

### KNHANES dialysis exclusion not applied

KNHANES VIII does not include a separate dialysis variable in its
public-use files. Dialysis-receiving participants could not be excluded
from the analytic sample. The downstream impact is minimal given that
dialysis recipients constitute approximately 0.3% of Korean adults, but
this represents an asymmetry with NHANES, which excludes dialysis patients
via KIQ025 (received dialysis in the past 12 months).

Surfaced by: `scripts/03_harmonization/knhanes_harmonize.py`.
Documented in: `outputs/PROTOCOL_QUESTIONS.md`.

## Variable availability

### KNHANES Stage 4 conservative bias

KNHANES VIII does not contain self-reported heart failure or coronary
heart disease variables comparable to NHANES `MCQ160B` and `MCQ160C`.
KNHANES Stage 4 classification is therefore based on self-reported MI,
angina, and stroke only, producing a conservative bias in Korean Stage 4
prevalence. Despite this conservative bias, our computed Korean Stage 4
prevalence (4.99%) exceeds the Park et al. 2025 published value (2.8%),
suggesting that one or more of the included conditions may be defined more
broadly in KNHANES self-report than in NHANES self-report or in Park et
al.'s ascertainment. See
`outputs/staging_diagnostics/knhanes_stage4_variable_audit.md` for the
variable wording audit. The variable wording is "physician diagnosed,"
which is the conservative wording, so the discrepancy is more likely
due to differences in ascertainment methodology (e.g., Park et al. may use
NHIS-linked hospitalization data) than to question-wording inflation.

### KNHANES locked Set B = 19 of 30 candidate features

Eleven Set B candidates are absent from KNHANES VIII public-use files:
ALP, GGT, total bilirubin, serum albumin, total protein, serum sodium,
serum potassium, serum calcium, serum phosphate, neutrophil percentage,
and lymphocyte percentage. The locked cross-national Set B contains 19
features (see `outputs/codebook_comparison/set_b_intersection_final.csv`).
Per pre-registered protocol thresholds, 19 features is above both gates
(>=15 for cross-national feature importance, >=10 for ML), so the
modeling plan is preserved without downgrade.

### Race and ethnicity asymmetry

NHANES uses RIDRETH3 (six self-reported race/ethnicity groups; Asian-
specific BMI/waist thresholds applied only to RIDRETH3 == 6). KNHANES has
no comparable racial/ethnic stratification; all participants are treated
as Asian by construction and Asian-specific anthropometric thresholds are
applied to every KNHANES row.

### Education granularity loss

NHANES DMDEDUC2 in the 2017-March 2020 cycle does not separately code
postgraduate education. The harmonized cross-national education variable
is therefore two-level (`<=HS` vs `college_plus`); the originally planned
three-level harmonization (`<=HS / college / postgraduate`) is not
achievable from these data.

### Urban / rural unavailable in NHANES

NHANES public-use files do not reliably provide participant-level urban /
rural residence. The variable is intentionally not emitted in the
harmonized output and cannot support cross-national comparison; KNHANES
`town_t` is available but not used.

## Measurement asymmetries

### Blood pressure measurement modes

Both NHANES 2017-March 2020 and KNHANES VIII use automated oscillometric
blood pressure measurement. The original protocol referenced NHANES
auscultatory BPXSY1-4 / BPXDI1-4 variables which are not in the 2017-
March 2020 cycle. Oscillometric values were substituted with the same
drop-first-of-3 averaging rule. Cross-national comparison is therefore
measurement-mode-consistent.

### Fasting-subsample propagation in NHANES

`triglycerides`, `fasting_glucose`, `ldl_martin_hopkins`, the
triglyceride/LDL ratios, and `prevent_10yr_total_cvd` are derived from
NHANES's fasting subsample (about 50% of analytic rows). Equivalent
restrictions apply to any downstream analyses requiring these variables.
KNHANES VIII collects these variables on the full examined sample, so
this constraint is NHANES-only.

### PREVENT validated-input ranges

`prevent_10yr_total_cvd` is NaN for participants outside the AHA PREVENT
validated input ranges (age 30-79; BMI 18.5-39.9; eGFR 15-140; SBP 90-200;
TC 130-320; HDL 20-100). The breakdown of explained missingness is in
`outputs/staging_diagnostics/prevent_missingness_breakdown_nhanes.csv`
(NHANES) and will be reproduced for KNHANES at the joint-staging gate.

## Comparator-prevalence discrepancies

### Stage 2 over-count vs Park et al. 2025 (KNHANES)

KNHANES Stage 2 = 56.12% vs Park et al. 2025 published value 43.40%
(Δ = +12.72 pp). Sensitivity analyses with looser hypertension
(JNC7: SBP >= 140 OR DBP >= 90) or looser triglyceride (NCEP-ATP III:
TG >= 150 mg/dL) thresholds reduce Stage 2 prevalence partially but do
not reconcile the gap (see
`outputs/staging_diagnostics/hypertension_threshold_sensitivity_knhanes.csv`
and `outputs/staging_diagnostics/triglyceride_threshold_sensitivity_knhanes.csv`).
A parallel finding in KNHANES is Stage 3 under-count
(Δ = -7.01 pp vs Park et al. 13.6%), suggesting the Park et al. comparator
may use a more inclusive Stage 3 definition (e.g., PREVENT >= 10%, or
including high-risk KDIGO at Stage 3 instead of Stage 2). Pending
investigator review of the Park et al. operationalization.

### Stage 1 over-count vs Aggarwal et al. (NHANES)

NHANES Stage 0 = 8.01% vs Aggarwal benchmark 13% (Δ = -4.99 pp), Stage 1
= 23.27% vs 21% (Δ = +2.27 pp). All deviations are within the pre-
registered ±5 pp warning threshold. Diagnostic decomposition is in
`outputs/staging_diagnostics/stage1_breakdown_nhanes.csv` and
`outputs/staging_diagnostics/prediabetes_rule_sensitivity.csv`. No
implementation change made; the "either" prediabetes rule (HbA1c OR FG) is
the AHA-CKM primary rule and matches Ndumele et al. 2023.

## Alcohol-quantity conversion

Korean standard drink ≈ 10 g ethanol; US standard drink = 14 g ethanol.
Cross-national alcohol thresholds (none / moderate / heavy) are applied
identically in terms of drink-count units, which under-states pure-
ethanol exposure on the Korean side. This is documented in the data
dictionary and will be flagged in the manuscript methods footnote.
