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

### Stage 4 self-reported CVD validity asymmetry

Stage 4 in both datasets is defined by self-reported physician-diagnosed
myocardial infarction, angina, or stroke. Self-reported CVD is known to
under-ascertain true clinical disease versus medical records or claims
data, and the magnitude of under-ascertainment differs between US and
Korean populations (literature reviewed in A5). KNHANES self-reported MI
and angina specifically may have lower sensitivity than NHANES analogues
due to differences in healthcare access patterns and diagnostic
communication norms. We therefore do not interpret cross-national Stage 4
prevalence differences as biological; they are confounded by differential
reporting validity. The paper's cross-national comparison framework is
positioned on the overall CKM staging structure (Stages 0-2 prevalences,
transition patterns, feature importance) rather than on Stage 4
differences. A sensitivity analysis using a stricter Stage 4 definition
(diagnosis plus active cardiovascular medication) was completed in Phase 6
(Block 5; `outputs/phase6/stage4_definition_sensitivity.csv`) and may partially
address reporting validity differences.

### KNHANES locked Set B = 23 of 34 candidate features

Eleven Set B candidates are absent from KNHANES VIII public-use files:
ALP, GGT, total bilirubin, serum albumin, total protein, serum sodium,
serum potassium, serum calcium, serum phosphate, neutrophil percentage,
and lymphocyte percentage. Four additional candidates (`uric_acid`, `mcv`,
`mch`, `mchc`) were added in Block C1 after confirming presence in both
datasets, bringing the locked cross-national Set B to 23 features (see
`outputs/codebook_comparison/set_b_intersection_final.csv`). Per
pre-registered protocol thresholds, 23 features is above both gates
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

### PREVENT external validation incomplete

During Block A, the PREVENT implementation agreed closely with the official
AHA online calculator API for all six pre-specified patient profiles (maximum
pairwise difference <0.05 percentage points). However, the stricter pre-
specified validation rule required agreement with at least two external
sources. Preventr could not be installed because Rscript is unavailable on
this machine, and no Khan supplement worked examples matched the six audit
profiles. The implementation is therefore strongly supported by the AHA
calculator comparison but remains formally inconclusive under the two-source
rule.

### Triglyceride and creatinine assay comparability

NHANES and KNHANES VIII both used enzymatic glycerol-blanking triglyceride
methods during the analytic period, making a large cross-national TG assay
artifact unlikely. KNHANES method-comparison literature shows that glycerol
non-blanking methods used from 2022 onward read about 10 mg/dL higher than
2018-2021 glycerol-blanking methods; this affects longitudinal KNHANES
comparisons but is less concerning for the NHANES vs KNHANES VIII comparison.
Creatinine comparability is less certain: NHANES is Roche enzymatic and
IDMS-standardized, while public documentation confirming KNHANES `HE_crea`
method and IDMS traceability was not found during Block A.

### Self-reported CVD outcome comparability

Stage 4 depends on self-reported CVD, and validation differs by setting and
outcome. US studies show reasonable but imperfect validity for self-reported
MI and stroke, while Korean HEXA evidence reports low positive predictive
value for self-reported MI and moderate positive predictive value for stroke.
No KNHANES-specific validation against NHIS claims was found, and angina is
particularly vulnerable to diagnostic ambiguity. Korean vs US Stage 4
prevalence should therefore be interpreted as a measurement-limited
comparison, not a direct biological prevalence comparison.

### CKM exclusion framework not fully observable

The AHA CKM staging framework is intended for primary prevention contexts.
NHANES dialysis patients were excluded using `KIQ025`, but KNHANES lacks a
clean dialysis variable. Active malignancy receiving treatment is observable
in KNHANES via cancer treatment flags (`DC*_pt`) but not in NHANES public
P_MCQ beyond cancer history/type. Prior solid organ transplant was not found
as a clean public variable in either dataset. ESRD defined by eGFR <15 is
rare in both analytic samples and was audited but not excluded during Block A.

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

### Stage 0/1 discrepancy vs Aggarwal et al. (NHANES)

NHANES Stage 0 = 8.01%. The earlier working comparator of 13% appears to
come from a separate NHANES 1999-2018 JAMA Network Open analysis; Aggarwal
et al.'s 2011-2020 JAMA research letter reports Stage 0 closer to 10.6%.
Block A found no clear staging bug. Remaining differences are likely
methodological, including our Asian-specific BMI/waist thresholds for NHANES
Asian participants, inclusion of self-reported hypertension in Stage 2, and
different handling of PREVENT-ineligible or missing values. No implementation
change made; sensitivity analyses are recommended for Block C.

## Alcohol-quantity conversion

Korean standard drink ≈ 10 g ethanol; US standard drink = 14 g ethanol.
Cross-national alcohol thresholds (none / moderate / heavy) are applied
identically in terms of drink-count units, which under-states pure-
ethanol exposure on the Korean side. This is documented in the data
dictionary and will be flagged in the manuscript methods footnote.

### KNHANES creatinine traceability pending KDCA confirmation

KNHANES VIII creatinine measurement method was IDMS-traceability uncertain
at the time of analysis (verified A2). Modern Korean clinical laboratories
almost universally use IDMS-traceable enzymatic methods, and confirmation
from KDCA is being sought through the Korean co-investigator. If
traceability is not confirmed, the multi-equation eGFR sensitivity
analysis (CKD-EPI 2021 primary, CKD-EPI 2009 and MDRD as sensitivity; Phase 7,
`outputs/phase7/egfr_equation_sensitivity.csv`) provides a robustness check;
agreement across equations would mitigate the traceability concern.
