# Block A Verification Audit Report

Date: 2026-05-21

## Audit outputs

- A0 variable inventory: `data/interim/nhanes_wide.parquet`, `data/interim/knhanes_wide.parquet`, `outputs/codebook_comparison/full_variable_inventory.csv`
- A1 fasting protocol: `outputs/verification_audit/fasting_protocol_comparison.csv`, `outputs/verification_audit/knhanes_fasting_variable_search.md`
- A2 TG + creatinine assays: `outputs/verification_audit/triglyceride_assay_comparison.md`
- A3 PREVENT validation: `outputs/verification_audit/prevent_cross_validation.csv`, `outputs/verification_audit/prevent_cross_validation_notes.md`
- A4 CKM exclusions: `outputs/verification_audit/ckm_exclusion_audit.csv`
- A5 self-report CVD validation: `outputs/verification_audit/self_report_validation_literature.md`
- A6 Aggarwal comparator: `outputs/verification_audit/aggarwal_implementation_comparison.md`
- Proposed Block C decisions: `outputs/verification_audit/proposed_corrections.md`

## Verdicts

### A0 — variable inventory: pass

Created complete wide reservoirs:

- NHANES wide: 15,560 rows x 318 columns
- KNHANES wide: 22,559 rows x 995 columns
- Full inventory: 3,025 variable rows

These are interim reservoirs only and are not analytic datasets.

### A1 — fasting protocol: pass

NHANES `PHAFSTHR` and KNHANES `HE_fst` were identified and attached as `fasting_hours` / `fasting_8h_plus` without re-running staging.

Key results:

- NHANES: 3,473 participants with fasting data among rows with TG; 96.43% had >=8 hours fasting.
- NHANES Stage 2 hyperTG bucket: 643 participants; 626 (97.36%) had >=8 hours fasting.
- KNHANES: 17,017 participants with fasting data among rows with TG; 97.10% had >=8 hours fasting.
- KNHANES Stage 2 hyperTG bucket: 4,887 participants; 4,728 (96.75%) had >=8 hours fasting.

Interpretation: the KNHANES hypertriglyceridemia signal is unlikely to be a fasting-compliance artifact.

### A2 — triglyceride and creatinine assays: TG pass; creatinine inconclusive

TG:

- NHANES: Roche/Hitachi Cobas 6000, Roche enzymatic glycerol-blanking method.
- KNHANES VIII: Labospect 008AS (Hitachi), Qualigent TG (Sekisui), enzymatic glycerol-blanking method, Seegene Medical Foundation.

Interpretation: both study-period surveys used enzymatic glycerol-blanking TG methods, so a large (>10%) cross-national TG assay artifact is unlikely.

Creatinine:

- NHANES: Roche enzymatic creatinine, IDMS-standardized.
- KNHANES: public documentation confirming `HE_crea` reagent/method/IDMS traceability was not found.

Recommendation: obtain KDCA/Korean co-investigator confirmation before final eGFR assay-comparability claims.

### A3 — PREVENT cross-validation: numerically pass vs AHA; formally inconclusive vs two-source rule

Our PREVENT implementation was compared with the official AHA calculator API for all six profiles.

Maximum absolute difference:

- f45 low-risk: 0.036 pp
- f60 moderate: 0.009 pp
- f72 high: 0.032 pp
- m45 low-risk: 0.050 pp
- m60 moderate: 0.024 pp
- m72 high: 0.046 pp

All are far below the 0.5 pp tolerance. However, Preventr could not be attempted because `Rscript` is not installed, and no Khan supplement examples matched the six audit profiles. The pre-specified two-external-source rule is therefore inconclusive.

Recommendation: install R/Rscript and re-run Preventr before final sign-off, but do not modify `prevent_10yr_total_cvd()`.

### A4 — CKM exclusion criteria audit: mixed pass/inconclusive

Findings:

- NHANES dialysis: already excluded upstream via `KIQ025`.
- KNHANES dialysis: no clean public variable; remains open limitation.
- ESRD eGFR <15: rare in both datasets (NHANES n=1; KNHANES n=12).
- KNHANES active cancer treatment: n=211 (1.24% of sample), including 16 Stage 4 participants (1.88% of Stage 4).
- NHANES active cancer treatment: unavailable in public P_MCQ; cancer history/type exists but not active treatment.
- Prior solid organ transplant: no clean variable found in either dataset.

Recommendation: do not exclude anyone yet. Decide in Block C whether to run sensitivity analyses excluding KNHANES active cancer treatment and/or ESRD <15.

### A5 — self-reported CVD validation: inconclusive with measurement-bias warning

No KNHANES-specific MI/angina/stroke validation against NHIS claims was found.

Closest Korean evidence:

- HEXA/KoGES PPV: self-reported stroke 51.4%-59.1%; self-reported MI 32.6%-33.5%.
- Korean national screening questionnaire vs claims: agreement high overall, but sensitivity varied widely and reporting discrepancies were demographic-patterned.

US evidence:

- NHANES Epidemiologic Follow-up Study context reports PPV 67% for stroke and 83% for MI.
- Other US studies show self-reported MI can have high specificity, but claims comparisons still reveal substantial discordance.

Recommendation: Stage 4 cross-national comparisons should be described as measurement-limited. In Block C, run a KNHANES Stage 4 sensitivity excluding angina.

### A6 — Aggarwal comparator: pass for bug triage; methods partly inaccessible

Aggarwal et al. (JAMA 2024) reported Stage 0 near 10.6%, not 13%. The 13.6% figure appears to come from a different Guo et al. JAMA Network Open 1999-2018 analysis.

The remaining Stage 0 gap is likely methodological:

- Our NHANES Asian participants use Asian-specific BMI/waist thresholds; public Aggarwal/Guo methods do not mention Asian thresholds.
- Our Stage 2 hypertension includes self-reported hypertension; Aggarwal's exact handling is not publicly clear.
- PREVENT-ineligible and missing-component handling may differ.

Recommendation: run NHANES sensitivities in Block C: no Asian-specific thresholds and measured/treatment-only hypertension.

## Protocol and limitations updates

Updated:

- `outputs/PROTOCOL_QUESTIONS.md`
- `manuscript/limitations.md`

New open protocol items:

- PREVENT two-source validation remains incomplete.
- KNHANES creatinine assay traceability needs confirmation.
- NHANES active cancer treatment is not observable in public P_MCQ.
- Stage 4 self-report validation is not directly comparable between surveys.
- Aggarwal methods are partly inaccessible; sensitivity analyses recommended.

## Stop point

Block A is complete. Do not proceed to Block C additions, joint QA, Table 1, leakage diagnostics, or modeling preparation until investigator approval.

