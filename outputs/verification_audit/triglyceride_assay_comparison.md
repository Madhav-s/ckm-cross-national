# Triglyceride and Creatinine Assay Verification

Date accessed: 2026-05-21

## Summary judgment

Triglycerides: **pass for NHANES vs KNHANES VIII comparability, with a manuscript note recommended.** Both surveys used enzymatic triglyceride methods with glycerol blanking for the study period. KNHANES VIII (2019-2021) used the 2018-2021 KNHANES method: Qualigent TG (Sekisui), Qualigent N calibrator, Labospect 008AS (Hitachi), Seegene Medical Foundation, glycerol blanking. NHANES 2017-March 2020 used Roche/Hitachi Cobas 6000 with Roche Trig/GB reagent, also a glycerol blank assay. This makes a large (>10%) cross-national assay artifact unlikely.

Creatinine: **inconclusive for KNHANES method traceability.** NHANES creatinine is clearly Roche enzymatic and IDMS-standardized. A direct KNHANES VIII creatinine method/traceability statement for `HE_crea` was not found in public documentation during this audit. Because creatinine affects eGFR and KDIGO staging, KDCA documentation or Korean co-investigator confirmation is recommended before final manuscript claims.

## NHANES triglycerides

- Source: CDC NHANES P_TRIGLY documentation and TRIGLY_J laboratory procedure manual.
- Variable: `LBXTR`.
- Laboratory: Advanced Research and Diagnostic Laboratory, University of Minnesota.
- Instrument/manufacturer: Roche/Hitachi Cobas 6000 chemistry analyzer, Roche Diagnostics.
- Method: enzymatic triglyceride method based on Wahlefeld; lipoprotein lipase hydrolysis followed by glycerol oxidation and Trinder endpoint color reaction measured photometrically.
- Glycerol treatment: Roche Trig/GB laboratory procedure describes the technical range for a triglycerides/glycerol blank assay.
- Reportable range: technical range 9-885 mg/dL; values above 885 mg/dL automatically diluted, reportable to 4868 mg/dL.
- Reference range: adult reference range 0-150 mg/dL, based on NCEP recommendations.
- Calibration/QA: one-point Cobas calibration model; Roche Calibrator for Automated Systems; NHANES QA/QC follows CLIA/Westgard procedures.
- Key documentation:
  - https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_TRIGLY.htm
  - https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/labmethods/TRIGLY-J-MET-508.pdf

## KNHANES VIII triglycerides

- Source: Choi et al. Annals of Laboratory Medicine 2025, "Adjustment Formula for Harmonizing Triglyceride Values in the Korea National Health and Nutrition Examination Survey, 2005-2022."
- Variable: `HE_TG`.
- Laboratory: Seegene Medical Foundation for 2018-2021.
- Instrument/manufacturer: Labospect 008AS (Hitachi, Japan).
- Method: enzymatic, with glycerol blanking.
- Reagent kit: Qualigent TG (Sekisui, Japan).
- Calibrator: Qualigent N calibrator (Sekisui).
- Calibrator traceability: reference material produced by HECTEF (Japan).
- Reference/classification range: the KNHANES harmonization article evaluates NCEP ATP III cutoffs, including normal <150 mg/dL and hypertriglyceridemia >=200 mg/dL.
- Calibration/QA: KDCA monitored reagent/calibrator lots; Seegene participated in CDC Lipid Standardization Program during 2018-2021. The paper notes CDC LSP target values use glycerol non-blanking/total glyceride targets, so KNHANES 2018-2021 glycerol-blanking results show negative bias relative to those targets.
- Key documentation:
  - https://www.annlabmed.org/journal/view.html?number=3&spage=291&volume=45

## Triglyceride bias estimate

The key KNHANES method-comparison result is the 2022 change from glycerol blanking to non-blanking:

- Non-blanking result = 11.94 + 0.99 x blanking result.
- Mean difference: +10.7 mg/dL, or +10.0%, for non-blanking compared with blanking.
- At 150 mg/dL, expected non-blanking equivalent is about 160.4 mg/dL.
- At 200 mg/dL, expected non-blanking equivalent is about 209.9 mg/dL.

This bias is meaningful when comparing KNHANES 2005-2021 to KNHANES 2022+ or to non-blanking clinical laboratories. It is less concerning for this study's NHANES vs KNHANES VIII comparison because NHANES P_TRIGLY also used a glycerol blank assay. Therefore, the Stage 2 hypertriglyceridemia difference is unlikely to be explained by the 2022 KNHANES non-blanking shift.

Recommendation: keep the primary TG threshold unchanged for Block A. In the manuscript, note that both surveys used enzymatic glycerol-blanking triglyceride assays, while KNHANES method-comparison literature shows a roughly 10 mg/dL difference versus non-blanking methods.

## NHANES creatinine

- Source: CDC NHANES P_BIOPRO documentation and Roche creatinine laboratory procedure manual.
- Variable: `LBXSCR`.
- Laboratory/instrument: Roche Cobas chemistry platform at University of Minnesota ARDL.
- Method: enzymatic creatinine method; creatinine is converted by creatininase/creatinase/sarcosine oxidase, with colorimetric endpoint measurement at 546 nm.
- Calibration/traceability: Roche Calibrator for Automated Systems; method standardized against ID/MS in the Roche method documentation.
- Analytical/reportable range from Roche procedure: analytical measurement range 0.06-30.5 mg/dL; reportable range 0.06-122 mg/dL.
- Reference range from Roche procedure: adult male 0.67-1.17 mg/dL; adult female 0.51-0.95 mg/dL.
- Key documentation:
  - https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BIOPRO.htm
  - https://wwwn.cdc.gov/nchs/data/nhanes/public/2021/labmethods/BIOPRO-L-MET-Creatinine-508.pdf

## KNHANES VIII creatinine

- Variable: `HE_crea`.
- Public variable labels confirm serum creatinine is present, but a complete public KNHANES VIII method table for creatinine was not found during this audit.
- The KNHANES TG paper confirms the 2018-2021 clinical chemistry laboratory/instrument context for triglycerides (Seegene Medical Foundation; Labospect 008AS), but it does not document `HE_crea` method, reagent, reference interval, or IDMS traceability.
- Korean creatinine proficiency-testing literature indicates national attention to creatinine standardization and IDMS-aligned accuracy-based testing, but it does not prove the exact KNHANES VIII `HE_crea` assay used in 2019-2021.

Recommendation: mark KNHANES creatinine assay traceability as **inconclusive** until KDCA documentation or the Korean co-investigator confirms the `HE_crea` method/reagent and whether it was IDMS-traceable. Do not alter eGFR or CKM staging in Block A.

