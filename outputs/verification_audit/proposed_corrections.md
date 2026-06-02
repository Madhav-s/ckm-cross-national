# Proposed Corrections and Block C Decisions

Block A did not identify a confirmed implementation bug requiring immediate changes to locked staging or derived-variable functions. Per protocol, no changes were made to `assign_ckm_stage()` or `prevent_10yr_total_cvd()`.

## Items needing investigator review before Block C

1. **PREVENT validation environment**
   - Finding: our PREVENT output agrees with the official AHA online calculator API for all six profiles (max difference <0.05 pp), but the two-external-source validation rule remains formally inconclusive because Preventr could not be attempted without Rscript and no Khan supplement examples matched the six profiles.
   - Proposed action: install R/Rscript or run Preventr on a machine with R, then append Preventr values to `prevent_cross_validation.csv`.

2. **KNHANES creatinine method confirmation**
   - Finding: NHANES creatinine is Roche enzymatic and IDMS-standardized; KNHANES `HE_crea` method and IDMS traceability were not confirmed in public documents.
   - Proposed action: ask the Korean co-investigator/KDCA documentation to confirm KNHANES VIII creatinine reagent, analyzer, method, and IDMS traceability. If not IDMS traceable, evaluate eGFR sensitivity.

3. **NHANES active malignancy exclusion**
   - Finding: NHANES P_MCQ contains cancer history/type but no active-treatment variable; KNHANES has current cancer treatment flags.
   - Proposed action: decide whether to use any NHANES proxy (e.g., cancer history only, or no proxy). Do not exclude participants until this is resolved.

4. **KNHANES Stage 4 angina sensitivity**
   - Finding: Korean self-reported MI validity literature shows low PPV and possible MI/angina confusion; no KNHANES-specific angina validation was found.
   - Proposed action: run a Stage 4 sensitivity analysis excluding KNHANES self-reported angina, reporting MI/stroke-only Stage 4 prevalence.

5. **Aggarwal comparator sensitivities**
   - Finding: NHANES Stage 0 discrepancy vs Aggarwal appears methodological rather than a clear bug.
   - Proposed action: run NHANES sensitivity analyses using general BMI/waist thresholds for all participants and excluding self-reported hypertension from Stage 2.


## Block C1 finding: NHANES LBXMC vs LBXMCHSI labels reversed in user prompt

- Prompt mapping was `HE_MCH + LBXMC, HE_MCHC + LBXMCHSI`.
- NHANES P_CBC labels say: `LBXMC` = Mean Cell Hgb Conc. (g/dL, i.e. MCHC) and `LBXMCHSI` = Mean cell hemoglobin (pg, i.e. MCH).
- Empirical ranges confirm the label semantics (LBXMC 25.2-38.4 g/dL; LBXMCHSI 10.2-39.8 pg).
- The C1 implementation reverses the user mapping so that `mch` carries pg values (`LBXMCHSI` + `HE_MCH`) and `mchc` carries g/dL values (`LBXMC` + `HE_MCHC`) on both datasets.
- No staging is affected because MCH/MCHC are Set B only.
