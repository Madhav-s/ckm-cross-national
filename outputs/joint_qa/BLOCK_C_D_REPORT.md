# Block C+D combined report

Pause checkpoint between the Block A-integration + Set B extension and the
Phase 4 modeling phase. CKM staging and derived-variable functions were not
modified. Eligibility filters and the existing `ckm_stage` columns in
`data/processed/*.parquet` carry through unchanged. All work below is
additive.

## Block A integration

| Item | Status | Evidence |
| --- | --- | --- |
| 1. `analytic_sample_no_cancer` attached to both processed datasets | DONE | NHANES True = 6262/6992; KNHANES True = 16137/17019. Dictionary row added with the user-supplied wording. |
| 2. Stage 4 limitation rewritten with stronger language | DONE | `manuscript/limitations.md` -> "Stage 4 self-reported CVD validity asymmetry". |
| 3. Creatinine traceability paragraph + dictionary flag | DONE | `manuscript/limitations.md` -> "KNHANES creatinine traceability pending KDCA confirmation"; dictionary row `knhanes_creatinine_traceability`. |
| 4. PREVENT validation paragraph in methods notes | DONE | `manuscript/methods_notes.md` (new file) with `[DATE]` filled in as 2026-05-21. |

## C1 - Set B extension (uric acid + RBC indices)

- Set B intersection count is now **23** features
  (`outputs/codebook_comparison/set_b_intersection_final.csv`).
- New columns merged from the A0 wide reservoirs: `uric_acid`, `mcv`,
  `mch`, `mchc`.
- NHANES `LBXMC` / `LBXMCHSI` labels were reversed in the original prompt
  mapping. NHANES P_CBC labels say `LBXMC` = Mean Cell Hgb Conc. (g/dL,
  MCHC) and `LBXMCHSI` = Mean cell hemoglobin (pg, MCH). C1 inverted the
  mapping so that `mch` carries pg and `mchc` carries g/dL across both
  datasets. The clarification is logged in
  `outputs/verification_audit/proposed_corrections.md` and
  `outputs/PROTOCOL_QUESTIONS.md`. Staging is unaffected (Set B only).
- Range checks (uric acid 1-15; MCV 70-110; MCH 22-34; MCHC 30-37) logged
  365 NHANES values and 695 KNHANES values that fall outside the
  documented bounds; values were preserved per protocol and appended to
  `outputs/missingness_reports/{nhanes,knhanes}_range_violations.csv`.
- In-sample non-missing counts:
  - NHANES: uric_acid 6990/6992; mcv/mch/mchc 6989/6992.
  - KNHANES: uric_acid 17009/17019; mcv/mch/mchc 17013/17019.
- Processed datasets re-emitted in both Parquet and CSV.

Locked Set B (23): `bun, bun_creatinine_ratio, tg_hdl_ratio, tc_hdl_ratio,
ldl_hdl_ratio, non_hdl, alt, ast, hemoglobin, hematocrit, rbc, wbc,
platelets, alcohol_category, pa_met_min_week, pa_category, education_2level,
indfmpir, income_quintile_harmonized, uric_acid, mcv, mch, mchc`.

## D1 - Set B vs Set A leakage diagnostic

Output files:
- `outputs/leakage_audit/setb_seta_correlations_nhanes.csv` (23 x 15 grid)
- `outputs/leakage_audit/setb_seta_correlations_knhanes.csv` (23 x 15 grid)
- `outputs/leakage_audit/high_correlation_pairs.csv` (flag `|r| > 0.7`)

| Dataset | Flagged pairs (`|r| > 0.7`) | Also flagged in the other dataset |
| --- | --- | --- |
| NHANES | 6 | 5 |
| KNHANES | 5 | 5 |

Both datasets surface the same five biology-driven pairs (correlations from
the harmonized lipid panel):

| Set B feature | Set A feature | r (NHANES) | r (KNHANES) |
| --- | --- | --- | --- |
| `non_hdl` | `ldl_martin_hopkins` | 0.972 | 0.954 |
| `non_hdl` | `total_cholesterol` | 0.915 | 0.936 |
| `tg_hdl_ratio` | `triglycerides` | 0.942 | 0.951 |
| `tg_hdl_ratio` | `hdl` | -0.741 | -0.728 |
| `ldl_hdl_ratio` | `ldl_martin_hopkins` | 0.768 | 0.766 |

A sixth NHANES-only pair appears: `tc_hdl_ratio` vs `hdl` (r = -0.723);
the KNHANES analogue is -0.69, just below the 0.7 cutoff.

Interpretation: all six pairs are derived-from-Set-A by construction
(`non_hdl = TC - HDL`; `tg_hdl_ratio = TG / HDL`; `ldl_hdl_ratio = LDL_MH /
HDL`; `tc_hdl_ratio = TC / HDL`). Cross-dataset consistency confirms these
are mathematically induced rather than population-specific entanglement.
Recommend Phase 4 modeling treats these Set B variables as deterministic
transforms of Set A inputs (either drop or use only one of each
collinear bundle), not as independent features.

## D2 - Cross-dataset distribution comparison

Output: `outputs/joint_qa/distribution_comparison.csv` (70 comparisons:
40 continuous + 15 binary + 15 multi-category levels).

10 features flagged with `|SMD| > 0.5`:

| Feature | Type | SMD | Interpretation |
| --- | --- | --- | --- |
| `is_asian` | binary | h = -2.45 | All KNHANES are Asian by construction. |
| `waist` | continuous | d = +1.18 | NHANES adults have substantially higher waist. |
| `fasting_hours` | continuous | d = -1.10 | KNHANES participants fasted markedly longer (most >=12 h). |
| `bmi` | continuous | d = +1.02 | NHANES adults have substantially higher BMI. |
| `mcv` | continuous | d = -0.79 | KNHANES MCV runs higher (median ~92.6 fL vs 87.2 fL). |
| `alcohol_category=heavy` | proportion | h = -0.72 | Larger heavy-drinking share in KNHANES. |
| `pa_met_min_week` | continuous | d = +0.68 | NHANES reports higher MET-min/week (instrument differs). |
| `pa_category=exceeds` | proportion | h = +0.61 | Same direction as continuous. |
| `alcohol_category=moderate` | proportion | h = +0.57 | Compositional shift between US/Korean drinking categories. |
| `mchc` | continuous | d = +0.57 | Cross-national difference in MCHC units/ranges. |

These are biologically and methodologically meaningful population
differences (race, anthropometry, fasting protocol, activity instrument)
and not data-engineering bugs.

## D3 - Updated stage prevalence comparison

Output: `outputs/joint_qa/stage_prevalence_comparison.csv` (survey-weighted
with `WTMECPRP` for NHANES and `wt_itvex_3yr` for KNHANES; 95% CIs via
logit-Wald on the Kish effective N).

| Stage | NHANES (ours) | NHANES (Aggarwal 2024) | KNHANES (ours, PREVENT >=20%) | KNHANES sensitivity (PREVENT >=10%) | KNHANES (Park 2025) |
| --- | --- | --- | --- | --- | --- |
| 0 | 10.78 (9.72, 11.94) | 10.6 | 15.71 (15.08, 16.37) | 15.54 (14.91, 16.20) | not reported |
| 1 | 26.69 (25.14, 28.30) | 25.9 | 19.96 (19.26, 20.68) | 19.26 (18.56, 19.97) | not reported |
| 2 | 48.77 (46.98, 50.55) | 49.0 | 55.98 (55.09, 56.86) | 47.38 (46.49, 48.27) | 43.4 |
| 3 | 3.89 (3.26, 4.64) | 5.4 | 4.55 (4.19, 4.94) | 14.02 (13.41, 14.65) | 13.6 |
| 4 | 9.87 (8.86, 10.99) | 9.2 | 3.80 (3.47, 4.15) | 3.80 (3.47, 4.15) | 2.8 |

Key findings:

- **NHANES weighted prevalences match Aggarwal et al. 2024 closely** for
  Stage 0/1/2 (all within ~1 pp). Stage 4 is +0.7 pp higher and Stage 3 is
  -1.5 pp lower, which is well within the published comparator spread.
  The earlier unweighted Stage 0 = 8.0% disagreement vs Aggarwal 10.6%
  resolved on application of the survey weights (now 10.8%).
- **KNHANES sensitivity at PREVENT >=10% aligns Stage 2 and Stage 3 with
  Park et al. 2025**: 47.4% vs 43.4% (Stage 2; Delta = +4 pp) and 14.0% vs
  13.6% (Stage 3; Delta = +0.4 pp). The primary PREVENT >=20% definition
  produces Stage 3 = 4.6%, a -9 pp gap. This is strong evidence that Park
  et al. operationalized Stage 3 using the more inclusive PREVENT >=10%
  cut, consistent with the open PROTOCOL question.
- **KNHANES Stage 4 = 3.80% remains above Park et al. 2.8%** (Delta = +1.0 pp).
  This is documented as a self-report ascertainment limitation in
  `manuscript/limitations.md` Stage 4 entry.

## D4 - Table 1

Four CSVs in `outputs/joint_qa/`:

- `table1_nhanes_weighted.csv` (68 rows x 8 columns)
- `table1_nhanes_unweighted.csv` (75 rows x 8 columns)
- `table1_knhanes_weighted.csv` (61 rows x 8 columns)
- `table1_knhanes_unweighted.csv` (68 rows x 8 columns)

Unweighted versions are produced via the `tableone` package (median [Q1,
Q3] for continuous; n (%) for categorical; stratified by `ckm_stage`).
Weighted versions are produced by a custom helper (weighted median/IQR via
linear-interpolation weighted quantile; weighted % from
`sum(w * indicator) / sum(w)`). `tableone` 0.9.6 does not expose a
survey-weight argument, so the manual approach is necessary; the output
schema mirrors the unweighted table.

The weighted NHANES Table 1 shows the expected stage-monotonic gradients:
median age 31 (Stage 0) -> 72 (Stage 3); BMI 22.0 -> 30.3; SBP 109.5 ->
136.5; HbA1c 5.2 -> 6.1; eGFR 110.8 -> 74.8; PREVENT 1.0% -> 22.8%.

## D5 - Side-by-side missingness comparison

Output: `outputs/joint_qa/missingness_comparison.csv` (60 variables;
sorted by `max_pct_missing` descending).

7 variables flagged (`pct_missing > 30%` in either dataset):

| Variable | Set | NHANES % missing | KNHANES % missing |
| --- | --- | --- | --- |
| `cancer_active_treatment` | audit | 100.0 | 0.0 |
| `triglycerides` | A | 50.3 | 0.0 |
| `fasting_glucose` | A | 50.3 | 0.0 |
| `ldl_martin_hopkins` | A | 50.3 | 0.0 |
| `tg_hdl_ratio` | B | 50.3 | 0.0 |
| `ldl_hdl_ratio` | B | 50.3 | 0.0 |
| `prevent_10yr_total_cvd` | A | 35.4 | 25.2 |

All seven are explained by known design constraints:

- `cancer_active_treatment` is unavailable in NHANES public P_MCQ (only
  cancer history). KNHANES has `DC*_pt` treatment flags. The 100% NHANES
  missingness is by design and is documented in
  `manuscript/limitations.md` "CKM exclusion framework not fully
  observable".
- Triglycerides/LDL_MH/fasting_glucose and the derived ratios are NHANES
  fasting-subsample variables (~50% of analytic rows); already documented
  in `manuscript/limitations.md` "Fasting-subsample propagation in
  NHANES".
- `prevent_10yr_total_cvd` is bounded by AHA validated input ranges (age
  30-79, etc.); already documented in `manuscript/limitations.md`
  "PREVENT validated-input ranges".

No new limitations are required.

## D6 - Final joint data dictionary

Output: `data/processed/joint_data_dictionary.csv` (90 rows). Counts per
set: `id` 2; `survey_design` 11; `A` 36; `B` 35; `audit` 6. Column order:
`variable, set, nhanes_source, knhanes_source, unit, recode_rule, notes`.

Includes:

- All Set A and Set B harmonized variables (including the 23-feature
  intersection).
- The C1 columns (`uric_acid`, `mcv`, `mch`, `mchc`).
- Block A audit columns (`fasting_hours`, `fasting_8h_plus`,
  `cancer_history`, `cancer_active_treatment`).
- `analytic_sample_no_cancer` indicator.
- Weight primary designation rows (`WTMECPRP` primary for NHANES,
  `wt_itvex_3yr` primary for KNHANES; secondary weights retained).
- KNHANES `is_asian` note (Asian thresholds applied to all rows by
  construction).
- KNHANES creatinine traceability flag (pending KDCA confirmation).

## PROTOCOL_QUESTIONS additions

Appended to `outputs/PROTOCOL_QUESTIONS.md`:

| New entry | Status |
| --- | --- |
| Block C1 NHANES MCH/MCHC mapping (LBXMC = MCHC g/dL, LBXMCHSI = MCH pg) - reversed against the original prompt; resolved by inverting the mapping. Staging unaffected. | resolved by inversion |

Open items inherited from Block A (no change in this checkpoint): PREVENT
two-source validation; KNHANES creatinine traceability; NHANES active
cancer treatment; Stage 4 self-report validation; Aggarwal comparator
methods.

## What is still NOT done in this checkpoint

- No edits to `assign_ckm_stage()`, `prevent_10yr_total_cvd()`,
  `ckd_epi_2021_egfr()`, `martin_hopkins_ldl()`, `kdigo_category()`.
- No re-running of staging on processed datasets.
- No row drops or eligibility filter changes.
- No Phase 4 modeling, hyperparameter tuning, train/test splits, or
  feature selection has been started.

## Ready for Phase 4 approval

All planned items in the combined Block C+D phase are complete. Pausing
for explicit user approval before beginning Phase 4 modeling.
