# Hidden issues audit report

## Issue 0: Phase2 proactive
- **Outcome:** INFO
- **Detail:** Label-feature overlap (documented): []

## Issue 0: Phase2 proactive
- **Outcome:** INFO
- **Detail:** homa_ir_missing indicator present; train missing rate=0.496, test=0.519

## Issue 0: Phase2 proactive
- **Outcome:** INFO
- **Detail:** NHANES split seed reproduces frozen NPZ: True

## Issue 0: Phase2 proactive
- **Outcome:** INFO
- **Detail:** Analytic N: {'NHANES': 6992, 'KNHANES': 17019}

## Issue 0: Phase2 proactive
- **Outcome:** INFO
- **Detail:** cvd_harmonized_3item: MI|angina|stroke both cohorts (outcome_definitions.py)

## Issue 1: KDIGO very-high mapping
- **Outcome:** PASS
- **Detail:** All specified very-high G×A cells map correctly; no heatmap gaps.
- **Action:** None

## Issue 2: PREVENT version and leakage
- **Outcome:** PASS
- **Detail:** Base PREVENT equation only; computed at harmonization; train-only median impute for feature matrix. NHANES prevent missing 35.4% imputed at model stage.
- **Action:** Document imputed PREVENT rows in manuscript

## Issue 3: Transport thresholds
- **Outcome:** FIXED
- **Detail:** Prior table4 used non-v3.4 stack. Strict transport QWK NHANES→KNHANES=0.5862, KNHANES→NHANES=0.4398. Recalibrated variants also saved.
- **Action:** Use table4_transport_v3_audited.csv

## Issue 4: Bootstrap CIs
- **Outcome:** FIXED
- **Detail:** 2000 resamples seed=20260532. NHANES QWK CI [0.5071, 0.5738]. Lower CI < 0.45: False
- **Action:** bootstrap_ci.csv

## Issue 5: Stage 3 composition 15%
- **Outcome:** PASS
- **Detail:** Original table was among Ndumele Stage 3 rows (~15% other). Full analytic cross-tab shows neither/missing buckets; Option B excludes PREVENT-only from Stage 3.
- **Action:** stage3_composition_full_analytic_audited.csv

## Issue 6: Medication harmonization
- **Outcome:** PASS
- **Detail:** NHANES QWK with self-report med flags=0.5405 (Δ=-0.0002 vs 0.541). KNHANES already uses self-report antihypertensive/lipid flags.
- **Action:** Discuss transportability if |Δ| large

## Issue 7: Cumulative isotonic projection
- **Outcome:** PASS
- **Detail:** Monotonicity violations in 0/1000 random rows. NHANES QWK unchanged by projection (0.540728).
- **Action:** Remove minimum.accumulate in ordinal_models_v3.py

## Issue 8: Bootstrap not run
- **Outcome:** FIXED
- **Detail:** See Issue 4

## Issue 9: Transport thresholds
- **Outcome:** FIXED
- **Detail:** See Issue 3

## Final metrics
- NHANES internal QWK point=0.5409 CI [0.5071, 0.5738]
- Issue 1 replay QWK=0.540728 (baseline 0.5407278758428592)

## Frozen outputs hash gate: PASS (see hash_gate_*.txt)