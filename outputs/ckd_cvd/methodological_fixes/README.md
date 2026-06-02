# Methodological Fixes Pass

Sensitivity / fixes pass on top of the CKD/CVD pipeline. **Not** pre-registered;
**does not** alter pre-registered primary outcomes or any file outside this directory.

Layout:
- `cystatin_c/` — Fix 1: cystatin C availability audit (Branch C abort)
- `knhanes_self_report/` — Fix 2: cross-national self-report CKD (Branch A)
- `calibration/` — Fix 3: isotonic / Platt recalibration
- `psu_bootstrap/` — Fix 4: PSU-level bootstrap sensitivity
- `cvd_subtypes/` — Fix 5: CVD subtype-stratified prediction
- `subgroups/` — Fix 6: expanded subgroup reporting with global FDR
- `tables/` — S-FIX-1 … S-FIX-10 supplementary tables
- `figures/` — F-FIX-1 … F-FIX-6 supplementary figures
- `_artifacts/` — hash snapshots and integrity audit
