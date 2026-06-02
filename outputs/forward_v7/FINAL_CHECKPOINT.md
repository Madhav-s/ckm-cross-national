# Forward v7 — Final Checkpoint

## v7.0 Residual audit
- 12-category bug-hunt report: `outputs/forward_v7/audit/residual_bug_audit.csv`
- Report-only; no pipeline fixes applied

## v7.1 Diabetic recalibration
- Stage distributions + diabetic-only Platt/retune on NHANES test diabetics
- Non-diabetics retain strict v6.3 predictions

## v7.2 Calibration methods
- Temperature NLL and beta calibration compared to v6.3 Platt+retune
- v6.3 metrics unchanged under `outputs/forward_v6_3/`

## v7.3 Temporal transport
- NHANES 2021–2023 audit-first; STOP if raw data unavailable

## v7.4 DCA reframing
- Binary cardio-metabolic + ordinal dichotomized DCA at 5–25% for NHANES and KNHANES

## v7.5 Calibration drift
- Debray-style decomposition per cumulative margin on KNHANES transport

## v7.6 PREVENT baseline
- NHANES QWK ML=0.6559 vs PREVENT=1.0000 (delta=-0.3441)
- KNHANES QWK ML=0.6661 vs PREVENT=0.9976 (delta=-0.3315)
- Note: ML evaluated against Option B kidney-only labels; PREVENT baseline uses full Ndumele staging (PREVENT≥20% Stage 3)

## Primary v6.3 reference
- NHANES ensemble QWK: **0.656**

## Hash-guard (forward_v2–v6_3)
UNCHANGED
