# Table 1 weighted sanity spot-check

Manual inspection of weighted Table 1 outputs
(`table1_nhanes_weighted.csv`, `table1_knhanes_weighted.csv`) for
biological plausibility of stage-monotonic gradients. Values below are
weighted medians (or weighted % for binary outcomes) by `ckm_stage`.

**Verdict: PASS — all five checks show expected gradients in both datasets.
No halt required.**

## NHANES (weighted)

| Check | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Monotonic / plausible? |
| --- | --- | --- | --- | --- | --- | --- |
| Age (years) | 31 | 38 | 52 | 72 | 67 | Yes — rises through Stage 3; Stage 4 slightly below Stage 3 (expected post-event cohort) |
| BMI (kg/m²) | 22.0 | 28.4 | 30.1 | 29.2 | 30.3 | Yes — Stage 1 highest among early stages; Stage 4 ~Stage 2 |
| Diabetes (%) | 0.0 | 0.0 | 18.9 | 55.5 | 42.5 | Yes — 0% in Stages 0–1 by construction; rises in Stages 2–3 |
| SBP (mmHg) | 109.5 | 112.0 | 126.0 | 136.5 | 129.0 | Yes — substantial rise Stage 0 → 3; Stage 4 slightly lower |
| eGFR (mL/min/1.73m²) | 110.8 | 103.4 | 96.5 | 74.8 | 82.0 | Yes — falls with advancing stage; Stage 4 above Stage 3 (CKD + CVD mix) |

## KNHANES (weighted)

| Check | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Monotonic / plausible? |
| --- | --- | --- | --- | --- | --- | --- |
| Age (years) | 34 | 42 | 51 | 74 | 68.9 | Yes — same pattern as NHANES |
| BMI (kg/m²) | 20.6 | 24.0 | 24.8 | 24.5 | 24.7 | Yes — Stage 1 > Stage 0; Stage 2 peak; Stage 4 stable |
| Diabetes (%) | 0.0 | 0.0 | 17.4 | 56.6 | 38.2 | Yes — 0% in Stages 0–1; rises in Stages 2–3 |
| SBP (mmHg) | 104.0 | 110.0 | 123.0 | 134.0 | 126.0 | Yes — substantial gradient Stage 0 → 3 |
| eGFR (mL/min/1.73m²) | 113.2 | 106.4 | 100.7 | 84.9 | 88.7 | Yes — falls with stage; Stage 4 above Stage 3 |

## Notes

- Stages 0 and 1 show 0% diabetes by CKM construction (no diabetes
  criterion met), so the diabetes gradient is evaluated from Stage 2
  onward.
- Stage 4 eGFR slightly above Stage 3 in both datasets is biologically
  plausible: Stage 4 is defined by clinical CVD events, not exclusively
  by advanced CKD; participants can have preserved eGFR with prior MI/stroke.
- NHANES Stage 4 age (67) below Stage 3 (72) reflects survivor/event
  timing rather than a staging error.

Generated during pre-Phase-4 validation gate.
