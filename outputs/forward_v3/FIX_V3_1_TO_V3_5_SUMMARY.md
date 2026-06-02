# CKM targeted fixes v3.1–v3.5 summary

## Gate results

| Fix | Gate | NHANES QWK (key) | Notes |
|-----|------|------------------|-------|
| v3.1 | **PASS** | cumulative 0.484 (was 0.070 legacy) | Decoder `ks[-1]` / vectorized cumulative fix |
| v3.2 | **FAIL** | Option B softmax 0.464; S3 recall 0.091 | Need >=0.50 and S3 recall >=0.30 |
| v3.3 | **PASS** | cumulative 0.465 vs softmax 0.464 | Primary = cumulative |
| v3.4 | **FAIL** (delta band) | **0.541** with weights+OOF | Delta +0.075 vs v3.3 (band +0.01–0.03); exceeds upper bound |
| v3.5 | **PASS** | tables only | `manuscript_tables_v3_2/` |

## Best NHANES harmonized result (this sequence)

**Option B (KDIGO-only Stage 3) + 26 features incl. `prevent_10yr_total_cvd` + cumulative decoder + distance weights (α=0.5) + OOF thresholds:** QWK **0.541**, ±1 acc **0.877**, Stage 3 recall **0.545**.

## Option B label impact

- Original Stage 3 NHANES: 76% PREVENT-driven (`fix_v3_2/stage3_composition_prevent_kdigo.csv`)
- Option B test N stage 3: **62** (vs 134 original)
- Panel C (4-class collapse): NHANES QWK **0.527** (upper-bound sensitivity)

## Artifacts

- `fix_v3_1/decoder_qwk_before_after.csv`
- `fix_v3_2/abc_qwk_panel.csv`, `checkpoint_metrics.csv`
- `fix_v3_3/decoder_vs_softmax.csv`, `_artifacts/primary_predictor_v3_3.json`
- `fix_v3_4/metrics_vs_v3_3.csv`, `oof_thresholds.json`
- `manuscript_tables_v3_2/*.csv`

Frozen `outputs/forward_v2/` and `outputs/ckd_cvd/` unchanged (hash PASS).
