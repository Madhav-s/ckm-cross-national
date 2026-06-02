# Forward v6.2 — Final Checkpoint

## Primary model (v6.2.0 config; ES v6.2.3 did not beat baseline)

- **Model:** ensemble_xgb_lgb
- **alpha:** 0.5, **thresholds:** [0.72, 0.52, 0.31]
- **NHANES internal QWK:** 0.6559 [i.i.d. 0.626, 0.684; PSU 0.647, 0.780]
- **v6.1 baseline QWK:** 0.646 [0.616, 0.676]
- **Delta QWK:** +0.0099

## Transport (C3-correct indices)

- **Strict QWK:** 0.6661 [0.648, 0.684]
- **Platt recalibrated QWK:** 0.6656 [0.618, 0.708]

## Bug fixes applied

- **C2:** MetS glucose component uses SR-DM when fasting glucose missing
- **C3:** KNHANES UACR transport uses valid-mask on full frame (no reset_index)
- **C1:** Not applicable to ordinal pipeline (documented in audit/)

## Hash-guard (forward_v2–v6_1)

UNCHANGED
