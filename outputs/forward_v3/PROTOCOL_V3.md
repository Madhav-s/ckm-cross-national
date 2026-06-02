# Forward v3 protocol

All v3 outputs live under `outputs/forward_v3/`. Frozen references:

- `outputs/forward_v2/` — v2 baseline (QWK 0.473 NHANES harmonized XGBoost)
- `outputs/ckd_cvd/` — Phase 4 / F1-era artifacts

## Orchestrator

```bash
python scripts/11_forward_v3/run_all_v3.py
```

Individual fixes: `run_fix0_reproduce.py`, `run_native_vs_harmonized.py`, `run_ordinal_comparison_v3.py`, `run_fix3_missingness.py`, `run_fix4_sensitivity.py`, `run_fix6_final.py`.

## Fix 5

Skipped: v2 [`run_splits.py`](../scripts/11_forward_v2/run_splits.py) already stratifies on 5-class `ckm_stage` with `forward_v2.nhanes_ordinal_split_seed` / `knhanes_ordinal_split_seed`.

## Hash guard

Baseline: `outputs/forward_v3/_artifacts/hash_baseline.csv` (307 CSV files). Re-check after each fix via `hash_guard.assert_unchanged()`.

## Final config (Fix 6)

- Features: harmonized_v3 (26) + cohort-audit missingness indicators (`prep_features_v3`)
- Ordinal model: `xgboost_softmax` (`multi:softprob`)
- Splits: frozen v2 ordinal npz files

See `FINAL_SUMMARY.txt` for gate decision.
