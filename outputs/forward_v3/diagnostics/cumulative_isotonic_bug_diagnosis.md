# Cumulative isotonic ordinal decoder — bug diagnosis

**Observed failure:** NHANES QWK ≈ 0.070, MAE ≈ 1.06 (`ordinal_model_comparison.csv`, model `xgboost_cumulative_isotonic`).

**File:** `scripts/11_forward_v3/ordinal_models_v3.py`

## Bug 1 (primary): Wrong cumulative threshold index — lines 80–82

```python
ks = np.where(cum[i] >= 0.5)[0]
pred[i] = int(ks[0] + 1) if len(ks) else 0
```

`cum[i, j]` stores P(stage ≥ j+1) for j = 0..3 (see `_monotone_cumulative`, lines 58–60).

When multiple thresholds satisfy P(≥k) ≥ 0.5 (typical when P(≥1) ≈ 0.9+ for most rows), `ks[0]` picks the **smallest** k (usually 1), so predicted stage = `ks[0] + 1` → **1**.

**Correct cumulative decoding:** use the **largest** k with P(stage ≥ k) ≥ 0.5:

```python
pred[i] = int(ks[-1] + 1) if len(ks) else 0
```

Or iterate k from 4 down to 1. This systematically under-predicts severity and collapses predictions toward stage 0–1, destroying QWK.

## Bug 2 (secondary): Isotonic regression on threshold index — lines 63–65

Per-row `IsotonicRegression(increasing=False)` fits on x = [0,1,2,3] (threshold indices), not on the probability scale. This can distort already-valid monotone cumulative tails from softmax before decoding, especially when only 4 points are constrained.

**Proposed fix:** (a) enforce monotonicity via simple cumulative minimum: `cum[i, j] = min(cum[i, j], cum[i, j-1])` without isotonic; (b) decode with largest-k rule above.

## Not leakage

Decoder uses only `predict_proba` outputs; test labels are not used in `_monotone_cumulative` or `predict_xgb_cumulative`.

## Not argmax-on-class-probability

The code does not argmax class probabilities; failure is specific to cumulative threshold selection.

**Do not re-run until both bugs are fixed.**
