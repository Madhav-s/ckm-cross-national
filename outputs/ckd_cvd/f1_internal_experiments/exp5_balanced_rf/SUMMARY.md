# Experiment 5: Balanced Random Forest

## Best hyperparameters (CV F1 = 0.4869)

```json
{
  "max_depth": 10,
  "min_samples_leaf": 5,
  "n_estimators": 200
}
```

## Test results (n=2331)

| Metric | Balanced RF | Primary LR | Primary RF |
|--------|-------------|------------|------------|
| F1 | 0.436 | — | 0.506 |
| AUROC | 0.811 | — | 0.802 |
| Sensitivity | 0.298 | — | — |

## vs primary RF

ΔF1 = -0.070 (within ±0.02 of primary RF).

Feature importances: see `feature_importances_top15.csv` (Balanced RF vs reference primary RF refit).
