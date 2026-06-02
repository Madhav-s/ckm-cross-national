# Experiment 2: SMOTE-NC reproducibility

## Results (test set unchanged, n=2331)

| Metric | This run | Primary LR | Supplementary ML |
|--------|----------|------------|------------------|
| F1 | 0.488 | 0.514 | 0.488 |
| AUROC | 0.825 | — | 0.825 |

Threshold (train F1-optimal, supplementary grid): 0.65

## Reproducibility

Flag: **reproducible** (tolerance |ΔF1| ≤ 0.01).

Expected supplementary F1 ≈ 0.488. This run F1 = 0.488.
