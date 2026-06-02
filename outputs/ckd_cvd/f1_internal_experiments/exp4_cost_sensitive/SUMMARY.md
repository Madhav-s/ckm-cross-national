# Experiment 4: Cost-sensitive LR sweep

## Setup

- Sample weights: `weight = FN_cost` if positive else `FP_cost` (FP=1).
- `class_weight=None` (no double-counting with balanced weights).
- C tuned by 5-fold CV log-loss on training set (grid [0.001, 0.01, 0.1, 1.0, 10.0]).
- Ratios: [1, 2, 3, 4.636, 5, 7, 10] (includes inverse-prevalence 4.636:1 from train prev 17.7%).

## Best result

| Metric | Value | Delta vs primary LR |
|--------|-------|---------------------|
| F1 | 0.516 | +0.003 |
| AUROC | 0.803 | +0.001 |
| Sensitivity | 0.445 | — |

## Interpretation

F1 peaks at ratio 7.0:1 (differs from inverse-prevalence reference 4.636:1).

F1 range across sweep: 0.489 – 0.516.
