WARNING — READ THIS FIRST

This experiment manipulates the test set distribution. The resulting
F1 score is NOT comparable to the primary F1. F1 is mathematically
dependent on positive class proportion in the evaluation set; removing
true negatives artificially raises the positive proportion, which
mechanically inflates PPV and therefore F1, with NO change to the
underlying model or its actual discriminative ability.

This number reflects "F1 on an artificially enriched test population,"
not "model improvement." Do not present this number in any document
without this caveat. This experiment is for internal curiosity only.

The correct interpretation: this shows what F1 WOULD be in a
hypothetical population where CKD prevalence was higher. It does NOT
show that any modeling change improved the model.


# Experiment 3: Test-set TN reduction (50%)

## Results (model unchanged; fixed threshold 0.60)

| Metric | Reduced test | Primary (full test) |
|--------|--------------|---------------------|
| Test N | 1387 | 2331 |
| Prevalence | 31.9% | 19.0% |
| F1 | 0.596 | 0.514 |
| AUROC | 0.792 | — |
| Sensitivity | 0.588 | — |
| Specificity | 0.820 | — |
| PPV | 0.605 | — |

## Interpretation

The F1 increase (Δ = +0.082) is **mechanical**, not real model improvement.
AUROC shift (-0.010) reflects the altered test population.
