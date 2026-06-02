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
