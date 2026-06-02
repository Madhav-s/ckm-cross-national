# Cross-prediction summary

Baseline: logistic regression on intersection features. Augmented: same features plus auxiliary predicted CKD-lab probability (5-fold OOF on training set; source-trained CKD model at test for transport scenarios).

**Measurement asymmetry:** NHANES CVD includes CHD and heart failure self-report; KNHANES CVD is MI, angina, and stroke only. Cross-national transport therefore mixes outcome definitions as well as predictor distributions; interpret KNHANES→NHANES and NHANES→KNHANES comparisons accordingly.

**Stage 4 target:** composite `cvd OR egfr<30` (see `outcome_definitions.py`).

## Key AUROC results

| scenario          | target_outcome   | model_spec    | metric   | threshold_type   |   threshold_value |   point_estimate |   ci_lower |   ci_upper |
|:------------------|:-----------------|:--------------|:---------|:-----------------|------------------:|-----------------:|-----------:|-----------:|
| nhanes_internal   | stage4_ckm       | baseline      | auroc    | probabilistic    |               nan |         0.772083 |   0.735144 |   0.809414 |
| nhanes_internal   | stage4_ckm       | ckd_augmented | auroc    | probabilistic    |               nan |         0.772951 |   0.736165 |   0.810448 |
| nhanes_internal   | cvd              | baseline      | auroc    | probabilistic    |               nan |         0.762523 |   0.722503 |   0.800966 |
| nhanes_internal   | cvd              | ckd_augmented | auroc    | probabilistic    |               nan |         0.76179  |   0.720472 |   0.800616 |
| knhanes_internal  | stage4_ckm       | baseline      | auroc    | probabilistic    |               nan |         0.881571 |   0.859103 |   0.902046 |
| knhanes_internal  | stage4_ckm       | ckd_augmented | auroc    | probabilistic    |               nan |         0.881801 |   0.859462 |   0.902354 |
| knhanes_internal  | cvd              | baseline      | auroc    | probabilistic    |               nan |         0.883929 |   0.861119 |   0.904324 |
| knhanes_internal  | cvd              | ckd_augmented | auroc    | probabilistic    |               nan |         0.884096 |   0.860853 |   0.904717 |
| nhanes_to_knhanes | stage4_ckm       | baseline      | auroc    | probabilistic    |               nan |         0.877825 |   0.86045  |   0.895111 |
| nhanes_to_knhanes | stage4_ckm       | ckd_augmented | auroc    | probabilistic    |               nan |         0.878023 |   0.860353 |   0.895246 |
| nhanes_to_knhanes | cvd              | baseline      | auroc    | probabilistic    |               nan |         0.878508 |   0.859853 |   0.896317 |
| nhanes_to_knhanes | cvd              | ckd_augmented | auroc    | probabilistic    |               nan |         0.877687 |   0.858982 |   0.895602 |
| knhanes_to_nhanes | stage4_ckm       | baseline      | auroc    | probabilistic    |               nan |         0.809091 |   0.783253 |   0.835192 |
| knhanes_to_nhanes | stage4_ckm       | ckd_augmented | auroc    | probabilistic    |               nan |         0.809319 |   0.783448 |   0.835462 |
| knhanes_to_nhanes | cvd              | baseline      | auroc    | probabilistic    |               nan |         0.811989 |   0.785123 |   0.839599 |
| knhanes_to_nhanes | cvd              | ckd_augmented | auroc    | probabilistic    |               nan |         0.813518 |   0.786867 |   0.840746 |

## Paired AUROC deltas (augmented − baseline)

| scenario          | target_outcome   | model_spec                 | metric      | threshold_type   |   threshold_value |   point_estimate |     ci_lower |    ci_upper |
|:------------------|:-----------------|:---------------------------|:------------|:-----------------|------------------:|-----------------:|-------------:|------------:|
| nhanes_internal   | stage4_ckm       | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |      0.000707761 | -0.00539483  | 0.00735248  |
| nhanes_internal   | cvd              | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |     -0.000807826 | -0.00548409  | 0.00370061  |
| knhanes_internal  | stage4_ckm       | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |      0.000288257 | -0.000288415 | 0.000918408 |
| knhanes_internal  | cvd              | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |      0.000127162 | -0.00043076  | 0.000666256 |
| nhanes_to_knhanes | stage4_ckm       | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |      0.000206343 | -0.00143457  | 0.00188424  |
| nhanes_to_knhanes | cvd              | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |     -0.000717087 | -0.00192662  | 0.000386347 |
| knhanes_to_nhanes | stage4_ckm       | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |      0.000370543 | -0.000986973 | 0.00165742  |
| knhanes_to_nhanes | cvd              | delta_auroc_aug_minus_base | auroc_delta | probabilistic    |               nan |      0.00141741  | -0.000238548 | 0.00302356  |