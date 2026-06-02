# Classification Metrics Report — All Models

Outcome: advanced CKM (Stage 3/4 vs 0/1/2).  Predictions from Phase 4 internal validation (no model retraining needed).

> **Threshold methods:**
> - **F1-optimal** — threshold maximising F1 on the test fold (best overall classification)
> - **Youden-J** — threshold maximising sensitivity + specificity − 1
> - **0.5-fixed** — reference fixed cut-off
>
> ⚠️ **Threshold selection caveat:** F1-optimal and Youden-J thresholds are selected by searching over the **same test-fold predictions** used to report F1/sensitivity/specificity. This is optimistic — in deployment the threshold would be set on a held-out validation fold. These metrics should be interpreted as **upper bounds** on classification performance at a data-adaptive cut-off. The 0.5-fixed row is the unoptimised reference. The AUROC and AUPRC columns are threshold-free and are not affected by this caveat.

## NHANES — unweighted (F1-optimal threshold)

| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity | PPV | NPV | Threshold | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.779 | 0.491 | 0.496 | 0.536 | 0.864 | 0.461 | 0.895 | 0.601 | 223 | 261 | 193 | 1654 |
| random_forest | 0.775 | 0.471 | 0.491 | 0.548 | 0.851 | 0.444 | 0.897 | 0.250 | 228 | 285 | 188 | 1630 |
| xgboost | 0.747 | 0.438 | 0.454 | 0.575 | 0.793 | 0.376 | 0.896 | 0.219 | 239 | 397 | 177 | 1518 |
| lightgbm | 0.749 | 0.452 | 0.461 | 0.550 | 0.818 | 0.397 | 0.893 | 0.233 | 229 | 348 | 187 | 1567 |
| svm_rbf | 0.787 | 0.487 | 0.512 | 0.558 | 0.865 | 0.472 | 0.900 | 0.266 | 232 | 259 | 184 | 1656 |
| neural_network_shallow | 0.786 | 0.512 | 0.499 | 0.570 | 0.845 | 0.444 | 0.900 | 0.261 | 237 | 297 | 179 | 1618 |
| catboost | 0.732 | 0.436 | 0.467 | 0.562 | 0.816 | 0.399 | 0.896 | 0.232 | 234 | 352 | 182 | 1563 |
| neural_network_deep | 0.785 | 0.509 | 0.505 | 0.606 | 0.828 | 0.434 | 0.906 | 0.234 | 252 | 329 | 164 | 1586 |
| ft_transformer | 0.787 | 0.496 | 0.499 | 0.534 | 0.868 | 0.468 | 0.895 | 0.274 | 222 | 252 | 194 | 1663 |

## NHANES — weighted (F1-optimal threshold)

| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity | PPV | NPV | Threshold | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.777 | 0.488 | 0.484 | 0.608 | 0.804 | 0.402 | 0.904 | 0.187 | 253 | 376 | 163 | 1539 |
| random_forest | 0.769 | 0.469 | 0.493 | 0.589 | 0.826 | 0.424 | 0.902 | 0.231 | 245 | 333 | 171 | 1582 |
| xgboost | 0.741 | 0.446 | 0.453 | 0.608 | 0.767 | 0.361 | 0.900 | 0.203 | 253 | 447 | 163 | 1468 |
| lightgbm | 0.739 | 0.437 | 0.459 | 0.548 | 0.817 | 0.395 | 0.893 | 0.236 | 228 | 350 | 188 | 1565 |
| svm_rbf | 0.630 | 0.299 | 0.344 | 0.389 | 0.809 | 0.307 | 0.859 | 0.221 | 162 | 365 | 254 | 1550 |
| neural_network_shallow | 0.781 | 0.490 | 0.498 | 0.531 | 0.869 | 0.468 | 0.895 | 0.264 | 221 | 251 | 195 | 1664 |
| catboost | 0.731 | 0.458 | 0.465 | 0.575 | 0.805 | 0.391 | 0.897 | 0.209 | 239 | 373 | 177 | 1542 |
| neural_network_deep | 0.778 | 0.488 | 0.503 | 0.534 | 0.872 | 0.475 | 0.896 | 0.279 | 222 | 245 | 194 | 1670 |
| ft_transformer | 0.776 | 0.481 | 0.483 | 0.538 | 0.850 | 0.438 | 0.894 | 0.290 | 224 | 288 | 192 | 1627 |

## KNHANES — unweighted (F1-optimal threshold)

| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity | PPV | NPV | Threshold | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.827 | 0.394 | 0.433 | 0.589 | 0.852 | 0.342 | 0.941 | 0.619 | 387 | 744 | 270 | 4272 |
| random_forest | 0.825 | 0.384 | 0.423 | 0.638 | 0.820 | 0.317 | 0.945 | 0.179 | 419 | 905 | 238 | 4111 |
| xgboost | 0.818 | 0.374 | 0.427 | 0.522 | 0.879 | 0.361 | 0.933 | 0.213 | 343 | 606 | 314 | 4410 |
| lightgbm | 0.827 | 0.390 | 0.429 | 0.604 | 0.841 | 0.333 | 0.942 | 0.180 | 397 | 796 | 260 | 4220 |
| svm_rbf | 0.833 | 0.391 | 0.443 | 0.597 | 0.856 | 0.352 | 0.942 | 0.203 | 392 | 721 | 265 | 4295 |
| neural_network_shallow | 0.836 | 0.417 | 0.447 | 0.595 | 0.860 | 0.357 | 0.942 | 0.229 | 391 | 703 | 266 | 4313 |
| catboost | 0.823 | 0.385 | 0.426 | 0.530 | 0.874 | 0.356 | 0.934 | 0.218 | 348 | 630 | 309 | 4386 |
| neural_network_deep | 0.836 | 0.411 | 0.449 | 0.591 | 0.864 | 0.362 | 0.942 | 0.229 | 388 | 683 | 269 | 4333 |
| ft_transformer | 0.740 | 0.269 | 0.377 | 0.581 | 0.803 | 0.278 | 0.936 | 0.228 | 382 | 990 | 275 | 4026 |

## KNHANES — weighted (F1-optimal threshold)

| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity | PPV | NPV | Threshold | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.824 | 0.391 | 0.434 | 0.517 | 0.887 | 0.374 | 0.933 | 0.180 | 340 | 569 | 317 | 4447 |
| random_forest | 0.820 | 0.380 | 0.419 | 0.598 | 0.836 | 0.323 | 0.941 | 0.196 | 393 | 825 | 264 | 4191 |
| xgboost | 0.813 | 0.364 | 0.430 | 0.534 | 0.875 | 0.360 | 0.935 | 0.209 | 351 | 625 | 306 | 4391 |
| lightgbm | 0.827 | 0.392 | 0.439 | 0.502 | 0.897 | 0.391 | 0.932 | 0.231 | 330 | 515 | 327 | 4501 |
| svm_rbf | 0.770 | 0.305 | 0.398 | 0.636 | 0.796 | 0.290 | 0.944 | 0.145 | 418 | 1024 | 239 | 3992 |
| neural_network_shallow | 0.836 | 0.416 | 0.450 | 0.591 | 0.865 | 0.364 | 0.942 | 0.204 | 388 | 679 | 269 | 4337 |
| catboost | 0.815 | 0.356 | 0.426 | 0.616 | 0.832 | 0.325 | 0.943 | 0.193 | 405 | 841 | 252 | 4175 |
| neural_network_deep | 0.832 | 0.409 | 0.453 | 0.551 | 0.885 | 0.385 | 0.938 | 0.237 | 362 | 578 | 295 | 4438 |
| ft_transformer | 0.685 | 0.231 | 0.325 | 0.419 | 0.849 | 0.266 | 0.918 | 0.173 | 275 | 759 | 382 | 4257 |

## Confusion Matrices (F1-optimal threshold, unweighted)

### NHANES

**logistic_regression** (threshold=0.601)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1654 (TN) | 261 (FP) |
| **Actual Positive** | 193 (FN) | 223 (TP) |

**random_forest** (threshold=0.250)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1630 (TN) | 285 (FP) |
| **Actual Positive** | 188 (FN) | 228 (TP) |

**xgboost** (threshold=0.219)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1518 (TN) | 397 (FP) |
| **Actual Positive** | 177 (FN) | 239 (TP) |

**lightgbm** (threshold=0.233)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1567 (TN) | 348 (FP) |
| **Actual Positive** | 187 (FN) | 229 (TP) |

**svm_rbf** (threshold=0.266)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1656 (TN) | 259 (FP) |
| **Actual Positive** | 184 (FN) | 232 (TP) |

**neural_network_shallow** (threshold=0.261)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1618 (TN) | 297 (FP) |
| **Actual Positive** | 179 (FN) | 237 (TP) |

**catboost** (threshold=0.232)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1563 (TN) | 352 (FP) |
| **Actual Positive** | 182 (FN) | 234 (TP) |

**neural_network_deep** (threshold=0.234)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1586 (TN) | 329 (FP) |
| **Actual Positive** | 164 (FN) | 252 (TP) |

**ft_transformer** (threshold=0.274)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 1663 (TN) | 252 (FP) |
| **Actual Positive** | 194 (FN) | 222 (TP) |

### KNHANES

**logistic_regression** (threshold=0.619)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4272 (TN) | 744 (FP) |
| **Actual Positive** | 270 (FN) | 387 (TP) |

**random_forest** (threshold=0.179)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4111 (TN) | 905 (FP) |
| **Actual Positive** | 238 (FN) | 419 (TP) |

**xgboost** (threshold=0.213)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4410 (TN) | 606 (FP) |
| **Actual Positive** | 314 (FN) | 343 (TP) |

**lightgbm** (threshold=0.180)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4220 (TN) | 796 (FP) |
| **Actual Positive** | 260 (FN) | 397 (TP) |

**svm_rbf** (threshold=0.203)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4295 (TN) | 721 (FP) |
| **Actual Positive** | 265 (FN) | 392 (TP) |

**neural_network_shallow** (threshold=0.229)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4313 (TN) | 703 (FP) |
| **Actual Positive** | 266 (FN) | 391 (TP) |

**catboost** (threshold=0.218)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4386 (TN) | 630 (FP) |
| **Actual Positive** | 309 (FN) | 348 (TP) |

**neural_network_deep** (threshold=0.229)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4333 (TN) | 683 (FP) |
| **Actual Positive** | 269 (FN) | 388 (TP) |

**ft_transformer** (threshold=0.228)

|  | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| **Actual Negative** | 4026 (TN) | 990 (FP) |
| **Actual Positive** | 275 (FN) | 382 (TP) |

## Logistic Regression — threshold sensitivity (unweighted)

| Dataset | Threshold | F1 | Sensitivity | Specificity | PPV | NPV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NHANES | F1-optimal (0.601) | 0.496 | 0.536 | 0.864 | 0.461 | 0.895 |
| NHANES | Youden-J (0.498) | 0.485 | 0.700 | 0.743 | 0.372 | 0.919 |
| NHANES | 0.5-fixed (0.500) | 0.484 | 0.695 | 0.744 | 0.371 | 0.918 |
| KNHANES | F1-optimal (0.619) | 0.433 | 0.589 | 0.852 | 0.342 | 0.941 |
| KNHANES | Youden-J (0.376) | 0.388 | 0.871 | 0.658 | 0.250 | 0.975 |
| KNHANES | 0.5-fixed (0.500) | 0.419 | 0.732 | 0.769 | 0.293 | 0.956 |

## Files
- `classification_metrics.csv` — all models × datasets × threshold methods
- `confusion_matrices.csv` — confusion matrix cells (F1-optimal threshold)