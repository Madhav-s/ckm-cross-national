# Complete test-set results inventory

Auto-generated summary of **all 9 models × outcomes × cohorts** stored in the repo.
Includes metrics not in the manuscript primary tables.

## Pipelines covered

| Pipeline | Outcomes | Source |
| --- | --- | --- |
| **CKD/CVD (manuscript)** | `ckd_lab`, `cvd`, `stage4_ckm` | `manuscript/tables/supplementary_table_s1_all_models.csv` |
| **Advanced CKM (Phase 4)** | Stage 3–4 vs 0–2 | `outputs/classification_report/`, `outputs/phase4_internal/` |
| **Transport** | CKD/CVD/Stage4 cross-cohort | `outputs/ckd_cvd/transport/transport_metrics.csv` |
| **Cross-prediction** | Train one outcome, test another | `outputs/ckd_cvd/cross_prediction/` |

---

## CKD (lab-based) (`ckd_lab`)

### NHANES — threshold: `f1_optimal`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.514 | 0.588 | 0.836 | 0.456 | 0.897 | 260.000 | 310.000 | 182.000 | 1579.000 | 0.600 |
| Random forest | 0.506 | 0.489 | 0.897 | 0.526 | 0.882 | 216.000 | 195.000 | 226.000 | 1694.000 | 0.340 |
| XGBoost | 0.471 | 0.428 | 0.909 | 0.524 | 0.872 | 189.000 | 172.000 | 253.000 | 1717.000 | 0.320 |
| LightGBM | 0.502 | 0.514 | 0.875 | 0.490 | 0.885 | 227.000 | 236.000 | 215.000 | 1653.000 | 0.280 |
| SVM (RBF) | 0.510 | 0.486 | 0.902 | 0.536 | 0.882 | 215.000 | 186.000 | 227.000 | 1703.000 | 0.350 |
| Neural net (shallow) | 0.487 | 0.439 | 0.915 | 0.548 | 0.875 | 194.000 | 160.000 | 248.000 | 1729.000 | 0.360 |
| CatBoost | 0.502 | 0.482 | 0.897 | 0.523 | 0.881 | 213.000 | 194.000 | 229.000 | 1695.000 | 0.310 |
| Neural net (deep) | 0.502 | 0.459 | 0.913 | 0.553 | 0.878 | 203.000 | 164.000 | 239.000 | 1725.000 | 0.340 |
| FT-Transformer | 0.481 | 0.428 | 0.918 | 0.549 | 0.873 | 189.000 | 155.000 | 253.000 | 1734.000 | 0.360 |


### NHANES — threshold: `youden_train`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.517 | 0.649 | 0.798 | 0.430 | 0.907 | 287.000 | 381.000 | 155.000 | 1508.000 | 0.559 |
| Random forest | 0.514 | 0.735 | 0.737 | 0.395 | 0.922 | 325.000 | 497.000 | 117.000 | 1392.000 | 0.181 |
| XGBoost | 0.504 | 0.548 | 0.853 | 0.466 | 0.890 | 242.000 | 277.000 | 200.000 | 1612.000 | 0.243 |
| LightGBM | 0.519 | 0.706 | 0.763 | 0.411 | 0.917 | 312.000 | 448.000 | 130.000 | 1441.000 | 0.189 |
| SVM (RBF) | 0.515 | 0.706 | 0.758 | 0.406 | 0.917 | 312.000 | 457.000 | 130.000 | 1432.000 | 0.198 |
| Neural net (shallow) | 0.488 | 0.758 | 0.684 | 0.359 | 0.924 | 335.000 | 597.000 | 107.000 | 1292.000 | 0.170 |
| CatBoost | 0.511 | 0.638 | 0.799 | 0.426 | 0.904 | 282.000 | 380.000 | 160.000 | 1509.000 | 0.220 |
| Neural net (deep) | 0.517 | 0.683 | 0.776 | 0.416 | 0.913 | 302.000 | 424.000 | 140.000 | 1465.000 | 0.181 |
| FT-Transformer | 0.526 | 0.756 | 0.738 | 0.403 | 0.928 | 334.000 | 495.000 | 108.000 | 1394.000 | 0.133 |


### NHANES — threshold: `fixed_0.5`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.509 | 0.740 | 0.727 | 0.388 | 0.923 | 327.000 | 515.000 | 115.000 | 1374.000 | 0.500 |
| Random forest | 0.332 | 0.224 | 0.970 | 0.639 | 0.842 | 99.000 | 56.000 | 343.000 | 1833.000 | 0.500 |
| XGBoost | 0.292 | 0.188 | 0.977 | 0.654 | 0.837 | 83.000 | 44.000 | 359.000 | 1845.000 | 0.500 |
| LightGBM | 0.325 | 0.213 | 0.978 | 0.691 | 0.841 | 94.000 | 42.000 | 348.000 | 1847.000 | 0.500 |
| SVM (RBF) | 0.367 | 0.256 | 0.968 | 0.653 | 0.848 | 113.000 | 60.000 | 329.000 | 1829.000 | 0.500 |
| Neural net (shallow) | 0.400 | 0.274 | 0.978 | 0.742 | 0.852 | 121.000 | 42.000 | 321.000 | 1847.000 | 0.500 |
| CatBoost | 0.292 | 0.181 | 0.986 | 0.755 | 0.837 | 80.000 | 26.000 | 362.000 | 1863.000 | 0.500 |
| Neural net (deep) | 0.417 | 0.305 | 0.962 | 0.655 | 0.856 | 135.000 | 71.000 | 307.000 | 1818.000 | 0.500 |
| FT-Transformer | 0.394 | 0.290 | 0.958 | 0.618 | 0.852 | 128.000 | 79.000 | 314.000 | 1810.000 | 0.500 |


### NHANES — threshold: `fixed_0.3`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.420 | 0.912 | 0.433 | 0.273 | 0.954 | 403.000 | 1072.000 | 39.000 | 817.000 | 0.300 |
| Random forest | 0.519 | 0.550 | 0.867 | 0.492 | 0.892 | 243.000 | 251.000 | 199.000 | 1638.000 | 0.300 |
| XGBoost | 0.482 | 0.455 | 0.899 | 0.513 | 0.876 | 201.000 | 191.000 | 241.000 | 1698.000 | 0.300 |
| LightGBM | 0.498 | 0.482 | 0.894 | 0.516 | 0.881 | 213.000 | 200.000 | 229.000 | 1689.000 | 0.300 |
| SVM (RBF) | 0.516 | 0.545 | 0.867 | 0.489 | 0.891 | 241.000 | 252.000 | 201.000 | 1637.000 | 0.300 |
| Neural net (shallow) | 0.509 | 0.536 | 0.867 | 0.485 | 0.889 | 237.000 | 252.000 | 205.000 | 1637.000 | 0.300 |
| CatBoost | 0.505 | 0.495 | 0.891 | 0.515 | 0.883 | 219.000 | 206.000 | 223.000 | 1683.000 | 0.300 |
| Neural net (deep) | 0.513 | 0.502 | 0.893 | 0.524 | 0.885 | 222.000 | 202.000 | 220.000 | 1687.000 | 0.300 |
| FT-Transformer | 0.505 | 0.500 | 0.887 | 0.509 | 0.884 | 221.000 | 213.000 | 221.000 | 1676.000 | 0.300 |


### KNHANES — threshold: `f1_optimal`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.443 | 0.463 | 0.934 | 0.425 | 0.943 | 251.000 | 340.000 | 291.000 | 4791.000 | 0.740 |
| Random forest | 0.414 | 0.393 | 0.947 | 0.438 | 0.937 | 213.000 | 273.000 | 329.000 | 4858.000 | 0.290 |
| XGBoost | 0.415 | 0.415 | 0.938 | 0.414 | 0.938 | 225.000 | 318.000 | 317.000 | 4813.000 | 0.260 |
| LightGBM | 0.415 | 0.494 | 0.906 | 0.357 | 0.944 | 268.000 | 482.000 | 274.000 | 4649.000 | 0.220 |
| SVM (RBF) | 0.434 | 0.408 | 0.950 | 0.463 | 0.938 | 221.000 | 256.000 | 321.000 | 4875.000 | 0.310 |
| Neural net (shallow) | 0.440 | 0.439 | 0.941 | 0.441 | 0.941 | 238.000 | 302.000 | 304.000 | 4829.000 | 0.270 |
| CatBoost | 0.412 | 0.399 | 0.943 | 0.426 | 0.937 | 216.000 | 291.000 | 326.000 | 4840.000 | 0.280 |
| Neural net (deep) | 0.435 | 0.411 | 0.949 | 0.462 | 0.939 | 223.000 | 260.000 | 319.000 | 4871.000 | 0.300 |
| FT-Transformer | 0.435 | 0.513 | 0.911 | 0.378 | 0.947 | 278.000 | 458.000 | 264.000 | 4673.000 | 0.230 |


### KNHANES — threshold: `youden_train`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.336 | 0.732 | 0.722 | 0.218 | 0.962 | 397.000 | 1424.000 | 145.000 | 3707.000 | 0.474 |
| Random forest | 0.384 | 0.696 | 0.796 | 0.265 | 0.961 | 377.000 | 1046.000 | 165.000 | 4085.000 | 0.147 |
| XGBoost | 0.402 | 0.546 | 0.876 | 0.318 | 0.948 | 296.000 | 636.000 | 246.000 | 4495.000 | 0.184 |
| LightGBM | 0.371 | 0.686 | 0.788 | 0.254 | 0.960 | 372.000 | 1090.000 | 170.000 | 4041.000 | 0.126 |
| SVM (RBF) | 0.386 | 0.659 | 0.814 | 0.273 | 0.958 | 357.000 | 953.000 | 185.000 | 4178.000 | 0.142 |
| Neural net (shallow) | 0.341 | 0.784 | 0.702 | 0.218 | 0.969 | 425.000 | 1529.000 | 117.000 | 3602.000 | 0.100 |
| CatBoost | 0.381 | 0.666 | 0.807 | 0.267 | 0.958 | 361.000 | 991.000 | 181.000 | 4140.000 | 0.144 |
| Neural net (deep) | 0.366 | 0.694 | 0.779 | 0.249 | 0.960 | 376.000 | 1134.000 | 166.000 | 3997.000 | 0.124 |
| FT-Transformer | 0.336 | 0.764 | 0.706 | 0.216 | 0.966 | 414.000 | 1507.000 | 128.000 | 3624.000 | 0.083 |


### KNHANES — threshold: `fixed_0.5`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.346 | 0.710 | 0.746 | 0.228 | 0.961 | 385.000 | 1301.000 | 157.000 | 3830.000 | 0.500 |
| Random forest | 0.216 | 0.127 | 0.995 | 0.719 | 0.915 | 69.000 | 27.000 | 473.000 | 5104.000 | 0.500 |
| XGBoost | 0.279 | 0.177 | 0.990 | 0.653 | 0.919 | 96.000 | 51.000 | 446.000 | 5080.000 | 0.500 |
| LightGBM | 0.287 | 0.183 | 0.991 | 0.673 | 0.920 | 99.000 | 48.000 | 443.000 | 5083.000 | 0.500 |
| SVM (RBF) | 0.254 | 0.159 | 0.990 | 0.632 | 0.918 | 86.000 | 50.000 | 456.000 | 5081.000 | 0.500 |
| Neural net (shallow) | 0.258 | 0.159 | 0.992 | 0.688 | 0.918 | 86.000 | 39.000 | 456.000 | 5092.000 | 0.500 |
| CatBoost | 0.266 | 0.162 | 0.994 | 0.733 | 0.918 | 88.000 | 32.000 | 454.000 | 5099.000 | 0.500 |
| Neural net (deep) | 0.335 | 0.227 | 0.986 | 0.637 | 0.924 | 123.000 | 70.000 | 419.000 | 5061.000 | 0.500 |
| FT-Transformer | 0.226 | 0.135 | 0.994 | 0.695 | 0.916 | 73.000 | 32.000 | 469.000 | 5099.000 | 0.500 |


### KNHANES — threshold: `fixed_0.3`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.273 | 0.886 | 0.514 | 0.161 | 0.977 | 480.000 | 2496.000 | 62.000 | 2635.000 | 0.300 |
| Random forest | 0.415 | 0.378 | 0.953 | 0.460 | 0.936 | 205.000 | 241.000 | 337.000 | 4890.000 | 0.300 |
| XGBoost | 0.401 | 0.358 | 0.955 | 0.456 | 0.934 | 194.000 | 231.000 | 348.000 | 4900.000 | 0.300 |
| LightGBM | 0.404 | 0.371 | 0.951 | 0.445 | 0.935 | 201.000 | 251.000 | 341.000 | 4880.000 | 0.300 |
| SVM (RBF) | 0.429 | 0.410 | 0.947 | 0.449 | 0.938 | 222.000 | 272.000 | 320.000 | 4859.000 | 0.300 |
| Neural net (shallow) | 0.432 | 0.397 | 0.954 | 0.475 | 0.937 | 215.000 | 238.000 | 327.000 | 4893.000 | 0.300 |
| CatBoost | 0.406 | 0.373 | 0.951 | 0.447 | 0.935 | 202.000 | 250.000 | 340.000 | 4881.000 | 0.300 |
| Neural net (deep) | 0.435 | 0.411 | 0.949 | 0.462 | 0.939 | 223.000 | 260.000 | 319.000 | 4871.000 | 0.300 |
| FT-Transformer | 0.439 | 0.411 | 0.951 | 0.469 | 0.939 | 223.000 | 252.000 | 319.000 | 4879.000 | 0.300 |


## CVD (`cvd`)

### NHANES — threshold: `f1_optimal`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.432 | 0.651 | 0.813 | 0.323 | 0.944 | 183.000 | 384.000 | 98.000 | 1666.000 | 0.620 |
| Random forest | 0.418 | 0.491 | 0.882 | 0.363 | 0.927 | 138.000 | 242.000 | 143.000 | 1808.000 | 0.250 |
| XGBoost | 0.296 | 0.246 | 0.943 | 0.373 | 0.901 | 69.000 | 116.000 | 212.000 | 1934.000 | 0.320 |
| LightGBM | 0.312 | 0.288 | 0.923 | 0.339 | 0.904 | 81.000 | 158.000 | 200.000 | 1892.000 | 0.310 |
| SVM (RBF) | 0.387 | 0.388 | 0.915 | 0.385 | 0.916 | 109.000 | 174.000 | 172.000 | 1876.000 | 0.310 |
| Neural net (shallow) | 0.438 | 0.548 | 0.869 | 0.365 | 0.933 | 154.000 | 268.000 | 127.000 | 1782.000 | 0.310 |
| CatBoost | 0.294 | 0.267 | 0.925 | 0.328 | 0.902 | 75.000 | 154.000 | 206.000 | 1896.000 | 0.310 |
| Neural net (deep) | 0.417 | 0.541 | 0.856 | 0.339 | 0.931 | 152.000 | 296.000 | 129.000 | 1754.000 | 0.260 |
| FT-Transformer | 0.230 | 0.893 | 0.197 | 0.132 | 0.931 | 251.000 | 1647.000 | 30.000 | 403.000 | 0.110 |


### NHANES — threshold: `youden_train`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.403 | 0.786 | 0.710 | 0.271 | 0.960 | 221.000 | 594.000 | 60.000 | 1456.000 | 0.483 |
| Random forest | 0.413 | 0.765 | 0.734 | 0.283 | 0.958 | 215.000 | 545.000 | 66.000 | 1505.000 | 0.144 |
| XGBoost | 0.323 | 0.302 | 0.921 | 0.346 | 0.906 | 85.000 | 161.000 | 196.000 | 1889.000 | 0.292 |
| LightGBM | 0.408 | 0.537 | 0.850 | 0.329 | 0.931 | 151.000 | 308.000 | 130.000 | 1742.000 | 0.220 |
| SVM (RBF) | 0.396 | 0.712 | 0.742 | 0.275 | 0.949 | 200.000 | 528.000 | 81.000 | 1522.000 | 0.142 |
| Neural net (shallow) | 0.405 | 0.794 | 0.709 | 0.272 | 0.962 | 223.000 | 597.000 | 58.000 | 1453.000 | 0.155 |
| CatBoost | 0.356 | 0.377 | 0.898 | 0.337 | 0.913 | 106.000 | 209.000 | 175.000 | 1841.000 | 0.271 |
| Neural net (deep) | 0.411 | 0.740 | 0.744 | 0.284 | 0.954 | 208.000 | 524.000 | 73.000 | 1526.000 | 0.158 |
| FT-Transformer | 0.225 | 0.733 | 0.346 | 0.133 | 0.904 | 206.000 | 1341.000 | 75.000 | 709.000 | 0.114 |


### NHANES — threshold: `fixed_0.5`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.411 | 0.779 | 0.724 | 0.279 | 0.960 | 219.000 | 565.000 | 62.000 | 1485.000 | 0.500 |
| Random forest | 0.113 | 0.064 | 0.990 | 0.474 | 0.885 | 18.000 | 20.000 | 263.000 | 2030.000 | 0.500 |
| XGBoost | 0.071 | 0.039 | 0.990 | 0.355 | 0.883 | 11.000 | 20.000 | 270.000 | 2030.000 | 0.500 |
| LightGBM | 0.095 | 0.053 | 0.990 | 0.417 | 0.884 | 15.000 | 21.000 | 266.000 | 2029.000 | 0.500 |
| SVM (RBF) | 0.123 | 0.071 | 0.989 | 0.465 | 0.886 | 20.000 | 23.000 | 261.000 | 2027.000 | 0.500 |
| Neural net (shallow) | 0.027 | 0.014 | 0.997 | 0.400 | 0.881 | 4.000 | 6.000 | 277.000 | 2044.000 | 0.500 |
| CatBoost | 0.027 | 0.014 | 0.996 | 0.308 | 0.881 | 4.000 | 9.000 | 277.000 | 2041.000 | 0.500 |
| Neural net (deep) | 0.000 | 0.000 | 1.000 | 0.000 | 0.879 | 0.000 | 0.000 | 281.000 | 2050.000 | 0.500 |
| FT-Transformer | 0.000 | 0.000 | 1.000 | 0.000 | 0.879 | 0.000 | 0.000 | 281.000 | 2050.000 | 0.500 |


### NHANES — threshold: `fixed_0.3`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.346 | 0.900 | 0.548 | 0.214 | 0.976 | 253.000 | 927.000 | 28.000 | 1123.000 | 0.300 |
| Random forest | 0.375 | 0.370 | 0.918 | 0.381 | 0.914 | 104.000 | 169.000 | 177.000 | 1881.000 | 0.300 |
| XGBoost | 0.318 | 0.285 | 0.931 | 0.360 | 0.905 | 80.000 | 142.000 | 201.000 | 1908.000 | 0.300 |
| LightGBM | 0.320 | 0.306 | 0.917 | 0.335 | 0.906 | 86.000 | 171.000 | 195.000 | 1879.000 | 0.300 |
| SVM (RBF) | 0.404 | 0.420 | 0.910 | 0.389 | 0.920 | 118.000 | 185.000 | 163.000 | 1865.000 | 0.300 |
| Neural net (shallow) | 0.442 | 0.577 | 0.859 | 0.358 | 0.937 | 162.000 | 290.000 | 119.000 | 1760.000 | 0.300 |
| CatBoost | 0.318 | 0.302 | 0.918 | 0.336 | 0.906 | 85.000 | 168.000 | 196.000 | 1882.000 | 0.300 |
| Neural net (deep) | 0.423 | 0.463 | 0.900 | 0.389 | 0.924 | 130.000 | 204.000 | 151.000 | 1846.000 | 0.300 |
| FT-Transformer | 0.000 | 0.000 | 1.000 | 0.000 | 0.879 | 0.000 | 0.000 | 281.000 | 2050.000 | 0.300 |


### KNHANES — threshold: `f1_optimal`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.268 | 0.380 | 0.925 | 0.207 | 0.966 | 106.000 | 406.000 | 173.000 | 4988.000 | 0.780 |
| Random forest | 0.267 | 0.308 | 0.948 | 0.236 | 0.964 | 86.000 | 278.000 | 193.000 | 5116.000 | 0.200 |
| XGBoost | 0.199 | 0.158 | 0.978 | 0.270 | 0.957 | 44.000 | 119.000 | 235.000 | 5275.000 | 0.240 |
| LightGBM | 0.234 | 0.229 | 0.962 | 0.240 | 0.960 | 64.000 | 203.000 | 215.000 | 5191.000 | 0.190 |
| SVM (RBF) | 0.244 | 0.283 | 0.946 | 0.215 | 0.962 | 79.000 | 289.000 | 200.000 | 5105.000 | 0.170 |
| Neural net (shallow) | 0.277 | 0.341 | 0.942 | 0.233 | 0.965 | 95.000 | 313.000 | 184.000 | 5081.000 | 0.190 |
| CatBoost | 0.248 | 0.229 | 0.968 | 0.270 | 0.960 | 64.000 | 173.000 | 215.000 | 5221.000 | 0.200 |
| Neural net (deep) | 0.256 | 0.376 | 0.919 | 0.194 | 0.966 | 105.000 | 435.000 | 174.000 | 4959.000 | 0.170 |
| FT-Transformer | 0.006 | 0.004 | 0.994 | 0.029 | 0.951 | 1.000 | 33.000 | 278.000 | 5361.000 | 0.050 |


### KNHANES — threshold: `youden_train`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.225 | 0.821 | 0.717 | 0.130 | 0.987 | 229.000 | 1527.000 | 50.000 | 3867.000 | 0.478 |
| Random forest | 0.266 | 0.670 | 0.826 | 0.166 | 0.980 | 187.000 | 939.000 | 92.000 | 4455.000 | 0.080 |
| XGBoost | 0.257 | 0.387 | 0.916 | 0.193 | 0.967 | 108.000 | 452.000 | 171.000 | 4942.000 | 0.143 |
| LightGBM | 0.262 | 0.495 | 0.882 | 0.178 | 0.971 | 138.000 | 636.000 | 141.000 | 4758.000 | 0.119 |
| SVM (RBF) | 0.250 | 0.581 | 0.842 | 0.160 | 0.975 | 162.000 | 853.000 | 117.000 | 4541.000 | 0.093 |
| Neural net (shallow) | 0.225 | 0.789 | 0.730 | 0.131 | 0.985 | 220.000 | 1456.000 | 59.000 | 3938.000 | 0.061 |
| CatBoost | 0.305 | 0.491 | 0.911 | 0.221 | 0.972 | 137.000 | 482.000 | 142.000 | 4912.000 | 0.135 |
| Neural net (deep) | 0.232 | 0.774 | 0.746 | 0.136 | 0.985 | 216.000 | 1370.000 | 63.000 | 4024.000 | 0.064 |
| FT-Transformer | 0.100 | 0.799 | 0.265 | 0.053 | 0.962 | 223.000 | 3965.000 | 56.000 | 1429.000 | 0.048 |


### KNHANES — threshold: `fixed_0.5`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.232 | 0.810 | 0.733 | 0.136 | 0.987 | 226.000 | 1440.000 | 53.000 | 3954.000 | 0.500 |
| Random forest | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| XGBoost | 0.007 | 0.004 | 1.000 | 0.500 | 0.951 | 1.000 | 1.000 | 278.000 | 5393.000 | 0.500 |
| LightGBM | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| SVM (RBF) | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| Neural net (shallow) | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| CatBoost | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| Neural net (deep) | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| FT-Transformer | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |


### KNHANES — threshold: `fixed_0.3`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.186 | 0.935 | 0.579 | 0.103 | 0.994 | 261.000 | 2269.000 | 18.000 | 3125.000 | 0.300 |
| Random forest | 0.179 | 0.125 | 0.986 | 0.315 | 0.956 | 35.000 | 76.000 | 244.000 | 5318.000 | 0.300 |
| XGBoost | 0.106 | 0.065 | 0.992 | 0.300 | 0.954 | 18.000 | 42.000 | 261.000 | 5352.000 | 0.300 |
| LightGBM | 0.045 | 0.025 | 0.995 | 0.206 | 0.952 | 7.000 | 27.000 | 272.000 | 5367.000 | 0.300 |
| SVM (RBF) | 0.033 | 0.018 | 0.996 | 0.208 | 0.951 | 5.000 | 19.000 | 274.000 | 5375.000 | 0.300 |
| Neural net (shallow) | 0.080 | 0.047 | 0.994 | 0.277 | 0.953 | 13.000 | 34.000 | 266.000 | 5360.000 | 0.300 |
| CatBoost | 0.046 | 0.025 | 0.996 | 0.250 | 0.952 | 7.000 | 21.000 | 272.000 | 5373.000 | 0.300 |
| Neural net (deep) | 0.095 | 0.057 | 0.992 | 0.276 | 0.953 | 16.000 | 42.000 | 263.000 | 5352.000 | 0.300 |
| FT-Transformer | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.300 |


## Stage 4 CKM (`stage4_ckm`)

### NHANES — threshold: `f1_optimal`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.424 | 0.644 | 0.809 | 0.316 | 0.943 | 181.000 | 392.000 | 100.000 | 1658.000 | 0.620 |
| Random forest | 0.418 | 0.520 | 0.868 | 0.350 | 0.929 | 146.000 | 271.000 | 135.000 | 1779.000 | 0.230 |
| XGBoost | 0.326 | 0.302 | 0.924 | 0.353 | 0.906 | 85.000 | 156.000 | 196.000 | 1894.000 | 0.290 |
| LightGBM | 0.344 | 0.327 | 0.921 | 0.362 | 0.909 | 92.000 | 162.000 | 189.000 | 1888.000 | 0.300 |
| SVM (RBF) | 0.386 | 0.381 | 0.919 | 0.391 | 0.915 | 107.000 | 167.000 | 174.000 | 1883.000 | 0.320 |
| Neural net (shallow) | 0.426 | 0.541 | 0.863 | 0.351 | 0.932 | 152.000 | 281.000 | 129.000 | 1769.000 | 0.290 |
| CatBoost | 0.315 | 0.281 | 0.931 | 0.357 | 0.904 | 79.000 | 142.000 | 202.000 | 1908.000 | 0.320 |
| Neural net (deep) | 0.432 | 0.687 | 0.796 | 0.315 | 0.949 | 193.000 | 419.000 | 88.000 | 1631.000 | 0.210 |
| FT-Transformer | 0.426 | 0.527 | 0.870 | 0.357 | 0.931 | 148.000 | 266.000 | 133.000 | 1784.000 | 0.260 |


### NHANES — threshold: `youden_train`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.391 | 0.858 | 0.653 | 0.253 | 0.971 | 241.000 | 712.000 | 40.000 | 1338.000 | 0.426 |
| Random forest | 0.409 | 0.737 | 0.744 | 0.283 | 0.954 | 207.000 | 525.000 | 74.000 | 1525.000 | 0.160 |
| XGBoost | 0.347 | 0.367 | 0.898 | 0.330 | 0.912 | 103.000 | 209.000 | 178.000 | 1841.000 | 0.259 |
| LightGBM | 0.394 | 0.516 | 0.849 | 0.319 | 0.928 | 145.000 | 310.000 | 136.000 | 1740.000 | 0.230 |
| SVM (RBF) | 0.416 | 0.740 | 0.751 | 0.290 | 0.955 | 208.000 | 510.000 | 73.000 | 1540.000 | 0.147 |
| Neural net (shallow) | 0.415 | 0.769 | 0.734 | 0.284 | 0.959 | 216.000 | 545.000 | 65.000 | 1505.000 | 0.174 |
| CatBoost | 0.384 | 0.530 | 0.831 | 0.300 | 0.928 | 149.000 | 347.000 | 132.000 | 1703.000 | 0.219 |
| Neural net (deep) | 0.379 | 0.808 | 0.664 | 0.248 | 0.962 | 227.000 | 689.000 | 54.000 | 1361.000 | 0.121 |
| FT-Transformer | 0.411 | 0.751 | 0.740 | 0.283 | 0.956 | 211.000 | 534.000 | 70.000 | 1516.000 | 0.166 |


### NHANES — threshold: `fixed_0.5`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.401 | 0.772 | 0.715 | 0.271 | 0.958 | 217.000 | 585.000 | 64.000 | 1465.000 | 0.500 |
| Random forest | 0.065 | 0.036 | 0.993 | 0.400 | 0.882 | 10.000 | 15.000 | 271.000 | 2035.000 | 0.500 |
| XGBoost | 0.065 | 0.036 | 0.992 | 0.385 | 0.882 | 10.000 | 16.000 | 271.000 | 2034.000 | 0.500 |
| LightGBM | 0.072 | 0.039 | 0.993 | 0.440 | 0.883 | 11.000 | 14.000 | 270.000 | 2036.000 | 0.500 |
| SVM (RBF) | 0.138 | 0.082 | 0.985 | 0.434 | 0.887 | 23.000 | 30.000 | 258.000 | 2020.000 | 0.500 |
| Neural net (shallow) | 0.028 | 0.014 | 0.999 | 0.571 | 0.881 | 4.000 | 3.000 | 277.000 | 2047.000 | 0.500 |
| CatBoost | 0.040 | 0.021 | 0.994 | 0.333 | 0.881 | 6.000 | 12.000 | 275.000 | 2038.000 | 0.500 |
| Neural net (deep) | 0.000 | 0.000 | 1.000 | 0.000 | 0.879 | 0.000 | 0.000 | 281.000 | 2050.000 | 0.500 |
| FT-Transformer | 0.041 | 0.021 | 0.998 | 0.600 | 0.882 | 6.000 | 4.000 | 275.000 | 2046.000 | 0.500 |


### NHANES — threshold: `fixed_0.3`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.345 | 0.915 | 0.536 | 0.213 | 0.979 | 257.000 | 951.000 | 24.000 | 1099.000 | 0.300 |
| Random forest | 0.344 | 0.317 | 0.928 | 0.376 | 0.908 | 89.000 | 148.000 | 192.000 | 1902.000 | 0.300 |
| XGBoost | 0.301 | 0.267 | 0.931 | 0.346 | 0.903 | 75.000 | 142.000 | 206.000 | 1908.000 | 0.300 |
| LightGBM | 0.344 | 0.327 | 0.921 | 0.362 | 0.909 | 92.000 | 162.000 | 189.000 | 1888.000 | 0.300 |
| SVM (RBF) | 0.415 | 0.431 | 0.912 | 0.401 | 0.921 | 121.000 | 181.000 | 160.000 | 1869.000 | 0.300 |
| Neural net (shallow) | 0.421 | 0.520 | 0.870 | 0.354 | 0.930 | 146.000 | 267.000 | 135.000 | 1783.000 | 0.300 |
| CatBoost | 0.338 | 0.331 | 0.914 | 0.344 | 0.909 | 93.000 | 177.000 | 188.000 | 1873.000 | 0.300 |
| Neural net (deep) | 0.401 | 0.459 | 0.886 | 0.356 | 0.923 | 129.000 | 233.000 | 152.000 | 1817.000 | 0.300 |
| FT-Transformer | 0.396 | 0.406 | 0.912 | 0.386 | 0.918 | 114.000 | 181.000 | 167.000 | 1869.000 | 0.300 |


### KNHANES — threshold: `f1_optimal`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.256 | 0.344 | 0.930 | 0.204 | 0.965 | 96.000 | 375.000 | 183.000 | 5019.000 | 0.790 |
| Random forest | 0.254 | 0.254 | 0.961 | 0.254 | 0.961 | 71.000 | 208.000 | 208.000 | 5186.000 | 0.220 |
| XGBoost | 0.183 | 0.151 | 0.974 | 0.233 | 0.957 | 42.000 | 138.000 | 237.000 | 5256.000 | 0.240 |
| LightGBM | 0.259 | 0.265 | 0.960 | 0.253 | 0.962 | 74.000 | 218.000 | 205.000 | 5176.000 | 0.190 |
| SVM (RBF) | 0.243 | 0.315 | 0.934 | 0.197 | 0.963 | 88.000 | 358.000 | 191.000 | 5036.000 | 0.160 |
| Neural net (shallow) | 0.263 | 0.272 | 0.959 | 0.255 | 0.962 | 76.000 | 222.000 | 203.000 | 5172.000 | 0.210 |
| CatBoost | 0.248 | 0.219 | 0.972 | 0.286 | 0.960 | 61.000 | 152.000 | 218.000 | 5242.000 | 0.210 |
| Neural net (deep) | 0.268 | 0.337 | 0.939 | 0.223 | 0.965 | 94.000 | 328.000 | 185.000 | 5066.000 | 0.180 |
| FT-Transformer | 0.036 | 0.032 | 0.960 | 0.040 | 0.950 | 9.000 | 218.000 | 270.000 | 5176.000 | 0.050 |


### KNHANES — threshold: `youden_train`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.227 | 0.814 | 0.724 | 0.132 | 0.987 | 227.000 | 1490.000 | 52.000 | 3904.000 | 0.488 |
| Random forest | 0.256 | 0.688 | 0.809 | 0.157 | 0.980 | 192.000 | 1029.000 | 87.000 | 4365.000 | 0.072 |
| XGBoost | 0.267 | 0.391 | 0.921 | 0.203 | 0.967 | 109.000 | 427.000 | 170.000 | 4967.000 | 0.150 |
| LightGBM | 0.260 | 0.530 | 0.868 | 0.172 | 0.973 | 148.000 | 712.000 | 131.000 | 4682.000 | 0.112 |
| SVM (RBF) | 0.246 | 0.627 | 0.821 | 0.153 | 0.977 | 175.000 | 967.000 | 104.000 | 4427.000 | 0.085 |
| Neural net (shallow) | 0.223 | 0.756 | 0.741 | 0.131 | 0.983 | 211.000 | 1399.000 | 68.000 | 3995.000 | 0.063 |
| CatBoost | 0.270 | 0.480 | 0.893 | 0.188 | 0.971 | 134.000 | 578.000 | 145.000 | 4816.000 | 0.126 |
| Neural net (deep) | 0.215 | 0.789 | 0.712 | 0.124 | 0.985 | 220.000 | 1551.000 | 59.000 | 3843.000 | 0.051 |
| FT-Transformer | 0.107 | 0.706 | 0.403 | 0.058 | 0.964 | 197.000 | 3219.000 | 82.000 | 2175.000 | 0.047 |


### KNHANES — threshold: `fixed_0.5`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.230 | 0.806 | 0.731 | 0.134 | 0.986 | 225.000 | 1450.000 | 54.000 | 3944.000 | 0.500 |
| Random forest | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| XGBoost | 0.007 | 0.004 | 0.999 | 0.250 | 0.951 | 1.000 | 3.000 | 278.000 | 5391.000 | 0.500 |
| LightGBM | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| SVM (RBF) | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| Neural net (shallow) | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| CatBoost | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 1.000 | 279.000 | 5393.000 | 0.500 |
| Neural net (deep) | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |
| FT-Transformer | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.500 |


### KNHANES — threshold: `fixed_0.3`

| model | f1 | sensitivity | specificity | ppv | npv | tp | fp | fn | tn | threshold_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.186 | 0.939 | 0.579 | 0.103 | 0.995 | 262.000 | 2272.000 | 17.000 | 3122.000 | 0.300 |
| Random forest | 0.177 | 0.125 | 0.985 | 0.299 | 0.956 | 35.000 | 82.000 | 244.000 | 5312.000 | 0.300 |
| XGBoost | 0.125 | 0.079 | 0.991 | 0.301 | 0.954 | 22.000 | 51.000 | 257.000 | 5343.000 | 0.300 |
| LightGBM | 0.085 | 0.050 | 0.993 | 0.275 | 0.953 | 14.000 | 37.000 | 265.000 | 5357.000 | 0.300 |
| SVM (RBF) | 0.051 | 0.029 | 0.996 | 0.250 | 0.952 | 8.000 | 24.000 | 271.000 | 5370.000 | 0.300 |
| Neural net (shallow) | 0.103 | 0.061 | 0.994 | 0.340 | 0.953 | 17.000 | 33.000 | 262.000 | 5361.000 | 0.300 |
| CatBoost | 0.051 | 0.029 | 0.996 | 0.250 | 0.952 | 8.000 | 24.000 | 271.000 | 5370.000 | 0.300 |
| Neural net (deep) | 0.065 | 0.036 | 0.997 | 0.357 | 0.952 | 10.000 | 18.000 | 269.000 | 5376.000 | 0.300 |
| FT-Transformer | 0.000 | 0.000 | 1.000 | 0.000 | 0.951 | 0.000 | 0.000 | 279.000 | 5394.000 | 0.300 |


## Advanced CKM — Stage 3–4 vs 0–2 (`advanced_ckm`, Phase 4)

This is the outcome shown in your terminal excerpt (`outputs/classification_report/`). Distinct from CKD/CVD manuscript outcomes above.

### NHANES — F1-optimal threshold (unweighted)

| model | AUROC | AUPRC | Brier | F1 | sensitivity | specificity | PPV | NPV | TP | FP | FN | TN | threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.779 | 0.491 | 0.190 | 0.496 | 0.536 | 0.864 | 0.461 | 0.895 | 223.000 | 261.000 | 193.000 | 1654.000 | 0.601 |
| Random forest | 0.775 | 0.471 | 0.121 | 0.491 | 0.548 | 0.851 | 0.444 | 0.897 | 228.000 | 285.000 | 188.000 | 1630.000 | 0.250 |
| XGBoost | 0.747 | 0.438 | 0.126 | 0.454 | 0.575 | 0.793 | 0.376 | 0.896 | 239.000 | 397.000 | 177.000 | 1518.000 | 0.219 |
| LightGBM | 0.749 | 0.452 | 0.125 | 0.461 | 0.550 | 0.818 | 0.397 | 0.893 | 229.000 | 348.000 | 187.000 | 1567.000 | 0.233 |
| SVM (RBF) | 0.787 | 0.487 | 0.119 | 0.512 | 0.558 | 0.865 | 0.472 | 0.900 | 232.000 | 259.000 | 184.000 | 1656.000 | 0.266 |
| Neural net (shallow) | 0.786 | 0.512 | 0.117 | 0.499 | 0.570 | 0.845 | 0.444 | 0.900 | 237.000 | 297.000 | 179.000 | 1618.000 | 0.261 |
| CatBoost | 0.732 | 0.436 | 0.127 | 0.467 | 0.562 | 0.816 | 0.399 | 0.896 | 234.000 | 352.000 | 182.000 | 1563.000 | 0.232 |
| Neural net (deep) | 0.785 | 0.509 | 0.118 | 0.505 | 0.606 | 0.828 | 0.434 | 0.906 | 252.000 | 329.000 | 164.000 | 1586.000 | 0.234 |
| FT-Transformer | 0.787 | 0.496 | 0.119 | 0.499 | 0.534 | 0.868 | 0.468 | 0.895 | 222.000 | 252.000 | 194.000 | 1663.000 | 0.274 |


### KNHANES — F1-optimal threshold (unweighted)

| model | AUROC | AUPRC | Brier | F1 | sensitivity | specificity | PPV | NPV | TP | FP | FN | TN | threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.827 | 0.394 | 0.168 | 0.433 | 0.589 | 0.852 | 0.342 | 0.941 | 387.000 | 744.000 | 270.000 | 4272.000 | 0.619 |
| Random forest | 0.825 | 0.384 | 0.085 | 0.423 | 0.638 | 0.820 | 0.317 | 0.945 | 419.000 | 905.000 | 238.000 | 4111.000 | 0.179 |
| XGBoost | 0.818 | 0.374 | 0.086 | 0.427 | 0.522 | 0.879 | 0.361 | 0.933 | 343.000 | 606.000 | 314.000 | 4410.000 | 0.213 |
| LightGBM | 0.827 | 0.390 | 0.085 | 0.429 | 0.604 | 0.841 | 0.333 | 0.942 | 397.000 | 796.000 | 260.000 | 4220.000 | 0.180 |
| SVM (RBF) | 0.833 | 0.391 | 0.084 | 0.443 | 0.597 | 0.856 | 0.352 | 0.942 | 392.000 | 721.000 | 265.000 | 4295.000 | 0.203 |
| Neural net (shallow) | 0.836 | 0.417 | 0.083 | 0.447 | 0.595 | 0.860 | 0.357 | 0.942 | 391.000 | 703.000 | 266.000 | 4313.000 | 0.229 |
| CatBoost | 0.823 | 0.385 | 0.085 | 0.426 | 0.530 | 0.874 | 0.356 | 0.934 | 348.000 | 630.000 | 309.000 | 4386.000 | 0.218 |
| Neural net (deep) | 0.836 | 0.411 | 0.084 | 0.449 | 0.591 | 0.864 | 0.362 | 0.942 | 388.000 | 683.000 | 269.000 | 4333.000 | 0.229 |
| FT-Transformer | 0.740 | 0.269 | 0.094 | 0.377 | 0.581 | 0.803 | 0.278 | 0.936 | 382.000 | 990.000 | 275.000 | 4026.000 | 0.228 |


**Flat CSV (F1-optimal, all CKD/CVD outcomes):** `C:\Users\singhm\ckm-cross-national\outputs\COMPLETE_RESULTS_F1_OPTIMAL_ALL_OUTCOMES.csv`

## Cross-national transport (logistic regression, primary outcomes)

| scenario | outcome | train_dataset | test_dataset | model | weight_spec | threshold_type | metric | point_estimate | ci_lower | ci_upper | dataset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | probabilistic | auroc | 0.802 | 0.779 | 0.825 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | probabilistic | auprc | 0.525 | 0.483 | 0.568 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | probabilistic | brier | 0.181 | 0.174 | 0.188 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | probabilistic | calibration_intercept | -1.453 | -1.520 | -1.396 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | probabilistic | calibration_slope | 1.139 | 1.022 | 1.270 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | sensitivity | 0.740 | 0.699 | 0.781 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | specificity | 0.727 | 0.708 | 0.747 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | ppv | 0.388 | 0.367 | 0.411 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | npv | 0.923 | 0.912 | 0.934 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | f1 | 0.509 | 0.484 | 0.535 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | balanced_accuracy | 0.734 | 0.711 | 0.756 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | youden_train | sensitivity | 0.649 | 0.606 | 0.695 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | youden_train | specificity | 0.798 | 0.780 | 0.816 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | youden_train | ppv | 0.430 | 0.403 | 0.456 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | youden_train | npv | 0.907 | 0.896 | 0.918 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | youden_train | f1 | 0.517 | 0.487 | 0.546 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | unweighted | youden_train | balanced_accuracy | 0.724 | 0.700 | 0.747 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | probabilistic | auroc | 0.795 | 0.751 | 0.816 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | probabilistic | auprc | 0.437 | 0.392 | 0.502 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | probabilistic | brier | 0.098 | 0.087 | 0.103 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | probabilistic | calibration_intercept | 0.061 | 0.047 | 0.602 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | probabilistic | calibration_slope | 1.043 | 0.955 | 1.273 | — |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | fixed_0.5 | sensitivity | 0.156 | 0.061 | 0.108 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | fixed_0.5 | specificity | 0.980 | 0.990 | 0.995 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | fixed_0.5 | ppv | 0.561 | 0.530 | 0.744 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | fixed_0.5 | npv | 0.879 | 0.867 | 0.889 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | fixed_0.5 | f1 | 0.245 | 0.109 | 0.187 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | fixed_0.5 | balanced_accuracy | 0.568 | 0.527 | 0.550 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | youden_train | sensitivity | 0.593 | 0.468 | 0.596 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | youden_train | specificity | 0.833 | 0.836 | 0.880 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | youden_train | ppv | 0.362 | 0.312 | 0.412 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | youden_train | npv | 0.927 | 0.912 | 0.936 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | youden_train | f1 | 0.450 | 0.380 | 0.479 | nhanes |
| nhanes_internal | ckd_lab | nhanes | nhanes | logistic_regression | weighted | youden_train | balanced_accuracy | 0.713 | 0.661 | 0.729 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | probabilistic | auroc | 0.824 | 0.800 | 0.846 | — |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | probabilistic | auprc | 0.373 | 0.328 | 0.427 | — |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | probabilistic | brier | 0.178 | 0.169 | 0.187 | — |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | probabilistic | calibration_intercept | -1.989 | -2.067 | -1.915 | — |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | probabilistic | calibration_slope | 0.915 | 0.810 | 1.027 | — |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | sensitivity | 0.779 | 0.730 | 0.826 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | specificity | 0.724 | 0.705 | 0.744 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | ppv | 0.279 | 0.261 | 0.298 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | npv | 0.960 | 0.951 | 0.968 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | f1 | 0.411 | 0.385 | 0.436 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | fixed_0.5 | balanced_accuracy | 0.752 | 0.726 | 0.777 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | youden_train | sensitivity | 0.786 | 0.737 | 0.833 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | youden_train | specificity | 0.710 | 0.691 | 0.730 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | youden_train | ppv | 0.271 | 0.252 | 0.289 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | youden_train | npv | 0.960 | 0.951 | 0.969 | nhanes |
| nhanes_internal | cvd | nhanes | nhanes | logistic_regression | unweighted | youden_train | f1 | 0.403 | 0.377 | 0.428 | nhanes |


## Cross-prediction (sample)

| scenario | target_outcome | model_spec | metric | threshold_type | threshold_value | point_estimate | ci_lower | ci_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nhanes_internal | stage4_ckm | baseline | auroc | probabilistic | — | 0.772 | 0.735 | 0.809 |
| nhanes_internal | stage4_ckm | baseline | f1 | f1_optimal | 0.170 | 0.380 | 0.330 | 0.435 |
| nhanes_internal | stage4_ckm | baseline | sensitivity | f1_optimal | 0.170 | 0.384 | 0.319 | 0.459 |
| nhanes_internal | stage4_ckm | baseline | specificity | f1_optimal | 0.170 | 0.923 | 0.910 | 0.936 |
| nhanes_internal | stage4_ckm | ckd_augmented | auroc | probabilistic | — | 0.773 | 0.736 | 0.810 |
| nhanes_internal | stage4_ckm | ckd_augmented | f1 | f1_optimal | 0.220 | 0.348 | 0.296 | 0.408 |
| nhanes_internal | stage4_ckm | ckd_augmented | sensitivity | f1_optimal | 0.220 | 0.304 | 0.246 | 0.369 |
| nhanes_internal | stage4_ckm | ckd_augmented | specificity | f1_optimal | 0.220 | 0.947 | 0.936 | 0.958 |
| nhanes_internal | stage4_ckm | delta_auroc_aug_minus_base | auroc_delta | probabilistic | — | 0.001 | -0.005 | 0.007 |
| nhanes_internal | cvd | baseline | auroc | probabilistic | — | 0.763 | 0.723 | 0.801 |
| nhanes_internal | cvd | baseline | f1 | f1_optimal | 0.200 | 0.414 | 0.358 | 0.473 |
| nhanes_internal | cvd | baseline | sensitivity | f1_optimal | 0.200 | 0.406 | 0.335 | 0.485 |
| nhanes_internal | cvd | baseline | specificity | f1_optimal | 0.200 | 0.936 | 0.925 | 0.947 |
| nhanes_internal | cvd | ckd_augmented | auroc | probabilistic | — | 0.762 | 0.720 | 0.801 |
| nhanes_internal | cvd | ckd_augmented | f1 | f1_optimal | 0.200 | 0.407 | 0.353 | 0.467 |
| nhanes_internal | cvd | ckd_augmented | sensitivity | f1_optimal | 0.200 | 0.404 | 0.335 | 0.485 |
| nhanes_internal | cvd | ckd_augmented | specificity | f1_optimal | 0.200 | 0.933 | 0.921 | 0.944 |
| nhanes_internal | cvd | delta_auroc_aug_minus_base | auroc_delta | probabilistic | — | -0.001 | -0.005 | 0.004 |
| knhanes_internal | stage4_ckm | baseline | auroc | probabilistic | — | 0.882 | 0.859 | 0.902 |
| knhanes_internal | stage4_ckm | baseline | f1 | f1_optimal | 0.170 | 0.252 | 0.206 | 0.298 |
| knhanes_internal | stage4_ckm | baseline | sensitivity | f1_optimal | 0.170 | 0.245 | 0.195 | 0.299 |
| knhanes_internal | stage4_ckm | baseline | specificity | f1_optimal | 0.170 | 0.971 | 0.967 | 0.975 |
| knhanes_internal | stage4_ckm | ckd_augmented | auroc | probabilistic | — | 0.882 | 0.859 | 0.902 |
| knhanes_internal | stage4_ckm | ckd_augmented | f1 | f1_optimal | 0.150 | 0.268 | 0.228 | 0.311 |
| knhanes_internal | stage4_ckm | ckd_augmented | sensitivity | f1_optimal | 0.150 | 0.300 | 0.247 | 0.358 |
| knhanes_internal | stage4_ckm | ckd_augmented | specificity | f1_optimal | 0.150 | 0.961 | 0.956 | 0.966 |
| knhanes_internal | stage4_ckm | delta_auroc_aug_minus_base | auroc_delta | probabilistic | — | 0.000 | -0.000 | 0.001 |
| knhanes_internal | cvd | baseline | auroc | probabilistic | — | 0.884 | 0.861 | 0.904 |
| knhanes_internal | cvd | baseline | f1 | f1_optimal | 0.160 | 0.223 | 0.181 | 0.266 |
| knhanes_internal | cvd | baseline | sensitivity | f1_optimal | 0.160 | 0.224 | 0.178 | 0.275 |

