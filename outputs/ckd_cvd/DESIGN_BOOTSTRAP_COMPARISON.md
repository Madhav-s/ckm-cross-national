# CI Methodology (Final)

## Three CI specifications

| Spec | Predictions | Survey weights at metric | Bootstrap | Manuscript use |
|------|-------------|--------------------------|-----------|----------------|
| **naive_weighted (PRIMARY)** | `predicted_probability` (unweighted model) | Yes | Naive row (B=2000) | Main Tables 2–5 |
| naive_unweighted | `predicted_probability` | No | Naive row | Supplementary Table S1 |
| design_aware | `predicted_probability` | Yes | PSU-within-stratum | Supplementary Table S3 (sensitivity) |

**Archived (not in manuscript tables):** `weight_spec=weighted` rows in `threshold_metrics_*.csv` used `predicted_probability_weighted` from a **separately survey-weight-trained model**. Report AUROC only as a one-line sensitivity if needed.

### Primary CI source
- `outputs/ckd_cvd/manuscript_primary_cis.csv` (`ci_method = naive_weighted`)

### Design-aware sensitivity footnote
Design-aware CIs use PSU-within-stratum resampling on a test set created by individual-level splitting, which partially fractures the original survey cluster structure. These CIs are presented for comparison and should be interpreted as approximate.

### Primary vs design-aware width comparison
- Median CI width difference (design − primary): **-0.0014**
- Max CI width difference: **0.1360**
- Full join: `outputs/ckd_cvd/ci_spec_comparison.csv`

---

---

# Design-Aware vs Naive Bootstrap CI Comparison

Like-for-like comparison (design-aware weighted vs naive weighted bootstrap, same metric/threshold type; n=138): median absolute bound delta 0.1043, max 3.5007. PSU-within-stratum resampling materially shifted weighted CI bounds relative to naive row bootstrap, supporting design-aware CIs for survey-weighted primary estimates.

Primary logistic regression; design-aware CIs use survey weights on test (B=2000). Mixed comparison below contrasts design-aware weighted CIs against naive **unweighted** CIs; use the like-for-like delta columns to isolate bootstrap-method effects.

- Comparison rows: 184
- Flagged unweighted vs design (|delta bound| > 0.02): 89

## NHANES note

NHANES analytic sample has only **3 masked PSUs**. PSU-within-stratum bootstrap
resamples from this small cluster set; CIs may differ from naive row bootstrap.

## Summary by cohort

- **NHANES:** median width change 0.0079, max 0.1845
- **KNHANES:** median width change 0.0117, max 0.2086

## Summary by outcome × cohort

- **nhanes/ckd_lab:** median width Δ 0.0101, max 0.1379, 17/23 flagged
- **nhanes/cvd:** median width Δ 0.0050, max 0.1845, 15/23 flagged
- **nhanes/stage4_ckm:** median width Δ 0.0054, max 0.1774, 15/23 flagged
- **nhanes/advanced_ckm:** median width Δ nan, max nan, 0/23 flagged
- **knhanes/ckd_lab:** median width Δ 0.0122, max 0.1339, 14/23 flagged
- **knhanes/cvd:** median width Δ 0.0103, max 0.2080, 14/23 flagged
- **knhanes/stage4_ckm:** median width Δ 0.0104, max 0.2086, 14/23 flagged
- **knhanes/advanced_ckm:** median width Δ nan, max nan, 0/23 flagged

## Methods text recommendation

Design-aware PSU bootstrap produced materially different CIs from naive row bootstrap (median bound shift 0.029, max 0.192). Use design-aware CIs for manuscript primary tables; retain naive CIs in supplementary 9-model tables with a footnote.

## Flagged metrics

| cohort   | outcome   | threshold_type   | metric                |   point_estimate |   ci_lower_design |   ci_upper_design | bootstrap_method   |   ci_lower_naive |   ci_upper_naive |   delta_ci_lower |   delta_ci_upper |   width_naive |   width_design | flag_bound_delta_gt_0.02   |   ci_lower_delta_likeforlike |   ci_upper_delta_likeforlike |   ci_width_delta_likeforlike |
|:---------|:----------|:-----------------|:----------------------|-----------------:|------------------:|------------------:|:-------------------|-----------------:|-----------------:|-----------------:|-----------------:|--------------:|---------------:|:---------------------------|-----------------------------:|-----------------------------:|-----------------------------:|
| nhanes   | ckd_lab   | probabilistic    | auprc                 |         0.474305 |          0.428815 |          0.522267 | psu_within_stratum |         0.482999 |         0.568078 |      -0.0541841  |      -0.0458118  |     0.085079  |      0.0934513 | True                       |                    0.0364492 |                    0.020169  |                 -0.0162802   |
| nhanes   | ckd_lab   | probabilistic    | brier                 |         0.150595 |          0.142275 |          0.15873  | psu_within_stratum |         0.173946 |         0.188275 |      -0.0316708  |      -0.0295445  |     0.0143286 |      0.0164549 | True                       |                    0.0550484 |                    0.0556682 |                  0.000619707 |
| nhanes   | ckd_lab   | probabilistic    | calibration_intercept |        -1.5277   |         -1.66909  |         -1.40752  | psu_within_stratum |        -1.51983  |        -1.3962   |      -0.14926    |      -0.0113191  |     0.123627  |      0.261568  | True                       |                   -1.7158    |                   -2.00992   |                 -0.294119    |
| nhanes   | ckd_lab   | probabilistic    | calibration_slope     |         1.24672  |          1.10838  |          1.40877  | psu_within_stratum |         1.02198  |         1.26976  |       0.0864002  |       0.139      |     0.247786  |      0.300386  | True                       |                    0.153139  |                    0.135661  |                 -0.0174778   |
| nhanes   | ckd_lab   | fixed_0.3        | sensitivity           |         0.872084 |          0.838942 |          0.91078  | psu_within_stratum |         0.884615 |         0.936708 |      -0.0456734  |      -0.0259284  |     0.0520928 |      0.0718377 | True                       |                    0.54513   |                    0.498677  |                 -0.0464529   |
| nhanes   | ckd_lab   | fixed_0.3        | specificity           |         0.524825 |          0.487747 |          0.559459 | psu_within_stratum |         0.41027  |         0.455267 |       0.0774775  |       0.104192   |     0.0449974 |      0.0717119 | True                       |                   -0.475765  |                   -0.417617  |                  0.0581474   |
| nhanes   | ckd_lab   | fixed_0.3        | ppv                   |         0.227152 |          0.209819 |          0.244888 | psu_within_stratum |         0.263684 |         0.283124 |      -0.0538647  |      -0.038236   |     0.0194403 |      0.0350689 | True                       |                   -0.3659    |                   -0.463349  |                 -0.0974492   |
| nhanes   | ckd_lab   | fixed_0.3        | f1                    |         0.360424 |          0.33821  |          0.382372 | psu_within_stratum |         0.407005 |         0.433812 |      -0.0687951  |      -0.0514403  |     0.0268072 |      0.0441621 | True                       |                   -0.0573593 |                   -0.131852  |                 -0.0744923   |
| nhanes   | ckd_lab   | fixed_0.3        | balanced_accuracy     |         0.698454 |          0.672378 |          0.727544 | psu_within_stratum |         0.654611 |         0.689125 |       0.0177665  |       0.0384192  |     0.0345133 |      0.055166  | True                       |                    0.0397059 |                    0.0362891 |                 -0.00341679  |
| nhanes   | ckd_lab   | fixed_0.5        | sensitivity           |         0.641115 |          0.587608 |          0.693018 | psu_within_stratum |         0.699095 |         0.780543 |      -0.111487   |      -0.0875254  |     0.081448  |      0.10541   | True                       |                    0.52705   |                    0.585314  |                  0.0582644   |
| nhanes   | ckd_lab   | fixed_0.5        | specificity           |         0.821229 |          0.805353 |          0.836774 | psu_within_stratum |         0.707782 |         0.747499 |       0.0975714  |       0.0892752  |     0.0397168 |      0.0314206 | True                       |                   -0.1847    |                   -0.158676  |                  0.0260239   |
| nhanes   | ckd_lab   | fixed_0.5        | ppv                   |         0.364807 |          0.328456 |          0.401384 | psu_within_stratum |         0.366629 |         0.410628 |      -0.0381727  |      -0.00924407 |     0.0439992 |      0.0729278 | True                       |                   -0.201817  |                   -0.342562  |                 -0.140745    |
| nhanes   | ckd_lab   | fixed_0.5        | f1                    |         0.465012 |          0.425909 |          0.501985 | psu_within_stratum |         0.483566 |         0.535325 |      -0.0576571  |      -0.0333394  |     0.0517582 |      0.0760759 | True                       |                    0.316753  |                    0.315419  |                 -0.00133399  |
| nhanes   | ckd_lab   | f1_optimal       | sensitivity           |         0.513408 |          0.462369 |          0.56226  | psu_within_stratum |         0.542986 |         0.635747 |      -0.0806178  |      -0.0734864  |     0.0927602 |      0.0998916 | True                       |                    0.14384   |                    0.122623  |                 -0.0212176   |
| nhanes   | ckd_lab   | f1_optimal       | specificity           |         0.902885 |          0.890722 |          0.914809 | psu_within_stratum |         0.819481 |         0.852316 |       0.0712407  |       0.0624933  |     0.0328348 |      0.0240874 | True                       |                   -0.024168  |                   -0.0334292 |                 -0.00926123  |
| nhanes   | ckd_lab   | f1_optimal       | npv                   |         0.920549 |          0.909198 |          0.932398 | psu_within_stratum |         0.886288 |         0.907355 |       0.0229108  |       0.0250429  |     0.021067  |      0.0231992 | True                       |                    0.0119062 |                    0.0123017 |                  0.000395528 |
| nhanes   | ckd_lab   | f1_optimal       | f1                    |         0.484389 |          0.445901 |          0.518607 | psu_within_stratum |         0.479588 |         0.547034 |      -0.0336869  |      -0.0284262  |     0.0674455 |      0.0727063 | True                       |                    0.0897258 |                    0.0465819 |                 -0.0431439   |
| knhanes  | ckd_lab   | probabilistic    | auprc                 |         0.402315 |          0.353348 |          0.44863  | psu_within_stratum |         0.379702 |         0.458379 |      -0.0263538  |      -0.00974857 |     0.078677  |      0.0952823 | True                       |                   -0.0392715 |                   -0.0416858 |                 -0.0024143   |
| knhanes  | ckd_lab   | probabilistic    | brier                 |         0.146824 |          0.141131 |          0.152834 | psu_within_stratum |         0.165881 |         0.175977 |      -0.0247505  |      -0.0231423  |     0.0100957 |      0.0117038 | True                       |                    0.0862982 |                    0.0910547 |                  0.00475658  |
| knhanes  | ckd_lab   | probabilistic    | calibration_intercept |        -2.25318  |         -2.38508  |         -2.12834  | psu_within_stratum |        -2.29979  |        -2.17693  |      -0.0852906  |       0.0485813  |     0.122865  |      0.256736  | True                       |                   -2.24173   |                   -2.34923   |                 -0.107497    |
| knhanes  | ckd_lab   | probabilistic    | calibration_slope     |         1.01495  |          0.919417 |          1.11654  | psu_within_stratum |         0.90793  |         1.07911  |       0.0114872  |       0.0374258  |     0.171181  |      0.197119  | True                       |                    0.0227808 |                    0.0317135 |                  0.00893268  |
| knhanes  | ckd_lab   | fixed_0.3        | sensitivity           |         0.855433 |          0.817291 |          0.890145 | psu_within_stratum |         0.857934 |         0.913284 |      -0.0406421  |      -0.0231386  |     0.0553506 |      0.072854  | True                       |                    0.510179  |                    0.49321   |                 -0.0169696   |
| knhanes  | ckd_lab   | fixed_0.3        | specificity           |         0.575039 |          0.556924 |          0.591138 | psu_within_stratum |         0.500287 |         0.526023 |       0.0566367  |       0.0651153  |     0.0257357 |      0.0342143 | True                       |                   -0.411125  |                   -0.385887  |                  0.0252379   |
| knhanes  | ckd_lab   | fixed_0.3        | ppv                   |         0.14726  |          0.133164 |          0.161637 | psu_within_stratum |         0.155734 |         0.166948 |      -0.0225699  |      -0.00531032 |     0.0112139 |      0.0284735 | True                       |                   -0.342911  |                   -0.420731  |                 -0.0778205   |
| knhanes  | ckd_lab   | fixed_0.3        | f1                    |         0.251265 |          0.22996  |          0.272452 | psu_within_stratum |         0.264003 |         0.281957 |      -0.0340436  |      -0.00950514 |     0.0179533 |      0.0424917 | True                       |                   -0.147934  |                   -0.195338  |                 -0.0474039   |
| knhanes  | ckd_lab   | fixed_0.5        | sensitivity           |         0.673477 |          0.62176  |          0.723793 | psu_within_stratum |         0.673432 |         0.750923 |      -0.0516717  |      -0.0271294  |     0.0774908 |      0.102033  | True                       |                    0.478139  |                    0.501844  |                  0.0237056   |
| knhanes  | ckd_lab   | fixed_0.5        | specificity           |         0.801724 |          0.788129 |          0.814176 | psu_within_stratum |         0.73397  |         0.758137 |       0.0541585  |       0.0560387  |     0.0241668 |      0.026047  | True                       |                   -0.206095  |                   -0.182947  |                  0.0231486   |
| knhanes  | ckd_lab   | f1_optimal       | sensitivity           |         0.42332  |          0.376205 |          0.47141  | psu_within_stratum |         0.422509 |         0.505535 |      -0.0463038  |      -0.0341255  |     0.0830258 |      0.0952041 | True                       |                   -0.0345893 |                   -0.036717  |                 -0.00212763  |
| knhanes  | ckd_lab   | f1_optimal       | specificity           |         0.952874 |          0.946983 |          0.958695 | psu_within_stratum |         0.926525 |         0.940367 |       0.0204576  |       0.0183273  |     0.0138423 |      0.0117121 | True                       |                    0.0179962 |                    0.0161486 |                 -0.00184756  |
| knhanes  | ckd_lab   | f1_optimal       | ppv                   |         0.435226 |          0.387558 |          0.48249  | psu_within_stratum |         0.393577 |         0.459144 |      -0.00601873 |       0.0233458  |     0.0655675 |      0.094932  | True                       |                    0.0382628 |                    0.0586483 |                  0.0203854   |

Full table: `design_bootstrap_comparison.csv`
Design CIs: `design_aware_bootstrap_cis.csv`