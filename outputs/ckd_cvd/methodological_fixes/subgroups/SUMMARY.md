# Fix 6 — Expanded subgroup reporting

## Pre-registration paragraph

*Post-hoc.* We expand the previously reported (`subgroup_performance.csv`) subgroup
evaluation to seven stratifiers × three primary outcomes × two cohorts, with the same
F1-optimal operating point and bootstrap procedure (B = 1000 within-subgroup). For each
(cohort, outcome, stratifier, level) we report AUROC, AUPRC, F1, sensitivity, specificity,
calibration slope and intercept with 95% percentile CIs; and a paired-bootstrap ΔAUROC
test against the overall test set on the same resamples. Two-sided p-values are pooled
across the entire family of tests and adjusted with Benjamini-Hochberg at q = 0.10
(`scripts/10_ckd_cvd/methodological_fixes/fix6_subgroups.py`).

## Stratifiers

- `age_tercile`, `age_50_split`, `sex`, `race_ethnicity` (NHANES only — KNHANES is a
  single-race cohort), `diabetes_status`, `hypertension_status`, `bmi_category`.

## No subgroup-specific thresholds

Despite the heterogeneity in subgroup performance, we **do not** recommend subgroup-
specific decision thresholds. The pre-registered F1-optimal threshold is held constant
across subgroups; subgroup performance is reported for transparency only. Any future
subgroup-specific operating point would require a separate, pre-registered, externally
validated study.

## Outputs

- `subgroup_metrics_full.csv` — full metric panel + ΔAUROC + raw p + BH q.
- `subgroup_calibration.csv` — calibration slope / intercept per subgroup.
- `heatmap_{cohort}.png` — ΔAUROC heatmap per cohort (* = FDR-significant).
