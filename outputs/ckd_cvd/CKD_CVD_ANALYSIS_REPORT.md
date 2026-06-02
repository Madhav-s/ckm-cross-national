# CKD/CVD Extension — Manuscript Analysis Report

Official outputs under `outputs/ckd_cvd/`. Pre-specification: `manuscript/preregistration_amendment_ckd_cvd.md`.

**Pause gate:** Phases B–G complete. Review before manuscript integration.

## Feasibility gate (Stage 4 test N)
- **NHANES:** Stage 4 test N = 281 (train 565) — PASS
- **KNHANES:** Stage 4 test N = 279 (train 571) — PASS

## Primary logistic regression (Youden threshold, test set)

| Outcome | Cohort | AUROC | F1 | Sens | Spec | PPV |
|---------|--------|-------|-----|------|------|-----|
| CKD-lab | NHANES | 0.802 | 0.517 | 0.649 | 0.798 | 0.430 |
| CKD-lab | KNHANES | 0.812 | 0.336 | 0.732 | 0.722 | 0.218 |
| CVD | NHANES | 0.824 | 0.403 | 0.786 | 0.710 | 0.271 |
| CVD | KNHANES | 0.846 | 0.225 | 0.821 | 0.717 | 0.130 |
| Stage 4 CKM | NHANES | 0.820 | 0.391 | 0.858 | 0.653 | 0.253 |
| Stage 4 CKM | KNHANES | 0.842 | 0.227 | 0.814 | 0.724 | 0.132 |

## Best F1 at Youden (unweighted, all 9 models)
- **NHANES CKD-lab:** best F1 = ft_transformer (0.526); logreg AUROC = 0.802
- **KNHANES CKD-lab:** best F1 = xgboost (0.402); logreg AUROC = 0.812
- **NHANES CVD:** best F1 = random_forest (0.413); logreg AUROC = 0.824
- **KNHANES CVD:** best F1 = catboost (0.305); logreg AUROC = 0.846
- **NHANES Stage 4 CKM:** best F1 = svm_rbf (0.416); logreg AUROC = 0.820
- **KNHANES Stage 4 CKM:** best F1 = catboost (0.270); logreg AUROC = 0.842

## Transport AUROC (logreg, unweighted)

| Scenario | CKD-lab | CVD | Stage 4 |
|----------|---------|-----|---------|
| nhanes_internal | 0.802 | 0.824 | 0.820 |
| knhanes_internal | 0.812 | 0.846 | 0.842 |
| nhanes_to_knhanes | 0.803 | 0.829 | 0.825 |
| knhanes_to_nhanes | 0.788 | 0.797 | 0.795 |

## Phase F — Stage 4 comparison (intersection features)
- **NHANES:** direct_stage4=0.820; or_combined=0.823; stacked_meta=0.820
- **KNHANES:** direct_stage4=0.842; or_combined=0.832; stacked_meta=0.842
- **NHANES direct vs OR ΔAUROC:** -0.0026 (95% CI -0.0107 to 0.0043)
- **KNHANES direct vs OR ΔAUROC:** 0.0099 (95% CI 0.0054 to 0.0143)

### Supplementary — Advanced CKM (Stage 3/4, non-primary)
- **NHANES** direct logreg AUROC: 0.866
- **KNHANES** direct logreg AUROC: 0.900

## Explicit flags
- |F1 − AUROC| > 0.10 at Youden: NHANES ckd_lab (|0.517 − 0.802| = 0.285)
- |F1 − AUROC| > 0.10 at Youden: KNHANES ckd_lab (|0.336 − 0.812| = 0.476)
- |F1 − AUROC| > 0.10 at Youden: NHANES cvd (|0.403 − 0.824| = 0.421)
- |F1 − AUROC| > 0.10 at Youden: KNHANES cvd (|0.225 − 0.846| = 0.621)
- |F1 − AUROC| > 0.10 at Youden: NHANES stage4_ckm (|0.391 − 0.820| = 0.429)
- |F1 − AUROC| > 0.10 at Youden: KNHANES stage4_ckm (|0.227 − 0.842| = 0.614)
- Weighted/unweighted F1 divergence > 0.05: NHANES ckd_lab (unw 0.517, wtd 0.450)
- CKD-self-report not harmonized cross-nationally (outcome unavailable).
- KNHANES CVD = MI + angina + stroke only (no CHD/HF self-report).
- CKD-lab single-timepoint prevalence exceeds published UACR benchmarks; see `descriptive/ckd_lab_prevalence_flags.csv`.

## Output inventory
- Predictions: 54 CSVs in `predictions/`
- Confusion matrices: 18 logreg PNGs in `confusion_matrices/`
- Threshold metrics: `threshold_metrics_*.csv`
- Unified logreg table: `logreg_performance_summary.csv`
- Transport: `transport/transport_metrics.csv`
- DCA: `dca/dca_net_benefit.csv` + PNGs
- Comparative: `comparative/COMPARATIVE_ANALYSIS.md`
- Descriptives: `descriptive/`

See also `SUMMARY.md` for plain-language overview.