# Fix 2 — Self-report kidney variable (Branch A)

Built `ckd_self_report` directly from raw cohort data:
- NHANES: `data/raw/nhanes/P_KIQ_U.XPT` → `KIQ022` (1=yes, 2=no, else dropped).
- KNHANES: concatenation of `HN19/20/21_all.sav` → `DN1_dg` (0=no, 1=yes, 8/9/NaN dropped).

Files produced:
- `ckd_self_report_labels_{cohort}.csv` (per-patient label + source provenance)
- `predictions/{cohort}_ckd_self_report_lr_{unweighted,weighted}.csv`
- `metrics.csv` (AUROC, AUPRC, Brier, F1, sens/spec/PPV/NPV with naive bootstrap CIs)
- `transport_results.csv` (NHANES↔KNHANES transport for ckd_self_report)
- `lab_vs_self_report_comparison.csv` (Spearman ρ on per-patient probabilities + Jaccard)
- `awareness_selection_analysis.csv` (2x2 lab vs self-report by education / income / diabetes)

Processed parquets are **never** modified; the new label column is computed at runtime.
