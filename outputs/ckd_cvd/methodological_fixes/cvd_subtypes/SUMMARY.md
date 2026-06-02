# Fix 5 — CVD subtype-stratified prediction

## Pre-registration block

*Post-hoc.* We construct five binary CVD subtype outcomes from the harmonized
`self_reported_*` columns: MI, stroke, angina, CHD, HF. CHD and HF are unavailable in
KNHANES VIII (column present but all-NaN). For subtypes available in both cohorts we run
the full primary LR pipeline (training on each cohort's training split with feature_set =
`feature_list_for_outcome('cvd')`, internal evaluation, and cross-national transport).
Hypotheses are screened with bootstrap-derived right-tail p-values for AUROC > 0.5 and
controlled at FDR q = 0.10 across the family (Benjamini-Hochberg, single global call).

## Consistency

OR(subtypes) vs pooled `cvd` agreement must exceed 99%. See `consistency_check.csv` (aborts the pipeline if a cohort fails).

## Outputs

- `subtype_internal_metrics.csv` — per-cohort per-subtype AUROC/AUPRC/Brier with CIs.
- `subtype_transport_metrics.csv` — NHANES↔KNHANES transport for MI/stroke/angina.
- `subtype_vs_pooled_comparison.csv` — Δ AUROC subtype vs pooled cvd per cohort.
- `validity_stratified_summary.csv` — which subtypes are valid per cohort.
- `consistency_check.csv` — OR(subtypes) vs pooled cvd disagreement %.
- `fdr_results.csv` — raw + BH q-values @ q=0.10.
- `bar_auroc_{cohort}.png` — bar charts per cohort.
