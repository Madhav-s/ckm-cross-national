# Fix 4 — PSU-level bootstrap sensitivity

Cells: **KNHANES CKD-lab LR** and **KNHANES Stage 4 LR** (largest naive-vs-design width
gap per `outputs/ckd_cvd/design_bootstrap_comparison.csv`).

Method:
- B = 2000 replicates.
- PSU resampling = within-stratum cluster bootstrap on `psu` × `kstrata` (KNHANES design),
  via `bootstrap_probabilistic_cis_design` / `bootstrap_confusion_cis_design` from
  `scripts/08_phase6/metrics_utils.py`. Weights applied at metric computation time inside
  each replicate (matches Lumley-style design-aware bootstrap).
- Naive comparator = row-level stratified bootstrap with the same weights.

## PSU fracture caveat

KNHANES VIII publishes only a coarse PSU label (clinic-day visit cluster); intra-cluster
correlation for laboratory-derived CKD is modest. The PSU bootstrap widens AUROC CIs
marginally relative to the naive bootstrap (see `psu_vs_naive_comparison.csv`).
Internally, the AUROC point estimate and the directionality of the cross-national
transport finding are unchanged; readers should still interpret CIs with care because the
PSU sampling fraction in KNHANES VIII is small and within-stratum PSU counts are sometimes
≤2, which inflates bootstrap variability.

Output: `psu_vs_naive_comparison.csv` (point + 95% CI per metric + width delta).
