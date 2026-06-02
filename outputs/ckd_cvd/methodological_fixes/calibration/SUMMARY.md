# Fix 3 — Post-hoc calibration

Per cell (cohort × {ckd_lab, cvd, stage4_ckm}):
1. Stratified 80/20 split of training set (random_state=42); 20% reserved as held-out
   calibration fold.
2. LR refit on the 80% with identical primary hyperparameters and `class_weight='balanced'`.
3. IsotonicRegression (`out_of_bounds='clip'`) and Platt (1-D logistic on logit) each fit
   on the 80%-LR's predictions for the calibration fold (raw_prob → label).
4. Both mappings are applied to the 80%-LR's test-set predictions (the same model that
   produced the calibration data). Recommended mapping per cell = min-Brier(iso, platt).
5. AUROC invariance asserted at 1e-4 per cell (monotone calibration preservation).

**Primary `predicted_probability` predictions on disk are unchanged.** The 80%-LR's
predicted probability for the test set is recorded alongside the primary predictions in
each per-patient output, so the reader can compare the two LR variants directly.

Outputs:
- `calibration_metrics.csv` — pre/post Brier, slope, intercept, mean predicted vs observed,
  AUROC, AUPRC, recommended method per cell.
- `calibration_method_comparison.csv` — isotonic vs Platt Brier head-to-head.
- `predictions_calibrated/{cohort}_{outcome}_lr.csv` — per-patient 80%-LR raw probability,
  primary LR probability (for reference), and calibrated probability.
- `calibration_plots/{cohort}_{outcome}.png` — quantile reliability diagrams (10 bins).
