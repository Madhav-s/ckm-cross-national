# F1-push experiment summary

## Pre-commitment statement

This analysis is reported **regardless of outcome direction**. All three strategies were evaluated on all six cohort×outcome cells. A strategy that fails everywhere is reported as such — the deliverable is the analysis, not a win.

Success rule: ΔF1 ≥ 0.02 vs primary LR, AUROC drop < 0.02, and F1 outside the primary LR bootstrap CI.

## Strategy 1 results (cascaded)

- **knhanes cvd:** F1 0.178 (primary 0.268, Δ=-0.090), AUROC 0.866 — no
- **knhanes stage4_ckm:** F1 0.181 (primary 0.256, Δ=-0.075), AUROC 0.861 — no
- **knhanes ckd_lab:** F1 0.398 (primary 0.443, Δ=-0.045), AUROC 0.808 — no
- **nhanes cvd:** F1 0.243 (primary 0.432, Δ=-0.188), AUROC 0.672 — no
- **nhanes stage4_ckm:** F1 0.246 (primary 0.424, Δ=-0.177), AUROC 0.686 — no
- **nhanes ckd_lab:** F1 0.468 (primary 0.514, Δ=-0.046), AUROC 0.780 — no

## Strategy 2 results (utility threshold)

- **knhanes cvd:** F1 0.240 (primary 0.268, Δ=-0.028) — no
- **knhanes stage4_ckm:** F1 0.245 (primary 0.256, Δ=-0.011) — no
- **knhanes ckd_lab:** F1 0.420 (primary 0.443, Δ=-0.023) — no
- **nhanes cvd:** F1 0.359 (primary 0.432, Δ=-0.073) — no
- **nhanes stage4_ckm:** F1 0.353 (primary 0.424, Δ=-0.071) — no
- **nhanes ckd_lab:** F1 0.496 (primary 0.514, Δ=-0.018) — no

## Strategy 3 results (stacked)

- **knhanes cvd:** F1 0.291 (primary 0.268, Δ=+0.023) — no
- **knhanes stage4_ckm:** F1 0.289 (primary 0.256, Δ=+0.033) — no
- **knhanes ckd_lab:** F1 0.437 (primary 0.443, Δ=-0.006) — no
- **nhanes cvd:** F1 0.415 (primary 0.432, Δ=-0.017) — no
- **nhanes stage4_ckm:** F1 0.371 (primary 0.424, Δ=-0.053) — no
- **nhanes ckd_lab:** F1 0.527 (primary 0.514, Δ=+0.013) — no

## What worked, by cell

No cell met all three success criteria for any strategy.

## What didn't, by cell

- **knhanes cvd** / cascaded: F1 0.178 (Δ=-0.090), outside_ci=False
- **knhanes cvd** / utility_threshold: F1 0.240 (Δ=-0.028), outside_ci=False
- **knhanes cvd** / stacked: F1 0.291 (Δ=+0.023), outside_ci=False
- **knhanes stage4_ckm** / cascaded: F1 0.181 (Δ=-0.075), outside_ci=False
- **knhanes stage4_ckm** / utility_threshold: F1 0.245 (Δ=-0.011), outside_ci=False
- **knhanes stage4_ckm** / stacked: F1 0.289 (Δ=+0.033), outside_ci=False
- **knhanes ckd_lab** / cascaded: F1 0.398 (Δ=-0.045), outside_ci=False
- **knhanes ckd_lab** / utility_threshold: F1 0.420 (Δ=-0.023), outside_ci=False
- **knhanes ckd_lab** / stacked: F1 0.437 (Δ=-0.006), outside_ci=False
- **nhanes cvd** / cascaded: F1 0.243 (Δ=-0.188), outside_ci=False
- **nhanes cvd** / utility_threshold: F1 0.359 (Δ=-0.073), outside_ci=False
- **nhanes cvd** / stacked: F1 0.415 (Δ=-0.017), outside_ci=False
- **nhanes stage4_ckm** / cascaded: F1 0.246 (Δ=-0.177), outside_ci=False
- **nhanes stage4_ckm** / utility_threshold: F1 0.353 (Δ=-0.071), outside_ci=False
- **nhanes stage4_ckm** / stacked: F1 0.371 (Δ=-0.053), outside_ci=False
- **nhanes ckd_lab** / cascaded: F1 0.468 (Δ=-0.046), outside_ci=False
- **nhanes ckd_lab** / utility_threshold: F1 0.496 (Δ=-0.018), outside_ci=False
- **nhanes ckd_lab** / stacked: F1 0.527 (Δ=+0.013), outside_ci=False

## Honest conclusion

**F1 ceiling confirmed for these three new strategies.** None improved F1 by ≥0.02 on any cell while preserving AUROC and exceeding the primary LR bootstrap CI. Prior work (F1-optimal threshold, SMOTE, trees, MLP, etc.) already explored adjacent ideas; this pass tested cascaded architecture, utility thresholds, and stacking — all failed the pre-specified win criteria.

## What this means for the manuscript

- Continue leading with **AUROC/AUPRC** and DCA; F1 at F1-optimal remains a reported operating point, not the primary claim.
- KNHANES low-prevalence cells (CVD, Stage 4) show structurally low F1 despite good discrimination — consistent with `outputs/ckd_cvd/diagnostics/ckd_f1_diagnosis.md`.
- **No further F1-focused model architecture changes** are warranted without changing the prediction task (labels, features, or longitudinal confirmation).

Source: `outputs/ckd_cvd/f1_push/comparison_to_primary.csv`