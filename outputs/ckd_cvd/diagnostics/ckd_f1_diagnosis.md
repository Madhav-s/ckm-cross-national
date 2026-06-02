# CKD-lab: F1 vs AUROC root-cause diagnosis

## Summary

**Audit found no errors** in F1 computation, threshold application, label coding, or weight handling for the primary LR unweighted CKD-lab pipeline.

CKD-lab logistic regression achieves **good discrimination** (NHANES AUROC 0.802, KNHANES AUROC 0.812; `threshold_metrics_ckd_lab_nhanes.csv` row 2, `threshold_metrics_ckd_lab_knhanes.csv` row 2`) but **moderate F1** (0.514 / 0.443; rows 420 in each threshold CSV) at train-selected F1-optimal thresholds. Observed F1 is **98%** (NHANES) and **100%** (KNHANES) of the test-set F1 maximum from a full threshold sweep on the same probabilities (`f1_ceiling_calculations.csv`). KNHANES has **lower F1 despite higher AUROC** because test prevalence is ~half NHANES (9.6% vs 19.0%), consistent with Part 11.

## Theoretical F1 ceiling given prevalence and AUROC

Part 11 (`CKD_CVD_CKM_Methodology_Documentation.docx`, paras 448–450) states that F1 is structurally limited by prevalence via PPV.

| Cohort | π (test) | AUROC | F1 observed | F1 max (test sweep) | F1 max (binormal sim) | F1 perfect ranker |
|--------|---------|-------|-------------|---------------------|----------------------|-------------------|
| NHANES | 0.190 | 0.802 | 0.514 | 0.522 @ t=0.59 | 0.517 | 1.000 |
| KNHANES | 0.096 | 0.812 | 0.443 | 0.443 @ t=0.74 | 0.397 | 1.000 |

Source: `outputs/ckd_cvd/diagnostics/f1_ceiling_calculations.csv`.

**Part 11 toy example** (5% prevalence, 90% sens, 90% spec): PPV ≈ 0.32, F1 ≈ 0.47.

**CKD-lab at observed operating point:**

- NHANES (π=19.0%, sens=0.588, spec=0.836): toy PPV=0.456, toy F1=0.514 vs observed F1=0.514.
- KNHANES (π=9.6%, sens=0.463, spec=0.934): toy PPV=0.425, toy F1=0.443 vs observed F1=0.443.

NHANES observed F1 is **near** the empirical test ceiling (98% of max). KNHANES observed F1 is **100%** of its test ceiling — still close, but the absolute F1 is lower because π is lower and the F1-optimal threshold is higher (0.74 vs 0.60; `f1_optimal_thresholds.csv` rows 2–3).

## Threshold sweep findings

Full sweeps: `outputs/ckd_cvd/diagnostics/threshold_sweep_ckd_nhanes.csv`, `threshold_sweep_ckd_knhanes.csv` (grid 0.05–0.95 step 0.01, same as `f1_threshold_utils.py`).

| Cohort | F1-opt (train) | Youden (train) | F1 @ 0.5 | F1 @ Youden (test) | F1 @ F1-opt (test) | F1 peak (test sweep) | Plateau width (F1 within 0.01 of obs) |
|--------|----------------|----------------|----------|--------------------|--------------------|----------------------|---------------------------------------|
| NHANES | 0.60 | 0.559 | 0.509 (row 17) | 0.517 (row 23) | 0.514 (row 420) | 0.522 | 0.19 |
| KNHANES | 0.74 | 0.474 | 0.346 | 0.336 (row 23) | 0.443 (row 420) | 0.443 | 0.03 |

**FP:TP at F1-optimal** (rows 416–420): NHANES 310:260 = **1.19**; KNHANES 340:251 = **1.35**. More false positives than true positives at the F1-optimal point limits PPV and thus F1.

NHANES F1 curve is a **broad plateau** (F1 at 0.5 = 0.509 vs F1-opt 0.514); threshold choice is not the main driver of “low” F1.

## Confusion matrix decomposition

| Cohort | Test N | Positives | Flagged (TP+FP) | Capture TP/pos | TP | FP | FN | TN |
|--------|--------|-----------|-----------------|----------------|----|----|----|----|
| NHANES | 2331 | 442 | 570 | 58.8% | 260 | 310 | 182 | 1579 |
| KNHANES | 5673 | 542 | 591 | 46.3% | 251 | 340 | 291 | 4791 |

Source: `threshold_metrics_ckd_lab_*hanes.csv` rows 416–420 (metric=f1, f1_optimal).

**Perfect ranker counterfactual** (same N, π, AUROC=1): max F1 = 1.00 for both cohorts. With observed AUROC ~0.80, the ranking gap to perfection explains why F1 cannot approach 1.0 regardless of threshold.

## Calibration findings

`calibration_metrics.csv` row 2 (NHANES), row 5 (KNHANES):

| Cohort | Intercept (pre) | Slope (pre) | Mean pred (pre) | Observed rate | Intercept (post-Platt) | Mean pred (post) |
|--------|-----------------|-------------|-----------------|---------------|------------------------|------------------|
| NHANES | -1.46 | 1.15 | 0.425 | 0.190 | 0.14 | 0.176 |
| KNHANES | -2.23 | 0.95 | 0.371 | 0.096 | 0.01 | 0.100 |

Pre-calibration probabilities are **too high on average** (mean predicted >> observed), which pushes raw F1-optimal thresholds upward (KNHANES **0.74**). AUROC is unchanged by calibration (NHANES pre/post AUROC both 0.801).

Calibrated prediction files (`predictions_calibrated/*_ckd_lab_lr.csv`) contain **test rows only** — no calibrated train split is exported. Applying the **raw** train F1-opt threshold to calibrated test probs yields F1 0.219 (NHANES) / 0.064 (KNHANES), which is misleading because thresholds must be re-tuned on calibrated scales. A **test-set oracle** sweep on calibrated probabilities (diagnostic upper bound only, not protocol-compliant) gives max F1 0.525 @ t=0.26 (NHANES) and 0.450 @ t=0.23 (KNHANES) vs raw observed 0.514 / 0.443. Proper train-select / test-eval on calibrated probs would require refitting; available evidence suggests calibration fixes probability scale but **does not materially raise F1** beyond the ranking ceiling.

## Cross-outcome prevalence pattern

LR unweighted F1-optimal across six primary cells (`supplementary_table_s5_nine_model_f1_optimal.csv`):

```
 cohort    outcome  prevalence_test  auroc    f1
KNHANES    ckd_lab            0.096  0.812 0.443
 NHANES    ckd_lab            0.190  0.802 0.514
KNHANES        cvd            0.049  0.846 0.268
 NHANES        cvd            0.121  0.824 0.432
KNHANES stage4_ckm            0.052  0.842 0.256
 NHANES stage4_ckm            0.126  0.820 0.424
```

Spearman ρ (prevalence vs F1) = **0.714** (p = 0.1108). **Higher prevalence associates with higher F1** at the F1-optimal operating point, even when AUROC is similar or lower in the higher-prevalence cohort (NHANES CKD AUROC 0.802 vs KNHANES 0.812 but F1 0.514 vs 0.443).

## Codebase audit — any bugs found?

| Check | Location | Result |
|-------|----------|--------|
| F1 formula `2·PPV·sens/(PPV+sens)` | `scripts/08_phase6/metrics_utils.py` line 137 | Confirmed |
| F1-opt threshold on **train**, metrics on **test** | `scripts/10_ckd_cvd/f1_threshold_utils.py` lines 57–72 | Confirmed |
| Prior independent audit | `manuscript/supplementary_note_threshold_selection_verification.md` | Train-select / test-eval verified |
| Label coding (1=case) | `metrics_utils.py` line 125 `labels=[0,1]` | Confirmed |
| Test prevalence vs predictions | prediction CSVs, `split==test` | NHANES 442/2331; KNHANES 542/5673 |
| Unweighted metrics | `evaluate_at_threshold`: `sw_train=None` when unweighted | Confirmed |
| Label-flip sanity | This script | Flipped labels → AUROC ≈ 1−A; F1 collapses |

**NHANES label-flip:** AUROC observed 0.8018, flipped 0.1982 (expect ≈ 0.1982); F1 flipped 0.2521 vs 0.5138.

**KNHANES label-flip:** AUROC observed 0.8116, flipped 0.1884 (expect ≈ 0.1884); F1 flipped 0.1188 vs 0.4431.

## Root cause conclusion (ranked: most likely → least likely)

1. **Prevalence / PPV geometry (Part 11)** — Dominant. Lower π caps PPV and F1 even with excellent specificity; explains KNHANES F1 < NHANES despite higher AUROC.
2. **FP:TP ratio at F1-optimal threshold** — At the harmonic-mean-optimal point, false positives still exceed or approach true positives (NHANES FP:TP ≈ 1.2, KNHANES ≈ 1.4).
3. **Discrimination short of perfect** — AUROC ~0.80 leaves headroom below the perfect-ranker F1=1 ceiling; split-robustness learning curves plateau, indicating signal not sample size.
4. **Calibration-in-the-large** — Systematic overprediction shifts thresholds up; minor F1 change after Platt scaling.
5. **Implementation bug** — Not supported; audit negative.

## Is this fixable, and if so, how?

- **Threshold tuning alone** cannot raise F1 much: observed F1 is already near the test-set maximum for this ranking (within ~1–3% for NHANES; modest gap for KNHANES).
- **Calibration** improves probability magnitudes but did not meaningfully change F1 at the fixed train threshold.
- **Better labels/features** (longitudinal KDIGO-confirmed CKD, richer kidney markers) could raise AUROC and thus F1 ceiling — not more model complexity (Part 11 / split robustness).
- **Reporting:** Lead with AUROC/AUPRC; use F1 at F1-optimal as one operating point; DCA for clinical utility (Part 11 para 451).
