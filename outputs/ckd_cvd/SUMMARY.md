# CKD/CVD Extension — Analysis Summary

Plain-language overview of the CKD/CVD modeling extension (Phases A–G). All outputs live under `outputs/ckd_cvd/`; the pre-registration amendment is in `manuscript/preregistration_amendment_ckd_cvd.md`.

**Manuscript report:** `CKD_CVD_ANALYSIS_REPORT.md` (Phase 6-style summary with flags).

## Phase summaries

| Phase | Deliverable | Status |
|-------|-------------|--------|
| A | Pre-registration amendment + `feature_sets.yaml` | Complete |
| B | Outcome construction, descriptives, feasibility gate | Complete — **Phase F cleared** |
| C | 54 model fits (3 outcomes × 2 cohorts × 9 models), unweighted + weighted predictions | Complete |
| D | Threshold metrics (0.3, 0.5, Youden) + bootstrap CIs, weighted + unweighted | Complete |
| E | Logistic-regression transport (both directions, 3 outcomes) | Complete |
| F | Comparative Stage 4 (direct vs OR-combined vs stacked meta-logreg) | Complete |
| G | DCA curves (CKD-lab + CVD, internal + transport) | Complete |

## Feasibility gate (B.4)

| Cohort | Stage 4 test N | Gate (≥150) |
|--------|----------------|-------------|
| NHANES | 281 | Pass |
| KNHANES | 279 | Pass |

Phase F comparative analysis was run. KNHANES Stage 4 test prevalence is lower (~3.8% weighted) but above the 150-case threshold.

## Primary outcomes — logistic regression (Youden threshold, test set)

AUROC from probabilistic metrics; F1/sensitivity/specificity at Youden threshold derived on training fold.

| Outcome | Cohort | Weight spec | AUROC | F1 | Sens | Spec |
|---------|--------|-------------|-------|-----|------|------|
| CKD-lab | NHANES | Unweighted | 0.802 | 0.517 | 0.649 | 0.798 |
| CKD-lab | NHANES | Weighted | — | 0.450 | 0.593 | 0.833 |
| CKD-lab | KNHANES | Unweighted | 0.812 | 0.336 | 0.732 | 0.722 |
| CKD-lab | KNHANES | Weighted | — | 0.340 | 0.668 | 0.806 |
| CVD | NHANES | Unweighted | 0.824 | 0.403 | 0.786 | 0.710 |
| CVD | NHANES | Weighted | — | 0.401 | 0.716 | 0.797 |
| CVD | KNHANES | Unweighted | 0.846 | 0.225 | 0.821 | 0.717 |
| CVD | KNHANES | Weighted | — | 0.216 | 0.815 | 0.782 |
| Stage 4 CKM | NHANES | Unweighted | 0.820 | 0.391 | 0.858 | 0.653 |
| Stage 4 CKM | NHANES | Weighted | — | 0.347 | 0.778 | 0.704 |
| Stage 4 CKM | KNHANES | Unweighted | 0.842 | 0.227 | 0.814 | 0.724 |
| Stage 4 CKM | KNHANES | Weighted | — | 0.211 | 0.804 | 0.779 |

Full tables: `threshold_metrics_{outcome}_{cohort}.csv` and **`logreg_performance_summary.csv`** (machine-readable unified table).

## Transport — logistic regression AUROC (unweighted, test set)

| Scenario | CKD-lab | CVD | Stage 4 |
|----------|---------|-----|---------|
| NHANES internal | 0.802 | 0.824 | 0.820 |
| KNHANES internal | 0.812 | 0.846 | 0.842 |
| NHANES → KNHANES | 0.803 | 0.829 | 0.825 |
| KNHANES → NHANES | 0.788 | 0.797 | 0.795 |

Internal transport matches Phase C logreg (same train/test splits). Cross-national transport shows modest AUROC drop, largest for KNHANES → NHANES CKD-lab (~−0.02). Details: `transport/transport_metrics.csv`.

## Supplementary — Advanced CKM (Stage 3/4, non-primary)

Direct logreg on intersection features (exploratory; not pre-registered primary target):

| Cohort | AUROC |
|--------|-------|
| NHANES | 0.866 |
| KNHANES | 0.900 |

See `comparative/comparative_metrics.csv` (`stage34_supplementary` rows).

## Phase F — Stage 4 comparison (intersection features, primary)

| Cohort | Model | AUROC | F1 (Youden) |
|--------|-------|-------|-------------|
| NHANES | Direct Stage 4 | 0.825 | 0.422 |
| NHANES | OR-combined (CKD-severe + CVD) | 0.828 | 0.425 |
| NHANES | Stacked meta-logreg | 0.824 | 0.421 |
| KNHANES | Direct Stage 4 | 0.844 | 0.229 |
| KNHANES | OR-combined | 0.839 | 0.231 |
| KNHANES | Stacked meta-logreg | 0.844 | 0.235 |

Phase F values are from comparative_metrics.csv at F1-optimal thresholds, matching manuscript Table 5.

NHANES: OR-combination slightly improves F1 at Youden; direct vs OR ΔAUROC ≈ −0.003 (95% bootstrap CI includes 0). Stacked meta shows better DCA net benefit at pt=0.20 on NHANES. Details: `comparative/COMPARATIVE_ANALYSIS.md`.

Supplementary Stage 3/4 (`advanced_ckm`) and full per-outcome feature runs are in `comparative/comparative_metrics.csv`.

## Flags and asymmetries

1. **Weighted vs unweighted:** Weighted evaluation increases specificity and lowers sensitivity for CKD-lab and Stage 4 (survey-weighted prevalence alignment). CVD shows modest weighted/unweighted divergence on NHANES.
2. **Cross-cohort CVD definition:** KNHANES CVD excludes self-reported CHD/HF (MI + angina + stroke only). KNHANES CVD/Stage 4 prevalence ~3.8% weighted vs NHANES ~9.9%.
3. **CKD-self-report:** Not harmonized — outcome column is NaN; not modeled.
4. **CVD-medication-augmented:** Proxy uses antihypertensive + lipid-lowering only (no antiplatelet/anticoagulant harmonization).
5. **CKD-lab prevalence:** Single-timepoint KDIGO-lab definition yields higher prevalence than published dipstick/UACR benchmarks (~14% NHANES weighted vs ~5.5% benchmarks); see `descriptive/ckd_lab_prevalence_flags.csv`.
6. **Logistic regression convergence:** Some L2 fits hit `max_iter=5000` on expanded Set A+B feature space; predictions still written (same as Phase 4 pattern).

## Key output paths

- **Unified logreg table:** `logreg_performance_summary.csv`
- Predictions: `predictions/{cohort}_{outcome}_{model}.csv`
- Evaluation: `threshold_metrics_*.csv`, `confusion_matrices/`
- Transport: `transport/transport_metrics.csv`
- Comparative: `comparative/COMPARATIVE_ANALYSIS.md`
- DCA: `dca/dca_net_benefit.csv`, `dca/dca_*.png`
- Descriptives: `descriptive/`

## Execution

Single orchestrator (Phases B–G + summary CSV):

```text
python scripts/10_ckd_cvd/run_all.py
python scripts/10_ckd_cvd/run_all.py --from evaluation   # resume from Phase D
```

Individual phases:

```text
python scripts/10_ckd_cvd/run_phase_b_descriptive.py
python scripts/10_ckd_cvd/run_ckd_cvd_models.py
python scripts/10_ckd_cvd/run_ckd_cvd_evaluation.py
python scripts/10_ckd_cvd/run_ckd_cvd_transport.py
python scripts/10_ckd_cvd/run_comparative_stage4.py
python scripts/10_ckd_cvd/run_ckd_cvd_dca.py
python scripts/10_ckd_cvd/run_logreg_summary.py
```

Phase 4 split indices were inherited (`load_primary_split_indices`); no new train/test splits were generated.
