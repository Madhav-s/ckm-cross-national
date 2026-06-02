# Threshold selection verification (CKD/CVD vs classification report)

**Date:** 2026-05-23  
**Question:** Do manuscript thresholds use training or test predictions? Does `CLASSIFICATION_REPORT.md` contradict pre-registration?

## Executive summary

| Pipeline | F1-optimal threshold | Youden (`youden_train`) | Classification metrics evaluated on |
|----------|----------------------|-------------------------|-------------------------------------|
| **CKD/CVD manuscript** (`scripts/10_ckd_cvd/`) | **Training** fold | **Training** fold | **Test** fold |
| **Phase 4 classification report** (`scripts/compute_classification_report.py`) | **Test** fold | **Test** fold | **Test** fold |

**Manuscript Tables 2, 3, and 5 are consistent with the pre-registered rule** (Youden on training predictions; F1-optimal uses the same train-select / test-eval pattern). The optimistic caveat in `CLASSIFICATION_REPORT.md` applies to the **Phase 4 nine-model Advanced CKM report only**, not to the CKD/CVD manuscript tables.

**No methodological fix is required for manuscript primary tables** based on this audit. Consider clarifying in the paper that Supplementary S1 / Phase 4 classification report thresholds differ if both are cited.

---

## 1. `f1_optimal_thresholds.csv`

**Source:** `scripts/10_ckd_cvd/run_f1_improvement.py` → `step1_thresholds()`

**Logic:** `scripts/10_ckd_cvd/f1_threshold_utils.py::evaluate_at_threshold()`

```python
tval, _ = f1_optimal_threshold(y_train, p_train, ...)  # grid 0.05–0.95 on TRAIN
# then bootstrap_confusion_cis(y_test, p_test, tval, ...)  # metrics on TEST
```

Predictions loaded from `outputs/ckd_cvd/predictions/{cohort}_{outcome}_{model}.csv` with `split == "train"` vs `"test"`.

**Verified:** `manuscript/tables/table3_f1_optimal_operating.csv` LR thresholds match cache exactly (e.g. NHANES CKD-lab 0.60, KNHANES CKD-lab 0.74).

---

## 2. Youden (`youden_train`)

**Source:** `scripts/10_ckd_cvd/run_ckd_cvd_evaluation.py` line 92:

```python
("youden_train", youden_threshold(y_tr, p_tr))
```

`youden_threshold` is `scripts/08_phase6/metrics_utils.py` (ROC-based on supplied labels/probs).

**Verified:** NHANES CKD-lab LR Youden threshold in S1 = **0.559029**; recomputed from train predictions = **0.559029**.

Pre-registration (`manuscript/preregistration_amendment_ckd_cvd.md`, Thresholds section): *"Youden-optimal (computed on **training-fold predicted probabilities only**)"* — **matches implementation**.

---

## 3. Manuscript primary tables

| Table | Threshold use | Source chain |
|-------|---------------|--------------|
| **Table 2** | None (AUROC/AUPRC/Brier only) | `manuscript_primary_cis.csv` → `run_naive_weighted_bootstrap.py` → test predictions |
| **Table 3** | **F1-optimal from cache** (train-derived) | `table3_f1_optimal()` filters `manuscript_primary_cis.csv` for `threshold_type == f1_optimal` |
| **Table 5** | **F1-optimal:** `direct_stage4` uses `load_f1_optimal_threshold(prefix, "stage4_ckm")` (train cache); `or_combined` / `stacked_meta` use `f1_optimal_threshold(y_tr, p_tr)` at table build | `run_manuscript_tables.py::table5_phase_f()`; F1 bootstrapped on **test** probs |

`manuscript_primary_cis.csv` is built by `run_naive_weighted_bootstrap.py`, which loads `t_f1 = load_f1_optimal_threshold(...)` from cache and applies it to **test** labels/probabilities for confusion metrics.

**Table 3 does not include `youden_train` rows** (F1-optimal operating characteristics only). Youden remains in Supplementary Table S1.

---

## 4. Supplementary Table S1

Built from `outputs/ckd_cvd/threshold_metrics_{outcome}_all.csv` (unweighted), which concatenates:

- Phase D evaluation (`run_ckd_cvd_evaluation.py`): fixed 0.3/0.5 + **youden_train** (train threshold → test metrics)
- F1 improvement Step 1 (`run_f1_improvement.py`): **f1_optimal** rows appended (train threshold → test metrics)

---

## 5. Why `CLASSIFICATION_REPORT.md` differs

`scripts/compute_classification_report.py` reads **test-only** rows from Phase 4 parquets (`y_true`, `y_prob` on the test fold) and calls `f1_optimal_threshold(y_true, y_prob)` and `youden_threshold(y_true, y_prob)` on that same array.

That is **test-on-test threshold tuning** and is correctly flagged as optimistic in the report caveat. It is a **different script and outcome stream** (Phase 4 Advanced CKM parquets), not the CKD/CVD manuscript pipeline.

---

## 6. Minor nuance (not test-fold leakage)

For **sklearn** models, train-fold probabilities in prediction CSVs are **in-sample** (model fit on train, scored on train). Pre-registration language ("training-fold predicted probabilities") permits this. Neural nets use an internal 80/20 train/validation split for early stopping but export probabilities on the full train index; threshold search on those train rows is still not test-fold leakage, but may be slightly optimistic for deep models.

---

## 7. F1-optimal vs pre-registration

Pre-registration lists thresholds **0.3, 0.5, Youden-train** only. **F1-optimal** was added in the post-hoc F1 improvement pass but follows the **same train-select / test-eval** protocol as Youden in the CKD/CVD code.

---

*Audit used existing files only; no models retrained.*
