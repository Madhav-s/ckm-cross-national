# Supplementary note: AUROC specification crosswalk (Advanced CKM / Stage 3–4)

## Question

Do Stage 3–4 (Advanced CKM) AUROCs in `outputs/classification_report/classification_metrics.csv` (logistic regression: **0.779** NHANES, **0.827** KNHANES, unweighted) match earlier summaries reporting **~0.865** / **0.912**?

## Short answer

**No — they are different reporting streams.** The **0.779 / 0.827** values are correct for the Phase 4 nine-model classification report. The **0.912** KNHANES value matches the **CKD/CVD manuscript pipeline** (Table 2). The **~0.865** NHANES value is **not** the primary manuscript point estimate; it is either the **design-aware bootstrap** AUROC or a **comparative supplementary** model, not the Phase 4 unweighted metric.

---

## Spec registry

| ID | Pipeline | Outcome label | NHANES LR AUROC | KNHANES LR AUROC | n (test) | n events (NH / KN) | Predictions source | Features | Weighting at metric |
|----|----------|---------------|-----------------|------------------|----------|---------------------|--------------------|----------|---------------------|
| **A** | Phase 4 → `classification_metrics.csv` | Stage 3–4 vs 0–2 | **0.779** | **0.827** | 2331 / 5673 | 416 / 657 | `outputs/phase4_internal/*_predictions.parquet` | Phase 4 Set B (outcome-specific) | Unweighted ROC |
| **B** | CKD/CVD manuscript (Table 2) | `advanced_ckm` (Stage34_CKM) | **0.815** (0.783–0.844) | **0.912** (0.895–0.927) | 2331 / 5673 | 416 / 657 | Re-fit LR at eval time: `stage4_ckm` feature set → `advanced_ckm` outcome | Stage 4 CKM feature set | Naive weighted bootstrap median |
| **C** | Design-aware sensitivity (S3) | `advanced_ckm` | **0.865** (0.851–0.878) | **0.912** (0.896–0.925) | same | same | Same as B | Same as B | PSU-within-stratum bootstrap |
| **D** | Comparative / supplementary | `direct_advanced_ckm` | **0.866** | **0.900** | same | same | `outputs/ckd_cvd/comparative/` | Stage 3–4 direct model | Unweighted point |

---

## Why A ≠ B (same outcome definition, different AUROC)

Both use **the same outcome**: `ckm_stage ∈ {3, 4}` (NHANES 416 events; KNHANES 657 events on the locked test split).

They differ in **prediction stream**:

- **Spec A** reads frozen Phase 4 test probabilities from `nhanes_predictions.parquet` / `knhanes_predictions.parquet`, trained in the Phase 4 runner with the Phase 4 feature protocol.
- **Spec B** (manuscript primary for Stage34_CKM) retrains logistic regression at manuscript evaluation using the **`stage4_ckm` feature list** to predict **`advanced_ckm`** (documented in `scripts/10_ckd_cvd/manuscript_common.py::load_test_predictions`). That mismatch (Stage 4 features, Stage 3–4 outcome) is intentional for the CKD/CVD supplement but produces **higher** discrimination (NHANES +0.036 AUROC; KNHANES +0.085).

`classification_metrics.csv` is produced by `scripts/compute_classification_report.py` from Spec A only. It does **not** contain CKD-lab, CVD, or Stage 4 CKM outcomes.

---

## Mapping to “0.865 / 0.912”

| Reported value | Matches spec | File / column |
|----------------|--------------|---------------|
| **0.779** NHANES | **A** | `classification_metrics.csv`, LR unweighted, any threshold row (AUROC threshold-free) |
| **0.827** KNHANES | **A** | same |
| **0.815** NHANES | **B** (primary Table 2) | `manuscript/tables/table2_discrimination.csv` |
| **0.912** KNHANES | **B** and **C** | Table 2; design-aware point ≈ 0.912 |
| **0.865** NHANES | **C** (design-aware) or **D** (~0.866 comparative) | `supplementary_table_s3_design_sensitivity.csv` design point; `comparative_metrics.csv` |

**Conclusion:** Do not compare terminal / classification-report AUROCs (Spec A) to manuscript Table 2 Stage34_CKM AUROCs (Spec B) without noting the prediction-stream difference. KNHANES **0.912** is shared across B and C; NHANES **0.865** is **not** Spec A — it is design-aware (C) or comparative (D), not the **0.779** Phase 4 value.

---

## Survey-weight-trained models

Survey-weighted **training** sensitivity for CKD-lab is archived separately (e.g. KEY_FINDINGS “archived spec” ~0.795 NHANES). That is distinct from Spec A/B/C above. Phase 4 `classification_metrics.csv` also includes `weight_spec=weighted` rows (same parquets, weighted training); LR NHANES AUROC **0.777**, KNHANES **0.827** — still Spec A, not manuscript Table 2.

---

*Generated from existing outputs; no models retrained.*
