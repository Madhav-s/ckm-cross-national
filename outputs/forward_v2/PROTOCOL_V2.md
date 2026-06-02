# Protocol V2 — Ordinal CKM Transportability (Postmortem v2)

**Status:** Active analysis protocol (supersedes headline F1 framing in Phase B–G tables).  
**Locked reference:** `outputs/ckd_cvd/` — read-only; do not overwrite.

## Primary estimand

- **Outcome:** Ordinal `ckm_stage` (0–4), assigned per Ndumele 2023 in harmonization.
- **Predictors:** Set B intersection (23 locked features) + Set B v2 additions that pass codebook gates in **both** cohorts.
- **Circularity rule:** Set A staging-defining variables are never predictors of `ckm_stage`.

## Secondary cross-sectional outcomes

| Outcome | Definition | Transport |
|---------|------------|-----------|
| `lab_suggestive_ckd` | Alias of `ckd_lab`; single-visit eGFR<60 or UACR≥30 | Both |
| `cvd_harmonized_3item` | MI \| angina \| stroke | **Primary for US↔KR transport** |
| `cvd` | 5-item NHANES; 3-item KNHANES | NHANES sensitivity only |
| `stage4_ndumele` | `ckm_stage == 4` | Both |
| `ckd_severe` | eGFR < 30 | Both |

## Metric hierarchy (headline tables)

1. **Ordinal:** Quadratic-weighted kappa, ±1-stage accuracy, MAE on stage.
2. **Binary secondary:** AUROC, AUPRC **with prevalence baseline in the same row**, Brier, calibration intercept/slope.
3. **Clinical utility:** Net benefit (DCA) at 5–25% thresholds; sensitivity at fixed 80% specificity (threshold from train only).
4. **F1:** Supplementary only — never Table 1.

## Forbidden

- SMOTE / synthetic oversampling
- F1-optimal threshold on test set
- Chasing F1 > 0.7 at 5–10% prevalence with AUROC ~0.80

## Split policy

- 67/33 stratified on `ckm_stage` (not inherited advanced_ckm split only).
- Seeds: `seeds.yaml` → `forward_v2.nhanes_ordinal_split_seed`, `forward_v2.knhanes_ordinal_split_seed`.

## Outputs

All v2 artifacts: `outputs/forward_v2/`
