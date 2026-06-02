# C1 audit — ordinal pipeline applicability (Fix v6.2.2)

## Source of C1

- File: `scripts/10_ckd_cvd/prep_data.py`
- SHA-256: `e7e666d9c7af255b5371abea7d2b7ff20ff8e173f05e52476b142a0c4c581b8c`
- Issue: `get_outcome_y()` fills missing binary outcomes with `0` (false negatives in CKD/CVD stack).

## Forward pipeline scan

**No references** to `get_outcome_y` or `prep_data` under `scripts/11_forward_v2` … `scripts/11_forward_v6_2`.

## Ordinal label completeness (`ckm_stage_4class`)

```
 cohort      split     n  n_missing_label  n_valid_label
 NHANES      train  4661                0           4661
 NHANES       test  2331                0           2331
KNHANES train_full 11346                0          11346
KNHANES  test_uacr  5394                0           5394
```

## Verdict

**NOT APPLICABLE to ordinal pipeline**

The ordinal forward stack assigns labels via `build_v6_frame()` / Option B, restricting to rows with non-missing `ckm_stage_orig`. All NHANES train/test and KNHANES transport test rows have observed `ckm_stage_4class` (zero NaN). C1 affects only the CKD/CVD auxiliary stack.

**Manuscript note:** Do not conflate CKD/CVD binary outcome metrics (subject to C1) with ordinal CKM staging metrics.