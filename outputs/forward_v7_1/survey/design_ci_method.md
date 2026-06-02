# Design-adjusted confidence interval methodology (v7.1)

## Primary internal NHANES QWK
- Point estimate: **0.6559** (frozen v6.3 config retained: True)
- v6.3 baseline reference: **0.656**

## Design-adjusted CI (v6.3.4)
The reported design-adjusted 95% CI for NHANES internal QWK uses a **variance inflation factor (DEFF)** derived from comparing
i.i.d. and PSU-resampled bootstrap standard errors (`design_adjusted_qwk_ci` in `psu_bootstrap_v6_3.py`):

- DEFF = Var(SE from PSU bootstrap) / Var(SE from i.i.d. bootstrap)
- Adjusted SE = SE_iid × sqrt(DEFF)
- CI = point ± 1.96 × adjusted SE

This is **not** a fully design-consistent Rao–Wu or Fay–Herriot bootstrap. It inflates the i.i.d. interval width using the
ratio of PSU to i.i.d. sampling variance.

## PSU holdout corroboration (v7.7b)
Leave-one-PSU-out evaluation (all participants in held-out cluster; nested imputation + per-fold retuning):

| Statistic | QWK |
|-----------|-----|
| Mean | 0.6535 |
| SD | 0.0171 |
| Primary internal | 0.656 |

Similar mean QWK across masked PSUs supports stability of the primary estimate; the DEFF-based CI remains a conservative
approximation rather than a design-unbiased interval.

## Nested imputation sensitivity (v7.7a)
- Leaked OOF QWK (full-train imputer): 0.6602648782305321
- Nested OOF QWK (fold-wise imputer): 0.6625216372220838
- Test QWK delta (nested vs frozen config): +0.0022
