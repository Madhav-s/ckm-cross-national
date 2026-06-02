# Methods addendum — forward v7.1

## Nested imputation sensitivity (Fix v7.7a)
OOF threshold/alpha tuning in v6.3 fit the median imputer once on the full training set before cross-validation,
which can leak validation-fold statistics. We refit `FeaturePreparer` inside each CV fold (nested imputation).
The corrected OOF QWK was 0.6625 vs 0.6603 under the leaked pattern;
NHANES test QWK changed by +0.0022. Primary results retain the frozen v6.3 config
(test QWK 0.656) because |delta| < 0.005.

## Survey design CI (Fix v7.7c)
The design-adjusted 95% CI uses a variance inflation factor (DEFF) from PSU vs i.i.d. bootstrap standard errors,
not a Rao–Wu design-consistent bootstrap. See `design_ci_method.md` for full description.

## PSU holdout sensitivity (Fix v7.7b)
Leave-one-PSU-out mean QWK = **0.6535** (SD 0.0171), corroborating cluster stability vs primary 0.656.

## Diabetic calibration (Fix v7.8)
Among diabetics on NHANES test, calibration slope at cumulative cut ≥2 was undefined (all observed stages ≥2 after 4-class merge).
At cut ≥3, slope was **0.612** (cut>=3; cut>=2 degenerate on diabetic test). Non-diabetic slope at cut ≥2 was 0.838 (within 0.8–1.2).
Supplementary figure: `supplementary_diabetic_calibration.png`.

## Temporal transport limitation
NHANES 2021–2023 data were not available at the time of analysis; within-country temporal validation is a
priority for future work (see v7.3 STOP report).

## PREVENT comparison (Fix v7.9)
The v7.6 PREVENT row (QWK≈1.0) compared Option B and PREVENT-mapped **reference labels**, not model performance.
The non-circular comparison evaluates the Option B–trained ensemble against PREVENT-inclusive 4-class labels:
QWK = **0.656**, supporting partial alignment while confirming distinct label frameworks (Option B primary).
PREVENT-inclusive staging is largely predictable from kidney/metabolic features alone at moderate agreement,
consistent with the Option B framework for cross-national transport.
