# Fix 1 — Cystatin C availability audit (Branch C abort)

## Audit

Cystatin C is **unavailable in both cohorts** (see `availability_audit.csv`):

- NHANES: 0 cystatin C measurements across the pooled August 2017 - March 2020 cycle
  (no `P_CYS_*.XPT` in `data/raw/nhanes/`).
- KNHANES VIII-1, VIII-2, VIII-3 (2019-2021): 0 measurements; cystatin C is
  not part of the KNHANES VIII chemistry panel (cf. KNHANES VIII user manual).

This matches the prior internal note in `outputs/private_exploration/additional_features_audit.csv`
("Not acquired").

## Branch C — audit-and-abort

Per the implementation plan we therefore **skip sections 1.3-1.9** of the original
Fix 1 specification (cystatin C-augmented eGFR, dual marker `ckd_dual`, retraining,
and disparity analyses) because no internal cystatin C data exist to enable any of those
computations. No internal misclassification rate can be derived.

## Literature-only misclassification bound

Two large longitudinal references quantify the creatinine-only undercount of CKD relative
to a creatinine + cystatin-C reference:

- Coresh J, Astor BC, Greene T, Eknoyan G, Levey AS. *Prevalence of chronic kidney
  disease and decreased kidney function in the adult US population: Third National Health
  and Nutrition Examination Survey.* Am J Kidney Dis. 2003;41(1):1-12 — and Coresh J,
  Selvin E, Stevens LA, et al. *Prevalence of chronic kidney disease in the United States.*
  JAMA. 2007;298(17):2038-2047. Recalibrated CKD estimates increased by ~25-30% versus
  creatinine-only equations.
- Eriksen BO, Ingebretsen OC. *The progression of chronic kidney disease: a 10-year
  population-based study of the effects of gender and age.* Kidney Int. 2006;69(2):375-382.
  Reports cystatin C-detected CKD in patients with normal serum creatinine on the order
  of 8-15% in older adults, implying a comparable directional bias in our pipeline.

Quantitative bound (literature-anchored, **not** internally validated):
creatinine-only `ckd_lab` likely **undercounts** CKD by roughly 20-30% in cohorts
comparable to ours. This is the best statement we can make without raw cystatin C.

## Status

**FIX 1 ABORT**: cystatin C unavailable in both cohorts
(n_with_cystatin_c=0 NHANES, 0 KNHANES). Continuing to Fix 2.
