# v4 Albuminuria Forensic Diagnostic Report

Hash-guard (excluding new diagnostics/): **UNCHANGED**

## Diag 1 — eGFR feature audit
- Parquet: `C:\Users\singhm\ckm-cross-national\outputs\forward_v4\processed\nhanes_processed_v4.parquet` (sha256 `ad7710b740e5965d...`)
- eGFR column `egfr_ckd_epi_2021` present in v4 parquet: **True** (copied from harmonized source; not computed in v4)
- eGFR missing: **0.00%**; min/median/max = 13.9 / 96.3 / 163.6
- eGFR in active features: **True**; matrix column index **25**
- Post-imputation train eGFR non-missing: **100.0%**
- Prepared columns (34): includes `egfr_ckd_epi_2021` plus missingness indicators for high-missing Set B vars (e.g. homa_ir)

## Diag 2 — UACR label audit
- Adults with valid UACR: **6928**; prevalence UACR≥30: **0.132** (13.2% vs literature ~10% — see note below)
- Label recompute matches stored column: **True**
- NHANES test: **308** positives / **2308** (prev **0.133**) — matches metrics.csv n=2308
- Among albuminuria cases: **79.1%** have eGFR≥60 (albuminuria without advanced CKD is common)

## Diag 3 — Single-feature eGFR logistic regression
- Test AUROC: **0.5933**
- F1 @ 0.5: **nan**; F1 @ OOF threshold (0.165): **0.2763**

## Diag 4 — XGBoost configuration
- objective=`binary:logistic`; num_class=None; n_estimators=200; lr=0.05; random_state=20260533
- No early stopping; **200** trees fitted
- Model **not saved** to disk in v4 pipeline

## Diag 5 — Feature importance (refitted XGB, same config)
- eGFR rank: **#2** by gain (importance=0.061); **#1** is `on_ras_blocker` (0.195)
- Top features: see `diag5_feature_importance.csv`

## Diag 6 — Split integrity
- Raw split 4680/2312 → valid albuminuria **4620** / **2308** (drops 23 test rows with missing UACR/age)
- Dummy mean-label AUROC: **0.5000** (expect ~0.5)

## Diag 7 — Transport anomaly
- NHANES test eGFR median **96.9** vs KNHANES **99.4**
- Prevalence NHANES test **0.133** vs KNHANES **0.087**
- Strict transport uses locked threshold **0.142477**; no recalibration
- KNHANES strict AUROC **0.6906**; confusion TP/FP/FN/TN = 701/3556/712/11255

## Root cause summary

**Single-feature eGFR AUROC = 0.5933. Expected ~0.72–0.76.**

Therefore the primary problem is: **expectations mismatch — eGFR alone AUROC 0.59 (not ~0.72–0.76) because UACR≥30 is largely independent of eGFR here (79% of positives have eGFR≥60). No pipeline bug for missing eGFR, wrong split, or XGB misconfiguration. Full XGB (0.685) actually exceeds eGFR-only (0.593).**

### Key findings (not necessarily bugs)
1. **eGFR IS in the feature matrix** — not silently dropped.
2. **Full XGB AUROC (0.685) exceeds eGFR-only (0.593)** — multivariate Set B adds signal; the pipeline is not underfitting relative to the eGFR ceiling.
3. **13.2% prevalence** vs ~10% literature: cycle/years (2017–Mar 2020), single-visit UACR≥30 (not persistent), adults≥20 analytic set.
4. **Many albuminuria positives have eGFR≥60** — predicting UACR≥30 from eGFR alone is intrinsically limited (eGFR targets filtration, not albumin leak).
5. **KNHANES transport AUROC > NHANES internal** likely reflects **cohort/prevalence shift** (lower prev 8.7% vs 13.3% test) and **eGFR distribution**, not leakage — strict path uses NHANES-frozen threshold without recalibration.

### Ranked corrective actions for v4.9 (plan only)
1. Reconcile expected AUROC with **eGFR-only benchmark** before claiming underperformance.
2. Add **UACR/log-UACR univariate** and **PREVENT** benchmarks (available in harmonized data).
3. Consider **class_weight/scale_pos_weight** for F1 (AUROC unchanged) if F1 is reporting goal.
4. **Persist models** and log `feature_names_in_` for auditability.
5. Evaluate **persistent albuminuria** or **A2/A3** staging vs binary UACR≥30 for clinical alignment.

## Artifacts
- `diag1_egfr_audit.csv` … `diag7_transport_anomaly.csv`
- `hash_guard_before.csv`
