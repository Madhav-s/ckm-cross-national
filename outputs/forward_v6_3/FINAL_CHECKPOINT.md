# Forward v6.3 — Final Checkpoint

## Primary model (v6.3.2; ECG label augmentation skipped)

- **Model:** ensemble_xgb_lgb
- **alpha:** 0.5, **thresholds:** [0.72, 0.52, 0.31]
- **NHANES internal QWK:** 0.6559
- **Design-adjusted 95% CI:** [0.590, 0.722] (DEFF=5.135)
- **v6.2 baseline QWK:** 0.656

## Transport (C3-correct indices; kidney-only KNHANES labels)

- **Strict QWK:** 0.6661 — AUROC stable across binary cuts (see Table 2)
- **Recalibrated QWK:** 0.6503; recall_stage3=0.0364
- **Recalibration:** Platt + cal-holdout threshold retune + temperature scaling (T=4.0)

## v6.3 enhancements

- **ECG subclinical CVD:** unavailable in NHANES 2017–2020 / KNHANES VIII — skipped (True)
- **Design-adjusted CI:** DEFF=5.135 vs i.i.d. bootstrap
- **UACR≥300 sensitivity:** identical 4-class labels on NHANES test (n=6 demoted at 5-class only)
- **Subgroups:** imported unchanged from v6.2

## Manuscript emphasis

- Transport AUROC ≥0.75 at stage≥3 cut; positive net benefit on DCA for internal and transport scenarios
- QWK 0.66–0.67 = moderate-to-substantial agreement, bounded by prevalence
- Cross-national utility supported by stable discrimination more than ordinal agreement alone

## Hash-guard (forward_v2–v6_2)

UNCHANGED
