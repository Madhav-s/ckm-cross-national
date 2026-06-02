# Key Findings Summary

Plain-language discussion bullets with exact numbers from manuscript tables.

## Discrimination (Table 2)

- **NHANES CKD-lab:** AUROC 0.805 (0.771–0.836) (n=2331, events=442).
- **NHANES CVD:** AUROC 0.782 (0.744–0.818) (n=2331, events=281).
- **NHANES Stage4_CKM:** AUROC 0.791 (0.757–0.824) (n=2331, events=293).
- **NHANES Stage34_CKM:** AUROC 0.815 (0.783–0.844) (n=2331, events=416).
- **KNHANES CKD-lab:** AUROC 0.813 (0.785–0.839) (n=5673, events=542).
- **KNHANES CVD:** AUROC 0.884 (0.863–0.904) (n=5673, events=279).
- **KNHANES Stage4_CKM:** AUROC 0.882 (0.863–0.902) (n=5673, events=293).
- **KNHANES Stage34_CKM:** AUROC 0.912 (0.895–0.927) (n=5673, events=657).

## Operating characteristics at F1-optimal threshold (Table 3)

- **NHANES CKD-lab** (threshold=0.60): F1 0.498 (0.439–0.553), sensitivity 0.435 (0.370–0.498), specificity 0.953 (0.944–0.962).
- **NHANES CVD** (threshold=0.62): F1 0.364 (0.309–0.417), sensitivity 0.346 (0.281–0.417), specificity 0.936 (0.924–0.946).
- **NHANES Stage4_CKM** (threshold=0.63): F1 0.370 (0.317–0.428), sensitivity 0.341 (0.278–0.411), specificity 0.940 (0.929–0.951).
- **KNHANES CKD-lab** (threshold=0.74): F1 0.441 (0.399–0.485), sensitivity 0.391 (0.344–0.440), specificity 0.966 (0.961–0.971).
- **KNHANES CVD** (threshold=0.78): F1 0.239 (0.199–0.283), sensitivity 0.259 (0.209–0.316), specificity 0.964 (0.959–0.969).
- **KNHANES Stage4_CKM** (threshold=0.76): F1 0.245 (0.203–0.285), sensitivity 0.283 (0.229–0.335), specificity 0.958 (0.952–0.963).

## Threshold transportability

- F1-optimal probability thresholds for CKD-lab differed by cohort: NHANES 0.60 vs KNHANES 0.74 (Δ=0.14), reflecting lower event prevalence in KNHANES and limited transportability of a single operating point across populations.

## Calibration (Figure 2)

- Calibration slopes ranged from 0.62 to 1.44 across models and cohorts; intercepts ranged from −2.75 to −1.24. KNHANES models show more compressed slopes (below 0.8 for some), and the consistently negative intercepts indicate systematic overprediction (calibration-in-the-large): the models overestimate risk for average participants, particularly for KNHANES CVD and Stage 4 CKM. All models require recalibration before clinical use, and this systematic offset should be discussed in the manuscript text rather than treated as a plotting artifact.

## CI quality assurance

- Primary naive_weighted bootstrap point estimates are the median of B=2000 replicate metrics (2.5th–97.5th percentiles for CIs), aligning the reported point with the bootstrap distribution when survey weights are applied.

## Cross-national transport (Table 4)

- **nhanes internal CKD-lab:** AUROC 0.805 (0.771–0.836).
- **nhanes to knhanes CKD-lab:** AUROC 0.808 (0.781–0.834).
- **knhanes internal CKD-lab:** AUROC 0.813 (0.785–0.839).
- **knhanes to nhanes CKD-lab:** AUROC 0.782 (0.745–0.814).
- **nhanes internal CVD:** AUROC 0.782 (0.744–0.818).
- **nhanes to knhanes CVD:** AUROC 0.874 (0.854–0.893).
- **knhanes internal CVD:** AUROC 0.884 (0.863–0.904).
- **knhanes to nhanes CVD:** AUROC 0.800 (0.771–0.828).
- **nhanes internal Stage4_CKM:** AUROC 0.791 (0.757–0.824).
- **nhanes to knhanes Stage4_CKM:** AUROC 0.876 (0.858–0.894).
- **knhanes internal Stage4_CKM:** AUROC 0.882 (0.863–0.902).
- **knhanes to nhanes Stage4_CKM:** AUROC 0.804 (0.779–0.830).

## Phase F Stage 4 comparison (Table 5)

- **NHANES:** direct_stage4 0.791 (0.757–0.824); or_combined 0.789 (0.755–0.822); stacked_meta 0.786 (0.752–0.821).
- **KNHANES:** direct_stage4 0.882 (0.863–0.902); or_combined 0.880 (0.863–0.897); stacked_meta 0.883 (0.863–0.902).

## Survey-weight-trained model sensitivity (archived spec)

- Survey-weight-trained LR AUROC NHANES CKD-lab: 0.795 (0.751–0.816) [archived; not primary].
- Survey-weight-trained LR AUROC KNHANES CKD-lab: 0.811 (0.783–0.837) [archived; not primary].
- Survey-weight-trained LR AUROC NHANES CVD: 0.827 (0.717–0.800) [archived; not primary].
- Survey-weight-trained LR AUROC KNHANES CVD: 0.868 (0.858–0.901) [archived; not primary].
- Survey-weight-trained LR AUROC NHANES Stage4_CKM: 0.826 (0.717–0.800) [archived; not primary].
- Survey-weight-trained LR AUROC KNHANES Stage4_CKM: 0.868 (0.859–0.901) [archived; not primary].

## Draft methods paragraph — confidence intervals

Model performance was evaluated on held-out test sets comprising 33% of each cohort. Point estimates for population-representative metrics incorporated survey sampling weights. For survey-weighted metrics, the reported point estimate is the median of the bootstrap distribution (B=2000, stratified by outcome class), with 95% confidence intervals given by the 2.5th and 97.5th percentiles of the same replicates, so that point estimates and interval bounds refer to a single estimand. Bootstrap resampling used individuals rather than primary sampling units, consistent with standard practice in survey-based prediction modeling. This approach may modestly underestimate standard errors due to unaccounted design effects. A sensitivity analysis using PSU-within-stratum bootstrap produced similar CI widths (median difference -0.001, design vs primary; Supplementary Table S3), supporting the robustness of the primary estimates.
