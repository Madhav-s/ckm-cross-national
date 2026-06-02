# Combined binary models A/B/C

## Model A
Composite lab_suggestive_ckd = eGFR<60 OR UACR>=30; eGFR/UACR excluded from features. AUROC ceiling ~0.73 -> F1 ceiling ~0.50-0.52 at F1-optimal threshold.

## Model B
Albuminuria UACR>=30; low prevalence (~13%) and weak eGFR-albuminuria coupling in general population -> F1 ceiling ~0.32 (biological, not pipeline bug).

## Model C
Cardio-metabolic disease = harmonized 3-item CVD OR self-report diabetes (DIQ010/DE1_dg); features include Set B v2 + eGFR + UACR as risk factors.
