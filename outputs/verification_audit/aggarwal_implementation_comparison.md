# Aggarwal et al. CKM Implementation Comparison

Date accessed: 2026-05-21

## Source located

Primary comparator:

- Aggarwal R, Ostrominski JW, Vaduganathan M. *Prevalence of Cardiovascular-Kidney-Metabolic Syndrome Stages in US Adults, 2011-2020.* JAMA. 2024;331(21):1858-1860. doi:10.1001/jama.2024.6892.

Publicly accessible details were limited because the JAMA item is a short research letter and the full eMethods/supplement was not available through the accessible sources during this audit. However, a later JAMA Network Open analysis explicitly states it defined CKM stages "based on the criteria from Aggarwal et al, with modifications for NHANES data" and gives detailed operational definitions. I used that as the most transparent public proxy for Aggarwal's implementation details:

- Guo J et al. *Prevalence of Cardiovascular-Kidney-Metabolic Syndrome Stages by Social Determinants of Health.* JAMA Network Open. 2024;7(11):e2445309. doi:10.1001/jamanetworkopen.2024.45309.

## Published comparator prevalence

Aggarwal et al. reported approximately:

- Stage 0: 10.6%
- Stage 1: 25.9%
- Stage 2: 49.0%
- Stage 3: 5.4%
- Stage 4: 9.2%

This differs from the earlier working expectation of Stage 0 around 13%; 13.6% appears in Guo et al.'s separate NHANES 1999-2018 age-standardized analysis, not Aggarwal's 2011-2020 research letter.

## Operationalization comparison

### Prediabetes

Aggarwal/Guo proxy:

- Stage 1 includes prediabetes defined as fasting blood glucose 100-124 mg/dL OR HbA1c 5.7%-6.4%.
- The Guo text also says "or taking diabetes medications" under Stage 1, but diabetes itself is Stage 2, so this likely reflects a compressed description rather than a mutually exclusive staging rule.

Our implementation:

- Stage 1 prediabetes is HbA1c 5.7%-6.4% OR fasting glucose 100-125 mg/dL.
- Diabetes medication/self-reported diabetes/lab diabetes routes classify Stage 2 via `has_diabetes`.

Judgment:

- Prediabetes handling is materially similar. Our fasting glucose upper bound includes 125 mg/dL, while Guo describes 100-124 mg/dL. This boundary affects very few participants and cannot plausibly explain a multi-point Stage 0 gap.

### Hypertension threshold

Aggarwal/Guo proxy:

- Stage 2 includes "hypertension" but the detailed public text does not restate the numeric threshold. Because it cites AHA CKM staging and uses TG >=135 mg/dL, the likely implementation is AHA-strict hypertension (SBP >=130 or DBP >=80 or antihypertensive treatment), not JNC7 140/90.

Our implementation:

- Stage 2 hypertension uses SBP >=130 OR DBP >=80 OR antihypertensive medication OR self-reported hypertension.

Judgment:

- Potential difference: our inclusion of self-reported hypertension may classify some participants as Stage 2 even with measured BP below 130/80 and no medication. If Aggarwal used measured BP/treatment only, our Stage 2 may be slightly higher and Stage 0/1 slightly lower.
- This should be tested in Block C sensitivity, but it is not a confirmed bug.

### Stage 1 adiposity thresholds

Aggarwal/Guo proxy:

- BMI 25-29.9 or waist >=88 cm for women / >=102 cm for men.
- Public Guo methods do not mention Asian-specific BMI/waist thresholds.

Our implementation:

- Non-Asian NHANES participants use BMI >=25 or waist >=88 women / >=102 men.
- NHANES Asian participants (`RIDRETH3 == 6`) use Asian-specific BMI >=23 or waist >=80 women / >=90 men, per the pre-registered protocol.

Judgment:

- This is a real method difference. Applying Asian-specific thresholds will move some NHANES Asian participants from Stage 0 to Stage 1, reducing our Stage 0 prevalence relative to Aggarwal if Aggarwal used the general US thresholds for all NHANES participants.
- Because NHANES Asian adults are a minority of the analytic sample, this may explain part but not all of a 2-3 percentage point Stage 0 difference.

### Stage 2 triglycerides and metabolic risk factors

Aggarwal/Guo proxy:

- Stage 2 includes elevated fasting serum triglycerides >=135 mg/dL, hypertension, diabetes, metabolic syndrome, or moderate/high-risk CKD by KDIGO.

Our implementation:

- Stage 2 includes TG >=135 mg/dL, hypertension, diabetes, or moderate/high-risk CKD.
- The stage assignment function does not explicitly add full metabolic syndrome as a separate Stage 2 criterion, but metabolic syndrome components are largely captured through adiposity, hypertension, TG, glycemia, and HDL-related pathways. HDL low alone as part of metabolic syndrome may not independently trigger Stage 2 unless full metabolic syndrome is reconstructed.

Judgment:

- If Aggarwal implemented full metabolic syndrome as an independent Stage 2 route, while our canonical function does not independently trigger on full metabolic syndrome, our Stage 2 would be expected to be lower, not higher. This does not explain lower Stage 0; Stage 0 is already protected by absence of Stage 1 adiposity/prediabetes and Stage 2 hypertension/TG/diabetes/CKD.

### Stage 3

Aggarwal/Guo proxy:

- Stage 3 includes very-high-risk CKD by KDIGO or high predicted 10-year CVD risk using AHA PREVENT.
- High CVD risk defined as PREVENT 10-year total CVD risk >=20%.
- Guo excluded participants whose PREVENT risk could not be estimated due to age <30, age >79, missing values, or extreme values.

Our implementation:

- Stage 3 uses PREVENT >=20% and very-high-risk CKD.
- We also classify severe albuminuria (A3) as Stage 3 per protocol.
- Eligibility excludes adults missing any of the five stage-defining domains but retains adults outside PREVENT's supported input range with missing PREVENT risk unless another stage criterion applies.

Judgment:

- There may be differences in how adults age 20-29 and those with PREVENT-invalid inputs are handled. Aggarwal's research-letter sample is adults >=20, but the public Guo proxy excludes <30 for PREVENT applicability. Our analytic sample includes adults >=20 and stages them when other CKM information is available.
- This affects comparability but probably not the Stage 0 gap alone.

### Stage 4

Aggarwal/Guo proxy:

- Stage 4 includes self-reported coronary heart disease, angina, heart attack, heart failure, or stroke.

Our implementation:

- NHANES Stage 4 includes self-reported MI, angina, stroke, CHD, or heart failure.
- KNHANES Stage 4 is limited to MI, angina, and stroke because comparable CHD/HF variables are absent.

Judgment:

- NHANES Stage 4 is aligned with Aggarwal/Guo.

### Missing components and excluded subgroups

Aggarwal/Guo proxy:

- Guo excluded pregnant or lactating participants and those for whom PREVENT could not be estimated. The exact Aggarwal missing-component exclusion rule was not available in public detail.

Our implementation:

- Exclude age <20, pregnant participants, NHANES dialysis patients, and participants missing any entire stage-defining domain (BMI/waist, BP, glucose/HbA1c, lipids, creatinine).
- Do not impute.

Judgment:

- Our "missing any stage-defining domain" rule may be stricter than Aggarwal's. If excluded participants are less healthy or have missing fasting labs, this can shift prevalence. Direction is uncertain without reproducing Aggarwal's code.

## Conclusion

The NHANES Stage 0 deviation is **likely methodological rather than an obvious implementation bug**.

The main plausible drivers are:

1. Our use of Asian-specific BMI/waist thresholds for NHANES Asian participants, which Aggarwal/Guo public methods do not mention.
2. Our inclusion of self-reported hypertension in the Stage 2 hypertension flag, if Aggarwal used measured BP/treatment only.
3. Different handling of PREVENT-ineligible ages/values and missing components.
4. The earlier comparator value of 13% appears to be from a different NHANES period/analysis; Aggarwal's reported Stage 0 is closer to 10.6%.

Recommendation for Block C: run two NHANES sensitivity analyses before treating the Stage 0 difference as substantive:

- Re-stage NHANES using general BMI/waist thresholds for all NHANES participants (no Asian-specific thresholds).
- Re-stage NHANES excluding self-reported hypertension from the Stage 2 hypertension criterion.

Do not change the primary implementation unless the sensitivity analyses show the pre-registered CKM implementation is not the intended estimand.

