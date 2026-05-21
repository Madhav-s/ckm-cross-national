# KNHANES VIII Stage 4 variable audit

This document records the exact KNHANES VIII variable identifiers, original
Korean labels (as captured from the SPSS metadata of HN19/HN20/HN21_all.sav),
and the response codes used to map a "yes" Stage 4 condition.

| Harmonized column | KNHANES variable | Korean label (verbatim from SPSS metadata) | English working translation | Yes code (mapped to 1) | No code (mapped to 0) | Codes mapped to NaN |
| --- | --- | --- | --- | --- | --- | --- |
| `self_reported_mi` | `DI5_dg` | 심근경색증 의사진단 여부 | "Have you ever been diagnosed by a doctor with myocardial infarction?" | `1` (yes, doctor-diagnosed) | `0` (no) | `8` inapplicable / `9` unknown / blank |
| `self_reported_angina` | `DI6_dg` | 협심증 의사진단 여부 | "Have you ever been diagnosed by a doctor with angina pectoris?" | `1` (yes, doctor-diagnosed) | `0` (no) | `8` inapplicable / `9` unknown / blank |
| `self_reported_stroke` | `DI3_dg` | 뇌졸중 의사진단 여부 | "Have you ever been diagnosed by a doctor with stroke (cerebrovascular accident)?" | `1` (yes, doctor-diagnosed) | `0` (no) | `8` inapplicable / `9` unknown / blank |
| `self_reported_chd` | (none) | -- | KNHANES VIII has no separate self-reported coronary heart disease item; `DI4_dg` is an MI/angina composite that we did not import. | -- | -- | -- |
| `self_reported_hf` | (none) | -- | KNHANES VIII has no self-reported heart-failure diagnosis item. | -- | -- | -- |

## Interpretation

All three available KNHANES Stage 4 items use the "physician-diagnosed"
gateway (`의사진단 여부`), which is the conservative wording. They do not
ask about chest pain symptoms in general, so the Stage 4 over-count
relative to Park et al. 2025 (5.0% vs 2.8%) is unlikely to be driven by
question wording.

Plausible alternative explanations to discuss with the Korean co-investigator:

1. Park et al. may operationalize Stage 4 using validated event ascertainment
   (e.g., NHIS hospitalization or claims data linkage) rather than KNHANES
   self-report, which is known to overestimate prevalence.
2. Park et al. may restrict Stage 4 to MI + stroke only and treat angina as
   Stage 3-equivalent, which would shift roughly one-third of our Stage 4 cases
   down.
3. The 9-code ("unknown") response is mapped to NaN here; Park et al. may
   treat 9 as "no", which would reduce the Stage 4 denominator slightly.

No primary-implementation change is made pending investigator guidance.
