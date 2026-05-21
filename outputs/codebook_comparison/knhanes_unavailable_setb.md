# KNHANES VIII unavailable Set B variables

This document records Set B candidates that are present in NHANES P_BIOPRO /
P_CBC but appear to be absent from the public-use KNHANES VIII SPSS files
(HN19/HN20/HN21_all.sav) under any reasonable variable name. The
investigator (or Korean co-investigator) should confirm these absences
before Set B is locked.

## Method

For each candidate, I searched the union of column names and Korean labels
across HN19_all.sav, HN20_all.sav, and HN21_all.sav (combined column count:
1,049 unique names) using `pyreadstat.read_sav(..., metadataonly=True)`. For
each candidate I tried multiple naming conventions (full English term,
abbreviated forms, and the corresponding Korean clinical term).

## Confirmed absent

| Candidate | Variable names attempted | Korean terms attempted | Result |
| --- | --- | --- | --- |
| Serum albumin | `HE_alb`, `HE_ALB`, `HE_albumin` | `혈청 알부민`, `알부민` (serum context) | Only urine albumin (`HE_Ualb`, `HE_Ualb_etc`) and dietary protein (`N_PROT`) are present. No serum albumin variable found. |
| Total protein | `HE_TP`, `HE_TPRO`, `HE_total_protein`, `HE_prot` | `총단백`, `단백` (serum context) | Only urine protein (`HE_Upro`) and dietary protein (`N_PROT`) are present. No serum total-protein variable found. |
| Alkaline phosphatase | `HE_ALP`, `HE_AlkP`, `HE_alp`, `HE_alkphos` | `알칼리성 인산분해효소`, `인산분해효소`, `ALP` | No match anywhere in column names or labels. |
| Gamma-glutamyl transferase | `HE_GGT`, `HE_GTP`, `HE_ggt` | `감마-GTP`, `GGT`, `r-GTP` | No match anywhere. |
| Total bilirubin | `HE_TB`, `HE_bilirubin`, `HE_TBIL` | `총빌리루빈`, `빌리루빈` (serum context) | Only urine bilirubin (`HE_Ubil`) present; no serum total bilirubin variable. |
| Serum sodium | `HE_Na`, `HE_sodium`, `HE_NA` | `혈청 나트륨`, `나트륨` (serum context) | Only urine sodium (`HE_UNa`) and dietary sodium (`N_NA`, `HEI_NA`) present. |
| Serum potassium | `HE_K`, `HE_potass`, `HE_Kp` | `혈청 칼륨`, `칼륨` (serum context) | Only urine potassium (`HE_Ukal`, `HE_Ukal_etc`) and dietary potassium (`N_K`) present. |
| Serum calcium | `HE_Ca`, `HE_calc`, `HE_calcium` | `혈청 칼슘`, `칼슘` (serum context) | Only dietary calcium (`N_CA`, `TLS_CA`) present. |
| Serum phosphate | `HE_P`, `HE_phosph`, `HE_Pi` | `혈청 인산`, `인산` | No match. |
| Neutrophil percentage | `HE_neut`, `HE_NEPCT`, `HE_neutrophil` | `호중구`, `호중구 백분율` | No differential WBC counts in KNHANES VIII public files. |
| Lymphocyte percentage | `HE_lymph`, `HE_LYPCT`, `HE_lymphocyte` | `림프구`, `림프구 백분율` | No differential WBC counts in KNHANES VIII public files. |

## Other Set B candidates found in KNHANES that were NOT in our pre-registered list

I encountered these while searching; they are flagged here in case the
investigator wants to add them to Set B before locking. They are **not**
included in `set_b_intersection_final.csv` because that would require
checking NHANES availability and updating both harmonizers.

| KNHANES variable | Korean label | Likely English meaning | NHANES analogue (to verify) |
| --- | --- | --- | --- |
| `HE_Uacid` | 요산 (note: the label says "요산" but in KNHANES VIII this is **serum uric acid**, not urine; column documentation needed) | Serum uric acid | `LBXSUA` in P_BIOPRO |
| `HE_insulin` | 인슐린 | Fasting serum insulin | not in NHANES P_ standard biochemistry; would need P_INS or special file |
| `HE_MCV`, `HE_MCH`, `HE_MCHC` | 평균적혈구용적 / 평균적혈구혈색소량 / 평균적혈구혈색소농도 | Mean corpuscular volume / Hb / Hb concentration | `LBXMCVSI`, `LBXMC`, `LBXMCHSI` in P_CBC |
| `HE_LDL_drct` | LDL-콜레스테롤(직접검사) | Directly-measured LDL-C | NHANES P_ uses Friedewald + Martin-Hopkins; direct LDL not in standard P_ file |
| `HE_HCHOL`, `HE_HTG`, `HE_HP`, `HE_DM_HbA1c` | Prevalence flags for hypercholesterolemia / hypertriglyceridemia / hypertension / diabetes (19+) | Derived diagnostic flags | Comparable composite flags computed in our pipeline |

## Investigator action requested

1. Confirm the eleven "Confirmed absent" rows.
2. Decide whether to add any of the five additional KNHANES variables
   listed above to Set B (especially `HE_Uacid` and the MCV/MCH/MCHC
   triplet, which have direct NHANES analogues). If added, both
   harmonizers will need to be updated and Set B re-locked.

Until investigator sign-off, the locked Set B is the 19 features with
`available_in_both == True` in `set_b_intersection_final.csv`.
