# Open protocol questions

This file accumulates any ambiguities encountered during pipeline execution
that should be resolved by an investigator before the affected branch is
finalized. An empty file is the desired end state.

| Branch / step | Question | Surfaced by | Status |
| --- | --- | --- | --- |
| NHANES BP variables | NHANES 2017-March 2020 used oscillometric blood pressure (P_BPXO: BPXOSY1-3, BPXODI1-3) instead of the auscultatory BPXSY1-4 / BPXDI1-4 that earlier cycles provided. The substitution is accepted; both NHANES 2017-March 2020 and KNHANES VIII use automated oscillometric blood pressure measurement, so the comparison is measurement-mode-consistent. | nhanes_harmonize.py | accepted/closed |
| forward_v2 | hsCRP absent in KNHANES VIII SPSS — NHANES-only | verify_codebook | open |
