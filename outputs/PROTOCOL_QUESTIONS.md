# Open protocol questions

This file accumulates any ambiguities encountered during pipeline execution
that should be resolved by an investigator before the affected branch is
finalized. An empty file is the desired end state.

| Branch / step | Question | Surfaced by | Status |
| --- | --- | --- | --- |
| NHANES BP variables | NHANES 2017-March 2020 used oscillometric blood pressure (P_BPXO: BPXOSY1-3, BPXODI1-3) instead of the auscultatory BPXSY1-4 / BPXDI1-4 that earlier cycles provided. The pipeline applied the same 'drop reading 1 of 3' rule to the oscillometric series. Confirm that this substitution is acceptable for the cross-national comparison. | nhanes_harmonize.py | open |
