# Temporal Transport STOP

NHANES 2021–2023 cycle raw XPT files not found under `data/raw/nhanes/`.

## Missing components

- P_DEMO
- P_BMX
- P_BPXO
- P_BPQ
- P_MCQ
- P_KIQ_U
- P_DIQ
- P_SMQ
- P_ALQ
- P_PAQ
- P_TCHOL
- P_HDL
- P_TRIGLY
- P_GLU
- P_FASTQX
- P_GHB
- P_BIOPRO
- P_CBC
- P_ALB_CR
- P_HSCRP
- P_INS
- P_RXQ_RX
- P_LUX
- temporal_cycle_xpts

## Missing / unverified variables

- WTPH2YR

## Required for temporal transport

- L_/N_ cycle XPT files mirroring P_ manifest in `nhanes_files.py`
- Phlebotomy weight (`WTPH2YR`) for fasting subsample prevalence
- Harmonization path for 2021–2023 (not implemented until data present)
