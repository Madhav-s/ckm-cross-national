# Design Variables Audit (Step 1)

Survey design columns required for PSU-within-stratum bootstrap. Checked against processed analytic parquets on 2026-05-23.

## NHANES (`data/processed/nhanes_processed.parquet`)

| Variable | Role | In parquet | Missing | Merge needed |
|----------|------|------------|---------|--------------|
| `SDMVSTRA` | Masked variance stratum | Yes | 0 | No |
| `SDMVPSU` | Masked variance PSU | Yes | 0 | No |
| `WTMECPRP` | MEC exam weight | Yes | — | No |
| `SEQN` | Person ID | Yes | — | — |

**Source:** Harmonized from P_DEMO in [`scripts/03_harmonization/nhanes_harmonize.py`](../../scripts/03_harmonization/nhanes_harmonize.py). No merge from raw XPT required.

**Test split (n=2,331):** 24 strata, **3 unique PSUs** (same 3 PSUs in full analytic cohort n=6,992). Expected for NHANES 2017–Mar2020 masked design; PSU bootstrap has limited granularity (resampling from 3 clusters only).

## KNHANES (`data/processed/knhanes_processed.parquet`)

| Variable | Role | In parquet | Missing | Merge needed |
|----------|------|------------|---------|--------------|
| `kstrata` | Variance stratum | Yes | 0 | No |
| `psu` | Primary sampling unit | Yes | 0 | No |
| `wt_itvex_3yr` | 3-year scaled weight | Yes | — | No |
| `ID` | Person ID | Yes | — | — |

**Source:** Harmonized in [`scripts/03_harmonization/knhanes_harmonize.py`](../../scripts/03_harmonization/knhanes_harmonize.py). No raw merge required.

**Test split (n=5,673):** 27 strata, 564 PSUs (6–71 PSUs per stratum). Suitable for PSU-within-stratum bootstrap.

## Conclusion

**Proceed to Step 2.** Both cohorts have stratum and PSU columns in processed parquets. No demographic merge step required.
