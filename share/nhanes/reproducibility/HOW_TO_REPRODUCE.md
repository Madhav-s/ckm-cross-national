# How to reproduce the NHANES processed dataset

This bundle was built from publicly available NHANES 2017-March 2020 files at
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/. No restricted
data is required.

## Quick reproduction (preferred: conda)

```bash
conda env create -f environment.yml
conda activate ckm-cross-national
python run_nhanes_pipeline.py
```

`run_nhanes_pipeline.py` will:

1. Download the 18 required `P_*.XPT` files into `data/raw/nhanes/` and write
   `data/raw/nhanes/manifest.sha256` (SHA-256 of each file).
2. Run the harmonization end-to-end and write
   `data/processed/nhanes_processed.parquet` and `.csv`, plus all audit files.

## Pinned dependency reference

`environment.yml` pins the canonical Python 3.11 + pandas 2.2.2 + pyreadstat
1.2.7 stack used by the protocol. The bundled `pip-freeze.txt` is the literal
pip resolution from the development host (Python 3.13 with newer pandas/numpy
and other patch versions) and is included only as a secondary reference; the
conda environment from `environment.yml` is authoritative.

## Tests

The five derived-variable functions ship with a `pytest` suite under `tests/`:

```bash
pytest tests/
```

All 51 tests should pass before any acquisition is run.

## Pipeline layout under `scripts/`

```
01_nhanes_acquisition/
    download_nhanes.py     # programmatic .XPT download + SHA-256 manifest
    nhanes_files.py        # file manifest + per-file expected variables
03_harmonization/
    derived_variables.py   # Martin-Hopkins LDL, CKD-EPI 2021, PREVENT,
                           # KDIGO heat map, assign_ckm_stage
    recoding.py            # smoking, alcohol, PA, education, income, race
    nhanes_harmonize.py    # main harmonization runner (writes outputs)
```

`run_nhanes_pipeline.py` is a convenience driver that calls the two scripts
above in sequence.

## What is NOT in this bundle

- KNHANES files of any kind (Korean half lives in a separate share).
- Raw NHANES `.XPT` files (recipient downloads them via the script).
- Any modeling or inferential outputs.
