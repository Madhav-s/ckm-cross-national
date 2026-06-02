"""Assemble the shareable NHANES bundle and write a single zip archive.

Produces:

    share/nhanes/                              (assembled directory)
    share/nhanes_share_YYYYMMDD.zip            (the shareable archive)
    share/nhanes_share_YYYYMMDD.zip.sha256     (SHA-256 of the archive)

Contents follow the pre-registered list:

    nhanes_processed.parquet
    nhanes_processed.csv
    nhanes_data_dictionary.csv
    nhanes_flow.csv
    nhanes_missingness.csv
    nhanes_range_violations.csv
    nhanes_codebook_substitutions.csv
    nhanes_staging_diagnostics/
        stage1_breakdown_nhanes.csv
        prediabetes_rule_sensitivity.csv
        stage4_breakdown_nhanes.csv
        prevent_missingness_breakdown_nhanes.csv
    README.md
    reproducibility/
        environment.yml
        seeds.yaml
        pip-freeze.txt              (pinned pip lock; conda-lock unavailable)
        HOW_TO_REPRODUCE.md
        run_nhanes_pipeline.py      (convenience driver)
        scripts/                    (acquisition + harmonization + tests)
        tests/

Run:
    python scripts/00_setup/build_share_bundle.py
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SHARE_DIR = ROOT / "share" / "nhanes"
DIAG_DIR = SHARE_DIR / "nhanes_staging_diagnostics"
REPRO_DIR = SHARE_DIR / "reproducibility"


def _ensure_empty(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_codebook_substitutions(src: Path, dst: Path) -> None:
    """Extract the NHANES BP-substitution rows from missing_variables.csv."""
    df = pd.read_csv(src)
    nhanes_rows = df[df["dataset"].astype(str).str.startswith("NHANES")]
    nhanes_rows.to_csv(dst, index=False)


def write_readme(target: Path, n_rows: int, n_cols: int, column_list: list[str]) -> None:
    set_a = {
        "age", "sex", "is_asian", "ridreth3",
        "bmi", "waist",
        "sbp_mean", "dbp_mean", "bp_rule_used",
        "total_cholesterol", "hdl", "triglycerides", "ldl_martin_hopkins",
        "fasting_glucose", "hba1c",
        "serum_creatinine", "egfr_ckd_epi_2021",
        "urine_albumin", "urine_creatinine", "uacr", "kdigo_category",
        "smoking_current", "smoking_status",
        "has_diabetes", "has_hypertension",
        "on_antihypertensive", "on_lipid_lowering", "on_glucose_lowering",
        "self_reported_mi", "self_reported_angina", "self_reported_stroke",
        "self_reported_chd", "self_reported_hf",
        "prevent_10yr_total_cvd",
        "ckm_stage", "ckm_stage_sensitivity_prevent10",
    }
    set_b_minus_dropped = {
        "bun", "bun_creatinine_ratio",
        "tg_hdl_ratio", "tc_hdl_ratio", "ldl_hdl_ratio", "non_hdl",
        "alt", "ast", "alp", "ggt", "total_bilirubin",
        "serum_albumin", "total_protein",
        "sodium", "potassium", "calcium", "phosphate",
        "hemoglobin", "hematocrit", "rbc", "wbc", "platelets",
        "neutrophils_pct", "lymphocytes_pct",
        "alcohol_category",
        "pa_met_min_week", "pa_category",
        "education_2level", "indfmpir", "income_quintile_harmonized",
    }
    design = {"SEQN", "WTMECPRP", "WTINTPRP", "SDMVSTRA", "SDMVPSU"}

    descriptions = {
        "SEQN": ("NHANES participant identifier", ""),
        "WTMECPRP": ("Pre-pandemic MEC examination weight; primary analytic weight", ""),
        "WTINTPRP": ("Pre-pandemic interview weight", ""),
        "SDMVSTRA": ("Masked variance stratum", ""),
        "SDMVPSU": ("Masked variance PSU", ""),
        "age": ("Age at survey", "years"),
        "sex": ("Sex (0=female, 1=male)", "binary"),
        "is_asian": ("1 if RIDRETH3 == 6 (Non-Hispanic Asian), else 0", "binary"),
        "ridreth3": ("NHANES RIDRETH3 race/ethnicity code (1-7)", "categorical"),
        "bmi": ("Body mass index", "kg/m^2"),
        "waist": ("Waist circumference", "cm"),
        "sbp_mean": ("Mean systolic BP using drop-first-of-3 rule on BPXOSY1-3", "mmHg"),
        "dbp_mean": ("Mean diastolic BP using drop-first-of-3 rule on BPXODI1-3", "mmHg"),
        "bp_rule_used": ("Per-row BP averaging rule applied", "categorical"),
        "total_cholesterol": ("Total cholesterol (LBXTC)", "mg/dL"),
        "hdl": ("HDL cholesterol (LBDHDD)", "mg/dL"),
        "triglycerides": ("Fasting triglycerides (LBXTR; fasting subsample only)", "mg/dL"),
        "ldl_martin_hopkins": ("LDL via Martin-Hopkins 180-cell adjustable factor", "mg/dL"),
        "fasting_glucose": ("Fasting plasma glucose (LBXGLU; fasting subsample only)", "mg/dL"),
        "hba1c": ("Glycohemoglobin (LBXGH)", "%"),
        "serum_creatinine": ("Serum creatinine (LBXSCR)", "mg/dL"),
        "egfr_ckd_epi_2021": ("eGFR via CKD-EPI 2021 race-free creatinine equation", "mL/min/1.73 m^2"),
        "urine_albumin": ("Urine albumin (URXUMA)", "mg/L"),
        "urine_creatinine": ("Urine creatinine (URXUCR)", "mg/dL"),
        "uacr": ("Urine albumin/creatinine ratio", "mg/g"),
        "kdigo_category": ("KDIGO 2024 heat-map risk category", "low/moderate/high/very high"),
        "smoking_current": ("1 if current smoker (every/some days), else 0", "binary"),
        "smoking_status": ("Three-level smoking status", "never/former/current"),
        "has_diabetes": ("Composite diabetes flag (self-report, HbA1c, FG, or meds)", "binary"),
        "has_hypertension": ("Composite hypertension flag (self-report, BP, or meds)", "binary"),
        "on_antihypertensive": ("Antihypertensive medication use with NHANES skip-pattern recode", "binary"),
        "on_lipid_lowering": ("Lipid-lowering medication use with skip-pattern recode using BPQ080/090D/100D", "binary"),
        "on_glucose_lowering": ("Insulin or oral hypoglycemic use with skip-pattern recode", "binary"),
        "self_reported_mi": ("Self-reported heart attack (MCQ160E)", "binary"),
        "self_reported_angina": ("Self-reported angina (MCQ160D)", "binary"),
        "self_reported_stroke": ("Self-reported stroke (MCQ160F)", "binary"),
        "self_reported_chd": ("Self-reported coronary heart disease (MCQ160C)", "binary"),
        "self_reported_hf": ("Self-reported heart failure (MCQ160B)", "binary"),
        "prevent_10yr_total_cvd": ("AHA PREVENT 10-year total CVD risk, base model", "%"),
        "ckm_stage": ("Primary CKM stage (PREVENT >=20% Stage 3 threshold)", "0-4"),
        "ckm_stage_sensitivity_prevent10": ("Sensitivity CKM stage (PREVENT >=10% Stage 3 threshold)", "0-4"),
        "bun": ("Blood urea nitrogen (LBXSBU)", "mg/dL"),
        "bun_creatinine_ratio": ("BUN / serum creatinine", "unitless"),
        "tg_hdl_ratio": ("Triglycerides / HDL", "unitless"),
        "tc_hdl_ratio": ("Total cholesterol / HDL", "unitless"),
        "ldl_hdl_ratio": ("LDL (Martin-Hopkins) / HDL", "unitless"),
        "non_hdl": ("Non-HDL cholesterol = TC - HDL", "mg/dL"),
        "alt": ("Alanine aminotransferase (LBXSATSI)", "U/L"),
        "ast": ("Aspartate aminotransferase (LBXSASSI)", "U/L"),
        "alp": ("Alkaline phosphatase (LBXSAPSI)", "U/L"),
        "ggt": ("Gamma-glutamyl transferase (LBXSGTSI)", "U/L"),
        "total_bilirubin": ("Total bilirubin (LBXSTB)", "mg/dL"),
        "serum_albumin": ("Serum albumin (LBXSAL)", "g/dL"),
        "total_protein": ("Total protein (LBXSTP)", "g/dL"),
        "sodium": ("Serum sodium (LBXSNASI)", "mmol/L"),
        "potassium": ("Serum potassium (LBXSKSI)", "mmol/L"),
        "calcium": ("Serum calcium (LBXSCA)", "mg/dL"),
        "phosphate": ("Serum phosphate (LBXSPH)", "mg/dL"),
        "hemoglobin": ("Hemoglobin (LBXHGB)", "g/dL"),
        "hematocrit": ("Hematocrit (LBXHCT)", "%"),
        "rbc": ("Red blood cell count (LBXRBCSI)", "million cells/uL"),
        "wbc": ("White blood cell count (LBXWBCSI)", "thousand cells/uL"),
        "platelets": ("Platelet count (LBXPLTSI)", "thousand cells/uL"),
        "neutrophils_pct": ("Neutrophil percent (LBXNEPCT)", "%"),
        "lymphocytes_pct": ("Lymphocyte percent (LBXLYPCT)", "%"),
        "alcohol_category": ("Three-level alcohol category from ALQ121/130", "none/moderate/heavy"),
        "pa_met_min_week": ("Total MET-minutes/week from PAQ", "MET-min/week"),
        "pa_category": ("AHA physical activity category", "inactive/meets/exceeds"),
        "education_2level": ("Harmonized 2-level education", "<=HS / college_plus"),
        "indfmpir": ("Family income to poverty ratio (INDFMPIR)", "ratio"),
        "income_quintile_harmonized": ("Population-weighted income quintile within NHANES", "1-5"),
    }

    def set_for(col: str) -> str:
        if col in design:
            return "Survey design"
        if col in set_a:
            return "Set A"
        if col in set_b_minus_dropped:
            return "Set B"
        return ""

    var_rows = []
    for col in column_list:
        desc, unit = descriptions.get(col, ("", ""))
        var_rows.append(f"| `{col}` | {set_for(col)} | {desc} | {unit} |")
    var_table = "\n".join(var_rows)

    text = f"""# NHANES Processed Dataset (CKM Cross-National Study)

## Project

**The Cardiorenal-Metabolic Risk Phenotype Across Populations: A Cross-National
Machine Learning Analysis of Cardiovascular Disease and Chronic Kidney Disease
Staging in US (NHANES) and Korean (KNHANES) Adults.**

This bundle contains the harmonized US (NHANES) half of the cross-national CKM
study dataset. The Korean (KNHANES) half is being prepared in a separate
pipeline branch and is not included in this share.

## Source data

- **Cycle:** NHANES 2017-March 2020 pre-pandemic continuous release (the `P_`
  prefixed SAS XPT files at
  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/).
- **Acquisition:** programmatic HTTPS download with per-file SHA-256
  verification (`scripts/01_nhanes_acquisition/download_nhanes.py`).
- **Survey weights kept on every row:** `WTMECPRP` (primary; MEC examined
  participants under the pre-pandemic adjustment) and `WTINTPRP`
  (interview-only). Variance design columns `SDMVSTRA` and `SDMVPSU` are also
  emitted.

## Eligibility (applied in order; CONSORT counts in `nhanes_flow.csv`)

1. All NHANES P_ participants
2. Age >= 20 years (RIDAGEYR)
3. Not pregnant (RIDEXPRG != 1)
4. Not on dialysis in past 12 months (KIQ025 != 1)
5. All five staging domains have at least one non-missing component:
   BMI/waist, BP, glucose/HbA1c, lipids, creatinine.

Resulting analytic sample: **{n_rows:,} participants x {n_cols} columns**.

## Variables

Variables are tagged as Set A (stage-defining), Set B (non-stage-defining /
modeling), or Survey design. Set A and Set B are kept logically separated per
the pre-registered protocol.

| Variable | Set | Description | Unit |
| --- | --- | --- | --- |
{var_table}

## Derived variable formulas

- **`ldl_martin_hopkins`** -- Martin et al. JAMA 2013 180-cell adjustable-factor
  table. LDL = TC - HDL - TG / factor.
- **`egfr_ckd_epi_2021`** -- Inker et al. NEJM 2021 race-free creatinine
  equation (kappa = 0.7/0.9, alpha = -0.241/-0.302, 0.9938^age, female 1.012).
- **`prevent_10yr_total_cvd`** -- AHA PREVENT 2024 base 10-year total CVD model
  (Khan et al. Circulation 2024). NaN for participants outside model-validated
  input ranges (see limitations below).
- **`kdigo_category`** -- KDIGO 2024 heat map combining eGFR category and
  albuminuria category into low / moderate / high / very high.
- **`ckm_stage`** -- Ndumele et al. Circulation 2023; Asian-specific BMI (>=23)
  and waist (>=80 F / >=90 M) thresholds applied to participants with
  `is_asian == 1`. Stage 3 primary threshold is PREVENT >=20%;
  `ckm_stage_sensitivity_prevent10` uses the >=10% sensitivity cut.

## Known limitations

- **Blood pressure substitution.** NHANES 2017-March 2020 uses automated
  oscillometric blood pressure (P_BPXO: BPXOSY1-3 / BPXODI1-3). The original
  protocol referenced auscultatory BPXSY1-4 / BPXDI1-4; those are absent in
  this cycle and the documented oscillometric variables were used with the
  same "drop first of 3" averaging rule. KNHANES VIII also uses automated
  oscillometric BP, so the cross-national comparison is measurement-mode-
  consistent. See `nhanes_codebook_substitutions.csv`.
- **Fasting subsample.** `triglycerides`, `fasting_glucose`,
  `ldl_martin_hopkins`, the TG/LDL ratios, and `prevent_10yr_total_cvd` are
  derived from NHANES's fasting subsample (about 50% of analytic rows).
  PREVENT-based Stage 3 classification and fasting-glucose-based prediabetes
  classification rely on the fasting subsample; equivalent restrictions apply
  to downstream analyses requiring those variables.
- **Education granularity.** NHANES DMDEDUC2 in the 2017-March 2020 cycle does
  not separate postgraduate from college-grad. The harmonized column is
  therefore two-level (`<=HS` vs `college_plus`); the originally planned
  3-level mapping is not achievable from these data.
- **Urban/rural unavailable.** NHANES public-use files do not reliably code
  participant-level urban/rural residence; the column is intentionally not
  emitted here. Cross-national comparisons involving urban/rural will be
  KNHANES-only.
- **PREVENT validated ranges.** `prevent_10yr_total_cvd` is NaN for
  participants outside age 30-79, BMI 18.5-39.9, eGFR 15-140, SBP 90-200, TC
  130-320, or HDL 20-100. The breakdown is reproducible in
  `nhanes_staging_diagnostics/prevent_missingness_breakdown_nhanes.csv`.
- **No imputation, modeling, or inferential statistics in this pipeline
  phase.** Multiple imputation and downstream modeling live in separate
  pipeline branches.

## Files in this bundle

- `nhanes_processed.parquet` -- canonical analytic dataset
- `nhanes_processed.csv` -- same data in portable CSV form
- `nhanes_data_dictionary.csv` -- per-variable metadata (NHANES portion of
  the joint dictionary)
- `nhanes_flow.csv` -- CONSORT-style sample exclusion counts
- `nhanes_missingness.csv` -- per-variable missingness audit
- `nhanes_range_violations.csv` -- logged but not-dropped outliers
- `nhanes_codebook_substitutions.csv` -- variables expected by the original
  protocol that required cycle-specific substitution (BP only)
- `nhanes_staging_diagnostics/` -- four investigator-requested diagnostics:
  Stage 1 composition, prediabetes-rule sensitivity, Stage 4 composition,
  PREVENT-missingness breakdown
- `reproducibility/` -- everything needed to re-derive the dataset from
  publicly available NHANES files

## Citations

- Ndumele CE et al. *Circulation* 2023 (CKM staging framework)
- Khan SS et al. *Circulation* 2024 (AHA PREVENT equations)
- Inker LA et al. *NEJM* 2021 (CKD-EPI 2021 race-free)
- Martin SS et al. *JAMA* 2013 (Martin-Hopkins LDL estimation)
- KDIGO 2024 CKD Evaluation and Management Guideline (heat map)

This dataset was derived entirely from publicly available NHANES files. The
full derivation script is included under `reproducibility/`.
"""
    target.write_text(text, encoding="utf-8")


def write_how_to_reproduce(target: Path) -> None:
    text = """# How to reproduce the NHANES processed dataset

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
"""
    target.write_text(text, encoding="utf-8")


def write_run_pipeline(target: Path) -> None:
    text = '''"""Convenience driver: download NHANES then harmonize.

Run this from the unpacked share bundle root after creating the conda env:

    python run_nhanes_pipeline.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(*args: str) -> None:
    print(f"\\n>>> {' '.join(args)}")
    result = subprocess.run(args, cwd=HERE)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> int:
    _run(sys.executable, str(HERE / "scripts" / "01_nhanes_acquisition" / "download_nhanes.py"))
    _run(sys.executable, str(HERE / "scripts" / "03_harmonization" / "nhanes_harmonize.py"))
    print("\\nDone. Processed outputs are in data/processed/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
    target.write_text(text, encoding="utf-8")


def assemble() -> Path:
    today = date.today().strftime("%Y%m%d")
    _ensure_empty(SHARE_DIR)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    REPRO_DIR.mkdir(parents=True, exist_ok=True)

    # 7a: data + audits
    _copy(ROOT / "data" / "processed" / "nhanes_processed.parquet",
          SHARE_DIR / "nhanes_processed.parquet")
    _copy(ROOT / "data" / "processed" / "nhanes_processed.csv",
          SHARE_DIR / "nhanes_processed.csv")
    _copy(ROOT / "data_dictionary.csv",
          SHARE_DIR / "nhanes_data_dictionary.csv")
    _copy(ROOT / "outputs" / "flow_diagrams" / "nhanes_flow.csv",
          SHARE_DIR / "nhanes_flow.csv")
    _copy(ROOT / "outputs" / "missingness_reports" / "nhanes_missingness.csv",
          SHARE_DIR / "nhanes_missingness.csv")
    _copy(ROOT / "outputs" / "missingness_reports" / "nhanes_range_violations.csv",
          SHARE_DIR / "nhanes_range_violations.csv")
    write_codebook_substitutions(
        ROOT / "outputs" / "codebook_comparison" / "missing_variables.csv",
        SHARE_DIR / "nhanes_codebook_substitutions.csv",
    )
    for f in (ROOT / "outputs" / "staging_diagnostics").glob("*.csv"):
        _copy(f, DIAG_DIR / f.name)

    # 7b: README with full variable list
    final = pd.read_parquet(SHARE_DIR / "nhanes_processed.parquet")
    write_readme(SHARE_DIR / "README.md", len(final), len(final.columns),
                 list(final.columns))

    # 7c: reproducibility
    _copy(ROOT / "environment.yml", REPRO_DIR / "environment.yml")
    _copy(ROOT / "seeds.yaml", REPRO_DIR / "seeds.yaml")
    _copy(ROOT / "pip-freeze.txt", REPRO_DIR / "pip-freeze.txt")
    write_how_to_reproduce(REPRO_DIR / "HOW_TO_REPRODUCE.md")
    write_run_pipeline(REPRO_DIR / "run_nhanes_pipeline.py")

    # scripts (NHANES-only subset; no KNHANES)
    scripts_dst = REPRO_DIR / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    (scripts_dst / "__init__.py").write_text("", encoding="utf-8")
    for sub in ("01_nhanes_acquisition", "03_harmonization"):
        src_dir = ROOT / "scripts" / sub
        dst_dir = scripts_dst / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.glob("*.py"):
            _copy(f, dst_dir / f.name)

    # tests
    tests_dst = REPRO_DIR / "tests"
    tests_dst.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "tests").glob("*.py"):
        _copy(f, tests_dst / f.name)

    # 7d: zip the share dir
    zip_path = SHARE_DIR.parent / f"nhanes_share_{today}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as zf:
        for path in sorted(SHARE_DIR.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(SHARE_DIR.parent))

    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (SHARE_DIR.parent / f"{zip_path.name}.sha256").write_text(
        f"{sha}  {zip_path.name}\n", encoding="utf-8"
    )
    print(f"\nBundle: {zip_path}")
    print(f"Size:   {zip_path.stat().st_size:,} bytes")
    print(f"SHA-256: {sha}")
    return zip_path


if __name__ == "__main__":
    assemble()
