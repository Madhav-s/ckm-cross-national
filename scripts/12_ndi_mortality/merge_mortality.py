"""Merge NHANES-NDI Linked Mortality File with harmonized exam data (scaffold).

Requires user-downloaded LMF files under data/raw/nhanes_mortality/.
Produces outputs/forward_v2/ndi/ person-level mortality outcomes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LMF_DIR = ROOT / "data" / "raw" / "nhanes_mortality"
OUT = ROOT / "outputs" / "forward_v2" / "ndi"

# ICD-10 CVD mortality: I00-I09, I11, I13, I20-I51, I60-I69
CVD_ICD10_PREFIXES = (
    "I00", "I01", "I02", "I03", "I04", "I05", "I06", "I07", "I08", "I09",
    "I11", "I13",
) + tuple(f"I{i:02d}" for i in range(20, 52)) + tuple(f"I{i:02d}" for i in range(60, 70))


def is_cvd_death(icd10: str) -> bool:
    if not isinstance(icd10, str) or len(icd10) < 3:
        return False
    code = icd10.strip().upper().replace(".", "")[:3]
    return any(code.startswith(p) for p in CVD_ICD10_PREFIXES)


def build_mortality_outcomes(lmf: pd.DataFrame) -> pd.DataFrame:
    """Expect columns SEQN, permth_int (person-months), ucod_leading or similar."""
    out = lmf.copy()
    icd_col = None
    for c in ("ucod_leading", "UCOD_LEADING", "ucod"):
        if c in out.columns:
            icd_col = c
            break
    if icd_col is None:
        raise ValueError("LMF missing underlying cause column (ucod_leading)")
    months_col = "permth_int" if "permth_int" in out.columns else "PERMTH_INT"
    out["cvd_death"] = out[icd_col].map(is_cvd_death).astype(int)
    out["followup_years"] = pd.to_numeric(out[months_col], errors="coerce") / 12.0
    out["event_10yr"] = (
        (out["cvd_death"] == 1) & (out["followup_years"] <= 10)
    ).astype(int)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    readme = OUT / "NDI_README.md"
    if not LMF_DIR.exists() or not any(LMF_DIR.glob("*.DAT")) and not any(LMF_DIR.glob("*.csv")):
        readme.write_text(
            "# NDI linkage not yet on disk\n\n"
            "Download the NHANES-NDI Linked Mortality public-use files from NCHS and place under "
            "`data/raw/nhanes_mortality/`. Then re-run `merge_mortality.py`.\n\n"
            "Note: NHANES 2017-March 2020 is **not** in the public LMF; use 1999-2018 cycles only.\n",
            encoding="utf-8",
        )
        print("NDI files absent — wrote scaffold README")
        return 0

    lmf_paths = list(LMF_DIR.glob("*.csv")) + list(LMF_DIR.glob("*.DAT"))
    # User-specific LMF format; try CSV first
    lmf = pd.read_csv(lmf_paths[0]) if lmf_paths[0].suffix.lower() == ".csv" else pd.read_fwf(lmf_paths[0])
    mort = build_mortality_outcomes(lmf)
    mort.to_csv(OUT / "mortality_outcomes.csv", index=False)
    print(f"Wrote {OUT / 'mortality_outcomes.csv'} n={len(mort)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
