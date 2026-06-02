"""Fix v4.0 — UACR data audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from albuminuria_v4 import adults_mask, load_source_processed  # noqa: E402
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v4 import write_baseline_guard  # noqa: E402
from paths_v4 import OUT_DATA_AUDIT, UACR_COL  # noqa: E402

OUT_CSV = OUT_DATA_AUDIT / "uacr_availability.csv"


def _audit_cohort(df: pd.DataFrame, cohort: str) -> tuple[list[dict], list[str]]:
    flags = []
    expected = ["urine_albumin", "urine_creatinine", UACR_COL]
    for col in expected:
        if col not in df.columns:
            flags.append(f"MISSING column {col} in {cohort}")
    raw_candidates = ["HE_Ualb", "HE_Ucrea", "URXUMA", "URXUCR", "URDACT"]
    present_raw = [c for c in raw_candidates if c in df.columns]
    if cohort == "KNHANES" and not present_raw:
        flags.append("KNHANES raw HE_Ualb/HE_Ucrea not in processed export (harmonized names used)")

    rows = []
    ad = df.loc[adults_mask(df)]

    if cohort == "NHANES":
        u = pd.to_numeric(ad[UACR_COL], errors="coerce")
        ua = pd.to_numeric(ad["urine_albumin"], errors="coerce")
        uc = pd.to_numeric(ad["urine_creatinine"], errors="coerce")
        recomputed = np.where(uc > 0, ua / uc * 100.0, np.nan)
        both = u.notna() & pd.notna(recomputed)
        if both.sum() > 0:
            diff = (u[both] - recomputed[both]).abs()
            if diff.max() > 0.01:
                flags.append(f"NHANES uacr vs recomputed max diff {diff.max():.4f}")
        if "URDACT" not in df.columns:
            flags.append("URDACT not in export; using harmonized uacr (URXUMA/URXUCR*100)")

        nm = u.notna()
        prev = float((u[nm] >= 30).mean()) if nm.sum() else np.nan
        rows.append(
            {
                "cohort": "NHANES",
                "survey_year": "NHANES_2017_2020",
                "n_total": int(len(ad)),
                "n_nonmissing_uacr": int(nm.sum()),
                "prevalence_uacr30": prev,
            }
        )
    else:
        if "survey_year" not in ad.columns:
            flags.append("KNHANES survey_year column missing")
        for yr, g in ad.groupby("survey_year", dropna=False):
            u = pd.to_numeric(g[UACR_COL], errors="coerce")
            nm = u.notna()
            prev = float((u[nm] >= 30).mean()) if nm.sum() else np.nan
            rows.append(
                {
                    "cohort": "KNHANES",
                    "survey_year": int(yr) if pd.notna(yr) else yr,
                    "n_total": int(len(g)),
                    "n_nonmissing_uacr": int(nm.sum()),
                    "prevalence_uacr30": prev,
                }
            )
        cols_print = [c for c in df.columns if "u" in c.lower() and ("alb" in c.lower() or "crea" in c.lower() or c == UACR_COL)]
        print(f"KNHANES urine-related columns: {cols_print}")
    return rows, flags


def main() -> int:
    print("Fix v4.0 — DATA AUDIT")
    baseline = write_baseline_guard()
    print(f"Wrote guard baseline: {baseline}")

    nhanes = load_source_processed("NHANES")
    knhanes = load_source_processed("KNHANES")
    print(f"NHANES shape: {nhanes.shape}; KNHANES shape: {knhanes.shape}")

    all_rows = []
    all_flags = []
    for cohort, df in (("NHANES", nhanes), ("KNHANES", knhanes)):
        rows, flags = _audit_cohort(df, cohort)
        all_rows.extend(rows)
        all_flags.extend(flags)

    audit_df = pd.DataFrame(all_rows)
    OUT_DATA_AUDIT.mkdir(parents=True, exist_ok=True)
    hb = hash_file_before_write(OUT_CSV)
    audit_df.to_csv(OUT_CSV, index=False)
    ha = hash_file_before_write(OUT_CSV)

    kn_total_nm = int(audit_df.loc[audit_df["cohort"] == "KNHANES", "n_nonmissing_uacr"].sum())
    kn_ad = knhanes.loc[adults_mask(knhanes)]
    u = pd.to_numeric(kn_ad[UACR_COL], errors="coerce")
    cal_n = int((u.notna().sum()) * 0.20)

    gate_pass = kn_total_nm >= 3000 and cal_n >= 600
    gate_detail = (
        f"KNHANES non-missing UACR N={kn_total_nm} (need >=3000); "
        f"20% cal slice N~{cal_n} (need >=600)"
    )

    print("\nUACR availability:")
    print(audit_df.to_string(index=False))

    print_checkpoint(
        "v4.0",
        [OUT_CSV],
        {str(OUT_CSV): hb},
        {str(OUT_CSV): ha},
        audit_df,
        gate_pass,
        gate_detail,
        all_flags,
    )
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
