"""Apply v2 feature proxies to existing processed parquets when raw NHANES not re-downloaded."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from harmonize_v2_extras import apply_knhanes_v2, apply_nhanes_v2  # noqa: E402
from paths import DATA_KNHANES, DATA_NHANES


def enrich_nhanes(df: pd.DataFrame) -> pd.DataFrame:
    """Partial v2 enrichment from columns already in processed NHANES."""
    out = df.copy()
    if "on_antihypertensive" in out.columns:
        out["on_ras_blocker"] = pd.to_numeric(out["on_antihypertensive"], errors="coerce")
    if "on_lipid_lowering" in out.columns:
        out["on_statin"] = pd.to_numeric(out["on_lipid_lowering"], errors="coerce")
    for col in ("homa_ir", "hscrp_mg_l", "bp_sbp_sd", "bp_dbp_sd", "height_cm", "fasting_insulin"):
        if col not in out.columns:
            out[col] = np.nan
    if "waist" in out.columns and "height_cm" in out.columns:
        out["waist_height_ratio"] = out["waist"] / out["height_cm"].replace(0, np.nan)
    else:
        out["waist_height_ratio"] = np.nan
    out["pipeline_version"] = "v2_partial"
    return out


def main() -> int:
    if DATA_NHANES.exists():
        nhanes = pd.read_parquet(DATA_NHANES)
        if nhanes.get("pipeline_version", pd.Series([""])).iloc[0] != "v2":
            nhanes = enrich_nhanes(nhanes)
            nhanes.to_parquet(DATA_NHANES, index=False)
            nhanes.to_csv(DATA_NHANES.with_suffix(".csv"), index=False)
            print(f"NHANES enriched (partial v2): {nhanes.shape}")

    if DATA_KNHANES.exists():
        kn = pd.read_parquet(DATA_KNHANES)
        if "pipeline_version" not in kn.columns or kn["pipeline_version"].iloc[0] != "v2":
            print("KNHANES: run knhanes_harmonize.py for full v2 features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
