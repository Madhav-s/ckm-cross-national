"""Forward v2 feature columns applied after base harmonization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from derived_variables import bp_variability, homa_ir, waist_height_ratio
from med_classes import knhanes_med_flags, rx_drug_flags


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def apply_nhanes_v2(out: pd.DataFrame, rx_df: pd.DataFrame | None = None) -> pd.DataFrame:
    out = out.copy()
    if "BMXHT" in out.columns:
        out["height_cm"] = _num(out["BMXHT"])
    else:
        out["height_cm"] = np.nan

    insulin = _num(out["LBXIN"]) if "LBXIN" in out.columns else pd.Series(np.nan, index=out.index)
    out["fasting_insulin"] = insulin
    out["homa_ir"] = [
        homa_ir(i, g) for i, g in zip(insulin, out["fasting_glucose"])
    ]
    out["hscrp_mg_l"] = _num(out["LBXHSCRP"]) if "LBXHSCRP" in out.columns else np.nan

    sbp_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in out.columns]
    dbp_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in out.columns]
    if sbp_cols:
        out["bp_sbp_sd"] = [
            bp_variability([r[c] for c in sbp_cols])[0] for _, r in out.iterrows()
        ]
    else:
        out["bp_sbp_sd"] = np.nan
    if dbp_cols:
        out["bp_dbp_sd"] = [
            bp_variability([r[c] for c in dbp_cols])[0] for _, r in out.iterrows()
        ]
    else:
        out["bp_dbp_sd"] = np.nan

    out["waist_height_ratio"] = [
        waist_height_ratio(w, h)
        for w, h in zip(out["waist"], out["height_cm"])
    ]

    if rx_df is not None and not rx_df.empty:
        flags = rx_drug_flags(rx_df)
        if not flags.empty:
            out["SEQN"] = out["SEQN"].astype("Int64")
            flags["SEQN"] = flags["SEQN"].astype("Int64")
            out = out.merge(flags, on="SEQN", how="left", suffixes=("", "_rx"))
    for col in ("on_ras_blocker", "on_statin", "on_sglt2i", "on_glp1ra"):
        if col not in out.columns:
            if col == "on_ras_blocker" and "on_antihypertensive" in out.columns:
                out[col] = _num(out["on_antihypertensive"])
            elif col == "on_statin" and "on_lipid_lowering" in out.columns:
                out[col] = _num(out["on_lipid_lowering"])
            else:
                out[col] = np.nan

    out["lux_cap"] = _num(out["LUXCAPM"]) if "LUXCAPM" in out.columns else np.nan
    out["lux_kpa"] = _num(out["LUXKAPM"]) if "LUXKAPM" in out.columns else np.nan
    out["pipeline_version"] = "v2"
    return out


def apply_knhanes_v2(out: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    out["height_cm"] = _num(out["HE_ht"]) if "HE_ht" in out.columns else np.nan
    insulin = _num(out["HE_insulin"]) if "HE_insulin" in out.columns else pd.Series(np.nan, index=out.index)
    out["fasting_insulin"] = insulin
    out["homa_ir"] = [
        homa_ir(i, g) for i, g in zip(insulin, out["fasting_glucose"])
    ]
    out["hscrp_mg_l"] = _num(out["HE_hsCRP"]) if "HE_hsCRP" in out.columns else np.nan

    sbp_cols = [c for c in ("HE_sbp1", "HE_sbp2", "HE_sbp3") if c in out.columns]
    dbp_cols = [c for c in ("HE_dbp1", "HE_dbp2", "HE_dbp3") if c in out.columns]
    out["bp_sbp_sd"] = (
        out[sbp_cols].apply(lambda r: bp_variability(r.tolist())[0], axis=1)
        if sbp_cols
        else np.nan
    )
    out["bp_dbp_sd"] = (
        out[dbp_cols].apply(lambda r: bp_variability(r.tolist())[0], axis=1)
        if dbp_cols
        else np.nan
    )

    out["waist_height_ratio"] = [
        waist_height_ratio(w, h) for w, h in zip(out["waist"], out["height_cm"])
    ]
    meds = knhanes_med_flags(out)
    for col in meds.columns:
        out[col] = meds[col].values
    out["lux_cap"] = np.nan
    out["lux_kpa"] = np.nan
    out["pipeline_version"] = "v2"
    return out
