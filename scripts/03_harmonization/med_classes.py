"""Medication class flags from NHANES prescription drug names (RXDDRUG)."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

# Therapeutic class keywords (case-insensitive); conservative matching.
RAS_PATTERNS = re.compile(
    r"\b(lisinopril|enalapril|ramipril|benazepril|quinapril|perindopril|"
    r"captopril|fosinopril|moexipril|trandolapril|losartan|valsartan|"
    r"candesartan|irbesartan|olmesartan|telmisartan|azilsartan|eprosartan|"
    r"ARB|ACE[- ]?INHIB|ANGIOTENSIN)\b",
    re.I,
)
STATIN_PATTERNS = re.compile(
    r"\b(atorvastatin|simvastatin|rosuvastatin|pravastatin|lovastatin|"
    r"fluvastatin|pitavastatin|statin)\b",
    re.I,
)
SGLT2_PATTERNS = re.compile(
    r"\b(empagliflozin|dapagliflozin|canagliflozin|ertugliflozin|"
    r"sglt2|jardiance|farxiga|invokana)\b",
    re.I,
)
GLP1_PATTERNS = re.compile(
    r"\b(semaglutide|liraglutide|dulaglutide|exenatide|tirzepatide|"
    r"ozempic|wegovy|trulicity|victoza|glp[- ]?1)\b",
    re.I,
)


def _any_match(names: Iterable[str], pattern: re.Pattern[str]) -> bool:
    for n in names:
        if isinstance(n, str) and pattern.search(n):
            return True
    return False


def rx_drug_flags(rx_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-SEQN medication class flags from RXQ_RX rows."""
    if rx_df.empty or "SEQN" not in rx_df.columns:
        return pd.DataFrame(columns=["SEQN", "on_ras_blocker", "on_statin", "on_sglt2i", "on_glp1ra"])

    drug_col = "RXDDRUG" if "RXDDRUG" in rx_df.columns else None
    if drug_col is None:
        return pd.DataFrame(columns=["SEQN", "on_ras_blocker", "on_statin", "on_sglt2i", "on_glp1ra"])

    use = rx_df[rx_df.get("RXDUSE", 1) == 1] if "RXDUSE" in rx_df.columns else rx_df
    grouped = use.groupby("SEQN")[drug_col].apply(list).reset_index()

    rows = []
    for _, r in grouped.iterrows():
        names = r[drug_col]
        rows.append(
            {
                "SEQN": r["SEQN"],
                "on_ras_blocker": int(_any_match(names, RAS_PATTERNS)),
                "on_statin": int(_any_match(names, STATIN_PATTERNS)),
                "on_sglt2i": int(_any_match(names, SGLT2_PATTERNS)),
                "on_glp1ra": int(_any_match(names, GLP1_PATTERNS)),
            }
        )
    return pd.DataFrame(rows)


def knhanes_med_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Map existing KNHANES treatment fields to v2 med class proxies."""
    out = pd.DataFrame(index=df.index)
    out["on_ras_blocker"] = pd.to_numeric(df.get("on_antihypertensive"), errors="coerce")
    out["on_statin"] = pd.to_numeric(df.get("on_lipid_lowering"), errors="coerce")
    out["on_sglt2i"] = np.nan
    out["on_glp1ra"] = np.nan
    return out
