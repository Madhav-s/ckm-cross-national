"""Pre-specified RAS-blocker heterogeneous treatment effect scaffold (Stage 3-4, eGFR 30-60).

Requires NDI-linked analytic cohort. Reports E-value sensitivity when data available.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "forward_v2" / "causal"
ANALYTIC = ROOT / "outputs" / "forward_v2" / "ndi" / "ndi_analytic_merged.csv"


def e_value(rr: float) -> float:
    """Approximate E-value for risk ratio > 1."""
    if rr <= 1 or not np.isfinite(rr):
        return np.nan
    return float(rr + np.sqrt(rr * (rr - 1)))


def knhanes_treatment_descriptive() -> None:
    """KNHANES descriptive treatment patterns by CKM stage (no causal claims)."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
    from data_io import load_cohort  # noqa: E402

    df = load_cohort("KNHANES")
    cols = [c for c in ("on_ras_blocker", "on_statin", "ckm_stage") if c in df.columns]
    if "on_ras_blocker" not in cols:
        df["on_ras_blocker"] = df.get("on_antihypertensive")
    tab = df.groupby("ckm_stage")[["on_ras_blocker", "on_statin"]].mean()
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "knhanes_treatment_by_ckm_stage.csv")
    print(tab)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    knhanes_treatment_descriptive()

    if not ANALYTIC.exists():
        (OUT / "cate_ras_placeholder.md").write_text(
            "# RAS CATE analysis pending\n\n"
            "Requires `ndi_analytic_merged.csv` with baseline `on_ras_blocker`, "
            "CKM stage 3-4, eGFR 30-60, and 10-year CVD mortality.\n\n"
            "Pre-specified contrast: RAS blockade vs no RAS in stage 3-4 with eGFR 30-60.\n",
            encoding="utf-8",
        )
        print("NDI analytic merge not found — KNHANES descriptive only")
        return 0

    df = pd.read_csv(ANALYTIC)
    mask = (
        df["ckm_stage"].isin([3, 4])
        & (df["egfr_ckd_epi_2021"] >= 30)
        & (df["egfr_ckd_epi_2021"] < 60)
    )
    sub = df.loc[mask].copy()
    if len(sub) < 50:
        print(f"Insufficient N in RAS stratum: {len(sub)}")
        return 0

    try:
        from lifelines import CoxPHFitter
    except ImportError:
        print("lifelines required for causal Cox")
        return 0

    sub["treated"] = sub["on_ras_blocker"].fillna(0).astype(int)
    cph = CoxPHFitter()
    cph.fit(
        sub[["treated"]],
        duration=sub["followup_years"].clip(upper=10),
        event_observed=sub["cvd_death"],
    )
    cph.summary.to_csv(OUT / "cox_ras_stage34_egfr30_60.csv")
    hr = float(np.exp(cph.params_["treated"]))
    ev = e_value(hr)
    pd.DataFrame([{"HR": hr, "E_value": ev}]).to_csv(OUT / "ras_e_value.csv", index=False)
    print(f"RAS HR≈{hr:.3f}, E-value≈{ev:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
