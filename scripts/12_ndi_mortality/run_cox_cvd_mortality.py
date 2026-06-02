"""Cox proportional hazards for 10-year CVD mortality by CKM stage (requires NDI merge)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "forward_v2" / "ndi"
MORT_PATH = OUT / "mortality_outcomes.csv"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if not MORT_PATH.exists():
        print("Run merge_mortality.py after acquiring LMF data.")
        (OUT / "cox_results_placeholder.md").write_text(
            "Cox analysis pending NDI linkage.\n", encoding="utf-8"
        )
        return 0

    try:
        from lifelines import CoxPHFitter
    except ImportError:
        (OUT / "cox_results_placeholder.md").write_text(
            "Install lifelines: pip install lifelines\n", encoding="utf-8"
        )
        print("lifelines not installed — placeholder written")
        return 0

    mort = pd.read_csv(MORT_PATH)
    # Expect merged analytic file with ckm_stage + followup
    analytic = OUT / "ndi_analytic_merged.csv"
    if not analytic.exists():
        pd.DataFrame(
            {
                "note": [
                    "Merge mortality_outcomes.csv with cycle-harmonized NHANES 1999-2018 "
                    "on SEQN before fitting Cox models."
                ]
            }
        ).to_csv(OUT / "cox_data_requirements.csv", index=False)
        print("ndi_analytic_merged.csv missing — merge required")
        return 0

    df = pd.read_csv(analytic)
    duration = df["followup_years"].clip(upper=10)
    event = df["cvd_death"]
    cph = CoxPHFitter()
    cph.fit(df[["ckm_stage"]], duration=duration, event_observed=event)
    cph.summary.to_csv(OUT / "cox_ckm_stage.csv")
    print(cph.summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
