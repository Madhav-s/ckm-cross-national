"""D3 - updated stage prevalence comparison.

Survey-weighted CKM stage prevalence with 95% CIs for NHANES (`WTMECPRP`)
and KNHANES (`wt_itvex_3yr`), placed alongside published benchmarks
(Aggarwal et al. 2024 for NHANES; Park et al. 2025 for KNHANES) and the
KNHANES sensitivity analysis using PREVENT >= 10%.

95% CIs are computed with a Wald interval on the logit-transformed weighted
proportion using the Kish effective sample size (n_eff = (sum w)^2 /
sum(w^2)). A stratified bootstrap was not used because the project does
not have samplics installed; the effective-N Wald is standard practice for
weighted proportions when full design-based linearization is unavailable.

Output:
    outputs/joint_qa/stage_prevalence_comparison.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "joint_qa"

# Benchmarks (% per stage). NaN where the source did not report.
AGGARWAL_2024 = {0: 10.6, 1: 25.9, 2: 49.0, 3: 5.4, 4: 9.2}
PARK_2025 = {0: np.nan, 1: np.nan, 2: 43.4, 3: 13.6, 4: 2.8}


def weighted_prop_ci(
    indicator: pd.Series, weights: pd.Series
) -> tuple[float, float, float, float]:
    """Return (p_hat_pct, lo_pct, hi_pct, n_eff)."""
    mask = weights.notna() & (weights > 0)
    w = weights[mask].astype(float).to_numpy()
    y = indicator[mask].fillna(False).astype(int).to_numpy()
    if w.sum() == 0:
        return np.nan, np.nan, np.nan, 0.0
    p = float((w * y).sum() / w.sum())
    n_eff = float((w.sum() ** 2) / (w ** 2).sum())
    if n_eff <= 0 or p <= 0 or p >= 1:
        # fallback to Wald clipped to [0,1]
        se = float(np.sqrt(p * (1 - p) / max(n_eff, 1.0)))
        lo = max(0.0, p - 1.96 * se)
        hi = min(1.0, p + 1.96 * se)
        return 100 * p, 100 * lo, 100 * hi, n_eff
    logit = np.log(p / (1 - p))
    se_logit = float(np.sqrt(1.0 / (n_eff * p * (1 - p))))
    lo_logit = logit - 1.96 * se_logit
    hi_logit = logit + 1.96 * se_logit
    lo = float(1.0 / (1.0 + np.exp(-lo_logit)))
    hi = float(1.0 / (1.0 + np.exp(-hi_logit)))
    return 100 * p, 100 * lo, 100 * hi, n_eff


def _stage_prevalences(df: pd.DataFrame, stage_col: str, weight_col: str) -> dict[int, tuple[float, float, float]]:
    out: dict[int, tuple[float, float, float]] = {}
    for stage in [0, 1, 2, 3, 4]:
        indicator = df[stage_col] == stage
        p, lo, hi, _ = weighted_prop_ci(indicator, df[weight_col])
        out[stage] = (p, lo, hi)
    return out


def _format_ci(p: float, lo: float, hi: float) -> str:
    if np.isnan(p):
        return ""
    return f"{p:.2f} ({lo:.2f}, {hi:.2f})"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")

    nh = _stage_prevalences(nhanes, "ckm_stage", "WTMECPRP")
    kn_primary = _stage_prevalences(knhanes, "ckm_stage", "wt_itvex_3yr")
    kn_sens = _stage_prevalences(
        knhanes, "ckm_stage_sensitivity_prevent10", "wt_itvex_3yr"
    )

    rows = []
    for stage in [0, 1, 2, 3, 4]:
        nh_p, nh_lo, nh_hi = nh[stage]
        kp_p, kp_lo, kp_hi = kn_primary[stage]
        ks_p, ks_lo, ks_hi = kn_sens[stage]
        rows.append(
            {
                "ckm_stage": stage,
                "nhanes_ours_pct": nh_p,
                "nhanes_ours_ci_lower": nh_lo,
                "nhanes_ours_ci_upper": nh_hi,
                "nhanes_ours_pct_ci": _format_ci(nh_p, nh_lo, nh_hi),
                "nhanes_aggarwal_pct": AGGARWAL_2024[stage],
                "knhanes_ours_primary_pct": kp_p,
                "knhanes_ours_primary_ci_lower": kp_lo,
                "knhanes_ours_primary_ci_upper": kp_hi,
                "knhanes_ours_primary_pct_ci": _format_ci(kp_p, kp_lo, kp_hi),
                "knhanes_ours_sensitivity_prevent10_pct": ks_p,
                "knhanes_ours_sensitivity_prevent10_ci_lower": ks_lo,
                "knhanes_ours_sensitivity_prevent10_ci_upper": ks_hi,
                "knhanes_ours_sensitivity_prevent10_pct_ci": _format_ci(ks_p, ks_lo, ks_hi),
                "knhanes_park_2025_pct": PARK_2025[stage],
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stage_prevalence_comparison.csv", index=False)
    print("D3 stage prevalence (weighted, % with 95% CI):")
    cols_show = [
        "ckm_stage",
        "nhanes_ours_pct_ci",
        "nhanes_aggarwal_pct",
        "knhanes_ours_primary_pct_ci",
        "knhanes_ours_sensitivity_prevent10_pct_ci",
        "knhanes_park_2025_pct",
    ]
    print(out[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
