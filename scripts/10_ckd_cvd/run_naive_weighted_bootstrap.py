"""Primary naive_weighted bootstrap CIs (unweighted preds + sw at metric time).

Run:
    python scripts/10_ckd_cvd/run_naive_weighted_bootstrap.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd

from common import load_seeds
from design_bootstrap import CONFIG_BY_PREFIX
from manuscript_common import (
    MODEL,
    OUT,
    OUTCOMES,
    PROB_METRICS,
    THRESHOLDS,
    load_f1_optimal_threshold,
    load_test_predictions,
)
from metrics_utils import (
    METRIC_NAMES,
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
)
from phase4_runner import N_BOOT, _weights, load_primary_split_indices


def compute_naive_weighted_cis(seeds: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for prefix, cfg in CONFIG_BY_PREFIX.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        if sw is None:
            sw = np.ones(len(test_idx), dtype=float)

        for outcome in OUTCOMES:
            y_te, p_te = load_test_predictions(cfg, outcome, seeds)
            t_f1 = load_f1_optimal_threshold(prefix, outcome)

            prob_cis = bootstrap_probabilistic_cis(
                y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
            )
            for metric in PROB_METRICS:
                point, lo, hi = prob_cis[metric]
                rows.append({
                    "cohort": prefix,
                    "outcome": outcome,
                    "model": MODEL,
                    "threshold_type": "probabilistic",
                    "threshold_value": np.nan,
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "bootstrap_method": "naive_row_stratified",
                    "n_boot": N_BOOT,
                    "weight_spec": "naive_weighted",
                })

            for ttype, tval in THRESHOLDS + [("f1_optimal", t_f1)]:
                cis = bootstrap_confusion_cis(
                    y_te, p_te, tval, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
                )
                for metric in METRIC_NAMES:
                    point, lo, hi = cis[metric]
                    rows.append({
                        "cohort": prefix,
                        "outcome": outcome,
                        "model": MODEL,
                        "threshold_type": ttype,
                        "threshold_value": tval,
                        "metric": metric,
                        "point_estimate": point,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "bootstrap_method": "naive_row_stratified",
                        "n_boot": N_BOOT,
                        "weight_spec": "naive_weighted",
                    })
            print(f"Naive weighted CI {prefix} {outcome}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "naive_weighted_bootstrap_cis.csv", index=False)
    return out


def write_primary_cis(naive_df: pd.DataFrame) -> pd.DataFrame:
    primary = naive_df.copy()
    primary["ci_method"] = "naive_weighted"
    primary.to_csv(OUT / "manuscript_primary_cis.csv", index=False)
    return primary


def write_ci_spec_comparison(primary: pd.DataFrame) -> pd.DataFrame:
    design_path = OUT / "design_aware_bootstrap_cis.csv"
    if not design_path.exists():
        raise FileNotFoundError(design_path)
    design = pd.read_csv(design_path)
    design = design.rename(columns={
        "ci_lower_design": "ci_lower_design",
        "ci_upper_design": "ci_upper_design",
    })
    keys = ["cohort", "outcome", "threshold_type", "metric"]
    merged = primary.merge(
        design[keys + ["point_estimate", "ci_lower_design", "ci_upper_design", "bootstrap_method"]],
        on=keys,
        how="left",
        suffixes=("_primary", "_design"),
    )
    merged["width_primary"] = merged["ci_upper"] - merged["ci_lower"]
    merged["width_design"] = merged["ci_upper_design"] - merged["ci_lower_design"]
    merged["width_delta_design_minus_primary"] = merged["width_design"] - merged["width_primary"]
    merged.to_csv(OUT / "ci_spec_comparison.csv", index=False)
    return merged


def update_ci_methodology_doc(comparison: pd.DataFrame) -> None:
    comp_path = OUT / "DESIGN_BOOTSTRAP_COMPARISON.md"
    existing = comp_path.read_text(encoding="utf-8") if comp_path.exists() else ""
    width_delta = comparison["width_delta_design_minus_primary"].dropna()
    med_delta = float(width_delta.median()) if len(width_delta) else float("nan")
    max_delta = float(width_delta.max()) if len(width_delta) else float("nan")

    header = f"""# CI Methodology (Final)

## Three CI specifications

| Spec | Predictions | Survey weights at metric | Bootstrap | Manuscript use |
|------|-------------|--------------------------|-----------|----------------|
| **naive_weighted (PRIMARY)** | `predicted_probability` (unweighted model) | Yes | Naive row (B=2000) | Main Tables 2–5 |
| naive_unweighted | `predicted_probability` | No | Naive row | Supplementary Table S1 |
| design_aware | `predicted_probability` | Yes | PSU-within-stratum | Supplementary Table S3 (sensitivity) |

**Archived (not in manuscript tables):** `weight_spec=weighted` rows in `threshold_metrics_*.csv` used `predicted_probability_weighted` from a **separately survey-weight-trained model**. Report AUROC only as a one-line sensitivity if needed.

### Primary CI source
- `outputs/ckd_cvd/manuscript_primary_cis.csv` (`ci_method = naive_weighted`)

### Design-aware sensitivity footnote
Design-aware CIs use PSU-within-stratum resampling on a test set created by individual-level splitting, which partially fractures the original survey cluster structure. These CIs are presented for comparison and should be interpreted as approximate.

### Primary vs design-aware width comparison
- Median CI width difference (design − primary): **{med_delta:.4f}**
- Max CI width difference: **{max_delta:.4f}**
- Full join: `outputs/ckd_cvd/ci_spec_comparison.csv`

---

"""
    if existing.startswith("# CI Methodology (Final)"):
        # replace prior methodology block up to first legacy section
        idx = existing.find("\n---\n\n# Design-Aware")
        if idx == -1:
            idx = existing.find("\n# Design-Aware")
        body = existing[idx:] if idx >= 0 else existing
        comp_path.write_text(header + body.lstrip("\n"), encoding="utf-8")
    else:
        comp_path.write_text(header + existing, encoding="utf-8")


def main() -> None:
    seeds = load_seeds()["phase4"]
    naive_df = compute_naive_weighted_cis(seeds)
    primary = write_primary_cis(naive_df)
    comparison = write_ci_spec_comparison(primary)
    update_ci_methodology_doc(comparison)
    print("Naive weighted bootstrap + primary CIs complete.", flush=True)


if __name__ == "__main__":
    main()
