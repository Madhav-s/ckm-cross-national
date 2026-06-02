"""Design-aware bootstrap CIs for primary logreg (CKD/CVD).

Run:
    python scripts/10_ckd_cvd/run_design_aware_bootstrap.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
PRED_DIR = OUT / "predictions"
AUDIT_PATH = OUT / "design_variables_audit.md"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd

from common import load_seeds
from design_bootstrap import CONFIG_BY_PREFIX, get_design_arrays
from feature_sets import feature_list_for_outcome
from metrics_utils import (
    METRIC_NAMES,
    bootstrap_confusion_cis_design,
    bootstrap_probabilistic_cis_design,
)
from model_runner import fit_model_probs, load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import N_BOOT, load_primary_split_indices
from prep_data import get_outcome_y

OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm", "advanced_ckm"]
OUTCOME_LABELS = {
    "ckd_lab": "CKD-lab",
    "cvd": "CVD",
    "stage4_ckm": "Stage4_CKM",
    "advanced_ckm": "Stage34_CKM",
}
THRESHOLDS = [("fixed_0.3", 0.3), ("fixed_0.5", 0.5)]
MODEL = "logistic_regression"
PROB_METRICS = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]


def _load_f1_optimal_threshold(cohort: str, outcome: str) -> float:
    lookup = "stage4_ckm" if outcome == "advanced_ckm" else outcome
    t = pd.read_csv(OUT / "f1_optimal_thresholds.csv")
    row = t[
        (t.cohort == cohort)
        & (t.outcome == lookup)
        & (t.model == MODEL)
        & (t.weight_spec == "unweighted")
    ]
    if row.empty:
        raise KeyError(f"Missing f1_optimal threshold for {cohort} {lookup}")
    return float(row.iloc[0].f1_optimal_threshold)


def _load_test_predictions(cfg, outcome: str, seeds: dict) -> tuple[np.ndarray, np.ndarray]:
    if outcome == "advanced_ckm":
        df = pd.read_parquet(cfg.data_path)
        outcomes_df = construct_outcomes(df, cohort=cfg.name)
        y = get_outcome_y(outcomes_df, outcome)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        features = feature_list_for_outcome("stage4_ckm")
        hp = load_hp_map(cfg.hp_path).get(MODEL, {"C": 1.0})
        _, _, y_te, p_te = fit_model_probs(
            cfg, df, train_idx, test_idx, y, features, MODEL, hp,
            seed=seeds["torch_seed"], use_gpu=False, device_name=None,
            weighted=False,
        )
        return y_te, p_te

    path = PRED_DIR / f"{cfg.output_prefix}_{outcome}_{MODEL}.csv"
    pred = pd.read_csv(path)
    te = pred[pred.split == "test"]
    return te.true_label.to_numpy(dtype=int), te.predicted_probability.to_numpy(dtype=float)


def step3_recompute(seeds: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for prefix, cfg in CONFIG_BY_PREFIX.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        stratum, psu, sw = get_design_arrays(df, test_idx, prefix)

        for outcome in OUTCOMES:
            y_te, p_te = _load_test_predictions(cfg, outcome, seeds)
            t_f1 = _load_f1_optimal_threshold(prefix, outcome)

            prob_cis, prob_method = bootstrap_probabilistic_cis_design(
                y_te, p_te, stratum, psu,
                n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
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
                    "ci_lower_design": lo,
                    "ci_upper_design": hi,
                    "bootstrap_method": prob_method,
                    "n_boot": N_BOOT,
                    "weight_spec": "weighted",
                })

            for ttype, tval in THRESHOLDS + [("f1_optimal", t_f1)]:
                cis, method = bootstrap_confusion_cis_design(
                    y_te, p_te, tval, stratum, psu,
                    n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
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
                        "ci_lower_design": lo,
                        "ci_upper_design": hi,
                        "bootstrap_method": method,
                        "n_boot": N_BOOT,
                        "weight_spec": "weighted",
                    })
            print(f"Design CI {prefix} {outcome}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "design_aware_bootstrap_cis.csv", index=False)
    return out


def _ensure_design_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "ci_lower_design" not in df.columns:
        df["ci_lower_design"] = np.nan
        df["ci_upper_design"] = np.nan
    if "bootstrap_method" not in df.columns:
        df["bootstrap_method"] = pd.Series([pd.NA] * len(df), dtype="object")
    else:
        df["bootstrap_method"] = df["bootstrap_method"].astype("object")
    return df


def _patch_logreg_rows(existing: pd.DataFrame, sub: pd.DataFrame) -> pd.DataFrame:
    for _, r in sub.iterrows():
        mask = (
            (existing.model == MODEL)
            & (existing.weight_spec == "unweighted")
            & (existing.metric == r["metric"])
            & (existing.threshold_type == r["threshold_type"])
        )
        if r["threshold_type"] != "probabilistic":
            mask &= np.isclose(
                existing.threshold_value.astype(float),
                float(r["threshold_value"]),
                rtol=0, atol=1e-9, equal_nan=True,
            )
        existing.loc[mask, "ci_lower_design"] = r["ci_lower_design"]
        existing.loc[mask, "ci_upper_design"] = r["ci_upper_design"]
        existing.loc[mask, "bootstrap_method"] = r["bootstrap_method"]
    return existing


def _update_threshold_metrics(design_df: pd.DataFrame) -> None:
    for outcome in OUTCOMES:
        for prefix in CONFIG_BY_PREFIX:
            path = OUT / f"threshold_metrics_{outcome}_{prefix}.csv"
            if not path.exists():
                continue
            existing = _ensure_design_columns(pd.read_csv(path))
            sub = design_df[
                (design_df.cohort == prefix)
                & (design_df.outcome == outcome)
                & (design_df.model == MODEL)
            ]
            existing = _patch_logreg_rows(existing, sub)
            existing.to_csv(path, index=False)

    for outcome in ["ckd_lab", "cvd", "stage4_ckm"]:
        all_path = OUT / f"threshold_metrics_{outcome}_all.csv"
        if not all_path.exists():
            continue
        existing = _ensure_design_columns(pd.read_csv(all_path))
        sub = design_df[(design_df.outcome == outcome) & (design_df.model == MODEL)]
        for _, r in sub.iterrows():
            mask = (
                (existing.dataset == r["cohort"])
                & (existing.model == MODEL)
                & (existing.weight_spec == "unweighted")
                & (existing.metric == r["metric"])
                & (existing.threshold_type == r["threshold_type"])
            )
            if r["threshold_type"] != "probabilistic":
                mask &= np.isclose(
                    existing.threshold_value.astype(float),
                    float(r["threshold_value"]),
                    rtol=0, atol=1e-9, equal_nan=True,
                )
            existing.loc[mask, "ci_lower_design"] = r["ci_lower_design"]
            existing.loc[mask, "ci_upper_design"] = r["ci_upper_design"]
            existing.loc[mask, "bootstrap_method"] = r["bootstrap_method"]
        existing.to_csv(all_path, index=False)


def _find_naive_row(
    metrics: pd.DataFrame,
    *,
    weight_spec: str,
    metric: str,
    threshold_type: str,
    threshold_value: float,
) -> pd.Series | None:
    if metrics.empty or "model" not in metrics.columns:
        return None
    sub = metrics[
        (metrics.model == MODEL)
        & (metrics.weight_spec == weight_spec)
        & (metrics.metric == metric)
        & (metrics.threshold_type == threshold_type)
    ]
    if threshold_type not in ("probabilistic", "f1_optimal") and len(sub) > 1:
        sub = sub[
            np.isclose(
                sub.threshold_value.astype(float),
                float(threshold_value),
                rtol=0, atol=1e-9, equal_nan=True,
            )
        ]
    if sub.empty:
        return None
    return sub.iloc[0]


def step4_comparison(design_df: pd.DataFrame) -> None:
    comp_rows: list[dict] = []
    for outcome in OUTCOMES:
        for prefix in CONFIG_BY_PREFIX:
            path = OUT / f"threshold_metrics_{outcome}_{prefix}.csv"
            if not path.exists():
                metrics = pd.DataFrame()
            else:
                metrics = pd.read_csv(path)

            sub = design_df[
                (design_df.cohort == prefix) & (design_df.outcome == outcome)
            ]
            for _, d in sub.iterrows():
                row: dict = {
                    "cohort": prefix,
                    "outcome": outcome,
                    "threshold_type": d["threshold_type"],
                    "metric": d["metric"],
                    "point_estimate": d["point_estimate"],
                    "ci_lower_design": d["ci_lower_design"],
                    "ci_upper_design": d["ci_upper_design"],
                    "bootstrap_method": d["bootstrap_method"],
                }

                nr_uw = _find_naive_row(
                    metrics,
                    weight_spec="unweighted",
                    metric=d["metric"],
                    threshold_type=d["threshold_type"],
                    threshold_value=d["threshold_value"],
                )
                nr_w = _find_naive_row(
                    metrics,
                    weight_spec="weighted",
                    metric=d["metric"],
                    threshold_type=d["threshold_type"],
                    threshold_value=d["threshold_value"],
                )

                if nr_uw is not None:
                    lo_n, hi_n = float(nr_uw["ci_lower"]), float(nr_uw["ci_upper"])
                    lo_d, hi_d = float(d["ci_lower_design"]), float(d["ci_upper_design"])
                    row.update({
                        "ci_lower_naive": lo_n,
                        "ci_upper_naive": hi_n,
                        "delta_ci_lower": lo_d - lo_n,
                        "delta_ci_upper": hi_d - hi_n,
                        "width_naive": hi_n - lo_n,
                        "width_design": hi_d - lo_d,
                        "flag_bound_delta_gt_0.02": (
                            abs(lo_d - lo_n) > 0.02 or abs(hi_d - hi_n) > 0.02
                        ),
                    })
                else:
                    row.update({
                        "ci_lower_naive": np.nan,
                        "ci_upper_naive": np.nan,
                    })

                if nr_w is not None:
                    lo_w, hi_w = float(nr_w["ci_lower"]), float(nr_w["ci_upper"])
                    lo_d, hi_d = float(d["ci_lower_design"]), float(d["ci_upper_design"])
                    width_w = hi_w - lo_w
                    width_d = hi_d - lo_d
                    row.update({
                        "ci_lower_delta_likeforlike": lo_d - lo_w,
                        "ci_upper_delta_likeforlike": hi_d - hi_w,
                        "ci_width_delta_likeforlike": width_d - width_w,
                    })
                else:
                    row.update({
                        "ci_lower_delta_likeforlike": np.nan,
                        "ci_upper_delta_likeforlike": np.nan,
                        "ci_width_delta_likeforlike": np.nan,
                    })

                comp_rows.append(row)

    comp = pd.DataFrame(comp_rows)
    comp.to_csv(OUT / "design_bootstrap_comparison.csv", index=False)

    likeforlike = comp.dropna(subset=["ci_lower_delta_likeforlike", "ci_upper_delta_likeforlike"])
    if len(likeforlike):
        abs_delta = likeforlike[
            ["ci_lower_delta_likeforlike", "ci_upper_delta_likeforlike"]
        ].abs().max(axis=1)
        lf_median = float(abs_delta.median())
        lf_max = float(abs_delta.max())
        lf_n = len(likeforlike)
        lf_summary = (
            f"Like-for-like comparison (design-aware weighted vs naive weighted bootstrap, "
            f"same metric/threshold type; n={lf_n}): median absolute bound delta "
            f"{lf_median:.4f}, max {lf_max:.4f}. "
        )
        if lf_max <= 0.02:
            lf_summary += (
                "Bootstrap resampling method had negligible impact on weighted CIs once "
                "survey weights are held constant."
            )
        elif lf_median <= 0.02:
            lf_summary += (
                "Most weighted CIs were similar across bootstrap methods; larger shifts "
                "were limited to a subset of metrics (see flagged rows)."
            )
        else:
            lf_summary += (
                "PSU-within-stratum resampling materially shifted weighted CI bounds "
                "relative to naive row bootstrap, supporting design-aware CIs for "
                "survey-weighted primary estimates."
            )
    else:
        lf_summary = "Like-for-like weighted comparison unavailable (no matching naive weighted rows)."

    flagged = comp[comp.get("flag_bound_delta_gt_0.02", False) == True]
    lines = [
        "# Design-Aware vs Naive Bootstrap CI Comparison",
        "",
        lf_summary,
        "",
        "Primary logistic regression; design-aware CIs use survey weights on test (B=2000). "
        "Mixed comparison below contrasts design-aware weighted CIs against naive **unweighted** "
        "CIs; use the like-for-like delta columns to isolate bootstrap-method effects.",
        "",
        f"- Comparison rows: {len(comp)}",
        f"- Flagged unweighted vs design (|delta bound| > 0.02): {len(flagged)}",
        "",
        "## NHANES note",
        "",
        "NHANES analytic sample has only **3 masked PSUs**. PSU-within-stratum bootstrap",
        "resamples from this small cluster set; CIs may differ from naive row bootstrap.",
        "",
        "## Summary by cohort",
        "",
    ]
    if len(comp) and "width_design" in comp.columns:
        comp = comp.copy()
        comp["width_delta"] = comp["width_design"] - comp["width_naive"]
        for prefix in CONFIG_BY_PREFIX:
            sub = comp[comp.cohort == prefix]
            if len(sub):
                med_w = sub["width_delta"].median()
                max_w = sub["width_delta"].max()
                lines.append(
                    f"- **{prefix.upper()}:** median width change {med_w:.4f}, max {max_w:.4f}"
                )
        lines.extend(["", "## Summary by outcome × cohort", ""])
        for prefix in CONFIG_BY_PREFIX:
            for outcome in OUTCOMES:
                sub = comp[(comp.cohort == prefix) & (comp.outcome == outcome)]
                if len(sub) == 0:
                    continue
                med_w = sub["width_delta"].median()
                max_w = sub["width_delta"].max()
                n_flag = int(sub["flag_bound_delta_gt_0.02"].sum())
                lines.append(
                    f"- **{prefix}/{outcome}:** median width Δ {med_w:.4f}, "
                    f"max {max_w:.4f}, {n_flag}/{len(sub)} flagged"
                )
        lines.extend(["", "## Methods text recommendation", ""])
        med_abs_delta = comp[["delta_ci_lower", "delta_ci_upper"]].abs().max(axis=1).median()
        max_abs_delta = comp[["delta_ci_lower", "delta_ci_upper"]].abs().max(axis=1).max()
        if max_abs_delta <= 0.02:
            rec = (
                "Design-aware PSU bootstrap CIs were within 0.02 of naive row bootstrap "
                "for all primary logreg metrics; either approach is acceptable for reporting."
            )
        elif med_abs_delta <= 0.02:
            rec = (
                "Design-aware CIs were generally close to naive CIs (median bound shift "
                f"≤ 0.02) but some metrics differed more (max {max_abs_delta:.3f}). "
                "Report design-aware CIs as primary for survey-weighted estimates; "
                "note NHANES masked 3-PSU limitation."
            )
        else:
            rec = (
                "Design-aware PSU bootstrap produced materially different CIs from naive "
                f"row bootstrap (median bound shift {med_abs_delta:.3f}, max {max_abs_delta:.3f}). "
                "Use design-aware CIs for manuscript primary tables; retain naive CIs in "
                "supplementary 9-model tables with a footnote."
            )
        lines.append(rec)
    lines.extend(["", "## Flagged metrics", ""])
    if len(flagged):
        lines.append(flagged.head(30).to_markdown(index=False))
    else:
        lines.append("No metrics with bound shift > 0.02.")
    lines.extend([
        "",
        "Full table: `design_bootstrap_comparison.csv`",
        "Design CIs: `design_aware_bootstrap_cis.csv`",
    ])
    (OUT / "DESIGN_BOOTSTRAP_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help="Skip bootstrap recompute; load design_aware_bootstrap_cis.csv",
    )
    args = parser.parse_args()

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"Step 1 audit missing: {AUDIT_PATH}")

    cis_path = OUT / "design_aware_bootstrap_cis.csv"
    if args.postprocess_only:
        if not cis_path.exists():
            raise FileNotFoundError(f"Missing {cis_path}; run full recompute first.")
        design_df = pd.read_csv(cis_path)
    else:
        seeds = load_seeds()["phase4"]
        design_df = step3_recompute(seeds)

    _update_threshold_metrics(design_df)
    step4_comparison(design_df)
    print("Design-aware bootstrap complete.", flush=True)


if __name__ == "__main__":
    main()
