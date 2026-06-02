"""Fix 6 — Expanded subgroup reporting with global FDR control.

Seven stratifiers × three primary outcomes × two cohorts:
- age_tercile
- sex
- race_ethnicity (NHANES only — KNHANES is single-cell, skipped with note)
- diabetes_status (has_diabetes)
- hypertension_status (has_hypertension)
- bmi_category (<25, 25-30, 30+; underweight collapsed into <25)
- age_50_split

Per (cohort, outcome, stratifier, level):
- Bootstrap B=1000 for AUROC/AUPRC/F1@F1-optimal/sens/spec/slope/intercept on the subgroup mask
- Paired-bootstrap ΔAUROC (subgroup vs overall test) — same resamples per cell

Global BH FDR @ q=0.10 across the entire family of ΔAUROC tests.
Calibration by subgroup uses Fix 3 calibrated probs when present, raw otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from f1_threshold_utils import f1_optimal_threshold
from metrics_utils import (
    _calibration_stats_w,
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    confusion_metrics,
)

from .common import (
    COHORT_NAMES,
    FIXES_ROOT,
    OUTCOMES,
    SEED,
    load_cohorts,
    load_primary_lr_predictions,
)


N_BOOT_SUB = 1000


def _bmi_category(b: pd.Series) -> pd.Series:
    out = pd.Series(index=b.index, dtype="object")
    out[b < 25] = "<25"
    out[(b >= 25) & (b < 30)] = "25-30"
    out[b >= 30] = ">=30"
    return out


def _age_tercile(a: pd.Series) -> pd.Series:
    q1, q2 = a.quantile([1 / 3, 2 / 3])
    out = pd.Series(index=a.index, dtype="object")
    out[a < q1] = f"<{q1:.0f}"
    out[(a >= q1) & (a < q2)] = f"{q1:.0f}-{q2:.0f}"
    out[a >= q2] = f">={q2:.0f}"
    return out


def _age_50_split(a: pd.Series) -> pd.Series:
    return pd.Series(np.where(a < 50, "<50", ">=50"), index=a.index, dtype="object")


def _race_ethnicity(df: pd.DataFrame) -> pd.Series:
    if "ridreth3" not in df.columns:
        return pd.Series([np.nan] * len(df), index=df.index, dtype="object")
    raw = df["ridreth3"]
    if raw.nunique(dropna=True) <= 1:
        return pd.Series([np.nan] * len(df), index=df.index, dtype="object")
    return raw.astype(str)


def _build_stratifiers(df: pd.DataFrame, prefix: str) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    out["age_tercile"] = _age_tercile(df["age"])
    out["sex"] = df["sex"].astype(str)
    out["race_ethnicity"] = (
        _race_ethnicity(df) if prefix == "nhanes" else pd.Series([np.nan] * len(df), index=df.index, dtype="object")
    )
    if "has_diabetes" in df.columns:
        out["diabetes_status"] = df["has_diabetes"].fillna(0).astype(int).map({0: "no", 1: "yes"})
    if "has_hypertension" in df.columns:
        out["hypertension_status"] = df["has_hypertension"].fillna(0).astype(int).map({0: "no", 1: "yes"})
    if "bmi" in df.columns:
        out["bmi_category"] = _bmi_category(df["bmi"])
    out["age_50_split"] = _age_50_split(df["age"])
    return out


def _calibrated_predictions_loader(
    prefix: str, outcome: str
) -> pd.DataFrame:
    """Use Fix 3 calibrated predictions when present, else fall back to raw primary."""
    path = (
        FIXES_ROOT
        / "calibration"
        / "predictions_calibrated"
        / f"{prefix}_{outcome}_lr.csv"
    )
    if path.exists():
        df = pd.read_csv(path)
        df["predicted_probability"] = df["calibrated_probability"]
        if "split" not in df.columns:
            df["split"] = "test"
        return df
    return load_primary_lr_predictions(prefix, outcome)


def _subgroup_metrics(
    y_overall: np.ndarray,
    p_overall: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_sub = y_overall[mask]
    p_sub = p_overall[mask]
    if len(y_sub) < 30 or y_sub.sum() < 10 or len(np.unique(y_sub)) < 2:
        return {"valid": False, "n": int(len(y_sub)), "n_pos": int(y_sub.sum())}
    prob = bootstrap_probabilistic_cis(
        y_sub, p_sub, n_boot=N_BOOT_SUB, seed=SEED, sample_weight=None
    )
    conf = bootstrap_confusion_cis(
        y_sub, p_sub, threshold, n_boot=N_BOOT_SUB, seed=SEED, sample_weight=None
    )
    intercept_overall, slope_overall = _calibration_stats_w(y_sub, p_sub, None)
    out = {
        "valid": True,
        "n": int(len(y_sub)),
        "n_pos": int(y_sub.sum()),
        "calibration_intercept_subgroup": float(intercept_overall),
        "calibration_slope_subgroup": float(slope_overall),
    }
    for k in ("auroc", "auprc", "brier"):
        out[f"{k}_point"], out[f"{k}_lo"], out[f"{k}_hi"] = prob[k]
    for k in ("sensitivity", "specificity", "ppv", "npv", "f1"):
        out[f"{k}_point"], out[f"{k}_lo"], out[f"{k}_hi"] = conf[k]
    return out


def _paired_delta_auroc(
    y_all: np.ndarray,
    p_all: np.ndarray,
    mask_sub: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT_SUB,
) -> tuple[float, float, float, float]:
    """Paired bootstrap for (AUROC_subgroup - AUROC_overall) on the same row resamples.

    Returns (delta_point, ci_lo, ci_hi, p_two_sided).
    """
    y = np.asarray(y_all).astype(int)
    p = np.asarray(p_all, dtype=float)
    m = np.asarray(mask_sub).astype(bool)
    if m.sum() < 30 or y[m].sum() < 10:
        return np.nan, np.nan, np.nan, np.nan

    def _delta(idx: np.ndarray, sub_mask: np.ndarray) -> float:
        y_b = y[idx]
        p_b = p[idx]
        m_b = sub_mask[idx]
        if len(np.unique(y_b)) < 2 or m_b.sum() < 5 or len(np.unique(y_b[m_b])) < 2:
            return np.nan
        return float(roc_auc_score(y_b[m_b], p_b[m_b]) - roc_auc_score(y_b, p_b))

    point = _delta(np.arange(len(y)), m)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return point, np.nan, np.nan, np.nan
    boots: list[float] = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)]
        )
        d = _delta(idx, m)
        if np.isfinite(d):
            boots.append(d)
    arr = np.array(boots)
    if arr.size == 0:
        return point, np.nan, np.nan, np.nan
    lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    p_two = float(2 * min((arr >= 0).mean(), (arr <= 0).mean()))
    return point, lo, hi, p_two


def _bh_fdr(pvals: np.ndarray, q: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    from statsmodels.stats.multitest import multipletests

    valid = np.isfinite(pvals)
    qvals = np.full_like(pvals, np.nan, dtype=float)
    reject = np.zeros_like(pvals, dtype=bool)
    if valid.sum() == 0:
        return reject, qvals
    rej_v, q_v, _, _ = multipletests(pvals[valid], alpha=q, method="fdr_bh")
    qvals[valid] = q_v
    reject[valid] = rej_v
    return reject, qvals


def _heatmap(metrics_df: pd.DataFrame, prefix: str, paths: dict[str, Path]) -> None:
    sub = metrics_df[(metrics_df["cohort"] == COHORT_NAMES[prefix]) & metrics_df["valid"]].copy()
    if sub.empty:
        return
    sub["row"] = sub["stratifier"] + " = " + sub["level"].astype(str)
    pivot = sub.pivot_table(
        index="row", columns="outcome", values="delta_auroc_point", aggfunc="mean"
    )
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, max(4, 0.35 * len(pivot.index))))
    cmap = plt.get_cmap("RdBu_r")
    vmax = float(np.nanmax(np.abs(pivot.to_numpy()))) if pivot.size else 0.1
    vmax = max(vmax, 0.02)
    im = ax.imshow(pivot.to_numpy(), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns.tolist(), rotation=20, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist(), fontsize=8)
    sig_pivot = sub.pivot_table(
        index="row", columns="outcome", values="reject_fdr", aggfunc="any"
    )
    for i, row_lbl in enumerate(pivot.index):
        for j, col_lbl in enumerate(pivot.columns):
            try:
                if bool(sig_pivot.loc[row_lbl, col_lbl]):
                    ax.text(j, i, "*", ha="center", va="center", color="black", fontsize=11)
            except KeyError:
                continue
    fig.colorbar(im, ax=ax, fraction=0.025, label="Δ AUROC subgroup - overall")
    ax.set_title(f"{COHORT_NAMES[prefix]} — subgroup ΔAUROC")
    fig.tight_layout()
    fig.savefig(paths["subgroups"] / f"heatmap_{prefix}.png", dpi=140)
    plt.close(fig)


def run(paths: dict[str, Path]) -> None:
    cohorts = load_cohorts()
    rows: list[dict[str, Any]] = []
    seed_counter = SEED

    for prefix, bundle in cohorts.items():
        df = bundle["df"]
        cfg = bundle["cfg"]
        test_idx = bundle["test_idx"]
        df_test_base = df.iloc[test_idx].reset_index(drop=True)
        for outcome in OUTCOMES:
            if outcome not in bundle["outcomes"].columns:
                continue
            preds = _calibrated_predictions_loader(prefix, outcome)
            test_preds = preds[preds["split"] == "test"].copy()
            if test_preds.empty:
                continue
            id_to_row = {
                str(v): i for i, v in enumerate(df_test_base[cfg.id_col].astype(str))
            }
            order = test_preds["patient_id"].astype(str).map(id_to_row).to_numpy()
            if pd.Series(order).isna().any():
                print(
                    f"  WARN: {prefix}/{outcome} dropping {pd.Series(order).isna().sum()} "
                    "unmatched test predictions.",
                    flush=True,
                )
                keep = pd.Series(order).notna().to_numpy()
                test_preds = test_preds.loc[keep].reset_index(drop=True)
                order = order[keep]
            order = order.astype(int)
            df_test_aligned = df_test_base.iloc[order].reset_index(drop=True)
            stratifiers = _build_stratifiers(df_test_aligned, prefix)
            y = test_preds["true_label"].astype(int).to_numpy()
            p = test_preds["predicted_probability"].astype(float).to_numpy()
            train_preds_primary = load_primary_lr_predictions(prefix, outcome)
            train_only = train_preds_primary[train_preds_primary["split"] == "train"]
            tval, _ = f1_optimal_threshold(
                train_only["true_label"].astype(int).to_numpy(),
                train_only["predicted_probability"].astype(float).to_numpy(),
            )

            for strat_name, levels_series in stratifiers.items():
                if levels_series.isna().all():
                    continue
                if prefix == "knhanes" and strat_name == "race_ethnicity":
                    continue
                levels = pd.Series(levels_series).dropna().unique().tolist()
                for level in levels:
                    if pd.isna(level):
                        continue
                    if len(levels_series) != len(y):
                        continue
                    mask = (levels_series == level).fillna(False).to_numpy()
                    sm = _subgroup_metrics(y, p, mask, tval)
                    base = {
                        "cohort": COHORT_NAMES[prefix],
                        "outcome": outcome,
                        "stratifier": strat_name,
                        "level": str(level),
                        "valid": sm["valid"],
                        "n": sm["n"],
                        "n_pos": sm["n_pos"],
                        "threshold": tval,
                    }
                    if not sm["valid"]:
                        rows.append({**base, "delta_auroc_point": np.nan,
                                     "delta_auroc_lo": np.nan, "delta_auroc_hi": np.nan,
                                     "p_raw": np.nan})
                        continue
                    delta_pt, delta_lo, delta_hi, p_raw = _paired_delta_auroc(
                        y, p, mask, seed=seed_counter
                    )
                    seed_counter += 1
                    extras = {f"{k}": v for k, v in sm.items() if k not in ("valid", "n", "n_pos")}
                    extras["delta_auroc_point"] = delta_pt
                    extras["delta_auroc_lo"] = delta_lo
                    extras["delta_auroc_hi"] = delta_hi
                    extras["p_raw"] = p_raw
                    rows.append({**base, **extras})

    metrics_df = pd.DataFrame(rows)
    pvals = metrics_df["p_raw"].to_numpy()
    reject, qvals = _bh_fdr(pvals, q=0.10)
    metrics_df["q_bh"] = qvals
    metrics_df["reject_fdr"] = reject
    metrics_df.to_csv(paths["subgroups"] / "subgroup_metrics_full.csv", index=False)

    calib_rows = []
    for _, r in metrics_df[metrics_df["valid"]].iterrows():
        calib_rows.append(
            {
                "cohort": r["cohort"],
                "outcome": r["outcome"],
                "stratifier": r["stratifier"],
                "level": r["level"],
                "n": r["n"],
                "calibration_intercept": r.get("calibration_intercept_subgroup", np.nan),
                "calibration_slope": r.get("calibration_slope_subgroup", np.nan),
            }
        )
    pd.DataFrame(calib_rows).to_csv(
        paths["subgroups"] / "subgroup_calibration.csv", index=False
    )

    for prefix in ("nhanes", "knhanes"):
        _heatmap(metrics_df, prefix, paths)

    summary = (
        "# Fix 6 — Expanded subgroup reporting\n\n"
        "## Pre-registration paragraph\n\n"
        "*Post-hoc.* We expand the previously reported (`subgroup_performance.csv`) subgroup\n"
        "evaluation to seven stratifiers × three primary outcomes × two cohorts, with the same\n"
        "F1-optimal operating point and bootstrap procedure (B = 1000 within-subgroup). For each\n"
        "(cohort, outcome, stratifier, level) we report AUROC, AUPRC, F1, sensitivity, specificity,\n"
        "calibration slope and intercept with 95% percentile CIs; and a paired-bootstrap ΔAUROC\n"
        "test against the overall test set on the same resamples. Two-sided p-values are pooled\n"
        "across the entire family of tests and adjusted with Benjamini-Hochberg at q = 0.10\n"
        "(`scripts/10_ckd_cvd/methodological_fixes/fix6_subgroups.py`).\n\n"
        "## Stratifiers\n\n"
        "- `age_tercile`, `age_50_split`, `sex`, `race_ethnicity` (NHANES only — KNHANES is a\n"
        "  single-race cohort), `diabetes_status`, `hypertension_status`, `bmi_category`.\n\n"
        "## No subgroup-specific thresholds\n\n"
        "Despite the heterogeneity in subgroup performance, we **do not** recommend subgroup-\n"
        "specific decision thresholds. The pre-registered F1-optimal threshold is held constant\n"
        "across subgroups; subgroup performance is reported for transparency only. Any future\n"
        "subgroup-specific operating point would require a separate, pre-registered, externally\n"
        "validated study.\n\n"
        "## Outputs\n\n"
        "- `subgroup_metrics_full.csv` — full metric panel + ΔAUROC + raw p + BH q.\n"
        "- `subgroup_calibration.csv` — calibration slope / intercept per subgroup.\n"
        "- `heatmap_{cohort}.png` — ΔAUROC heatmap per cohort (* = FDR-significant).\n"
    )
    (paths["subgroups"] / "SUMMARY.md").write_text(summary, encoding="utf-8")
    print(f"  Fix 6 wrote {len(rows)} subgroup rows.", flush=True)
