"""Fix 5 — CVD subtype-stratified prediction.

Builds five binary subtype outcomes from existing `self_reported_*` columns:
- cvd_mi          (both cohorts)
- cvd_stroke      (both cohorts)
- cvd_angina      (both cohorts)
- cvd_chd         (NHANES only — KNHANES has 0 observations)
- cvd_hf          (NHANES only — KNHANES has 0 observations)

Per subtype, train LR on each cohort using `feature_list_for_outcome('cvd')`, evaluate on
the held-out test split, run cross-national transport (NHANES↔KNHANES) where both cohorts
have the subtype, and apply Benjamini-Hochberg FDR (q=0.10) globally across the family.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from feature_sets import feature_list_for_outcome
from f1_threshold_utils import f1_optimal_threshold
from metrics_utils import bootstrap_confusion_cis, bootstrap_probabilistic_cis
from prep_data import prep_xy_custom

from .common import (
    COHORT_NAMES,
    N_BOOT,
    SEED,
    load_cohorts,
    load_hp_params,
)


SUBTYPES = {
    "cvd_mi": "self_reported_mi",
    "cvd_stroke": "self_reported_stroke",
    "cvd_angina": "self_reported_angina",
    "cvd_chd": "self_reported_chd",
    "cvd_hf": "self_reported_hf",
}
COHORTS_WITH_SUBTYPE = {
    "cvd_mi": {"nhanes", "knhanes"},
    "cvd_stroke": {"nhanes", "knhanes"},
    "cvd_angina": {"nhanes", "knhanes"},
    "cvd_chd": {"nhanes"},
    "cvd_hf": {"nhanes"},
}


def _build_subtype_y(df: pd.DataFrame, src_col: str) -> np.ndarray:
    if src_col not in df.columns:
        return np.full(len(df), np.nan)
    return df[src_col].astype(float).to_numpy()


def _consistency_check(cohorts: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for prefix, bundle in cohorts.items():
        df = bundle["df"]
        outcomes = bundle["outcomes"]
        relevant_cols = [
            c for st, c in SUBTYPES.items()
            if prefix in COHORTS_WITH_SUBTYPE[st] and c in df.columns
        ]
        or_subtypes = pd.Series(0, index=df.index)
        for c in relevant_cols:
            or_subtypes = or_subtypes | df[c].fillna(0).astype(int)
        pooled = outcomes["cvd"].astype(int)
        n_disagree = int((or_subtypes != pooled).sum())
        pct = 100 * n_disagree / max(len(df), 1)
        rows.append(
            {
                "cohort": COHORT_NAMES[prefix],
                "n": len(df),
                "n_disagree": n_disagree,
                "pct_disagree": pct,
                "subtypes_used": ",".join(sorted(relevant_cols)),
            }
        )
        if pct > 1.0:
            raise RuntimeError(
                f"Fix 5 consistency check failed for {prefix}: "
                f"OR(subtypes) vs pooled cvd disagreement = {pct:.2f}% (>1.0%)"
            )
    return pd.DataFrame(rows)


def _bh_fdr(pvals: np.ndarray, q: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Return (rejected_bool_mask, q_values) for Benjamini-Hochberg at level q."""
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(pvals, dtype=float)
    if p.size == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)
    reject, qvals, _, _ = multipletests(p, alpha=q, method="fdr_bh")
    return reject, qvals


def _bootstrap_p_auroc_gt_half(
    y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = SEED
) -> float:
    """Empirical p for H0: AUROC <= 0.5 via right-tail bootstrap."""
    from sklearn.metrics import roc_auc_score

    y_arr = np.asarray(y).astype(int)
    p_arr = np.asarray(p, dtype=float)
    if len(np.unique(y_arr)) < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    pos = np.where(y_arr == 1)[0]
    neg = np.where(y_arr == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos, size=len(pos), replace=True),
                rng.choice(neg, size=len(neg), replace=True),
            ]
        )
        if len(np.unique(y_arr[idx])) < 2:
            continue
        boot.append(roc_auc_score(y_arr[idx], p_arr[idx]))
    if not boot:
        return 1.0
    arr = np.array(boot, dtype=float)
    return float((arr <= 0.5).mean())


def _fit_lr_internal(
    prefix: str,
    bundle: dict[str, Any],
    y_subtype: np.ndarray,
    features: list[str],
) -> dict[str, Any] | None:
    df = bundle["df"]
    cfg = bundle["cfg"]
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    sw_train = bundle["sw_train"]
    sw_test = bundle["sw_test"]
    tr_mask = ~np.isnan(y_subtype[train_idx])
    te_mask = ~np.isnan(y_subtype[test_idx])
    tr_idx_f = train_idx[tr_mask]
    te_idx_f = test_idx[te_mask]
    y_tr = y_subtype[tr_idx_f].astype(int)
    y_te = y_subtype[te_idx_f].astype(int)
    if y_tr.sum() < 30 or y_te.sum() < 30:
        return None
    sw_tr = sw_train[tr_mask] if sw_train is not None else None
    sw_te = sw_test[te_mask] if sw_test is not None else None

    X_tr_df, _, imputer = prep_xy_custom(df, tr_idx_f, y_tr, features)
    X_te_df, _, _ = prep_xy_custom(df, te_idx_f, y_te, features, imputer)
    hp = load_hp_params(prefix, weighted=False)
    C = float(hp.get("C", 1.0))
    lr = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=5000,
        class_weight="balanced", random_state=SEED,
    )
    lr.fit(X_tr_df.to_numpy(dtype=float), y_tr)
    p_tr = lr.predict_proba(X_tr_df.to_numpy(dtype=float))[:, 1]
    p_te = lr.predict_proba(X_te_df.to_numpy(dtype=float))[:, 1]
    return {
        "imputer": imputer,
        "lr": lr,
        "p_train": p_tr,
        "p_test": p_te,
        "y_train": y_tr,
        "y_test": y_te,
        "tr_idx_f": tr_idx_f,
        "te_idx_f": te_idx_f,
        "sw_tr": sw_tr,
        "sw_te": sw_te,
    }


def _internal_metrics_row(
    prefix: str, subtype: str, res: dict[str, Any]
) -> dict[str, Any]:
    tval, _ = f1_optimal_threshold(res["y_train"], res["p_train"])
    cis_p = bootstrap_probabilistic_cis(
        res["y_test"], res["p_test"], n_boot=N_BOOT, seed=SEED, sample_weight=None
    )
    cis_c = bootstrap_confusion_cis(
        res["y_test"], res["p_test"], tval, n_boot=N_BOOT, seed=SEED, sample_weight=None
    )
    p_val = _bootstrap_p_auroc_gt_half(
        res["y_test"], res["p_test"], n_boot=N_BOOT, seed=SEED
    )
    row = {
        "cohort": COHORT_NAMES[prefix],
        "outcome": subtype,
        "scenario": "internal",
        "n_test": int(len(res["y_test"])),
        "n_test_pos": int(res["y_test"].sum()),
        "threshold": tval,
        "p_auroc_gt_half": p_val,
    }
    for k in ("auroc", "auprc", "brier"):
        row[f"{k}_point"], row[f"{k}_lo"], row[f"{k}_hi"] = cis_p[k]
    for k in ("sensitivity", "specificity", "ppv", "npv", "f1"):
        row[f"{k}_point"], row[f"{k}_lo"], row[f"{k}_hi"] = cis_c[k]
    return row


def _transport_lr(
    src_prefix: str,
    tgt_prefix: str,
    cohorts: dict[str, dict[str, Any]],
    src_y: np.ndarray,
    tgt_y: np.ndarray,
    features: list[str],
) -> dict[str, Any] | None:
    src = cohorts[src_prefix]
    tgt = cohorts[tgt_prefix]
    tr_idx = src["train_idx"]
    te_idx = tgt["test_idx"]
    tr_mask = ~np.isnan(src_y[tr_idx])
    te_mask = ~np.isnan(tgt_y[te_idx])
    tr_idx_f = tr_idx[tr_mask]
    te_idx_f = te_idx[te_mask]
    y_tr = src_y[tr_idx_f].astype(int)
    y_te = tgt_y[te_idx_f].astype(int)
    if y_tr.sum() < 30 or y_te.sum() < 10:
        return None
    X_tr_df, _, imputer = prep_xy_custom(src["df"], tr_idx_f, y_tr, features)
    X_te_df, _, _ = prep_xy_custom(tgt["df"], te_idx_f, y_te, features, imputer)
    hp = load_hp_params(src_prefix, weighted=False)
    C = float(hp.get("C", 1.0))
    lr = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=5000,
        class_weight="balanced", random_state=SEED,
    )
    lr.fit(X_tr_df.to_numpy(dtype=float), y_tr)
    p_te = lr.predict_proba(X_te_df.to_numpy(dtype=float))[:, 1]
    cis = bootstrap_probabilistic_cis(y_te, p_te, n_boot=N_BOOT, seed=SEED, sample_weight=None)
    p_val = _bootstrap_p_auroc_gt_half(y_te, p_te, n_boot=N_BOOT, seed=SEED)
    return {
        "auroc": cis["auroc"],
        "auprc": cis["auprc"],
        "brier": cis["brier"],
        "p_auroc_gt_half": p_val,
        "y_te": y_te,
        "p_te": p_te,
    }


def _bar_chart(metrics_df: pd.DataFrame, prefix: str, paths: dict[str, Path]) -> None:
    sub = metrics_df[metrics_df["cohort"] == COHORT_NAMES[prefix]].copy()
    sub = sub[sub["scenario"] == "internal"].sort_values("outcome")
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(sub))
    aurocs = sub["auroc_point"].to_numpy()
    err_lo = aurocs - sub["auroc_lo"].to_numpy()
    err_hi = sub["auroc_hi"].to_numpy() - aurocs
    ax.bar(xs, aurocs, yerr=[err_lo, err_hi], capsize=4, color="#5b9bd5")
    ax.set_xticks(xs)
    ax.set_xticklabels(sub["outcome"].tolist(), rotation=30, ha="right")
    ax.set_ylabel("AUROC (95% bootstrap CI)")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set_ylim(0.4, 1.0)
    ax.set_title(f"{COHORT_NAMES[prefix]} — CVD subtype LR AUROC")
    fig.tight_layout()
    fig.savefig(paths["cvd_subtypes"] / f"bar_auroc_{prefix}.png", dpi=140)
    plt.close(fig)


def run(paths: dict[str, Path]) -> None:
    cohorts = load_cohorts()

    consistency = _consistency_check(cohorts)
    consistency.to_csv(paths["cvd_subtypes"] / "consistency_check.csv", index=False)

    features = feature_list_for_outcome("cvd")
    metric_rows: list[dict[str, Any]] = []
    transport_rows: list[dict[str, Any]] = []
    pvals: list[float] = []
    pval_meta: list[dict[str, Any]] = []

    cohort_subtype_results: dict[tuple[str, str], dict[str, Any]] = {}

    for prefix, bundle in cohorts.items():
        for subtype, src_col in SUBTYPES.items():
            if prefix not in COHORTS_WITH_SUBTYPE[subtype]:
                continue
            y_sub = _build_subtype_y(bundle["df"], src_col)
            res = _fit_lr_internal(prefix, bundle, y_sub, features)
            if res is None:
                print(f"  Fix 5 SKIP internal: {prefix}/{subtype}", flush=True)
                continue
            cohort_subtype_results[(prefix, subtype)] = res
            row = _internal_metrics_row(prefix, subtype, res)
            metric_rows.append(row)
            pvals.append(row["p_auroc_gt_half"])
            pval_meta.append({"cohort": row["cohort"], "outcome": subtype, "scenario": "internal", "test": "auroc>0.5"})

    for subtype, src_col in SUBTYPES.items():
        if {"nhanes", "knhanes"} - COHORTS_WITH_SUBTYPE[subtype]:
            continue
        y_src_n = _build_subtype_y(cohorts["nhanes"]["df"], src_col)
        y_src_k = _build_subtype_y(cohorts["knhanes"]["df"], src_col)
        for src, tgt, y_src, y_tgt in [
            ("nhanes", "knhanes", y_src_n, y_src_k),
            ("knhanes", "nhanes", y_src_k, y_src_n),
        ]:
            res = _transport_lr(src, tgt, cohorts, y_src, y_tgt, features)
            if res is None:
                continue
            row = {
                "source": COHORT_NAMES[src],
                "target": COHORT_NAMES[tgt],
                "outcome": subtype,
                "scenario": "transport",
                "n_test": int(len(res["y_te"])),
                "n_test_pos": int(res["y_te"].sum()),
                "p_auroc_gt_half": res["p_auroc_gt_half"],
            }
            for k in ("auroc", "auprc", "brier"):
                row[f"{k}_point"], row[f"{k}_lo"], row[f"{k}_hi"] = res[k]
            transport_rows.append(row)
            pvals.append(res["p_auroc_gt_half"])
            pval_meta.append({"cohort": f"{COHORT_NAMES[src]}->{COHORT_NAMES[tgt]}", "outcome": subtype, "scenario": "transport", "test": "auroc>0.5"})

    if pvals:
        reject, qvals = _bh_fdr(np.array(pvals), q=0.10)
        fdr_df = pd.DataFrame(pval_meta)
        fdr_df["p_raw"] = pvals
        fdr_df["q_bh"] = qvals
        fdr_df["reject_at_q_0.10"] = reject
        fdr_df.to_csv(paths["cvd_subtypes"] / "fdr_results.csv", index=False)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(paths["cvd_subtypes"] / "subtype_internal_metrics.csv", index=False)
    pd.DataFrame(transport_rows).to_csv(
        paths["cvd_subtypes"] / "subtype_transport_metrics.csv", index=False
    )

    pooled_rows = []
    for prefix, bundle in cohorts.items():
        outcomes = bundle["outcomes"]
        y_full = outcomes["cvd"].astype(int).to_numpy()
        test_idx = bundle["test_idx"]
        from .common import load_primary_lr_predictions

        preds = load_primary_lr_predictions(prefix, "cvd")
        test = preds[preds["split"] == "test"]
        cis = bootstrap_probabilistic_cis(
            test["true_label"].astype(int).to_numpy(),
            test["predicted_probability"].astype(float).to_numpy(),
            n_boot=N_BOOT, seed=SEED, sample_weight=None,
        )
        pooled_rows.append(
            {
                "cohort": COHORT_NAMES[prefix],
                "outcome": "cvd_pooled",
                "auroc_point": cis["auroc"][0],
                "auroc_lo": cis["auroc"][1],
                "auroc_hi": cis["auroc"][2],
            }
        )
    pooled_df = pd.DataFrame(pooled_rows)

    if not metrics_df.empty and not pooled_df.empty:
        sub_pivot = metrics_df.pivot_table(
            index="cohort", columns="outcome", values="auroc_point"
        )
        pool_pivot = pooled_df.set_index("cohort")["auroc_point"]
        comp = sub_pivot.subtract(pool_pivot, axis=0).reset_index().melt(
            id_vars="cohort", var_name="subtype", value_name="auroc_subtype_minus_pooled"
        )
        comp.to_csv(paths["cvd_subtypes"] / "subtype_vs_pooled_comparison.csv", index=False)

    validity_rows = []
    for prefix in ("nhanes", "knhanes"):
        for subtype, src_col in SUBTYPES.items():
            valid = src_col in cohorts[prefix]["df"].columns and (
                pd.to_numeric(cohorts[prefix]["df"][src_col], errors="coerce").notna().sum() > 0
            )
            validity_rows.append(
                {
                    "cohort": COHORT_NAMES[prefix],
                    "subtype": subtype,
                    "is_valid": bool(valid and prefix in COHORTS_WITH_SUBTYPE[subtype]),
                    "note": ""
                    if valid and prefix in COHORTS_WITH_SUBTYPE[subtype]
                    else "Subtype not collected in KNHANES VIII",
                }
            )
    pd.DataFrame(validity_rows).to_csv(
        paths["cvd_subtypes"] / "validity_stratified_summary.csv", index=False
    )

    for prefix in ("nhanes", "knhanes"):
        _bar_chart(metrics_df, prefix, paths)

    summary = (
        "# Fix 5 — CVD subtype-stratified prediction\n\n"
        "## Pre-registration block\n\n"
        "*Post-hoc.* We construct five binary CVD subtype outcomes from the harmonized\n"
        "`self_reported_*` columns: MI, stroke, angina, CHD, HF. CHD and HF are unavailable in\n"
        "KNHANES VIII (column present but all-NaN). For subtypes available in both cohorts we run\n"
        "the full primary LR pipeline (training on each cohort's training split with feature_set =\n"
        "`feature_list_for_outcome('cvd')`, internal evaluation, and cross-national transport).\n"
        "Hypotheses are screened with bootstrap-derived right-tail p-values for AUROC > 0.5 and\n"
        "controlled at FDR q = 0.10 across the family (Benjamini-Hochberg, single global call).\n\n"
        "## Consistency\n\n"
        "OR(subtypes) vs pooled `cvd` agreement must exceed 99%. See `consistency_check.csv` "
        "(aborts the pipeline if a cohort fails).\n\n"
        "## Outputs\n\n"
        "- `subtype_internal_metrics.csv` — per-cohort per-subtype AUROC/AUPRC/Brier with CIs.\n"
        "- `subtype_transport_metrics.csv` — NHANES↔KNHANES transport for MI/stroke/angina.\n"
        "- `subtype_vs_pooled_comparison.csv` — Δ AUROC subtype vs pooled cvd per cohort.\n"
        "- `validity_stratified_summary.csv` — which subtypes are valid per cohort.\n"
        "- `consistency_check.csv` — OR(subtypes) vs pooled cvd disagreement %.\n"
        "- `fdr_results.csv` — raw + BH q-values @ q=0.10.\n"
        "- `bar_auroc_{cohort}.png` — bar charts per cohort.\n"
    )
    (paths["cvd_subtypes"] / "SUMMARY.md").write_text(summary, encoding="utf-8")
    print(
        f"  Fix 5 wrote {len(metric_rows)} internal + {len(transport_rows)} transport rows.",
        flush=True,
    )
