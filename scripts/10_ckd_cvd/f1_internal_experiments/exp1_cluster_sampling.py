"""Experiment 1: cluster-sampled PSU training subset (30 PSUs target)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from feature_sets import feature_list_for_outcome  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from f1_internal_experiments.constants import (  # noqa: E402
    OUTCOME,
    OUT_ROOT,
    PRIMARY_F1,
    SEED,
    TARGET_PSU_SAMPLE,
)
from f1_internal_experiments.load_data import load_nhanes_ckd_lab  # noqa: E402
from f1_internal_experiments.metrics import (  # noqa: E402
    comparison_to_primary,
    evaluate_test_metrics,
    write_comparison_csv,
)

EXP1_ROOT = OUT_ROOT / "exp1_cluster_sampling"


def _sample_psus_stratified(
    psu_df: pd.DataFrame,
    n_target: int,
    seed: int,
) -> set[tuple[int, int]]:
    """Sample PSU (stratum, psu) pairs proportionally across strata."""
    rng = np.random.default_rng(seed)
    psu_df = psu_df.drop_duplicates(subset=["SDMVSTRA", "SDMVPSU"]).copy()
    n_available = len(psu_df)
    n_sample = min(n_target, n_available)
    if n_sample >= n_available:
        return set(zip(psu_df["SDMVSTRA"].astype(int), psu_df["SDMVPSU"].astype(int)))

    strata = psu_df.groupby("SDMVSTRA", sort=False)
    stratum_keys = list(strata.groups.keys())
    n_per_stratum = {
        s: len(strata.get_group(s).drop_duplicates(subset=["SDMVPSU"]))
        for s in stratum_keys
    }
    total_psu = sum(n_per_stratum.values())

    # Proportional allocation with largest-remainder method
    raw = {s: n_sample * n_per_stratum[s] / total_psu for s in stratum_keys}
    alloc = {s: int(np.floor(raw[s])) for s in stratum_keys}
    remainder = n_sample - sum(alloc.values())
    frac_order = sorted(stratum_keys, key=lambda s: raw[s] - alloc[s], reverse=True)
    for s in frac_order:
        if remainder <= 0:
            break
        cap = n_per_stratum[s] - alloc[s]
        if cap > 0:
            alloc[s] += 1
            remainder -= 1

    selected: set[tuple[int, int]] = set()
    for s in stratum_keys:
        sub = strata.get_group(s).drop_duplicates(subset=["SDMVPSU"])
        k = min(alloc[s], len(sub))
        if k <= 0:
            continue
        pick = rng.choice(len(sub), size=k, replace=False)
        for i in pick:
            row = sub.iloc[i]
            selected.add((int(row["SDMVSTRA"]), int(row["SDMVPSU"])))
    return selected


def run_exp1(bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    if bundle is None:
        bundle = load_nhanes_ckd_lab()
    EXP1_ROOT.mkdir(parents=True, exist_ok=True)

    df = bundle["df"]
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    y = bundle["y"]
    cfg = bundle["cfg"]

    for col in ("SDMVPSU", "SDMVSTRA"):
        if col not in df.columns:
            raise KeyError(f"Missing survey design column {col} in NHANES parquet")

    train_df = df.iloc[train_idx][["SDMVSTRA", "SDMVPSU"]].copy()
    psu_pairs = train_df.drop_duplicates(subset=["SDMVSTRA", "SDMVPSU"])
    n_psu_available = len(psu_pairs)

    selected = _sample_psus_stratified(train_df, TARGET_PSU_SAMPLE, SEED)

    train_keys = list(zip(
        df.iloc[train_idx]["SDMVSTRA"].astype(int),
        df.iloc[train_idx]["SDMVPSU"].astype(int),
    ))
    cluster_mask = np.array([k in selected for k in train_keys])
    cluster_train_idx = train_idx[cluster_mask]

    psu_rows: list[dict[str, Any]] = []
    for _, row in psu_pairs.iterrows():
        stra, psu = int(row["SDMVSTRA"]), int(row["SDMVPSU"])
        sel = (stra, psu) in selected
        n_train = int(
            ((df.iloc[train_idx]["SDMVSTRA"].astype(int) == stra)
             & (df.iloc[train_idx]["SDMVPSU"].astype(int) == psu)).sum()
        )
        psu_rows.append(
            {
                "SDMVSTRA": stra,
                "SDMVPSU": psu,
                "selected": sel,
                "train_row_count": n_train,
            }
        )
    pd.DataFrame(psu_rows).to_csv(EXP1_ROOT / "sampled_psu_list.csv", index=False)

    features = feature_list_for_outcome(OUTCOME)
    X_tr_df, y_tr, imp = prep_xy_custom(
        df, cluster_train_idx, y[cluster_train_idx], features
    )
    X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imp)

    lr = LogisticRegression(
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        C=1.0,
        random_state=SEED,
    )
    lr.fit(X_tr_df.to_numpy(dtype=float), y_tr)
    p_tr = lr.predict_proba(X_tr_df.to_numpy(dtype=float))[:, 1]
    p_te = lr.predict_proba(X_te_df.to_numpy(dtype=float))[:, 1]

    m = evaluate_test_metrics(
        y_tr, p_tr, y_te, p_te, cfg=cfg, df=df, test_idx=test_idx
    )
    test_prev = float(y_te.mean())
    train_n = len(cluster_train_idx)
    test_n = len(test_idx)

    result_row = {
        "experiment": "exp1_cluster_sampling",
        "n_psu_available_train": n_psu_available,
        "n_psu_sampled": len(selected),
        "n_psu_target": TARGET_PSU_SAMPLE,
        "train_n": train_n,
        "test_n": test_n,
        "test_prevalence": test_prev,
        **{k: m[k] for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv", "threshold"]},
        **{f"{k}_ci_lower": m.get(f"{k}_ci_lower") for k in ["auroc", "f1"]},
        **{f"{k}_ci_upper": m.get(f"{k}_ci_upper") for k in ["auroc", "f1"]},
    }
    pd.DataFrame([result_row]).to_csv(
        EXP1_ROOT / "cluster_sampling_results.csv", index=False
    )

    cmp = comparison_to_primary(
        m,
        experiment="exp1_cluster_sampling",
        train_n=train_n,
        test_n=test_n,
        test_prevalence=test_prev,
    )
    write_comparison_csv(EXP1_ROOT / "comparison_to_primary.csv", cmp)

    delta_f1 = cmp["delta_f1_vs_primary"]
    if abs(delta_f1) > 0.05:
        f1_interp = (
            f"F1 dropped by {abs(delta_f1):.3f} (>0.05) — possible PSU-level signal leverage."
        )
    else:
        f1_interp = (
            f"F1 change {delta_f1:+.3f} (within 0.05) — modest drop when training on "
            f"{len(selected)}/{n_psu_available} (stratum, PSU) pairs; signal largely patient-level."
        )

    summary = f"""# Experiment 1: Cluster sampling (30 PSUs)

## Masked-design caveat

NHANES 2017–Mar2020 uses a **masked variance design** with **{n_psu_available} unique (stratum, PSU) pairs**
in the training set (3 masked PSU codes overall; see `outputs/ckd_cvd/design_variables_audit.md`).
The algorithm targeted 30 pairs and selected **{len(selected)} of {n_psu_available}**.
Training N = {train_n} vs primary 4661.

## Results (test set unchanged, n={test_n})

| Metric | Value | Delta vs primary |
|--------|-------|------------------|
| F1 | {m['f1']:.3f} | {delta_f1:+.3f} |
| AUROC | {m['auroc']:.3f} | {cmp['delta_auroc_vs_primary']:+.3f} |
| Sensitivity | {m['sensitivity']:.3f} | — |
| Specificity | {m['specificity']:.3f} | — |

## Interpretation

{f1_interp}

Primary reference F1 = {PRIMARY_F1:.3f}.
"""
    (EXP1_ROOT / "SUMMARY.md").write_text(summary, encoding="utf-8")

    print(
        f"  exp1: train_n={train_n} psu={len(selected)}/{n_psu_available} "
        f"F1={m['f1']:.4f} dF1={delta_f1:+.4f}",
        flush=True,
    )
    return {"metrics": m, "comparison": cmp, "result_row": result_row}
