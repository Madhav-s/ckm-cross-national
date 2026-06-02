"""Fix v5.4 — sensitivity analyses."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))

from cardio_metabolic_v5 import (  # noqa: E402
    DM_COL,
    LABEL_COL,
    cohort_with_valid_indices,
    eval_row,
    fit_xgb,
    load_threshold,
    load_v5_processed,
    predict_proba,
    valid_cmd_mask,
    valid_uacr_mask,
)
from checkpoint_v5 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v5 import load_feature_set_v5, load_set_b_v2  # noqa: E402
from metrics_v2 import binary_metrics  # noqa: E402
from paths_v5 import OUT_SENSITIVITY  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402

OUT_NO_KIDNEY = OUT_SENSITIVITY / "no_egfr_uacr.csv"
OUT_NO_DM = OUT_SENSITIVITY / "exclude_diabetics.csv"
OUT_SUBGROUP = OUT_SENSITIVITY / "subgroups_fdr.csv"


def _eval_pair(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    kn: pd.DataFrame,
    features: list[str],
    *,
    analysis: str,
    thr: float,
) -> list[dict]:
    tr = tr.loc[tr[LABEL_COL].notna()]
    te = te.loc[te[LABEL_COL].notna()]
    kn = kn.loc[kn[LABEL_COL].notna()]
    if len(tr) < 20 or len(te) < 10 or len(kn) < 20:
        return []

    y_tr = tr[LABEL_COL].astype(int).to_numpy()
    y_te = te[LABEL_COL].astype(int).to_numpy()
    y_kn = kn[LABEL_COL].astype(int).to_numpy()

    prep = FeaturePreparer(features).fit(tr)
    model = fit_xgb(prep.transform(tr), y_tr)
    prob_te = predict_proba(model, prep.transform(te))
    prob_kn = predict_proba(model, prep.transform(kn))

    return [
        {**eval_row(y_te, prob_te, thr, cohort="NHANES", evaluation="internal", bootstrap_metrics=()), "analysis": analysis},
        {
            **eval_row(
                y_kn, prob_kn, thr, cohort="KNHANES", evaluation="transport_strict", bootstrap_metrics=()
            ),
            "analysis": analysis,
        },
    ]


def _subgroup_eval(
    nhanes: pd.DataFrame, features: list[str], train_idx: np.ndarray, test_idx: np.ndarray, thr: float
) -> pd.DataFrame:
    tr_df = nhanes.iloc[train_idx].loc[nhanes.iloc[train_idx][LABEL_COL].notna()]
    te_df = nhanes.iloc[test_idx].loc[nhanes.iloc[test_idx][LABEL_COL].notna()]

    prep = FeaturePreparer(features).fit(tr_df)
    model = fit_xgb(prep.transform(tr_df), tr_df[LABEL_COL].astype(int).to_numpy())
    y_te = te_df[LABEL_COL].astype(int).to_numpy()
    prob_te = predict_proba(model, prep.transform(te_df))
    ref_met = binary_metrics(y_te, prob_te, threshold=thr)

    age_all = pd.to_numeric(nhanes.loc[valid_cmd_mask(nhanes), "age"], errors="coerce")
    tert_bins = pd.qcut(age_all, 3, retbins=True, duplicates="drop")[1]
    te_age = pd.to_numeric(te_df["age"], errors="coerce")
    te_tert = pd.cut(te_age, bins=tert_bins, labels=["T1", "T2", "T3"], include_lowest=True)
    te_sex = pd.to_numeric(te_df["sex"], errors="coerce")

    rows = []
    pvals = []
    for t in ["T1", "T2", "T3"]:
        for sx in (0, 1):
            mask = (te_tert == t) & (te_sex.values == sx)
            if mask.sum() < 20 or len(np.unique(y_te[mask])) < 2:
                continue
            met = binary_metrics(y_te[mask], prob_te[mask], threshold=thr)
            _, p = stats.ranksums(prob_te[mask][y_te[mask] == 1], prob_te[mask][y_te[mask] == 0])
            rows.append(
                {
                    "age_tertile": t,
                    "sex": int(sx),
                    "n_test": int(mask.sum()),
                    "prevalence": met["prevalence"],
                    "auroc": met["auroc"],
                    "f1": met["f1"],
                    "ref_auroc": ref_met["auroc"],
                    "ref_f1": ref_met["f1"],
                    "p_value_raw": p,
                }
            )
            pvals.append(p)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    m = len(pvals)
    order = np.argsort(pvals)
    bh = np.ones(m)
    for rank, ix in enumerate(order):
        bh[ix] = min(pvals[ix] * m / (rank + 1), 1.0)
    df["p_value_bh"] = bh
    return df


def main() -> int:
    print("Fix v5.4 — SENSITIVITY ANALYSES")
    OUT_SENSITIVITY.mkdir(parents=True, exist_ok=True)

    nhanes, train_idx, test_idx = cohort_with_valid_indices("NHANES")
    kn_full = load_v5_processed("KNHANES").reset_index(drop=True)
    knhanes = kn_full.loc[valid_uacr_mask(kn_full)].reset_index(drop=True)

    feats_v5 = load_feature_set_v5()
    feats_set_b = load_set_b_v2()
    thr = load_threshold()

    rows_no_kidney = _eval_pair(
        nhanes.iloc[train_idx],
        nhanes.iloc[test_idx],
        knhanes,
        feats_set_b,
        analysis="no_egfr_uacr",
        thr=thr,
    )

    tr_nd = nhanes.iloc[train_idx].loc[nhanes.iloc[train_idx][DM_COL] != 1]
    te_nd = nhanes.iloc[test_idx].loc[nhanes.iloc[test_idx][DM_COL] != 1]
    kn_nd = knhanes.loc[knhanes[DM_COL] != 1]
    rows_no_dm = _eval_pair(tr_nd, te_nd, kn_nd, feats_v5, analysis="exclude_diabetics", thr=thr)

    sub_df = _subgroup_eval(nhanes, feats_v5, train_idx, test_idx, thr)

    touched = [OUT_NO_KIDNEY, OUT_NO_DM, OUT_SUBGROUP]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame(rows_no_kidney).to_csv(OUT_NO_KIDNEY, index=False)
    pd.DataFrame(rows_no_dm).to_csv(OUT_NO_DM, index=False)
    sub_df.to_csv(OUT_SUBGROUP, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    no_dm_prev = te_nd[LABEL_COL].mean() if len(te_nd) else np.nan
    summary = pd.read_csv(OUT_NO_KIDNEY)[["analysis", "cohort", "auroc", "f1"]]

    print_checkpoint(
        "v5.4",
        touched,
        hb,
        ha,
        summary,
        True,
        "Sensitivities (a) no eGFR/UACR, (b) exclude diabetics, (c) age x sex subgroups",
        [f"exclude_diabetics NHANES test prevalence={no_dm_prev:.4f} (expected lower F1)"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
