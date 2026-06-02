"""Fix v4.5 — sensitivity analyses."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))

from albuminuria_v4 import (  # noqa: E402
    add_race_based_egfr,
    cohort_with_valid_indices,
    eval_row,
    fit_model,
    load_thresholds,
    load_v4_processed,
    predict_proba,
    valid_albuminuria_mask,
)
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v4 import load_feature_set_v4, load_set_b_v2  # noqa: E402
from metrics_v2 import binary_metrics  # noqa: E402
from paths_v4 import EGFR_COL, LABEL_COL, OUT_SENSITIVITY  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402

OUT_NO_EGFR = OUT_SENSITIVITY / "no_egfr.csv"
OUT_RACE_EGFR = OUT_SENSITIVITY / "race_egfr_nhanes.csv"
OUT_NO_DM = OUT_SENSITIVITY / "exclude_diabetics.csv"
OUT_SUBGROUP = OUT_SENSITIVITY / "subgroups_fdr.csv"


def _internal_and_strict(
    nhanes: pd.DataFrame,
    knhanes: pd.DataFrame,
    features: list[str],
    *,
    analysis: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    kn_df: pd.DataFrame | None = None,
) -> list[dict]:
    thresholds = load_thresholds()

    tr = train_df if train_df is not None else nhanes.iloc[train_idx]
    te = test_df if test_df is not None else nhanes.iloc[test_idx]
    kn = kn_df if kn_df is not None else knhanes

    tr = tr.loc[tr[LABEL_COL].notna()]
    te = te.loc[te[LABEL_COL].notna()]
    kn = kn.loc[kn[LABEL_COL].notna()]

    if len(tr) < 20 or len(te) < 10 or len(kn) < 20:
        return []

    y_tr = tr[LABEL_COL].astype(int).to_numpy()
    y_te = te[LABEL_COL].astype(int).to_numpy()
    y_kn = kn[LABEL_COL].astype(int).to_numpy()

    prep = FeaturePreparer(features).fit(tr)
    rows = []
    for model_kind in ("logistic_regression", "xgboost"):
        thr = thresholds[model_kind]
        model = fit_model(prep.transform(tr), y_tr, model_kind)
        prob_te = predict_proba(model, prep.transform(te))
        prob_kn = predict_proba(model, prep.transform(kn))
        rows.append(
            {
                **eval_row(y_te, prob_te, thr, cohort="NHANES", evaluation="internal", model=model_kind),
                "analysis": analysis,
            }
        )
        rows.append(
            {
                **eval_row(
                    y_kn, prob_kn, thr, cohort="KNHANES", evaluation="transport_strict", model=model_kind
                ),
                "analysis": analysis,
            }
        )
    return rows


def _subgroup_eval(
    nhanes: pd.DataFrame, features: list[str], train_idx: np.ndarray, test_idx: np.ndarray
) -> pd.DataFrame:
    thresholds = load_thresholds()
    tr_df = nhanes.iloc[train_idx].loc[nhanes.iloc[train_idx][LABEL_COL].notna()]
    te_df = nhanes.iloc[test_idx].loc[nhanes.iloc[test_idx][LABEL_COL].notna()]

    prep = FeaturePreparer(features).fit(tr_df)
    model = fit_model(
        prep.transform(tr_df),
        tr_df[LABEL_COL].astype(int).to_numpy(),
        "xgboost",
    )
    y_te = te_df[LABEL_COL].astype(int).to_numpy()
    prob_te = predict_proba(model, prep.transform(te_df))
    thr = thresholds["xgboost"]
    ref_met = binary_metrics(y_te, prob_te, threshold=thr)

    age_all = pd.to_numeric(nhanes.loc[valid_albuminuria_mask(nhanes), "age"], errors="coerce")
    tert_bins = pd.qcut(age_all, 3, retbins=True, duplicates="drop")[1]
    te_age = pd.to_numeric(te_df["age"], errors="coerce")
    te_tert = pd.cut(te_age, bins=tert_bins, labels=["T1", "T2", "T3"], include_lowest=True)

    rows = []
    pvals = []
    for t in ["T1", "T2", "T3"]:
        for sx in (0, 1):
            for dm in (0, 1):
                mask = (
                    (te_tert == t)
                    & (te_df["sex"].values == sx)
                    & (te_df["has_diabetes"].values == dm)
                )
                if mask.sum() < 20 or len(np.unique(y_te[mask])) < 2:
                    continue
                met = binary_metrics(y_te[mask], prob_te[mask], threshold=thr)
                _, p = stats.ranksums(prob_te[mask][y_te[mask] == 1], prob_te[mask][y_te[mask] == 0])
                rows.append(
                    {
                        "age_tertile": t,
                        "sex": sx,
                        "has_diabetes": dm,
                        "n_test": int(mask.sum()),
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
    print("Fix v4.5 — SENSITIVITY ANALYSES")
    OUT_SENSITIVITY.mkdir(parents=True, exist_ok=True)

    nhanes, train_idx, test_idx = cohort_with_valid_indices("NHANES")
    kn_full = load_v4_processed("KNHANES").reset_index(drop=True)
    knhanes = kn_full.loc[valid_albuminuria_mask(kn_full)].reset_index(drop=True)

    feats_v4 = load_feature_set_v4()
    feats_no_egfr = load_set_b_v2()

    rows_no_egfr = _internal_and_strict(
        nhanes, knhanes, feats_no_egfr, analysis="no_egfr", train_idx=train_idx, test_idx=test_idx
    )
    pd.DataFrame(rows_no_egfr).to_csv(OUT_NO_EGFR, index=False)

    nh_race = add_race_based_egfr(nhanes)
    race_rows = []
    for egfr_col, tag in (("egfr_ckd_epi_2021", "race_free_2021"), ("egfr_ckd_epi_2009", "race_based_2009")):
        df_use = nh_race if egfr_col == "egfr_ckd_epi_2009" else nhanes
        fset = [c if c != EGFR_COL else egfr_col for c in feats_v4]
        prep = FeaturePreparer(fset).fit(df_use.iloc[train_idx])
        y_tr = df_use.iloc[train_idx][LABEL_COL].astype(int).to_numpy()
        y_te = df_use.iloc[test_idx][LABEL_COL].astype(int).to_numpy()
        thr = load_thresholds()["xgboost"]
        model = fit_model(prep.transform(df_use.iloc[train_idx]), y_tr, "xgboost")
        prob = predict_proba(model, prep.transform(df_use.iloc[test_idx]))
        race_rows.append(
            {
                **eval_row(y_te, prob, thr, cohort="NHANES", evaluation="internal", model="xgboost"),
                "egfr_spec": tag,
            }
        )
    pd.DataFrame(race_rows).to_csv(OUT_RACE_EGFR, index=False)

    tr_nd = nhanes.iloc[train_idx].loc[nhanes.iloc[train_idx]["has_diabetes"] == 0]
    te_nd = nhanes.iloc[test_idx].loc[nhanes.iloc[test_idx]["has_diabetes"] == 0]
    kn_nd = knhanes.loc[knhanes["has_diabetes"] == 0]
    rows_nd = _internal_and_strict(
        nhanes,
        knhanes,
        feats_v4,
        analysis="exclude_diabetics",
        train_idx=train_idx,
        test_idx=test_idx,
        train_df=tr_nd,
        test_df=te_nd,
        kn_df=kn_nd,
    )
    pd.DataFrame(rows_nd).to_csv(OUT_NO_DM, index=False)

    sub_df = _subgroup_eval(nhanes, feats_v4, train_idx, test_idx)
    sub_df.to_csv(OUT_SUBGROUP, index=False)

    touched = [OUT_NO_EGFR, OUT_RACE_EGFR, OUT_NO_DM, OUT_SUBGROUP]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    ha = {str(p): hash_file_before_write(p) for p in touched}
    summary = pd.read_csv(OUT_NO_EGFR)[["analysis", "cohort", "model", "auroc", "f1"]]

    print_checkpoint(
        "v4.5",
        touched,
        hb,
        ha,
        summary,
        True,
        "Four sensitivity analyses written",
        ["KNHANES race-based eGFR comparison: NHANES-only (2009 vs 2021)"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
