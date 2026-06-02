"""Diabetic-subgroup recalibration for forward v7.1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from ordinal_decode_v3 import decode_with_thresholds  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4_ECG,
    cohort_indices,
    fit_ensemble,
    load_analytic,
    load_tuned_config,
    platt_calibrate_cumulative,
    predict_ensemble,
)
from seeds_v7 import load_seeds_v7  # noqa: E402
from subgroups_v6_2 import build_stratifiers  # noqa: E402
from tuning_v6_3 import best_thresholds_for_cum, threshold_grid  # noqa: E402

STAGES = [0, 1, 2, 3]


def diabetes_stage_distribution(nhanes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    train_idx, test_idx = cohort_indices("NHANES", nhanes)
    dm = build_stratifiers(nhanes, "NHANES")["diabetes_status"]
    wt = pd.to_numeric(nhanes.get("WTMECPRP"), errors="coerce")
    for split_name, idx in (("train", train_idx), ("test", test_idx)):
        sub_idx = nhanes.index[idx]
        y = nhanes.loc[sub_idx, LABEL_4_ECG].astype(int)
        dm_sub = dm.loc[sub_idx]
        w_sub = wt.loc[sub_idx].fillna(0)
        for status in ("yes", "no"):
            mask = dm_sub == status
            if not mask.any():
                continue
            y_s = y[mask]
            w_s = w_sub[mask]
            w_sum = w_s.sum()
            for stage in STAGES:
                cnt = int((y_s == stage).sum())
                w_cnt = float(w_s[y_s == stage].sum())
                rows.append(
                    {
                        "cohort": "NHANES",
                        "split": split_name,
                        "diabetes_status": status,
                        "stage": stage,
                        "n": cnt,
                        "proportion_unweighted": cnt / len(y_s) if len(y_s) else 0.0,
                        "weighted_n": w_cnt,
                        "weighted_proportion": w_cnt / w_sum if w_sum > 0 else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def _metrics(y: np.ndarray, pred: np.ndarray, *, slice_name: str) -> dict:
    y = y.astype(int)
    pred = pred.astype(int)
    rep = classification_report(y, pred, labels=STAGES, output_dict=True, zero_division=0)
    row = {
        "slice": slice_name,
        "n": len(y),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
    }
    for s in STAGES:
        row[f"recall_stage{s}"] = float(rep.get(str(s), {}).get("recall", np.nan))
    return row


def diabetic_platt_recal(
    nhanes: pd.DataFrame,
    test_idx: np.ndarray,
    *,
    cal_fraction: float = 0.20,
) -> tuple[pd.DataFrame, dict]:
    cfg = load_tuned_config()
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    train_idx, _ = cohort_indices("NHANES", nhanes)
    art = fit_ensemble(
        nhanes,
        train_idx,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=thresholds,
        label_col=LABEL_4_ECG,
    )
    pred_strict, cum_strict = predict_ensemble(art, nhanes, test_idx)
    y_all = nhanes.iloc[test_idx][LABEL_4_ECG].astype(int).to_numpy()

    dm = build_stratifiers(nhanes, "NHANES")["diabetes_status"]
    dm_test = dm.iloc[test_idx]
    dm_yes = dm_test == "yes"
    dm_idx_local = np.where(dm_yes.to_numpy())[0]
    if len(dm_idx_local) < 30:
        raise ValueError(f"Insufficient diabetic test n={len(dm_idx_local)}")

    y_dm = y_all[dm_idx_local]
    cum_dm = cum_strict[dm_idx_local]
    pred_dm_strict = pred_strict[dm_idx_local]

    seeds = load_seeds_v7()
    local_idx = np.arange(len(y_dm))
    cal_local, eval_local = train_test_split(
        local_idx,
        test_size=cal_fraction,
        random_state=seeds["diabetic_cal_seed"],
        stratify=y_dm,
    )

    y_cal = y_dm[cal_local]
    cum_cal = cum_dm[cal_local]
    cum_eval = cum_dm[eval_local]

    cum_cal_platt = platt_calibrate_cumulative(y_cal, cum_cal, cum_cal)
    cum_eval_platt = platt_calibrate_cumulative(y_cal, cum_cal, cum_eval)
    grids = threshold_grid(locked=thresholds.tolist())
    thr_new, _ = best_thresholds_for_cum(y_cal, cum_cal_platt, grids)
    pred_dm_recal = decode_with_thresholds(cum_eval_platt, thr_new)

    pred_combined = pred_strict.copy()
    dm_eval_global = dm_idx_local[eval_local]
    pred_combined[dm_eval_global] = pred_dm_recal

    rows = [
        _metrics(y_dm[eval_local], pred_dm_strict[eval_local], slice_name="diabetic_eval_before"),
        _metrics(y_dm[eval_local], pred_dm_recal, slice_name="diabetic_eval_after"),
        _metrics(y_all, pred_strict, slice_name="overall_test_before"),
        _metrics(y_all, pred_combined, slice_name="overall_test_after"),
    ]
    config = {
        "source_thresholds": thresholds.tolist(),
        "diabetic_recal_thresholds": thr_new.tolist(),
        "n_diabetic_test": int(len(dm_idx_local)),
        "n_cal": int(len(cal_local)),
        "n_eval": int(len(eval_local)),
        "cal_fraction": cal_fraction,
        "diabetic_cal_seed": seeds["diabetic_cal_seed"],
    }
    return pd.DataFrame(rows), config
