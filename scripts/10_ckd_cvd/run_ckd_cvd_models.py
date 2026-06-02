"""Phase C: fit CKD/CVD models (3 outcomes x 2 cohorts x 9 models).

Run:
    python scripts/10_ckd_cvd/run_ckd_cvd_models.py
    python scripts/10_ckd_cvd/run_ckd_cvd_models.py --cohort nhanes --outcome ckd_lab
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
PRED_DIR = OUT / "predictions"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd

from common import load_seeds, resolve_device
from feature_sets import feature_list_for_outcome
from model_runner import fit_model_probs, load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import MODEL_ORDER, load_primary_split_indices
from prep_data import get_outcome_y
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

PRIMARY_OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}


def pred_path(cohort: str, outcome: str, model: str) -> Path:
    return PRED_DIR / f"{cohort}_{outcome}_{model}.csv"


def save_predictions(
    cfg,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    p_unw_train: np.ndarray,
    p_unw_test: np.ndarray,
    p_w_train: np.ndarray,
    p_w_test: np.ndarray,
    path: Path,
) -> None:
    id_col = cfg.id_col
    rows = []
    for split, idx, pu, pw in [
        ("train", train_idx, p_unw_train, p_w_train),
        ("test", test_idx, p_unw_test, p_w_test),
    ]:
        for i, row_i in enumerate(idx):
            rows.append(
                {
                    "split": split,
                    "patient_id": df.iloc[row_i][id_col],
                    "true_label": int(y[row_i]),
                    "predicted_probability": float(pu[i]),
                    "predicted_probability_weighted": float(pw[i]),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def run_one(cfg, outcome: str, model_name: str, *, seeds: dict, use_gpu: bool, device: str | None) -> None:
    path = pred_path(cfg.output_prefix, outcome, model_name)
    if path.exists():
        print(f"Skip {path.name} (exists)", flush=True)
        return

    df = pd.read_parquet(cfg.data_path)
    outcomes = construct_outcomes(df, cohort=cfg.name)
    y = get_outcome_y(outcomes, outcome)
    features = feature_list_for_outcome(outcome)
    train_idx, test_idx = load_primary_split_indices(cfg, df)
    hp = load_hp_map(cfg.hp_path).get(model_name, {})
    seed = seeds["torch_seed"]

    t0 = time.time()
    _, p_u_tr, _, p_u_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y, features, model_name, hp,
        seed=seed, use_gpu=use_gpu, device_name=device, weighted=False,
        balanced_torch=False,
    )
    _, p_w_tr, _, p_w_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y, features, model_name, hp,
        seed=seed, use_gpu=use_gpu, device_name=device, weighted=True,
        balanced_torch=False,
    )
    save_predictions(
        cfg, df, train_idx, test_idx, y,
        p_u_tr, p_u_te, p_w_tr, p_w_te, path,
    )
    print(f"Wrote {path.name} ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["nhanes", "knhanes", "both"], default="both")
    ap.add_argument("--outcome", default="")
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    device_name = resolve_device()
    use_gpu = device_name == "cuda"

    cohorts = list(CONFIGS.keys()) if args.cohort == "both" else [args.cohort]
    outcomes = PRIMARY_OUTCOMES if not args.outcome else [args.outcome]
    models = [m for m, _ in MODEL_ORDER] if not args.model else [args.model]

    for ckey in cohorts:
        cfg = CONFIGS[ckey]
        for outcome in outcomes:
            for model_name in models:
                run_one(cfg, outcome, model_name, seeds=seeds, use_gpu=use_gpu, device=device_name)

    print("Phase C complete.", flush=True)


if __name__ == "__main__":
    main()
