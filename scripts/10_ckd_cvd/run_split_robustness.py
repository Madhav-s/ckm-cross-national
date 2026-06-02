"""Orchestrator: reversed 33/67 train/test split robustness analysis.

Run:
    python scripts/10_ckd_cvd/run_split_robustness.py

All outputs under outputs/ckd_cvd/split_robustness/ only.
Primary pipeline outputs are hash-verified unchanged.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import pandas as pd  # noqa: E402

from outcome_definitions import construct_outcomes  # noqa: E402
from run_knhanes import KNHANES_CONFIG  # noqa: E402
from run_nhanes import NHANES_CONFIG  # noqa: E402

from split_robustness.compare_primary import build_split_comparison  # noqa: E402
from common import resolve_device  # noqa: E402
from split_robustness.constants import N_BOOT, SEED  # noqa: E402
from split_robustness.fit_eval import run_model_fits  # noqa: E402
from split_robustness.integrity import (  # noqa: E402
    assert_primary_unchanged,
    check_primary_hash_snapshot,
    ensure_dirs,
    seed_everything,
)
from split_robustness.learning_curve import run_learning_curves  # noqa: E402
from split_robustness.splits import build_all_splits  # noqa: E402
from split_robustness.summary import write_summary  # noqa: E402
from split_robustness.transport import run_transport  # noqa: E402

CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}


def load_cohorts() -> dict:
    """Load harmonized parquets and outcomes (no primary split indices)."""
    out = {}
    for prefix, cfg in CONFIGS.items():
        df = pd.read_parquet(ROOT / "data" / "processed" / cfg.parquet)
        outcomes = construct_outcomes(df, cohort=cfg.name)
        out[prefix] = {"cfg": cfg, "df": df, "outcomes": outcomes}
    return out


def main() -> None:
    seed_everything(SEED)
    device = resolve_device()
    print(
        f"Device: {device.upper()} "
        f"(XGBoost uses GPU when cuda; LR/RF/bootstrap stay on CPU). "
        f"Set PHASE4_DEVICE=cuda|cpu to override. N_BOOT={N_BOOT}",
        flush=True,
    )
    paths = ensure_dirs()
    snap = check_primary_hash_snapshot(paths["artifacts"])

    resume_from = int(os.environ.get("CKM_SPLIT_ROBUST_FROM", "1"))

    try:
        print("=== Split robustness: load cohorts ===", flush=True)
        cohorts = load_cohorts()

        splits = {}
        if resume_from <= 1:
            print("=== Step 1: reversed splits ===", flush=True)
            splits = build_all_splits(cohorts)
        else:
            from split_robustness.constants import OUTCOMES
            from split_robustness.splits import reversed_class_stratified_split

            for prefix, bundle in cohorts.items():
                outcomes = bundle["outcomes"]
                for outcome in OUTCOMES:
                    y = outcomes[outcome].fillna(0).astype(int).to_numpy()
                    tr, te = reversed_class_stratified_split(y, seed=SEED)
                    splits[(prefix, outcome)] = {
                        "train_idx": tr,
                        "test_idx": te,
                        "y": y,
                        "stats": {
                            "n_train": len(tr),
                            "n_test": len(te),
                            "train_frac": len(tr) / len(y),
                            "prev_train": float(y[tr].mean()),
                            "prev_test": float(y[te].mean()),
                        },
                    }

        metrics_df = pd.DataFrame()
        if resume_from <= 2:
            print("=== Step 2: model fits (LR, RF, XGB) ===", flush=True)
            metrics_df = run_model_fits(cohorts, splits)
        else:
            p = paths["root"] / "metrics_reversed_split.csv"
            metrics_df = pd.read_csv(p)

        split_cmp = pd.DataFrame()
        if resume_from <= 3:
            print("=== Step 3: primary comparison ===", flush=True)
            split_cmp = build_split_comparison(metrics_df, splits)

        transport_cmp = pd.DataFrame()
        if resume_from <= 4:
            print("=== Step 4: transport (LR) ===", flush=True)
            transport_cmp = run_transport(cohorts, splits)

        lc_df = pd.DataFrame()
        if resume_from <= 5:
            print("=== Step 5: learning curves ===", flush=True)
            lc_df = run_learning_curves(cohorts)

        if resume_from <= 6:
            print("=== Step 6: SUMMARY.md ===", flush=True)
            if split_cmp.empty:
                split_cmp = pd.read_csv(paths["root"] / "split_comparison.csv")
            if transport_cmp.empty:
                transport_cmp = pd.read_csv(paths["root"] / "transport_comparison.csv")
            if lc_df.empty:
                lc_df = pd.read_csv(paths["root"] / "learning_curve_data.csv")
            write_summary(splits, split_cmp, transport_cmp, lc_df)

        assert_primary_unchanged(paths["artifacts"], snap)
        print("=== Split robustness complete ===", flush=True)

    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
