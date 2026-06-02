"""Check whether low-event bootstrap warning would fire for manuscript Tables 2-5 cells."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from common import bootstrap_metric_cis, load_seeds
from design_bootstrap import CONFIG_BY_PREFIX
from f1_threshold_utils import f1_optimal_threshold
from manuscript_common import (
    MODEL,
    OUTCOMES,
    PRIMARY_OUTCOMES,
    THRESHOLDS,
    load_f1_optimal_threshold,
    load_test_predictions,
)
from metrics_utils import bootstrap_confusion_cis, bootstrap_probabilistic_cis
from phase4_runner import N_BOOT, _weights, load_primary_split_indices
from run_ckd_cvd_transport import SCENARIOS, fit_transport_probs
from run_manuscript_tables import _phase_f_probs

WARN_SUBSTR = "replicates had both outcome"


def count_valid_stratified(
    y: np.ndarray,
    p: np.ndarray,
    n_boot: int,
    seed: int,
    sample_weight: np.ndarray | None,
) -> tuple[int, int, int]:
    y = np.asarray(y).astype(int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return 0, len(y), int(y.sum())
    rng = np.random.default_rng(seed)
    n_valid = 0
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    for _ in range(n_boot):
        if sw is None:
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ]
            )
        else:
            wp = sw[pos_idx] / sw[pos_idx].sum()
            wn = sw[neg_idx] / sw[neg_idx].sum()
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True, p=wp),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True, p=wn),
                ]
            )
        if len(np.unique(y[idx])) >= 2:
            n_valid += 1
    return n_valid, len(y), int(y.sum())


def capture_warnings(fn) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    return [str(w.message) for w in caught if WARN_SUBSTR in str(w.message)]


def main() -> None:
    seeds = load_seeds()["phase4"]
    rows: list[dict] = []

    for prefix, cfg in CONFIG_BY_PREFIX.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        if sw is None:
            sw = np.ones(len(test_idx))

        for outcome in OUTCOMES:
            y_te, p_te = load_test_predictions(cfg, outcome, seeds)
            nv, n, ev = count_valid_stratified(
                y_te, p_te, N_BOOT, seeds["bootstrap_seed"], sw
            )
            rows.append(
                {
                    "table": "2/3",
                    "cell": f"{prefix}/{outcome}/probabilistic/LR",
                    "n_valid": nv,
                    "n_boot": N_BOOT,
                    "n_test": n,
                    "n_events": ev,
                }
            )
            t_f1 = load_f1_optimal_threshold(prefix, outcome)
            for ttype, tval in list(THRESHOLDS) + [("f1_optimal", t_f1)]:
                rows.append(
                    {
                        "table": "3" if ttype == "f1_optimal" else "2/3",
                        "cell": f"{prefix}/{outcome}/{ttype}/LR",
                        "n_valid": nv,
                        "n_boot": N_BOOT,
                        "n_test": n,
                        "n_events": ev,
                    }
                )

    for scenario, src_cfg, tgt_cfg in SCENARIOS:
        tgt_df = pd.read_parquet(tgt_cfg.data_path)
        _, tgt_te = load_primary_split_indices(tgt_cfg, tgt_df)
        sw = _weights(tgt_cfg, tgt_df, tgt_te, weighted=True)
        for outcome in PRIMARY_OUTCOMES:
            _, _, y_te, p_te = fit_transport_probs(
                src_cfg, tgt_cfg, outcome, weighted=False, seed=seeds["torch_seed"]
            )
            nv, n, ev = count_valid_stratified(
                y_te, p_te, N_BOOT, seeds["bootstrap_seed"], sw
            )
            rows.append(
                {
                    "table": "4",
                    "cell": f"{scenario}/{outcome}/probabilistic/LR",
                    "n_valid": nv,
                    "n_boot": N_BOOT,
                    "n_test": n,
                    "n_events": ev,
                }
            )

    for prefix, cfg in CONFIG_BY_PREFIX.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        y_tr, y_te, train_probs, test_probs = _phase_f_probs(cfg, seeds)
        for model_name, p_te in test_probs.items():
            p_tr = train_probs[model_name]
            nv, n, ev = count_valid_stratified(
                y_te, p_te, N_BOOT, seeds["bootstrap_seed"], sw
            )
            rows.append(
                {
                    "table": "5",
                    "cell": f"{prefix}/{model_name}/probabilistic",
                    "n_valid": nv,
                    "n_boot": N_BOOT,
                    "n_test": n,
                    "n_events": ev,
                }
            )
            if model_name == "direct_stage4":
                t_f1 = load_f1_optimal_threshold(prefix, "stage4_ckm")
            else:
                t_f1, _ = f1_optimal_threshold(y_tr, p_tr)
            rows.append(
                {
                    "table": "5",
                    "cell": f"{prefix}/{model_name}/f1_optimal",
                    "n_valid": nv,
                    "n_boot": N_BOOT,
                    "n_test": n,
                    "n_events": ev,
                }
            )

    df_out = pd.DataFrame(rows)
    df_out["would_warn"] = df_out["n_valid"] < df_out["n_boot"] * 0.5
    out_path = ROOT / "outputs" / "ckd_cvd" / "bootstrap_low_event_warning_audit.csv"
    df_out.to_csv(out_path, index=False)

    flagged = df_out[df_out["would_warn"]]
    print(f"Cells checked: {len(df_out)}")
    print(f"Would trigger <50% warning: {len(flagged)}")
    print(f"Min n_valid: {df_out['n_valid'].min()} (of {N_BOOT})")
    print(f"Min n_events: {df_out['n_events'].min()}")
    if len(flagged):
        print(flagged.to_string(index=False))

    # Runtime: does warning exist on CKD/CVD path?
    cfg = CONFIG_BY_PREFIX["nhanes"]
    y_te, p_te = load_test_predictions(cfg, "cvd", seeds)
    sw = _weights(cfg, pd.read_parquet(cfg.data_path), load_primary_split_indices(cfg, pd.read_parquet(cfg.data_path))[1], weighted=True)

    w_common = capture_warnings(
        lambda: bootstrap_metric_cis(y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"])
    )
    w_metrics = capture_warnings(
        lambda: bootstrap_probabilistic_cis(
            y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw
        )
    )
    w_conf = capture_warnings(
        lambda: bootstrap_confusion_cis(
            y_te, p_te, 0.5, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw
        )
    )
    print()
    print("Runtime warnings (representative NHANES CVD):")
    print(f"  common.bootstrap_metric_cis: {len(w_common)}")
    print(f"  metrics_utils.bootstrap_probabilistic_cis: {len(w_metrics)}")
    print(f"  metrics_utils.bootstrap_confusion_cis: {len(w_conf)}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
