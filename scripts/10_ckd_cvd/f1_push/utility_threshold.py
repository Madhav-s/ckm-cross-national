"""Strategy 2: utility-optimal thresholds (clinical cost asymmetry)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from common import resolve_device  # noqa: E402
from feature_sets import feature_list_for_outcome  # noqa: E402
from f1_threshold_utils import THRESHOLD_GRID  # noqa: E402
from metrics_utils import confusion_metrics  # noqa: E402
from model_runner import fit_model_probs, load_hp_map  # noqa: E402

from f1_push.constants import CELLS, OUT_ROOT, SEED, UTILITY_FN_FP_RATIOS  # noqa: E402
from f1_push.load_data import get_cell_bundle, load_cohorts  # noqa: E402
from f1_push.metrics_helper import assess_win, evaluate_probs  # noqa: E402


def _utility_at_threshold(
    y: np.ndarray, p: np.ndarray, t: float, fn_fp_ratio: float
) -> float:
    m = confusion_metrics(y, p, t)
    w_fp = 1.0
    w_fn = fn_fp_ratio
    return m["tp"] - w_fp * m["fp"] - w_fn * m["fn"]


def _best_utility_threshold(y: np.ndarray, p: np.ndarray, fn_fp_ratio: float) -> tuple[float, float]:
    best_t, best_u = 0.5, -np.inf
    for t in THRESHOLD_GRID:
        u = _utility_at_threshold(y, p, float(t), fn_fp_ratio)
        if u > best_u:
            best_u = u
            best_t = float(t)
    return best_t, best_u


def run_utility_threshold(cohorts: dict | None = None) -> pd.DataFrame:
    if cohorts is None:
        cohorts = load_cohorts()
    device = resolve_device()
    use_gpu = device == "cuda"
    ratio_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for cohort, outcome in CELLS:
        bundle = get_cell_bundle(cohorts, cohort, outcome)
        features = feature_list_for_outcome(outcome)
        cfg = bundle["cfg"]
        hp = load_hp_map(cfg.hp_path).get("logistic_regression", {"C": 1.0})
        y_tr, p_tr, y_te, p_te = fit_model_probs(
            cfg,
            bundle["df"],
            bundle["train_idx"],
            bundle["test_idx"],
            bundle["y"],
            features,
            "logistic_regression",
            hp,
            seed=SEED,
            use_gpu=use_gpu,
            device_name=device,
            weighted=False,
        )

        best_train_f1 = -1.0
        headline_ratio = 1
        headline_t = 0.5
        f1_by_ratio: list[float] = []

        for ratio in UTILITY_FN_FP_RATIOS:
            t_train, u_train = _best_utility_threshold(y_tr, p_tr, ratio)
            train_f1 = confusion_metrics(y_tr, p_tr, t_train)["f1"]
            m_test = confusion_metrics(y_te, p_te, t_train)
            f1_by_ratio.append(m_test["f1"])
            ratio_rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "fn_fp_ratio": ratio,
                    "utility_optimal_threshold_train": t_train,
                    "train_utility": u_train,
                    "train_f1_at_utility_threshold": train_f1,
                    "test_f1_at_train_utility_threshold": m_test["f1"],
                    "test_sensitivity": m_test["sensitivity"],
                    "test_specificity": m_test["specificity"],
                    "test_ppv": m_test["ppv"],
                }
            )
            if train_f1 >= best_train_f1:
                best_train_f1 = train_f1
                headline_ratio = ratio
                headline_t = t_train

        m = evaluate_probs(
            y_tr,
            p_tr,
            y_te,
            p_te,
            cfg=cfg,
            df=bundle["df"],
            test_idx=bundle["test_idx"],
            threshold=headline_t,
            threshold_type=f"utility_optimal_fn_fp_{headline_ratio}",
        )
        win = assess_win(cohort, outcome, "utility_threshold", m["f1"], m["auroc"])
        summary_rows.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "strategy": "utility_threshold",
                "headline_fn_fp_ratio": headline_ratio,
                "headline_threshold": headline_t,
                **{k: m[k] for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **{f"{k}_ci_lower": m.get(f"{k}_ci_lower") for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **{f"{k}_ci_upper": m.get(f"{k}_ci_upper") for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **win,
            }
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(UTILITY_FN_FP_RATIOS, f1_by_ratio, "o-", linewidth=2)
        ax.axhline(win["primary_f1"], color="gray", ls="--", label="primary LR F1")
        ax.set_xlabel("w_FN / w_FP (utility cost ratio)")
        ax.set_ylabel("F1 on test (train utility-optimal threshold)")
        ax.set_title(f"Utility threshold sweep — {cohort} {outcome}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        plot_path = OUT_ROOT / f"utility_curves_{cohort}_{outcome}.png"
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)

        print(
            f"  utility {cohort}/{outcome}: best ratio={headline_ratio} F1={m['f1']:.4f} "
            f"dF1={win['delta_f1']:+.4f} works={win['strategy_works']}",
            flush=True,
        )

    pd.DataFrame(ratio_rows).to_csv(OUT_ROOT / "utility_threshold_metrics.csv", index=False)
    return pd.DataFrame(summary_rows)
