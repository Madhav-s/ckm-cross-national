"""Phase G: decision curve analysis for CKD-lab and CVD logreg."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd" / "dca"
PRED_DIR = ROOT / "outputs" / "ckd_cvd" / "predictions"
TRANSPORT_DIR = ROOT / "outputs" / "ckd_cvd" / "transport"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd

from metrics_utils import decision_curve_net_benefits, plot_dca
from phase4_runner import _weights, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

OUTCOMES = ["ckd_lab", "cvd"]
THRESHOLDS = np.arange(0.05, 0.525, 0.025)
CONFIGS = [NHANES_CONFIG, KNHANES_CONFIG]


def internal_dca(cfg, outcome: str, *, weighted: bool) -> pd.DataFrame:
    path = PRED_DIR / f"{cfg.output_prefix}_{outcome}_logistic_regression.csv"
    pred = pd.read_csv(path)
    test = pred[pred.split == "test"]
    y = test.true_label.to_numpy()
    p = test.predicted_probability_weighted.to_numpy() if weighted else test.predicted_probability.to_numpy()
    df = pd.read_parquet(cfg.data_path)
    _, test_idx = load_primary_split_indices(cfg, df)
    sw = _weights(cfg, df, test_idx, weighted=True) if weighted else None
    dca = decision_curve_net_benefits(y, p, THRESHOLDS, sample_weight=sw)
    dca["scenario"] = f"{cfg.output_prefix}_internal_{outcome}_{'weighted' if weighted else 'unweighted'}"
    return dca


def transport_dca(scenario: str, outcome: str, weight_spec: str) -> pd.DataFrame | None:
    path = TRANSPORT_DIR / f"{scenario}_{outcome}_{weight_spec}_logreg.csv"
    if not path.exists():
        return None
    pred = pd.read_csv(path)
    dca = decision_curve_net_benefits(
        pred.true_label.to_numpy(), pred.predicted_probability.to_numpy(), THRESHOLDS
    )
    dca["scenario"] = f"{scenario}_{outcome}_{weight_spec}"
    return dca


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for cfg in CONFIGS:
        for outcome in OUTCOMES:
            for weighted in (False, True):
                frames.append(internal_dca(cfg, outcome, weighted=weighted))

    for scenario in ["nhanes_to_knhanes", "knhanes_to_nhanes"]:
        for outcome in OUTCOMES:
            for ws in ["unweighted", "weighted"]:
                t = transport_dca(scenario, outcome, ws)
                if t is not None:
                    frames.append(t)

    dca = pd.concat(frames, ignore_index=True)
    dca.to_csv(OUT / "dca_net_benefit.csv", index=False)
    for scen in dca["scenario"].unique():
        plot_dca(dca, scen, OUT / f"dca_{scen}.png")
    print(f"Phase G done -> {OUT}")


if __name__ == "__main__":
    main()
