"""Survey PSU-with-replacement bootstrap CIs for AUROC (binary secondary)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort, psu_strata  # noqa: E402
from paths import OUT_METRICS, OUT_SPLITS, ROOT as PROOT
from prep_features import FeaturePreparer, load_set_b_v2  # noqa: E402
from run_binary_secondary import features_for_outcome  # noqa: E402


def _seeds():
    with (PROOT / "seeds.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["forward_v2"]


def psu_bootstrap_auroc(
    y: np.ndarray,
    p: np.ndarray,
    psu: pd.Series,
    *,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    unique_psu = psu.dropna().unique()
    if len(unique_psu) < 2:
        return np.nan, np.nan, np.nan
    aucs = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_psu, size=len(unique_psu), replace=True)
        idx = np.concatenate([np.where(psu.values == u)[0] for u in sampled])
        yt, yp = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
    if not aucs:
        return np.nan, np.nan, np.nan
    arr = np.array(aucs)
    return float(roc_auc_score(y, p)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def main() -> int:
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    seeds = _seeds()
    base = load_set_b_v2()
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort).reset_index(drop=True)
        psu, _ = psu_strata(df, cohort)
        z = np.load(OUT_SPLITS / f"split_{cohort.lower()}_ordinal.npz")
        train_idx, test_idx = z["train_idx"], z["test_idx"]
        for outcome in ("cvd_harmonized_3item",):
            feats = features_for_outcome(base, outcome)
            y = df[outcome].astype(int).to_numpy()
            prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
            lr = LogisticRegression(max_iter=2000).fit(
                prep.transform(df.iloc[train_idx]), y[train_idx]
            )
            prob = lr.predict_proba(prep.transform(df.iloc[test_idx]))[:, 1]
            yt = y[test_idx]
            psu_te = psu.iloc[test_idx]
            point, lo, hi = psu_bootstrap_auroc(
                yt, prob, psu_te, n_boot=500, seed=seeds["bootstrap_seed"]
            )
            rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "auroc": point,
                    "auroc_ci_lo": lo,
                    "auroc_ci_hi": hi,
                    "n_psu": psu_te.nunique(),
                }
            )
    pd.DataFrame(rows).to_csv(OUT_METRICS / "psu_bootstrap_auroc_v2.csv", index=False)
    print(pd.DataFrame(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
