"""Decision curve analysis for binary secondary outcomes."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from metrics_v2 import net_benefit  # noqa: E402
from paths import OUT_DCA, OUT_SPLITS
from prep_features import FeaturePreparer, load_set_b_v2  # noqa: E402
from run_binary_secondary import features_for_outcome  # noqa: E402


def main() -> int:
    OUT_DCA.mkdir(parents=True, exist_ok=True)
    thresholds = np.linspace(0.05, 0.25, 21)
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort).reset_index(drop=True)
        z = np.load(OUT_SPLITS / f"split_{cohort.lower()}_ordinal.npz")
        train_idx, test_idx = z["train_idx"], z["test_idx"]
        base = load_set_b_v2()
        for outcome in ("cvd_harmonized_3item", "lab_suggestive_ckd"):
            feats = features_for_outcome(base, outcome)
            y = df[outcome].astype(int).to_numpy()
            prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
            lr = LogisticRegression(max_iter=2000).fit(
                prep.transform(df.iloc[train_idx]), y[train_idx]
            )
            prob = lr.predict_proba(prep.transform(df.iloc[test_idx]))[:, 1]
            yt = y[test_idx]
            for pt in thresholds:
                rows.append(
                    {
                        "cohort": cohort,
                        "outcome": outcome,
                        "threshold": pt,
                        "net_benefit": net_benefit(yt, prob, float(pt)),
                    }
                )
    dca = pd.DataFrame(rows)
    dca.to_csv(OUT_DCA / "dca_net_benefit_v2.csv", index=False)
    for cohort in ("NHANES", "KNHANES"):
        for outcome in ("cvd_harmonized_3item", "lab_suggestive_ckd"):
            sub = dca[(dca["cohort"] == cohort) & (dca["outcome"] == outcome)]
            plt.figure(figsize=(6, 4))
            plt.plot(sub["threshold"], sub["net_benefit"], label="model")
            plt.axhline(0, color="gray", linestyle="--")
            plt.xlabel("Threshold probability")
            plt.ylabel("Net benefit")
            plt.title(f"{cohort} {outcome}")
            plt.tight_layout()
            plt.savefig(OUT_DCA / f"dca_{cohort.lower()}_{outcome}.png", dpi=120)
            plt.close()
    print(f"Wrote {OUT_DCA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
