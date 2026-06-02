"""Cross-national transport: train source cohort, evaluate on target (logistic, harmonized CVD + ordinal stage)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from metrics_v2 import binary_metrics, ordinal_metrics, youden_threshold  # noqa: E402
from paths import OUT_METRICS, OUT_TRANSPORT
from prep_features import FeaturePreparer, load_set_b_v2  # noqa: E402
from run_binary_secondary import features_for_outcome  # noqa: E402


def _split_indices(df: pd.DataFrame, cohort: str, path_root: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path_root / f"split_{cohort.lower()}_ordinal.npz")
    return z["train_idx"], z["test_idx"]


def main() -> int:
    from paths import OUT_SPLITS, ROOT as PROOT

    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    nhanes = load_cohort("NHANES").reset_index(drop=True)
    knhanes = load_cohort("KNHANES").reset_index(drop=True)
    base = load_set_b_v2()
    rows = []

    scenarios = [
        ("NHANES", "KNHANES", nhanes, knhanes),
        ("KNHANES", "NHANES", knhanes, nhanes),
    ]
    for src, tgt, df_src, df_tgt in scenarios:
        tr_idx, te_idx_src = _split_indices(df_src, src, OUT_SPLITS)
        _, te_idx_tgt = _split_indices(df_tgt, tgt, OUT_SPLITS)

        for outcome in ("cvd_harmonized_3item", "lab_suggestive_ckd"):
            feats = features_for_outcome(base, outcome)
            y_src = df_src[outcome].astype(int).to_numpy()
            y_tgt = df_tgt[outcome].astype(int).to_numpy()
            prep = FeaturePreparer(feats).fit(df_src.iloc[tr_idx])
            X_tr = prep.transform(df_src.iloc[tr_idx])
            X_te_src = prep.transform(df_src.iloc[te_idx_src])
            X_te_tgt = prep.transform(df_tgt.iloc[te_idx_tgt])
            lr = LogisticRegression(max_iter=2000, C=1.0)
            lr.fit(X_tr, y_src[tr_idx])
            prob_src_te = lr.predict_proba(X_te_src)[:, 1]
            prob_tgt_te = lr.predict_proba(X_te_tgt)[:, 1]
            thr = youden_threshold(y_src[tr_idx], lr.predict_proba(X_tr)[:, 1])
            internal = binary_metrics(y_src[te_idx_src], prob_src_te, threshold=thr)
            transport = binary_metrics(y_tgt[te_idx_tgt], prob_tgt_te, threshold=thr)
            rows.append(
                {
                    "source": src,
                    "target": tgt,
                    "outcome": outcome,
                    "auroc_internal": internal["auroc"],
                    "auroc_transport": transport["auroc"],
                    "delta_auroc": transport["auroc"] - internal["auroc"],
                    "auprc_transport": transport["auprc"],
                    "prevalence_target": transport["prevalence"],
                }
            )

        # Ordinal transport: multiclass LR
        feats = base
        y_tr = df_src.loc[df_src["ckm_stage"].notna()].reset_index(drop=True)
        tr_idx, _ = _split_indices(y_tr, src, OUT_SPLITS)
        sub_tgt = df_tgt[df_tgt["ckm_stage"].notna()].reset_index(drop=True)
        _, te_idx = _split_indices(sub_tgt, tgt, OUT_SPLITS)
        prep_o = FeaturePreparer(feats).fit(y_tr.iloc[tr_idx])
        lr_o = LogisticRegression(max_iter=5000, solver="lbfgs")
        lr_o.fit(prep_o.transform(y_tr.iloc[tr_idx]), y_tr.iloc[tr_idx]["ckm_stage"].astype(int))
        pred = lr_o.predict(prep_o.transform(sub_tgt.iloc[te_idx]))
        met = ordinal_metrics(
            sub_tgt.iloc[te_idx]["ckm_stage"].astype(int).to_numpy(), pred
        )
        met.update({"source": src, "target": tgt, "outcome": "ckm_stage"})
        rows.append(met)

    pd.DataFrame(rows).to_csv(OUT_TRANSPORT / "transport_metrics_v2.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
