"""Shared utilities for forward_v3 audit (v3.4-comparable seeds and stack)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from eval_v3 import evaluate_predictions  # noqa: E402
from hash_guard import assert_unchanged  # noqa: E402
from labels_v3 import attach_labels, load_feature_sets_v3_2  # noqa: E402
from ordinal_decode_v3 import distance_weights, tune_thresholds_oof  # noqa: E402
from ordinal_models_v3 import decode_cumulative, predict_xgb_cumulative  # noqa: E402
from paths import HASH_BASELINE, OOF_THRESHOLDS_V34, OUT_AUDIT, OUT_AUDIT_TABLES  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from seeds import load_forward_v2_seeds  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
from derived_variables import (  # noqa: E402
    kdigo_albuminuria_category,
    kdigo_category,
    kdigo_egfr_category,
)

V34_ALPHA = 0.5
BASELINE_NHANES_QWK = 0.5407278758428592

KDIGO_VERY_HIGH_CELLS = {
    ("G4", "A1"), ("G4", "A2"), ("G4", "A3"),
    ("G5", "A1"), ("G5", "A2"), ("G5", "A3"),
    ("G3b", "A3"),
    ("G3a", "A3"),
}


def ensure_audit_dirs() -> None:
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_TABLES.mkdir(parents=True, exist_ok=True)


def log_verified_seeds() -> dict:
    seeds = load_forward_v2_seeds()
    row = {
        "nhanes_ordinal_split_seed": seeds["nhanes_ordinal_split_seed"],
        "knhanes_ordinal_split_seed": seeds["knhanes_ordinal_split_seed"],
        "bootstrap_seed": seeds["bootstrap_seed"],
        "ordinal_model_seed": seeds["ordinal_model_seed"],
    }
    (OUT_AUDIT / "verified_seeds.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return seeds


def frozen_hash_gate(step: str) -> tuple[bool, pd.DataFrame | None]:
    ok, changed = assert_unchanged(HASH_BASELINE)
    status = "PASS" if ok else "FAIL"
    (OUT_AUDIT / f"hash_gate_{step}.txt").write_text(
        f"step={step}\nfrozen_outputs={status}\n",
        encoding="utf-8",
    )
    if changed is not None and len(changed):
        changed.to_csv(OUT_AUDIT / f"hash_gate_{step}_diff.csv", index=False)
    return ok, changed


def load_oof_thresholds() -> np.ndarray:
    data = json.loads(OOF_THRESHOLDS_V34.read_text(encoding="utf-8"))
    return np.asarray(data["thresholds"], dtype=float)


def prepare_analytic_cohort(cohort: str) -> pd.DataFrame:
    sub = attach_labels(load_cohort(cohort))
    return sub[sub["ckm_stage_orig"].notna()].reset_index(drop=True)


def v34_feature_list() -> list[str]:
    return load_feature_sets_v3_2()["harmonized_26_with_prevent"]


def fit_v34(
    sub: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
    alpha: float = V34_ALPHA,
    tune_thr: bool = False,
) -> dict:
    """Train v3.4 XGB + optional OOF threshold tuning on train only."""
    feats = features or v34_feature_list()
    prep = FeaturePreparer(feats).fit(sub.iloc[train_idx])
    X_tr = prep.transform(sub.iloc[train_idx])
    y_tr = sub.iloc[train_idx]["ckm_stage_option_b"].astype(int).to_numpy()
    sw = distance_weights(y_tr, alpha=alpha)
    model = build_xgb_classifier(num_class=5)
    model.fit(X_tr, y_tr, sample_weight=sw)
    thresholds = load_oof_thresholds()
    if tune_thr:
        thresholds, _ = tune_thresholds_oof(X_tr, y_tr, sample_weight=sw, num_class=5)
    return {
        "prep": prep,
        "model": model,
        "thresholds": thresholds,
        "features": feats,
        "alpha": alpha,
    }


def predict_v34(artifact: dict, sub: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = artifact["prep"].transform(sub.iloc[idx])
    proba = artifact["model"].predict_proba(X)
    pred, cum, _ = decode_cumulative(proba, thresholds=artifact["thresholds"])
    return pred, proba


def eval_cohort_v34(
    cohort: str,
    *,
    features: list[str] | None = None,
    alpha: float = V34_ALPHA,
    thresholds: np.ndarray | None = None,
    tune_thr_on_train: bool = False,
) -> dict:
    sub = prepare_analytic_cohort(cohort)
    train_idx, test_idx = load_v2_split(cohort)
    art = fit_v34(sub, train_idx, features=features, alpha=alpha, tune_thr=tune_thr_on_train)
    if thresholds is not None:
        art["thresholds"] = np.asarray(thresholds, dtype=float)
    pred, _ = predict_v34(art, sub, test_idx)
    y_te = sub.iloc[test_idx]["ckm_stage_option_b"].astype(int).to_numpy()
    return evaluate_predictions(y_te, pred, cohort=cohort, label="v34_audit")


def write_checkpoint(step: str, findings: list[str], metrics: dict, gate: str) -> None:
    lines = [
        f"# Checkpoint: {step}",
        "",
        "## Key findings",
    ]
    for f in findings:
        lines.append(f"- {f}")
    lines.append("")
    lines.append("## Metrics")
    for k, v in metrics.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append(f"## Gate: {gate}")
    lines.append("")
    lines.append("Ready to continue? (await user CONTINUE in staged mode; full run proceeds automatically)")
    (OUT_AUDIT / f"checkpoint_{step}.md").write_text("\n".join(lines), encoding="utf-8")


def attach_kdigo_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    egfr = pd.to_numeric(out["egfr_ckd_epi_2021"], errors="coerce")
    uacr = pd.to_numeric(out["uacr"], errors="coerce")
    out["egfr_stage"] = [kdigo_egfr_category(e) if pd.notna(e) else None for e in egfr]
    out["albuminuria_stage"] = [kdigo_albuminuria_category(u) if pd.notna(u) else None for u in uacr]
    out["kdigo_category"] = [
        kdigo_category(e, u) if pd.notna(e) and pd.notna(u) else None
        for e, u in zip(egfr, uacr)
    ]
    return out
