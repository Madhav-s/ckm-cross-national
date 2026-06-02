"""Fix v6.2.0 — CRITICAL FIX C2: MetS glucose component + re-evaluate NHANES internal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_1"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from split_io import load_v2_split  # noqa: E402

from checkpoint_v6_2 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from derived_features_v6_1 import compute_mets_component_count as compute_mets_old  # noqa: E402
from derived_features_v6_2 import enrich_v6_frame, verify_ratio_columns  # noqa: E402
from hash_guard_v6_2 import ensure_baseline_guard, guard_verdict  # noqa: E402
from ordinal_v6_2 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    fit_tuned_xgb,
    load_analytic,
    predict_cumulative,
    predict_ensemble,
    save_tuned_config,
)
from paths_v6_2 import (  # noqa: E402
    KNHANES_V6,
    KNHANES_V6_2,
    LABEL_4,
    NHANES_V6,
    NHANES_V6_2,
    OUT_AUDIT,
    OUT_INTERNAL,
    OUT_PROCESSED,
    V6_1_BASELINE_QWK,
    V6_1_GATE_QWK,
    V6_1_TUNED_CONFIG,
)

SOURCE_DERIVED = Path(__file__).resolve().parents[1] / "11_forward_v6_1" / "derived_features_v6_1.py"
METS_DIST_CSV = OUT_AUDIT / "mets_component_count_train_distribution.csv"
LOCKED_METRICS_CSV = OUT_INTERNAL / "locked_v6_1_config_metrics.csv"
TUNED_METRICS_CSV = OUT_INTERNAL / "tuned_metrics.csv"


def _distribution_summary(series: pd.Series) -> dict:
    s = series.dropna()
    return {
        "mean": float(s.mean()),
        "q25": float(s.quantile(0.25)),
        "q50": float(s.quantile(0.50)),
        "q75": float(s.quantile(0.75)),
    }


def main() -> int:
    print("Fix v6.2.0 — CRITICAL FIX C2: MetS glucose component")
    ensure_baseline_guard()
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    src_hash = file_sha256(SOURCE_DERIVED)
    print(f"\nSource copy target SHA-256 (derived_features_v6_1.py): {src_hash}")
    dst_hash_before = file_sha256(Path(__file__).resolve().parent / "derived_features_v6_2.py")
    print(f"derived_features_v6_2.py SHA-256 (pre-run, on disk): {dst_hash_before}")

    v61_cfg = json.loads(V6_1_TUNED_CONFIG.read_text(encoding="utf-8"))
    locked_alpha = float(v61_cfg["alpha"])
    locked_thresholds = np.asarray(v61_cfg["thresholds"], dtype=float)
    print(f"\nv6.1 locked config (read-only): alpha={locked_alpha}, thresholds={locked_thresholds.tolist()}")

    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)

    touched = [
        NHANES_V6_2,
        KNHANES_V6_2,
        METS_DIST_CSV,
        LOCKED_METRICS_CSV,
        TUNED_METRICS_CSV,
        OUT_INTERNAL / "tuned_config.json",
    ]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    # Enriched v6.2 processed parquets from read-only v6 source
    for cohort, src, dst in (
        ("NHANES", NHANES_V6, NHANES_V6_2),
        ("KNHANES", KNHANES_V6, KNHANES_V6_2),
    ):
        df = pd.read_parquet(src)
        for msg in verify_ratio_columns(df):
            print(f"  note {cohort}: {msg}")
        enriched = enrich_v6_frame(df, cohort)
        enriched.to_parquet(dst, index=False)
        print(f"{cohort}: wrote {dst} (n={len(enriched)})")

    # Before/after mets_component_count on NHANES train
    nhanes = pd.read_parquet(NHANES_V6)
    train_idx, _ = load_v2_split("NHANES")
    train_df = nhanes.iloc[train_idx].reset_index(drop=True)
    old_count, _ = compute_mets_old(train_df, "NHANES")
    new_count = enrich_v6_frame(train_df, "NHANES")["mets_component_count"]

    dist_rows = []
    for label, ser in (("before_c2_buggy", old_count), ("after_c2_fixed", new_count)):
        stats = _distribution_summary(ser)
        stats.update({"version": label, "n_train": len(train_df)})
        dist_rows.append(stats)
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(METS_DIST_CSV, index=False)

    n_increased = int((new_count > old_count).sum())
    print("\nmets_component_count on NHANES train (before C2 bug vs after fix):")
    print(dist_df.to_string(index=False))
    print(f"Participants with increased component count: {n_increased} / {len(train_df)}")

    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    surprises = [f"Train rows with mets_component_count increase: {n_increased}"]

    metric_rows = []

    # Locked v6.1 alpha/thresholds on corrected features
    xgb_locked = fit_tuned_xgb(
        df, train_idx, tune=False, alpha=locked_alpha, thresholds=locked_thresholds
    )
    pred_xgb, cum_xgb, _ = predict_cumulative(xgb_locked, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()
    row_xgb = eval_ordinal_row(
        y_te, pred_xgb, cum_xgb, cohort="NHANES", evaluation="internal_locked_v61", model_kind="xgboost_tuned"
    )
    row_xgb["config"] = "locked_v6_1"
    metric_rows.append(row_xgb)

    ens_locked = fit_ensemble(
        df, train_idx, tune=False, alpha=locked_alpha, thresholds=locked_thresholds
    )
    pred_ens, cum_ens = predict_ensemble(ens_locked, df, test_idx)
    row_ens = eval_ordinal_row(
        y_te,
        pred_ens,
        cum_ens,
        cohort="NHANES",
        evaluation="internal_locked_v61",
        model_kind="ensemble_xgb_lgb",
    )
    row_ens["config"] = "locked_v6_1"
    metric_rows.append(row_ens)

    locked_df = pd.DataFrame(metric_rows)
    locked_df.to_csv(LOCKED_METRICS_CSV, index=False)

    qwk_locked_ens = float(row_ens["qwk"])
    if qwk_locked_ens < V6_1_BASELINE_QWK:
        print(
            f"\nSTOP: Locked-config ensemble QWK={qwk_locked_ens:.4f} < v6.1 baseline {V6_1_BASELINE_QWK}"
        )
        ha = {str(p): hash_file_before_write(p) for p in touched}
        print_checkpoint(
            "v6.2.0",
            touched,
            hb,
            ha,
            locked_df[["config", "model", "qwk", "qwk_ci_lower", "qwk_ci_upper"]],
            False,
            f"Locked ensemble QWK={qwk_locked_ens:.4f} below v6.1 baseline {V6_1_BASELINE_QWK}",
            surprises,
        )
        return 1

    # Joint alpha + threshold OOF tuning (same grid as v6.1)
    print("\nRe-running joint alpha+threshold OOF tuning on corrected MetS features...")
    xgb_tuned = fit_tuned_xgb(df, train_idx, tune=True)
    save_tuned_config(xgb_tuned)
    ens_tuned = fit_ensemble(
        df,
        train_idx,
        tune=False,
        alpha=xgb_tuned["alpha"],
        thresholds=xgb_tuned["thresholds"],
    )

    pred_t, cum_t = predict_ensemble(ens_tuned, df, test_idx)
    row_t = eval_ordinal_row(
        y_te, pred_t, cum_t, cohort="NHANES", evaluation="internal_tuned", model_kind="ensemble_xgb_lgb"
    )
    row_t["config"] = "v6_2_tuned"
    row_t["alpha"] = xgb_tuned["alpha"]
    row_t["thresholds"] = str(xgb_tuned["thresholds"].tolist())
    row_t["oof_qwk"] = xgb_tuned["oof_qwk"]

    pred_xgb_t, cum_xgb_t, _ = predict_cumulative(xgb_tuned, df, test_idx)
    row_xgb_t = eval_ordinal_row(
        y_te, pred_xgb_t, cum_xgb_t, cohort="NHANES", evaluation="internal_tuned", model_kind="xgboost_tuned"
    )
    row_xgb_t["config"] = "v6_2_tuned"
    row_xgb_t["alpha"] = xgb_tuned["alpha"]
    row_xgb_t["thresholds"] = str(xgb_tuned["thresholds"].tolist())
    row_xgb_t["oof_qwk"] = xgb_tuned["oof_qwk"]

    tuned_df = pd.DataFrame([row_xgb_t, row_t])
    tuned_df.to_csv(TUNED_METRICS_CSV, index=False)

    qwk_tuned_ens = float(row_t["qwk"])
    gate_pass = qwk_tuned_ens >= V6_1_GATE_QWK and qwk_tuned_ens >= V6_1_BASELINE_QWK
    gate_detail = (
        f"Tuned ensemble QWK={qwk_tuned_ens:.4f} (gate >= {V6_1_GATE_QWK}, "
        f"v6.1 baseline >= {V6_1_BASELINE_QWK}); locked ensemble QWK={qwk_locked_ens:.4f}"
    )

    summary = pd.concat(
        [
            locked_df[["config", "model", "qwk", "qwk_ci_lower", "qwk_ci_upper"]],
            tuned_df[["config", "model", "qwk", "qwk_ci_lower", "qwk_ci_upper", "alpha", "oof_qwk"]],
        ],
        ignore_index=True,
    )

    ha = {str(p): hash_file_before_write(p) for p in touched}
    dst_hash_after = file_sha256(Path(__file__).resolve().parent / "derived_features_v6_2.py")
    print(f"\nderived_features_v6_2.py SHA-256 (after write): {dst_hash_after}")

    print_checkpoint("v6.2.0", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
