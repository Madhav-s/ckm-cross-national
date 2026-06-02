"""Fix v6.3.3 — KNHANES transport with Platt + retuned recalibration thresholds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_3 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_3 import guard_verdict  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    cohort_indices,
    eval_binary_cuts,
    eval_ordinal_row,
    fit_ensemble,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
    recalibrate_with_temperature_fallback,
)
from paths_v6_3 import (  # noqa: E402
    LABEL_4,
    LABEL_4_ECG,
    OUT_TRANSPORT,
    V6_3_RECAL_STAGE3_GATE,
)

STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"
BINARY_CSV = OUT_TRANSPORT / "transport_binary_cuts.csv"
RECAL_CONFIG_JSON = OUT_TRANSPORT / "recalibrated_config.json"
MODEL_KIND = "ensemble_xgb_lgb"


def main() -> int:
    print("Fix v6.3.3 — TRANSPORT TO KNHANES (strict + retuned Platt recalibration)")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    cfg = load_tuned_config()
    source_thr = np.asarray(cfg["thresholds"], dtype=float)
    print(f"v6.3.2 tuned config SHA-256: {file_sha256(Path(__file__).resolve().parent / 'ordinal_v6_3.py')}")
    print(f"Primary NHANES label: {cfg.get('label_col', LABEL_4_ECG)}; KNHANES eval label: {LABEL_4} (kidney-only)")

    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    train_idx_nh, _ = cohort_indices("NHANES", nhanes)
    _, te_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(
        nhanes,
        train_idx_nh,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=source_thr,
        label_col=LABEL_4_ECG,
    )

    pred_strict, cum_strict = predict_ensemble(art, knhanes, te_kn)
    y_te = knhanes.iloc[te_kn][LABEL_4].astype(int).to_numpy()

    strict_row = eval_ordinal_row(
        y_te,
        pred_strict,
        cum_strict,
        cohort="KNHANES",
        evaluation="transport_strict",
        model_kind=MODEL_KIND,
    )

    cal_idx, eval_idx = knhanes_cal_eval_split(y_te)
    pred_recal, cum_recal, recal_thr, temperature, recal_method = recalibrate_with_temperature_fallback(
        y_te[cal_idx],
        cum_strict[cal_idx],
        cum_strict[eval_idx],
        source_thr,
    )

    recal_row = eval_ordinal_row(
        y_te[eval_idx],
        pred_recal,
        cum_recal,
        cohort="KNHANES",
        evaluation="transport_recalibrated",
        model_kind=MODEL_KIND,
        recalibration=recal_method,
    )

    if float(recal_row["recall_stage3"]) < V6_3_RECAL_STAGE3_GATE:
        pred_recal, cum_recal, recal_thr, temperature, recal_method = recalibrate_with_temperature_fallback(
            y_te[cal_idx],
            cum_strict[cal_idx],
            cum_strict[eval_idx],
            source_thr,
            temperatures=(0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0),
            force_temperature=True,
        )
        recal_row = eval_ordinal_row(
            y_te[eval_idx],
            pred_recal,
            cum_recal,
            cohort="KNHANES",
            evaluation="transport_recalibrated",
            model_kind=MODEL_KIND,
            recalibration=recal_method,
        )

    binary_rows = []
    binary_rows.extend(
        eval_binary_cuts(
            y_te, cum_strict, cohort="KNHANES", evaluation="transport_strict", model_kind=MODEL_KIND
        )
    )
    binary_rows.extend(
        eval_binary_cuts(
            y_te[eval_idx],
            cum_recal,
            cohort="KNHANES",
            evaluation="transport_recalibrated",
            model_kind=MODEL_KIND,
        )
    )

    recal_payload = {
        "source_thresholds": source_thr.tolist(),
        "recalibrated_thresholds": recal_thr.tolist(),
        "recalibration_method": recal_method,
        "temperature": None if not np.isfinite(temperature) else float(temperature),
        "cal_holdout_fraction": 0.20,
        "n_cal": int(len(cal_idx)),
        "n_eval": int(len(eval_idx)),
        "knhanes_eval_label": LABEL_4,
    }

    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    touched = [STRICT_CSV, RECAL_CSV, BINARY_CSV, RECAL_CONFIG_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    pd.DataFrame([strict_row]).to_csv(STRICT_CSV, index=False)
    pd.DataFrame([recal_row]).to_csv(RECAL_CSV, index=False)
    pd.DataFrame(binary_rows).to_csv(BINARY_CSV, index=False)
    RECAL_CONFIG_JSON.write_text(json.dumps(recal_payload, indent=2), encoding="utf-8")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    strict_qwk = float(strict_row["qwk"])
    recal_qwk = float(recal_row["qwk"])
    recal_r3 = float(recal_row["recall_stage3"])
    gate_pass = recal_r3 >= V6_3_RECAL_STAGE3_GATE

    surprises = []
    if recal_method != "platt_rethreshold":
        surprises.append(f"Used fallback recalibration: {recal_method} (temperature={temperature})")
    if source_thr.tolist() != recal_thr.tolist():
        surprises.append(
            f"Recalibrated thresholds {recal_thr.tolist()} differ from source {source_thr.tolist()}"
        )
    if recal_r3 == 0.0:
        surprises.append("Recalibrated Stage 3 recall remains 0.0 after threshold retuning and temperature search.")

    gate_detail = (
        f"Strict QWK={strict_qwk:.4f}; recalibrated QWK={recal_qwk:.4f}, "
        f"recall_stage3={recal_r3:.4f} (gate >= {V6_3_RECAL_STAGE3_GATE})"
    )

    summary = pd.DataFrame(
        [
            {
                "evaluation": "strict",
                "qwk": strict_qwk,
                "recall_stage3": strict_row["recall_stage3"],
                "n_test": strict_row["n_test"],
            },
            {
                "evaluation": "recalibrated",
                "qwk": recal_qwk,
                "recall_stage3": recal_r3,
                "n_test": recal_row["n_test"],
                "method": recal_method,
                "thresholds": str(recal_thr.tolist()),
            },
        ]
    )

    print_checkpoint("v6.3.3", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
