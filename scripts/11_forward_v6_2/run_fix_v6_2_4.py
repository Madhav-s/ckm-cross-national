"""Fix v6.2.4 — design-aware PSU bootstrap CI for NHANES ordinal QWK (H14)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from checkpoint_v6_2 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_2 import guard_verdict  # noqa: E402
from ordinal_v6_2 import (  # noqa: E402
    LABEL_4,
    bootstrap_qwk_ci,
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
)
from paths_v6_2 import N_BOOT, OUT_INTERNAL  # noqa: E402
from psu_bootstrap_v6_2 import psu_bootstrap_qwk  # noqa: E402
from seeds_v6_2 import load_seeds_v6_2  # noqa: E402

PSU_BOOTSTRAP_PY = Path(__file__).resolve().parent / "psu_bootstrap_v6_2.py"
COMPARISON_CSV = OUT_INTERNAL / "bootstrap_qwk_comparison.csv"
MIN_BOOT = 500


def main() -> int:
    print("Fix v6.2.4 — PSU BOOTSTRAP CI FOR NHANES ORDINAL QWK")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"psu_bootstrap_v6_2.py SHA-256: {file_sha256(PSU_BOOTSTRAP_PY)}")

    seeds = load_seeds_v6_2()
    cfg = load_tuned_config()
    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)

    art = fit_ensemble(
        df,
        train_idx,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=cfg["thresholds"],
    )
    pred, cum = predict_ensemble(art, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()

    row = eval_ordinal_row(
        y_te, pred, cum, cohort="NHANES", evaluation="internal", model_kind="ensemble_xgb_lgb"
    )
    qwk_point = float(row["qwk"])

    _, iid_lo, iid_hi = bootstrap_qwk_ci(y_te, pred, n_boot=N_BOOT)
    psu = pd.to_numeric(df.iloc[test_idx]["SDMVPSU"], errors="coerce").reset_index(drop=True)
    n_psu = int(psu.dropna().nunique())
    n_boot = N_BOOT if n_psu >= 2 else 0
    if n_psu < 2:
        psu_lo, psu_hi, n_success = np.nan, np.nan, 0
    else:
        _, psu_lo, psu_hi, n_success = psu_bootstrap_qwk(
            y_te, pred, psu, n_boot=n_boot, seed=seeds["bootstrap_seed"]
        )

    comparison = pd.DataFrame(
        [
            {
                "cohort": "NHANES",
                "evaluation": "internal",
                "model": "ensemble_xgb_lgb",
                "metric": "qwk",
                "point": qwk_point,
                "ci_lower": iid_lo,
                "ci_upper": iid_hi,
                "bootstrap_method": "iid",
                "n_boot": N_BOOT,
                "n_boot_success": N_BOOT,
                "n_test": len(y_te),
                "n_psu": n_psu,
            },
            {
                "cohort": "NHANES",
                "evaluation": "internal",
                "model": "ensemble_xgb_lgb",
                "metric": "qwk",
                "point": qwk_point,
                "ci_lower": psu_lo,
                "ci_upper": psu_hi,
                "bootstrap_method": "psu",
                "n_boot": n_boot,
                "n_boot_success": n_success,
                "n_test": len(y_te),
                "n_psu": n_psu,
            },
        ]
    )

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    touched = [COMPARISON_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    comparison.to_csv(COMPARISON_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    surprises = []
    if n_psu <= 5:
        surprises.append(
            f"NHANES analytic cohort has only {n_psu} unique PSUs — PSU bootstrap is coarse "
            "but design-aware."
        )
    width_iid = iid_hi - iid_lo if pd.notna(iid_hi) and pd.notna(iid_lo) else np.nan
    width_psu = psu_hi - psu_lo if pd.notna(psu_hi) and pd.notna(psu_lo) else np.nan
    if pd.notna(width_iid) and pd.notna(width_psu) and width_psu > width_iid:
        surprises.append(
            f"PSU CI width ({width_psu:.4f}) > i.i.d. width ({width_iid:.4f}) — "
            "i.i.d. may be anti-conservative."
        )

    gate_pass = n_success >= MIN_BOOT if n_psu >= 2 else False
    gate_detail = (
        f"QWK={qwk_point:.4f}; i.i.d. CI [{iid_lo:.4f}, {iid_hi:.4f}]; "
        f"PSU CI [{psu_lo:.4f}, {psu_hi:.4f}] (n_psu={n_psu}, n_boot_success={n_success})"
    )

    print("\nBootstrap comparison:")
    print(comparison.to_string(index=False))
    print_checkpoint("v6.2.4", touched, hb, ha, comparison, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
