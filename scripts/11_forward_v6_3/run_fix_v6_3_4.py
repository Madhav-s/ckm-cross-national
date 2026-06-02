"""Fix v6.3.4 — design-adjusted confidence intervals for NHANES QWK."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_3 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_3 import guard_verdict  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4_ECG,
    bootstrap_qwk_ci,
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
)
from paths_v6_3 import N_BOOT, OUT_INTERNAL  # noqa: E402
from psu_bootstrap_v6_3 import design_adjusted_qwk_ci, psu_bootstrap_qwk  # noqa: E402
from seeds_v6_3 import load_seeds_v6_3  # noqa: E402

PSU_BOOTSTRAP_PY = Path(__file__).resolve().parent / "psu_bootstrap_v6_3.py"
COMPARISON_CSV = OUT_INTERNAL / "bootstrap_qwk_comparison.csv"
MIN_BOOT = 500


def main() -> int:
    print("Fix v6.3.4 — DESIGN-ADJUSTED CONFIDENCE INTERVALS FOR QWK")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"psu_bootstrap_v6_3.py SHA-256: {file_sha256(PSU_BOOTSTRAP_PY)}")

    seeds = load_seeds_v6_3()
    cfg = load_tuned_config()
    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)

    art = fit_ensemble(
        df,
        train_idx,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=np.asarray(cfg["thresholds"], dtype=float),
        label_col=LABEL_4_ECG,
    )
    pred, cum = predict_ensemble(art, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4_ECG].astype(int).to_numpy()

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

    adj = design_adjusted_qwk_ci(qwk_point, iid_lo, iid_hi, psu_lo, psu_hi)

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
                "deff": np.nan,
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
                "deff": np.nan,
            },
            {
                "cohort": "NHANES",
                "evaluation": "internal",
                "model": "ensemble_xgb_lgb",
                "metric": "qwk",
                "point": qwk_point,
                "ci_lower": adj["ci_lower"],
                "ci_upper": adj["ci_upper"],
                "bootstrap_method": "design_adjusted",
                "n_boot": N_BOOT,
                "n_boot_success": n_success,
                "n_test": len(y_te),
                "n_psu": n_psu,
                "deff": adj["deff"],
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
            f"NHANES test has only {n_psu} unique PSUs — DEFF and PSU bootstrap are coarse."
        )
    width_iid = iid_hi - iid_lo
    width_psu = psu_hi - psu_lo if pd.notna(psu_hi) else np.nan
    width_adj = adj["ci_upper"] - adj["ci_lower"]
    surprises.append(
        f"DEFF={adj['deff']:.3f}; CI widths i.i.d.={width_iid:.4f}, "
        f"PSU={width_psu:.4f}, design-adjusted={width_adj:.4f}"
    )

    gate_pass = n_success >= MIN_BOOT if n_psu >= 2 else False
    gate_detail = (
        f"QWK={qwk_point:.4f}; i.i.d. [{iid_lo:.4f}, {iid_hi:.4f}]; "
        f"PSU [{psu_lo:.4f}, {psu_hi:.4f}]; "
        f"design-adjusted [{adj['ci_lower']:.4f}, {adj['ci_upper']:.4f}]; DEFF={adj['deff']:.3f}"
    )

    print("\nBootstrap comparison (i.i.d. / PSU / design-adjusted):")
    print(comparison.to_string(index=False))
    print_checkpoint("v6.3.4", touched, hb, ha, comparison, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
