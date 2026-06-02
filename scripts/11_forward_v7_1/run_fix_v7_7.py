"""Fix v7.7 — survey-design hardening (nested impute, PSU holdout, design CI doc)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_3"))

from checkpoint_v7_1 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7_1 import ensure_baseline_guard, guard_verdict  # noqa: E402
from nested_tuning_v7_1 import (  # noqa: E402
    run_imputer_sensitivity,
    run_psu_holdout,
    write_design_ci_method,
)
from ordinal_v6_3 import load_analytic  # noqa: E402
from paths_v7_1 import (  # noqa: E402
    DESIGN_CI_MD,
    IMPUTER_AUDIT_JSON,
    OUT_SURVEY,
    PREDICTIONS_PARQUET,
    PSU_HOLDOUT_CSV,
    QWK_GATE_TOLERANCE,
    TUNED_CONFIG_NESTED,
    TUNED_CONFIG_V6_3,
    V6_3_BASELINE_QWK,
)

TUNING_V6_3 = Path(__file__).resolve().parents[1] / "11_forward_v6_3" / "tuning_v6_3.py"
ORDINAL_V6_3 = Path(__file__).resolve().parents[1] / "11_forward_v6_3" / "ordinal_v6_3.py"


def main() -> int:
    print("Fix v7.7 — SURVEY-DESIGN HARDENING")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"\nREAD-BEFORE-WRITE source hashes:")
    print(f"  tuning_v6_3.py: {file_sha256(TUNING_V6_3)}")
    print(f"  ordinal_v6_3.py: {file_sha256(ORDINAL_V6_3)}")

    ensure_baseline_guard()
    OUT_SURVEY.mkdir(parents=True, exist_ok=True)

    touched = [
        IMPUTER_AUDIT_JSON,
        TUNED_CONFIG_NESTED,
        PREDICTIONS_PARQUET,
        PSU_HOLDOUT_CSV,
        DESIGN_CI_MD,
    ]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    frozen_cfg = json.loads(TUNED_CONFIG_V6_3.read_text(encoding="utf-8"))
    audit, pred_df, qwk_base, qwk_corr, _ = run_imputer_sensitivity(frozen_cfg)

    nested_cfg = {
        "alpha": audit["nested_oof_tune"]["alpha"],
        "thresholds": audit["nested_oof_tune"]["thresholds"],
        "oof_qwk": audit["nested_oof_tune"]["oof_qwk"],
        "features": frozen_cfg["features"],
        "num_class": frozen_cfg["num_class"],
        "label_col": frozen_cfg["label_col"],
        "note": "nested impute OOF; v7_1 only — v6.3 tuned_config unchanged",
    }
    IMPUTER_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    TUNED_CONFIG_NESTED.write_text(json.dumps(nested_cfg, indent=2), encoding="utf-8")
    pred_df.to_parquet(PREDICTIONS_PARQUET, index=False)

    nhanes = load_analytic("NHANES")
    psu_df = run_psu_holdout(nhanes)
    psu_df.to_csv(PSU_HOLDOUT_CSV, index=False)
    write_design_ci_method(DESIGN_CI_MD, psu_df, audit)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    primary_qwk = audit["primary_test_qwk"]
    gate_pass = abs(primary_qwk - V6_3_BASELINE_QWK) < QWK_GATE_TOLERANCE
    mean_psu = float(psu_df.loc[psu_df["held_out_psu"] == "mean", "qwk"].iloc[0])
    gate_detail = (
        f"primary_qwk={primary_qwk:.4f} vs {V6_3_BASELINE_QWK} (|delta|={abs(primary_qwk - V6_3_BASELINE_QWK):.4f}); "
        f"config={audit['primary_config']}; psu_holdout_mean={mean_psu:.4f}"
    )

    metrics_df = pd.DataFrame(
        [
            {"metric": "test_qwk_baseline", "value": qwk_base},
            {"metric": "test_qwk_nested", "value": qwk_corr},
            {"metric": "primary_test_qwk", "value": primary_qwk},
            {"metric": "psu_holdout_mean_qwk", "value": mean_psu},
        ]
    )
    surprises = [
        f"Nested impute OOF QWK={audit['nested_oof_tune']['oof_qwk']:.4f} vs leaked={audit['leaked_oof_tune']['oof_qwk']:.4f}",
        f"PSU 3 has n=143 — holdout fold is small",
    ]

    print_checkpoint("v7.7", touched, hb, ha, metrics_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
