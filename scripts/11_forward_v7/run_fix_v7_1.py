"""Fix v7.1 — diabetic-subgroup recalibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from diabetic_recal_v7 import diabetes_stage_distribution, diabetic_platt_recal  # noqa: E402
from hash_guard_v7 import guard_verdict  # noqa: E402
from ordinal_v6_3 import cohort_indices, load_analytic  # noqa: E402
from paths_v7 import OUT_RECALIBRATION, V6_3_BASELINE_QWK  # noqa: E402

DIST_CSV = OUT_RECALIBRATION / "diabetes_stage_distribution.csv"
METRICS_CSV = OUT_RECALIBRATION / "diabetic_recal_metrics.csv"
CONFIG_JSON = OUT_RECALIBRATION / "diabetic_recal_config.json"
MIN_DIABETIC_CAL = 30


def main() -> int:
    print("Fix v7.1 — DIABETIC-SUBGROUP RECALIBRATION")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_RECALIBRATION.mkdir(parents=True, exist_ok=True)
    touched = [DIST_CSV, METRICS_CSV, CONFIG_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    nhanes = load_analytic("NHANES")
    dist_df = diabetes_stage_distribution(nhanes)
    dist_df.to_csv(DIST_CSV, index=False)

    _, test_idx = cohort_indices("NHANES", nhanes)
    metrics_df, config = diabetic_platt_recal(nhanes, test_idx)
    metrics_df.to_csv(METRICS_CSV, index=False)
    CONFIG_JSON.write_text(json.dumps(config, indent=2), encoding="utf-8")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    overall_after = float(
        metrics_df.loc[metrics_df["slice"] == "overall_test_after", "qwk"].iloc[0]
    )
    gate_pass = len(metrics_df) >= 4 and config["n_cal"] >= MIN_DIABETIC_CAL
    gate_detail = (
        f"outputs complete; n_cal={config['n_cal']}; "
        f"overall_qwk_after={overall_after:.4f} vs baseline {V6_3_BASELINE_QWK}; "
        f"|delta|={abs(overall_after - V6_3_BASELINE_QWK):.4f}"
    )
    surprises = [
        f"Diabetic-only recal applied to eval slice only; "
        f"overall QWK change={overall_after - V6_3_BASELINE_QWK:+.4f}"
    ]

    print("\nDiabetes stage distribution (head):")
    print(dist_df.head(12).to_string(index=False))
    print("\nRecal metrics:")
    print(metrics_df.to_string(index=False))

    print_checkpoint("v7.1", touched, hb, ha, metrics_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
