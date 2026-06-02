"""Write leakage audit CSV for outcome-feature definitional overlap."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT_V2, ensure_import_paths  # noqa: E402

ensure_import_paths()
from outcome_definitions import leakage_audit_rows  # noqa: E402
from prep_features import load_set_b_v2


def main() -> int:
    features = load_set_b_v2()
    rows = leakage_audit_rows(features)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_V2 / "leakage_audit.csv", index=False)
    # Stage4 strict sensitivity: no kidney labs
    kidney = {
        "serum_creatinine", "egfr_ckd_epi_2021", "urine_albumin",
        "urine_creatinine", "uacr", "bun", "bun_creatinine_ratio",
    }
    strict = [f for f in features if f not in kidney]
    pd.DataFrame({"feature": strict}).to_csv(OUT_V2 / "stage4_strict_no_kidney_features.csv", index=False)
    print(f"Wrote {OUT_V2 / 'leakage_audit.csv'} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
