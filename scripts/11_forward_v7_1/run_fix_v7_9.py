"""Fix v7.9 — PREVENT non-circular comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_3"))

from checkpoint_v7_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7_1 import guard_verdict  # noqa: E402
from ordinal_v6_3 import cohort_indices, load_analytic  # noqa: E402
from paths_v7_1 import (  # noqa: E402
    OUT_PREVENT,
    PREVENT_CONFUSION_CSV,
    PREVENT_NONCIRCULAR_CSV,
    V7_PREVENT_CSV,
)
from prevent_noncircular_v7_1 import run_non_circular_comparison  # noqa: E402

AUDIT_JSON = OUT_PREVENT / "prevent_audit_v7_9.json"


def main() -> int:
    print("Fix v7.9 — PREVENT NON-CIRCULAR COMPARISON")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_PREVENT.mkdir(parents=True, exist_ok=True)
    touched = [PREVENT_NONCIRCULAR_CSV, PREVENT_CONFUSION_CSV, AUDIT_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    import pandas as pd
    from paths_v7_1 import PREDICTIONS_PARQUET

    pred_df = pd.read_parquet(PREDICTIONS_PARQUET)
    nhanes = load_analytic("NHANES")
    _, test_idx = cohort_indices("NHANES", nhanes)

    cmp_df, cm_df, audit = run_non_circular_comparison(
        nhanes,
        test_idx,
        pred_df["y_pred"].to_numpy(),
        v7_prevent_csv=V7_PREVENT_CSV,
    )
    cmp_df.to_csv(PREVENT_NONCIRCULAR_CSV, index=False)
    cm_df.to_csv(PREVENT_CONFUSION_CSV, index=False)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    qwk_ml = float(cmp_df.loc[cmp_df["classifier"].str.startswith("ml_"), "qwk"].iloc[0])
    gate_pass = 0.5 < qwk_ml < 0.95
    gate_detail = f"ML vs PREVENT-label QWK={qwk_ml:.4f} (gate 0.5 < QWK < 0.95)"
    surprises = []
    if qwk_ml >= 0.95:
        surprises.append("STOP: QWK≈1.0 — re-check for residual circularity")
    else:
        surprises.append(
            "v7.6 QWK≈1.0 was Option B vs PREVENT-label equivalence; "
            f"cross-label ML QWK={qwk_ml:.4f} is the honest comparison"
        )

    print_checkpoint("v7.9", touched, hb, ha, cmp_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
