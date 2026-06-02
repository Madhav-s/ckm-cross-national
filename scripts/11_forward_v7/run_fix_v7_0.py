"""Fix v7.0 — residual bug-hunt audit (report only)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7 import ensure_baseline_guard, guard_verdict  # noqa: E402
from paths_v7 import OUT_AUDIT  # noqa: E402
from residual_audit_v7 import run_residual_bug_audit  # noqa: E402

AUDIT_CSV = OUT_AUDIT / "residual_bug_audit.csv"


def main() -> int:
    print("Fix v7.0 — RESIDUAL BUG-HUNT AUDIT")
    ensure_baseline_guard()
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    touched = [AUDIT_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    audit_df = run_residual_bug_audit()
    audit_df.to_csv(AUDIT_CSV, index=False)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    gate_pass = len(audit_df) == 12 and audit_df["verdict"].notna().all()
    gate_detail = f"12 audit rows with verdicts: {audit_df['verdict'].value_counts().to_dict()}"
    surprises = [
        f"{(audit_df['verdict'] != 'CLEAN').sum()} non-CLEAN findings "
        f"(BUG/INDETERMINATE) — report only, no fixes applied"
    ]

    print("\nResidual bug audit:")
    print(audit_df.to_string(index=False))

    print_checkpoint("v7.0", touched, hb, ha, audit_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
