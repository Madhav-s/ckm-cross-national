"""Orchestrator for the methodological fixes pass.

Run:
    python scripts/10_ckd_cvd/run_methodological_fixes.py

Env hooks:
    CKM_METHFIX_FROM=N    skip fixes 1..N-1 (resume), N in {1..6}

All numeric outputs land under outputs/ckd_cvd/methodological_fixes/.
After execution, every other file under outputs/ckd_cvd/ is hash-verified to be unchanged.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from methodological_fixes import common  # noqa: E402
from methodological_fixes.common import (  # noqa: E402
    SEED,
    assert_primary_unchanged,
    check_primary_hash_snapshot,
    ensure_dirs,
    seed_everything,
    write_readme,
)
from methodological_fixes import (  # noqa: E402
    fix1_cystatin_c,
    fix2_self_report_ckd,
    fix3_calibration,
    fix4_psu_bootstrap,
    fix5_cvd_subtypes,
    fix6_subgroups,
    section7_manuscript,
)


def _start_from() -> int:
    raw = os.environ.get("CKM_METHFIX_FROM", "").strip()
    if not raw:
        return 1
    try:
        n = int(raw)
    except ValueError:
        return 1
    return max(1, min(7, n))


def main() -> None:
    seed_everything(SEED)
    paths = ensure_dirs()
    write_readme()

    start = _start_from()
    print(f"[methodological_fixes] starting from fix {start}", flush=True)
    snapshot = check_primary_hash_snapshot(paths)

    if start <= 1:
        print("\n=== Fix 1: Cystatin C audit (Branch C abort) ===", flush=True)
        fix1_cystatin_c.run(paths)
    if start <= 2:
        print("\n=== Fix 2: KNHANES self-report kidney ===", flush=True)
        fix2_self_report_ckd.run(paths)
    if start <= 3:
        print("\n=== Fix 3: Post-hoc calibration ===", flush=True)
        fix3_calibration.run(paths)
    if start <= 4:
        print("\n=== Fix 4: PSU-level bootstrap ===", flush=True)
        fix4_psu_bootstrap.run(paths)
    if start <= 5:
        print("\n=== Fix 5: CVD subtype-stratified prediction ===", flush=True)
        fix5_cvd_subtypes.run(paths)
    if start <= 6:
        print("\n=== Fix 6: Expanded subgroup reporting ===", flush=True)
        fix6_subgroups.run(paths)

    print("\n=== Section 7: Manuscript outputs ===", flush=True)
    section7_manuscript.run(paths)

    print("\n=== Integrity check: primary outputs unchanged ===", flush=True)
    assert_primary_unchanged(paths, snapshot)
    print("\n[methodological_fixes] done.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
