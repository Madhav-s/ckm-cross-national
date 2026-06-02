"""Read-only CKM v3 bottleneck diagnostics — writes to outputs/forward_v3/diagnostics/."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnostics_lib import (  # noqa: E402
    build_diagnostic_report,
    diagnostic_1_stage_distribution,
    diagnostic_2_confusion,
    diagnostic_3_centroid_distances,
    diagnostic_4_fasting_stratified,
    diagnostic_5_stage3_composition,
    diagnostic_6_bug_doc,
    diagnostic_7_feature_importance,
)
from hash_guard import assert_unchanged  # noqa: E402
from paths import HASH_BASELINE, OUT_DIAGNOSTICS  # noqa: E402


def main() -> int:
    OUT_DIAGNOSTICS.mkdir(parents=True, exist_ok=True)

    if not HASH_BASELINE.exists():
        from hash_guard import write_baseline

        write_baseline()
        print(f"Created hash baseline at {HASH_BASELINE}")

    ok_before, _ = assert_unchanged(HASH_BASELINE)
    if not ok_before:
        print("ABORT: hash baseline mismatch before diagnostics")
        return 1

    print("=== Diagnostic 1: stage distribution ===")
    d1 = diagnostic_1_stage_distribution()
    print(d1[["cohort", "fold", "modal_stage", "modal_pct", "n"]].to_string(index=False))

    print("\n=== Diagnostic 2: confusion matrices ===")
    d2 = diagnostic_2_confusion()

    print("\n=== Diagnostic 3: centroid distances ===")
    d3 = diagnostic_3_centroid_distances()
    print(d3.to_string(index=False))

    print("\n=== Diagnostic 4: fasting-stratified QWK ===")
    d4 = diagnostic_4_fasting_stratified()
    print(d4.to_string(index=False))

    print("\n=== Diagnostic 5: Stage 3 composition ===")
    d5 = diagnostic_5_stage3_composition()
    print(d5.to_string(index=False))

    print("\n=== Diagnostic 6: cumulative isotonic bug (read-only) ===")
    diagnostic_6_bug_doc()
    print("Wrote cumulative_isotonic_bug_diagnosis.md")

    print("\n=== Diagnostic 7: feature importance ===")
    d7 = diagnostic_7_feature_importance()
    print(d7.head(10).to_string(index=False))

    ok_after, changed = assert_unchanged(HASH_BASELINE)
    report = build_diagnostic_report(d1, d2, d3, d4, d5, d7, ok_after)
    report_path = OUT_DIAGNOSTICS / "DIAGNOSTIC_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n=== Report: {report_path} ===")

    if not ok_after:
        print("HASH FAIL after diagnostics:", changed)
        return 1
    print("Hash check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
