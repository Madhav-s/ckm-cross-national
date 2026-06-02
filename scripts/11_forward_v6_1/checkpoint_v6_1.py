"""Checkpoint helpers for forward_v6_1 fixes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from hash_guard_v6_1 import assert_guard_unchanged, guard_verdict


def file_sha256(path: Path) -> str:
    if not path.exists():
        return "(missing)"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_file_before_write(path: Path) -> str:
    return file_sha256(path)


def print_checkpoint(
    fix_id: str,
    touched: list[Path],
    hashes_before: dict[str, str],
    hashes_after: dict[str, str],
    metrics_df: pd.DataFrame | None,
    gate_pass: bool | None,
    gate_detail: str,
    surprises: list[str],
) -> None:
    print(f"\n## Fix {fix_id} checkpoint\n")
    print("**Files touched:**")
    for p in touched:
        print(f"- {p}")
    print("\n**File hashes (before -> after):**")
    for p in touched:
        key = str(p)
        print(f"- {key}: {hashes_before.get(key, 'N/A')} -> {hashes_after.get(key, 'N/A')}")
    if metrics_df is not None and len(metrics_df):
        print("\n**Metric table:**")
        print(metrics_df.to_string(index=False))
    if gate_pass is not None:
        print(f"\n**Gate:** {'PASS' if gate_pass else 'FAIL'} - {gate_detail}")
    print("\n**Anomalies / surprises:**")
    for s in surprises or ["none"]:
        print(f"- {s}")
    ok, changed = assert_guard_unchanged()
    verdict = guard_verdict()
    print(
        "\n**Hash-guard (forward_v2 + ckd_cvd + forward_v3 + forward_v4 + forward_v5 + forward_v6):** "
        f"{verdict}"
    )
    if not ok and changed is not None:
        print(changed.head(10).to_string(index=False))
    print("\nAwaiting CONTINUE.\n")
