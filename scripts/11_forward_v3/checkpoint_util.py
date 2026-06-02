"""Checkpoint helpers: per-file SHA-256 and frozen-output guard."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from hash_guard import assert_unchanged
from paths import HASH_BASELINE


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_report(paths: list[Path]) -> dict[str, dict[str, str]]:
    return {str(p): {"sha256": file_sha256(p)} for p in paths if p.exists()}


def print_checkpoint(
    fix_id: str,
    touched: list[Path],
    hashes_before: dict[str, str],
    hashes_after: dict[str, str],
    metrics_df,
    gate_pass: bool,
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
    print("\n**Metric table:**")
    print(metrics_df.to_string(index=False))
    print(f"\n**Gate:** {'PASS' if gate_pass else 'FAIL'} — {gate_detail}")
    print("\n**Anomalies / surprises:**")
    for s in surprises or ["none"]:
        print(f"- {s}")
    ok, _ = assert_unchanged(HASH_BASELINE)
    print(f"\n**Frozen outputs (forward_v2 + ckd_cvd):** {'PASS' if ok else 'FAIL'}")


def unified_diff(path: Path) -> str:
    if not path.exists():
        return "(new file)"
    try:
        r = subprocess.run(
            ["git", "diff", "--no-color", str(path)],
            capture_output=True,
            text=True,
            cwd=str(path.resolve().parents[2]),
        )
        return r.stdout or "(no git diff — file new or untracked)"
    except Exception:
        return "(diff unavailable)"
