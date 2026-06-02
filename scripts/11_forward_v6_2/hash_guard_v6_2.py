"""SHA-256 guard for frozen forward_v2–v6_1 outputs (v6.2 must not mutate them)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from paths_v6_2 import GUARD_DIRS, HASH_BASELINE_GUARD, OUT_ARTIFACTS, ROOT


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_guard_hashes() -> pd.DataFrame:
    rows = []
    for root in GUARD_DIRS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(ROOT))
            rows.append(
                {
                    "root": root.name,
                    "relative_path": rel,
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return pd.DataFrame(rows)


def write_baseline_guard() -> Path:
    OUT_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df = snapshot_guard_hashes()
    df.to_csv(HASH_BASELINE_GUARD, index=False)
    return HASH_BASELINE_GUARD


def ensure_baseline_guard() -> Path:
    if not HASH_BASELINE_GUARD.exists():
        return write_baseline_guard()
    return HASH_BASELINE_GUARD


def assert_guard_unchanged(baseline_path: Path | None = None) -> tuple[bool, pd.DataFrame | None]:
    baseline_path = baseline_path or ensure_baseline_guard()
    before = pd.read_csv(baseline_path)
    after = snapshot_guard_hashes()
    merged = before.merge(
        after,
        on=["root", "relative_path"],
        how="outer",
        suffixes=("_before", "_after"),
    )
    changed = merged[merged["sha256_before"] != merged["sha256_after"]]
    ok = len(changed) == 0 and len(merged) == len(before)
    return ok, changed if len(changed) else None


def guard_verdict() -> str:
    ok, changed = assert_guard_unchanged()
    if ok:
        return "UNCHANGED"
    return f"CHANGED — STOPPING ({len(changed)} files)"
