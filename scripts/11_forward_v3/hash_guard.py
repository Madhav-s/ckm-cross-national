"""SHA-256 guard for frozen outputs/forward_v2 and outputs/ckd_cvd CSV files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from paths import HASH_BASELINE, OUT_ARTIFACTS, OUT_CKD_CVD, OUT_V2, ROOT


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_csv_hashes(dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for root in dirs:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.csv")):
            rel_str = str(path.relative_to(ROOT))
            rows.append(
                {
                    "root": root.name,
                    "relative_path": rel_str,
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return pd.DataFrame(rows)


def write_baseline() -> Path:
    OUT_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df = snapshot_csv_hashes([OUT_V2, OUT_CKD_CVD])
    df.to_csv(HASH_BASELINE, index=False)
    return HASH_BASELINE


def assert_unchanged(baseline_path: Path | None = None) -> tuple[bool, pd.DataFrame | None]:
    baseline_path = baseline_path or HASH_BASELINE
    if not baseline_path.exists():
        raise FileNotFoundError(f"Hash baseline missing: {baseline_path}")
    before = pd.read_csv(baseline_path)
    after = snapshot_csv_hashes([OUT_V2, OUT_CKD_CVD])
    merged = before.merge(
        after,
        on=["root", "relative_path"],
        how="outer",
        suffixes=("_before", "_after"),
    )
    changed = merged[merged["sha256_before"] != merged["sha256_after"]]
    ok = len(changed) == 0 and len(merged) == len(before)
    return ok, changed if len(changed) else None


if __name__ == "__main__":
    p = write_baseline()
    print(f"Wrote {p} ({len(pd.read_csv(p))} files)")
