"""Copy locked ckd_cvd headline artifacts to forward_v2/baseline_snapshot with SHA-256 manifest."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from paths import OUT_BASELINE, ROOT

SRC = ROOT / "outputs" / "ckd_cvd"
FILES = [
    "CKD_CVD_ANALYSIS_REPORT.md",
    "logreg_performance_summary.csv",
    "threshold_metrics_ckd_lab_nhanes.csv",
    "threshold_metrics_cvd_knhanes.csv",
    "transport/transport_metrics.csv",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_BASELINE.mkdir(parents=True, exist_ok=True)
    rows: list[str] = ["relative_path,sha256,size_bytes"]
    for rel in FILES:
        src = SRC / rel
        if not src.exists():
            continue
        dst = OUT_BASELINE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        digest = _sha256(dst)
        rows.append(f"{rel},{digest},{dst.stat().st_size}")
    manifest = OUT_BASELINE / "manifest.sha256.csv"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {manifest} ({len(rows) - 1} files)")


if __name__ == "__main__":
    main()
