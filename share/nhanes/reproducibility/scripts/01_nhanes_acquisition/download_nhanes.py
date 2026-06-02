"""Programmatic NHANES 2017-March 2020 (P_) acquisition.

Downloads each .XPT listed in `nhanes_files.NHANES_FILES` to
`data/raw/nhanes/<NAME>.XPT`, computes a SHA-256, and writes a sorted
manifest to `data/raw/nhanes/manifest.sha256`.

Usage:
    python scripts/01_nhanes_acquisition/download_nhanes.py

Re-running is idempotent: if a file is present locally AND its SHA-256
matches the manifest entry, it is not re-downloaded. To force a refresh,
delete the file or the manifest.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import requests

# Allow running as a script without package installation
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "01_nhanes_acquisition"))

from nhanes_files import NHANES_FILES, file_url  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "nhanes"
MANIFEST_PATH = RAW_DIR / "manifest.sha256"

CHUNK_BYTES = 1 << 16


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_existing_manifest(manifest: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not manifest.exists():
        return out
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # format: "<sha256>  <relative path>"
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            sha, rel = parts
            out[rel] = sha
    return out


def _write_manifest(manifest: Path, entries: dict[str, str]) -> None:
    lines = ["# SHA-256 checksums for NHANES P_ raw data files"]
    for rel in sorted(entries):
        lines.append(f"{entries[rel]}  {rel}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_one(name: str, dest: Path, session: requests.Session) -> tuple[int, str]:
    """Download a single file. Returns (bytes_written, sha256)."""
    url = file_url(name)
    resp = session.get(url, timeout=120)
    resp.raise_for_status()
    payload = resp.content   # gzip on the wire is auto-decompressed by `requests`
    if not payload.startswith(b"HEADER RECORD"):
        raise RuntimeError(
            f"Unexpected payload for {name}: first bytes {payload[:16]!r}"
        )
    dest.write_bytes(payload)
    return len(payload), hashlib.sha256(payload).hexdigest()


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_manifest(MANIFEST_PATH)
    manifest: dict[str, str] = dict(existing)

    with requests.Session() as session:
        session.headers.update({"User-Agent": "ckm-pipeline/1.0 (research)"})
        for name in NHANES_FILES:
            rel = f"{name}.XPT"
            dest = RAW_DIR / rel
            if dest.exists() and rel in existing:
                actual = _sha256_of_file(dest)
                if actual == existing[rel]:
                    print(f"[cached] {rel}  sha256={actual[:12]}...")
                    manifest[rel] = actual
                    continue
                else:
                    print(f"[stale ] {rel}  re-downloading (checksum mismatch)")
            t0 = time.time()
            n, sha = download_one(name, dest, session)
            dt = time.time() - t0
            manifest[rel] = sha
            print(f"[fetched] {rel}  {n:>10,d} bytes  sha256={sha[:12]}...  ({dt:4.1f}s)")
    _write_manifest(MANIFEST_PATH, manifest)
    print(f"\nManifest written: {MANIFEST_PATH}")
    print(f"Total files: {len(manifest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
