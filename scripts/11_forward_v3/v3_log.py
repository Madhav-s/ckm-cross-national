"""Structured logging for forward_v3 transforms."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from paths import OUT_LOGS


def log_step(step: str, payload: dict) -> Path:
    OUT_LOGS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = OUT_LOGS / f"{step}_{ts}.json"
    record = {"step": step, "timestamp": ts, **payload}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path
