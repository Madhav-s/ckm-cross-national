"""Locked seeds for forward_v7_1 (re-export from v7)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v7"))
from seeds_v7 import load_seeds_v7  # noqa: E402

__all__ = ["load_seeds_v7"]
