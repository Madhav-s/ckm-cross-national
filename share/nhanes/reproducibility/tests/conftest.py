"""Pytest configuration: make scripts/ importable from tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "03_harmonization"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
