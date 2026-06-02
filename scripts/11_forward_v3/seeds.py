"""Load locked seeds from seeds.yaml."""

from __future__ import annotations

import yaml

from paths import ROOT


def load_forward_v2_seeds() -> dict:
    with (ROOT / "seeds.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["forward_v2"]
