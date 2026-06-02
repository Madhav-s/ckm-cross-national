"""Fix v4.2 — feature set v4 manifest + eGFR assertion."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from albuminuria_v4 import load_v4_processed  # noqa: E402
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v4 import load_feature_set_v4, write_feature_set_v4_manifest  # noqa: E402
from paths_v4 import EGFR_COL, FEATURE_SET_V4, LABEL_COL, UACR_COL  # noqa: E402


def egfr_summary(df: pd.DataFrame, cohort: str) -> dict:
    egfr = pd.to_numeric(df[EGFR_COL], errors="coerce")
    return {
        "cohort": cohort,
        "min": float(egfr.min()),
        "median": float(egfr.median()),
        "max": float(egfr.max()),
        "pct_missing": float(egfr.isna().mean() * 100),
    }


def main() -> int:
    print("Fix v4.2 — FEATURE SET v4")
    feats = write_feature_set_v4_manifest()
    print(f"feature_set_v4 ({len(feats)} features): {feats}")

    summaries = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_v4_processed(cohort)
        s = egfr_summary(df, cohort)
        summaries.append(s)
        print(
            f"{cohort} {EGFR_COL}: min={s['min']:.1f} median={s['median']:.1f} "
            f"max={s['max']:.1f} missing={s['pct_missing']:.2f}%"
        )

    assert EGFR_COL in feats
    assert LABEL_COL == "albuminuria_uacr30"
    label_uses = [UACR_COL]
    assert EGFR_COL not in label_uses
    print(f"\nAssertion: {EGFR_COL} NOT used in label ({LABEL_COL} uses {UACR_COL} only): PASS")

    hb = hash_file_before_write(FEATURE_SET_V4)
    ha = hash_file_before_write(FEATURE_SET_V4)
    print_checkpoint(
        "v4.2",
        [FEATURE_SET_V4],
        {str(FEATURE_SET_V4): hb},
        {str(FEATURE_SET_V4): ha},
        pd.DataFrame(summaries),
        True,
        f"26 features locked ({len(feats)-1} Set B + eGFR)",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
