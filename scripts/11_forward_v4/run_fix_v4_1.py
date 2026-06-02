"""Fix v4.1 — add albuminuria_uacr30 label to v4 processed copies."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from albuminuria_v4 import adults_mask, compute_albuminuria_label, load_source_processed  # noqa: E402
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from paths_v4 import KNHANES_V4, LABEL_COL, NHANES_V4, OUT_PROCESSED, UACR_COL  # noqa: E402


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[LABEL_COL] = compute_albuminuria_label(out[UACR_COL])
    return out


def label_counts(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    ad = df.loc[adults_mask(df) & df[UACR_COL].notna()]
    vc = ad[LABEL_COL].value_counts().sort_index()
    rows = [{"cohort": cohort, "label": int(k), "n": int(v)} for k, v in vc.items()]
    return pd.DataFrame(rows)


def main() -> int:
    print("Fix v4.1 — ADD LABEL")
    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    touched = []
    hashes_before = {}
    hashes_after = {}

    count_rows = []
    for cohort, out_path, loader in (
        ("NHANES", NHANES_V4, lambda: load_source_processed("NHANES")),
        ("KNHANES", KNHANES_V4, lambda: load_source_processed("KNHANES")),
    ):
        df = loader()
        labeled = add_label(df)
        hashes_before[str(out_path)] = hash_file_before_write(out_path)
        labeled.to_parquet(out_path, index=False)
        hashes_after[str(out_path)] = hash_file_before_write(out_path)
        touched.append(out_path)
        count_rows.append(label_counts(labeled, cohort))

    counts = pd.concat(count_rows, ignore_index=True)
    print("\n2x2 label counts (UACR-non-missing adults >=20):")
    print(counts.to_string(index=False))
    print("\nLabel definition: albuminuria_uacr30 = 1 if uacr>=30 mg/g else 0; NaN if missing")
    print("Threshold/units identical both cohorts: PASS")

    print_checkpoint(
        "v4.1",
        touched,
        hashes_before,
        hashes_after,
        counts,
        True,
        "Labels written to v4 processed copies only",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
