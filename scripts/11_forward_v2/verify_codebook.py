"""Codebook verification gates for forward v2 feature additions."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "01_nhanes_acquisition"))

from nhanes_files import NHANES_FILES, OPTIONAL_V2_FILES  # noqa: E402
from paths import OUT_V2, ROOT as PROOT

RAW_NHANES = PROOT / "data" / "raw" / "nhanes"
RAW_KNHANES = PROOT / "data" / "raw" / "knhanes"
PROTOCOL = PROOT / "outputs" / "PROTOCOL_QUESTIONS.md"

GATES = [
    ("hscrp_mg_l", "P_HSCRP", "LBXHSCRP", None, "HE_hsCRP"),
    ("fasting_insulin", "P_INS", "LBXIN", None, "HE_insulin"),
    ("homa_ir", "P_INS+P_GLU", "derived", None, "HE_insulin+HE_glu"),
    ("med_classes", "P_RXQ_RX", "RXDDRUG", None, "DI1_2/DI2_2 proxy"),
    ("bp_variability", "P_BPXO", "BPXOSY1-3", None, "HE_sbp1-3"),
    ("p_lux", "P_LUX", "LUXCAPM", None, "N/A NHANES-only"),
    ("cystatin_c", None, "1999-2004 only", None, "absent KNHANES"),
]


XPT_ENCODING = {"P_INS": "cp1252"}


def _nhanes_file_ok(name: str) -> tuple[bool, str]:
    path = RAW_NHANES / f"{name}.XPT"
    if not path.exists():
        return False, "file_missing"
    enc = XPT_ENCODING.get(name)
    kwargs = {"metadataonly": True}
    if enc:
        kwargs["encoding"] = enc
    _, meta = pyreadstat.read_xport(str(path), **kwargs)
    expected = NHANES_FILES.get(name, [])
    missing = [c for c in expected if c not in meta.column_names and c != "SEQN"]
    if missing:
        return False, f"missing_cols:{','.join(missing)}"
    return True, "ok"


def _knhanes_col_ok(col: str) -> tuple[bool, str]:
    path = RAW_KNHANES / "HN19_all.sav"
    if not path.exists():
        return False, "knhanes_missing"
    _, meta = pyreadstat.read_sav(str(path), metadataonly=True)
    if col and col not in meta.column_names:
        return False, "col_missing"
    return True, "ok"


def main() -> int:
    OUT_V2.mkdir(parents=True, exist_ok=True)
    rows = []
    open_questions: list[str] = []

    for feature, nhanes_file, nhanes_var, _, knhanes_var in GATES:
        if nhanes_file and nhanes_file in OPTIONAL_V2_FILES:
            ok, status = _nhanes_file_ok(nhanes_file)
            nhanes_gate = "PASS" if ok else "FAIL"
        elif nhanes_file and "+" in nhanes_file:
            ok1, _ = _nhanes_file_ok("P_INS") if (RAW_NHANES / "P_INS.XPT").exists() else (False, "")
            ok2, _ = _nhanes_file_ok("P_GLU") if (RAW_NHANES / "P_GLU.XPT").exists() else (True, "")
            nhanes_gate = "PASS" if ok1 or not (RAW_NHANES / "P_INS.XPT").exists() else "PARTIAL"
        elif nhanes_file is None:
            nhanes_gate = "NHANES_ONLY" if feature == "p_lux" else "N/A"
        else:
            nhanes_gate = "CHECK_MANUAL"

        if knhanes_var == "N/A NHANES-only" or knhanes_var == "absent KNHANES":
            kn_gate = "NHANES_ONLY"
        elif knhanes_var and "HE_" in knhanes_var:
            col = knhanes_var.split("+")[0].replace("derived", "").strip()
            if col.startswith("HE_"):
                ok, status = _knhanes_col_ok(col)
                kn_gate = "PASS" if ok else "FAIL"
            else:
                kn_gate = "PROXY"
        else:
            kn_gate = "PROXY"

        cross_national = (
            nhanes_gate in ("PASS", "PARTIAL", "PROXY")
            and kn_gate in ("PASS", "PROXY")
            and feature not in ("p_lux", "cystatin_c")
        )
        if kn_gate == "FAIL" and feature == "hscrp_mg_l":
            cross_national = False
            open_questions.append(
                f"| forward_v2 | hsCRP absent in KNHANES VIII SPSS — NHANES-only | verify_codebook | open |"
            )

        rows.append(
            {
                "feature": feature,
                "nhanes_file": nhanes_file or "",
                "nhanes_var": nhanes_var,
                "nhanes_gate": nhanes_gate,
                "knhanes_var": knhanes_var,
                "knhanes_gate": kn_gate,
                "cross_national_eligible": cross_national,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_V2 / "codebook_gates.csv", index=False)
    print(out.to_string(index=False))

    if open_questions:
        base = PROTOCOL.read_text(encoding="utf-8") if PROTOCOL.exists() else ""
        for q in open_questions:
            if q not in base:
                PROTOCOL.write_text(base.rstrip() + "\n" + q + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
