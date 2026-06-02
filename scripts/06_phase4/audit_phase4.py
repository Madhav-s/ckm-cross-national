"""Pre-Phase-5 audit of Phase 4 outputs."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase4_internal"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import SET_B_FEATURES, advanced_ckm_outcome, load_seeds, split_train_test

MODELS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "svm_rbf",
    "neural_network_shallow",
    "catboost",
    "neural_network_deep",
    "ft_transformer",
]
METRICS = {
    "auroc",
    "auprc",
    "brier",
    "calibration_intercept",
    "calibration_slope",
}


def audit(prefix: str, dataset: str, test_n: int) -> list[str]:
    issues: list[str] = []
    print(f"\n=== {dataset} ===")

    paths = {
        "metrics": OUT / f"{prefix}_model_metrics.csv",
        "predictions": OUT / f"{prefix}_predictions.parquet",
        "hp": OUT / f"{prefix}_hyperparameter_selections.csv",
        "mi": OUT / f"{prefix}_logreg_mi_sensitivity.csv",
        "report": OUT / f"{dataset}_PHASE4_REPORT.md",
        "plots": OUT / f"{prefix}_calibration_plots",
    }
    for name, p in paths.items():
        ok = p.exists()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({p.name})")
        if not ok:
            issues.append(f"{dataset}: missing {name}")

    m = pd.read_csv(paths["metrics"])
    runs = m[m.metric == "auroc"][["model", "weight_spec"]].drop_duplicates()
    print(f"  model runs: {len(runs)}/18")
    if len(runs) != 18:
        issues.append(f"{dataset}: {len(runs)}/18 model runs")
        expected = {(mod, ws) for mod in MODELS for ws in ("unweighted", "weighted")}
        missing = expected - set(zip(runs.model, runs.weight_spec))
        if missing:
            print("    missing:", sorted(missing))

    for mod in MODELS:
        for ws in ("unweighted", "weighted"):
            got = set(m[(m.model == mod) & (m.weight_spec == ws)].metric)
            if got != METRICS:
                issues.append(f"{dataset} {mod}/{ws}: metrics incomplete")

    hp = pd.read_csv(paths["hp"])
    print(f"  hp rows: {len(hp)}/18")
    if len(hp) != 18:
        issues.append(f"{dataset}: hp {len(hp)}/18")

    if paths["predictions"].exists():
        p = pd.read_parquet(paths["predictions"])
        exp = test_n * 18
        print(f"  predictions rows: {len(p)}/{exp}")
        if len(p) != exp:
            issues.append(f"{dataset}: predictions {len(p)} != {exp}")
        for mod in MODELS:
            for ws in ("unweighted", "weighted"):
                sub = p[(p.model == mod) & (p.weight_spec == ws)]
                if len(sub) != test_n:
                    issues.append(f"{dataset} pred {mod}/{ws}: {len(sub)} rows")
        ft = p[(p.model == "ft_transformer") & (p.weight_spec == "unweighted")]
        print(f"  FT unweighted prob std: {ft.y_prob.std():.4f}")
        if ft.y_prob.std() < 0.01:
            issues.append(f"{dataset}: FT collapsed")

    if paths["plots"].exists():
        pngs = list(paths["plots"].glob("*.png"))
        print(f"  calibration PNGs: {len(pngs)}/18")
        if len(pngs) != 18:
            issues.append(f"{dataset}: {len(pngs)}/18 calibration plots")
    else:
        issues.append(f"{dataset}: calibration_plots dir missing")

    mi = pd.read_csv(paths["mi"])
    print(f"  MI rows: {len(mi)}")
    if len(mi) != 2:
        issues.append(f"{dataset}: MI rows {len(mi)}")

    return issues


def main() -> int:
    issues: list[str] = []
    issues.extend(audit("nhanes", "NHANES", 2331))
    issues.extend(audit("knhanes", "KNHANES", 5673))

    print("\n=== SPLIT ===")
    seeds = load_seeds()["phase4"]
    for name, parquet, key in [
        ("NHANES", "nhanes_processed.parquet", "nhanes_split_seed"),
        ("KNHANES", "knhanes_processed.parquet", "knhanes_split_seed"),
    ]:
        df = pd.read_parquet(ROOT / "data" / "processed" / parquet)
        y = advanced_ckm_outcome(df)
        tr, te = split_train_test(df, y, seed=seeds[key])
        print(
            f"{name}: train {len(tr)} test {len(te)} "
            f"test_frac {len(te)/len(df):.3f} pos_tr {y.iloc[tr].sum()} pos_te {y.iloc[te].sum()}"
        )
        if abs(len(te) / len(df) - 1 / 3) > 0.005:
            issues.append(f"{name}: test fraction not ~1/3")
        feats = [c for c in SET_B_FEATURES if c in df.columns]
        if len(feats) != 23:
            issues.append(f"{name}: Set B {len(feats)}/23 features")

    print("\n=== JOINT QA ===")
    for p in [
        "outputs/joint_qa/BLOCK_C_D_REPORT.md",
        "outputs/joint_qa/table1_sanity_spot_check.md",
        "outputs/codebook_comparison/set_b_intersection_final.csv",
    ]:
        ok = (ROOT / p).exists()
        print(f"  {p}: {'OK' if ok else 'MISSING'}")
        if not ok:
            issues.append(f"missing {p}")

    print("\n=== LIPID SENSITIVITY (documented, not in runner) ===")
    lipid_runs = list(OUT.glob("*lipid*")) + list((ROOT / "scripts" / "06_phase4").glob("*lipid*"))
    print(f"  lipid output scripts: {len(lipid_runs)}")

    print("\n=== ISSUES ({}) ===".format(len(issues)))
    for i in issues:
        print(" -", i)
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
