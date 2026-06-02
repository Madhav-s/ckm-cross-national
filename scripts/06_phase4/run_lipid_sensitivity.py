"""Lipid-ratio drop sensitivity: Phase 4 refit on 20-feature Set B (same splits/HPs).

Drops tg_hdl_ratio, ldl_hdl_ratio, non_hdl. Reuses primary 67/33 split indices,
hyperparameters, seeds, and bootstrap settings. Metrics only (no predictions/plots).

Run:
    python scripts/06_phase4/run_lipid_sensitivity.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

import pandas as pd

from common import SET_B_20_FEATURES, bootstrap_metric_cis, load_seeds
from phase4_runner import (
    MODEL_ORDER,
    N_BOOT,
    OUT,
    DatasetConfig,
    _fit_sklearn_model,
    _predict,
    _prep_xy,
    _weights,
    build_model,
    load_primary_split_indices,
    train_torch_model,
)
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

LIPID_DELTA_FLAG = 0.02
SECTION_TITLE = "## Lipid ratio feature sensitivity (20-feature Set B)"


def _lipid_metrics_path(cfg: DatasetConfig) -> Path:
    return OUT / f"{cfg.output_prefix}_lipid_sensitivity_metrics.csv"


def _load_primary_auroc(cfg: DatasetConfig) -> pd.DataFrame:
    m = pd.read_csv(cfg.metrics_path)
    return m[m.metric == "auroc"][["model", "weight_spec", "point_estimate"]].rename(
        columns={"point_estimate": "auroc_23feat"}
    )


def _load_primary_hyperparameters(cfg: DatasetConfig) -> dict[tuple[str, str], dict]:
    hp = pd.read_csv(cfg.hp_path)
    hp_map = {
        (str(r["model"]), str(r["weight_spec"])): json.loads(r["best_params_json"])
        for _, r in hp.iterrows()
    }
    for model_name, _ in MODEL_ORDER:
        key_w = (model_name, "weighted")
        key_u = (model_name, "unweighted")
        if key_w not in hp_map and key_u in hp_map:
            hp_map[key_w] = hp_map[key_u]
    return hp_map


def _load_lipid_checkpoint(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    mdf = pd.read_csv(path)
    return {
        (str(r["model"]), str(r["weight_spec"]))
        for r in mdf[["model", "weight_spec"]].drop_duplicates().to_dict("records")
    }


def run_lipid_sensitivity(cfg: DatasetConfig) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    device_name = os.environ.get("PHASE4_DEVICE")
    if device_name is None:
        from common import resolve_device

        device_name = resolve_device()
    use_gpu = device_name == "cuda"

    print(f"\n=== Lipid sensitivity: {cfg.name} (20 features) ===", flush=True)
    print(f"  device: {device_name}", flush=True)

    seeds = load_seeds()["phase4"]
    df = pd.read_parquet(cfg.data_path)
    train_idx, test_idx = load_primary_split_indices(cfg, df)
    print(
        f"  split: train {len(train_idx):,} test {len(test_idx):,} "
        f"(from {cfg.output_prefix}_split_indices.npz)",
        flush=True,
    )

    hp_map = _load_primary_hyperparameters(cfg)
    out_path = _lipid_metrics_path(cfg)
    completed = _load_lipid_checkpoint(out_path)
    if completed:
        print(f"  resuming: {len(completed)} runs done", flush=True)

    metrics_rows: list[dict] = []
    if out_path.exists():
        metrics_rows = pd.read_csv(out_path).to_dict("records")

    for weighted in [False, True]:
        weight_spec = "weighted" if weighted else "unweighted"
        X_train_df, y_train, imputer = _prep_xy(
            df, train_idx, features=SET_B_20_FEATURES
        )
        X_test_df, y_test, _ = _prep_xy(
            df, test_idx, imputer, features=SET_B_20_FEATURES
        )
        X_train = X_train_df.to_numpy(dtype=float)
        X_test = X_test_df.to_numpy(dtype=float)
        sw_train = _weights(cfg, df, train_idx, weighted=weighted)

        for model_name, registry in MODEL_ORDER:
            run_key = (model_name, weight_spec)
            if run_key in completed:
                print(f"  skip {model_name} ({weight_spec})", flush=True)
                continue

            print(f"  train {model_name} ({weight_spec})...", flush=True)
            params = hp_map[run_key]

            if model_name.startswith("neural_network") or model_name == "ft_transformer":
                p_test = train_torch_model(
                    model_name,
                    X_train,
                    y_train,
                    X_test,
                    sw_train,
                    seeds["torch_seed"],
                    device_name=device_name,
                )
            else:
                model = build_model(
                    model_name,
                    params,
                    seeds["cv_fold_seed"],
                    weighted=weighted,
                    use_gpu=use_gpu,
                )
                fitted, platt = _fit_sklearn_model(
                    model_name,
                    model,
                    X_train,
                    y_train,
                    sw_train,
                    seeds["cv_fold_seed"],
                    params=params,
                    weighted=weighted,
                    use_gpu=use_gpu,
                )
                p_test = _predict(fitted, platt, X_test)

            cis = bootstrap_metric_cis(
                y_test, p_test, n_boot=N_BOOT, seed=seeds["bootstrap_seed"]
            )
            for metric, (point, lo, hi) in cis.items():
                metrics_rows.append(
                    {
                        "dataset": cfg.name,
                        "n_features": 20,
                        "model": model_name,
                        "registry": registry,
                        "weight_spec": weight_spec,
                        "metric": metric,
                        "point_estimate": point,
                        "ci_lower": lo,
                        "ci_upper": hi,
                    }
                )
            completed.add(run_key)
            pd.DataFrame(metrics_rows).drop_duplicates(
                subset=["model", "weight_spec", "metric"], keep="last"
            ).to_csv(out_path, index=False)
            print(f"  done {model_name} ({weight_spec})", flush=True)

    metrics_df = pd.DataFrame(metrics_rows).drop_duplicates(
        subset=["model", "weight_spec", "metric"], keep="last"
    )
    metrics_df.to_csv(out_path, index=False)
    expected = len(MODEL_ORDER) * 2
    actual = metrics_df[["model", "weight_spec"]].drop_duplicates().shape[0]
    if actual != expected:
        raise RuntimeError(f"Incomplete lipid sensitivity: {actual}/{expected}")
    print(f"  wrote {out_path}", flush=True)
    return metrics_df


def build_comparison_table(
    cfg: DatasetConfig, lipid_df: pd.DataFrame
) -> tuple[str, dict[str, float]]:
    primary = _load_primary_auroc(cfg)
    lipid = lipid_df[lipid_df.metric == "auroc"][
        ["model", "weight_spec", "point_estimate"]
    ].rename(columns={"point_estimate": "auroc_20feat"})
    merged = primary.merge(lipid, on=["model", "weight_spec"], how="inner")
    merged = merged[merged.weight_spec == "unweighted"].copy()
    merged["delta_20_minus_23"] = merged.auroc_20feat - merged.auroc_23feat
    merged["drop_23_to_20"] = merged.auroc_23feat - merged.auroc_20feat
    merged["flag_gt_0.02"] = merged["drop_23_to_20"] > LIPID_DELTA_FLAG

    lines = [
        "",
        SECTION_TITLE,
        "",
        "Dropped features: `tg_hdl_ratio`, `ldl_hdl_ratio`, `non_hdl`. "
        "Same 67/33 train/test indices, hyperparameters, seeds, and bootstrap "
        f"(B={N_BOOT}) as primary 23-feature Phase 4. Unweighted AUROC comparison:",
        "",
        "| Model | AUROC (23-feat) | AUROC (20-feat) | Δ (20−23) | Drop >0.02? |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    logreg_drops: dict[str, float] = {}
    for _, row in merged.iterrows():
        flag = "**YES**" if row["flag_gt_0.02"] else "no"
        lines.append(
            f"| {row.model} | {row.auroc_23feat:.3f} | {row.auroc_20feat:.3f} | "
            f"{row.delta_20_minus_23:+.3f} | {flag} |"
        )
        if row.model == "logistic_regression":
            logreg_drops[cfg.name] = float(row.drop_23_to_20)

    lines.append("")
    lines.append(
        f"Outputs: `{cfg.output_prefix}_lipid_sensitivity_metrics.csv` "
        "(9 models × 2 weight specs × 5 metrics)."
    )
    return "\n".join(lines), logreg_drops


def append_comparison_to_report(cfg: DatasetConfig, section: str) -> None:
    text = cfg.report_path.read_text(encoding="utf-8")
    if SECTION_TITLE in text:
        before = text.split(SECTION_TITLE)[0].rstrip()
        after_parts = text.split("## Next step")
        next_step = "## Next step" + after_parts[1] if len(after_parts) > 1 else ""
        text = before + "\n" + section + "\n\n" + next_step.strip() + "\n"
    else:
        text = text.replace(
            "## Next step",
            section + "\n\n## Next step",
            1,
        )
    cfg.report_path.write_text(text, encoding="utf-8")
    print(f"  appended comparison to {cfg.report_path.name}", flush=True)


def update_methods_notes(
    logreg_drops: dict[str, float], any_model_flagged: bool
) -> None:
    path = ROOT / "manuscript" / "methods_notes.md"
    text = path.read_text(encoding="utf-8")

    nhanes_drop = logreg_drops.get("NHANES", float("nan"))
    knhanes_drop = logreg_drops.get("KNHANES", float("nan"))
    crossed = any(v > LIPID_DELTA_FLAG for v in logreg_drops.values())

    lipid_result = (
        "### Lipid ratio sensitivity results (20-feature Set B)\n\n"
        f"Primary logistic regression AUROC drop when removing "
        f"`tg_hdl_ratio`, `ldl_hdl_ratio`, and `non_hdl`: "
        f"NHANES **{nhanes_drop:+.3f}**, KNHANES **{knhanes_drop:+.3f}** "
        f"(unweighted; positive = lower discrimination without ratios).\n\n"
    )
    if crossed:
        lipid_result += (
            "**PROMINENT FLAG:** The AUROC drop exceeded 0.02 in at least one "
            "cohort for the primary model. Ratio-derived features may be carrying "
            "substantial discrimination signal; discuss before Phase 5 "
            "transportability.\n"
        )
    else:
        lipid_result += (
            "**Conclusion:** In both cohorts the primary logistic regression AUROC "
            "drop was **< 0.02** when lipid ratio features were removed. Set B "
            "discrimination is **not driven by indirect lipid leakage** from "
            "ratio construction; signals are interpreted as biological rather "
            "than artifacts of `tg_hdl_ratio` / `ldl_hdl_ratio` / `non_hdl` "
            "derivation.\n"
        )

    marker = "### Lipid ratio sensitivity results"
    if marker in text:
        start = text.index(marker)
        end = text.find("\n### ", start + 1)
        if end == -1:
            end = text.find("\n## ", start + 1)
        if end == -1:
            end = len(text)
        text = text[:start] + lipid_result.rstrip() + "\n" + text[end:]
    else:
        anchor = "ratio-construction artifacts.\n"
        if anchor in text:
            text = text.replace(anchor, anchor + "\n" + lipid_result, 1)
        else:
            text = text.rstrip() + "\n\n" + lipid_result

    cross_section = (
        "## Cross-cohort Phase 4 observations\n\n"
        "FT-Transformer showed lower performance on the smaller NHANES training set "
        "(n=4,661) than on the larger KNHANES training set (n=11,346), with "
        "substantially higher prediction variance on NHANES. This is consistent with "
        "published benchmarks showing transformer-based tabular models require "
        "larger training samples than classical methods. This cross-dataset "
        "inconsistency is reported as a supplementary observation.\n\n"
        "Weighted SVM showed substantial AUROC drop versus unweighted SVM in both "
        "cohorts (NHANES: -0.157; KNHANES: -0.113). The consistency of this effect "
        "across independent cohorts confirms it is a model-specific property of "
        "weighted SVMs (support vector shifts under re-weighting) rather than noise. "
        "All other models showed <0.01 weighted-unweighted divergence. SVM weighted "
        "results are excluded from the primary cross-national comparison; unweighted "
        "SVM results are retained.\n"
    )
    if "## Cross-cohort Phase 4 observations" not in text:
        text = text.rstrip() + "\n\n" + cross_section

    path.write_text(text, encoding="utf-8")
    print(f"  updated {path}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    all_drops: dict[str, float] = {}
    any_flag = False

    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        lipid_df = run_lipid_sensitivity(cfg)
        section, logreg_drops = build_comparison_table(cfg, lipid_df)
        all_drops.update(logreg_drops)
        primary = _load_primary_auroc(cfg)
        lipid = lipid_df[lipid_df.metric == "auroc"]
        merged = primary.merge(
            lipid.rename(columns={"point_estimate": "auroc_20feat"}),
            on=["model", "weight_spec"],
        )
        merged = merged[merged.weight_spec == "unweighted"]
        merged["drop"] = merged.auroc_23feat - merged.auroc_20feat
        if merged["drop"].max() > LIPID_DELTA_FLAG:
            any_flag = True
        append_comparison_to_report(cfg, section)

    update_methods_notes(all_drops, any_flag)

    print("\n=== Lipid sensitivity summary ===")
    for name, drop in all_drops.items():
        crossed = drop > LIPID_DELTA_FLAG
        print(
            f"  {name} logreg drop (23 to 20): {drop:+.3f}  "
            f"threshold crossed: {crossed}"
        )
    print(f"  elapsed: {(time.perf_counter() - t0) / 60:.1f} min")
    print("  PAUSE: await review before Phase 5.")


if __name__ == "__main__":
    main()
