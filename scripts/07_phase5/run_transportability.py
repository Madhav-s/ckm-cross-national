"""Phase 5: cross-national transportability (NHANES study anchor).

Trains models on source cohort training folds and evaluates on target cohort
test folds using Phase 4 split indices. Primary analysis: unweighted L2
logistic regression. Supplementary: all nine Phase 4 models (unweighted).

Run:
    python scripts/07_phase5/run_transportability.py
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
OUT = ROOT / "outputs" / "phase5_transportability"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

import numpy as np
import pandas as pd

from common import (
    SET_B_FEATURES,
    MedianModeImputer,
    advanced_ckm_outcome,
    bootstrap_metric_cis,
    encode_categoricals,
    load_seeds,
    resolve_device,
)
from phase4_runner import (
    MODEL_ORDER,
    N_BOOT,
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

CATEGORICAL = ["alcohol_category", "pa_category", "education_2level"]
CONTINUOUS = [c for c in SET_B_FEATURES if c not in CATEGORICAL]

SCENARIOS = [
    ("nhanes_internal", NHANES_CONFIG, NHANES_CONFIG, "NHANES train -> NHANES test"),
    (
        "nhanes_to_knhanes",
        NHANES_CONFIG,
        KNHANES_CONFIG,
        "NHANES train -> KNHANES test (transportability)",
    ),
    (
        "knhanes_to_nhanes",
        KNHANES_CONFIG,
        NHANES_CONFIG,
        "KNHANES train -> NHANES test (reverse transport)",
    ),
]


def _load_hyperparameters(cfg: DatasetConfig) -> dict[str, dict]:
    hp = pd.read_csv(cfg.hp_path)
    return {
        str(r["model"]): json.loads(r["best_params_json"])
        for _, r in hp[hp["weight_spec"] == "unweighted"].iterrows()
    }


def _prep_target_test(
    source_df: pd.DataFrame,
    source_train_idx: np.ndarray,
    target_df: pd.DataFrame,
    target_test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, MedianModeImputer]:
    """Fit imputer on source training fold; return target test X, y."""
    _, _, imputer = _prep_xy(source_df, source_train_idx, features=SET_B_FEATURES)
    sub = encode_categoricals(
        target_df.iloc[target_test_idx][SET_B_FEATURES].copy()
    )
    y_test = advanced_ckm_outcome(target_df.iloc[target_test_idx]).to_numpy()
    X_test = imputer.transform(sub).to_numpy(dtype=float)
    return X_test, y_test, imputer


def _fit_predict(
    model_name: str,
    params: dict,
    source_df: pd.DataFrame,
    source_train_idx: np.ndarray,
    target_df: pd.DataFrame,
    target_test_idx: np.ndarray,
    *,
    seed: int,
    use_gpu: bool,
    device_name: str | None,
) -> np.ndarray:
    X_train_df, y_train, imputer = _prep_xy(
        source_df, source_train_idx, features=SET_B_FEATURES
    )
    X_train = X_train_df.to_numpy(dtype=float)
    X_test, y_test, _ = _prep_target_test(
        source_df, source_train_idx, target_df, target_test_idx
    )
    sw_train = None  # unweighted transportability

    if model_name.startswith("neural_network") or model_name == "ft_transformer":
        return train_torch_model(
            model_name,
            X_train,
            y_train,
            X_test,
            sw_train,
            seed,
            device_name=device_name,
        )

    model = build_model(
        model_name, params, seed, weighted=False, use_gpu=use_gpu
    )
    fitted, platt = _fit_sklearn_model(
        model_name,
        model,
        X_train,
        y_train,
        sw_train,
        seed,
        params=params,
        weighted=False,
        use_gpu=use_gpu,
    )
    return _predict(fitted, platt, X_test)


def _metrics_rows(
    scenario: str,
    description: str,
    train_dataset: str,
    test_dataset: str,
    model_name: str,
    registry: str,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    seed: int,
) -> list[dict]:
    cis = bootstrap_metric_cis(y_test, y_prob, n_boot=N_BOOT, seed=seed)
    rows = []
    for metric, (point, lo, hi) in cis.items():
        rows.append(
            {
                "scenario": scenario,
                "description": description,
                "train_dataset": train_dataset,
                "test_dataset": test_dataset,
                "model": model_name,
                "registry": registry,
                "weight_spec": "unweighted",
                "metric": metric,
                "point_estimate": point,
                "ci_lower": lo,
                "ci_upper": hi,
            }
        )
    return rows


def _phase4_internal_reference(cfg: DatasetConfig, scenario: str) -> list[dict]:
    """KNHANES/NHANES internal validation from Phase 4 metrics (no retrain)."""
    m = pd.read_csv(cfg.metrics_path)
    sub = m[
        (m["dataset"] == cfg.name)
        & (m["weight_spec"] == "unweighted")
    ]
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            {
                "scenario": scenario,
                "description": f"{cfg.name} internal (Phase 4 reference)",
                "train_dataset": cfg.name,
                "test_dataset": cfg.name,
                "model": r["model"],
                "registry": r["registry"],
                "weight_spec": "unweighted",
                "metric": r["metric"],
                "point_estimate": r["point_estimate"],
                "ci_lower": r["ci_lower"],
                "ci_upper": r["ci_upper"],
            }
        )
    return rows


def run_transportability() -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    metrics_path = OUT / "cross_cohort_metrics.csv"

    device_name = resolve_device()
    use_gpu = device_name == "cuda"
    seeds = load_seeds()["phase4"]
    print(f"Phase 5 device: {device_name}")

    completed: set[tuple[str, str]] = set()
    all_rows: list[dict] = []
    if metrics_path.exists():
        existing = pd.read_csv(metrics_path)
        all_rows = existing.to_dict("records")
        completed = {
            (str(r["scenario"]), str(r["model"]))
            for r in existing[existing["metric"] == "auroc"][
                ["scenario", "model"]
            ].drop_duplicates().to_dict("records")
        }

    data = {
        NHANES_CONFIG.name: pd.read_parquet(NHANES_CONFIG.data_path),
        KNHANES_CONFIG.name: pd.read_parquet(KNHANES_CONFIG.data_path),
    }
    splits = {
        NHANES_CONFIG.name: load_primary_split_indices(
            NHANES_CONFIG, data[NHANES_CONFIG.name]
        ),
        KNHANES_CONFIG.name: load_primary_split_indices(
            KNHANES_CONFIG, data[KNHANES_CONFIG.name]
        ),
    }

    for scenario, source_cfg, target_cfg, desc in SCENARIOS:
        print(f"\nScenario: {desc}", flush=True)
        source_train, _ = splits[source_cfg.name]
        _, target_test = splits[target_cfg.name]
        hp = _load_hyperparameters(source_cfg)
        y_test = advanced_ckm_outcome(
            data[target_cfg.name].iloc[target_test]
        ).to_numpy()

        for model_name, registry in MODEL_ORDER:
            key = (scenario, model_name)
            if key in completed:
                print(f"  skip {model_name}", flush=True)
                continue
            print(f"  {model_name}...", flush=True)
            params = hp[model_name]
            y_prob = _fit_predict(
                model_name,
                params,
                data[source_cfg.name],
                source_train,
                data[target_cfg.name],
                target_test,
                seed=seeds["cv_fold_seed"],
                use_gpu=use_gpu,
                device_name=device_name,
            )
            all_rows.extend(
                _metrics_rows(
                    scenario,
                    desc,
                    source_cfg.name,
                    target_cfg.name,
                    model_name,
                    registry,
                    y_test,
                    y_prob,
                    seeds["bootstrap_seed"],
                )
            )
            completed.add(key)
            pd.DataFrame(all_rows).drop_duplicates(
                subset=[
                    "scenario",
                    "model",
                    "weight_spec",
                    "metric",
                ],
                keep="last",
            ).to_csv(metrics_path, index=False)

    # Phase 4 internal references (no retrain)
    for cfg, scen in [
        (NHANES_CONFIG, "nhanes_internal_phase4"),
        (KNHANES_CONFIG, "knhanes_internal_phase4"),
    ]:
        ref_rows = _phase4_internal_reference(cfg, scen)
        all_rows = [r for r in all_rows if r["scenario"] != scen] + ref_rows

    metrics_df = pd.DataFrame(all_rows).drop_duplicates(
        subset=["scenario", "model", "weight_spec", "metric"],
        keep="last",
    )
    metrics_df.to_csv(metrics_path, index=False)
    return metrics_df


def build_summary_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    auroc = metrics_df[metrics_df["metric"] == "auroc"].copy()
    pivot = auroc.pivot_table(
        index="model",
        columns="scenario",
        values="point_estimate",
        aggfunc="first",
    )
    return pivot.reset_index()


def build_logreg_comparison(metrics_df: pd.DataFrame) -> pd.DataFrame:
    auroc = metrics_df[
        (metrics_df["model"] == "logistic_regression")
        & (metrics_df["metric"] == "auroc")
    ][["scenario", "description", "point_estimate", "ci_lower", "ci_upper"]]
    return auroc.sort_values("scenario")


def write_report(metrics_df: pd.DataFrame, summary: pd.DataFrame) -> None:
    logreg = build_logreg_comparison(metrics_df)
    transport = logreg[
        logreg["scenario"].isin(["nhanes_to_knhanes", "nhanes_internal"])
    ]
    nhanes_int = transport[transport["scenario"] == "nhanes_internal"][
        "point_estimate"
    ]
    nhanes_kn = transport[transport["scenario"] == "nhanes_to_knhanes"][
        "point_estimate"
    ]
    if nhanes_int.empty or nhanes_kn.empty:
        degradation = float("nan")
    else:
        degradation = float(nhanes_int.iloc[0] - nhanes_kn.iloc[0])

    lines = [
        "# Phase 5 — Cross-national transportability",
        "",
        "Study anchor: **NHANES** (US). Primary model: **L2 logistic regression** "
        "(unweighted). Weighted SVM excluded from cross-national comparison per "
        "`manuscript/methods_notes.md`.",
        "",
        "## Scenarios",
        "",
        "| Scenario | Train | Test | Role |",
        "| --- | --- | --- | --- |",
        "| `nhanes_internal` | NHANES train | NHANES test | Source-cohort internal validation |",
        "| `nhanes_to_knhanes` | NHANES train | KNHANES test | **Primary transportability** |",
        "| `knhanes_to_nhanes` | KNHANES train | NHANES test | Reverse transport (supplementary) |",
        "| `nhanes_internal_phase4` | — | — | Phase 4 reference (same as internal) |",
        "| `knhanes_internal_phase4` | — | — | KNHANES Phase 4 internal reference |",
        "",
        "Imputation: median/mode fit on **source training fold only**, applied to target test. "
        f"Hyperparameters: unweighted Phase 4 selections. Bootstrap B={N_BOOT}.",
        "",
        "## Primary model — logistic regression AUROC",
        "",
        "| Scenario | AUROC | 95% CI |",
        "| --- | ---: | --- |",
    ]
    for _, row in logreg.iterrows():
        lines.append(
            f"| {row['description']} | {row['point_estimate']:.3f} | "
            f"({row['ci_lower']:.3f}, {row['ci_upper']:.3f}) |"
        )

    lines.extend(
        [
            "",
            f"**Transport degradation (NHANES internal - NHANES to KNHANES):** "
            f"{degradation:+.3f} AUROC.",
            "",
            "## All models — AUROC by scenario (unweighted)",
            "",
        ]
    )
    auroc = metrics_df[metrics_df["metric"] == "auroc"]
    scenarios = [
        "nhanes_internal",
        "nhanes_to_knhanes",
        "knhanes_internal_phase4",
        "knhanes_to_nhanes",
    ]
    header = "| Model | " + " | ".join(scenarios) + " |"
    sep = "| --- | " + " | ".join(["---:"] * len(scenarios)) + " |"
    lines.extend([header, sep])
    for model_name, _ in MODEL_ORDER:
        cells = [model_name]
        for scen in scenarios:
            sub = auroc[
                (auroc["model"] == model_name) & (auroc["scenario"] == scen)
            ]
            cells.append(
                f"{sub['point_estimate'].iloc[0]:.3f}" if len(sub) else "—"
            )
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Outputs",
            "- `cross_cohort_metrics.csv` — all scenarios × models × metrics",
            "- `transportability_auroc_summary.csv` — AUROC pivot table",
            "- `PHASE5_TRANSPORTABILITY_REPORT.md`",
            "",
            "## Status",
            "Phase 5 complete. Lipid-ratio sensitivity and Phase 4 internal validation "
            "prerequisites satisfied.",
        ]
    )
    (OUT / "PHASE5_TRANSPORTABILITY_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def update_phase4_report_next_steps() -> None:
    for path in [
        OUT.parent / "phase4_internal" / "NHANES_PHASE4_REPORT.md",
        OUT.parent / "phase4_internal" / "KNHANES_PHASE4_REPORT.md",
    ]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        text = text.replace(
            "Phase 5 not started.",
            "Phase 5 transportability complete — see "
            "`outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`.",
        )
        text = text.replace(
            "## Next step\nAwait explicit approval before Phase 5 "
            "(cross-national transportability).",
            "## Next step\nPhase 5 complete. See "
            "`outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`.",
        )
        path.write_text(text, encoding="utf-8")


def update_methods_notes(degradation: float, transport_auroc: float) -> None:
    path = ROOT / "manuscript" / "methods_notes.md"
    text = path.read_text(encoding="utf-8")
    block = (
        "## Phase 5 — Cross-national transportability\n\n"
        "Primary model (L2 logistic regression, unweighted) trained on the NHANES "
        "training fold and evaluated on the KNHANES test fold using Phase 4 split "
        "indices. Imputation statistics (median/mode) were fit on NHANES training "
        "data only and applied to KNHANES test participants. Hyperparameters were "
        "those selected in Phase 4 (NHANES unweighted).\n\n"
        f"- NHANES internal test AUROC (Phase 5 re-fit): see "
        f"`outputs/phase5_transportability/PHASE5_TRANSPORTABILITY_REPORT.md`\n"
        f"- NHANES to KNHANES transport AUROC: **{transport_auroc:.3f}**\n"
        f"- Transport degradation (internal − transport): **{degradation:+.3f}**\n\n"
        "Weighted SVM results are excluded from the cross-national comparison; "
        "reverse transport (KNHANES to NHANES) is reported as supplementary.\n"
    )
    if "## Phase 5 — Cross-national transportability" in text:
        start = text.index("## Phase 5 — Cross-national transportability")
        end = text.find("\n## ", start + 1)
        if end == -1:
            end = len(text)
        text = text[:start] + block.rstrip() + text[end:]
    else:
        text = text.rstrip() + "\n\n" + block
    path.write_text(text, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    metrics_df = run_transportability()
    summary = build_summary_table(metrics_df)
    summary.to_csv(OUT / "transportability_auroc_summary.csv", index=False)

    logreg = metrics_df[
        (metrics_df["model"] == "logistic_regression")
        & (metrics_df["metric"] == "auroc")
    ]
    nhanes_int = logreg[logreg["scenario"] == "nhanes_internal"]["point_estimate"]
    transport = logreg[logreg["scenario"] == "nhanes_to_knhanes"]["point_estimate"]
    if nhanes_int.empty or transport.empty:
        raise RuntimeError(
            "Missing logistic_regression AUROC rows for 'nhanes_internal' or "
            "'nhanes_to_knhanes'; cannot compute transport degradation. "
            "Check that both scenarios completed successfully."
        )
    degradation = float(nhanes_int.iloc[0] - transport.iloc[0])

    write_report(metrics_df, summary)
    update_phase4_report_next_steps()
    update_methods_notes(degradation, float(transport.iloc[0]))

    print(f"\nWrote {OUT / 'PHASE5_TRANSPORTABILITY_REPORT.md'}")
    print(f"Primary transport AUROC (logreg): {transport.iloc[0]:.3f}")
    print(f"Transport degradation: {degradation:+.3f}")
    print(f"Elapsed: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
