"""F1 improvement pass for CKD/CVD (Steps 1-6).

Run:
    python scripts/10_ckd_cvd/run_f1_improvement.py
    python scripts/10_ckd_cvd/run_f1_improvement.py --step 1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
PRED_DIR = OUT / "predictions"
FI_DIR = OUT / "feature_importance"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import load_seeds, resolve_device
from f1_threshold_utils import (
    append_f1_optimal_rows,
    evaluate_at_threshold,
    f1_at_threshold,
    f1_optimal_threshold,
)
from feature_sets import feature_list_for_outcome
from interaction_features import add_interaction_columns
from metrics_utils import youden_threshold
from model_runner import fit_model_probs, load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import MODEL_ORDER, N_BOOT, _weights, load_primary_split_indices
from prep_data import get_outcome_y, prep_xy_custom
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

PRIMARY_OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}
OUTCOME_LABELS = {
    "ckd_lab": "CKD-lab",
    "cvd": "CVD",
    "stage4_ckm": "Stage4_CKM",
}


def _load_preds(cohort: str, outcome: str, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = PRED_DIR / f"{cohort}_{outcome}_{model}.csv"
    df = pd.read_csv(path)
    return df[df.split == "train"], df[df.split == "test"]


def _sw(cfg, df: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    w = _weights(cfg, df, idx, weighted=True)
    return w if w is not None else np.ones(len(idx), dtype=float)


def step1_thresholds(seeds: dict) -> pd.DataFrame:
    """F1-optimal threshold sweep on saved predictions; append to metrics CSVs."""
    cache_rows: list[dict] = []
    by_outcome: dict[str, list[dict]] = {o: [] for o in PRIMARY_OUTCOMES}

    for ckey, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw_test = _sw(cfg, df, test_idx)
        train_idx, _ = load_primary_split_indices(cfg, df)
        sw_train = _sw(cfg, df, train_idx)

        for outcome in PRIMARY_OUTCOMES:
            cohort_rows: list[dict] = []
            for model_name, _ in MODEL_ORDER:
                tr, te = _load_preds(cfg.output_prefix, outcome, model_name)
                y_tr = tr.true_label.to_numpy(dtype=int)
                y_te = te.true_label.to_numpy(dtype=int)
                p_tr_u = tr.predicted_probability.to_numpy(dtype=float)
                p_te_u = te.predicted_probability.to_numpy(dtype=float)
                p_tr_w = tr.predicted_probability_weighted.to_numpy(dtype=float)
                p_te_w = te.predicted_probability_weighted.to_numpy(dtype=float)

                for ws, p_tr, p_te, sw_tr, sw_te in [
                    ("unweighted", p_tr_u, p_te_u, None, None),
                    ("weighted", p_tr_w, p_te_w, sw_train, sw_test),
                ]:
                    rows, tval = evaluate_at_threshold(
                        y_tr, p_tr, y_te, p_te,
                        sw_train=sw_tr, sw_test=sw_te,
                        n_boot=N_BOOT, seed=seeds["bootstrap_seed"],
                        dataset=cfg.output_prefix,
                        outcome=outcome,
                        model=model_name,
                        weight_spec=ws,
                        use_f1_optimal=True,
                    )
                    cohort_rows.extend(rows)
                    by_outcome[outcome].extend(rows)
                    cache_rows.append({
                        "cohort": cfg.output_prefix,
                        "outcome": outcome,
                        "model": model_name,
                        "weight_spec": ws,
                        "f1_optimal_threshold": tval,
                    })
                print(f"Step1 {cfg.output_prefix} {outcome} {model_name}", flush=True)

            append_f1_optimal_rows(
                OUT / f"threshold_metrics_{outcome}_{cfg.output_prefix}.csv",
                cohort_rows,
            )

    for outcome in PRIMARY_OUTCOMES:
        append_f1_optimal_rows(
            OUT / f"threshold_metrics_{outcome}_all.csv",
            by_outcome[outcome],
        )

    cache = pd.DataFrame(cache_rows)
    cache.to_csv(OUT / "f1_optimal_thresholds.csv", index=False)
    print(f"Step 1 done -> f1_optimal_thresholds.csv ({len(cache)} rows)", flush=True)
    return cache


def _f1_from_metrics(outcome: str, cohort: str, model: str, ttype: str, ws: str = "unweighted") -> float | None:
    p = OUT / f"threshold_metrics_{outcome}_{cohort}.csv"
    if not p.exists():
        return None
    m = pd.read_csv(p)
    sub = m[
        (m.model == model)
        & (m.threshold_type == ttype)
        & (m.weight_spec == ws)
        & (m.metric == "f1")
    ]
    return float(sub.iloc[0].point_estimate) if len(sub) else None


def step2_class_balance(seeds: dict, use_gpu: bool, device: str | None) -> pd.DataFrame:
    """Compare primary LR/RF/MLP vs balanced MLP refit."""
    rows: list[dict] = []
    for ckey, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        outcomes_df = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)

        for outcome in PRIMARY_OUTCOMES:
            y = get_outcome_y(outcomes_df, outcome)
            features = feature_list_for_outcome(outcome)
            hp = load_hp_map(cfg.hp_path).get("neural_network_shallow", {"hidden_layers": [16]})
            primary_mlp_f1_opt: float | None = None

            for spec_name, model in [
                ("primary_lr", "logistic_regression"),
                ("primary_rf", "random_forest"),
                ("primary_mlp", "neural_network_shallow"),
            ]:
                tr, te = _load_preds(cfg.output_prefix, outcome, model)
                y_tr = tr.true_label.to_numpy(dtype=int)
                y_te = te.true_label.to_numpy(dtype=int)
                p_tr = tr.predicted_probability.to_numpy(dtype=float)
                p_te = te.predicted_probability.to_numpy(dtype=float)
                note = (
                    "LR/RF primary already use sklearn class_weight=balanced"
                    if spec_name in ("primary_lr", "primary_rf") else ""
                )
                for ttype, tval in [
                    ("youden_train", youden_threshold(y_tr, p_tr)),
                    ("f1_optimal", f1_optimal_threshold(y_tr, p_tr)[0]),
                ]:
                    f1_u = f1_at_threshold(y_te, p_te, tval)
                    row = {
                        "outcome": outcome,
                        "cohort": cfg.output_prefix,
                        "model_spec": spec_name,
                        "threshold_type": ttype,
                        "f1_unweighted": f1_u,
                        "notes": note,
                    }
                    if spec_name == "primary_mlp" and ttype == "f1_optimal":
                        primary_mlp_f1_opt = f1_u
                        row["delta_vs_primary_mlp"] = 0.0
                    rows.append(row)

            _, p_bal_tr, _, p_bal_te = fit_model_probs(
                cfg, df, train_idx, test_idx, y, features,
                "neural_network_shallow", hp,
                seed=seeds["torch_seed"], use_gpu=use_gpu, device_name=device,
                weighted=False, balanced_torch=True,
            )
            y_tr = y[train_idx]
            y_te = y[test_idx]
            for ttype, tval in [
                ("youden_train", youden_threshold(y_tr, p_bal_tr)),
                ("f1_optimal", f1_optimal_threshold(y_tr, p_bal_tr)[0]),
            ]:
                f1_u = f1_at_threshold(y_te, p_bal_te, tval)
                row = {
                    "outcome": outcome,
                    "cohort": cfg.output_prefix,
                    "model_spec": "balanced_mlp",
                    "threshold_type": ttype,
                    "f1_unweighted": f1_u,
                    "notes": "balanced_torch=True refit",
                }
                if ttype == "f1_optimal" and primary_mlp_f1_opt is not None:
                    delta = f1_u - primary_mlp_f1_opt
                    row["delta_vs_primary_mlp"] = delta
                    row["flag_improvement_ge_0.03"] = delta >= 0.03
                rows.append(row)
            print(f"Step2 {cfg.output_prefix} {outcome}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "class_balance_comparison.csv", index=False)
    print("Step 2 done -> class_balance_comparison.csv", flush=True)
    return out


def _plot_feature_importance(
    model,
    feature_names: list[str],
    title: str,
    path: Path,
    *,
    top_n: int = 15,
) -> None:
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return
    idx = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(range(len(idx)), imp[idx][::-1])
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx[::-1]])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def step3_tree_vs_lr(seeds: dict, use_gpu: bool, device: str | None) -> pd.DataFrame:
    """Compare XGB/LGBM vs LR; plot importances when tree beats LR by >= 0.03."""
    rows: list[dict] = []
    FI_DIR.mkdir(parents=True, exist_ok=True)

    for ckey, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        outcomes_df = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)

        for outcome in PRIMARY_OUTCOMES:
            y = get_outcome_y(outcomes_df, outcome)
            features = feature_list_for_outcome(outcome)
            lr_f1_y = _f1_from_metrics(outcome, cfg.output_prefix, "logistic_regression", "youden_train")
            lr_f1_o = _f1_from_metrics(outcome, cfg.output_prefix, "logistic_regression", "f1_optimal")

            for tree in ["xgboost", "lightgbm"]:
                f1_y = _f1_from_metrics(outcome, cfg.output_prefix, tree, "youden_train")
                f1_o = _f1_from_metrics(outcome, cfg.output_prefix, tree, "f1_optimal")
                delta = (f1_o - lr_f1_o) if f1_o is not None and lr_f1_o is not None else np.nan
                triggered = bool(delta >= 0.03) if np.isfinite(delta) else False
                rows.append({
                    "outcome": outcome,
                    "cohort": cfg.output_prefix,
                    "model": tree,
                    "lr_f1_youden": lr_f1_y,
                    "lr_f1_optimal": lr_f1_o,
                    "tree_f1_youden": f1_y,
                    "tree_f1_optimal": f1_o,
                    "delta_f1_optimal_vs_lr": delta,
                    "flag_beat_lr_ge_0.03": triggered,
                    "importance_png": "",
                })

                if triggered:
                    hp = load_hp_map(cfg.hp_path).get(tree, {})
                    X_train_df, _, imputer = prep_xy_custom(
                        df, train_idx, y[train_idx], features
                    )
                    feat_names = list(X_train_df.columns)
                    from phase4_runner import _fit_sklearn_model, build_model

                    X_train = X_train_df.to_numpy(dtype=float)
                    model = build_model(tree, hp, seeds["torch_seed"], weighted=False, use_gpu=use_gpu)
                    fitted, _ = _fit_sklearn_model(
                        tree, model, X_train, y[train_idx], None, seeds["torch_seed"],
                        params=hp, weighted=False, use_gpu=use_gpu,
                    )
                    png = FI_DIR / f"{cfg.output_prefix}_{outcome}_{tree}.png"
                    _plot_feature_importance(
                        fitted, feat_names,
                        f"{cfg.output_prefix} {outcome} {tree}",
                        png,
                    )
                    rows[-1]["importance_png"] = str(png.relative_to(OUT))
                    print(f"Step3 importance {png.name}", flush=True)

            print(f"Step3 {cfg.output_prefix} {outcome}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tree_vs_lr_comparison.csv", index=False)
    print(f"Step 3 done -> tree_vs_lr_comparison.csv", flush=True)
    return out


def step4_interaction_lr(seeds: dict) -> pd.DataFrame:
    """Refit LR with interaction terms."""
    rows: list[dict] = []
    for ckey, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        outcomes_df = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        C = float(load_hp_map(cfg.hp_path).get("logistic_regression", {}).get("C", 1.0))

        for outcome in PRIMARY_OUTCOMES:
            y = get_outcome_y(outcomes_df, outcome)
            features = feature_list_for_outcome(outcome)
            X_tr_df, y_tr, imputer = prep_xy_custom(df, train_idx, y[train_idx], features)
            X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imputer)
            X_tr_df = add_interaction_columns(X_tr_df, outcome)
            X_te_df = add_interaction_columns(X_te_df, outcome)

            lr = LogisticRegression(
                penalty="l2", C=C, solver="lbfgs", max_iter=5000,
                class_weight="balanced", random_state=seeds["torch_seed"],
            )
            lr.fit(X_tr_df.to_numpy(dtype=float), y_tr)
            p_tr = lr.predict_proba(X_tr_df.to_numpy(dtype=float))[:, 1]
            p_te = lr.predict_proba(X_te_df.to_numpy(dtype=float))[:, 1]

            t_opt, _ = f1_optimal_threshold(y_tr, p_tr)
            f1_int = f1_at_threshold(y_te, p_te, t_opt)
            auroc_int = roc_auc_score(y_te, p_te)
            baseline_f1 = _f1_from_metrics(outcome, cfg.output_prefix, "logistic_regression", "f1_optimal")
            baseline_auroc = None
            mpath = OUT / f"threshold_metrics_{outcome}_{cfg.output_prefix}.csv"
            if mpath.exists():
                m = pd.read_csv(mpath)
                sub = m[
                    (m.model == "logistic_regression")
                    & (m.threshold_type == "probabilistic")
                    & (m.metric == "auroc")
                    & (m.weight_spec == "unweighted")
                ]
                if len(sub):
                    baseline_auroc = float(sub.iloc[0].point_estimate)

            rows.append({
                "outcome": outcome,
                "cohort": cfg.output_prefix,
                "auroc_baseline_lr": baseline_auroc,
                "auroc_interaction_lr": auroc_int,
                "delta_auroc": auroc_int - baseline_auroc if baseline_auroc is not None else np.nan,
                "f1_optimal_baseline_lr": baseline_f1,
                "f1_optimal_interaction_lr": f1_int,
                "delta_f1": f1_int - baseline_f1 if baseline_f1 is not None else np.nan,
                "f1_optimal_threshold": t_opt,
                "n_interaction_features": X_tr_df.shape[1] - len(features),
            })
            print(f"Step4 {cfg.output_prefix} {outcome}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "interaction_lr_results.csv", index=False)
    print("Step 4 done -> interaction_lr_results.csv", flush=True)
    return out


def step5_smote_lr(seeds: dict) -> pd.DataFrame:
    """Refit LR with SMOTE on training set only."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        import subprocess
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "imbalanced-learn",
            "--break-system-packages",
        ])
        from imblearn.over_sampling import SMOTE

    rows: list[dict] = []
    smote = SMOTE(random_state=seeds["torch_seed"])

    for ckey, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        outcomes_df = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        C = float(load_hp_map(cfg.hp_path).get("logistic_regression", {}).get("C", 1.0))

        for outcome in PRIMARY_OUTCOMES:
            y = get_outcome_y(outcomes_df, outcome)
            features = feature_list_for_outcome(outcome)
            X_tr_df, y_tr, imputer = prep_xy_custom(df, train_idx, y[train_idx], features)
            X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imputer)

            X_res, y_res = smote.fit_resample(X_tr_df.to_numpy(dtype=float), y_tr)
            lr = LogisticRegression(
                penalty="l2", C=C, solver="lbfgs", max_iter=5000,
                class_weight="balanced", random_state=seeds["torch_seed"],
            )
            lr.fit(X_res, y_res)
            p_tr = lr.predict_proba(X_res)[:, 1]
            p_te = lr.predict_proba(X_te_df.to_numpy(dtype=float))[:, 1]

            t_opt, _ = f1_optimal_threshold(y_res, p_tr)
            f1_smote = f1_at_threshold(y_te, p_te, t_opt)
            baseline_f1 = _f1_from_metrics(outcome, cfg.output_prefix, "logistic_regression", "f1_optimal")

            rows.append({
                "outcome": outcome,
                "cohort": cfg.output_prefix,
                "f1_optimal_baseline_lr": baseline_f1,
                "f1_optimal_smote_lr": f1_smote,
                "delta_f1": f1_smote - baseline_f1 if baseline_f1 is not None else np.nan,
                "f1_optimal_threshold": t_opt,
                "train_n_after_smote": len(y_res),
                "train_n_before_smote": len(y_tr),
            })
            print(f"Step5 {cfg.output_prefix} {outcome}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "smote_results.csv", index=False)
    print(f"Step 5 done -> smote_results.csv", flush=True)
    return out


def step6_summary(
    class_bal: pd.DataFrame,
    tree_cmp: pd.DataFrame,
    interaction: pd.DataFrame,
    smote: pd.DataFrame,
) -> None:
    """Write F1_IMPROVEMENT_SUMMARY.md."""
    summary_rows: list[dict] = []

    for outcome in PRIMARY_OUTCOMES:
        for ckey in CONFIGS:
            baseline = _f1_from_metrics(outcome, ckey, "logistic_regression", "youden_train")
            f1_opt_lr = _f1_from_metrics(outcome, ckey, "logistic_regression", "f1_optimal")

            candidates: list[tuple[str, float]] = []
            if f1_opt_lr is not None:
                candidates.append(("lr_f1_optimal_threshold", f1_opt_lr))
            if baseline is not None:
                candidates.append(("lr_youden", baseline))

            # Best tree at f1_optimal
            if not tree_cmp.empty:
                sub = tree_cmp[
                    (tree_cmp.outcome == outcome) & (tree_cmp.cohort == ckey)
                ]
                for _, r in sub.iterrows():
                    if pd.notna(r.get("tree_f1_optimal")):
                        candidates.append((f"{r['model']}_f1_optimal", float(r["tree_f1_optimal"])))

            # Balanced MLP
            if not class_bal.empty:
                sub = class_bal[
                    (class_bal.outcome == outcome)
                    & (class_bal.cohort == ckey)
                    & (class_bal.model_spec == "balanced_mlp")
                    & (class_bal.threshold_type == "f1_optimal")
                ]
                if len(sub):
                    candidates.append(("balanced_mlp", float(sub.iloc[0]["f1_unweighted"])))

            # Interaction LR
            if not interaction.empty:
                sub = interaction[
                    (interaction.outcome == outcome) & (interaction.cohort == ckey)
                ]
                if len(sub) and pd.notna(sub.iloc[0]["f1_optimal_interaction_lr"]):
                    candidates.append((
                        "interaction_lr",
                        float(sub.iloc[0]["f1_optimal_interaction_lr"]),
                    ))

            # SMOTE LR
            if not smote.empty:
                sub = smote[(smote.outcome == outcome) & (smote.cohort == ckey)]
                if len(sub) and pd.notna(sub.iloc[0]["f1_optimal_smote_lr"]):
                    candidates.append(("smote_lr", float(sub.iloc[0]["f1_optimal_smote_lr"])))

            best_method, best_f1 = max(candidates, key=lambda x: x[1]) if candidates else ("none", np.nan)
            delta = best_f1 - baseline if baseline is not None and np.isfinite(best_f1) else np.nan

            flags = []
            if f1_opt_lr is not None and baseline is not None and f1_opt_lr > baseline:
                flags.append("f1_optimal_beats_youden_lr")
            bal_flags = class_bal[
                (class_bal.outcome == outcome)
                & (class_bal.cohort == ckey)
                & (class_bal.model_spec == "balanced_mlp")
                & (class_bal.threshold_type == "f1_optimal")
                & (class_bal.get("flag_improvement_ge_0.03", False) == True)
            ] if "flag_improvement_ge_0.03" in class_bal.columns else pd.DataFrame()
            if len(bal_flags):
                flags.append("balanced_mlp_ge_0.03")
            tree_flags = tree_cmp[
                (tree_cmp.outcome == outcome)
                & (tree_cmp.cohort == ckey)
                & (tree_cmp.get("flag_beat_lr_ge_0.03", False) == True)
            ] if "flag_beat_lr_ge_0.03" in tree_cmp.columns else pd.DataFrame()
            if len(tree_flags):
                flags.append("tree_beats_lr_ge_0.03")

            summary_rows.append({
                "outcome": OUTCOME_LABELS.get(outcome, outcome),
                "cohort": ckey.upper(),
                "baseline_lr_f1_youden": baseline,
                "lr_f1_optimal": f1_opt_lr,
                "best_f1": best_f1,
                "best_method": best_method,
                "delta_vs_baseline_youden": delta,
                "flags": "; ".join(flags),
            })

    sdf = pd.DataFrame(summary_rows)
    lines = [
        "# F1 Improvement Summary (CKD/CVD)",
        "",
        "Focused optimization pass using saved predictions, F1-optimal thresholds,",
        "balanced MLP refit, tree comparison, interaction LR, and SMOTE LR.",
        "",
        "## Results table",
        "",
        sdf.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
    ]

    # Narrative bullets
    if sdf["lr_f1_optimal"].notna().any() and sdf["baseline_lr_f1_youden"].notna().any():
        improved = sdf[sdf["lr_f1_optimal"] > sdf["baseline_lr_f1_youden"]]
        lines.append(
            f"- **F1-optimal vs Youden (LR):** {len(improved)}/{len(sdf)} outcome×cohort cells "
            "improved with train F1-optimal thresholding."
        )

    mlp_flags = class_bal[class_bal.get("flag_improvement_ge_0.03", False) == True] if not class_bal.empty and "flag_improvement_ge_0.03" in class_bal.columns else pd.DataFrame()
    lines.append(
        f"- **Balanced MLP:** {len(mlp_flags)} cells with ≥0.03 F1 gain over primary MLP at F1-optimal. "
        "Primary LR/RF already use sklearn `class_weight='balanced'`."
    )

    tree_flags = tree_cmp[tree_cmp.get("flag_beat_lr_ge_0.03", False) == True] if not tree_cmp.empty else pd.DataFrame()
    lines.append(
        f"- **Trees vs LR:** {len(tree_flags)} cells where XGB/LGBM beat LR F1-optimal by ≥0.03 "
        f"(feature importance PNGs in `feature_importance/` when triggered)."
    )

    if not interaction.empty:
        int_wins = interaction[interaction["delta_f1"] > 0]
        lines.append(
            f"- **Interaction LR:** {len(int_wins)}/{len(interaction)} cells improved F1 vs baseline LR."
        )

    if not smote.empty:
        smote_wins = smote[smote["delta_f1"] > 0]
        lines.append(
            f"- **SMOTE LR:** {len(smote_wins)}/{len(smote)} cells improved F1 vs baseline LR."
        )

    lines.extend([
        "",
        "- **Survey-weighted F1** is often lower than unweighted; threshold optimization uses separate specs per weight type.",
        "",
        "## Output files",
        "- `f1_optimal_thresholds.csv` — cached optimal thresholds",
        "- `class_balance_comparison.csv`",
        "- `tree_vs_lr_comparison.csv`",
        "- `interaction_lr_results.csv`",
        "- `smote_results.csv`",
        "- Appended `f1_optimal` rows in `threshold_metrics_*.csv`",
    ])

    path = OUT / "F1_IMPROVEMENT_SUMMARY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Step 6 done -> {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=0, help="Run single step (1-6); 0 = all")
    args = ap.parse_args()

    seeds = load_seeds()["phase4"]
    device = resolve_device()
    use_gpu = device == "cuda"

    steps = {
        1: lambda: step1_thresholds(seeds),
        2: lambda: step2_class_balance(seeds, use_gpu, device),
        3: lambda: step3_tree_vs_lr(seeds, use_gpu, device),
        4: lambda: step4_interaction_lr(seeds),
        5: lambda: step5_smote_lr(seeds),
    }

    cache = pd.DataFrame()
    class_bal = pd.DataFrame()
    tree_cmp = pd.DataFrame()
    interaction = pd.DataFrame()
    smote = pd.DataFrame()

    if args.step in (0, 1):
        cache = step1_thresholds(seeds)
    elif (OUT / "f1_optimal_thresholds.csv").exists():
        cache = pd.read_csv(OUT / "f1_optimal_thresholds.csv")

    if args.step in (0, 2):
        class_bal = step2_class_balance(seeds, use_gpu, device)
    elif (OUT / "class_balance_comparison.csv").exists():
        class_bal = pd.read_csv(OUT / "class_balance_comparison.csv")

    if args.step in (0, 3):
        if cache.empty and (OUT / "f1_optimal_thresholds.csv").exists():
            cache = pd.read_csv(OUT / "f1_optimal_thresholds.csv")
        tree_cmp = step3_tree_vs_lr(seeds, use_gpu, device)
    elif (OUT / "tree_vs_lr_comparison.csv").exists():
        tree_cmp = pd.read_csv(OUT / "tree_vs_lr_comparison.csv")

    if args.step in (0, 4):
        interaction = step4_interaction_lr(seeds)
    elif (OUT / "interaction_lr_results.csv").exists():
        interaction = pd.read_csv(OUT / "interaction_lr_results.csv")

    if args.step in (0, 5):
        smote = step5_smote_lr(seeds)
    elif (OUT / "smote_results.csv").exists():
        smote = pd.read_csv(OUT / "smote_results.csv")

    if args.step in (0, 6):
        if class_bal.empty and (OUT / "class_balance_comparison.csv").exists():
            class_bal = pd.read_csv(OUT / "class_balance_comparison.csv")
        if tree_cmp.empty and (OUT / "tree_vs_lr_comparison.csv").exists():
            tree_cmp = pd.read_csv(OUT / "tree_vs_lr_comparison.csv")
        if interaction.empty and (OUT / "interaction_lr_results.csv").exists():
            interaction = pd.read_csv(OUT / "interaction_lr_results.csv")
        if smote.empty and (OUT / "smote_results.csv").exists():
            smote = pd.read_csv(OUT / "smote_results.csv")
        step6_summary(class_bal, tree_cmp, interaction, smote)

    if args.step not in (0, 1, 2, 3, 4, 5, 6):
        raise SystemExit(f"Unknown step {args.step}")

    print("F1 improvement pass complete.", flush=True)


if __name__ == "__main__":
    main()
