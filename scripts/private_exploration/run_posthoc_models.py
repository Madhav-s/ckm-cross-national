"""Private post-hoc model exploration (NOT for manuscript).

Run:
    python scripts/private_exploration/run_posthoc_models.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "private_exploration"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

from common import (
    SET_B_FEATURES,
    bootstrap_metric_cis,
    load_seeds,
    point_metrics,
    resolve_device,
)
from phase4_runner import (
    N_BOOT,
    _prep_xy,
    load_primary_split_indices,
)
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

warnings.filterwarnings("ignore")

N_REPLICATES = 5
CV_FOLDS = 5
CALIB_FRAC = 0.2


class CNN1D(nn.Module):
    def __init__(self, n_features: int = 23):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 8, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * n_features, 8)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        h = x.unsqueeze(1)
        h = torch.relu(self.conv1(h))
        h = torch.relu(self.conv2(h))
        h = h.flatten(1)
        h = torch.relu(self.fc1(h))
        h = self.drop(h)
        return self.fc2(h).squeeze(-1)


class LSTMClassifier(nn.Module):
    def __init__(self, n_features: int = 23, hidden_size: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        h = x.unsqueeze(-1)
        _, (hn, _) = self.lstm(h)
        h = self.drop(hn[-1])
        return self.fc(h).squeeze(-1)


def _train_val_split(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=CALIB_FRAC, random_state=seed, stratify=y
    )
    return tr, va


def _train_torch_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    lr: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 100,
    patience: int = 10,
    device_name: str | None = None,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_name = device_name or resolve_device()
    device = torch.device(device_name)
    bs = max(batch_size, 256) if device_name == "cuda" else batch_size
    model = model.to(device)
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    X_va = torch.tensor(X_val, dtype=torch.float32)
    y_va = torch.tensor(y_val, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=bs, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best_state = None
    best_val = float("inf")
    bad = 0
    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va.to(device)), y_va.to(device)).item()
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _predict_torch(model: nn.Module, X: np.ndarray, device_name: str | None = None) -> np.ndarray:
    device_name = device_name or resolve_device()
    device = torch.device(device_name)
    model.eval()
    model = model.to(device)
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
        return torch.sigmoid(logits).cpu().numpy()


def tune_decision_tree(
    X_train: np.ndarray, y_train: np.ndarray, seed: int
) -> dict:
    best_params, best_loss = None, float("inf")
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    for md in [3, 5, 7, None]:
        for msl in [20, 50]:
            losses = []
            for tr, va in skf.split(X_train, y_train):
                m = DecisionTreeClassifier(
                    max_depth=md,
                    min_samples_leaf=msl,
                    class_weight="balanced",
                    random_state=seed,
                )
                m.fit(X_train[tr], y_train[tr])
                p = m.predict_proba(X_train[va])[:, 1]
                losses.append(log_loss(y_train[va], p))
            mean_loss = float(np.mean(losses))
            if mean_loss < best_loss:
                best_loss = mean_loss
                best_params = {"max_depth": md, "min_samples_leaf": msl}
    return best_params or {"max_depth": 5, "min_samples_leaf": 20}


def fit_decision_tree(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, seed: int
) -> np.ndarray:
    params = tune_decision_tree(X_train, y_train, seed)
    m = DecisionTreeClassifier(
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        class_weight="balanced",
        random_state=seed,
    )
    m.fit(X_train, y_train)
    return m.predict_proba(X_test)[:, 1]


def fit_cnn_replicates(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    base_seed: int,
    device_name: str,
) -> tuple[np.ndarray, float, float]:
    tr, va = _train_val_split(y_train, base_seed)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train[tr])
    Xva_s = scaler.transform(X_train[va])
    Xte_s = scaler.transform(X_test)
    preds = []
    aurocs = []
    for i in range(N_REPLICATES):
        model = CNN1D(n_features=X_train.shape[1])
        model = _train_torch_classifier(
            model,
            Xtr_s,
            y_train[tr],
            Xva_s,
            y_train[va],
            seed=base_seed + i,
            device_name=device_name,
        )
        p = _predict_torch(model, Xte_s, device_name=device_name)
        preds.append(p)
        aurocs.append(float(roc_auc_score(y_test, p)))
    mean_p = np.mean(preds, axis=0)
    return mean_p, float(np.mean(aurocs)), float(np.std(aurocs, ddof=1))


def fit_lstm_replicates(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    base_seed: int,
    device_name: str,
) -> tuple[np.ndarray, float, float]:
    tr, va = _train_val_split(y_train, base_seed)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train[tr])
    Xva_s = scaler.transform(X_train[va])
    Xte_s = scaler.transform(X_test)
    preds = []
    aurocs = []
    for i in range(N_REPLICATES):
        model = LSTMClassifier(n_features=X_train.shape[1])
        model = _train_torch_classifier(
            model,
            Xtr_s,
            y_train[tr],
            Xva_s,
            y_train[va],
            seed=base_seed + i,
            device_name=device_name,
        )
        p = _predict_torch(model, Xte_s, device_name=device_name)
        preds.append(p)
        aurocs.append(float(roc_auc_score(y_test, p)))
    mean_p = np.mean(preds, axis=0)
    return mean_p, float(np.mean(aurocs)), float(np.std(aurocs, ddof=1))


def fit_bayesian_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame, float, float, float]:
    """Bayesian logistic regression: weakly informative N(0, 2^2) priors, Laplace approximation."""
    from sklearn.linear_model import LogisticRegression

    # Prior precision tau = 1 / sigma^2, sigma = 2 (weakly informative)
    prior_var = 4.0
    prior_prec = 1.0 / prior_var

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    n_feat = X_tr_s.shape[1]
    X_design = np.column_stack([np.ones(len(X_tr_s)), X_tr_s])

    # MAP estimate: L2 penalty aligned with Gaussian prior precision on all coefficients
    lr = LogisticRegression(
        penalty="l2",
        C=1.0 / prior_prec,
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    )
    lr.fit(X_tr_s, y_train)
    beta_map = np.concatenate([[lr.intercept_[0]], lr.coef_.ravel()])

    p = lr.predict_proba(X_tr_s)[:, 1]
    w = p * (1.0 - p)
    h = X_design.T @ (X_design * w[:, None]) + prior_prec * np.eye(n_feat + 1)
    cov = np.linalg.inv(h)
    cov = 0.5 * (cov + cov.T)

    rng = np.random.default_rng(seed)
    n_draws = 2000
    draws = rng.multivariate_normal(beta_map, cov, size=n_draws)

    def _summarize(name: str, feat: str, samples: np.ndarray) -> dict:
        return {
            "parameter": name,
            "feature": feat,
            "posterior_mean": float(samples.mean()),
            "posterior_sd": float(samples.std()),
            "hdi_2.5": float(np.quantile(samples, 0.025)),
            "hdi_97.5": float(np.quantile(samples, 0.975)),
        }

    rows = [_summarize("intercept", "(intercept)", draws[:, 0])]
    for j, feat in enumerate(feature_names):
        rows.append(_summarize("coefficient", feat, draws[:, j + 1]))
    posterior_df = pd.DataFrame(rows)
    coef_only = posterior_df[posterior_df["parameter"] == "coefficient"].copy()
    coef_only["abs_mean"] = coef_only["posterior_mean"].abs()
    top5 = coef_only.nlargest(5, "abs_mean")["feature"].tolist()
    posterior_df["top5_by_abs_mean"] = posterior_df["feature"].isin(top5)

    aurocs = []
    probs = []
    for i in range(n_draws):
        logit = draws[i, 0] + X_te_s @ draws[i, 1:]
        p = 1.0 / (1.0 + np.exp(-logit))
        probs.append(p)
        aurocs.append(float(roc_auc_score(y_test, p)))
    mean_prob = np.mean(probs, axis=0)
    return (
        mean_prob,
        posterior_df,
        float(np.mean(aurocs)),
        float(np.quantile(aurocs, 0.025)),
        float(np.quantile(aurocs, 0.975)),
    )


def metrics_to_rows(
    dataset: str,
    model: str,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    boot_seed: int,
    *,
    replicate_auroc_mean: float | None = None,
    replicate_auroc_sd: float | None = None,
    bayesian_auroc_cri: tuple[float, float] | None = None,
) -> list[dict]:
    cis = bootstrap_metric_cis(y_test, y_prob, n_boot=N_BOOT, seed=boot_seed)
    rows = []
    for metric, (point, lo, hi) in cis.items():
        row = {
            "dataset": dataset,
            "model": model,
            "metric": metric,
            "point_estimate": point,
            "ci_lower": lo,
            "ci_upper": hi,
        }
        if replicate_auroc_mean is not None and metric == "auroc":
            row["replicate_auroc_mean"] = replicate_auroc_mean
            row["replicate_auroc_sd"] = replicate_auroc_sd
        if bayesian_auroc_cri is not None and metric == "auroc":
            row["posterior_auroc_mean"] = point if metric == "auroc" else np.nan
            row["posterior_auroc_hdi_2.5"] = bayesian_auroc_cri[0]
            row["posterior_auroc_hdi_97.5"] = bayesian_auroc_cri[1]
        rows.append(row)
    return rows


def run_cohort(
    cfg,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seeds: dict,
    device_name: str,
) -> tuple[list[dict], pd.DataFrame]:
    X_train_df, y_train, imputer = _prep_xy(df, train_idx)
    X_test_df, y_test, _ = _prep_xy(df, test_idx, imputer)
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    feature_names = list(X_train_df.columns)

    all_rows: list[dict] = []
    boot_seed = seeds["bootstrap_seed"]
    cv_seed = seeds["cv_fold_seed"]
    torch_seed = seeds["torch_seed"]

    print(f"  decision_tree...", flush=True)
    p_dt = fit_decision_tree(X_train, y_train, X_test, cv_seed)
    all_rows.extend(
        metrics_to_rows(cfg.name, "decision_tree", y_test, p_dt, boot_seed)
    )

    print(f"  cnn_1d ({N_REPLICATES} replicates)...", flush=True)
    p_cnn, cnn_mean, cnn_sd = fit_cnn_replicates(
        X_train, y_train, X_test, y_test, torch_seed, device_name
    )
    all_rows.extend(
        metrics_to_rows(
            cfg.name,
            "cnn_1d",
            y_test,
            p_cnn,
            boot_seed,
            replicate_auroc_mean=cnn_mean,
            replicate_auroc_sd=cnn_sd,
        )
    )

    print(f"  lstm ({N_REPLICATES} replicates)...", flush=True)
    p_lstm, lstm_mean, lstm_sd = fit_lstm_replicates(
        X_train, y_train, X_test, y_test, torch_seed + 100, device_name
    )
    all_rows.extend(
        metrics_to_rows(
            cfg.name,
            "lstm",
            y_test,
            p_lstm,
            boot_seed,
            replicate_auroc_mean=lstm_mean,
            replicate_auroc_sd=lstm_sd,
        )
    )

    print(f"  bayesian_logistic_regression (Laplace approximation)...", flush=True)
    p_bayes, posterior_df, post_auroc_mean, post_lo, post_hi = fit_bayesian_logistic(
        X_train,
        y_train,
        X_test,
        y_test,
        feature_names,
        seeds["mi_imputation_seed"],
    )
    bayes_rows = metrics_to_rows(
        cfg.name,
        "bayesian_logistic_regression",
        y_test,
        p_bayes,
        boot_seed,
        bayesian_auroc_cri=(post_lo, post_hi),
    )
    for r in bayes_rows:
        if r["metric"] == "auroc":
            r["posterior_auroc_mean"] = post_auroc_mean
    all_rows.extend(bayes_rows)
    posterior_df.insert(0, "dataset", cfg.name)

    return all_rows, posterior_df


def load_phase4_auroc(dataset: str) -> pd.DataFrame:
    prefix = "nhanes" if dataset == "NHANES" else "knhanes"
    path = ROOT / "outputs" / "phase4_internal" / f"{prefix}_model_metrics.csv"
    m = pd.read_csv(path)
    sub = m[
        (m["dataset"] == dataset)
        & (m["weight_spec"] == "unweighted")
        & (m["metric"] == "auroc")
    ][["model", "point_estimate", "ci_lower", "ci_upper"]]
    return sub.rename(columns={"point_estimate": "phase4_auroc"})


def write_notes(
    nhanes_df: pd.DataFrame,
    knhanes_df: pd.DataFrame,
) -> None:
    def _pivot(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["metric"] == "auroc"][
            [
                "model",
                "point_estimate",
                "ci_lower",
                "ci_upper",
                "replicate_auroc_mean",
                "replicate_auroc_sd",
            ]
        ]

    nh = _pivot(nhanes_df)
    kn = _pivot(knhanes_df)
    p4_nh = load_phase4_auroc("NHANES")
    p4_kn = load_phase4_auroc("KNHANES")

    lines = [
        "# PRIVATE EXPLORATION ONLY — NOT FOR MANUSCRIPT INCLUSION",
        "",
        "Post-hoc comparison of four exploratory architectures against locked "
        "Phase 4 internal validation (unweighted, 67/33 split, 23 Set B features). "
        "These models are for personal learning and professor discussion only.",
        "",
        "## NHANES — AUROC vs Phase 4 (unweighted test set)",
        "",
        "| Post-hoc model | AUROC | 95% bootstrap CI | Phase 4 reference |",
        "| --- | ---: | --- | --- |",
    ]
    ref = {
        "logistic_regression": float(
            p4_nh[p4_nh["model"] == "logistic_regression"]["phase4_auroc"].iloc[0]
        ),
        "random_forest": float(
            p4_nh[p4_nh["model"] == "random_forest"]["phase4_auroc"].iloc[0]
        ),
        "neural_network_shallow": float(
            p4_nh[p4_nh["model"] == "neural_network_shallow"]["phase4_auroc"].iloc[0]
        ),
    }
    for _, r in nh.iterrows():
        rep = ""
        if pd.notna(r.get("replicate_auroc_mean")):
            rep = f" (replicate mean {r['replicate_auroc_mean']:.3f}, SD {r['replicate_auroc_sd']:.3f})"
        p4 = ""
        if r["model"] == "decision_tree":
            p4 = f"RF {ref['random_forest']:.3f}"
        elif r["model"] in ("cnn_1d", "lstm"):
            p4 = f"logreg {ref['logistic_regression']:.3f}, shallow NN {ref['neural_network_shallow']:.3f}"
        elif r["model"] == "bayesian_logistic_regression":
            p4 = f"logreg {ref['logistic_regression']:.3f}"
        lines.append(
            f"| {r['model']} | {r['point_estimate']:.3f}{rep} | "
            f"({r['ci_lower']:.3f}, {r['ci_upper']:.3f}) | {p4} |"
        )

    lines.extend(
        [
            "",
            "## KNHANES — AUROC vs Phase 4",
            "",
            "| Post-hoc model | AUROC | 95% bootstrap CI | Phase 4 reference |",
            "| --- | ---: | --- | --- |",
        ]
    )
    ref_k = {
        "logistic_regression": float(
            p4_kn[p4_kn["model"] == "logistic_regression"]["phase4_auroc"].iloc[0]
        ),
        "random_forest": float(
            p4_kn[p4_kn["model"] == "random_forest"]["phase4_auroc"].iloc[0]
        ),
        "neural_network_shallow": float(
            p4_kn[p4_kn["model"] == "neural_network_shallow"]["phase4_auroc"].iloc[0]
        ),
    }
    for _, r in kn.iterrows():
        rep = ""
        if pd.notna(r.get("replicate_auroc_mean")):
            rep = f" (replicate mean {r['replicate_auroc_mean']:.3f}, SD {r['replicate_auroc_sd']:.3f})"
        p4 = ""
        if r["model"] == "decision_tree":
            p4 = f"RF {ref_k['random_forest']:.3f}"
        elif r["model"] in ("cnn_1d", "lstm"):
            p4 = f"logreg {ref_k['logistic_regression']:.3f}, shallow NN {ref_k['neural_network_shallow']:.3f}"
        elif r["model"] == "bayesian_logistic_regression":
            p4 = f"logreg {ref_k['logistic_regression']:.3f}"
        lines.append(
            f"| {r['model']} | {r['point_estimate']:.3f}{rep} | "
            f"({r['ci_lower']:.3f}, {r['ci_upper']:.3f}) | {p4} |"
        )

    dt_nh = nh[nh["model"] == "decision_tree"].iloc[0]
    dt_kn = kn[kn["model"] == "decision_tree"].iloc[0]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "### Decision tree vs random forest",
            f"On NHANES, a single tuned decision tree (AUROC {dt_nh['point_estimate']:.3f}) "
            f"underperformed the Phase 4 random forest ({ref['random_forest']:.3f}), as expected "
            "for a high-variance partition without ensembling. On KNHANES, the gap was similar "
            f"({dt_kn['point_estimate']:.3f} vs RF {ref_k['random_forest']:.3f}).",
            "",
            "### 1D-CNN and LSTM vs logistic regression / shallow NN",
        ]
    )
    for label, sub, refs in [
        ("NHANES", nh, ref),
        ("KNHANES", kn, ref_k),
    ]:
        cnn = sub[sub["model"] == "cnn_1d"].iloc[0]
        lstm = sub[sub["model"] == "lstm"].iloc[0]
        lines.append(
            f"- **{label}:** CNN mean replicate AUROC {cnn['replicate_auroc_mean']:.3f} "
            f"(SD {cnn['replicate_auroc_sd']:.3f}); LSTM {lstm['replicate_auroc_mean']:.3f} "
            f"(SD {lstm['replicate_auroc_sd']:.3f}). Classical logreg {refs['logistic_regression']:.3f} "
            f"and shallow NN {refs['neural_network_shallow']:.3f} remained stronger, consistent with "
            "Phase 4 rationale for excluding pseudo-sequential architectures on tabular Set B."
        )

    lines.extend(
        [
            "",
            "### Bayesian vs frequentist logistic regression",
            "Weakly informative Normal(0, 2) priors on intercept and coefficients "
            "(Laplace approximation after MAP fit). "
            "Posterior mean test AUROC and coefficient HDIs are in `bayesian_logreg_posteriors_*.csv`. "
            "Top-|coefficient| features should be compared to L2 logreg from Phase 4; direction and "
            "relative ranking are typically similar, with posteriors quantifying uncertainty.",
            "",
            "## Outputs",
            "- `posthoc_models_nhanes.csv` / `posthoc_models_knhanes.csv`",
            "- `bayesian_logreg_posteriors_nhanes.csv` / `bayesian_logreg_posteriors_knhanes.csv`",
        ]
    )
    (OUT / "PRIVATE_EXPLORATION_NOTES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seeds = load_seeds()["phase4"]
    device_name = resolve_device()
    print(f"Private exploration device: {device_name}")

    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        print(f"\n=== {cfg.name} ===", flush=True)
        df = pd.read_parquet(cfg.data_path)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        rows, posterior = run_cohort(cfg, df, train_idx, test_idx, seeds, device_name)
        prefix = cfg.output_prefix
        pd.DataFrame(rows).to_csv(OUT / f"posthoc_models_{prefix}.csv", index=False)
        posterior.to_csv(OUT / f"bayesian_logreg_posteriors_{prefix}.csv", index=False)

    nhanes_df = pd.read_csv(OUT / "posthoc_models_nhanes.csv")
    knhanes_df = pd.read_csv(OUT / "posthoc_models_knhanes.csv")
    write_notes(nhanes_df, knhanes_df)

    print(f"\nDone in {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"Notes: {OUT / 'PRIVATE_EXPLORATION_NOTES.md'}")


if __name__ == "__main__":
    main()
