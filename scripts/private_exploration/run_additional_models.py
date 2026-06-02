"""Block 7: additional model architectures (PRIVATE — not for manuscript).

Run:
    python scripts/private_exploration/run_additional_models.py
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
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from common import SET_B_FEATURES, bootstrap_metric_cis, load_seeds, resolve_device
from metrics_utils import (
    bootstrap_confusion_cis,
    metrics_to_rows,
    plot_confusion_matrix,
    youden_threshold,
)
from phase4_runner import N_BOOT, _prep_xy, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG
from torch_models import TorchTrainConfig, predict_proba_torch, train_torch_classifier

warnings.filterwarnings("ignore")

N_REPLICATES = 5
FIXED_THRESHOLDS = {"fixed_0.3": 0.3, "fixed_0.5": 0.5}


class GRUClassifier(nn.Module):
    def __init__(self, n_features: int = 23, hidden_size: int = 16):
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)
        _, hn = self.gru(h)
        return self.fc(hn[-1]).squeeze(-1)


class BiLSTMClassifier(nn.Module):
    def __init__(self, n_features: int = 23, hidden_size: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)
        _, (hn, _) = self.lstm(h)
        h = torch.cat([hn[0], hn[1]], dim=-1)
        return self.fc(h).squeeze(-1)


class TabularTransformer(nn.Module):
    def __init__(self, n_features: int, d_model: int = 32, nhead: int = 4):
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True, dim_feedforward=64
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=1)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x.unsqueeze(-1))
        h = self.encoder(h)
        return self.fc(h.mean(dim=1)).squeeze(-1)


class MLPBatchNorm(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 8),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _fit_torch_replicates(
    model_factory,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    base_seed: int,
    device_name: str,
    *,
    cfg: TorchTrainConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = cfg or TorchTrainConfig(hidden_layers=[])
    idx = np.arange(len(y_train))
    tr, va = train_test_split(idx, test_size=0.2, random_state=base_seed, stratify=y_train)
    train_preds, test_preds = [], []
    for i in range(N_REPLICATES):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train[tr])
        Xva = scaler.transform(X_train[va])
        Xte = scaler.transform(X_test)
        Xfull = scaler.transform(X_train)
        model = model_factory(X_train.shape[1])
        model = train_torch_classifier(
            Xtr,
            y_train[tr],
            Xva,
            y_train[va],
            model=model,
            cfg=cfg,
            seed=base_seed + i,
            device_name=device_name,
        )
        train_preds.append(predict_proba_torch(model, Xfull, device_name=device_name))
        test_preds.append(predict_proba_torch(model, Xte, device_name=device_name))
    return np.mean(train_preds, axis=0), np.mean(test_preds, axis=0)


def fit_stacking(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    use_gpu: bool,
    hp_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import json

    from phase4_runner import _fit_sklearn_model, _predict, build_model

    hp_map = {
        str(r["model"]): json.loads(r["best_params_json"])
        for _, r in pd.read_csv(hp_path)[
            pd.read_csv(hp_path)["weight_spec"] == "unweighted"
        ].iterrows()
    }
    X_df, y_arr, imputer = _prep_xy(df, train_idx)
    X = X_df.to_numpy(float)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.zeros((len(train_idx), 4))
    base_models = [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    ]
    fitted_models = []
    for j, name in enumerate(base_models):
        fold_pred = np.zeros(len(train_idx))
        m = build_model(name, hp_map[name], seed, weighted=False, use_gpu=use_gpu)
        fitted, platt = _fit_sklearn_model(
            name,
            m,
            X,
            y_arr,
            None,
            seed,
            params=hp_map[name],
            weighted=False,
            use_gpu=use_gpu,
        )
        fitted_models.append((fitted, platt))
        for tr, va in skf.split(X, y_arr):
            m_fold = build_model(name, hp_map[name], seed, weighted=False, use_gpu=use_gpu)
            fit_f, pl_f = _fit_sklearn_model(
                name,
                m_fold,
                X[tr],
                y_arr[tr],
                None,
                seed,
                params=hp_map[name],
                weighted=False,
                use_gpu=use_gpu,
            )
            oof[va, j] = _predict(fit_f, pl_f, X[va])
    meta = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)
    meta.fit(oof, y_arr)
    p_train = meta.predict_proba(oof)[:, 1]
    X_test_df, y_test, _ = _prep_xy(df, test_idx, imputer)
    Xt = X_test_df.to_numpy(float)
    test_stack = np.column_stack(
        [_predict(f, pl, Xt) for f, pl in fitted_models]
    )
    p_test = meta.predict_proba(test_stack)[:, 1]
    return y_arr, p_train, y_test, p_test


def try_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        from tabpfn import TabPFNClassifier

        clf = TabPFNClassifier(device="cpu")
        clf.fit(X_train, y_train)
        return (
            clf.predict_proba(X_train)[:, 1],
            clf.predict_proba(X_test)[:, 1],
        )
    except Exception:
        return None


def evaluate_model(
    dataset: str,
    model_name: str,
    y_train: np.ndarray,
    p_train: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    seed: int,
    cm_dir: Path,
) -> list[dict]:
    rows = []
    prefix = dataset.lower()
    for ttype, tval in FIXED_THRESHOLDS.items():
        cis = bootstrap_confusion_cis(
            y_test, p_test, tval, n_boot=N_BOOT, seed=seed
        )
        rows.extend(
            metrics_to_rows(dataset, model_name, ttype, tval, cis)
        )
        plot_confusion_matrix(
            y_test,
            p_test,
            tval,
            f"{model_name} {ttype}",
            cm_dir / f"{prefix}_{model_name}_{ttype}.png",
        )
    t_y = youden_threshold(y_train, p_train)
    cis = bootstrap_confusion_cis(
        y_test, p_test, t_y, n_boot=N_BOOT, seed=seed
    )
    rows.extend(
        metrics_to_rows(dataset, model_name, "youden_train", t_y, cis)
    )
    plot_confusion_matrix(
        y_test,
        p_test,
        t_y,
        f"{model_name} youden",
        cm_dir / f"{prefix}_{model_name}_youden_train.png",
    )
    auroc = float(roc_auc_score(y_test, p_test))
    for r in rows:
        r["auroc"] = auroc
    return rows


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cm_dir = OUT / "additional_models_confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    device_name = resolve_device()
    use_gpu = device_name == "cuda"
    notes = [
        "# ADDITIONAL MODELS NOTES",
        "",
        "**PRIVATE EXPLORATION ONLY — NOT FOR MANUSCRIPT INCLUSION**",
        "",
    ]
    all_rows = []

    tabpfn_ok = False
    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        df = pd.read_parquet(cfg.data_path)
        tr, te = load_primary_split_indices(cfg, df)
        X_tr_df, y_tr, imp = _prep_xy(df, tr)
        X_te_df, y_te, _ = _prep_xy(df, te, imp)
        X_tr, X_te = X_tr_df.to_numpy(float), X_te_df.to_numpy(float)

        torch_models = [
            ("gru", lambda n: GRUClassifier(n, 16)),
            ("bilstm", lambda n: BiLSTMClassifier(n, 16)),
            (
                "transformer_encoder",
                lambda n: TabularTransformer(n, d_model=32, nhead=4),
            ),
            ("mlp_batchnorm", lambda n: MLPBatchNorm(n)),
        ]
        tf_cfg = TorchTrainConfig(
            hidden_layers=[], lr=1e-4, max_epochs=150, patience=15
        )
        for name, factory in torch_models:
            print(f"{cfg.name}: {name}...")
            cfg_train = tf_cfg if name == "transformer_encoder" else TorchTrainConfig(hidden_layers=[])
            p_tr, p_te = _fit_torch_replicates(
                factory,
                X_tr,
                y_tr,
                X_te,
                seeds["torch_seed"],
                device_name,
                cfg=cfg_train,
            )
            all_rows.extend(
                evaluate_model(
                    cfg.name,
                    name,
                    y_tr,
                    p_tr,
                    y_te,
                    p_te,
                    seeds["bootstrap_seed"],
                    cm_dir,
                )
            )

        print(f"{cfg.name}: stacking ensemble...")
        y_tr_s, p_tr_s, y_te_s, p_te_s = fit_stacking(
            df, tr, te, seeds["cv_fold_seed"], use_gpu, cfg.hp_path
        )
        all_rows.extend(
            evaluate_model(
                cfg.name,
                "stacking_ensemble",
                y_tr_s,
                p_tr_s,
                y_te_s,
                p_te_s,
                seeds["bootstrap_seed"],
                cm_dir,
            )
        )

        if not tabpfn_ok:
            print(f"{cfg.name}: TabPFN attempt...")
            tabpfn_res = try_tabpfn(X_tr, y_tr, X_te)
            if tabpfn_res is not None:
                tabpfn_ok = True
                p_tr_tab, p_te_tab = tabpfn_res
                if "- TabPFN:" not in "\n".join(notes):
                    notes.append("- TabPFN: installed and evaluated.")
                all_rows.extend(
                    evaluate_model(
                        cfg.name,
                        "tabpfn",
                        y_tr,
                        p_tr_tab,
                        y_te,
                        p_te_tab,
                        seeds["bootstrap_seed"],
                        cm_dir,
                    )
                )
            else:
                if "- TabPFN:" not in "\n".join(notes):
                    notes.append("- TabPFN: not available (install failed or runtime error).")

    pd.DataFrame(all_rows).to_csv(OUT / "additional_models_metrics.csv", index=False)
    notes.append("")
    notes.append(f"Completed in {(time.time() - t0) / 60:.1f} min.")
    (OUT / "ADDITIONAL_MODELS_NOTES.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("Block 7 done.")


if __name__ == "__main__":
    main()
