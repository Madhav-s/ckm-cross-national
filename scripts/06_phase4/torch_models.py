"""PyTorch tabular models for Phase 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import resolve_device


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


class TabularMLP(nn.Module):
    def __init__(self, n_features: int, hidden_layers: list[int], dropout: float = 0.4):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = n_features
        for h in hidden_layers:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FTTransformer(nn.Module):
    """Minimal feature-tokenizer transformer for tabular data."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.token_embed = nn.Linear(1, d_model)
        self.feature_bias = nn.Parameter(torch.zeros(n_features, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        tokens = self.token_embed(x.unsqueeze(-1)) + self.feature_bias.unsqueeze(0)
        cls = self.cls.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        out = self.encoder(seq)
        return self.head(out[:, 0, :]).squeeze(-1)


@dataclass
class TorchTrainConfig:
    hidden_layers: list[int]
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 100
    patience: int = 10
    dropout: float = 0.4


def train_torch_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    model: nn.Module,
    cfg: TorchTrainConfig,
    seed: int,
    sample_weight: np.ndarray | None = None,
    device_name: str | None = None,
) -> nn.Module:
    set_torch_seed(seed)
    device_name = device_name or resolve_device()
    device = torch.device(device_name)
    batch_size = max(cfg.batch_size, 256) if device_name == "cuda" else cfg.batch_size
    model = model.to(device)
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    X_va = torch.tensor(X_val, dtype=torch.float32)
    y_va = torch.tensor(y_val, dtype=torch.float32)
    if sample_weight is None:
        w_tr = torch.ones(len(y_tr), dtype=torch.float32)
    else:
        # Survey-weight sensitivity: multiply per-sample BCE; no sklearn-style
        # sample_weight API on the module itself.
        w_tr = torch.tensor(sample_weight, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr, w_tr), batch_size=batch_size, shuffle=True
    )
    opt = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best_state = None
    best_val = float("inf")
    bad = 0
    for _ in range(cfg.max_epochs):
        model.train()
        for xb, yb, wb in train_loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = (loss_fn(logits, yb) * wb).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(X_va.to(device))
            val_loss = loss_fn(val_logits, y_va.to(device)).mean().item()
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_proba_torch(
    model: nn.Module, X: np.ndarray, device_name: str | None = None
) -> np.ndarray:
    device_name = device_name or resolve_device()
    device = torch.device(device_name)
    model.eval()
    model = model.to(device)
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
        return torch.sigmoid(logits).cpu().numpy()
