"""
mbfin.fl.transformer_classifier
───────────────────────────────
Small transformer classifier for local federated transaction modeling.

The class intentionally exposes the same flattened weight-vector interface as
the original logistic regression model. That keeps secure aggregation,
differential privacy noise, masking, and warm-starting unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.metrics import matthews_corrcoef


try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:  # pragma: no cover - exercised only without torch installed
    torch = None
    nn = None

_TorchModule = nn.Module if nn is not None else object


@dataclass
class TrainingResult:
    weights: np.ndarray
    loss_history: list[float] = field(default_factory=list)
    final_loss: float = 0.0
    n_iterations: int = 0
    converged: bool = False


class _FeatureTransformer(_TorchModule):  # type: ignore[misc]
    """
    FT-Transformer-style classifier for tabular transaction features.

    Each scalar feature is treated as a token through a learned per-feature
    scale/bias projection. A CLS token attends over feature tokens, and the CLS
    representation feeds a binary classifier.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feature_scale = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        tokens = x.unsqueeze(-1) * self.feature_scale.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(encoded[:, 0, :]).squeeze(-1)


class LocalTransformerClassifier:
    """Local transformer model with flattened numpy weights for FL aggregation."""

    def __init__(
        self,
        n_features: int,
        alpha: float = 0.01,
        learning_rate: float = 1e-3,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 1,
        dropout: float = 0.1,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        if torch is None or nn is None:
            raise ModuleNotFoundError(
                "PyTorch is required for LocalTransformerClassifier. "
                "Install project requirements after the new torch dependency is added."
            )

        self.n_features = n_features
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)

        self._model = _FeatureTransformer(
            n_features=n_features,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        ).to(self.device)
        self.weight_size = self.weights.shape[0]

    @property
    def weights(self) -> np.ndarray:
        parts = [
            p.detach().cpu().reshape(-1).numpy().astype(np.float64)
            for p in self._model.parameters()
        ]
        return np.concatenate(parts) if parts else np.array([], dtype=np.float64)

    def set_weights(self, w: np.ndarray) -> None:
        if w.shape != (self.weight_size,):
            raise ValueError(f"Expected weights of shape ({self.weight_size},), got {w.shape}")

        offset = 0
        with torch.no_grad():
            for param in self._model.parameters():
                n = param.numel()
                values = torch.as_tensor(w[offset: offset + n], dtype=param.dtype, device=self.device)
                param.copy_(values.reshape(param.shape))
                offset += n

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_iter: int = 25,
        tol: float = 1e-6,
        record_every: int = 5,
    ) -> TrainingResult:
        if X.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X.shape[1]}")

        self._model.train()
        x_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        pos = max(float(y.sum()), 1.0)
        neg = max(float(len(y) - y.sum()), 1.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=self.device))
        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.learning_rate, weight_decay=self.alpha)

        loss_history: list[float] = []
        prev_loss = float("inf")
        converged = False
        final_loss = 0.0

        for i in range(n_iter):
            optimizer.zero_grad(set_to_none=True)
            logits = self._model(x_t)
            loss = loss_fn(logits, y_t)
            loss.backward()
            optimizer.step()

            final_loss = float(loss.detach().cpu().item())
            if i % record_every == 0:
                loss_history.append(final_loss)
                if abs(prev_loss - final_loss) < tol:
                    converged = True
                    break
                prev_loss = final_loss

        return TrainingResult(
            weights=self.weights,
            loss_history=loss_history,
            final_loss=final_loss,
            n_iterations=i + 1,
            converged=converged,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._model.eval()
        with torch.no_grad():
            x_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            return torch.sigmoid(self._model(x_t)).cpu().numpy()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray, threshold: float = 0.5) -> dict:
        y_pred = self.predict(X, threshold)
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0

        return {
            "accuracy": float(np.mean(y_pred == y_true)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mcc": mcc,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "n_fraud_predicted": int(y_pred.sum()),
            "n_fraud_actual": int(y_true.sum()),
        }


def transformer_weight_size(
    n_features: int,
    d_model: int = 16,
    n_heads: int = 2,
    n_layers: int = 1,
    dropout: float = 0.1,
) -> int:
    """Return the flattened parameter size for server/session setup."""
    model = LocalTransformerClassifier(
        n_features=n_features,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    )
    return model.weight_size
