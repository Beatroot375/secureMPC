"""
mbfin.fl.mlp_classifier
───────────────────────
Configurable layered neural network for local federated transaction modeling.

The class exposes a flattened numpy weight vector so secure aggregation,
differential privacy noise, masking, and warm-starting remain unchanged.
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


class _LayeredMLP(_TorchModule):  # type: ignore[misc]
    """Feed-forward binary classifier with runtime-configurable hidden layers."""

    def __init__(
        self,
        n_features: int,
        hidden_layers: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = n_features
        for hidden_dim in hidden_layers:
            if hidden_dim <= 0:
                raise ValueError("All hidden layer sizes must be > 0")
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        if x.dim() == 3:
            x = x[:, -1, :]
        return self.network(x).squeeze(-1)


class LocalMLPClassifier:
    """Local configurable MLP with flattened numpy weights for FL aggregation."""

    def __init__(
        self,
        n_features: int,
        alpha: float = 0.01,
        learning_rate: float = 1e-3,
        hidden_layers: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        if torch is None or nn is None:
            raise ModuleNotFoundError(
                "PyTorch is required for LocalMLPClassifier. "
                "Install project requirements after the torch dependency is added."
            )

        self.n_features = n_features
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)

        self._model = _LayeredMLP(
            n_features=n_features,
            hidden_layers=hidden_layers,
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
        feature_dim = X.shape[-1]
        if feature_dim != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {feature_dim}")

        x = X[:, -1, :] if X.ndim == 3 else X
        self._model.train()
        x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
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
        x = X[:, -1, :] if X.ndim == 3 else X
        self._model.eval()
        with torch.no_grad():
            x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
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


def mlp_weight_size(
    n_features: int,
    hidden_layers: tuple[int, ...] = (128, 64),
    dropout: float = 0.1,
) -> int:
    """Return the flattened parameter size for server/session setup."""
    model = LocalMLPClassifier(
        n_features=n_features,
        hidden_layers=hidden_layers,
        dropout=dropout,
    )
    return model.weight_size
