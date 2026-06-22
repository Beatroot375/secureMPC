"""
mbfin.fl.logistic_regression
─────────────────────────────
Regularised logistic regression for federated learning.

Each bank trains a local model on its own transaction data, then
shares (encrypted, noisy) weights with the aggregation server.

Follows the formulation in Byrd & Polychroniadou (ICAIF 2020) §2.3:

    wᵢ = argmin_w  (1/tᵢ) Σₖ log(1 + exp(−yₖ f(xₖ)))  +  (α/2)‖w‖²

where f(xₖ) = wᵀxₖ and the optimisation uses full-batch gradient descent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.metrics import matthews_corrcoef


# ── Sigmoid ───────────────────────────────────────────────────────────────────

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid:  σ(z) = 1 / (1 + exp(−z))."""
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )


# ── Loss / gradient ───────────────────────────────────────────────────────────

def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, alpha: float = 0.0) -> float:
    """
    Regularised logistic loss:
        L = (1/n) Σᵢ log(1 + exp(−yᵢ wᵀxᵢ)) + (α/2)‖w‖²
    Labels y must be ±1.
    """
    scores = y * (X @ w)
    # log(1 + exp(-scores)) — stable version
    loss = np.mean(np.log1p(np.exp(-scores)))
    loss += (alpha / 2.0) * np.dot(w, w)
    return float(loss)


def logistic_gradient(
    w: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.0,
) -> np.ndarray:
    """
    Gradient of regularised logistic loss w.r.t. w.
    Labels y must be ±1.
    """
    n = X.shape[0]
    scores = y * (X @ w)
    coeff = -y * sigmoid(-scores)     # (n,)
    grad = (X.T @ coeff) / n          # (d,)
    grad += alpha * w                  # regularisation
    return grad


# ── Training record ───────────────────────────────────────────────────────────

@dataclass
class TrainingResult:
    weights: np.ndarray
    loss_history: list[float] = field(default_factory=list)
    final_loss: float = 0.0
    n_iterations: int = 0
    converged: bool = False


# ── Logistic Regression Trainer ───────────────────────────────────────────────

class LocalLogisticRegression:
    """
    Vectorised logistic regression trainer for one FL round.

    Usage:
        trainer = LocalLogisticRegression(n_features=29, alpha=0.01, lr=0.01)
        trainer.set_weights(global_weights)          # warm-start from global model
        result = trainer.fit(X_local, y_local, n_iter=250)
        local_weights = result.weights
    """

    def __init__(
        self,
        n_features: int,
        alpha: float = 0.01,
        learning_rate: float = 0.01,
    ) -> None:
        self.n_features = n_features
        self.alpha = alpha
        self.learning_rate = learning_rate
        self._w: np.ndarray = np.zeros(n_features, dtype=np.float64)

    @property
    def weights(self) -> np.ndarray:
        return self._w.copy()

    def set_weights(self, w: np.ndarray) -> None:
        if w.shape != (self.n_features,):
            raise ValueError(f"Expected weights of shape ({self.n_features},), got {w.shape}")
        self._w = w.copy()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_iter: int = 250,
        tol: float = 1e-6,
        record_every: int = 10,
    ) -> TrainingResult:
        """
        Run `n_iter` steps of gradient descent.

        Args:
            X:            Feature matrix (n_samples, n_features).
            y:            Binary labels in {0, 1}.
            n_iter:       Maximum number of gradient steps.
            tol:          Early stopping tolerance on loss change.
            record_every: How often to append loss to history.

        Returns:
            TrainingResult with final weights and loss history.
        """
        if X.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X.shape[1]}")

        # Convert {0,1} labels → {-1,+1} for the logistic formulation
        y_signed = 2.0 * y - 1.0

        w = self._w.copy()
        loss_history: list[float] = []
        prev_loss = float("inf")
        converged = False

        for i in range(n_iter):
            grad = logistic_gradient(w, X, y_signed, self.alpha)
            w = w - self.learning_rate * grad

            if i % record_every == 0:
                loss = logistic_loss(w, X, y_signed, self.alpha)
                loss_history.append(loss)
                if abs(prev_loss - loss) < tol:
                    converged = True
                    break
                prev_loss = loss

        self._w = w
        final_loss = logistic_loss(w, X, y_signed, self.alpha)

        return TrainingResult(
            weights=w.copy(),
            loss_history=loss_history,
            final_loss=final_loss,
            n_iterations=i + 1,
            converged=converged,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(y=1 | X) for each row."""
        return sigmoid(X @ self._w)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions (0 or 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray, threshold: float = 0.5) -> dict:
        """Compute classification metrics including MCC (preferred for imbalanced data)."""
        y_pred = self.predict(X, threshold)
        proba = self.predict_proba(X)

        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0

        return {
            "accuracy":  float(np.mean(y_pred == y_true)),
            "precision": precision,
            "recall":    recall,
            "f1":        f1,
            "mcc":       mcc,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n_fraud_predicted": int(y_pred.sum()),
            "n_fraud_actual":    int(y_true.sum()),
        }