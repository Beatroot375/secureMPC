"""
mbfin.fl.differential_privacy
───────────────────────────────
Differential Privacy mechanisms for federated logistic regression.

Implements output perturbation via the Laplace mechanism following:
    Jayaraman et al. (NeurIPS 2018) "Distributed Learning Without Distress"
    Byrd & Polychroniadou (ICAIF 2020)

Global sensitivity for 1-Lipschitz multi-party FL:
    Δ = 2 / (n * k * α)

where:
    n = number of participating banks
    k = size of the smallest local dataset (min |Dᵢ|)
    α = regularisation parameter

Noise scale: λ = Δ / ε  →  η ~ Laplace(0, λ)
"""
from __future__ import annotations

import numpy as np


def compute_global_sensitivity(
    n_parties: int,
    min_dataset_size: int,
    alpha: float,
) -> float:
    """
    Compute the global sensitivity Δ for the multi-party federated LR setting.

    Args:
        n_parties:        Total number of participating banks (N).
        min_dataset_size: Size of the smallest local dataset (k = min_i |Dᵢ|).
        alpha:            L2 regularisation parameter.

    Returns:
        Global sensitivity Δ = 2 / (n * k * α).
    """
    if n_parties <= 0:
        raise ValueError("n_parties must be > 0")
    if min_dataset_size <= 0:
        raise ValueError("min_dataset_size must be > 0")
    if alpha <= 0:
        raise ValueError("alpha (regularisation) must be > 0")

    return 2.0 / (n_parties * min_dataset_size * alpha)


def compute_noise_scale(sensitivity: float, epsilon: float) -> float:
    """
    Compute Laplace noise scale λ = Δ / ε.

    Args:
        sensitivity: Global sensitivity Δ.
        epsilon:     DP privacy loss parameter ε.

    Returns:
        Laplace scale parameter λ.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    return sensitivity / epsilon


def laplace_noise(
    shape: int | tuple[int, ...],
    scale: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Draw noise from Laplace(0, scale).

    Args:
        shape: Shape of the output noise array.
        scale: Laplace scale parameter λ.
        rng:   Optional numpy Generator for reproducibility in tests.

    Returns:
        Numpy array of Laplace noise with the given shape.
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.laplace(loc=0.0, scale=scale, size=shape)


class DifferentialPrivacyMechanism:
    """
    Encapsulates DP noise generation and ε-budget tracking for one bank.

    Each call to `add_noise` consumes ε from the budget.  After each round,
    call `record_round` to log consumption.  The mechanism is stateless
    regarding the budget — callers should consult `epsilon_remaining` before
    calling `add_noise` if they wish to enforce a hard cap.
    """

    def __init__(
        self,
        epsilon: float,
        alpha: float,
        n_parties: int,
        local_dataset_size: int,
        budget_cap: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """
        Args:
            epsilon:             Privacy loss parameter ε for this bank.
            alpha:               Regularisation parameter α.
            n_parties:           Total number of banks N.
            local_dataset_size:  This bank's current dataset size |Dᵢ|.
            budget_cap:          Optional hard cap on total ε spent (sum over rounds).
            rng:                 Optional numpy Generator for reproducibility.
        """
        self.epsilon = epsilon
        self.alpha = alpha
        self.n_parties = n_parties
        self.local_dataset_size = local_dataset_size
        self.budget_cap = budget_cap
        self._rng = rng or np.random.default_rng()

        self._epsilon_spent: float = 0.0
        self._round_history: list[dict] = []

    # ── Core API ──────────────────────────────────────────────────────────

    def add_noise(
        self,
        weights: np.ndarray,
        min_dataset_size: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """
        Perturb `weights` with calibrated Laplace noise.

        Args:
            weights:          The local model weight vector wᵢ.
            min_dataset_size: Override for k (smallest dataset across all banks).
                              If None, uses self.local_dataset_size.

        Returns:
            (noisy_weights, noise_scale)  where noisy_weights = weights + η
        """
        k = min_dataset_size if min_dataset_size is not None else self.local_dataset_size

        sensitivity = compute_global_sensitivity(self.n_parties, k, self.alpha)
        scale = compute_noise_scale(sensitivity, self.epsilon)

        noise = laplace_noise(weights.shape, scale, self._rng)
        noisy_weights = weights + noise

        self._epsilon_spent += self.epsilon
        return noisy_weights, scale

    @property
    def epsilon_spent(self) -> float:
        return self._epsilon_spent

    @property
    def epsilon_remaining(self) -> float | None:
        if self.budget_cap is None:
            return None
        return max(0.0, self.budget_cap - self._epsilon_spent)

    def budget_exhausted(self) -> bool:
        if self.budget_cap is None:
            return False
        return self._epsilon_spent >= self.budget_cap

    def record_round(self, round_idx: int, noise_scale: float) -> dict:
        record = {
            "round": round_idx,
            "epsilon": self.epsilon,
            "noise_scale": noise_scale,
            "epsilon_spent_cumulative": self._epsilon_spent,
        }
        self._round_history.append(record)
        return record

    def sensitivity_report(self, min_dataset_size: int) -> dict:
        """Return a dict summarising sensitivity and noise parameters."""
        sens = compute_global_sensitivity(self.n_parties, min_dataset_size, self.alpha)
        scale = compute_noise_scale(sens, self.epsilon)
        return {
            "n_parties": self.n_parties,
            "min_dataset_size": min_dataset_size,
            "alpha": self.alpha,
            "epsilon": self.epsilon,
            "sensitivity_delta": sens,
            "laplace_scale_lambda": scale,
        }