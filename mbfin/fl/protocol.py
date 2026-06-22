"""
mbfin.fl.protocol
──────────────────
Implementation of Protocol ΠPPFL from Byrd & Polychroniadou (ICAIF 2020).

This module ties together:
  • Local logistic regression training
  • Differential privacy (Laplace output perturbation)
  • MPC pairwise weight masking

It is used by the bank ML worker (mbfin.client.worker) and by the
in-process simulation runner (mbfin.simulation).

Protocol per iteration:
  1. Each Pᵢ trains local LR on Dᵢ (250 gradient steps)
  2. Each Pᵢ perturbs weights: w̃ᵢ = wᵢ + ηᵢ  (Laplace DP noise)
  3. Each Pᵢ masks weights:    ȳᵢ = w̃ᵢ + Σⱼ>ᵢ rᵢⱼ − Σₖ<ᵢ rₖᵢ  (mod p)
  4. Server computes:          W  = (Σ ȳᵢ mod p) / N
  5. All banks receive W and warm-start next round.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from mbfin.crypto.diffie_hellman import PairwiseKeyManager
from mbfin.fl.differential_privacy import DifferentialPrivacyMechanism
from mbfin.fl.logistic_regression import LocalLogisticRegression
from mbfin.fl.lstm_classifier import LocalLSTMClassifier
from mbfin.fl.mlp_classifier import LocalMLPClassifier
from mbfin.fl.transformer_classifier import LocalTransformerClassifier, TrainingResult
from mbfin.utils.log_config import get_logger

logger = get_logger(__name__)

# Modular arithmetic bound — large enough that wrapping never affects float values
# in practice (weights are O(1), masks are O(2^32), p is O(2^64))
MOD_P: float = float(2**64)


@dataclass
class RoundMetrics:
    """Timing and accuracy metrics for a single FL round."""
    round_idx: int
    bank_id: str
    training_time_ms: float
    noise_time_ms: float
    masking_time_ms: float
    total_time_ms: float
    local_train_loss: float
    n_local_samples: int
    epsilon_this_round: float
    noise_scale: float


@dataclass
class ProtocolConfig:
    bank_id: str
    peer_ids: list[str]
    n_features: int
    epsilon: float
    alpha: float
    input_dim: Optional[int] = None
    learning_rate: float = 0.01
    local_iterations: int = 250
    batch_size: int = 1000
    warm_start: bool = True
    mod_p: float = MOD_P
    model_type: str = "lstm"
    mlp_hidden_layers: tuple[int, ...] = (128, 64)
    mlp_dropout: float = 0.1
    lstm_hidden_size: int = 32
    lstm_num_layers: int = 1
    lstm_dropout: float = 0.0
    transformer_d_model: int = 16
    transformer_n_heads: int = 2
    transformer_n_layers: int = 1
    transformer_dropout: float = 0.1


class BankProtocolEngine:
    """
    Encapsulates the full ΠPPFL protocol logic for one bank participant.

    Lifecycle:
      1. Instantiate with config.
      2. Call setup_keys() → publishes DH public keys.
      3. Call register_peer_keys() when server forwards peer public keys.
      4. For each round: call run_round(X, y) → returns masked weight vector.
      5. Call receive_global_model(W) to update local model.
    """

    def __init__(self, config: ProtocolConfig) -> None:
        self.config = config
        input_dim = config.input_dim or config.n_features
        if config.model_type == "lstm":
            self._lr = LocalLSTMClassifier(
                n_features=input_dim,
                alpha=config.alpha,
                learning_rate=config.learning_rate,
                hidden_size=config.lstm_hidden_size,
                num_layers=config.lstm_num_layers,
                dropout=config.lstm_dropout,
            )
        elif config.model_type == "mlp":
            self._lr = LocalMLPClassifier(
                n_features=input_dim,
                alpha=config.alpha,
                learning_rate=config.learning_rate,
                hidden_layers=config.mlp_hidden_layers,
                dropout=config.mlp_dropout,
            )
        elif config.model_type == "transformer":
            self._lr = LocalTransformerClassifier(
                n_features=input_dim,
                alpha=config.alpha,
                learning_rate=config.learning_rate,
                d_model=config.transformer_d_model,
                n_heads=config.transformer_n_heads,
                n_layers=config.transformer_n_layers,
                dropout=config.transformer_dropout,
            )
        elif config.model_type == "logistic":
            self._lr = LocalLogisticRegression(
                n_features=input_dim,
                alpha=config.alpha,
                learning_rate=config.learning_rate,
            )
        else:
            raise ValueError(f"Unknown model_type: {config.model_type!r}")

        if self._lr.weights.shape != (config.n_features,):
            raise ValueError(
                f"Model weight vector has shape {self._lr.weights.shape}; "
                f"expected ({config.n_features},)"
            )
        self._dp: Optional[DifferentialPrivacyMechanism] = None
        self._key_manager: Optional[PairwiseKeyManager] = None
        self._round_idx: int = 0
        self._metrics_history: list[RoundMetrics] = []
        self._ready: bool = False

    # ── Setup phase (run once) ─────────────────────────────────────────────

    def setup_keys(self) -> dict[str, bytes]:
        """
        Initialise the pairwise key manager and return public keys
        for all peer relationships (to be forwarded via server).
        """
        self._key_manager = PairwiseKeyManager(
            bank_id=self.config.bank_id,
            peer_ids=self.config.peer_ids,
        )
        pub_keys = self._key_manager.all_public_keys()
        logger.info("DH public keys generated", bank=self.config.bank_id, n_peers=len(self.config.peer_ids))
        return pub_keys

    def register_peer_keys(self, peer_public_keys: dict[str, bytes]) -> None:
        """
        Accept peer public keys forwarded by the server and derive shared keys.
        Marks the engine as ready once all peers have been registered.
        """
        if self._key_manager is None:
            raise RuntimeError("Call setup_keys() before register_peer_keys()")

        for peer_id, pk_bytes in peer_public_keys.items():
            self._key_manager.register_peer_public_key(peer_id, pk_bytes)

        if self._key_manager.all_peers_registered():
            self._ready = True
            logger.info("All peer keys registered — engine ready", bank=self.config.bank_id)

    def initialise_dp(self, n_parties: int, local_dataset_size: int) -> None:
        """Initialise the DP mechanism (call after all banks have joined the session)."""
        self._dp = DifferentialPrivacyMechanism(
            epsilon=self.config.epsilon,
            alpha=self.config.alpha,
            n_parties=n_parties,
            local_dataset_size=local_dataset_size,
        )

    # ── Per-round training and masking ────────────────────────────────────

    def run_round(
        self,
        X: np.ndarray,
        y: np.ndarray,
        min_dataset_size: Optional[int] = None,
    ) -> tuple[np.ndarray, RoundMetrics]:
        """
        Execute one full protocol round for this bank.

        Steps:
          1. Train local logistic regression on (X, y).
          2. Apply Laplace DP noise to weights.
          3. Apply MPC pairwise mask.
          4. Return masked, noisy weight vector ȳᵢ.

        Args:
            X:                 Local training features (batch_size × n_features).
            y:                 Local binary labels (batch_size,).
            min_dataset_size:  k = min_i |Dᵢ| across all banks (for sensitivity).
                               If None, uses len(X).

        Returns:
            (masked_weights, metrics)
        """
        if not self._ready:
            raise RuntimeError("Engine not ready — call setup_keys() and register_peer_keys() first")
        if self._dp is None:
            raise RuntimeError("DP not initialised — call initialise_dp() first")

        k = min_dataset_size or len(X)
        t0 = time.perf_counter()

        # ── Step 1: Local training ─────────────────────────────────────────
        train_start = time.perf_counter()
        train_result: TrainingResult = self._lr.fit(X, y, n_iter=self.config.local_iterations)
        train_time_ms = (time.perf_counter() - train_start) * 1000

        w_i = train_result.weights  # (n_features,)

        # ── Step 2: Differential privacy ──────────────────────────────────
        noise_start = time.perf_counter()
        noisy_weights, noise_scale = self._dp.add_noise(w_i, min_dataset_size=k)
        noise_time_ms = (time.perf_counter() - noise_start) * 1000

        # ── Step 3: MPC masking ───────────────────────────────────────────
        mask_start = time.perf_counter()
        aggregate_mask = self._key_manager.compute_aggregate_mask(self.config.n_features)
        masked = np.fmod(noisy_weights + aggregate_mask, self.config.mod_p)
        mask_time_ms = (time.perf_counter() - mask_start) * 1000

        total_time_ms = (time.perf_counter() - t0) * 1000

        metrics = RoundMetrics(
            round_idx=self._round_idx,
            bank_id=self.config.bank_id,
            training_time_ms=train_time_ms,
            noise_time_ms=noise_time_ms,
            masking_time_ms=mask_time_ms,
            total_time_ms=total_time_ms,
            local_train_loss=train_result.final_loss,
            n_local_samples=len(X),
            epsilon_this_round=self.config.epsilon,
            noise_scale=noise_scale,
        )
        self._metrics_history.append(metrics)

        logger.debug(
            "Round completed",
            bank=self.config.bank_id,
            round=self._round_idx,
            loss=f"{train_result.final_loss:.6f}",
            train_ms=f"{train_time_ms:.1f}",
            noise_ms=f"{noise_time_ms:.1f}",
            mask_ms=f"{mask_time_ms:.1f}",
        )

        return masked, metrics

    def receive_global_model(self, global_weights: np.ndarray) -> None:
        """
        Accept the aggregated global model from the server.
        If warm_start is enabled, seed the next round's local model from W.
        """
        if self.config.warm_start:
            self._lr.set_weights(global_weights)
        self._round_idx += 1
        logger.debug("Global model received", bank=self.config.bank_id, round=self._round_idx)

    # ── Inference ──────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return self._lr.predict(X, threshold)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        return self._lr.evaluate(X, y)

    # ── Accessors ──────────────────────────────────────────────────────────

    @property
    def current_weights(self) -> np.ndarray:
        return self._lr.weights

    @property
    def round_index(self) -> int:
        return self._round_idx

    @property
    def metrics_history(self) -> list[RoundMetrics]:
        return list(self._metrics_history)


# ── Server-side aggregation ────────────────────────────────────────────────────

def aggregate_masked_weights(
    masked_weights_list: list[np.ndarray],
    mod_p: float = MOD_P,
) -> np.ndarray:
    """
    Server-side aggregation:  W = (Σᵢ ȳᵢ  mod p) / N

    The pairwise MPC masks cancel in the sum because for each pair (i, j),
    bank i added rᵢⱼ and bank j subtracted rᵢⱼ (or vice versa), so
    the net contribution of all masks is zero.

    Args:
        masked_weights_list: List of ȳᵢ vectors from each bank.
        mod_p:               Modular arithmetic bound p.

    Returns:
        Global weight vector W.
    """
    if not masked_weights_list:
        raise ValueError("No weights to aggregate")

    total = np.zeros_like(masked_weights_list[0], dtype=np.float64)
    for yw in masked_weights_list:
        total = np.fmod(total + yw, mod_p)

    n = len(masked_weights_list)
    return total / n
