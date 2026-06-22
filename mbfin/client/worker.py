"""
mbfin.client.worker
────────────────────
Bank ML worker node — the client-side process that each bank runs.

Responsibilities:
  1. Connect to the aggregation server and join a session.
  2. Perform one-time DH key exchange via the server relay.
  3. For each FL round:
     a. Sample a local training batch from the bank's database.
     b. Run the ΠPPFL protocol engine (train → DP noise → MPC mask).
     c. Submit masked weights to the aggregation server.
     d. Block for the global model; warm-start next round.
  4. Write structured audit logs after each round.
  5. Evaluate the final global model on a local holdout set.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np

from mbfin.audit.logger import AuditLogger
from mbfin.fl.protocol import BankProtocolEngine, ProtocolConfig
from mbfin.utils.log_config import get_logger
from mbfin.utils.serialization import make_nonce

logger = get_logger(__name__)


@dataclass
class WorkerConfig:
    bank_id: str
    session_id: str
    server_address: str
    epsilon: float
    alpha: float
    n_features: int
    input_dim: int | None = None
    batch_size: int = 1000
    local_iterations: int = 250
    learning_rate: float = 0.01
    warm_start: bool = True
    audit_log_dir: str = "./audit_logs"
    observer_endpoint: str = ""
    round_timeout_sec: float = 300.0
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


class BankMLWorker:
    """
    Orchestrates the full FL participation lifecycle for one bank.

    In production each bank deploys this as a containerised service that
    reads transactions from their local PostgreSQL replica.  In simulation
    mode, data is passed directly rather than read from a database.
    """

    def __init__(
        self,
        config: WorkerConfig,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        server_servicer=None,      # direct reference for in-process simulation
        key_exchange_servicer=None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.config = config
        self.X_train = X_train
        self.y_train = y_train
        self.X_test  = X_test
        self.y_test  = y_test
        self._server = server_servicer
        self._key_ex = key_exchange_servicer
        self._rng = rng or np.random.default_rng()

        self._engine: Optional[BankProtocolEngine] = None
        self._audit: Optional[AuditLogger] = None
        self._peer_ids: list[str] = []
        self._metrics_log: list[dict] = []

    # ── Session join ───────────────────────────────────────────────────────

    def join_session(self, peer_ids: list[str], n_parties: int) -> None:
        """
        Join an FL session.  `peer_ids` are the other banks in the consortium.
        Creates the protocol engine and audit logger.
        """
        self._peer_ids = [p for p in peer_ids if p != self.config.bank_id]
        cfg = self.config

        protocol_cfg = ProtocolConfig(
            bank_id=cfg.bank_id,
            peer_ids=self._peer_ids,
            n_features=cfg.n_features,
            input_dim=cfg.input_dim,
            epsilon=cfg.epsilon,
            alpha=cfg.alpha,
            learning_rate=cfg.learning_rate,
            local_iterations=cfg.local_iterations,
            batch_size=cfg.batch_size,
            warm_start=cfg.warm_start,
            model_type=cfg.model_type,
            mlp_hidden_layers=cfg.mlp_hidden_layers,
            mlp_dropout=cfg.mlp_dropout,
            lstm_hidden_size=cfg.lstm_hidden_size,
            lstm_num_layers=cfg.lstm_num_layers,
            lstm_dropout=cfg.lstm_dropout,
            transformer_d_model=cfg.transformer_d_model,
            transformer_n_heads=cfg.transformer_n_heads,
            transformer_n_layers=cfg.transformer_n_layers,
            transformer_dropout=cfg.transformer_dropout,
        )
        self._engine = BankProtocolEngine(config=protocol_cfg)
        self._engine.initialise_dp(
            n_parties=n_parties,
            local_dataset_size=len(self.X_train),
        )
        self._audit = AuditLogger(
            bank_id=cfg.bank_id,
            session_id=cfg.session_id,
            log_dir=cfg.audit_log_dir,
            observer_endpoint=cfg.observer_endpoint,
        )
        self._audit.log_session_start(config={
            "epsilon": cfg.epsilon,
            "alpha": cfg.alpha,
            "n_features": cfg.n_features,
            "input_dim": cfg.input_dim,
            "model_type": cfg.model_type,
            "n_parties": n_parties,
            "peer_ids": self._peer_ids,
        })
        logger.info("Session joined", bank=cfg.bank_id, session=cfg.session_id, n_peers=len(self._peer_ids))

    # ── Key exchange phase (once per session) ─────────────────────────────

    def run_key_exchange(self) -> None:
        """Upload public keys to the server and retrieve peer public keys."""
        pub_keys = self._engine.setup_keys()  # {peer_id: pk_bytes}

        # Upload our public keys for each peer
        for peer_id, pk_bytes in pub_keys.items():
            self._key_ex.upload_public_key(
                session_id=self.config.session_id,
                bank_id=self.config.bank_id,
                peer_id=peer_id,
                public_key=pk_bytes,
            )

        # Retrieve peer public keys (poll until available — server buffers them)
        max_wait = 60.0
        start = time.time()
        while time.time() - start < max_wait:
            peer_pks = self._key_ex.get_peer_public_keys(
                session_id=self.config.session_id,
                requesting_bank_id=self.config.bank_id,
                expected_peers=self._peer_ids,
            )
            if len(peer_pks) == len(self._peer_ids):
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"[{self.config.bank_id}] Timed out waiting for peer public keys")

        self._engine.register_peer_keys(peer_pks)
        logger.info("Key exchange complete", bank=self.config.bank_id)

    # ── Training rounds ────────────────────────────────────────────────────

    def run_round(
        self,
        round_idx: int,
        min_dataset_size: int,
    ) -> dict:
        """Execute one FL round and return metrics."""
        # Sample local batch
        n = len(self.X_train)
        batch_size = min(self.config.batch_size, n)
        indices = self._rng.choice(n, size=batch_size, replace=False)
        X_batch, y_batch = self.X_train[indices], self.y_train[indices]

        # Run protocol engine
        masked_weights, metrics = self._engine.run_round(
            X_batch,
            y_batch,
            min_dataset_size=min_dataset_size,
        )

        # Submit to aggregation server
        nonce = make_nonce(16)
        self._server.submit_weights(
            session_id=self.config.session_id,
            bank_id=self.config.bank_id,
            round_idx=round_idx,
            masked_weights=masked_weights,
            epsilon_used=self.config.epsilon,
            nonce=nonce,
        )

        # Write audit record
        self._audit.log_round(
            round_idx=round_idx,
            epsilon=metrics.epsilon_this_round,
            noise_scale=metrics.noise_scale,
            n_local_samples=len(X_batch),
            training_time_ms=metrics.training_time_ms,
        )

        round_metrics = {
            "bank_id": self.config.bank_id,
            "round_idx": round_idx,
            "training_time_ms": metrics.training_time_ms,
            "total_time_ms": metrics.total_time_ms,
            "local_loss": metrics.local_train_loss,
            "epsilon": metrics.epsilon_this_round,
        }
        self._metrics_log.append(round_metrics)
        return round_metrics

    def receive_global_model(self, weights: np.ndarray) -> None:
        self._engine.receive_global_model(weights)

    # ── Evaluation ─────────────────────────────────────────────────────────

    def evaluate_holdout(self) -> Optional[dict]:
        """Evaluate current global model on the local holdout test set."""
        if self.X_test is None or self.y_test is None:
            return None
        return self._engine.evaluate(self.X_test, self.y_test)

    # ── Finalisation ───────────────────────────────────────────────────────

    def finalise(self) -> dict:
        """Wrap up audit logging and return final summary."""
        eval_results = self.evaluate_holdout()
        final_mcc = eval_results.get("mcc") if eval_results else None

        self._audit.log_session_end(final_mcc=final_mcc)

        summary = {
            "bank_id": self.config.bank_id,
            "epsilon_summary": self._audit.epsilon_summary(),
            "final_eval": eval_results,
            "n_rounds": len(self._metrics_log),
        }
        logger.info("Worker finalised", bank=self.config.bank_id, mcc=final_mcc)
        return summary

    @property
    def current_weights(self) -> Optional[np.ndarray]:
        return self._engine.current_weights if self._engine else None

    @property
    def metrics_log(self) -> list[dict]:
        return list(self._metrics_log)
