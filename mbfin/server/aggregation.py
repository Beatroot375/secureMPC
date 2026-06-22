"""
mbfin.server.aggregation
─────────────────────────
gRPC server implementing AggregationService and SessionService.

The server:
  • Never stores or logs individual bank weight vectors
  • Holds masked weights only long enough to aggregate them
  • Immediately discards per-bank masked weights after each round
  • Writes only the aggregated global model to persistent storage
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from mbfin.fl.protocol import aggregate_masked_weights
from mbfin.utils.log_config import get_logger
from mbfin.utils.serialization import weights_from_proto, weights_to_proto

logger = get_logger(__name__)


@dataclass
class RoundState:
    """Ephemeral state for one aggregation round."""
    round_idx: int
    expected_banks: set[str]
    received: dict[str, np.ndarray] = field(default_factory=dict)
    aggregated_weights: Optional[np.ndarray] = None
    completed: bool = False
    started_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _event: threading.Event = field(default_factory=threading.Event)

    def submit(self, bank_id: str, weights: np.ndarray) -> bool:
        """
        Accept masked weights from a bank.
        Returns True if this submission completes the round.
        """
        with self._lock:
            if bank_id not in self.expected_banks:
                raise ValueError(f"Unknown bank: {bank_id}")
            if bank_id in self.received:
                raise ValueError(f"Bank {bank_id} already submitted for round {self.round_idx}")
            self.received[bank_id] = weights

            all_received = len(self.received) >= len(self.expected_banks)
            if all_received and not self.completed:
                self._aggregate()
                return True
        return False

    def _aggregate(self) -> None:
        """Aggregate all masked weight vectors and discard individual ones."""
        masked_list = list(self.received.values())
        self.aggregated_weights = aggregate_masked_weights(masked_list)
        self.completed = True
        self.completed_at = time.time()

        # IMPORTANT: discard individual masked weights — server must not retain them
        self.received.clear()
        self._event.set()

        logger.info(
            "Round aggregated",
            round=self.round_idx,
            n_banks=len(masked_list),
            elapsed_ms=f"{(self.completed_at - self.started_at)*1000:.1f}",
        )

    def wait_for_completion(self, timeout_sec: float = 300.0) -> bool:
        return self._event.wait(timeout=timeout_sec)


@dataclass
class SessionState:
    """Persistent state for one FL training session."""
    session_id: str
    bank_ids: list[str]
    n_rounds: int
    n_features: int
    epsilon: float
    alpha: float
    peer_graph: str
    current_round: int = 0
    rounds: Dict[int, RoundState] = field(default_factory=dict)
    status: str = "running"
    global_model_history: List[np.ndarray] = field(default_factory=list)

    def get_or_create_round(self, round_idx: int) -> RoundState:
        if round_idx not in self.rounds:
            self.rounds[round_idx] = RoundState(
                round_idx=round_idx,
                expected_banks=set(self.bank_ids),
            )
        return self.rounds[round_idx]

    def latest_global_model(self) -> Optional[np.ndarray]:
        if self.global_model_history:
            return self.global_model_history[-1]
        return None


class AggregationServicer:
    """
    Thread-safe in-memory implementation of the AggregationService.

    In production, session state should be persisted to Redis or PostgreSQL
    to support horizontal scaling of the aggregation server.
    """

    def __init__(self, round_timeout_sec: float = 300.0) -> None:
        self._sessions: Dict[str, SessionState] = {}
        self._sessions_lock = threading.RLock()
        self._round_timeout = round_timeout_sec

    # ── Session management ─────────────────────────────────────────────────

    def create_session(self, session_id: str, bank_ids: list[str], **kwargs) -> SessionState:
        with self._sessions_lock:
            if session_id in self._sessions:
                raise ValueError(f"Session {session_id} already exists")
            state = SessionState(
                session_id=session_id,
                bank_ids=bank_ids,
                **kwargs,
            )
            self._sessions[session_id] = state
            logger.info(
                "Session created",
                session=session_id,
                n_banks=len(bank_ids),
                n_rounds=kwargs.get("n_rounds"),
            )
            return state

    def get_session(self, session_id: str) -> SessionState:
        with self._sessions_lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session not found: {session_id}")
            return self._sessions[session_id]

    # ── Weight submission ──────────────────────────────────────────────────

    def submit_weights(
        self,
        session_id: str,
        bank_id: str,
        round_idx: int,
        masked_weights: np.ndarray,
        epsilon_used: float,
        nonce: bytes,
    ) -> bool:
        """
        Accept one bank's masked weights for a given round.
        Returns True if this was the last submission and aggregation is complete.
        """
        session = self.get_session(session_id)
        round_state = session.get_or_create_round(round_idx)

        logger.debug(
            "Weights received",
            session=session_id,
            bank=bank_id,
            round=round_idx,
            n_received=len(round_state.received) + 1,
            n_expected=len(round_state.expected_banks),
        )

        completed = round_state.submit(bank_id, masked_weights)
        if completed:
            session.global_model_history.append(round_state.aggregated_weights)
            session.current_round = round_idx + 1

        return completed

    # ── Global model retrieval ─────────────────────────────────────────────

    def get_global_model(
        self,
        session_id: str,
        round_idx: int,
    ) -> Optional[np.ndarray]:
        """
        Block until the global model for `round_idx` is available,
        or until timeout.  Returns None on timeout.
        """
        session = self.get_session(session_id)
        round_state = session.get_or_create_round(round_idx)

        if round_state.completed:
            return round_state.aggregated_weights

        completed = round_state.wait_for_completion(self._round_timeout)
        if not completed:
            logger.warning(
                "Round timed out",
                session=session_id,
                round=round_idx,
                received=list(round_state.received.keys()),
                missing=[b for b in round_state.expected_banks if b not in round_state.received],
            )
            return None

        return round_state.aggregated_weights

    def round_status(self, session_id: str, round_idx: int) -> dict:
        session = self.get_session(session_id)
        if round_idx not in session.rounds:
            return {"round": round_idx, "status": "not_started", "received": 0}
        rs = session.rounds[round_idx]
        return {
            "round": round_idx,
            "status": "completed" if rs.completed else "waiting",
            "received": len(rs.received),
            "expected": len(rs.expected_banks),
        }


# ── Key Exchange Service ───────────────────────────────────────────────────────

class KeyExchangeServicer:
    """
    Server-side relay for Diffie-Hellman public key exchange.

    The server merely forwards public keys between parties — it never
    uses or stores them after delivery.  Keys are held only until all
    parties have retrieved their peer's keys.
    """

    def __init__(self) -> None:
        # session_id → {bank_id: {peer_id: public_key_bytes}}
        self._keys: Dict[str, Dict[str, Dict[str, bytes]]] = defaultdict(lambda: defaultdict(dict))
        self._lock = threading.RLock()
        self._events: Dict[str, threading.Event] = {}

    def upload_public_key(
        self,
        session_id: str,
        bank_id: str,
        peer_id: str,
        public_key: bytes,
    ) -> None:
        with self._lock:
            self._keys[session_id][bank_id][peer_id] = public_key
            logger.debug("Public key uploaded", session=session_id, bank=bank_id, peer=peer_id)

    def get_peer_public_keys(
        self,
        session_id: str,
        requesting_bank_id: str,
        expected_peers: list[str],
    ) -> dict[str, bytes]:
        """
        Return the public keys that all peers have uploaded for `requesting_bank_id`.

        Returns a mapping {peer_bank_id: public_key_bytes}.
        """
        with self._lock:
            result = {}
            for peer_id in expected_peers:
                if peer_id == requesting_bank_id:
                    continue
                peer_keys = self._keys[session_id].get(peer_id, {})
                if requesting_bank_id in peer_keys:
                    result[peer_id] = peer_keys[requesting_bank_id]
            return result

    def all_keys_uploaded(self, session_id: str, bank_ids: list[str]) -> bool:
        """Check whether all banks have uploaded their public keys for all peers."""
        with self._lock:
            for bank_id in bank_ids:
                for peer_id in bank_ids:
                    if bank_id == peer_id:
                        continue
                    if peer_id not in self._keys[session_id].get(bank_id, {}):
                        return False
            return True