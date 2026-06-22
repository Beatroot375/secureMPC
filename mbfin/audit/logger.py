"""
mbfin.audit.logger
───────────────────
Audit logging for MBFIN.  Writes structured JSON audit records to:
  1. A local append-only file (WORM-compatible)
  2. The audit_records database table
  3. (Optional) Regulator observer endpoint via HTTP POST

The audit log contains only protocol metadata — never raw weights or data.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

from mbfin.utils.log_config import get_logger
from mbfin.utils.serialization import make_nonce

logger = get_logger(__name__)


class EpsilonBudgetTracker:
    """
    Tracks cumulative ε consumption across all FL rounds for one bank.

    Emits a warning when 80% of the budget is spent, and raises an error
    when the budget is fully exhausted (if cap is set).
    """

    def __init__(self, bank_id: str, budget_cap: Optional[float] = None) -> None:
        self.bank_id = bank_id
        self.budget_cap = budget_cap
        self._rounds: list[dict] = []
        self._total_epsilon: float = 0.0

    def record(self, round_idx: int, epsilon: float, noise_scale: float) -> dict:
        entry = {
            "bank_id": self.bank_id,
            "round_idx": round_idx,
            "epsilon": epsilon,
            "noise_scale": noise_scale,
            "cumulative_epsilon": self._total_epsilon + epsilon,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        self._total_epsilon += epsilon
        self._rounds.append(entry)

        if self.budget_cap is not None:
            fraction = self._total_epsilon / self.budget_cap
            if fraction >= 1.0:
                raise RuntimeError(
                    f"[{self.bank_id}] DP epsilon budget exhausted: "
                    f"spent={self._total_epsilon:.6f}, cap={self.budget_cap:.6f}"
                )
            if fraction >= 0.8:
                logger.warning(
                    "Epsilon budget 80% consumed",
                    bank=self.bank_id,
                    spent=self._total_epsilon,
                    cap=self.budget_cap,
                )
        return entry

    @property
    def total_epsilon(self) -> float:
        return self._total_epsilon

    @property
    def remaining(self) -> Optional[float]:
        if self.budget_cap is None:
            return None
        return max(0.0, self.budget_cap - self._total_epsilon)

    def summary(self) -> dict:
        return {
            "bank_id": self.bank_id,
            "total_epsilon": self._total_epsilon,
            "budget_cap": self.budget_cap,
            "remaining": self.remaining,
            "n_rounds": len(self._rounds),
        }


class AuditLogger:
    """
    Writes tamper-evident audit records for one bank to disk and optionally
    to the database and regulator observer.
    """

    def __init__(
        self,
        bank_id: str,
        session_id: str,
        log_dir: str = "./audit_logs",
        db_session=None,
        observer_endpoint: str = "",
    ) -> None:
        self.bank_id = bank_id
        self.session_id = session_id
        self._db_session = db_session
        self._observer_endpoint = observer_endpoint.strip()
        self._budget_tracker = EpsilonBudgetTracker(bank_id)

        # Ensure log directory exists
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        log_file = log_path / f"{session_id}_{bank_id}.jsonl"
        self._log_file = open(log_file, "a", buffering=1)  # line-buffered
        logger.info("Audit log opened", bank=bank_id, session=session_id, path=str(log_file))

    def log_round(
        self,
        round_idx: int,
        epsilon: float,
        noise_scale: float,
        n_local_samples: int,
        training_time_ms: float,
    ) -> dict:
        """Record a completed FL round in all audit sinks."""
        nonce = make_nonce(16).hex()
        entry = self._budget_tracker.record(round_idx, epsilon, noise_scale)
        entry.update({
            "session_id": self.session_id,
            "n_local_samples": n_local_samples,
            "training_time_ms": training_time_ms,
            "nonce": nonce,
        })

        # 1. Append to local JSONL file
        self._log_file.write(json.dumps(entry) + "\n")

        # 2. Write to database (if session available)
        if self._db_session is not None:
            self._write_db(entry)

        # 3. Push to regulator observer (fire-and-forget)
        if self._observer_endpoint:
            self._notify_observer(entry)

        logger.debug(
            "Audit record written",
            round=round_idx,
            epsilon=epsilon,
            cumulative=entry["cumulative_epsilon"],
        )
        return entry

    def log_session_start(self, config: dict) -> None:
        record = {
            "event": "session_start",
            "session_id": self.session_id,
            "bank_id": self.bank_id,
            "config": config,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        self._log_file.write(json.dumps(record) + "\n")

    def log_session_end(self, final_mcc: Optional[float] = None) -> None:
        record = {
            "event": "session_end",
            "session_id": self.session_id,
            "bank_id": self.bank_id,
            "epsilon_summary": self._budget_tracker.summary(),
            "final_mcc": final_mcc,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        self._log_file.write(json.dumps(record) + "\n")
        logger.info("Session audit log closed", bank=self.bank_id, session=self.session_id)

    def epsilon_summary(self) -> dict:
        return self._budget_tracker.summary()

    def _write_db(self, entry: dict) -> None:
        try:
            from mbfin.data.models import AuditRecord
            record = AuditRecord(
                session_id=entry["session_id"],
                round_idx=entry["round_idx"],
                bank_id=entry["bank_id"],
                epsilon_used=entry["epsilon"],
                epsilon_cumulative=entry["cumulative_epsilon"],
                noise_scale=entry["noise_scale"],
                n_local_samples=entry["n_local_samples"],
                training_time_ms=entry["training_time_ms"],
                nonce=entry["nonce"],
            )
            self._db_session.add(record)
            self._db_session.commit()
        except Exception as exc:
            logger.warning("Failed to write audit record to DB", error=str(exc))

    def _notify_observer(self, entry: dict) -> None:
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(self._observer_endpoint, json=entry)
        except Exception as exc:
            logger.warning("Failed to notify regulator observer", error=str(exc))

    def close(self) -> None:
        self._log_file.flush()
        self._log_file.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def generate_compliance_report(
    session_id: str,
    log_dir: str = "./audit_logs",
    output_path: Optional[str] = None,
) -> dict:
    """
    Read all JSONL audit files for a session and generate a compliance summary.
    Suitable for submission to the regulator observer.
    """
    log_path = Path(log_dir)
    files = list(log_path.glob(f"{session_id}_*.jsonl"))

    banks: dict[str, list[dict]] = {}
    for f in files:
        with open(f) as fh:
            for line in fh:
                entry = json.loads(line)
                bid = entry.get("bank_id", "unknown")
                banks.setdefault(bid, []).append(entry)

    report = {
        "session_id": session_id,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "n_banks": len(banks),
        "banks": {},
    }

    for bank_id, records in banks.items():
        round_records = [r for r in records if "round_idx" in r]
        total_eps = sum(r["epsilon"] for r in round_records)
        report["banks"][bank_id] = {
            "n_rounds": len(round_records),
            "total_epsilon_spent": total_eps,
            "max_cumulative_epsilon": max((r["cumulative_epsilon"] for r in round_records), default=0.0),
        }

    if output_path:
        with open(output_path, "w") as out:
            json.dump(report, out, indent=2)

    return report