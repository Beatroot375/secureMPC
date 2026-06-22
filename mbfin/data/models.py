"""
mbfin.data.models
──────────────────
SQLAlchemy ORM models for MBFIN database tables.

Each bank maintains its own database.  The schema stores:
  - raw Indian banking transactions (read-only source)
  - local model checkpoints per round
  - audit records (ε consumed per round)
"""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    JSON,
    String,
    create_engine,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    """Raw Indian banking transaction record."""
    __tablename__ = "transactions"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    transaction_id = Column(String(32), nullable=False, unique=True, index=True)
    customer_id = Column(String(32), nullable=False, index=True)
    transaction_date = Column(String(16), nullable=False)
    transaction_time = Column(String(8), nullable=False)

    account_type = Column(String(32), nullable=False)
    transaction_type = Column(String(32), nullable=False)
    transaction_amount = Column(Float, nullable=False)
    transaction_direction = Column(String(16), nullable=False)
    account_balance = Column(Float, nullable=False)
    merchant_category = Column(String(64), nullable=False)
    state = Column(String(64), nullable=False)
    credit_score = Column(Integer, nullable=False)
    has_loan = Column(Boolean, nullable=False)
    loan_type = Column(String(32), nullable=False)
    emi_amount = Column(Float, nullable=False)
    transaction_status = Column(String(32), nullable=False)
    channel = Column(String(32), nullable=False)
    kyc_status = Column(String(32), nullable=False)
    transaction_hour = Column(Integer, nullable=False)

    is_fraud = Column(Boolean, nullable=False, index=True)
    scored_at = Column(DateTime, nullable=True)


class ModelCheckpoint(Base):
    """Stores global model weights after each FL round."""
    __tablename__ = "model_checkpoints"

    id          = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id  = Column(String(64), nullable=False, index=True)
    round_idx   = Column(Integer,  nullable=False)
    weights_json = Column(JSON,   nullable=False)   # list[float]
    n_features  = Column(Integer,  nullable=False)
    n_participants = Column(Integer, nullable=False)
    mcc_holdout = Column(Float,   nullable=True)   # optional eval metric
    created_at  = Column(DateTime, default=datetime.utcnow)
    mlflow_run_id = Column(String(64), nullable=True)


class AuditRecord(Base):
    """
    Immutable audit trail — one record per bank per round.
    Readable by the regulator observer node.
    """
    __tablename__ = "audit_records"

    id           = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id   = Column(String(64), nullable=False, index=True)
    round_idx    = Column(Integer,  nullable=False)
    bank_id      = Column(String(64), nullable=False)
    epsilon_used = Column(Float,   nullable=False)
    epsilon_cumulative = Column(Float, nullable=False)
    noise_scale  = Column(Float,   nullable=False)
    n_local_samples = Column(Integer, nullable=False)
    training_time_ms = Column(Float, nullable=False)
    submitted_at = Column(DateTime, default=datetime.utcnow)
    nonce        = Column(String(64), nullable=False)   # hex-encoded nonce for replay protection


class SessionRecord(Base):
    """FL session metadata."""
    __tablename__ = "sessions"

    session_id    = Column(String(64), primary_key=True)
    n_banks       = Column(Integer, nullable=False)
    n_rounds      = Column(Integer, nullable=False)
    n_features    = Column(Integer, nullable=False)
    epsilon       = Column(Float,   nullable=False)
    alpha         = Column(Float,   nullable=False)
    peer_graph    = Column(String(16), default="full")
    status        = Column(String(16), default="created")  # created|running|completed|failed
    bank_ids      = Column(JSON, nullable=False)   # list[str]
    created_at    = Column(DateTime, default=datetime.utcnow)
    completed_at  = Column(DateTime, nullable=True)


def create_tables(engine) -> None:
    """Create all tables (idempotent — uses CREATE IF NOT EXISTS)."""
    Base.metadata.create_all(engine)


def get_engine(db_url: str, echo: bool = False):
    return create_engine(db_url, echo=echo, pool_pre_ping=True)
