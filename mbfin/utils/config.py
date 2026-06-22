"""
mbfin.utils.config
──────────────────
Pydantic-Settings based configuration loader.
Priority (lowest → highest): defaults → config YAML → environment variables → .env file.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PrivacyConfig(BaseSettings):
    epsilon: float = 5e-4
    alpha: float = 0.01
    clip_norm: Optional[float] = None

    @field_validator("epsilon")
    @classmethod
    def epsilon_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("epsilon must be > 0")
        return v


class FederationConfig(BaseSettings):
    n_rounds: int = 100
    local_iterations: int = 25
    batch_size: int = 1000
    min_participants: float = 0.8
    peer_graph: Literal["full", "logn"] = "full"
    learning_rate: float = 1e-3
    warm_start: bool = True
    split_strategy: Literal["time", "stratified"] = "time"
    model_type: Literal["lstm", "mlp", "transformer", "logistic"] = "lstm"
    mlp_hidden_layers: tuple[int, ...] = (128, 64)
    mlp_dropout: float = 0.1
    lstm_lookback: int = 12
    lstm_group_col: str = "customer_id"
    lstm_hidden_size: int = 32
    lstm_num_layers: int = 1
    lstm_dropout: float = 0.0
    transformer_d_model: int = 16
    transformer_n_heads: int = 2
    transformer_n_layers: int = 1
    transformer_dropout: float = 0.1


class CryptoConfig(BaseSettings):
    dh_prime_bits: int = 2048
    kdf_hash: str = "sha256"
    kdf_info: str = "mbfin-v1-pairwise-key"
    prg_output_bits: int = 256

    # RFC 3526 Group 14 — 2048-bit MODP safe prime
    # p = 2^2048 - 2^1984 - 1 + 2^64 * { [2^1918 pi] + 124476 }
    DH_P: int = int(
        "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
        "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
        "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
        "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
        "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
        "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
        "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
        "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
        "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
        "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
        "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
        16,
    )
    DH_G: int = 2


class TLSConfig(BaseSettings):
    enabled: bool = False
    cert_file: str = "certs/server.crt"
    key_file: str = "certs/server.key"
    ca_file: str = "certs/ca.crt"


class ServerConfig(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 50051
    max_workers: int = 20
    round_timeout_sec: int = 300
    audit_log_dir: str = "./audit_logs"
    tls: TLSConfig = Field(default_factory=TLSConfig)


class ClientConfig(BaseSettings):
    server_address: str = "localhost:50051"
    connect_timeout_sec: int = 30
    retry_attempts: int = 5
    retry_backoff_sec: float = 2.0
    tls: TLSConfig = Field(default_factory=TLSConfig)


class DatabaseConfig(BaseSettings):
    host: str = Field(default="localhost", alias="DB_HOST")
    port: int = 5432
    name: str = Field(default="mbfin", alias="DB_NAME")
    user: str = Field(default="mbfin", alias="DB_USER")
    password: str = Field(default="changeme", alias="DB_PASSWORD")
    pool_size: int = 10

    model_config = SettingsConfigDict(populate_by_name=True)

    @property
    def url(self) -> str:
        return f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


class ScoringConfig(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8080
    model_dir: str = "./models"
    mlflow_uri: str = Field(default="http://localhost:5000", alias="MLFLOW_TRACKING_URI")
    threshold: float = 0.5

    model_config = SettingsConfigDict(populate_by_name=True)


class AuditConfig(BaseSettings):
    observer_endpoint: str = ""
    epsilon_budget_cap: float = 0.1
    metrics_enabled: bool = True
    metrics_port: int = 9090


class LoggingConfig(BaseSettings):
    level: str = "INFO"
    format: Literal["json", "console"] = "json"
    output: str = "stdout"


class Settings(BaseSettings):
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    federation: FederationConfig = Field(default_factory=FederationConfig)
    crypto: CryptoConfig = Field(default_factory=CryptoConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    client: ClientConfig = Field(default_factory=ClientConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__")


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_settings(config_file: str | None = None) -> Settings:
    """Return a cached Settings instance.

    Load order:
    1. Hardcoded defaults (Pydantic field defaults)
    2. config/default.yaml
    3. ENV-specific YAML  (e.g. config/production.yaml) if MBFIN_ENV is set
    4. Environment variables / .env file
    """
    data: dict = {}

    default_yaml = Path(__file__).parent.parent.parent / "config" / "default.yaml"
    if default_yaml.exists():
        data.update(_load_yaml(default_yaml))

    env_name = os.getenv("MBFIN_ENV", "")
    if env_name:
        env_yaml = Path(__file__).parent.parent.parent / "config" / f"{env_name}.yaml"
        if env_yaml.exists():
            data.update(_load_yaml(env_yaml))

    if config_file:
        data.update(_load_yaml(Path(config_file)))

    return Settings(**data)
