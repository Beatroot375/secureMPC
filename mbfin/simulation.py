"""
mbfin.simulation
─────────────────
In-process simulation of the full ΠPPFL protocol.

Runs N bank workers and one aggregation server all in the same process
(multi-threaded), following the ABIDES-inspired approach from the paper.
No Docker, no network, no gRPC stubs needed — ideal for development,
benchmarking, and CI.

Usage:
    from mbfin.simulation import run_simulation, SimulationConfig

    result = run_simulation(SimulationConfig(
        n_banks=10,
        n_rounds=30,
        epsilon=5e-4,
        data_path="data/indian_banking_transactions.csv",
        split_strategy="time",
        model_type="lstm",
    ))
    print(result.final_mcc)
"""
from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table


import sys
sys.path.append("./Implementation")
print(sys.path)

from mbfin.client.worker import BankMLWorker, WorkerConfig
from mbfin.data.loader import (
    dataset_stats,
    load_csv,
    make_lstm_windows,
    partition_for_simulation,
    prepare_features_from_splits,
    split_raw_dataframe,
)
from mbfin.fl.logistic_regression import LocalLogisticRegression
from mbfin.fl.lstm_classifier import LocalLSTMClassifier, lstm_weight_size
from mbfin.fl.mlp_classifier import LocalMLPClassifier, mlp_weight_size
from mbfin.fl.transformer_classifier import LocalTransformerClassifier, transformer_weight_size
from mbfin.server.aggregation import AggregationServicer, KeyExchangeServicer
from mbfin.utils.tcp_transport import TCPClientProxy, TCPServerConfig, TCPServerThread
from mbfin.utils.log_config import get_logger

logger = get_logger(__name__)
console = Console()


@dataclass
class SimulationConfig:
    n_banks: int = 30
    n_rounds: int = 30
    epsilon: float = 5e-4
    alpha: float = 0.01
    batch_size: int = 1000
    local_iterations: int = 25
    learning_rate: float = 1e-3
    peer_graph: str = "full"          # "full" | "logn"
    data_path: str = "data/indian_banking_transactions.csv"
    split_strategy: str = "time"      # "time" | "stratified"
    partition_strategy: str = "iid"   # "iid" | "niid" | "skewed"
    seed: int = 42
    audit_log_dir: str = "./audit_logs"
    round_timeout_sec: float = 1200.0
    model_type: str = "logistic"       # "lstm" | "mlp" | "transformer" | "logistic"
    mlp_hidden_layers: tuple[int, ...] = (128, 64)
    mlp_dropout: float = 0.1
    lstm_lookback: int = 3
    lstm_group_col: str = "customer_id"
    lstm_hidden_size: int = 32
    lstm_num_layers: int = 1
    lstm_dropout: float = 0.0
    transformer_d_model: int = 16
    transformer_n_heads: int = 2
    transformer_n_layers: int = 1
    transformer_dropout: float = 0.1
    use_tcp_transport: bool = True
    network_latency_ms: float = 25.0


@dataclass
class RoundResult:
    round_idx: int
    global_weights: np.ndarray
    bank_metrics: list[dict]
    aggregation_time_ms: float
    eval_metrics: Optional[dict] = None  # evaluated against shared holdout


@dataclass
class SimulationResult:
    config: SimulationConfig
    session_id: str
    round_results: list[RoundResult] = field(default_factory=list)
    bank_summaries: list[dict] = field(default_factory=list)
    final_mcc: float = 0.0
    final_eval: Optional[dict] = None
    total_time_sec: float = 0.0

    @property
    def mcc_by_round(self) -> list[float]:
        return [r.eval_metrics.get("mcc", 0.0) for r in self.round_results if r.eval_metrics]


def _determine_peer_ids(bank_id: str, all_bank_ids: list[str], peer_graph: str) -> list[str]:
    """Return the list of peers for a given bank based on the peer graph type."""
    if peer_graph == "full":
        return [b for b in all_bank_ids if b != bank_id]

    if peer_graph != "logn":
        raise ValueError(f"Unknown peer graph: {peer_graph!r}")

    n_banks = len(all_bank_ids)
    if n_banks <= 1:
        return []

    idx = all_bank_ids.index(bank_id)
    max_power = max(1, int(np.ceil(np.log2(n_banks))))
    peer_indices: set[int] = set()
    for power in range(max_power):
        step = 2**power
        peer_indices.add((idx + step) % n_banks)
        peer_indices.add((idx - step) % n_banks)
    peer_indices.discard(idx)
    return [all_bank_ids[i] for i in sorted(peer_indices)]


def run_simulation(cfg: SimulationConfig) -> SimulationResult:
    """
    Run the full ΠPPFL simulation end-to-end.

    Steps:
      1. Load and partition data across N simulated banks.
      2. Create in-process server servicers.
      3. Run DH key exchange (one-time setup).
      4. Execute N_ROUNDS of FL, collecting metrics.
      5. Return results and per-round evaluation metrics.
    """
    wall_start = time.time()
    session_id = str(uuid.uuid4())[:8]
    console.rule(f"[bold blue]MBFIN Simulation — Session {session_id}")
    console.print(f"  Banks: {cfg.n_banks}  |  Rounds: {cfg.n_rounds}  |  ε: {cfg.epsilon}  |  Graph: {cfg.peer_graph}\n")

    # ── 1. Data ────────────────────────────────────────────────────────────
    data_path = Path(cfg.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}.\n"
            "Place indian_banking_transactions.csv in the data/ directory."
        )

    console.print("[cyan]Loading dataset...")
    df = load_csv(data_path)
    console.print(f"  Total rows: {len(df)}")
    
    train_df, test_df = split_raw_dataframe(
        df,
        strategy=cfg.split_strategy,
        test_size=0.25,
        random_state=cfg.seed,
    )
    console.print(f"  Train rows (raw): {len(train_df)}")
    console.print(f"  Test rows (raw): {len(test_df)}")
    
    X_train, X_test, y_train, y_test, scaler = prepare_features_from_splits(train_df, test_df)
    console.print(f"  Train samples (features): {len(y_train)}")
    console.print(f"  Test samples (features): {len(y_test)}")
    console.print(f"  Feature dimensions: {X_train.shape[-1]}")

    if cfg.model_type == "lstm":
        console.print(f"[cyan]Creating LSTM windows (lookback={cfg.lstm_lookback}, group={cfg.lstm_group_col})...")
        X_train, y_train = make_lstm_windows(
            train_df,
            X_train,
            y_train,
            lookback=cfg.lstm_lookback,
            group_col=cfg.lstm_group_col,
        )
        X_test, y_test = make_lstm_windows(
            test_df,
            X_test,
            y_test,
            lookback=cfg.lstm_lookback,
            group_col=cfg.lstm_group_col,
        )
        console.print(f"  Train windows: {len(y_train)}")
        console.print(f"  Test windows: {len(y_test)}")

    console.print(f"  Train: {dataset_stats(X_train, y_train)}")
    console.print(f"  Test:  {dataset_stats(X_test,  y_test)}")

    partitions = partition_for_simulation(X_train, y_train, cfg.n_banks, cfg.partition_strategy, cfg.seed)
    input_dim = X_train.shape[-1]
    if cfg.model_type == "lstm":
        n_features = lstm_weight_size(
            n_features=input_dim,
            hidden_size=cfg.lstm_hidden_size,
            num_layers=cfg.lstm_num_layers,
            dropout=cfg.lstm_dropout,
        )
    elif cfg.model_type == "mlp":
        n_features = mlp_weight_size(
            n_features=input_dim,
            hidden_layers=cfg.mlp_hidden_layers,
            dropout=cfg.mlp_dropout,
        )
    elif cfg.model_type == "transformer":
        n_features = transformer_weight_size(
            n_features=input_dim,
            d_model=cfg.transformer_d_model,
            n_heads=cfg.transformer_n_heads,
            n_layers=cfg.transformer_n_layers,
            dropout=cfg.transformer_dropout,
        )
    elif cfg.model_type == "logistic":
        n_features = input_dim
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type!r}")

    # ── 2. Server ──────────────────────────────────────────────────────────
    bank_ids = [f"bank_{i:02d}" for i in range(cfg.n_banks)]
    min_dataset_size = min(len(p[1]) for p in partitions)

    aggregation_svc = AggregationServicer(round_timeout_sec=cfg.round_timeout_sec)
    key_exchange_svc = KeyExchangeServicer()

    aggregation_svc.create_session(
        session_id=session_id,
        bank_ids=bank_ids,
        n_rounds=cfg.n_rounds,
        n_features=n_features,
        epsilon=cfg.epsilon,
        alpha=cfg.alpha,
        peer_graph=cfg.peer_graph,
    )

    tcp_server: TCPServerThread | None = None
    server_host = "127.0.0.1"
    server_port = 0
    if cfg.use_tcp_transport:
        tcp_server = TCPServerThread(
            aggregation_servicer=aggregation_svc,
            key_exchange_servicer=key_exchange_svc,
            config=TCPServerConfig(
                host=server_host,
                port=server_port,
                latency_ms=cfg.network_latency_ms,
            ),
        )
        tcp_server.start()
        server_host, server_port = tcp_server.wait_ready()
        console.print(
            f"[cyan]TCP transport enabled at {server_host}:{server_port} "
            f"(latency {cfg.network_latency_ms:.1f} ms)"
        )

    try:
        # ── 3. Workers ─────────────────────────────────────────────────────────
        workers: list[BankMLWorker] = []
        for i, (bank_id, (X_i, y_i)) in enumerate(zip(bank_ids, partitions)):
            peer_ids = _determine_peer_ids(bank_id, bank_ids, cfg.peer_graph)
            server_proxy = TCPClientProxy(server_host, server_port) if cfg.use_tcp_transport else aggregation_svc
            key_proxy = TCPClientProxy(server_host, server_port) if cfg.use_tcp_transport else key_exchange_svc
            worker_cfg = WorkerConfig(
                bank_id=bank_id,
                session_id=session_id,
                server_address=f"{server_host}:{server_port}" if cfg.use_tcp_transport else "in-process",
                epsilon=cfg.epsilon,
                alpha=cfg.alpha,
                n_features=n_features,
                input_dim=input_dim,
                batch_size=cfg.batch_size,
                local_iterations=cfg.local_iterations,
                learning_rate=cfg.learning_rate,
                audit_log_dir=cfg.audit_log_dir,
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
            w = BankMLWorker(
                config=worker_cfg,
                X_train=X_i,
                y_train=y_i,
                X_test=X_test,
                y_test=y_test,
                server_servicer=server_proxy,
                key_exchange_servicer=key_proxy,
                rng=np.random.default_rng(cfg.seed + i),
            )
            w.join_session(peer_ids=peer_ids, n_parties=cfg.n_banks)
            workers.append(w)

        # ── 4. DH Key Exchange ─────────────────────────────────────────────────
        console.print("[cyan]Running DH key exchange...")
        dh_start = time.time()
        with ThreadPoolExecutor(max_workers=cfg.n_banks) as pool:
            futures = [pool.submit(w.run_key_exchange) for w in workers]
            for f in as_completed(futures):
                f.result()  # propagate exceptions
        console.print(f"  Key exchange: {(time.time()-dh_start)*1000:.1f} ms")

        # ── 5. FL Rounds ───────────────────────────────────────────────────────
        result = SimulationResult(config=cfg, session_id=session_id)
        # Reference model used to evaluate aggregated weights on the holdout set.
        if cfg.model_type == "lstm":
            ref_model = LocalLSTMClassifier(
                n_features=input_dim,
                alpha=cfg.alpha,
                learning_rate=cfg.learning_rate,
                hidden_size=cfg.lstm_hidden_size,
                num_layers=cfg.lstm_num_layers,
                dropout=cfg.lstm_dropout,
                seed=cfg.seed,
            )
        elif cfg.model_type == "mlp":
            ref_model = LocalMLPClassifier(
                n_features=input_dim,
                alpha=cfg.alpha,
                learning_rate=cfg.learning_rate,
                hidden_layers=cfg.mlp_hidden_layers,
                dropout=cfg.mlp_dropout,
                seed=cfg.seed,
            )
        elif cfg.model_type == "transformer":
            ref_model = LocalTransformerClassifier(
                n_features=input_dim,
                alpha=cfg.alpha,
                learning_rate=cfg.learning_rate,
                d_model=cfg.transformer_d_model,
                n_heads=cfg.transformer_n_heads,
                n_layers=cfg.transformer_n_layers,
                dropout=cfg.transformer_dropout,
                seed=cfg.seed,
            )
        else:
            ref_model = LocalLogisticRegression(n_features=input_dim, alpha=cfg.alpha)
        ref_model.set_weights(np.zeros(n_features))

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("FL Rounds", total=cfg.n_rounds)

            for round_idx in range(cfg.n_rounds):
                round_start = time.time()

                # All banks run concurrently (in threads)
                with ThreadPoolExecutor(max_workers=cfg.n_banks) as pool:
                    futures_map = {
                        pool.submit(w.run_round, round_idx, min_dataset_size): w
                        for w in workers
                    }
                    bank_metrics_this_round = []
                    for fut in as_completed(futures_map):
                        metrics = fut.result()
                        bank_metrics_this_round.append(metrics)

                # Retrieve global model (aggregation happens server-side once all banks submit)
                global_weights = aggregation_svc.get_global_model(session_id, round_idx)
                if global_weights is None:
                    raise RuntimeError(f"Aggregation timed out at round {round_idx}")

                # Distribute global model to all banks
                for w in workers:
                    w.receive_global_model(global_weights)

                agg_time_ms = (time.time() - round_start) * 1000

                # Evaluate global model on holdout
                ref_model.set_weights(global_weights)
                eval_metrics = ref_model.evaluate(X_test, y_test)

                rr = RoundResult(
                    round_idx=round_idx,
                    global_weights=global_weights.copy(),
                    bank_metrics=bank_metrics_this_round,
                    aggregation_time_ms=agg_time_ms,
                    eval_metrics=eval_metrics,
                )
                result.round_results.append(rr)
                progress.update(task, advance=1, description=f"Round {round_idx+1}/{cfg.n_rounds} | MCC={eval_metrics['mcc']:.3f}")

        # ── 6. Finalise ────────────────────────────────────────────────────────
        for w in workers:
            summary = w.finalise()
            result.bank_summaries.append(summary)

        final_eval = result.round_results[-1].eval_metrics or {}
        result.final_mcc   = final_eval.get("mcc", 0.0)
        result.final_eval  = final_eval
        result.total_time_sec = time.time() - wall_start

        _print_summary(result)
        return result
    finally:
        if tcp_server is not None:
            tcp_server.stop()


def _print_summary(result: SimulationResult) -> None:
    console.rule("[bold green]Simulation Complete")

    table = Table(title="Final Results", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    fe = result.final_eval or {}
    table.add_row("MCC (Matthews)",     f"{fe.get('mcc', 0):.4f}")
    table.add_row("Precision",          f"{fe.get('precision', 0):.4f}")
    table.add_row("Recall",             f"{fe.get('recall', 0):.4f}")
    table.add_row("F1",                 f"{fe.get('f1', 0):.4f}")
    table.add_row("Accuracy",           f"{fe.get('accuracy', 0):.4f}")
    table.add_row("Fraud Detected",     f"{fe.get('n_fraud_predicted', 0)} / {fe.get('n_fraud_actual', 0)}")
    table.add_row("Total Time",         f"{result.total_time_sec:.1f}s")
    console.print(table)

    # Per-bank epsilon summary
    eps_table = Table(title="Epsilon Budget per Bank", show_header=True, header_style="bold magenta")
    eps_table.add_column("Bank ID")
    eps_table.add_column("ε Spent")
    eps_table.add_column("Rounds")
    for s in result.bank_summaries:
        eps = s.get("epsilon_summary", {})
        eps_table.add_row(
            s.get("bank_id", "?"),
            f"{eps.get('total_epsilon', 0):.4f}",
            str(eps.get("n_rounds", 0)),
        )
    console.print(eps_table)

if __name__ == "__main__":
    result = run_simulation(SimulationConfig(data_path="data/indian_banking_transactions.csv"))
    print(result.final_eval)
