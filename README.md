# MBFIN Implementation

This package contains a local simulation and a development aggregation
server for privacy-preserving federated fraud detection.

## Setup

Use one Python environment consistently:

```bash
cd /Applications/VSCODE/Implementation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run The Server

For local development, TLS is disabled by default:

```bash
cd /Applications/VSCODE/Implementation
python -m mbfin.server.main --log-level INFO
```

Direct script execution also works:

```bash
python /Applications/VSCODE/Implementation/mbfin/server/main.py --log-level INFO
```

Enable mutual TLS only after creating the configured files in `certs/`:

```bash
python -m mbfin.server.main --tls
```

## Run The Simulation

The repo expects the Indian banking transaction dataset at
`data/indian_banking_transactions.csv`.

Download it here:
https://www.kaggle.com/datasets/belbino/indian-banking-transactions-20192024

After downloading, place the CSV in the top-level `data/` directory with this
exact filename:

```text
data/indian_banking_transactions.csv
```

Then run the simulation:

```bash
python - <<'PY'
from mbfin.simulation import SimulationConfig, run_simulation

result = run_simulation(SimulationConfig(data_path="data/indian_banking_transactions.csv"))
print(result.final_eval)
PY
```

Because the Indian banking data is time ordered, the default simulation now
uses a chronological train/test split: earlier transactions are used for
training and later transactions are held out for evaluation. Use
`split_strategy="stratified"` only for older random-split experiments.

The default local model is now a compact LSTM classifier over engineered
transaction features. For LSTM runs, the simulation builds chronological
lookback windows per `customer_id` after the raw train/test split, so the model
sees sequences shaped as `(batch, lookback, n_features)`. It still exposes a
flat weight vector so the existing differential-privacy, masking, and
aggregation protocol can operate unchanged. Use `model_type="logistic"` to run
the original logistic-regression baseline.
Use `model_type="mlp"` for a dynamic layered neural network over tabular
features, with configurable hidden layers:

```python
SimulationConfig(
    model_type="mlp",
    mlp_hidden_layers=(256, 128, 64),
    mlp_dropout=0.15,
)
```

The current DP sensitivity formula is inherited from the regularised logistic
regression protocol, so LSTM privacy accounting should be treated as an
engineering prototype until neural-model clipping/accounting is added.

For coursework demonstrations, the simulator can optionally route worker
traffic through a local TCP relay and inject configurable latency:

```python
SimulationConfig(
    use_tcp_transport=True,
    network_latency_ms=25.0,
)
```

That transport is for local latency simulation only. It is not a production
security boundary or a substitute for authenticated, encrypted messaging.

The loader also keeps legacy credit-card CSV support for old experiments, but
the default simulation path, feature engineering, and database model are aligned
with the Indian banking transaction schema.
