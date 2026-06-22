from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Optional, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

from mbfin.utils.log_config import get_logger

logger = get_logger(__name__)

# ── Oversampling Configurations ──────────────────────────────────────────────

OversampleStrategy = Literal["none", "random", "smote", "smote_tomek", "adasyn"]

# ── Dataset Layout Constants ──────────────────────────────────────────────────

INDIAN_LABEL_COL = "is_fraud"
INDIAN_DATE_COL = "transaction_date"
INDIAN_TIME_COL = "transaction_time"
INDIAN_NUMERIC_COLS = [
    "transaction_amount",
    "account_balance",
    "credit_score",
    "has_loan",
    "emi_amount",
    "transaction_hour",
]
INDIAN_CATEGORICAL_COLS = [
    "account_type",
    "transaction_type",
    "transaction_direction",
    "merchant_category",
    "state",
    "loan_type",
    "transaction_status",
    "channel",
    "kyc_status",
]

LEGACY_LABEL_COL = "Class"   # 0 = legitimate, 1 = fraud
LEGACY_AMOUNT_COL = "Amount"
LEGACY_TIME_COL = "Time"     
LEGACY_PCA_COLS = [f"V{i}" for i in range(1, 29)]
LEGACY_FEATURE_COLS = LEGACY_PCA_COLS + [LEGACY_AMOUNT_COL, "Intercept"]

LABEL_ALIASES = {INDIAN_LABEL_COL, LEGACY_LABEL_COL}
INDIAN_GROUP_COL = "customer_id"


# ── PyTorch Multi-Worker Dataset Ecosystem ───────────────────────────────────

class TransactionDataset(Dataset):
    """
    Memory-efficient Dataset optimized for concurrent worker environments.
    
    Accepts raw preprocessed or oversampled arrays. Casts to deep learning 
    datatypes natively without dynamic casting overhead within worker loops.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError(f"X and y must have matching lengths; got {len(X)} and {len(y)}")
        
        # float32 saves 50% RAM/VRAM over float64 and speeds up tensor processing
        self.X = X.astype(np.float32, copy=False)
        self.y = y.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self.X[idx], self.y[idx]


# ── Thread-Safe Loader Factory Entrypoints ────────────────────────────────────

def make_concurrent_train_loader(
    X_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int,
    num_workers: int = 4,
) -> DataLoader:
    """
    Builds a high-throughput multi-worker training loader.
    
    Uses standard index shuffling over the pre-generated synthetic feature spaces.
    This guarantees that workers pull independent, diversified synthetic variants,
    safely avoiding the Precision collapse caused by index duplication traps.
    """
    dataset = TransactionDataset(X_train, y_train)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,                  # Shuffles synthetic and real variations evenly
        num_workers=num_workers,
        pin_memory=True,               # Direct fast page-locked host-to-device transfers
        persistent_workers=True if num_workers > 0 else False,  # Keeps worker threads warm across epochs
        drop_last=True                 # Prevents noisy gradients from trailing tiny batches
    )


def make_eval_loader(
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    batch_size: int,
    num_workers: int = 2
) -> DataLoader:
    """
    Builds a standard validation or testing data loader.
    
    Evaluation data is never oversampled or balanced, preserving the true environmental
    imbalance (e.g. 0.89%) to yield accurate real-world Precision, Recall, and MCC values.
    """
    dataset = TransactionDataset(X_eval, y_eval)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )


# ── Array-Level Oversampling Framework (Pre-Worker Stage) ───────────────────

def oversample_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: OversampleStrategy = "smote",
    oversample_ratio: float = 1.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resample flat arrays directly using standard imbalanced-learn algorithms.
    Runs statically on the CPU before launching deep learning dataloaders.
    """
    if strategy == "none":
        return X_train, y_train

    if not 0.0 < oversample_ratio <= 1.0:
        raise ValueError(f"oversample_ratio must be in (0, 1]; got {oversample_ratio!r}")

    n_majority = int(np.sum(y_train == 0))
    n_minority = int(np.sum(y_train == 1))

    if n_minority == 0:
        logger.warning("oversample_training_data: no minority samples found; skipping")
        return X_train, y_train

    if n_minority >= n_majority:
        logger.info("oversample_training_data: classes already balanced; skipping", n_majority=n_majority, n_minority=n_minority)
        return X_train, y_train

    n_minority_target = max(n_minority, int(oversample_ratio * n_majority))
    sampling_strategy = {1: n_minority_target}

    def _import_from_imblearn(module_name: str, class_name: str):
        try:
            import importlib
            module = importlib.import_module(f"imblearn.{module_name}")
            return getattr(module, class_name)
        except ImportError as exc:
            raise ImportError(
                f"'{class_name}' requires the 'imbalanced-learn' package. "
                "Install it with: pip install imbalanced-learn"
            ) from exc

    k_neighbors = min(5, n_minority - 1)
    if k_neighbors < 1 and strategy in ["smote", "smote_tomek", "adasyn"]:
        logger.warning(f"Strategy '{strategy}' requires >= 2 minority samples; falling back to RandomOverSampler")
        strategy = "random"

    if strategy == "random":
        RandomOverSampler = _import_from_imblearn("over_sampling", "RandomOverSampler")
        sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)
    elif strategy == "smote":
        SMOTE = _import_from_imblearn("over_sampling", "SMOTE")
        sampler = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=random_state)
    elif strategy == "smote_tomek":
        SMOTE = _import_from_imblearn("over_sampling", "SMOTE")
        SMOTETomek = _import_from_imblearn("combine", "SMOTETomek")
        smote_step = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=random_state)
        sampler = SMOTETomek(smote=smote_step, random_state=random_state)
    elif strategy == "adasyn":
        ADASYN = _import_from_imblearn("over_sampling", "ADASYN")
        sampler = ADASYN(sampling_strategy=sampling_strategy, n_neighbors=k_neighbors, random_state=random_state)
    else:
        raise ValueError(f"Unknown oversample strategy: {strategy!r}")

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    
    logger.info(
        "Oversampling applied to training matrix split",
        strategy=strategy,
        n_before=len(y_train),
        n_after=len(y_res),
        fraud_before=n_minority,
        fraud_after=int(np.sum(y_res == 1))
    )
    return X_res.astype(np.float64), y_res.astype(np.int32)


# ── Data Loading & Ingestion Pipeline ────────────────────────────────────────

def load_csv(path: str | Path, exclude_time: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    logger.info("CSV loaded", path=str(path), rows=len(df))
    if exclude_time and LEGACY_TIME_COL in df.columns:
        df = df.drop(columns=[LEGACY_TIME_COL])
    df["Intercept"] = 1.0
    return df


def load_from_postgres(engine, table: str = "transactions", limit: Optional[int] = None) -> pd.DataFrame:
    query = f"SELECT * FROM {table}"
    if limit:
        query += f" LIMIT {limit}"
    df = pd.read_sql(query, engine)
    df["Intercept"] = 1.0
    logger.info("DB data loaded", table=table, rows=len(df))
    return df


# ── Feature Engineering & Processing ──────────────────────────────────────────

def prepare_features(
    df: pd.DataFrame,
    oversample: OversampleStrategy = "none",
    oversample_ratio: float = 1.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    if INDIAN_LABEL_COL in df.columns:
        X, y, scaler = _prepare_indian_banking_features(df)
    elif LEGACY_LABEL_COL in df.columns:
        X, y, scaler = _prepare_legacy_creditcard_features(df)
    else:
        raise ValueError(f"Unsupported transaction schema. Expected label columns: {sorted(LABEL_ALIASES)}")

    X, y = oversample_training_data(X, y, strategy=oversample, oversample_ratio=oversample_ratio, random_state=random_state)
    return X, y, scaler


def split_raw_dataframe(df: pd.DataFrame, strategy: str = "time", test_size: float = 0.25, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "time":
        order = _time_order(df)
        split_idx = int(len(order) * (1.0 - test_size))
        split_idx = min(max(split_idx, 1), len(order) - 1)
        return df.iloc[order[:split_idx]].copy(), df.iloc[order[split_idx:]].copy()

    if strategy == "stratified":
        label_col = _label_column(df)
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[label_col])
        return train_df.copy(), test_df.copy()

    raise ValueError(f"Unknown split strategy: {strategy!r}")


def prepare_features_from_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oversample: OversampleStrategy = "none",
    oversample_ratio: float = 1.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    if INDIAN_LABEL_COL in train_df.columns:
        X_train, X_test, y_train, y_test, scaler = _prepare_indian_banking_train_test(train_df, test_df)
    elif LEGACY_LABEL_COL in train_df.columns:
        X_train, X_test, y_train, y_test, scaler = _prepare_legacy_creditcard_train_test(train_df, test_df)
    else:
        raise ValueError(f"Unsupported transaction schema. Expected label columns: {sorted(LABEL_ALIASES)}")

    X_train, y_train = oversample_training_data(X_train, y_train, strategy=oversample, oversample_ratio=oversample_ratio, random_state=random_state)
    return X_train, X_test, y_train, y_test, scaler


# ── Sequence Structuring (LSTM Support) ──────────────────────────────────────

def make_lstm_windows(
    df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    lookback: int = 12,
    group_col: str = INDIAN_GROUP_COL,
) -> tuple[np.ndarray, np.ndarray]:
    if lookback <= 0:
        raise ValueError("lookback must be > 0")
    if len(df) != len(X) or len(df) != len(y):
        raise ValueError("df, X, and y must contain the same number of rows")

    tmp = df.copy()
    tmp["_mbfin_pos"] = np.arange(len(tmp))
    tmp["_mbfin_ts"] = _timestamps(tmp)
    groups = tmp.groupby(group_col, sort=False) if group_col in tmp.columns else [(None, tmp)]

    windows: list[np.ndarray] = []
    labels: list[int] = []
    for _, group in groups:
        ordered_pos = group.sort_values(["_mbfin_ts", "_mbfin_pos"])["_mbfin_pos"].to_numpy()
        if len(ordered_pos) < lookback:
            continue
        for end in range(lookback - 1, len(ordered_pos)):
            idx = ordered_pos[end - lookback + 1: end + 1]
            windows.append(X[idx])
            labels.append(int(y[idx[-1]]))

    if not windows:
        raise ValueError(f"No LSTM windows built with lookback={lookback}.")

    return np.stack(windows).astype(np.float64), np.asarray(labels, dtype=np.int32)


# ── Simulation Partitioning ──────────────────────────────────────────────────

def partition_for_simulation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_banks: int,
    strategy: str = "iid",
    seed: int = 42,
    oversample: OversampleStrategy = "random",
    oversample_ratio: float = 1.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)

    if strategy == "iid":
        idx = rng.permutation(len(X_train))
        splits = np.array_split(idx, n_banks)
        partitions = [(X_train[s], y_train[s]) for s in splits]
    elif strategy == "niid":
        sort_idx = np.argsort(X_train[:, 0])
        splits = np.array_split(sort_idx, n_banks)
        partitions = [(X_train[s], y_train[s]) for s in splits]
    elif strategy == "skewed":
        fraud_idx = np.where(y_train == 1)[0]
        legit_idx = np.where(y_train == 0)[0]
        rng.shuffle(fraud_idx)
        rng.shuffle(legit_idx)

        n_fraud_b0 = int(0.8 * len(fraud_idx))
        fraud_per_bank = [
            (
                fraud_idx[:n_fraud_b0]
                if i == 0
                else fraud_idx[n_fraud_b0:][
                    i * (len(fraud_idx) - n_fraud_b0) // (n_banks - 1):
                    (i + 1) * (len(fraud_idx) - n_fraud_b0) // (n_banks - 1)
                ]
            )
            for i in range(n_banks)
        ]
        legit_splits = np.array_split(legit_idx, n_banks)
        partitions = []
        for i in range(n_banks):
            combined = np.concatenate([fraud_per_bank[i], legit_splits[i]])
            rng.shuffle(combined)
            partitions.append((X_train[combined], y_train[combined]))
    else:
        raise ValueError(f"Unknown partition strategy: {strategy!r}")

    if oversample != "none":
        resampled: list[tuple[np.ndarray, np.ndarray]] = []
        for bank_id, (X_i, y_i) in enumerate(partitions):
            X_i, y_i = oversample_training_data(X_i, y_i, strategy=oversample, oversample_ratio=oversample_ratio, random_state=seed + bank_id)
            resampled.append((X_i, y_i))
        return resampled

    return partitions


# ── Internal Engine Helpers ──────────────────────────────────────────────────

def _label_column(df: pd.DataFrame) -> str:
    if INDIAN_LABEL_COL in df.columns: return INDIAN_LABEL_COL
    if LEGACY_LABEL_COL in df.columns: return LEGACY_LABEL_COL
    raise ValueError(f"Expected label column. Options: {sorted(LABEL_ALIASES)}")

def _timestamps(df: pd.DataFrame) -> pd.Series:
    if INDIAN_DATE_COL in df.columns:
        date_part = df[INDIAN_DATE_COL].astype(str)
        if INDIAN_TIME_COL in df.columns:
            time_part = df[INDIAN_TIME_COL].astype(str)
            return pd.to_datetime(date_part + " " + time_part, errors="coerce")
        return pd.to_datetime(date_part, errors="coerce")
    if LEGACY_TIME_COL in df.columns:
        return pd.to_datetime(pd.to_numeric(df[LEGACY_TIME_COL], errors="coerce").fillna(0.0), unit="s")
    return pd.Series(pd.RangeIndex(len(df)), index=df.index)

def _time_order(df: pd.DataFrame) -> np.ndarray:
    timestamps = _timestamps(df)
    return np.lexsort((np.arange(len(df)), timestamps.fillna(pd.Timestamp.min).to_numpy()))

def _add_indian_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df.copy()
    if INDIAN_DATE_COL in feature_df.columns:
        tx_date = pd.to_datetime(feature_df[INDIAN_DATE_COL], errors="coerce")
        feature_df["transaction_dayofweek"] = tx_date.dt.dayofweek.fillna(0).astype(int)
        feature_df["transaction_month"] = tx_date.dt.month.fillna(0).astype(int)
    if INDIAN_TIME_COL in feature_df.columns:
        tx_time = pd.to_datetime(feature_df[INDIAN_TIME_COL], format="%H:%M", errors="coerce")
        feature_df["transaction_minute"] = tx_time.dt.minute.fillna(0).astype(int)
    return feature_df

def _indian_numeric_cols(feature_df: pd.DataFrame) -> list[str]:
    return [c for c in [*INDIAN_NUMERIC_COLS, "transaction_dayofweek", "transaction_month", "transaction_minute"] if c in feature_df.columns]

def _prepare_indian_banking_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    missing = [c for c in [INDIAN_LABEL_COL, *INDIAN_NUMERIC_COLS] if c not in df.columns]
    if missing: raise ValueError(f"Indian banking dataset missing: {missing}")
    feature_df = _add_indian_derived_features(df)
    numeric_cols = _indian_numeric_cols(feature_df)
    categorical_cols = [c for c in INDIAN_CATEGORICAL_COLS if c in feature_df.columns]
    numeric_features = feature_df[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    categorical_features = pd.get_dummies(feature_df[categorical_cols].fillna("Unknown"), columns=categorical_cols, dtype=np.float64)
    scaler = StandardScaler()
    numeric_scaled = pd.DataFrame(scaler.fit_transform(numeric_features), columns=numeric_cols, index=feature_df.index)
    X_df = pd.concat([numeric_scaled, categorical_features, feature_df[["Intercept"]]], axis=1)
    return X_df.to_numpy(dtype=np.float64), feature_df[INDIAN_LABEL_COL].astype(np.int32).to_numpy(), scaler

def _prepare_indian_banking_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    train_features = _add_indian_derived_features(train_df)
    test_features = _add_indian_derived_features(test_df)
    numeric_cols = _indian_numeric_cols(train_features)
    categorical_cols = [c for c in INDIAN_CATEGORICAL_COLS if c in train_features.columns]
    scaler = StandardScaler()
    train_numeric = train_features[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    test_numeric = test_features[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    train_numeric_scaled = pd.DataFrame(scaler.fit_transform(train_numeric), columns=numeric_cols, index=train_features.index)
    test_numeric_scaled = pd.DataFrame(scaler.transform(test_numeric), columns=numeric_cols, index=test_features.index)
    train_cat = pd.get_dummies(train_features[categorical_cols].fillna("Unknown"), columns=categorical_cols, dtype=np.float64)
    test_cat = pd.get_dummies(test_features[categorical_cols].fillna("Unknown"), columns=categorical_cols, dtype=np.float64).reindex(columns=train_cat.columns, fill_value=0.0)
    X_train_df = pd.concat([train_numeric_scaled, train_cat, train_features[["Intercept"]]], axis=1)
    X_test_df = pd.concat([test_numeric_scaled, test_cat, test_features[["Intercept"]]], axis=1)
    return X_train_df.to_numpy(dtype=np.float64), X_test_df.to_numpy(dtype=np.float64), train_features[INDIAN_LABEL_COL].astype(np.int32).to_numpy(), test_features[INDIAN_LABEL_COL].astype(np.int32).to_numpy(), scaler

def _prepare_legacy_creditcard_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    available_features = [c for c in LEGACY_FEATURE_COLS if c in df.columns]
    X_raw = df[available_features].values.astype(np.float64)
    y = df[LEGACY_LABEL_COL].values.astype(np.int32)
    amount_idx = available_features.index(LEGACY_AMOUNT_COL) if LEGACY_AMOUNT_COL in available_features else None
    scaler = StandardScaler()
    if amount_idx is not None:
        X_raw[:, amount_idx] = scaler.fit_transform(X_raw[:, amount_idx].reshape(-1, 1)).ravel()
    return X_raw, y, scaler

def _prepare_legacy_creditcard_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    available_features = [c for c in LEGACY_FEATURE_COLS if c in train_df.columns]
    X_train = train_df[available_features].to_numpy(dtype=np.float64)
    X_test = test_df[available_features].to_numpy(dtype=np.float64)
    y_train = train_df[LEGACY_LABEL_COL].to_numpy(dtype=np.int32)
    y_test = test_df[LEGACY_LABEL_COL].to_numpy(dtype=np.int32)
    amount_idx = available_features.index(LEGACY_AMOUNT_COL) if LEGACY_AMOUNT_COL in available_features else None
    scaler = StandardScaler()
    if amount_idx is not None:
        X_train[:, amount_idx] = scaler.fit_transform(X_train[:, amount_idx].reshape(-1, 1)).ravel()
        X_test[:, amount_idx] = scaler.transform(X_test[:, amount_idx].reshape(-1, 1)).ravel()
    return X_train, X_test, y_train, y_test, scaler


# ── Post-Split Public Utilities ──────────────────────────────────────────────

def train_test_split_stratified(X: np.ndarray, y: np.ndarray, test_size: float = 0.1, random_state: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def train_test_split_time_ordered(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, test_size: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < test_size < 1.0: raise ValueError("test_size must be between 0 and 1")
    order = _time_order(df)
    split_idx = int(len(order) * (1.0 - test_size))
    split_idx = min(max(split_idx, 1), len(order) - 1)
    return X[order[:split_idx]], X[order[split_idx:]], y[order[:split_idx]], y[order[split_idx:]]

def sample_local_batch(X: np.ndarray, y: np.ndarray, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    indices = rng.choice(n, size=min(batch_size, n), replace=False)
    return X[indices], y[indices]

def dataset_stats(X: np.ndarray, y: np.ndarray) -> dict:
    n_fraud = int(y.sum())
    n_total = len(y)
    return {
        "n_total": n_total,
        "n_fraud": n_fraud,
        "n_legitimate": n_total - n_fraud,
        "fraud_rate": n_fraud / n_total if n_total > 0 else 0.0,
        "n_features": X.shape[-1],
    }