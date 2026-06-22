"""
mbfin.utils.serialization
──────────────────────────
Helpers for converting numpy arrays to/from protobuf repeated-double fields,
and for modular arithmetic on float weight vectors.
"""
from __future__ import annotations

import struct
from typing import Sequence

import numpy as np


# ── Float / Protobuf conversion ───────────────────────────────────────────────

def weights_to_proto(weights: np.ndarray) -> list[float]:
    """Flatten a weight array to a plain Python list for protobuf repeated double."""
    return weights.flatten().tolist()


def weights_from_proto(values: Sequence[float], shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Reconstruct a numpy array from a protobuf repeated double field."""
    arr = np.array(values, dtype=np.float64)
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


# ── Modular arithmetic helpers ────────────────────────────────────────────────

def mod_add(a: np.ndarray, b: np.ndarray, modulus: float) -> np.ndarray:
    """Element-wise (a + b) mod modulus — for float arrays."""
    return np.fmod(a + b, modulus)


def mod_sum(arrays: list[np.ndarray], modulus: float) -> np.ndarray:
    """Sum all arrays element-wise under modulus."""
    if not arrays:
        raise ValueError("Cannot sum empty list of arrays")
    result = np.zeros_like(arrays[0], dtype=np.float64)
    for arr in arrays:
        result = mod_add(result, arr, modulus)
    return result


# ── Integer packing for large integers (DH keys) ─────────────────────────────

def int_to_bytes(n: int, length: int | None = None) -> bytes:
    """Big-endian encoding of a non-negative integer."""
    if n == 0:
        return b"\x00"
    byte_length = (n.bit_length() + 7) // 8
    b = n.to_bytes(byte_length, "big")
    if length is not None:
        b = b.rjust(length, b"\x00")
    return b


def bytes_to_int(b: bytes) -> int:
    """Decode big-endian bytes to integer."""
    return int.from_bytes(b, "big")


# ── Nonce generation ──────────────────────────────────────────────────────────

def make_nonce(size: int = 16) -> bytes:
    """Generate a cryptographically random nonce."""
    import secrets
    return secrets.token_bytes(size)