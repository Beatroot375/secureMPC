"""
mbfin.crypto.diffie_hellman
────────────────────────────
Diffie-Hellman key agreement over the RFC 3526 2048-bit MODP Group 14.

Protocol:
  1.  Each party Pᵢ generates a private scalar aᵢ ∈ ℤq at random.
  2.  Pᵢ computes and publishes public key pkᵢ = g^aᵢ mod p.
  3.  Any pair (Pᵢ, Pⱼ) can compute the shared secret:
          cᵢⱼ = pkⱼ^aᵢ mod p  =  pkᵢ^aⱼ mod p  =  g^(aᵢaⱼ) mod p
  4.  Derive a uniform key:  rᵢⱼ = HKDF-SHA256(cᵢⱼ, info=kdf_info)

Security model: passive/semi-honest adversaries.
For malicious security, replace with authenticated DH (e.g. SIGMA protocol).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from typing import Dict

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from mbfin.utils.serialization import bytes_to_int, int_to_bytes


# RFC 3526 Group 14 — 2048-bit MODP safe prime
DH_P = int(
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
DH_G = 2
DH_Q = (DH_P - 1) // 2   # group order for the safe prime subgroup

KDF_INFO = b"mbfin-v1-pairwise-key"
KDF_HASH = hashes.SHA256()
KEY_BYTES = 32   # 256-bit derived keys


@dataclass
class DHKeyPair:
    """A single Diffie-Hellman key pair for one peer relationship."""
    private_key: int
    public_key: int   # g^private mod p  (bytes representation in .public_key_bytes)

    @property
    def public_key_bytes(self) -> bytes:
        return int_to_bytes(self.public_key, length=256)  # 2048-bit = 256 bytes


@dataclass
class KeyExchangeState:
    """Holds all DH state for one bank across N-1 peer relationships."""
    bank_id: str
    # key: peer_bank_id, value: DHKeyPair for that relationship
    key_pairs: Dict[str, DHKeyPair] = field(default_factory=dict)
    # Derived shared keys after exchange: key = peer_bank_id
    shared_keys: Dict[str, bytes] = field(default_factory=dict)


def generate_keypair() -> DHKeyPair:
    """Generate a fresh DH private/public key pair."""
    # Draw private key uniformly from [2, q-2]
    a = secrets.randbelow(DH_Q - 3) + 2
    pk = pow(DH_G, a, DH_P)
    return DHKeyPair(private_key=a, public_key=pk)


def derive_shared_key(my_private: int, peer_public_bytes: bytes) -> bytes:
    """
    Given my private scalar and a peer's serialised public key, compute the
    shared HKDF-derived symmetric key.

    Returns 32 bytes of uniform key material.
    """
    peer_public = bytes_to_int(peer_public_bytes)

    # Validate the peer public key is in the correct range
    if peer_public < 2 or peer_public >= DH_P - 1:
        raise ValueError("Peer public key is outside the valid range")

    # Shared DH secret: g^(a_i * a_j) mod p
    shared_secret_int = pow(peer_public, my_private, DH_P)
    shared_secret_bytes = int_to_bytes(shared_secret_int, length=256)

    # Key derivation: HKDF-SHA256
    hkdf = HKDF(
        algorithm=KDF_HASH,
        length=KEY_BYTES,
        salt=None,
        info=KDF_INFO,
    )
    derived = hkdf.derive(shared_secret_bytes)
    return derived


class PairwiseKeyManager:
    """
    Manages all N-1 pairwise shared keys for a single bank participant.

    The manager holds the bank's private scalars, accepts peer public keys
    as they arrive, derives shared keys via DH, and exposes a stable
    per-round pseudorandom offset stream via a PRG seeded from those keys.
    """

    def __init__(self, bank_id: str, peer_ids: list[str]) -> None:
        self.bank_id = bank_id
        self.peer_ids = peer_ids
        # Generate one key pair per peer relationship
        self._keypairs: dict[str, DHKeyPair] = {
            pid: generate_keypair() for pid in peer_ids
        }
        self._shared_keys: dict[str, bytes] = {}
        self._prg_seeds: dict[str, bytes] = {}

    # ── Public key publication ─────────────────────────────────────────────

    def get_public_key_for_peer(self, peer_id: str) -> bytes:
        """Return the serialised public key for a specific peer relationship."""
        return self._keypairs[peer_id].public_key_bytes

    def all_public_keys(self) -> dict[str, bytes]:
        """Return {peer_id: public_key_bytes} for all peers."""
        return {pid: kp.public_key_bytes for pid, kp in self._keypairs.items()}

    # ── Key derivation ─────────────────────────────────────────────────────

    def register_peer_public_key(self, peer_id: str, peer_pk_bytes: bytes) -> None:
        """Receive a peer's public key and derive the shared symmetric key."""
        if peer_id not in self._keypairs:
            raise KeyError(f"Unknown peer: {peer_id}")
        my_private = self._keypairs[peer_id].private_key
        shared = derive_shared_key(my_private, peer_pk_bytes)
        self._shared_keys[peer_id] = shared
        # Initial PRG seed = shared key (will be updated each round via PRG chaining)
        self._prg_seeds[peer_id] = shared

    def all_peers_registered(self) -> bool:
        return set(self._shared_keys.keys()) == set(self.peer_ids)

    # ── Per-round mask generation ──────────────────────────────────────────

    def get_round_mask(self, peer_id: str, size: int) -> tuple[bytes, "np.ndarray"]:  # type: ignore[name-defined]
        """
        Generate the pseudorandom mask rᵢⱼ for this round and advance the seed.

        Returns (new_seed, mask_array) where mask_array has `size` float64 elements.
        The sign convention (add vs subtract) is determined by the caller based on
        whether peer_id > self.bank_id lexicographically.
        """
        import numpy as np

        seed = self._prg_seeds[peer_id]

        # PRG: SHA-256(seed || counter) repeated to fill required bytes
        n_chunks = (size * 8 + 31) // 32  # 32 bytes = 256 bits per SHA-256
        raw_bytes = b""
        for i in range(n_chunks):
            counter = i.to_bytes(4, "big")
            raw_bytes += hashlib.sha256(seed + counter).digest()

        # Next seed: HMAC-SHA256(seed, b"next")
        new_seed = hmac.new(seed, b"next", hashlib.sha256).digest()
        self._prg_seeds[peer_id] = new_seed

        # Convert raw bytes → float64 values in [0, 2^32)
        n_floats = size
        mask_ints = [
            int.from_bytes(raw_bytes[i * 4: (i + 1) * 4], "big")
            for i in range(n_floats)
        ]
        mask_array = np.array(mask_ints, dtype=np.float64)
        return new_seed, mask_array

    def compute_aggregate_mask(self, size: int) -> "np.ndarray":  # type: ignore[name-defined]
        """
        Compute the total MPC mask for one weight vector of `size` elements.

        Convention (mirrors Protocol 1 from the paper):
          For peer j with j > self.bank_id (lexicographic order): ADD rᵢⱼ
          For peer k with k < self.bank_id:                        SUBTRACT rₖᵢ

        When all banks sum their masked weights, the masks cancel perfectly.
        """
        import numpy as np

        total_mask = np.zeros(size, dtype=np.float64)
        for peer_id in self.peer_ids:
            _, r = self.get_round_mask(peer_id, size)
            if peer_id > self.bank_id:
                total_mask += r
            else:
                total_mask -= r
        return total_mask