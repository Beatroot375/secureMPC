"""
mbfin.utils.tcp_transport
─────────────────────────
Small TCP request/response transport used to simulate network latency between
workers and the central server in local simulation mode.

The transport is intentionally simple:
  • One request per connection
  • JSON payloads with base64-encoded binary fields
  • Optional artificial latency on the server side
"""
from __future__ import annotations

import base64
import json
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


_HEADER = struct.Struct("!I")


def _encode_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"__type__": "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, np.ndarray):
        return {"__type__": "ndarray", "data": value.tolist()}
    if isinstance(value, dict):
        return {k: _encode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode_value(v) for v in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict) and value.get("__type__") == "bytes":
        return base64.b64decode(value["data"].encode("ascii"))
    if isinstance(value, dict) and value.get("__type__") == "ndarray":
        return np.array(value["data"], dtype=np.float64)
    if isinstance(value, dict):
        return {k: _decode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_value(v) for v in value]
    return value


def _send_message(sock: socket.socket, payload: dict[str, Any]) -> None:
    data = json.dumps(_encode_value(payload), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    sock.sendall(_HEADER.pack(len(data)) + data)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("Socket closed while receiving message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_message(sock: socket.socket) -> dict[str, Any]:
    raw_len = _recv_exact(sock, _HEADER.size)
    (size,) = _HEADER.unpack(raw_len)
    data = _recv_exact(sock, size)
    return _decode_value(json.loads(data.decode("utf-8")))


@dataclass
class TCPServerConfig:
    host: str = "127.0.0.1"
    port: int = 0
    latency_ms: float = 0.0


class TCPServerThread(threading.Thread):
    """Serve worker requests over TCP and forward them to the in-process servicers."""

    def __init__(self, aggregation_servicer, key_exchange_servicer, config: TCPServerConfig) -> None:
        super().__init__(daemon=True)
        self._aggregation = aggregation_servicer
        self._key_exchange = key_exchange_servicer
        self._config = config
        self._stop_event = threading.Event()
        self._ready = threading.Event()
        self._server_socket: socket.socket | None = None
        self.bound_address: tuple[str, int] | None = None

    def run(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((self._config.host, self._config.port))
            server.listen()
            server.settimeout(0.5)
            self._server_socket = server
            self.bound_address = server.getsockname()
            self._ready.set()

            while not self._stop_event.is_set():
                try:
                    conn, _addr = server.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def wait_ready(self, timeout: float = 5.0) -> tuple[str, int]:
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("TCP transport server did not start in time")
        assert self.bound_address is not None
        return self.bound_address

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_socket is not None:
            try:
                self._server_socket.close()
            except OSError:
                pass

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            try:
                request = _recv_message(conn)
                response = self._dispatch(request)
                if self._config.latency_ms > 0:
                    time.sleep(self._config.latency_ms / 1000.0)
                _send_message(conn, {"ok": True, "result": response})
            except Exception as exc:  # pragma: no cover - best-effort transport shim
                _send_message(conn, {"ok": False, "error": repr(exc)})

    def _dispatch(self, request: dict[str, Any]) -> Any:
        method = request["method"]
        params = request.get("params", {})

        if method == "upload_public_key":
            self._key_exchange.upload_public_key(**params)
            return None
        if method == "get_peer_public_keys":
            return self._key_exchange.get_peer_public_keys(**params)
        if method == "submit_weights":
            weights = np.array(params["masked_weights"], dtype=np.float64)
            return self._aggregation.submit_weights(
                session_id=params["session_id"],
                bank_id=params["bank_id"],
                round_idx=params["round_idx"],
                masked_weights=weights,
                epsilon_used=params["epsilon_used"],
                nonce=params["nonce"],
            )
        if method == "get_global_model":
            result = self._aggregation.get_global_model(
                session_id=params["session_id"],
                round_idx=params["round_idx"],
            )
            return None if result is None else result.tolist()

        raise ValueError(f"Unknown TCP transport method: {method}")


class TCPClientProxy:
    """Client-side proxy that forwards calls over the TCP transport."""

    def __init__(self, host: str, port: int, timeout_sec: float = 30.0) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout_sec

    def _request(self, method: str, **params: Any) -> Any:
        with socket.create_connection((self._host, self._port), timeout=self._timeout) as sock:
            _send_message(sock, {"method": method, "params": params})
            response = _recv_message(sock)
        if not response.get("ok", False):
            raise RuntimeError(response.get("error", "TCP transport request failed"))
        return response.get("result")

    def upload_public_key(self, **params: Any) -> None:
        self._request("upload_public_key", **params)

    def get_peer_public_keys(self, **params: Any) -> dict[str, bytes]:
        return self._request("get_peer_public_keys", **params)

    def submit_weights(self, **params: Any) -> bool:
        return bool(self._request("submit_weights", **params))

    def get_global_model(self, **params: Any) -> np.ndarray | None:
        result = self._request("get_global_model", **params)
        return None if result is None else np.array(result, dtype=np.float64)
