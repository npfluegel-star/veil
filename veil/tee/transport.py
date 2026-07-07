"""Length-framed message transport between the host and the enclave.

In production the host↔enclave link is AF_VSOCK (the only channel into a Nitro enclave). For local
development/testing (no enclave, e.g. macOS) it falls back to AF_INET (TCP) — same framing, so the
enclave/host code is identical; only the socket family differs.
"""

from __future__ import annotations

import socket
import struct


def _vsock_available() -> bool:
    return hasattr(socket, "AF_VSOCK")


def make_listener(port: int, cid=None):
    """Enclave side: listen on vsock (if available) else TCP loopback."""
    if _vsock_available():
        s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        s.bind((socket.VMADDR_CID_ANY, port))
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
    s.listen(8)
    return s


def connect(port: int, cid: int = None):
    """Host side: connect to the enclave over vsock (cid) else TCP loopback."""
    if _vsock_available() and cid is not None:
        s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        s.connect((cid, port))
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(("127.0.0.1", port))
    return s


def send(conn, data: bytes) -> None:
    conn.sendall(struct.pack(">I", len(data)) + data)


def recv(conn) -> bytes:
    hdr = _recvn(conn, 4)
    if not hdr:
        return b""
    (n,) = struct.unpack(">I", hdr)
    return _recvn(conn, n)


def _recvn(conn, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return buf
