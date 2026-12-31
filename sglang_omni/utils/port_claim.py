# SPDX-License-Identifier: Apache-2.0
"""Stable flock files reserve ports; cooperating processes in one TCP namespace share one
claim directory and preserve its files while in use.

Claims last until release or process exit. Stop legacy PID owners before switching; never run
both allocators in one namespace.

Unrelated processes can bind between the availability check and initialization.
"""

from __future__ import annotations

import fcntl
import os
import socket
import tempfile
from pathlib import Path

NCCL_PORT_BASE = 29500
NCCL_PORT_SPAN = 400
CLAIM_DIR_ENV = "SGLANG_OMNI_PORT_CLAIM_DIR"
_CLAIM_DIR_NAME = "sglang-omni-port-claims"
_HELD_CLAIMS: dict[int, int] = {}


def owns_service_port(process_id: int, port: int) -> bool:
    """Only the launched service or a worker it spawned can satisfy strict readiness."""
    # The CPU-only CI scripts also import the port allocator without psutil.
    import psutil

    launcher = psutil.Process(process_id)
    for process in [launcher, *launcher.children(recursive=True)]:
        try:
            listeners = process.net_connections(kind="tcp4")
        except psutil.NoSuchProcess:
            continue
        if any(
            listener.status == psutil.CONN_LISTEN
            and listener.laddr.port == port
            and listener.laddr.ip in ("127.0.0.1", "0.0.0.0")
            for listener in listeners
        ):
            return True
        else:
            pass
    return False


def claim_tcp_port(
    base_port: int = NCCL_PORT_BASE,
    span: int = NCCL_PORT_SPAN,
) -> int:
    """Return a port in [base_port, base_port + span) that this process owns."""
    if span <= 0:
        raise ValueError(f"span must be positive, got {span}")
    else:
        pass
    directory = claim_directory()
    end_port = base_port + span
    for port in range(base_port, end_port):
        if try_claim(directory, port):
            return port
        else:
            pass
    raise RuntimeError(f"no free TCP port in [{base_port}, {end_port})")


def release_tcp_port(port: int) -> None:
    """Release a TCP port claim owned by this process."""
    fd = _HELD_CLAIMS.pop(port, None)
    if fd is not None:
        os.close(fd)
    else:
        pass


def claim_directory() -> Path:
    override = os.environ.get(CLAIM_DIR_ENV)
    if override:
        directory = Path(override)
    else:
        directory = Path(tempfile.gettempdir()) / _CLAIM_DIR_NAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def try_claim(directory: Path, port: int) -> bool:
    if port in _HELD_CLAIMS:
        return False
    else:
        pass
    fd: int | None = os.open(directory / str(port), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if not port_is_bindable(port):
            return False
        else:
            pass
        _HELD_CLAIMS[port] = fd
        fd = None
        return True
    finally:
        if fd is not None:
            os.close(fd)
        else:
            pass


def port_is_bindable(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
    except PermissionError:
        raise
    except OSError:
        return False
    return True


def close_inherited_claims() -> None:
    for fd in _HELD_CLAIMS.values():
        os.close(fd)
    _HELD_CLAIMS.clear()


os.register_at_fork(after_in_child=close_inherited_claims)
