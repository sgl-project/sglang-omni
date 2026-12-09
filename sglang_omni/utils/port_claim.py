# SPDX-License-Identifier: Apache-2.0
"""Cross-process localhost TCP port claims held through stable flock files."""

from __future__ import annotations

import atexit
import fcntl
import os
import socket
import tempfile
from pathlib import Path

NCCL_PORT_BASE = 29500
NCCL_PORT_SPAN = 400
CLAIM_DIR_ENV = "SGLANG_OMNI_PORT_CLAIM_DIR"
_CLAIM_DIR_NAME = "sglang-omni-port-claims"
_HELD_CLAIMS: dict[Path, int] = {}


def claim_tcp_port(
    base_port: int = NCCL_PORT_BASE,
    span: int = NCCL_PORT_SPAN,
) -> int:
    """Return a port in ``[base_port, base_port + span)`` that this process owns."""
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
    """Close this process's retained claim for port, if it has one."""
    path = (claim_directory() / str(port)).resolve()
    claim_fd = _HELD_CLAIMS.pop(path, None)
    if claim_fd is not None:
        os.close(claim_fd)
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
    path = (directory / str(port)).resolve()
    if path in _HELD_CLAIMS:
        return False
    else:
        pass
    claim_fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(claim_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(claim_fd)
        return False
    except BaseException:
        os.close(claim_fd)
        raise

    try:
        if not port_is_bindable(port):
            os.close(claim_fd)
            return False
        else:
            pass
    except BaseException:
        os.close(claim_fd)
        raise

    _HELD_CLAIMS[path] = claim_fd
    return True


def port_is_bindable(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
    except PermissionError:
        raise
    except OSError:
        return False
    return True


def close_held_claims() -> None:
    claim_descriptors = list(_HELD_CLAIMS.values())
    _HELD_CLAIMS.clear()
    for claim_fd in claim_descriptors:
        try:
            os.close(claim_fd)
        except OSError:
            pass


atexit.register(close_held_claims)
os.register_at_fork(after_in_child=close_held_claims)
