# SPDX-License-Identifier: Apache-2.0
"""Network connection utilities."""

from __future__ import annotations

import importlib
import logging
import socket

logger = logging.getLogger(__name__)


def owns_service_port(process_id: int, port: int) -> bool:
    """Only the launched service or a worker it spawned can satisfy strict readiness."""
    # CI scripts can look up ports without the service runtime installed.
    psutil = importlib.import_module("psutil")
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


def find_available_port(host: str = "0.0.0.0", port: int | None = None) -> int:
    """
    Find a free port on the host if the port is not provided. If the port is provided, check if it is available.

    Args:
        host: The host to bind to. Default is "0.0.0.0".
        port: The port to bind to. Default is None, which means a free port will be found.

    Returns:
        The available port.
    """
    if port is not None:
        # check if the given port can be used
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, port))
                return port
        except OSError:
            logger.warning(f"Port {port} is already in use on {host}.")
    else:
        pass

    # find the available port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        free_port = s.getsockname()[1]

    if port is not None:
        logger.warning(f"Using port {free_port} instead.")
    else:
        logger.info(f"Found available port {free_port}.")
    return free_port
