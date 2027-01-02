"""A gateway of its own, with its own browser, for each run of an external benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from common_tasks.core import gateway_root

START_TIMEOUT_SECONDS = 60
STOP_TIMEOUT_SECONDS = 10


@dataclass(kw_only=True)
class GatewayAddress:
    websocket_url: str
    browser_url: str


@dataclass(kw_only=True)
class Row:
    """What every benchmark records for one run. A run with an error measured nothing."""

    variant: str
    run: int
    error: str | None = None


def positive(text: str) -> int:
    """An argument that counts something."""
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    else:
        return number


def free_ports(count: int) -> list[int]:
    listeners = [socket.create_server(("127.0.0.1", 0)) for _ in range(count)]
    ports = [listener.getsockname()[1] for listener in listeners]
    for listener in listeners:
        listener.close()
    return ports


@asynccontextmanager
async def running_gateway(
    folder: Path, config: Path | None
) -> AsyncIterator[GatewayAddress]:
    """Starts the gateway in browser mode, with a fresh profile and no window, and waits until it answers.

    The profile, screen and start page are fixed, because a benchmark may approve whatever the gateway asks.
    """
    port, browser_port = free_ports(2)
    command = [sys.executable, "-m", "gateway"]
    if config is not None:
        command += ["--config", str(config.resolve())]
    else:
        pass
    command += ["--host", "127.0.0.1", "--port", str(port)]
    command += ["--cdp-port", str(browser_port)]
    command += ["--no-desktop", "--no-client-screen", "--no-headed"]
    command += ["--browser-profile", "", "--start-url", "about:blank"]
    command += ["--session-log-dir", str(folder.resolve() / "sessions")]
    log_path = folder / "gateway.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=gateway_root(), stdout=log, stderr=log
        )
    try:
        await wait_until_ready(process, port, log_path)
        yield GatewayAddress(
            websocket_url=f"ws://127.0.0.1:{port}/ws",
            browser_url=f"http://127.0.0.1:{browser_port}",
        )
    finally:
        await stop(process)


async def wait_until_ready(
    process: asyncio.subprocess.Process, port: int, log_path: Path
) -> None:
    deadline = asyncio.get_running_loop().time() + START_TIMEOUT_SECONDS
    async with httpx.AsyncClient(trust_env=False) as client:
        while asyncio.get_running_loop().time() < deadline:
            if process.returncode is not None:
                raise RuntimeError(f"The gateway did not start, see {log_path}")
            else:
                pass
            try:
                await client.get(f"http://127.0.0.1:{port}/")
                return
            except httpx.TransportError:
                await asyncio.sleep(0.25)
    raise RuntimeError(f"The gateway was not ready in time, see {log_path}")


async def stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), STOP_TIMEOUT_SECONDS)
        except TimeoutError:
            process.kill()
            await process.wait()
    else:
        pass


def write_row(path: Path, row: Row) -> None:
    """Appends the row, so that an interrupted batch keeps what it measured."""
    line = json.dumps(asdict(row), ensure_ascii=False)
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{line}\n")
    print(line, flush=True)
