# SPDX-License-Identifier: Apache-2.0
"""How the Duo stage talks to its rank groups (Intent, Realization and the Codec tiles): one command to every rank, one reply from each."""

import logging
import multiprocessing
from collections.abc import Callable
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import NoReturn, Protocol

from sglang_omni.utils.process import terminate_gpu_worker

logger = logging.getLogger(__name__)

# Note (Junnan Li): A rank's first reply comes after it loads its checkpoint, the longest step a rank takes.
RANK_REPLY_TIMEOUT_S = 600
# Note (Junnan Li): As the Duo release's Intent ranks: a rank gets this long to exit once told to stop, and again once terminated, before it is killed.
RANK_EXIT_TIMEOUT_S = 10


class Reply(Protocol):
    error: str | None


class RankGroupFailure(RuntimeError):
    """A rank exited or did not answer, so the group can serve no session."""


def receive_replies(
    connections: list[Connection], processes: list[BaseProcess], group: str
) -> list[Reply]:
    """One reply from every rank, in rank order. A rank's error fails only the session of the command."""
    replies = []
    for connection in connections:
        ready = wait(
            [connection, *(process.sentinel for process in processes)],
            timeout=RANK_REPLY_TIMEOUT_S,
        )
        if connection not in ready:
            raise RankGroupFailure(f"{group} rank exited or timed out")
        else:
            pass
        try:
            replies.append(connection.recv())
        except EOFError as error:
            raise RankGroupFailure(f"{group} rank exited") from error
    errors = [reply.error for reply in replies if reply.error is not None]
    if errors:
        raise RuntimeError(errors[0])
    else:
        return replies


def start_ranks(
    target: Callable[..., None],
    devices: tuple[int, ...],
    *args: object,
    group: str,
    connections: list[Connection],
    processes: list[BaseProcess],
    stop: Callable[[], None],
) -> None:
    """Start target(connection, rank, devices, *args) in one process per device and wait until every rank has loaded."""
    context = multiprocessing.get_context("spawn")
    try:
        for rank in range(len(devices)):
            parent, child = context.Pipe()
            process = context.Process(
                target=target, args=(child, rank, devices, *args), daemon=True
            )
            process.start()
            child.close()
            connections.append(parent)
            processes.append(process)
        receive_replies(connections, processes, group)
    except BaseException:
        stop()
        raise


def exchange(
    connections: list[Connection],
    processes: list[BaseProcess],
    command: object,
    *,
    group: str,
    stop: Callable[[], None],
) -> list[Reply]:
    """Send the command to every rank and return their replies; a rank group that fails stops the stage."""
    try:
        for connection in connections:
            connection.send(command)
        return receive_replies(connections, processes, group)
    except (RankGroupFailure, OSError):
        fail_stage(group, stop)


def fail_stage(group: str, stop: Callable[[], None]) -> NoReturn:
    # Note (Junnan Li): A rank in a collective with an exited peer never returns, so the stage process exits and the pipeline reports the failure instead of refusing every later session.
    logger.exception("%s rank group failed; stopping the Duo stage", group)
    stop()
    terminate_gpu_worker()


def stop_ranks(
    connections: list[Connection], processes: list[BaseProcess], *, abort: bool
) -> None:
    if not abort:
        for connection in connections:
            try:
                connection.send(None)
            except OSError:
                # Note (Junnan Li): A rank that already exited has closed its pipe.
                pass
        for process in processes:
            process.join(timeout=RANK_EXIT_TIMEOUT_S)
    else:
        pass
    for process in processes:
        if process.is_alive():
            process.terminate()
        else:
            pass
    for process in processes:
        process.join(timeout=RANK_EXIT_TIMEOUT_S)
        if process.is_alive():
            process.kill()
            process.join()
        else:
            pass
    processes.clear()
    for connection in connections:
        connection.close()
    connections.clear()
