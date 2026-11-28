# SPDX-License-Identifier: Apache-2.0
"""The Duo Realization tensor-parallel ranks, one process per GPU, behind the session owner.

Ported from the Duo release (inclusionAI/Duo).
"""

import atexit
import gc
import logging
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import timedelta
from multiprocessing.connection import Connection, wait
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as distributed
import torch.multiprocessing as multiprocessing
from sglang.srt.utils.common import freeze_gc

from sglang_omni.models.duo.native_execution import NativeDCPOptions
from sglang_omni.models.duo.realization_loading import RealizationCheckpoint
from sglang_omni.models.duo.realization_session import (
    RealizationArguments,
    RealizationBlock,
    RealizationRank,
)

logger = logging.getLogger(__name__)

RANK_REPLY_TIMEOUT_S = 600
RANK_STAGE_TIMINGS = (
    "cache_prefill_seconds",
    "cache_evict_seconds",
    "denoise_seconds",
    "worker_seconds",
)


@dataclass(kw_only=True)
class RankOpen:
    session_id: str
    seed: int
    sample_id: str


@dataclass(kw_only=True)
class RankAppend:
    session_id: str
    block: int
    conditioning: RealizationBlock


@dataclass(kw_only=True)
class RankCommit:
    session_id: str


@dataclass(kw_only=True)
class RankClose:
    session_id: str


@dataclass(kw_only=True)
class RankReply:
    video_latent: torch.Tensor | None = None
    audio_latent: torch.Tensor | None = None
    metrics: dict[str, object] = field(default_factory=dict)
    kv_tokens: int = 0
    kv_bytes: int = 0
    error: str | None = None


def run_realization_rank(
    rank: int,
    devices: tuple[int, ...],
    checkpoint: RealizationCheckpoint,
    arguments: RealizationArguments,
    rendezvous: str,
    connection: Connection,
    kv_window_tokens: int,
    reference_window_chunks: int,
    options: NativeDCPOptions,
) -> None:
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(devices[rank]),
        WORLD_SIZE=str(len(devices)),
        LOCAL_WORLD_SIZE=str(len(devices)),
    )
    device = torch.device("cuda", devices[rank])
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    realization: RealizationRank | None = None
    try:
        if len(devices) > 1:
            distributed.init_process_group(
                "cpu:gloo,cuda:nccl",
                init_method=rendezvous,
                rank=rank,
                world_size=len(devices),
                timeout=timedelta(minutes=10),
            )
        else:
            pass
        realization = RealizationRank(
            checkpoint,
            arguments,
            device=device,
            tp_size=len(devices),
            rendezvous=rendezvous,
            kv_window_tokens=kv_window_tokens,
            reference_window_chunks=reference_window_chunks,
            options=options,
        )
        gc.collect()
        freeze_gc(f"Realization rank {rank}")
        connection.send(RankReply())
        while True:
            command: RankOpen | RankAppend | RankCommit | RankClose | None = (
                connection.recv()
            )
            if command is None:
                break
            elif isinstance(command, RankOpen):
                realization.open(command.session_id, command.seed, command.sample_id)
                reply = RankReply()
            elif isinstance(command, RankAppend):
                started = time.monotonic()
                video_latent, audio_latent, metrics = realization.append(
                    command.session_id, command.block, command.conditioning
                )
                metrics["worker_seconds"] = time.monotonic() - started
                # Note (Junnan Li): Every rank holds the gathered latents; only rank 0 returns them.
                if rank == 0:
                    reply = RankReply(
                        video_latent=video_latent,
                        audio_latent=audio_latent,
                        metrics=metrics,
                    )
                else:
                    reply = RankReply(
                        metrics={name: metrics[name] for name in RANK_STAGE_TIMINGS}
                    )
            elif isinstance(command, RankCommit):
                reply = RankReply(
                    metrics={
                        "cache_commit_seconds": realization.commit(command.session_id)
                    }
                )
            else:
                realization.close(command.session_id)
                reply = RankReply()
            reply.kv_tokens, reply.kv_bytes = realization.usage(command.session_id)
            connection.send(reply)
    except BaseException:
        connection.send(RankReply(error=traceback.format_exc()))
        raise
    finally:
        # Note (Junnan Li): Captured graphs hold NCCL buffers, so sessions release them before the process group is destroyed.
        if realization is not None:
            for session_id in tuple(realization.sessions):
                realization.close(session_id)
        else:
            pass
        connection.close()
        if distributed.is_initialized():
            distributed.destroy_process_group()
        else:
            pass


class RealizationRanks:
    """Sends each session operation to every rank and returns rank 0's latents."""

    def __init__(
        self,
        checkpoint: RealizationCheckpoint,
        arguments: RealizationArguments,
        *,
        devices: tuple[int, ...],
        kv_window_tokens: int,
        reference_window_chunks: int,
        options: NativeDCPOptions,
    ) -> None:
        self.connections: list[Connection] = []
        self.workers: list[multiprocessing.Process] = []
        self.usages: dict[str, tuple[int, int]] = {}
        self.rendezvous = TemporaryDirectory(prefix="duo-realization-ranks-")
        context = multiprocessing.get_context("spawn")
        atexit.register(self.shutdown)
        try:
            for rank in range(len(devices)):
                parent, child = context.Pipe()
                worker = context.Process(
                    target=run_realization_rank,
                    args=(
                        rank,
                        devices,
                        checkpoint,
                        arguments,
                        (Path(self.rendezvous.name) / "group").as_uri(),
                        child,
                        kv_window_tokens,
                        reference_window_chunks,
                        options,
                    ),
                    daemon=True,
                )
                worker.start()
                child.close()
                self.connections.append(parent)
                self.workers.append(worker)
            self.receive()
        except BaseException:
            self.shutdown(abort=True)
            raise

    def receive(self) -> list[RankReply]:
        replies = []
        for connection in self.connections:
            ready = wait(
                [connection, *(worker.sentinel for worker in self.workers)],
                timeout=RANK_REPLY_TIMEOUT_S,
            )
            if connection not in ready:
                raise RuntimeError("Realization rank exited or timed out")
            else:
                pass
            reply: RankReply = connection.recv()
            if reply.error is not None:
                raise RuntimeError(reply.error)
            else:
                replies.append(reply)
        return replies

    def exchange(
        self, command: RankOpen | RankAppend | RankCommit | RankClose
    ) -> list[RankReply]:
        if not self.workers:
            raise RuntimeError("Realization rank group is stopped; restart the server")
        else:
            pass
        try:
            for connection in self.connections:
                connection.send(command)
            return self.receive()
        except BaseException:
            self.shutdown(abort=True)
            raise

    def commit(self, session_id: str, block: int) -> None:
        """Write the clean KV of the block append returned; the next append of the session reads it."""
        started = time.monotonic()
        replies = self.exchange(RankCommit(session_id=session_id))
        self.usages[session_id] = (
            replies[0].kv_tokens,
            sum(reply.kv_bytes for reply in replies),
        )
        logger.info(
            "Duo block %d clean KV committed in %.3f s (forward %.3f s)",
            block,
            time.monotonic() - started,
            max(reply.metrics["cache_commit_seconds"] for reply in replies),
        )

    def open(self, session_id: str, seed: int, sample_id: str) -> None:
        self.exchange(RankOpen(session_id=session_id, seed=seed, sample_id=sample_id))
        self.usages[session_id] = (0, 0)

    def append(
        self, session_id: str, block: int, conditioning: RealizationBlock
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        started = time.monotonic()
        replies = self.exchange(
            RankAppend(session_id=session_id, block=block, conditioning=conditioning)
        )
        metrics = replies[0].metrics
        metrics["dispatch_seconds"] = time.monotonic() - started
        metrics["rank_worker_seconds"] = [
            reply.metrics["worker_seconds"] for reply in replies
        ]
        for name in RANK_STAGE_TIMINGS:
            metrics[name] = max(reply.metrics[name] for reply in replies)
        return replies[0].video_latent, replies[0].audio_latent, metrics

    def close(self, session_id: str) -> None:
        if self.workers:
            self.exchange(RankClose(session_id=session_id))
        else:
            pass
        self.usages.pop(session_id, None)

    def usage(self, session_id: str) -> tuple[int, int]:
        return self.usages.get(session_id, (0, 0))

    def shutdown(self, *, abort: bool = False) -> None:
        if not abort:
            for connection in self.connections:
                try:
                    connection.send(None)
                except (BrokenPipeError, EOFError):
                    pass
            for worker in self.workers:
                worker.join(timeout=5)
        else:
            pass
        for worker in self.workers:
            if worker.is_alive():
                worker.terminate()
            else:
                pass
        for worker in self.workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.kill()
                worker.join()
            else:
                pass
        self.workers.clear()
        for connection in self.connections:
            connection.close()
        self.connections.clear()
        self.rendezvous.cleanup()
