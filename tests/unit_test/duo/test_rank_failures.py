# SPDX-License-Identifier: Apache-2.0
"""A Duo rank group fails one session at a time: a rank keeps serving after a session's command raises, and only a rank that exits stops the stage."""

import multiprocessing
import threading
from collections.abc import Iterator
from tempfile import TemporaryDirectory

import pytest
import torch

from sglang_omni.models.duo import (
    intent_planner,
    media_parallel,
    rank_group,
    realization_ranks,
)
from sglang_omni.models.duo.intent_planner import IntentPlanRequest
from sglang_omni.models.duo.media_parallel import VideoDecodeRequest, VideoStreamClose
from sglang_omni.models.duo.realization_ranks import (
    RANK_STAGE_TIMINGS,
    RealizationRanks,
)

FAILING_SESSION = "failing"
SERVED_SESSION = "served"


class FakeRealizationRank:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.sessions: dict[str, int] = {}

    def open(self, session_id: str, seed: int, sample_id: str) -> None:
        self.sessions[session_id] = seed

    def append(
        self, session_id: str, block: int, conditioning: object
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        if session_id == FAILING_SESSION:
            raise FloatingPointError("Nonfinite Realization prediction or latent")
        else:
            return (
                torch.full((1,), float(block)),
                torch.zeros(1),
                dict.fromkeys(RANK_STAGE_TIMINGS, 0.0),
            )

    def commit(self, session_id: str) -> None:
        pass

    def close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def usage(self, session_id: str) -> tuple[int, int]:
        return (1, 2) if session_id in self.sessions else (0, 0)


class FakeIntentWorker:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.closed: list[str] = []

    def plan(self, session_id: str, *args: object, **kwargs: object) -> str:
        if session_id == FAILING_SESSION:
            raise RuntimeError("Intent reply did not finish within max_new_tokens")
        else:
            return f"plan of {session_id}"

    def close(self, session_id: str) -> None:
        self.closed.append(session_id)


class FakeCodecs:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.closed: list[str] = []

    def decode_video_frames(
        self, session_id: str, latents: torch.Tensor
    ) -> torch.Tensor:
        if session_id == FAILING_SESSION:
            raise ValueError("decode failed")
        else:
            return torch.zeros(2, 4, 4, 3, dtype=torch.uint8)

    def close_stream(self, session_id: str) -> None:
        self.closed.append(session_id)


class IdleProcess:
    """A rank process stand-in whose sentinel becomes ready when it exits."""

    def __init__(self) -> None:
        self.sentinel, self.exit_signal = multiprocessing.Pipe(duplex=False)

    def exit(self) -> None:
        self.exit_signal.close()

    def is_alive(self) -> bool:
        return not self.exit_signal.closed

    def terminate(self) -> None:
        self.exit()

    def kill(self) -> None:
        self.exit()

    def join(self, timeout: float | None = None) -> None:
        pass


class StageExited(Exception):
    pass


@pytest.fixture(autouse=True)
def cpu_rank(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK",
    ):
        monkeypatch.setenv(name, "0")
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    for module in (realization_ranks, intent_planner, media_parallel):
        monkeypatch.setattr(module, "freeze_gc", lambda name: None)
    yield


def test_intent_rank_drops_a_failed_plan_and_serves_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workers: list[FakeIntentWorker] = []

    def build(*args: object, **kwargs: object) -> FakeIntentWorker:
        workers.append(FakeIntentWorker())
        return workers[-1]

    monkeypatch.setattr(intent_planner, "IntentH50Worker", build)
    parent, child = multiprocessing.Pipe()
    rank = threading.Thread(
        target=intent_planner.run_intent_rank,
        args=(child, 0, (0,), "model", "adapter", 0, 0.5, 0, [], 1, 1),
    )
    rank.start()
    assert parent.recv().error is None

    def request(session_id: str) -> IntentPlanRequest:
        empty = torch.zeros(0)
        return IntentPlanRequest(session_id, [], empty, empty, empty, None, 0)

    parent.send(request(FAILING_SESSION))
    assert "max_new_tokens" in parent.recv().error
    assert workers[0].closed == [FAILING_SESSION]
    parent.send(request(SERVED_SESSION))
    reply = parent.recv()
    assert reply.error is None and reply.plan == f"plan of {SERVED_SESSION}"
    parent.send(None)
    rank.join(timeout=10)
    assert not rank.is_alive()


def test_codec_tile_rank_drops_a_failed_stream_and_serves_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codecs: list[FakeCodecs] = []

    def build(*args: object, **kwargs: object) -> FakeCodecs:
        codecs.append(FakeCodecs())
        return codecs[-1]

    monkeypatch.setattr(media_parallel, "DuoCodecs", build)
    for name in (
        "ServerArgs",
        "set_global_server_args",
        "global_force_attn_backend",
        "init_distributed_environment",
        "initialize_model_parallel",
    ):
        monkeypatch.setattr(media_parallel, name, lambda *args, **kwargs: None)
    parent, child = multiprocessing.Pipe()
    rank = threading.Thread(
        target=media_parallel.run_video_decode_rank,
        args=(child, 0, (0,), "codec", "unused"),
    )
    rank.start()
    assert parent.recv().error is None

    latents = torch.zeros(1)
    parent.send(VideoDecodeRequest(latents=latents, session_id=FAILING_SESSION))
    assert "decode failed" in parent.recv().error
    assert codecs[0].closed == [FAILING_SESSION]
    parent.send(VideoDecodeRequest(latents=latents, session_id=SERVED_SESSION))
    reply = parent.recv()
    assert reply.error is None and len(reply.frames) == 2
    parent.send(VideoStreamClose(session_id=SERVED_SESSION))
    assert parent.recv().error is None
    parent.send(None)
    rank.join(timeout=10)
    assert not rank.is_alive()


def parent_of_one_rank(connection, process: IdleProcess) -> RealizationRanks:
    ranks = RealizationRanks.__new__(RealizationRanks)
    ranks.connections = [connection]
    ranks.processes = [process]
    ranks.usages = {}
    ranks.rendezvous = TemporaryDirectory(prefix="duo-rank-test-")
    return ranks


def test_realization_rank_drops_a_failed_session_and_the_parent_serves_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ranks: list[FakeRealizationRank] = []

    def build(*args: object, **kwargs: object) -> FakeRealizationRank:
        ranks.append(FakeRealizationRank())
        return ranks[-1]

    monkeypatch.setattr(realization_ranks, "RealizationRank", build)
    parent, child = multiprocessing.Pipe()
    rank = threading.Thread(
        target=realization_ranks.run_realization_rank,
        args=(child, 0, (0,), None, "unused", 1, 1),
    )
    rank.start()
    assert parent.recv().error is None
    process = IdleProcess()
    group = parent_of_one_rank(parent, process)

    group.open(FAILING_SESSION, 1, "a")
    with pytest.raises(RuntimeError, match="FloatingPointError"):
        group.append(FAILING_SESSION, 0, None)
    assert FAILING_SESSION not in ranks[0].sessions
    assert group.processes == [process] and group.connections == [parent]
    group.open(SERVED_SESSION, 2, "b")
    video_latent, _, _ = group.append(SERVED_SESSION, 0, None)
    assert torch.equal(video_latent, torch.zeros(1))
    group.commit(SERVED_SESSION)
    assert group.usage(SERVED_SESSION) == (1, 2)
    group.shutdown()
    rank.join(timeout=10)
    assert not rank.is_alive()


def test_a_rank_that_exits_stops_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    def exit_stage() -> None:
        raise StageExited

    monkeypatch.setattr(rank_group, "terminate_gpu_worker", exit_stage)
    parent, _ = multiprocessing.Pipe()
    process = IdleProcess()
    ranks = parent_of_one_rank(parent, process)
    process.exit()
    with pytest.raises(StageExited):
        ranks.open(SERVED_SESSION, 1, "a")
    assert ranks.processes == [] and ranks.connections == []
