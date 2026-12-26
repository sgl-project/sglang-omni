# SPDX-License-Identifier: Apache-2.0

import os
import signal
import threading

import numpy as np
import pytest

from sglang_omni.models.liveavatar import engine as live_avatar_engine
from sglang_omni.models.liveavatar.engine import (
    BlockJob,
    EngineSettings,
    LiveAvatarEngine,
    SessionJob,
)
from sglang_omni.models.liveavatar.node import STEPS
from sglang_omni.utils.process import exit_without_teardown

SPEECH = np.zeros(16, dtype=np.float32)
DISTANCES = [0] * STEPS
# Note (Junnan Li): A block whose result never comes fails the test instead of hanging it.
RESULT_WAIT_S = 60
STAGE_SESSION = SessionJob(image=None, prompt=None, seed=420)


def engine_settings(gpus: int) -> EngineSettings:
    return EngineSettings(
        picture=np.zeros((64, 64, 3), dtype=np.uint8),
        prompt="A woman speaks to the camera.",
        seed=420,
        context_samples=0,
        lookahead_samples=0,
        jpeg_quality=80,
        devices=tuple(range(gpus)),
        fp8=False,
    )


def counting_rank(rank, world, port, settings, jobs, sessions, results):
    results.put(("ready", rank, None))
    count, seed = 0, None
    while (job := jobs.get()) is not None:
        if isinstance(job, BlockJob):
            count += 1
            frame = f"job {count}: block {job.block} seed {seed}".encode()
            results.put((job.job_id, [frame], None))
        else:
            seed = sessions.get().seed
    exit_without_teardown(0)


@pytest.fixture
def counting_engine(monkeypatch):
    monkeypatch.setattr(live_avatar_engine, "run_rank", counting_rank)
    engine = LiveAvatarEngine(engine_settings(1))
    yield engine
    engine.close()


def test_a_closed_sessions_block_submitted_after_the_next_session_opens_never_reaches_the_gpus(
    counting_engine,
):
    closed = counting_engine.open_session(STAGE_SESSION)
    first = counting_engine.submit(closed, 0, DISTANCES, SPEECH)
    assert first.result(RESULT_WAIT_S) == [b"job 1: block 0 seed 420"]
    opened = counting_engine.open_session(SessionJob(image=None, prompt=None, seed=7))
    stale = counting_engine.submit(closed, 1, DISTANCES, SPEECH)
    assert stale.result(RESULT_WAIT_S) == []
    current = counting_engine.submit(opened, 0, DISTANCES, SPEECH)
    assert current.result(RESULT_WAIT_S) == [b"job 2: block 0 seed 7"]


def stop_of(monkeypatch) -> threading.Event:
    """Set where the stage process would end."""
    stopped = threading.Event()

    def stop() -> None:
        stopped.set()
        raise SystemExit

    monkeypatch.setattr(live_avatar_engine, "terminate_gpu_worker", stop)
    return stopped


def test_closing_the_engine_renders_the_blocks_before_it_and_does_not_stop_the_stage(
    monkeypatch,
):
    stopped = stop_of(monkeypatch)
    monkeypatch.setattr(live_avatar_engine, "run_rank", counting_rank)
    engine = LiveAvatarEngine(engine_settings(1))
    block = engine.submit(engine.open_session(STAGE_SESSION), 0, DISTANCES, SPEECH)
    engine.close()
    assert block.result(RESULT_WAIT_S) == [b"job 1: block 0 seed 420"]
    assert [process.exitcode for process in engine.processes] == [0]
    assert not stopped.is_set()


def rank_killed_by_its_first_job(rank, world, port, settings, jobs, sessions, results):
    results.put(("ready", rank, None))
    if rank == 0:
        jobs.get()
        os.kill(os.getpid(), signal.SIGKILL)
    else:
        threading.Event().wait()


def rank_one_killed_at_start(rank, world, port, settings, jobs, sessions, results):
    if rank == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    else:
        results.put(("ready", rank, None))
        threading.Event().wait()


def test_a_rank_killed_while_it_serves_stops_the_stage(monkeypatch, caplog):
    stopped = stop_of(monkeypatch)
    monkeypatch.setattr(live_avatar_engine, "run_rank", rank_killed_by_its_first_job)
    engine = LiveAvatarEngine(engine_settings(2))
    try:
        engine.open_session(STAGE_SESSION)
        assert stopped.wait(RESULT_WAIT_S)
        assert "rank 0 failed; the stage stops" in caplog.text
        assert "its process exited with code -9" in caplog.text
    finally:
        engine.terminate_ranks()


def test_a_rank_killed_while_starting_fails_the_start(monkeypatch):
    monkeypatch.setattr(live_avatar_engine, "run_rank", rank_one_killed_at_start)
    with pytest.raises(
        RuntimeError,
        match="rank 1 failed to start:\nits process exited with code -9",
    ):
        LiveAvatarEngine(engine_settings(2))
