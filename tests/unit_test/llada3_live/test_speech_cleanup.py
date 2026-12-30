# SPDX-License-Identifier: Apache-2.0
"""The Talker service's stream cleanup: cancellation, failed synthesis and a failed warm-up."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang_omni.models.llada3_live.duplex_live.mtp_runtime import SpeechCancelled
from sglang_omni.models.llada3_live.duplex_live.mtp_speech import MTPSpeech, Speech


class FakeInput:
    def __init__(self, cancelled: threading.Event) -> None:
        self.cancelled = cancelled
        self.is_reporting = threading.Event()
        self.has_failed = False

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise SpeechCancelled()
        elif self.has_failed:
            self.is_reporting.set()


def new_job() -> Speech:
    job = Speech()
    job.cancelled = threading.Event()
    job.input = FakeInput(job.cancelled)
    return job


@pytest.mark.asyncio
async def test_cancel_keeps_the_stream_until_its_thread_returns() -> None:
    service = object.__new__(MTPSpeech)
    job = new_job()
    job.future = asyncio.get_running_loop().create_future()
    job.events.put_nowait({"type": "audio"})
    service.jobs = {job.id: job}
    first = asyncio.create_task(service.cancel(job.id))
    second = asyncio.create_task(service.cancel(job.id))
    await asyncio.sleep(0)
    assert job.cancelled.is_set()
    assert job.events.get_nowait()["type"] == "audio"
    job.future.set_result(None)
    await asyncio.gather(first, second)
    assert job.events.get_nowait()["type"] == "cancelled"


@pytest.mark.asyncio
async def test_stop_during_a_failed_synthesis_still_releases_the_stream() -> None:
    """A stop that arrived while a failed stream waited to report its error left the stream's thread with an exception, so the stop itself failed and the stream was never released."""
    loop = asyncio.get_running_loop()
    job = new_job()
    job.events = asyncio.Queue(maxsize=1)
    job.events.put_nowait({"type": "audio"})

    def synthesize_units(*args: object, **settings: object) -> None:
        job.input.has_failed = True
        raise RuntimeError("synthesis failed")

    service = object.__new__(MTPSpeech)
    service.runtime = SimpleNamespace(synthesize_units=synthesize_units)
    service.speaker = "speaker"
    service.jobs = {job.id: job}
    with ThreadPoolExecutor(2) as executor:
        job.future = loop.run_in_executor(
            executor, service.run, job, "chinese", "", loop
        )
        await loop.run_in_executor(executor, job.input.is_reporting.wait)
        await service.cancel(job.id)
    await asyncio.sleep(0)
    assert job.id not in service.jobs
    assert job.events.get_nowait() == {"type": "cancelled"}


@pytest.mark.asyncio
async def test_failed_warm_up_stops_the_batching_threads() -> None:
    batch_adapter = Mock()
    service = object.__new__(MTPSpeech)
    service.executor = ThreadPoolExecutor(1)
    service.jobs = {}
    service.batch_adapters = {"talker": batch_adapter}
    service.initialize = Mock(side_effect=RuntimeError("warm-up failed"))
    with (
        patch("sglang_omni.models.llada3_live.duplex_live.mtp_speech.gc") as gc,
        pytest.raises(RuntimeError, match="warm-up failed"),
    ):
        await service.start()
    batch_adapter.stop.assert_called_once_with()
    gc.freeze.assert_not_called()


@pytest.mark.asyncio
async def test_heap_is_frozen_once_the_warm_up_succeeded() -> None:
    service = object.__new__(MTPSpeech)
    service.initialize = Mock()
    with (
        ThreadPoolExecutor(1) as executor,
        patch("sglang_omni.models.llada3_live.duplex_live.mtp_speech.gc") as gc,
    ):
        service.executor = executor
        await service.start()
    gc.collect.assert_called_once_with()
    gc.freeze.assert_called_once_with()
