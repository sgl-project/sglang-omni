# SPDX-License-Identifier: Apache-2.0
"""Generation stage loop: admit waiting chunks between Euler steps, step every running chunk, emit a request once all its chunks finished; a split text first tries its whole form."""

from __future__ import annotations

import dataclasses
import logging
import queue
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from sglang_omni.models.irodori_tts.codec import speech_end_frames
from sglang_omni.models.irodori_tts.generator import (
    GeneratedLatents,
    GeneratedSpeech,
    LatentGenerator,
    PreparedFlow,
    copy_to_host,
)
from sglang_omni.models.irodori_tts.request import IrodoriRequest, IrodoriUtterance
from sglang_omni.models.irodori_tts.sampler import FlowBatcher
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import device_guard

logger = logging.getLogger(__name__)
# note (XXXXRT666): joins a request id and a chunk index into the batcher's flow id
CHUNK_ID_SEPARATOR = "#"


@dataclass(kw_only=True)
class ChunkJob:
    """One chunk of a speech request, waiting or running."""

    request_id: str
    index: int
    request: IrodoriRequest
    prepared: PreparedFlow | None = None

    @property
    def flow_id(self) -> str:
        return f"{self.request_id}{CHUNK_ID_SEPARATOR}{self.index}"


@dataclass(kw_only=True)
class UtteranceState:
    """A request's generations in text order: its whole text, or its chunks once the whole text is over one pass."""

    payload: StagePayload
    utterance: IrodoriUtterance
    chunks: list[IrodoriRequest]
    anchored: bool
    clips: list[GeneratedLatents | None]


class IrodoriGenerationScheduler(SimpleScheduler[StagePayload, StagePayload]):
    """Continuous batching at Euler-step granularity over the chunks of all requests; admission encodes all waiting chunks that fit in one pass.

    A split text is admitted first as its whole text; when the Duration Predictor places that within one pass it runs alone, and otherwise the chunks run instead.
    The chunks of a request run side by side. When the request names no reference audio, its first chunk runs alone and the others then take the first chunk's latents as their voice reference, so a long text keeps one voice.
    """

    def __init__(
        self,
        generator: LatentGenerator,
        batcher: FlowBatcher,
        device: torch.device,
        max_admit_requests: int,
    ) -> None:
        super().__init__(self.reject_direct_call)
        self.generator = generator
        self.batcher = batcher
        self.device = device
        self.max_admit_requests = max_admit_requests
        self.waiting: deque[ChunkJob] = deque()
        # note (XXXXRT666): generation and decoding run on their own streams so decoder kernels fill the gaps between sampler launches
        self.stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self.running_jobs: dict[str, ChunkJob] = {}
        self.utterances: dict[str, UtteranceState] = {}
        self.stopped: bool = False

    @staticmethod
    def reject_direct_call(payload: StagePayload) -> StagePayload:
        raise RuntimeError(
            "the Irodori-TTS generation stage runs only through its scheduler loop"
        )

    def receive(self, block: bool) -> None:
        """Move inbox messages to the waiting queue; block only while nothing is running."""
        while not self.stopped:
            try:
                message = self.inbox.get(block=block)
            except queue.Empty:
                return
            if self.stopped:
                return
            else:
                pass
            block = False
            self.accept(message)

    def accept(self, message: IncomingMessage) -> None:
        if message.type == "new_request":
            payload = message.data
            utterance = payload.data
            assert isinstance(utterance, IrodoriUtterance)
            whole = utterance.whole
            state = UtteranceState(
                payload=payload,
                utterance=utterance,
                chunks=utterance.chunks if whole is None else [whole],
                anchored=utterance.anchored if whole is None else False,
                clips=[],
            )
            self.utterances[payload.request_id] = state
            self.waiting.extend(self.first_jobs(payload.request_id, state))
        else:
            pass

    def first_jobs(self, request_id: str, state: UtteranceState) -> list[ChunkJob]:
        """Reset the state's clips and return the jobs that start it: its first chunk when anchored, else all its chunks."""
        state.clips = [None] * len(state.chunks)
        return [
            ChunkJob(request_id=request_id, index=index, request=chunk)
            for index, chunk in enumerate(
                state.chunks[:1] if state.anchored else state.chunks
            )
        ]

    def run_chunks(self, request_id: str) -> None:
        """Switch a request whose whole text is over one pass to its chunks, queued ahead of other requests."""
        state = self.utterances[request_id]
        state.chunks = state.utterance.chunks
        state.anchored = state.utterance.anchored
        self.waiting.extendleft(reversed(self.first_jobs(request_id, state)))

    def forget(self, request_ids: set[str]) -> None:
        """Drop the requests' running and waiting chunks and their state."""
        flows = {
            flow_id
            for flow_id, job in self.running_jobs.items()
            if job.request_id in request_ids
        }
        if flows:
            self.batcher.remove(flows)
            for flow_id in flows:
                self.running_jobs.pop(flow_id, None)
        else:
            pass
        self.waiting = deque(
            job for job in self.waiting if job.request_id not in request_ids
        )
        for request_id in request_ids:
            self.utterances.pop(request_id, None)

    def drop_aborted(self) -> None:
        aborted = {
            request_id
            for request_id in self.utterances
            if self.consume_if_aborted(request_id)
        }
        if aborted:
            self.forget(aborted)
        else:
            pass

    def admit(self) -> None:
        count = min(
            len(self.waiting), len(self.batcher.free_slots), self.max_admit_requests
        )
        if count == 0:
            return
        else:
            jobs = [self.waiting.popleft() for _ in range(count)]
        # note (XXXXRT666): allow one MeanFlow update of the current batch while the incoming durations transfer to the host
        overlap = (
            self.stream is not None
            and torch.version.cuda is not None
            and self.batcher.is_meanflow
            and bool(self.running_jobs)
        )
        try:
            prepared = self.generator.prepare(
                [job.request for job in jobs],
                [job.flow_id for job in jobs],
                while_waiting=self.advance_running if overlap else None,
            )
        except (RuntimeError, ValueError) as error:
            logger.exception("Irodori-TTS admission failed")
            failed = {
                job.request_id for job in jobs if job.request_id in self.utterances
            }
            for request_id in failed:
                self.emit_error(request_id, error, self.outbox)
            self.forget(failed)
            return
        # note (XXXXRT666): a failed update can retire an utterance with another chunk in this admission
        pending = [
            (job, item)
            for job, item in zip(jobs, prepared, strict=True)
            if job.request_id in self.utterances
        ]
        self.batcher.admit([item.flow for _, item in pending if item is not None])
        for job, item in pending:
            if item is None:
                self.run_chunks(job.request_id)
            else:
                job.prepared = item
                self.running_jobs[job.flow_id] = job

    def step(self) -> None:
        for finished in self.batcher.step():
            job = self.running_jobs[finished.request.request_id]
            state = self.utterances[job.request_id]
            assert job.prepared is not None
            state.clips[job.index] = GeneratedLatents(
                latents=finished.latents,
                target_samples=job.prepared.target_samples,
                trim_tail=job.prepared.trim_tail,
                context=job.prepared.decode_context,
                ready=self.record_ready(),
            )
            if state.anchored and job.index == 0:
                self.release_anchored_chunks(job.request_id, state, finished.latents)
            else:
                pass
            # note (XXXXRT666): keep the job visible to fail_running until the voice handoff succeeds.
            self.running_jobs.pop(finished.request.request_id)
            if all(clip is not None for clip in state.clips):
                del self.utterances[job.request_id]
                state.payload.data = GeneratedSpeech(
                    clips=[clip for clip in state.clips if clip is not None]
                )
                self.emit_result(job.request_id, state.payload, self.outbox)
            else:
                pass

    def release_anchored_chunks(
        self, request_id: str, state: UtteranceState, latents: torch.Tensor
    ) -> None:
        """Queue the chunks after the first, ahead of other requests, with the first chunk's speech as their voice."""
        frame_count = torch.tensor([latents.shape[0]], device=latents.device)
        speech_frames = copy_to_host(
            speech_end_frames(latents[None], frame_count)
        ).item()
        voice = latents[: max(1, speech_frames)]
        jobs = [
            ChunkJob(
                request_id=request_id,
                index=index,
                request=dataclasses.replace(
                    chunk,
                    voice_ids=None,
                    reference_waveforms=[],
                    reference_fingerprints=[],
                    reference_latents=voice,
                ),
            )
            for index, chunk in enumerate(state.chunks)
            if index > 0
        ]
        self.waiting.extendleft(reversed(jobs))

    def record_ready(self) -> torch.cuda.Event | None:
        if self.stream is None:
            return None
        else:
            event = torch.cuda.Event()
            event.record(self.stream)
            return event

    def fail_running(self, error: Exception) -> None:
        failed = {job.request_id for job in self.running_jobs.values()}
        for request_id in failed:
            self.emit_error(request_id, error, self.outbox)
        self.forget(failed)

    def advance_running(self) -> None:
        try:
            self.step()
        except (RuntimeError, ValueError) as error:
            logger.exception("Irodori-TTS generation step failed")
            self.fail_running(error)

    def start(self) -> None:
        with self.shutdown_lock:
            if self.stopped:
                return
            else:
                self.running = True
        try:
            stream_context = (
                torch.cuda.stream(self.stream)
                if self.stream is not None
                else nullcontext()
            )
            with device_guard(self.device), stream_context:
                while self.running:
                    self.receive(block=not self.running_jobs and not self.waiting)
                    if not self.running:
                        break
                    else:
                        pass
                    self.drop_aborted()
                    if not self.running:
                        break
                    else:
                        pass
                    self.admit()
                    if not self.running:
                        break
                    else:
                        pass
                    if self.running_jobs:
                        self.advance_running()
                    else:
                        pass
        finally:
            with self.shutdown_lock:
                self.running = False

    def stop(self) -> None:
        with self.shutdown_lock:
            self.stopped = True
            self.running = False
            callback = self.shutdown_callback
            self.shutdown_callback = None
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))
        if callback is not None:
            callback()
        else:
            pass

    def has_pending_cache_writes(self) -> bool:
        return bool(self.running_jobs)
