# SPDX-License-Identifier: Apache-2.0
"""Window committed codec tokens around the speech decoder's lookahead."""

from __future__ import annotations

import asyncio
import collections
import logging
import queue
from collections.abc import Coroutine, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Protocol

import torch

from sglang_omni.models.minicpm_o.components.code2wav import (
    SAMPLES_PER_CODEC_TOKEN,
    MiniCPMOCode2Wav,
)
from sglang_omni.models.minicpm_o.components.token2wav.hift import HIFT_NOISE_SEED
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    FLOW_CACHE_TAIL_FRAMES,
    SILENCE_TOKEN_ID,
    SpeakerPrompt,
    StreamCaches,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
    FORWARD_CACHE_COPIES,
    SILENCE_PREFIX_LENGTH,
)
from sglang_omni.models.minicpm_o.payload_types import (
    MiniCPMOPipelineState,
    SpeechCommit,
)
from sglang_omni.models.minicpm_o.routing import TALKER_STAGE, code2wav_reference_audio
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import RequestArrivalHook
from sglang_omni.scheduling.speaker_cache import estimate_cache_bytes
from sglang_omni.scheduling.streaming_vocoder import StreamingVocoderBase
from sglang_omni.scheduling.types import SpecTokensDetailsDict

logger = logging.getLogger(__name__)

# note (goldenfox2025): bound per-step eager flow cache working set (always admitting at least the lead stream so no request is rejected).
STREAM_FORWARD_CACHE_BUDGET_BYTES = 3 * 1024**3
MAX_INTAKE_MESSAGES_PER_TURN = 256


class SinglePayloadCompute(Protocol):
    def __call__(
        self, payload: StagePayload
    ) -> StagePayload | Coroutine[None, None, StagePayload]: ...


class BatchPayloadCompute(Protocol):
    def __call__(
        self, payloads: list[StagePayload]
    ) -> Sequence[StagePayload] | Coroutine[None, None, Sequence[StagePayload]]: ...


class RequestCostEstimator(Protocol):
    def __call__(self, payload: StagePayload) -> int: ...


class MessageBatchCollector(Protocol):
    def __call__(self) -> list[IncomingMessage]: ...


class RequestAbortCallback(Protocol):
    def __call__(self, request_id: str) -> None: ...


@dataclass(kw_only=True)
class SpeechStream:
    pending_codec_tokens: list[int] = field(
        default_factory=lambda: [SILENCE_TOKEN_ID] * SILENCE_PREFIX_LENGTH
    )
    remaining_prefix_samples_to_trim: int = (
        SILENCE_PREFIX_LENGTH * SAMPLES_PER_CODEC_TOKEN
    )
    received_codec_token_count: int = 0
    talker_commit: SpeechCommit | None = None
    stream_ended: bool = False
    speaker_prompt_future: Future[SpeakerPrompt] | None = None
    vocoder_caches: StreamCaches | None = None
    noise_generator: torch.Generator | None = None


class SpeechVocoderScheduler(StreamingVocoderBase[SpeechStream, None]):
    can_batch_stream_chunks: bool = True
    pump_on_chunk_batch: bool = False

    def __init__(
        self,
        model: MiniCPMOCode2Wav,
        request_compute: SinglePayloadCompute | None,
        *,
        batch_compute: BatchPayloadCompute | None = None,
        max_batch_size: int = 1,
        max_stream_batch_size: int | None = None,
        forward_cache_budget_bytes: int | None = STREAM_FORWARD_CACHE_BUDGET_BYTES,
        max_batch_wait_ms: float = 0,
        batch_wait_when_idle: bool = True,
        request_arrival_hook: RequestArrivalHook | None = None,
        request_cost: RequestCostEstimator | None = None,
        max_batch_cost: int | None = None,
        abort_callback: RequestAbortCallback | None = None,
    ) -> None:
        super().__init__(
            request_compute,
            sample_rate=model.sample_rate,
            stream_source_hint="MiniCPM-o",
            batch_compute_fn=batch_compute,
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
            request_cost_fn=request_cost,
            max_batch_cost=max_batch_cost,
            abort_callback=abort_callback,
        )
        self.batch_wait_when_idle = bool(batch_wait_when_idle)
        self.request_arrival_hook = request_arrival_hook
        self.active_generations: dict[str, int] = {}
        self.deferred_abort_request_ids: set[str] = set()
        self.queued_offline_messages: collections.deque[IncomingMessage] = (
            collections.deque()
        )
        self.batch_collection_pops_remaining: int | None = None
        self.turn_intake_budget_remaining: int | None = None
        if max_stream_batch_size is not None and max_stream_batch_size < 1:
            raise ValueError(
                f"max_stream_batch_size must be positive, got {max_stream_batch_size}"
            )
        elif forward_cache_budget_bytes is not None and forward_cache_budget_bytes < 0:
            raise ValueError(
                "forward_cache_budget_bytes must be non-negative, got "
                f"{forward_cache_budget_bytes}"
            )
        else:
            pass
        self.forward_cache_budget_bytes = forward_cache_budget_bytes
        self.model = model
        self.max_stream_batch_size = (
            self.max_batch_size
            if max_stream_batch_size is None
            else min(self.max_batch_size, max_stream_batch_size)
        )

    def enqueue(self, message: IncomingMessage) -> None:
        """Run the non-blocking arrival hook before queueing offline or streaming messages."""
        if message.type == "new_request" and self.request_arrival_hook is not None:
            with self.abort_lock:
                if self.is_retired_message(message):
                    return
                else:
                    pass
            self.request_arrival_hook(message.data)
            if self.is_aborted(message.request_id):
                self.model.release_reference(message.request_id)
                return
            else:
                pass
        else:
            pass
        self.inbox.put(message)

    def get_batch_message(self, *, timeout: float = 0.0) -> IncomingMessage:
        if (
            self.batch_collection_pops_remaining is not None
            and self.batch_collection_pops_remaining <= 0
        ):
            raise queue.Empty
        else:
            pass
        if self.pending_messages:
            msg = self.pending_messages.popleft()
        elif self.queued_offline_messages:
            msg = self.queued_offline_messages.popleft()
        else:
            msg = self.inbox.get(timeout=timeout)
        if self.batch_collection_pops_remaining is not None:
            self.batch_collection_pops_remaining -= 1
        else:
            pass
        return msg

    def validate_non_streaming_payload(self, payload: StagePayload) -> None:
        """Validate effective speaker reference per buffered row so one bad row cannot fail its batch peers."""
        try:
            code2wav_reference_audio(payload)
        except Exception:
            self.model.release_reference(payload.request_id)
            raise

    def is_retired_message(self, message: IncomingMessage) -> bool:
        """Check under abort_lock before either prefetching or consuming queued work."""
        request_id = message.request_id
        completed = self.completed_stream_request_ids.get(request_id)
        return (
            request_id in self.aborted_request_ids
            or message.generation < self.active_generations.get(request_id, 0)
            or (completed is not None and message.generation <= completed)
        )

    def admit_generation(self, message: IncomingMessage) -> bool:
        """The first event for a reused ID may be a codec chunk or even the end signal."""
        request_id = message.request_id
        with self.abort_lock:
            active = self.active_generations.get(request_id)
            if self.is_retired_message(message):
                return False
            elif active is not None:
                return message.generation == active
            elif message.generation:
                self.completed_stream_request_ids.pop(request_id, None)
                self.completed_non_streaming_request_ids.discard(request_id)
                self.active_generations[request_id] = message.generation
            else:
                pass
            return True

    def record_completed_stream_request_id(self, request_id: str) -> None:
        with self.abort_lock:
            super().record_completed_stream_request_id(request_id)
            self.completed_stream_request_ids[request_id] = self.active_generations.pop(
                request_id, None
            )

    def record_completed_non_streaming_request_id(self, request_id: str) -> None:
        # note (goldenfox2025): buffered and streaming requests share the same generation sequence.
        with self.state_lock:
            if request_id in self.active_generations:
                self.record_completed_stream_request_id(request_id)
            else:
                super().record_completed_non_streaming_request_id(request_id)

    def clear_stream_state(self, request_id: str) -> None:
        with self.abort_lock:
            self.active_generations.pop(request_id, None)
        super().clear_stream_state(request_id)

    def handle_new_request_batch_with_loop(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        super().handle_new_request_batch_with_loop(
            [message for message in batch if self.admit_generation(message)], loop
        )

    def handle_stream_chunk_batch(self, batch: list[IncomingMessage]) -> None:
        super().handle_stream_chunk_batch(
            [message for message in batch if self.admit_generation(message)]
        )

    def run_with_collection_budget(
        self, collect: MessageBatchCollector
    ) -> list[IncomingMessage]:
        saved_pops = self.batch_collection_pops_remaining
        # note (goldenfox2025): share the current turn intake budget across pre-drain, request/chunk collection, and post-batch intake.
        if self.turn_intake_budget_remaining is None:
            self.batch_collection_pops_remaining = MAX_INTAKE_MESSAGES_PER_TURN - 1
        else:
            self.batch_collection_pops_remaining = self.turn_intake_budget_remaining
        try:
            return collect()
        finally:
            if (
                self.turn_intake_budget_remaining is not None
                and self.batch_collection_pops_remaining is not None
            ):
                self.turn_intake_budget_remaining = self.batch_collection_pops_remaining
            else:
                pass
            self.batch_collection_pops_remaining = saved_pops

    def collect_new_request_batch(
        self, first_msg: IncomingMessage
    ) -> list[IncomingMessage]:
        saved_wait = self.max_batch_wait_s
        if not self.batch_wait_when_idle:
            self.max_batch_wait_s = 0.0
        else:
            pass
        try:
            return self.run_with_collection_budget(
                lambda: super(SpeechVocoderScheduler, self).collect_new_request_batch(
                    first_msg
                )
            )
        finally:
            self.max_batch_wait_s = saved_wait

    def collect_stream_chunk_batch(
        self, first_msg: IncomingMessage
    ) -> list[IncomingMessage]:
        return self.run_with_collection_budget(
            lambda: super(SpeechVocoderScheduler, self).collect_stream_chunk_batch(
                first_msg
            )
        )

    def abort(self, request_id: str) -> None:
        """Record abort immediately; defer state cleanup if the decode thread holds state_lock."""
        self.record_aborted_request_id(request_id)
        if self.state_lock.acquire(blocking=False):
            try:
                self.clear_request_state(request_id, keep_aborted=True)
            finally:
                self.state_lock.release()
            self.cleanup_aborted_request(request_id)
        else:
            with self.abort_lock:
                self.deferred_abort_request_ids.add(request_id)
            self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

    def drain_abort_cleanup(self) -> None:
        """Release state and references for requests aborted while state_lock was busy."""
        with self.abort_lock:
            if not self.deferred_abort_request_ids:
                return
            else:
                pending = list(self.deferred_abort_request_ids)
                self.deferred_abort_request_ids.clear()
        for request_id in pending:
            self.clear_request_state(request_id, keep_aborted=True)
            self.cleanup_aborted_request(request_id)

    def wake_on_prompt_ready(self, completed_future: Future[SpeakerPrompt]) -> None:
        """Wake the serving loop when Future.add_done_callback supplies the completed reference future."""
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

    def handle_message(
        self, msg: IncomingMessage, loop: asyncio.AbstractEventLoop
    ) -> None:
        if msg.type == "wakeup" or (
            msg.type == "stream_done" and not self.admit_generation(msg)
        ):
            return
        else:
            super().handle_message(msg, loop)
        if (
            self.turn_intake_budget_remaining == 0
            and msg.type != "new_request"
            and self.has_ready_work()
        ):
            self.run_ready_step()
        else:
            pass

    def handle_streaming_new_request(
        self, request_id: str, payload: StagePayload
    ) -> None:
        """Admit a streaming payload atomically without clearing an already-recorded abort marker."""
        try:
            with self.state_lock:
                if self.is_aborted(request_id):
                    return
                else:
                    pass
                self.completed_non_streaming_request_ids.discard(request_id)
                self.stream_payloads[request_id] = payload
                self.on_streaming_new_request(request_id, payload)
                if request_id in self.pending_done and not self.is_aborted(request_id):
                    self.pending_done.discard(request_id)
                    self.handle_stream_done(request_id)
                else:
                    pass
        finally:
            self.drain_abort_cleanup()

    def handle_stream_done(self, request_id: str) -> None:
        try:
            with self.state_lock:
                if request_id in self.completed_stream_request_ids or self.is_aborted(
                    request_id
                ):
                    return
                else:
                    pass
                super().handle_stream_done(request_id)
        finally:
            self.drain_abort_cleanup()

    def create_stream_state(self, request_id: str) -> SpeechStream:
        """Allocate fresh stream state for the request identified by StreamingVocoderBase."""
        return SpeechStream()

    def get_or_create_stream_state(self, request_id: str) -> SpeechStream | None:
        if request_id in self.completed_non_streaming_request_ids:
            return None
        else:
            return super().get_or_create_stream_state(request_id)

    def on_streaming_new_request(self, request_id: str, payload: StagePayload) -> None:
        self.completed_stream_request_ids.pop(request_id, None)
        state = self.get_or_create_stream_state(request_id)
        if state is None:
            return
        else:
            pass
        pipeline_state = MiniCPMOPipelineState.from_dict(payload.data)
        talker_commit = pipeline_state.engine_outputs.get(TALKER_STAGE)
        if talker_commit is None:
            if state.speaker_prompt_future is not None:
                raise ValueError("Duplicate speech reference payload")
            else:

                def still_active(active_request_id: str = request_id) -> bool:
                    return active_request_id not in self.aborted_request_ids

                speaker_prompt_future = self.model.prefetch_reference(
                    request_id,
                    code2wav_reference_audio(payload),
                    features=pipeline_state.reference_features,
                    should_publish=still_active,
                    publish_lock=self.abort_lock,
                )
                state.speaker_prompt_future = speaker_prompt_future
                if (
                    not speaker_prompt_future.done()
                    or speaker_prompt_future.cancelled()
                    or speaker_prompt_future.exception() is not None
                ):
                    speaker_prompt_future.add_done_callback(self.wake_on_prompt_ready)
                else:
                    pass
        elif state.talker_commit is not None:
            raise ValueError("Duplicate speech commit payload")
        else:
            assert "codec_count" in talker_commit
            state.talker_commit = talker_commit
        if state.stream_ended:
            self.handle_stream_done(request_id)
        else:
            pass

    def validate_chunk(
        self, request_id: str, state: SpeechStream, codes: torch.Tensor
    ) -> torch.Tensor:
        """Validate the codec vector independently of the request ID and state supplied by StreamingVocoderBase."""
        if codes.ndim != 1 or codes.dtype != torch.long:
            raise ValueError("Expected a vector of codec token ids")
        else:
            return codes

    def ingest(self, request_id: str, state: SpeechStream, codes: torch.Tensor) -> None:
        """Buffer codec tokens in the stream state already selected for request_id."""
        state.pending_codec_tokens.extend(codes.tolist())
        state.received_codec_token_count += codes.numel()

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage] | None:
        state = self.stream_states.get(request_id)
        if state is None:
            return []
        else:
            pass
        state.stream_ended = True
        if state.speaker_prompt_future is None or state.talker_commit is None:
            return None
        elif state.talker_commit["codec_count"] != state.received_codec_token_count:
            raise ValueError(
                f"Expected {state.talker_commit['codec_count']} codec tokens, "
                f"received {state.received_codec_token_count}"
            )
        elif not state.speaker_prompt_future.done():
            return None
        elif self.running or self.should_defer_stream_done(state):
            state.speaker_prompt_future.result()
            return None
        else:
            state.speaker_prompt_future.result()
            return self.finish_stream(request_id)

    def window_token_count(self) -> int:
        return CODEC_CHUNK_SIZE + self.model.token2wav.flow.pre_lookahead_len

    def should_defer_stream_done(self, state: SpeechStream) -> bool:
        return (self.running or len(self.stream_states) > 1) and len(
            state.pending_codec_tokens
        ) >= self.window_token_count()

    def is_ready_terminal_stream(self, request_id: str, state: SpeechStream) -> bool:
        speaker_prompt_future = state.speaker_prompt_future
        return (
            not self.is_aborted(request_id)
            and state.stream_ended
            and state.talker_commit is not None
            and speaker_prompt_future is not None
            and speaker_prompt_future.done()
            and not speaker_prompt_future.cancelled()
            and speaker_prompt_future.exception() is None
            and not self.should_defer_stream_done(state)
        )

    def is_ready_step_participant(self, request_id: str, state: SpeechStream) -> bool:
        speaker_prompt_future = state.speaker_prompt_future
        return (
            not self.is_aborted(request_id)
            and speaker_prompt_future is not None
            and speaker_prompt_future.done()
            and not speaker_prompt_future.cancelled()
            and speaker_prompt_future.exception() is None
            and len(state.pending_codec_tokens) >= self.window_token_count()
        )

    def has_ready_terminal_stream(self) -> bool:
        return any(
            self.is_ready_terminal_stream(request_id, state)
            for request_id, state in self.stream_state_items()
        )

    def stream_graph_tier(self, state: SpeechStream) -> tuple[int, int | None] | None:
        chunk_graphs = self.model.token2wav.flow.decoder.chunk_graphs
        if not isinstance(chunk_graphs, Sequence) or not chunk_graphs:
            return None
        else:
            pass
        assert state.speaker_prompt_future is not None
        prompt = state.speaker_prompt_future.result()
        history_capacity = prompt.prompt_mel.shape[1] + FLOW_CACHE_TAIL_FRAMES
        matching_graphs = [
            graph
            for graph in chunk_graphs
            if graph.history_capacity >= history_capacity
        ]
        if not matching_graphs:
            return (1, None)
        else:
            max_streams = max(graph.stream_count for graph in matching_graphs)
            tier_capacity = min(
                graph.history_capacity
                for graph in matching_graphs
                if graph.stream_count == max_streams
            )
            return (max_streams, tier_capacity)

    def estimate_stream_cache_bytes(self, state: SpeechStream) -> int:
        if state.vocoder_caches is not None:
            return estimate_cache_bytes(state.vocoder_caches)
        else:
            pass
        speaker_prompt_future = state.speaker_prompt_future
        if (
            speaker_prompt_future is None
            or not speaker_prompt_future.done()
            or speaker_prompt_future.cancelled()
            or speaker_prompt_future.exception() is not None
        ):
            return 0
        else:
            pass
        prompt = speaker_prompt_future.result()
        vocoder = self.model.token2wav
        estimator = getattr(
            getattr(getattr(vocoder, "flow", None), "decoder", None),
            "estimator",
            None,
        )
        blocks = getattr(estimator, "blocks", None)
        if not isinstance(blocks, (Sequence, torch.nn.ModuleList)) or not blocks:
            return 0
        else:
            pass
        attn = getattr(blocks[0], "attn", None)
        num_heads = getattr(attn, "num_heads", None)
        head_dim = getattr(attn, "head_dim", None)
        n_timesteps = getattr(vocoder, "n_timesteps", None)
        if (
            not isinstance(num_heads, int)
            or not isinstance(head_dim, int)
            or not isinstance(n_timesteps, int)
        ):
            return 0
        else:
            pass
        dtype = getattr(vocoder, "dtype", None)
        element_size = (
            dtype.itemsize
            if isinstance(dtype, torch.dtype)
            else prompt.prompt_mel.element_size()
        )
        history_frames = int(prompt.prompt_mel.shape[1])
        return (
            n_timesteps
            * len(blocks)
            * 2
            * num_heads
            * history_frames
            * (2 * head_dim)
            * element_size
        )

    def select_step_participants(self) -> list[tuple[str, SpeechStream]]:
        ready = [
            (request_id, state)
            for request_id, state in self.stream_state_items()
            if self.is_ready_step_participant(request_id, state)
        ]
        if not ready:
            return []
        else:
            pass
        lead_tier = self.stream_graph_tier(ready[0][1])
        width_cap = self.max_stream_batch_size
        if lead_tier is not None:
            width_cap = min(width_cap, lead_tier[0])
        else:
            pass
        selected: list[tuple[str, SpeechStream]] = []
        max_stream_bytes = 0
        for request_id, state in ready:
            if lead_tier is not None and self.stream_graph_tier(state) != lead_tier:
                continue
            else:
                pass
            stream_bytes = self.estimate_stream_cache_bytes(state)
            candidate_max_bytes = max(max_stream_bytes, stream_bytes)
            if (
                selected
                and self.forward_cache_budget_bytes is not None
                and self.forward_cache_budget_bytes > 0
                and FORWARD_CACHE_COPIES * candidate_max_bytes * (len(selected) + 1)
                > self.forward_cache_budget_bytes
            ):
                break
            else:
                pass
            selected.append((request_id, state))
            max_stream_bytes = candidate_max_bytes
            if len(selected) >= width_cap:
                break
            else:
                pass
        return selected

    def has_ready_work(self) -> bool:
        return bool(self.stream_states) and (
            bool(self.select_step_participants()) or self.has_ready_terminal_stream()
        )

    def finish_ready_terminal_streams(self, *, max_streams: int | None = None) -> bool:
        ready_done_request_ids: list[str] = []
        with self.state_lock:
            for request_id, state in self.stream_state_items():
                if self.is_ready_terminal_stream(request_id, state):
                    ready_done_request_ids.append(request_id)
                    if (
                        max_streams is not None
                        and len(ready_done_request_ids) >= max_streams
                    ):
                        break
                    else:
                        pass
                else:
                    pass
        ran_work = False
        for request_id in ready_done_request_ids:
            if self.is_aborted(request_id):
                continue
            else:
                pass
            try:
                with self.state_lock:
                    state = self.stream_states.get(request_id)
                    if state is None or self.is_aborted(request_id):
                        continue
                    elif (
                        state.talker_commit is None
                        or state.speaker_prompt_future is None
                        or not state.speaker_prompt_future.done()
                    ):
                        continue
                    elif (
                        state.talker_commit["codec_count"]
                        != state.received_codec_token_count
                    ):
                        raise ValueError(
                            f"Expected {state.talker_commit['codec_count']} codec tokens, "
                            f"received {state.received_codec_token_count}"
                        )
                    else:
                        state.speaker_prompt_future.result()
                        messages = self.finish_stream(request_id)
                self.complete_stream_request(request_id, messages)
            except Exception as exc:
                logger.exception(f"{self.__class__.__name__} failed for {request_id}")
                self.emit_error(request_id, exc)
                self.abort(request_id)
            ran_work = True
        return ran_work

    def classify_and_ingest_messages(
        self, messages: Sequence[IncomingMessage]
    ) -> list[IncomingMessage]:
        """Classify each message once, ingesting streaming traffic in arrival order and returning offline rows."""
        offline_messages: list[IncomingMessage] = []
        chunk_batch: list[IncomingMessage] = []

        def flush_chunks() -> None:
            if chunk_batch:
                self.handle_stream_chunk_batch(chunk_batch)
                chunk_batch.clear()
            else:
                pass

        for message in messages:
            if message.type == "wakeup":
                continue
            elif self.is_aborted(message.request_id):
                continue
            elif message.type == "stream_chunk":
                chunk_batch.append(message)
            elif not self.admit_generation(message):
                continue
            elif message.type == "new_request":
                try:
                    is_streaming = self.is_streaming_payload(message.data)
                except Exception as exc:
                    flush_chunks()
                    self.emit_error(message.request_id, exc)
                    self.abort(message.request_id)
                    continue
                if not is_streaming:
                    offline_messages.append(message)
                else:
                    flush_chunks()
                    try:
                        self.handle_streaming_new_request(
                            message.request_id, message.data
                        )
                    except Exception as exc:
                        logger.exception(
                            f"{self.__class__.__name__} failed for {message.request_id}"
                        )
                        self.emit_error(message.request_id, exc)
                        self.abort(message.request_id)
            elif message.type == "stream_done":
                flush_chunks()
                try:
                    self.handle_stream_done(message.request_id)
                except Exception as exc:
                    logger.exception(
                        f"{self.__class__.__name__} failed for {message.request_id}"
                    )
                    self.emit_error(message.request_id, exc)
                    self.abort(message.request_id)
            else:
                offline_messages.append(message)
        flush_chunks()
        return offline_messages

    def ingest_queued_stream_messages(self, *, max_messages: int | None = None) -> bool:
        """Drop canceled queue heads and classify arrived messages within one per-turn cap."""
        if max_messages is not None:
            remaining_budget = max_messages
        elif self.turn_intake_budget_remaining is not None:
            remaining_budget = self.turn_intake_budget_remaining
        else:
            remaining_budget = MAX_INTAKE_MESSAGES_PER_TURN
        while (
            remaining_budget > 0
            and self.pending_messages
            and self.is_aborted(self.pending_messages[0].request_id)
        ):
            self.pending_messages.popleft()
            remaining_budget -= 1
        if remaining_budget > 0 and self.pending_messages:
            deferred_front: list[IncomingMessage] = []
            while remaining_budget > 0 and self.pending_messages:
                deferred_front.append(self.pending_messages.popleft())
                remaining_budget -= 1
            front_offline = self.classify_and_ingest_messages(deferred_front)
            if front_offline:
                if self.pending_messages:
                    self.pending_messages.extendleft(reversed(front_offline))
                else:
                    self.queued_offline_messages.extendleft(reversed(front_offline))
            else:
                pass
        else:
            pass
        while (
            remaining_budget > 0
            and self.queued_offline_messages
            and self.is_aborted(self.queued_offline_messages[0].request_id)
        ):
            self.queued_offline_messages.popleft()
            remaining_budget -= 1
        newly_popped: list[IncomingMessage] = []
        while remaining_budget > 0:
            try:
                newly_popped.append(self.inbox.get_nowait())
                remaining_budget -= 1
            except queue.Empty:
                break
        if newly_popped:
            self.queued_offline_messages.extend(
                self.classify_and_ingest_messages(newly_popped)
            )
        else:
            pass
        has_more_intake = (
            bool(self.pending_messages)
            or not self.inbox.empty()
            or (
                bool(self.queued_offline_messages)
                and self.is_aborted(self.queued_offline_messages[0].request_id)
            )
        )
        if self.turn_intake_budget_remaining is not None and max_messages is None:
            self.turn_intake_budget_remaining = remaining_budget
        else:
            pass
        return remaining_budget == 0 and has_more_intake

    def run_non_streaming_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        """Follow each offline batch with one ready stream step so buffered work cannot starve audio."""
        super().run_non_streaming_batch(batch, loop)
        self.ingest_queued_stream_messages()
        if self.has_ready_work():
            self.run_ready_step()
        else:
            pass

    def run_ready_step(self) -> None:
        # note (goldenfox2025): follow stream_states round-robin order between steady windows and ready tails so neither starves.
        try:
            for request_id, state in self.stream_state_items():
                if self.is_ready_terminal_stream(request_id, state):
                    self.finish_ready_terminal_streams(max_streams=1)
                    return
                elif self.is_ready_step_participant(request_id, state):
                    super().run_ready_step()
                    return
                else:
                    pass
        finally:
            self.drain_abort_cleanup()

    def service_deferred_work(self, loop: asyncio.AbstractEventLoop | None) -> bool:
        """Drain deferred aborts, ingest queued streaming messages, and clean failed futures."""
        self.drain_abort_cleanup()
        self.turn_intake_budget_remaining = MAX_INTAKE_MESSAGES_PER_TURN
        saturated = self.ingest_queued_stream_messages()
        ran_work = False
        failed_request_ids: list[str] = []
        with self.state_lock:
            for request_id, state in self.stream_state_items():
                speaker_prompt_future = state.speaker_prompt_future
                if (
                    self.is_aborted(request_id)
                    or speaker_prompt_future is None
                    or not speaker_prompt_future.done()
                ):
                    continue
                else:
                    pass
                if speaker_prompt_future.cancelled():
                    prompt_error: BaseException | None = RuntimeError(
                        f"Speaker reference preparation cancelled for {request_id}"
                    )
                else:
                    prompt_error = speaker_prompt_future.exception()
                if prompt_error is not None:
                    self.emit_error(request_id, prompt_error)
                    self.abort_state(request_id)
                    failed_request_ids.append(request_id)
                else:
                    pass
        for request_id in failed_request_ids:
            self.cleanup_aborted_request(request_id)
            ran_work = True
        if not self.running:
            if self.finish_ready_terminal_streams():
                ran_work = True
            else:
                pass
            if self.select_step_participants():
                super().run_ready_step()
                return True
            else:
                return ran_work
        elif saturated and self.has_ready_work():
            self.run_ready_step()
            return True
        else:
            return ran_work

    def build_step_plan(self, participants: list[tuple[str, SpeechStream]]) -> None:
        """All participants use the same dynamic batch plan."""
        return None

    def run_step(
        self, participants: list[tuple[str, SpeechStream]], plan: None
    ) -> dict[str, torch.Tensor]:
        """Decode one steady window per participant without a separate execution plan."""
        waveforms = self.decode_windows(participants, final=False)
        with self.state_lock:
            for request_id, _ in participants:
                state = self.stream_states.pop(request_id, None)
                if state is not None:
                    self.stream_states[request_id] = state
                else:
                    pass
        return waveforms

    @torch.inference_mode()
    def decode_windows(
        self, participants: list[tuple[str, SpeechStream]], *, final: bool
    ) -> dict[str, torch.Tensor]:
        vocoder = self.model.token2wav
        stream_chunks: list[StreamChunk] = []
        with (
            self.model.device_context,
            torch.get_device_module(vocoder.device).stream(self.model.decode_stream),
        ):
            for request_id, state in participants:
                assert state.speaker_prompt_future is not None
                speaker_prompt = state.speaker_prompt_future.result()
                if state.vocoder_caches is None:

                    def still_active(active_request_id: str = request_id) -> bool:
                        return active_request_id not in self.aborted_request_ids

                    state.vocoder_caches = self.model.open_stream_caches(
                        request_id,
                        speaker_prompt,
                        should_publish=still_active,
                        publish_lock=self.abort_lock,
                    )
                    state.noise_generator = torch.Generator(
                        device=vocoder.device
                    ).manual_seed(HIFT_NOISE_SEED)
                else:
                    pass
                window_codec_tokens = (
                    state.pending_codec_tokens
                    if final
                    else state.pending_codec_tokens[: self.window_token_count()]
                )
                stream_chunks.append(
                    StreamChunk(
                        token_ids=window_codec_tokens,
                        prompt=speaker_prompt,
                        caches=state.vocoder_caches,
                        is_last_chunk=final,
                        noise_generator=state.noise_generator,
                    )
                )
            decoded_chunks = vocoder.stream_waveforms(stream_chunks)
        waveforms_by_request: dict[str, torch.Tensor] = {}
        for (request_id, state), (waveform_samples, next_caches) in zip(
            participants, decoded_chunks, strict=True
        ):
            state.vocoder_caches = next_caches
            consumed_token_count = (
                len(state.pending_codec_tokens) if final else CODEC_CHUNK_SIZE
            )
            state.pending_codec_tokens = state.pending_codec_tokens[
                consumed_token_count:
            ]
            trim_sample_count = min(
                state.remaining_prefix_samples_to_trim, len(waveform_samples)
            )
            state.remaining_prefix_samples_to_trim -= trim_sample_count
            if len(waveform_samples) > trim_sample_count:
                waveforms_by_request[request_id] = torch.from_numpy(
                    waveform_samples[trim_sample_count:]
                )
            else:
                pass
        return waveforms_by_request

    def decode_delta(
        self, request_id: str, state: SpeechStream, *, is_final: bool
    ) -> torch.Tensor | None:
        if not state.received_codec_token_count or self.is_aborted(request_id):
            return None
        else:
            pass
        window_token_count = self.window_token_count()
        while len(state.pending_codec_tokens) >= window_token_count:
            if self.is_aborted(request_id):
                return None
            else:
                pass
            waveforms = self.decode_windows([(request_id, state)], final=False)
            if self.is_aborted(request_id):
                return None
            else:
                pass
            waveform = waveforms.get(request_id)
            if waveform is not None:
                self.mark_stream_emitted(request_id)
                self.outbox.put(self.stream_chunk_message(request_id, waveform))
            else:
                pass
        if self.is_aborted(request_id):
            return None
        else:
            pass
        return self.decode_windows([(request_id, state)], final=is_final).get(
            request_id
        )

    def final_result_data(
        self, request_id: str, payload: StagePayload, state: SpeechStream
    ) -> dict[str, str | int | SpecTokensDetailsDict | None]:
        """The reference can arrive last, so only the latched commit identifies the speech outcome."""
        commit = state.talker_commit
        assert commit is not None
        return {
            "type": "audio_stream_done",
            "finish_reason": commit["finish_reason"],
            "prompt_tokens": commit["speech_input_tokens"],
            "completion_tokens": commit["codec_count"],
            "speech_input_tokens": commit["speech_input_tokens"],
            "speech_output_tokens": commit["codec_count"],
            "spec_tokens_details": commit["spec_tokens_details"],
        }

    def release_stream_resources(self, request_id: str, state: SpeechStream) -> None:
        """Unpin the speaker reference by request ID when the stream state is retired."""
        self.model.release_reference(request_id)

    def on_serving_stop(self) -> None:
        self.drain_abort_cleanup()
        self.model.close_reference_pool()
