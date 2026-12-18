# SPDX-License-Identifier: Apache-2.0
"""Window committed codec tokens around the speech decoder's lookahead."""

from __future__ import annotations

import asyncio
import logging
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
    SILENCE_TOKEN_ID,
    SpeakerPrompt,
    StreamCaches,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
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
from sglang_omni.scheduling.streaming_vocoder import StreamingVocoderBase
from sglang_omni.scheduling.types import SpecTokensDetailsDict

logger = logging.getLogger(__name__)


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
            batch_wait_when_idle=batch_wait_when_idle,
            request_arrival_hook=request_arrival_hook,
            request_cost_fn=request_cost,
            max_batch_cost=max_batch_cost,
            abort_callback=abort_callback,
        )
        self.model = model

    def wake_on_prompt_ready(self, completed_future: Future[SpeakerPrompt]) -> None:
        """Wake the serving loop when Future.add_done_callback supplies the completed reference future."""
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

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
                speaker_prompt_future = self.model.prefetch_reference(
                    request_id,
                    code2wav_reference_audio(payload),
                    features=pipeline_state.reference_features,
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
        else:
            state.speaker_prompt_future.result()
            return self.finish_stream(request_id)

    def select_step_participants(self) -> list[tuple[str, SpeechStream]]:
        window_token_count = (
            CODEC_CHUNK_SIZE + self.model.token2wav.flow.pre_lookahead_len
        )
        return [
            (request_id, state)
            for request_id, state in self.stream_state_items()
            if not self.is_aborted(request_id)
            and state.speaker_prompt_future is not None
            and state.speaker_prompt_future.done()
            and not state.speaker_prompt_future.cancelled()
            and state.speaker_prompt_future.exception() is None
            and len(state.pending_codec_tokens) >= window_token_count
        ][: self.max_batch_size]

    def has_ready_work(self) -> bool:
        return bool(self.stream_states) and bool(self.select_step_participants())

    def service_deferred_work(self, loop: asyncio.AbstractEventLoop | None) -> bool:
        """Ingest queued chunks and run ready work synchronously on the scheduler's serving thread."""
        self.ingest_queued_stream_chunks()
        ran_work = False
        failed_request_ids: list[str] = []
        ready_done_request_ids: list[str] = []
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
                elif state.stream_ended and state.talker_commit is not None:
                    ready_done_request_ids.append(request_id)
                else:
                    pass
        for request_id in failed_request_ids:
            self.cleanup_aborted_request(request_id)
            ran_work = True
        for request_id in ready_done_request_ids:
            if self.is_aborted(request_id):
                continue
            else:
                pass
            try:
                self.handle_stream_done(request_id)
            except Exception as exc:
                logger.exception(f"{self.__class__.__name__} failed for {request_id}")
                self.emit_error(request_id, exc)
                self.abort(request_id)
            ran_work = True
        if self.has_ready_work():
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
            for _, state in participants:
                assert state.speaker_prompt_future is not None
                speaker_prompt = state.speaker_prompt_future.result()
                if state.vocoder_caches is None:
                    state.vocoder_caches = vocoder.open_stream(speaker_prompt)
                    state.noise_generator = torch.Generator(
                        device=vocoder.device
                    ).manual_seed(HIFT_NOISE_SEED)
                else:
                    pass
                window_codec_tokens = (
                    state.pending_codec_tokens
                    if final
                    else state.pending_codec_tokens[
                        : CODEC_CHUNK_SIZE + vocoder.flow.pre_lookahead_len
                    ]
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
        window_token_count = (
            CODEC_CHUNK_SIZE + self.model.token2wav.flow.pre_lookahead_len
        )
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
        self.model.close_reference_pool()
