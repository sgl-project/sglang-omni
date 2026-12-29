# SPDX-License-Identifier: Apache-2.0
"""Client wrapper for coordinator-based pipelines."""

from __future__ import annotations

import asyncio
import itertools
import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import AsyncIterator, Callable, TypedDict

import msgspec
import numpy as np

from sglang_omni.admission import QueueFullError, StreamBacklogFullError
from sglang_omni.client.audio import (
    DEFAULT_SAMPLE_RATE,
    FORMAT_MIME_TYPES,
    audio_output_sample_rate_error,
    audio_to_base64,
    encode_audio,
    select_audio_delta,
    to_numpy,
)
from sglang_omni.client.types import (
    UNKNOWN_FINISH_REASON,
    AbortLevel,
    AbortResult,
    ClientError,
    CompletionAudio,
    CompletionResult,
    CompletionStreamChunk,
    DiarizationResult,
    GenerateChunk,
    GenerateRequest,
    SpeechResult,
    TranscriptHypothesis,
    UMMCompletionResult,
    UMMCompletionStreamChunk,
    UMMGenerateChunk,
    UMMSegment,
    UsageInfo,
)
from sglang_omni.pipeline.coordinator import Coordinator, CoordinatorHealth
from sglang_omni.pipeline.replicas import assign_replica_bindings
from sglang_omni.pipeline.sessions import OutputControlSink
from sglang_omni.proto import OmniRequest, RequestState, StreamMessage
from sglang_omni.proto.admin import AdminResponse
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import RESUME_OUTPUT, YIELD_OUTPUT, control_type
from sglang_omni.scheduling.types import (
    SpecTokensDetailsDict,
    chunked_spec_tokens_details,
)

# A full queue refuses a request at once, so a later speech part asks again at this interval.
ADMISSION_RETRY_INTERVAL_S = 0.02


class EncodeAudioOptions(TypedDict, total=False):
    response_format: str
    sample_rate: int
    output_sample_rate: int | None
    speed: float
    allow_format_fallback: bool


def stop_string_start(text: str, stop: list[str]) -> int | None:
    """Where the matched stop string starts: the first, in request order, in text."""
    for stop_string in stop:
        index = text.find(stop_string)
        if index != -1:
            return index
        else:
            pass
    return None


@dataclass(kw_only=True)
class StreamedStopTrimmer:
    """Hold back streamed text that may begin a stop string, and drop the match."""

    stop: list[str]
    held_text: str = ""
    is_stopped: bool = False

    def push(self, text: str) -> str:
        if self.is_stopped:
            return ""
        else:
            pass
        self.held_text += text
        stop_start = stop_string_start(self.held_text, self.stop)
        if stop_start is not None:
            self.is_stopped = True
            released_text = self.held_text[:stop_start]
            self.held_text = ""
            return released_text
        else:
            pass
        held_length = max(
            (
                prefix_length
                for stop_string in self.stop
                for prefix_length in range(
                    1, min(len(self.held_text), len(stop_string) - 1) + 1
                )
                if self.held_text.endswith(stop_string[:prefix_length])
            ),
            default=0,
        )
        released_length = len(self.held_text) - held_length
        released_text = self.held_text[:released_length]
        self.held_text = self.held_text[released_length:]
        return released_text

    def finish(self) -> str:
        released_text = "" if self.is_stopped else self.held_text
        self.held_text = ""
        return released_text


class Client:
    """Internal client used by API adapters."""

    def __init__(
        self,
        coordinator: Coordinator,
        result_builder: Callable[[str, object], GenerateChunk] | None = None,
        stream_builder: Callable[[str, StreamMessage], GenerateChunk] | None = None,
    ) -> None:
        self.coordinator = coordinator
        self.result_builder = result_builder or self.default_result_builder
        self.stream_builder = stream_builder or self.default_stream_builder

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None = None,
        session_id: str | None = None,
        tentative_barge_in: bool = False,
    ) -> SessionIdentity:
        """Open the Session the pipeline declares."""
        return await self.coordinator.open_session(
            request,
            limits=limits,
            session_id=session_id,
            tentative_barge_in=tentative_barge_in,
        )

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        return await self.coordinator.append_session(
            session_identity,
            chunk,
            ready_timestamp_ns=ready_timestamp_ns,
            ready_run_id=ready_run_id,
        )

    def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        return self.coordinator.session_outputs(session_identity)

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        await self.coordinator.control_session(
            session_identity, event, stages=stages, should_preempt=should_preempt
        )

    def apply_runtime_output_control(
        self, session_identity: SessionIdentity, event: TimedChunk
    ) -> bool:
        """Apply an internal reply-scoped output command at the coordinator."""
        if control_type(event) not in (YIELD_OUTPUT, RESUME_OUTPUT):
            raise ValueError(
                "only yield and resume use the internal output-control API"
            )
        else:
            pass
        return self.coordinator.apply_output_control(session_identity, event)

    def set_output_control_sink(
        self, session_identity: SessionIdentity, sink: OutputControlSink | None
    ) -> None:
        self.coordinator.set_output_control_sink(session_identity, sink)

    def tentative_barge_in_enabled(self, session_identity: SessionIdentity) -> bool:
        return self.coordinator.tentative_barge_in_enabled(session_identity)

    async def close_session(self, session_identity: SessionIdentity) -> None:
        await self.coordinator.close_session(session_identity)

    # ------------------------------------------------------------------
    # Low-level generate (backward compatible)
    # ------------------------------------------------------------------

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ) -> AsyncIterator[GenerateChunk]:
        req_id = request_id or str(uuid.uuid4())
        if request.prompt_parts is not None:
            combined_stream = self.generate_prompt_parts(request, req_id)
            async with aclosing(combined_stream):
                async for chunk in combined_stream:
                    yield chunk
            return
        else:
            pass
        omni_request = self.build_omni_request(request)
        if request.stream:
            coordinator_stream = self.coordinator.stream(req_id, omni_request)
            async with aclosing(coordinator_stream):
                async for msg in coordinator_stream:
                    if isinstance(msg, StreamMessage):
                        yield self.stream_builder(req_id, msg)
                    else:
                        yield self.result_builder(req_id, msg.result)
            return
        else:
            pass

        result = await self.coordinator.submit(req_id, omni_request)
        yield self.result_builder(req_id, result)

    async def generate_prompt_parts(
        self, request: GenerateRequest, request_id: str
    ) -> AsyncGenerator[GenerateChunk, None]:
        """Generate the prompt parts in turn: the audio of each as it arrives, then one final chunk for them all."""
        assert request.prompt_parts
        final_chunks: list[GenerateChunk] = []
        for part_index, prompt in enumerate(request.prompt_parts):
            part_stream = self.generate_prompt_part(
                replace(request, prompt=prompt, prompt_parts=None),
                f"{request_id}-{part_index}",
                should_wait_for_admission=part_index > 0,
            )
            emitted_samples = 0
            async with aclosing(part_stream):
                async for chunk in part_stream:
                    is_final = chunk.finish_reason is not None
                    audio_data = chunk.audio_data
                    if request.stream and audio_data is not None:
                        # note (xinlij): a final waveform can repeat what this part already streamed, and the reader counts samples across all parts.
                        has_streamed_audio = emitted_samples > 0
                        unsent_audio, emitted_samples = select_audio_delta(
                            audio_data,
                            emitted_samples=emitted_samples,
                            is_terminal=is_final,
                        )
                        if is_final and has_streamed_audio:
                            audio_data = unsent_audio
                        else:
                            pass
                    else:
                        pass
                    if is_final:
                        final_chunks.append(chunk)
                    else:
                        pass
                    if audio_data is not None:
                        yield GenerateChunk(
                            request_id=request_id,
                            modality=chunk.modality,
                            audio_data=audio_data,
                            sample_rate=chunk.sample_rate,
                        )
                    else:
                        pass
        # note (xinlij): a part cut at its token limit misses words, which the normal end of the last part would hide.
        reported_chunk = next(
            (
                chunk
                for chunk in final_chunks
                if chunk.reported_finish_reason == "length"
            ),
            final_chunks[-1],
        )
        yield replace(
            reported_chunk,
            request_id=request_id,
            audio_data=None,
            usage=UsageInfo.combined([chunk.usage for chunk in final_chunks]),
            spec_tokens_details=chunked_spec_tokens_details(
                [chunk.spec_tokens_details for chunk in final_chunks]
            ),
        )

    async def generate_prompt_part(
        self,
        request: GenerateRequest,
        part_request_id: str,
        *,
        should_wait_for_admission: bool,
    ) -> AsyncGenerator[GenerateChunk, None]:
        """Generate one part, aborting it if the caller leaves; a full queue refuses the first part but only delays a later one."""
        for attempt_index in itertools.count():
            attempt_request_id = f"{part_request_id}-{attempt_index}"
            attempt_stream = self.generate(request, request_id=attempt_request_id)
            has_started = False
            try:
                async for chunk in attempt_stream:
                    has_started = True
                    yield chunk
                return
            except StreamBacklogFullError:
                # note (xinlij): this part was admitted, so waiting for room would run it again and again.
                raise
            except QueueFullError:
                # note (xinlij): a later stage can refuse a part whose audio already began, which must not be spoken twice.
                if has_started or not should_wait_for_admission:
                    raise
                else:
                    pass
            finally:
                # note (xinlij): the caller aborts by the whole request's id, which no part runs under.
                await attempt_stream.aclose()
                await self.coordinator.abort(attempt_request_id)
            await asyncio.sleep(ADMISSION_RETRY_INTERVAL_S)

    # ------------------------------------------------------------------
    # High-level: non-streaming completion
    # ------------------------------------------------------------------

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> CompletionResult:
        """Run a non-streaming completion and return an aggregated result.

        Iterates generate(), accumulates text, concatenates audio chunks,
        and encodes audio to base64.

        Raises:
            ClientError: If the pipeline produces no response at all.
        """
        text_parts: list[str] = []
        audio_chunks: list[object] = []
        sample_rate: int | None = None
        last_chunk: GenerateChunk | None = None
        finish_reason: str | None = None
        logprobs_parts: list[list[float | int]] = []
        saw_output_token_logprobs = False
        omni_rollout: dict[str, object] | None = None
        text_logprobs: list[dict[str, object]] | None = None
        weight_version: str | None = None
        spec_tokens_details: SpecTokensDetailsDict | None = None
        language: str | None = None
        streamed_segments: list[UMMSegment] | None = None
        image_base64: str | None = None

        async for chunk in self.generate(request, request_id=request_id):
            last_chunk = chunk
            if chunk.text:
                text_parts.append(chunk.text)
            else:
                pass
            if isinstance(chunk, UMMGenerateChunk) and chunk.segment is not None:
                if streamed_segments is None:
                    streamed_segments = []
                else:
                    pass
                streamed_segments.append(chunk.segment)
            else:
                pass
            if chunk.audio_data is not None:
                audio_chunks.append(chunk.audio_data)
            else:
                pass
            if chunk.sample_rate is not None:
                sample_rate = chunk.sample_rate
            else:
                pass
            if chunk.image is not None:
                image_base64 = chunk.image
            else:
                pass
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
            else:
                pass
            if chunk.output_token_logprobs is not None:
                saw_output_token_logprobs = True
                logprobs_parts.extend(chunk.output_token_logprobs)
            else:
                pass
            if chunk.omni_rollout is not None:
                omni_rollout = chunk.omni_rollout
            else:
                pass
            if chunk.text_logprobs is not None:
                text_logprobs = chunk.text_logprobs
            else:
                pass
            if chunk.weight_version is not None:
                weight_version = chunk.weight_version
            else:
                pass
            if chunk.spec_tokens_details is not None:
                spec_tokens_details = chunk.spec_tokens_details
            else:
                pass
            if chunk.language is not None:
                language = chunk.language
            else:
                pass

        if last_chunk is None:
            raise ClientError("No response from pipeline")
        else:
            pass

        full_text = "".join(text_parts)
        # Stop strings never apply to an interleaved result, whose text the
        # adapter builds from its decisions, so the text matches the segments.
        stop_start = (
            None
            if isinstance(last_chunk, UMMGenerateChunk)
            else stop_string_start(full_text, request.sampling.stop)
        )
        if stop_start is not None:
            full_text = full_text[:stop_start]
        else:
            pass

        audio: CompletionAudio | None = None
        if audio_chunks:
            if len(audio_chunks) == 1:
                combined = audio_chunks[0]
            else:
                arrays = [to_numpy(c) for c in audio_chunks]
                axis = -1 if arrays[0].ndim > 1 else 0
                combined = np.concatenate(arrays, axis=axis)
            audio_b64 = audio_to_base64(
                combined,
                sample_rate=sample_rate or DEFAULT_SAMPLE_RATE,
                output_format=audio_format,
            )
            audio = CompletionAudio(
                id=f"audio-{request_id}",
                data=audio_b64,
                transcript=full_text if full_text else None,
            )
        else:
            pass

        result = CompletionResult(
            request_id=request_id,
            text=full_text,
            audio=audio,
            media=last_chunk.media,
            finish_reason=finish_reason or "stop",
            usage=last_chunk.usage,
            output_token_logprobs=(
                logprobs_parts if saw_output_token_logprobs else None
            ),
            omni_rollout=omni_rollout,
            text_logprobs=text_logprobs,
            weight_version=weight_version,
            spec_tokens_details=spec_tokens_details,
            language=language,
            diarization=last_chunk.diarization,
            image=image_base64,
            n_best=last_chunk.n_best,
            no_speech_prob=last_chunk.no_speech_prob,
            language_probability=last_chunk.language_probability,
        )
        if isinstance(last_chunk, UMMGenerateChunk):
            return UMMCompletionResult(
                **vars(result),
                segments=completed_segments(last_chunk, streamed_segments),
            )
        else:
            pass
        return result

    # ------------------------------------------------------------------
    # High-level: streaming completion
    # ------------------------------------------------------------------

    async def completion_stream(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> AsyncIterator[CompletionStreamChunk]:
        """Iterate generate() and yield high-level stream chunks.

        Audio data is base64-encoded before yielding so that callers never
        need to touch numpy / raw bytes.
        """
        streamed_text = ""
        stop_trimmer = (
            StreamedStopTrimmer(stop=request.sampling.stop)
            if request.sampling.stop
            else None
        )
        generate_stream = self.generate(request, request_id=request_id)
        async with aclosing(generate_stream):
            async for chunk in generate_stream:
                audio_b64: str | None = None
                if chunk.modality == "audio" and chunk.audio_data is not None:
                    audio_b64 = audio_to_base64(
                        chunk.audio_data,
                        sample_rate=chunk.sample_rate or DEFAULT_SAMPLE_RATE,
                        output_format=audio_format,
                    )
                else:
                    pass

                text = chunk.text
                if chunk.modality == "text" and text:
                    if chunk.finish_reason is None:
                        streamed_text += text
                    elif streamed_text and text.startswith(streamed_text):
                        text = text[len(streamed_text) :] or None
                    else:
                        pass
                else:
                    pass
                if (
                    stop_trimmer is not None
                    and chunk.modality == "text"
                    and text
                    and not isinstance(chunk, UMMGenerateChunk)
                ):
                    text = stop_trimmer.push(text) or None
                else:
                    pass
                # A stop string that never completed releases its held text when the text ends.
                held_text = (
                    stop_trimmer.finish()
                    if stop_trimmer is not None
                    and chunk.modality == "text"
                    and chunk.finish_reason is not None
                    else ""
                )
                if held_text:
                    text = (text or "") + held_text
                else:
                    pass

                stream_chunk = CompletionStreamChunk(
                    request_id=request_id,
                    text=text,
                    modality=chunk.modality,
                    audio_b64=audio_b64,
                    finish_reason=chunk.finish_reason,
                    usage=chunk.usage,
                    spec_tokens_details=chunk.spec_tokens_details,
                    stage_name=chunk.stage_name,
                )
                if isinstance(chunk, UMMGenerateChunk):
                    stream_chunk = UMMCompletionStreamChunk(
                        **vars(stream_chunk), segment=chunk.segment
                    )
                else:
                    pass
                yield stream_chunk
            held_text = stop_trimmer.finish() if stop_trimmer is not None else ""
            if held_text:
                yield CompletionStreamChunk(
                    request_id=request_id, text=held_text, modality="text"
                )
            else:
                pass

    # ------------------------------------------------------------------
    # High-level: text-to-speech
    # ------------------------------------------------------------------

    async def speech(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        """Run a TTS request and return encoded audio bytes.

        Raises:
            ClientError: If the pipeline produces no audio output.
            ValueError: If the requested sample rate cannot be encoded.
        """
        sample_rate_error = audio_output_sample_rate_error(
            response_format.strip().lower(), output_sample_rate
        )
        if sample_rate_error is not None:
            raise ValueError(sample_rate_error)
        else:
            pass
        audio_chunks: list[object] = []
        sample_rate: int | None = None
        last_chunk: GenerateChunk | None = None
        extra_params = dict(request.extra_params)
        extra_params.pop("stream", None)
        metadata = dict(request.metadata)
        metadata["accept_pcm16"] = (
            response_format.strip().lower() in ("wav", "pcm")
            and output_sample_rate is None
            and speed == 1.0
        )
        request = replace(
            request, stream=False, extra_params=extra_params, metadata=metadata
        )

        async for chunk in self.generate(request, request_id=request_id):
            if chunk.audio_data is not None:
                audio_chunks.append(chunk.audio_data)
            else:
                pass
            if chunk.sample_rate is not None:
                sample_rate = chunk.sample_rate
            else:
                pass
            last_chunk = chunk

        if not audio_chunks:
            raise ClientError("No audio output generated from the pipeline.")
        else:
            pass

        if len(audio_chunks) == 1:
            audio_data = audio_chunks[0]
        else:
            arrays = [to_numpy(c) for c in audio_chunks]
            axis = -1 if arrays[0].ndim > 1 else 0
            audio_data = np.concatenate(arrays, axis=axis)

        encode_kwargs: EncodeAudioOptions = {
            "response_format": response_format,
            "output_sample_rate": output_sample_rate,
            "speed": speed,
            "allow_format_fallback": allow_format_fallback,
        }
        if sample_rate is not None:
            encode_kwargs["sample_rate"] = sample_rate
        else:
            pass

        encoded_audio = await asyncio.to_thread(
            encode_audio, audio_data, **encode_kwargs
        )

        # Derive actual format from MIME type (encode_audio may fall back
        # to WAV if the requested codec is unavailable).
        actual_format = response_format
        for ext, mt in FORMAT_MIME_TYPES.items():
            if mt == encoded_audio.mime_type:
                actual_format = ext
                break
            else:
                pass

        return SpeechResult(
            audio_bytes=encoded_audio.audio_bytes,
            mime_type=encoded_audio.mime_type,
            format=actual_format,
            sample_rate=encoded_audio.sample_rate,
            duration_seconds=encoded_audio.duration_seconds,
            usage=last_chunk.usage if last_chunk else None,
            spec_tokens_details=last_chunk.spec_tokens_details if last_chunk else None,
            finish_reason=(
                (last_chunk.reported_finish_reason or UNKNOWN_FINISH_REASON)
                if last_chunk
                else UNKNOWN_FINISH_REASON
            ),
            text=last_chunk.text if last_chunk else None,
        )

    # ------------------------------------------------------------------
    # Other operations
    # ------------------------------------------------------------------

    async def abort(
        self,
        request_id: str,
        level: AbortLevel = AbortLevel.SOFT,
    ) -> AbortResult:
        success = await self.coordinator.abort(request_id)
        return AbortResult(success=success, level_applied=level)

    async def get_status(self, request_id: str) -> RequestState | None:
        info = self.coordinator.get_request_info(request_id)
        if info is None:
            return None
        else:
            pass
        return info.state

    def health(self) -> CoordinatorHealth:
        return self.coordinator.health()

    def assign_replica_bindings(self, request_id: str) -> dict[str, int] | None:
        """Choose replicas once for requests that must share them; None without replicas."""
        return assign_replica_bindings(
            self.coordinator.logical_process_plan,
            self.coordinator.binding_policy,
            request_id,
        )

    async def admin(
        self,
        action: str,
        payload: dict[str, object] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
        include_api_process_caches: bool = False,
    ) -> AdminResponse:
        return await self.coordinator.admin(
            action,
            payload,
            stages=stages,
            timeout_s=timeout_s,
            include_api_process_caches=include_api_process_caches,
        )

    async def model_info(
        self,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 30.0,
    ) -> AdminResponse:
        return await self.coordinator.model_info(
            stages=stages,
            timeout_s=timeout_s,
        )

    async def pause_generation(
        self,
        payload: dict[str, object] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> AdminResponse:
        return await self.coordinator.pause_generation(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def continue_generation(
        self,
        payload: dict[str, object] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> AdminResponse:
        return await self.coordinator.continue_generation(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def update_weights_from_disk(
        self,
        payload: dict[str, object],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 120.0,
    ) -> AdminResponse:
        return await self.coordinator.update_weights_from_disk(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def init_weights_update_group(
        self,
        payload: dict[str, object],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> AdminResponse:
        return await self.coordinator.init_weights_update_group(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def destroy_weights_update_group(
        self,
        payload: dict[str, object],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> AdminResponse:
        return await self.coordinator.destroy_weights_update_group(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def update_weights_from_distributed(
        self,
        payload: dict[str, object],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> AdminResponse:
        return await self.coordinator.update_weights_from_distributed(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def weights_checker(
        self,
        payload: dict[str, object] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 120.0,
    ) -> AdminResponse:
        return await self.coordinator.weights_checker(
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def set_audio_data(chunk: GenerateChunk, data: Mapping[str, object]) -> None:
        audio_data = data.get("audio_data") or data.get("audio")
        if audio_data is None and data.get("audio_waveform") is not None:
            raw = data.get("audio_waveform")
            if isinstance(raw, memoryview):
                raw = raw.tobytes()
            else:
                pass
            dtype = np.dtype(data.get("audio_waveform_dtype", "float32"))
            arr = np.frombuffer(raw, dtype=dtype)
            shape = data.get("audio_waveform_shape")
            if shape:
                arr = arr.reshape(shape)
            else:
                pass
            audio_data = arr.copy()
        else:
            pass
        if audio_data is not None:
            # note (XXXXRT666): local completions can carry a PCM view. A MessagePack round trip already produces bytes.
            chunk.audio_data = (
                audio_data.tobytes()
                if isinstance(audio_data, memoryview)
                else audio_data
            )
            chunk.modality = "audio"
        else:
            pass
        sample_rate = data.get("sample_rate")
        if sample_rate is not None:
            chunk.sample_rate = sample_rate
        else:
            pass

    @staticmethod
    def build_usage_info(data: Mapping[str, object]) -> UsageInfo | None:
        usage = dict(data.get("usage") or {})
        if "prompt_tokens" not in usage and data.get("prompt_tokens") is not None:
            usage["prompt_tokens"] = data.get("prompt_tokens")
        else:
            pass
        if (
            "completion_tokens" not in usage
            and data.get("completion_tokens") is not None
        ):
            usage["completion_tokens"] = data.get("completion_tokens")
        else:
            pass
        if "total_tokens" not in usage:
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            if prompt_tokens is not None or completion_tokens is not None:
                usage["total_tokens"] = (prompt_tokens or 0) + (completion_tokens or 0)
            else:
                pass
        else:
            pass
        if "engine_time_s" not in usage and data.get("engine_time_s") is not None:
            usage["engine_time_s"] = data.get("engine_time_s")
        else:
            pass
        for field_name in ("speech_input_tokens", "speech_output_tokens"):
            if field_name not in usage and data.get(field_name) is not None:
                usage[field_name] = data.get(field_name)
            else:
                pass
        return UsageInfo.from_dict(usage)

    @staticmethod
    def build_omni_request(request: GenerateRequest) -> OmniRequest:
        inputs = extract_inputs(request)
        params = build_params(request)
        metadata = dict(request.metadata)
        if request.model:
            metadata.setdefault("model", request.model)
        else:
            pass
        if request.output_modalities is not None:
            metadata["output_modalities"] = request.output_modalities
        else:
            pass
        return OmniRequest(
            inputs=inputs,
            params=params,
            metadata=metadata,
            replica_bindings=request.replica_bindings,
        )

    @staticmethod
    def default_result_builder(request_id: str, result: object) -> GenerateChunk:
        chunk = GenerateChunk(
            request_id=request_id, finish_reason="stop", model_finish_reason=""
        )
        if isinstance(result, GenerateChunk):
            result.request_id = request_id
            return result
        else:
            pass
        if isinstance(result, dict):
            if result.get("type") == "umm_result":
                return umm_result_chunk(request_id, result)
            else:
                pass
            # Multi-terminal merged result, e.g. decode + code2wav/talker/
            # talker_stream, or decode + image_decode.
            audio_result = None
            image_result = None
            if "decode" in result:
                for audio_stage in ("code2wav", "talker", "talker_stream", "vocoder"):
                    if audio_stage in result:
                        audio_result = result[audio_stage] or {}
                        break
                    else:
                        pass
                if "image_decode" in result:
                    image_result = result["image_decode"] or {}
                else:
                    pass
            else:
                pass
            if audio_result is not None or image_result is not None:
                chunk = Client.default_result_builder(
                    request_id, result["decode"] or {}
                )
                if audio_result is not None:
                    Client.set_audio_data(chunk, audio_result)
                    chunk.usage = chunk.usage or Client.build_usage_info(audio_result)
                else:
                    pass
                if image_result is not None and image_result.get("image") is not None:
                    chunk.image = image_result["image"]
                    chunk.modality = "image"
                else:
                    pass
                return chunk
            else:
                pass
            text = result.get("text")
            if isinstance(text, str):
                chunk.text = text
            else:
                pass
            token_ids = result.get("token_ids")
            if token_ids is not None:
                if not isinstance(token_ids, (list, tuple)):
                    token_ids = token_ids.tolist()
                else:
                    pass
                chunk.token_ids = list(token_ids)
            else:
                pass
            logprobs = result.get("logprobs")
            if logprobs is not None:
                chunk.logprobs = logprobs
            else:
                pass
            output_token_logprobs = result.get("output_token_logprobs")
            if output_token_logprobs is not None:
                chunk.output_token_logprobs = output_token_logprobs
            else:
                pass
            omni_rollout = result.get("omni_rollout")
            if omni_rollout is not None:
                chunk.omni_rollout = omni_rollout
            else:
                pass
            chunk.text_logprobs = result.get("text_logprobs")
            weight_version = result.get("weight_version")
            if weight_version is not None:
                chunk.weight_version = weight_version
            else:
                pass
            chunk.spec_tokens_details = result.get("spec_tokens_details")
            finish_reason = result.get("finish_reason")
            if finish_reason is not None:
                chunk.finish_reason = finish_reason
                chunk.model_finish_reason = result.get(
                    "model_finish_reason", finish_reason
                )
            else:
                pass
            chunk.media = result.get("media")
            chunk.stage_id = result.get("stage_id")
            chunk.stage_name = result.get("stage_name")
            modality = result.get("modality")
            if modality is not None:
                chunk.modality = modality
            else:
                pass
            language = result.get("language")
            if isinstance(language, str):
                chunk.language = language
            else:
                pass
            Client.set_audio_data(chunk, result)
            if result.get("image") is not None:
                chunk.image = result["image"]
                chunk.modality = "image"
            else:
                pass
            chunk.usage = Client.build_usage_info(result)
            diarization = result.get("diarization")
            chunk.diarization = (
                None
                if diarization is None
                else msgspec.convert(diarization, type=DiarizationResult)
            )
            n_best = result.get("n_best")
            chunk.n_best = (
                None
                if n_best is None
                else msgspec.convert(n_best, type=list[TranscriptHypothesis])
            )
            no_speech_prob = result.get("no_speech_prob")
            chunk.no_speech_prob = (
                no_speech_prob if isinstance(no_speech_prob, float) else None
            )
            language_probability = result.get("language_probability")
            chunk.language_probability = (
                language_probability
                if isinstance(language_probability, float)
                else None
            )
            return chunk
        else:
            pass
        if isinstance(result, str):
            chunk.text = result
            return chunk
        else:
            pass
        chunk.text = str(result)
        return chunk

    @staticmethod
    def default_stream_builder(request_id: str, msg: StreamMessage) -> GenerateChunk:
        chunk = GenerateChunk(request_id=request_id)
        chunk.stage_name = msg.stage_name or msg.from_stage
        chunk.stage_id = msg.stage_id
        if msg.modality:
            chunk.modality = msg.modality
        else:
            pass

        data = msg.chunk
        if isinstance(data, GenerateChunk):
            data.request_id = request_id
            if data.stage_name is None:
                data.stage_name = chunk.stage_name
            else:
                pass
            if data.stage_id is None:
                data.stage_id = chunk.stage_id
            else:
                pass
            if not data.modality and chunk.modality:
                data.modality = chunk.modality
            else:
                pass
            return data
        else:
            pass
        if isinstance(data, dict):
            if data.get("type") == "segment":
                return umm_segment_chunk(chunk, data)
            else:
                pass
            text = data.get("text")
            if isinstance(text, str):
                chunk.text = text
            else:
                pass
            token_ids = data.get("token_ids")
            if token_ids is not None:
                if not isinstance(token_ids, (list, tuple)):
                    token_ids = token_ids.tolist()
                else:
                    pass
                chunk.token_ids = list(token_ids)
            else:
                pass
            logprobs = data.get("logprobs")
            if logprobs is not None:
                chunk.logprobs = logprobs
            else:
                pass
            output_token_logprobs = data.get("output_token_logprobs")
            if output_token_logprobs is not None:
                chunk.output_token_logprobs = output_token_logprobs
            else:
                pass
            omni_rollout = data.get("omni_rollout")
            if omni_rollout is not None:
                chunk.omni_rollout = omni_rollout
            else:
                pass
            chunk.text_logprobs = data.get("text_logprobs")
            weight_version = data.get("weight_version")
            if weight_version is not None:
                chunk.weight_version = weight_version
            else:
                pass
            chunk.spec_tokens_details = data.get("spec_tokens_details")
            no_speech_prob = data.get("no_speech_prob")
            chunk.no_speech_prob = (
                no_speech_prob if isinstance(no_speech_prob, float) else None
            )
            language_probability = data.get("language_probability")
            chunk.language_probability = (
                language_probability
                if isinstance(language_probability, float)
                else None
            )
            finish_reason = data.get("finish_reason")
            if finish_reason is not None:
                chunk.finish_reason = finish_reason
                chunk.model_finish_reason = data.get(
                    "model_finish_reason", finish_reason
                )
            else:
                pass
            chunk.usage = Client.build_usage_info(data)
            stage_name = data.get("stage_name")
            if stage_name is not None:
                chunk.stage_name = stage_name
            else:
                pass
            stage_id = data.get("stage_id")
            if stage_id is not None:
                chunk.stage_id = stage_id
            else:
                pass
            modality = data.get("modality")
            if modality is not None:
                chunk.modality = modality
            else:
                pass
            Client.set_audio_data(chunk, data)
            return chunk
        else:
            pass
        if isinstance(data, str):
            chunk.text = data
            return chunk
        else:
            pass
        if isinstance(data, int):
            chunk.token_ids = [data]
            return chunk
        else:
            pass
        chunk.text = str(data)
        return chunk


def extract_inputs(request: GenerateRequest) -> object:
    choices = [
        request.prompt is not None,
        request.prompt_token_ids is not None,
        request.messages is not None,
    ]
    if sum(choices) != 1:
        raise ValueError(
            "GenerateRequest requires exactly one input: "
            "prompt, prompt_token_ids, or messages."
        )
    else:
        pass
    if request.multimodal_train_inputs is not None:
        if request.prompt_token_ids is None:
            raise ValueError(
                "multimodal_train_inputs requires prompt_token_ids "
                "(the processor-expanded input_ids)"
            )
        else:
            pass
        return {
            "input_ids": list(request.prompt_token_ids),
            "multimodal_train_inputs": request.multimodal_train_inputs,
        }
    else:
        pass
    if request.prompt is not None:
        return request.prompt
    else:
        pass
    if request.prompt_token_ids is not None:
        return list(request.prompt_token_ids)
    else:
        pass

    # Build messages list
    messages = [msg.to_dict() for msg in request.messages or []]

    # Check if we have audios, images, or videos in metadata
    audios = request.metadata.get("audios")
    images = request.metadata.get("images")
    videos = request.metadata.get("videos")
    video_options = {
        key: request.metadata[key]
        for key in (
            "video_fps",
            "video_max_frames",
            "video_min_pixels",
            "video_max_pixels",
            "video_total_pixels",
            "use_audio_in_video",
        )
        if request.metadata.get(key) is not None
    }

    # If we have any media or media options, return a dict with messages and them
    # Otherwise, return just the messages list (for backward compatibility)
    if audios or images or videos or video_options:
        result: dict[str, object] = {"messages": messages}
        if images:
            result["images"] = images
        else:
            pass
        if audios:
            result["audios"] = audios
        else:
            pass
        if videos:
            result["videos"] = videos
        else:
            pass
        result.update(video_options)
        return result
    else:
        pass
    return messages


def umm_segment_chunk(chunk: GenerateChunk, data: dict[str, object]) -> GenerateChunk:
    """Carry one streamed segment of an interleaved (UMM) request."""
    segment = UMMSegment.from_dict(data)
    return UMMGenerateChunk(
        request_id=chunk.request_id,
        index=segment.segment_index,
        text=segment.data if segment.kind == "text" else "",
        stage_id=chunk.stage_id,
        stage_name=chunk.stage_name,
        modality=segment.kind,
        segment=segment,
    )


def umm_result_chunk(request_id: str, result: dict[str, object]) -> GenerateChunk:
    """Validate the final result of an interleaved (UMM) request."""
    raw_segments = result.get("segments")
    execution_id = result.get("execution_id")
    if not isinstance(raw_segments, list) or not isinstance(execution_id, str):
        raise ValueError("Invalid UMM final result")
    else:
        pass
    segments = [UMMSegment.from_dict(item) for item in raw_segments]
    if any(
        segment.execution_id != execution_id or segment.segment_index != index
        for index, segment in enumerate(segments)
    ):
        raise ValueError("UMM final segments must be one ordered execution")
    else:
        pass
    finish_reason = result.get("finish_reason")
    return UMMGenerateChunk(
        request_id=request_id,
        text="".join(
            segment.data
            for segment in segments
            if segment.kind == "text" and isinstance(segment.data, str)
        ),
        finish_reason=finish_reason if isinstance(finish_reason, str) else "stop",
        model_finish_reason="",
        modality="mixed",
        segments=segments,
    )


def completed_segments(
    final: UMMGenerateChunk, streamed: list[UMMSegment] | None
) -> list[UMMSegment]:
    """The final segments with their data, taken from the stream when streamed."""
    segments = final.segments or []
    if all(segment.data is not None for segment in segments):
        return segments
    elif streamed is not None and [
        (segment.execution_id, segment.segment_index, segment.kind)
        for segment in streamed
    ] == [
        (segment.execution_id, segment.segment_index, segment.kind)
        for segment in segments
    ]:
        return streamed
    else:
        raise ValueError("Streamed UMM segments do not match the final result")


def build_params(request: GenerateRequest) -> dict[str, object]:
    params = request.sampling.to_dict()
    if request.max_tokens is not None:
        params["max_new_tokens"] = request.max_tokens
    else:
        pass
    params["stream"] = request.stream
    if request.stage_sampling:
        params["stage_sampling"] = {
            key: value.to_dict() for key, value in request.stage_sampling.items()
        }
    else:
        pass
    if request.stage_params:
        params["stage_params"] = request.stage_params
    else:
        pass
    if request.extra_params:
        params.update(request.extra_params)
    else:
        pass
    return params
