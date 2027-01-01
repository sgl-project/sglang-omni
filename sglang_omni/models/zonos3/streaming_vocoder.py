# SPDX-License-Identifier: Apache-2.0
"""Streaming Zonos3 codec prefixes with stable iSTFT and resampling boundaries."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping

import torch

from sglang_omni.models.zonos3.batched_decode import Zonos3BatchedDecode
from sglang_omni.models.zonos3.components.codec import (
    CODEBOOK_COUNT,
    EXTERNAL_SAMPLES_PER_FRAME,
    SAMPLE_RATE_HZ,
    Zonos3CodecDecoder,
)
from sglang_omni.models.zonos3.components.codec_stream import Zonos3DecoderSlots
from sglang_omni.models.zonos3.request_builders import (
    TextTokenLogprob,
    Zonos3GenerationResult,
    result_metadata,
)
from sglang_omni.models.zonos3.stream_steps import (
    DecodeUrgency,
    Zonos3StreamState,
    decode_prefixes,
    extend_step,
    prefix_sample_ranges,
    step_urgency,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.streams import TEXT
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.streaming_vocoder import (
    StreamingVocoderBase,
    resolve_initial_codec_chunk_frames,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload

# note (zhaochenyang20): The model can sample end-of-audio at the first spoken frame, which leaves no frame (4 of about 560,000 SeedTTS EN requests on one H100; a seed that ends there does so streaming or not); the reference runtime keeps only the frames before the end, so such a request answers with one frame of silence, the shortest audio a stream can carry, instead of an error.
NO_SPEECH_SAMPLE_COUNT = EXTERNAL_SAMPLES_PER_FRAME
# Queued engine chunks ingested before the next decode step is ranked.
MAX_COALESCED_STREAM_CHUNKS = 256


class Zonos3StreamingVocoderScheduler(
    StreamingVocoderBase[Zonos3StreamState, list[tuple[int, int]] | None]
):
    """Decode causal prefixes while retaining the boundary affected by future frames."""

    can_batch_stream_chunks: bool = True
    stream_chunk_batch_max: int = MAX_COALESCED_STREAM_CHUNKS
    # The serving loop drains queued chunks first; has_ready_work then ranks one decode step.
    pump_on_chunk_batch: bool = False

    def __init__(
        self,
        decoder: Zonos3CodecDecoder,
        *,
        slots: Zonos3DecoderSlots | None,
        headroom_gain: float,
        initial_chunk_frames: int,
        steady_chunk_frames: int,
        max_step_streams: int,
        max_full_decode_batch: int,
    ) -> None:
        self.batched_decode = Zonos3BatchedDecode(
            decoder,
            headroom_gain=headroom_gain,
            slots=slots,
        )
        self.initial_chunk_frames = initial_chunk_frames
        self.steady_chunk_frames = steady_chunk_frames
        self.max_step_streams = max_step_streams
        batch_full = (
            max_full_decode_batch > 1
            and current_platform.is_cuda()
            and decoder.to_external_kernel.is_cuda
        )
        super().__init__(
            self.decode_full,
            sample_rate=SAMPLE_RATE_HZ,
            stream_source_hint="Zonos3",
            batch_compute_fn=self.decode_full_batch if batch_full else None,
            max_batch_size=max_full_decode_batch if batch_full else 1,
        )

    def decode_full(self, payload: StagePayload) -> StagePayload:
        """Non-streaming requests decode their whole result at once."""
        [result_payload] = self.decode_full_batch([payload])
        return result_payload

    def decode_full_batch(self, payloads: list[StagePayload]) -> list[StagePayload]:
        """Whole results queued together share the codec trunk passes of their length groups."""
        results = [payload.data for payload in payloads]
        assert all(isinstance(result, Zonos3GenerationResult) for result in results)
        prefixes = [result.codes for result in results if result.codes.shape[1]]
        waveforms = []
        if prefixes:
            waveforms = self.batched_decode.decode_waveforms(
                prefixes,
                [
                    (0, codes.shape[1] * EXTERNAL_SAMPLES_PER_FRAME)
                    for codes in prefixes
                ],
                decoder_streams=[None] * len(prefixes),
            )
        else:
            pass
        assert len(waveforms) == len(prefixes)
        audio = iter(waveforms)
        outputs = []
        for payload, result in zip(payloads, results, strict=True):
            metadata: dict[
                str,
                bytes | list[int] | str | int | dict[str, int] | list[TextTokenLogprob],
            ] = {**result_metadata(result)}
            if result.codes.shape[1]:
                waveform = next(audio)
            elif result.text is None:
                waveform = torch.zeros(NO_SPEECH_SAMPLE_COUNT)
            else:
                waveform = None
            if waveform is not None:
                metadata.update(
                    audio_waveform_payload(waveform, sample_rate=SAMPLE_RATE_HZ)
                )
            else:
                pass
            outputs.append(
                StagePayload(
                    request_id=payload.request_id,
                    request=payload.request,
                    data=metadata,
                )
            )
        return outputs

    def create_stream_state(self, request_id: str) -> Zonos3StreamState:
        """The base keys the state by request_id."""
        return Zonos3StreamState()

    def latch_stream_contract(
        self,
        request_id: str,
        state: Zonos3StreamState,
        source: StagePayload | Mapping[str, object],
        *,
        origin: str,
    ) -> None:
        """The first payload or chunk fixes the request's initial chunk size."""
        if state.initial_chunk_frames is not None:
            return
        elif isinstance(source, StagePayload):
            request_params = source.request.params
        else:
            request_params = source
        state.initial_chunk_frames = (
            resolve_initial_codec_chunk_frames(
                request_params,
                steady_chunk_frames=self.steady_chunk_frames,
                default_frames=self.initial_chunk_frames,
            )
            or self.steady_chunk_frames
        )

    def ingest_stream_item(
        self, request_id: str, item: StreamItem
    ) -> Zonos3StreamState | None:
        """Generated text goes on to the client as it arrives, ahead of the audio decoded after it; codes join the stream state."""
        metadata = item.metadata
        if (
            not isinstance(metadata, dict)
            or metadata.get("modality") != TEXT
            or "text" not in metadata
        ):
            # Codes, and a session's text chunks, which the base relays with their session controls.
            return super().ingest_stream_item(request_id, item)
        elif (
            self.is_aborted(request_id)
            or request_id in self.completed_stream_request_ids
        ):
            return None
        else:
            # The stream state is left to the codes or the result, which latch its chunk contract.
            self.outbox.put(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data={"text": metadata["text"], "modality": TEXT},
                    metadata={"modality": TEXT},
                )
            )
            return None

    def validate_chunk(
        self, request_id: str, state: Zonos3StreamState, codes: torch.Tensor
    ) -> torch.Tensor:
        """The engine's stream output builder emits clamped [codebooks, frames] codes."""
        assert codes.dim() == 2 and codes.shape[0] == CODEBOOK_COUNT, codes.shape
        return codes

    def ingest(
        self, request_id: str, state: Zonos3StreamState, codes: torch.Tensor
    ) -> None:
        state.code_chunks.append(codes)
        state.frame_count += codes.shape[1]

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage] | None:
        """The final decode runs on the serving loop, which first ingests queued chunks so they can join it."""
        state = self.get_or_create_stream_state(request_id)
        if state is None:
            return []
        else:
            state.is_finished = True
            return None

    def has_ready_work(self) -> bool:
        with self.state_lock:
            return any(
                state.is_finished for state in self.stream_states.values()
            ) or bool(self.streaming_participants(time.monotonic()))

    def run_non_streaming_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        """A whole-result decode is followed by one ready step when a stream waits for its first audio or runs dry within PLAYBACK_DECODE_HORIZON_SECONDS."""
        super().run_non_streaming_batch(batch, loop)
        with self.state_lock:
            now_seconds = time.monotonic()
            # note (zhaochenyang20): The serving loop drains its inbox before a ready step, and queued non-streaming requests kept it full: at 48 non-streaming plus 16 streaming SeedTTS EN clients on one H100 no stream finished for 115 s; with this step streams finished at 11.4 requests per second at the same total throughput. A finished stream with audio buffered still waits for an empty inbox.
            is_stream_waiting = any(
                step_urgency(state, now_seconds)[0] != DecodeUrgency.BUFFERED
                for state in self.stream_states.values()
                if state.is_finished
            ) or bool(self.streaming_participants(time.monotonic()))
        if is_stream_waiting:
            self.run_ready_step()
        else:
            pass

    def select_step_participants(self) -> list[tuple[str, Zonos3StreamState]]:
        """A final lead owns the flush. Companions remain eligible to retry if that flush fails."""
        now_seconds = time.monotonic()
        finished_streams = [
            (request_id, state)
            for request_id, state in self.stream_states.items()
            if state.is_finished
        ]
        final_lead = min(
            finished_streams,
            key=lambda finished_stream: step_urgency(finished_stream[1], now_seconds),
            default=None,
        )
        streaming_participants = self.streaming_participants(time.monotonic())
        # note (zhaochenyang20): A first chunk that rode along a long final decode waited 93 ms on average in the vocoder; ranking finals that are neither due nor unplayed behind ready streams brought SeedTTS EN first audio from 0.294 s to 0.277 s and throughput from 22.6 to 23.5 requests per second at concurrency 16 on one H100 (4 interleaved runs each).
        if final_lead is not None and (
            not streaming_participants
            or step_urgency(final_lead[1], now_seconds)
            <= step_urgency(streaming_participants[0][1], now_seconds)
        ):
            return [final_lead]
        else:
            pass
        # note (zhaochenyang20): A playing stream may become due while comparing final and streaming leads, so dispatch samples the clock again.
        now_seconds = time.monotonic()
        live = self.streaming_participants(now_seconds)
        slots = self.batched_decode.slots
        if (
            slots is None
            or final_lead is None
            or len(live) + 1 != self.max_step_streams
            or len(live) in slots.schedule.row_buckets
            or step_urgency(final_lead[1], now_seconds)[0] != DecodeUrgency.BUFFERED
        ):
            return live
        else:
            pass
        # note (XXXXRT666): Only a fully slotted step has a spare graph row. Count the held boundary so the final fits even the smallest synthesis window.
        free_slots = len(slots.schedule.free_slots)
        for _, state in live:
            if state.decoder_stream is None:
                if state.emitted_sample_count or not free_slots:
                    return live
                else:
                    free_slots -= 1
            elif state.decoder_stream.pushed_frame_count == state.frame_count:
                # A retry can reuse spectra without occupying a trunk row.
                return live
            else:
                pass
        max_samples = slots.schedule.pass_frame_buckets[0] * EXTERNAL_SAMPLES_PER_FRAME
        short_finals = {}
        for request_id, state in finished_streams:
            if state.decoder_stream is None or request_id in self.session_appends:
                continue
            else:
                result = self.stream_payloads[request_id].data
            final_samples = result.codes.shape[1] * EXTERNAL_SAMPLES_PER_FRAME
            if 0 < final_samples - state.emitted_sample_count <= max_samples:
                short_finals[request_id] = state
            else:
                pass
        step = extend_step(
            live,
            short_finals,
            self.session_appends,
            include_finished=True,
            now_seconds=now_seconds,
            max_step_streams=self.max_step_streams,
            steady_chunk_frames=self.steady_chunk_frames,
        )
        # A final must lead the flush. Its buffered priority lets all live rows join first.
        return step[len(live) :] or live

    def streaming_participants(
        self, now_seconds: float
    ) -> list[tuple[str, Zonos3StreamState]]:
        """A streaming step decodes only unfinished streams; a finished one waits for its final decode."""
        return extend_step(
            [],
            self.stream_states,
            self.session_appends,
            include_finished=False,
            now_seconds=now_seconds,
            max_step_streams=self.max_step_streams,
            steady_chunk_frames=self.steady_chunk_frames,
        )

    def stream_payload(
        self, request_id: str, waveform: torch.Tensor
    ) -> dict[str, bytes | list[int] | str | int]:
        """Each emitted chunk extends its stream's playback deadline by its duration."""
        payload = super().stream_payload(request_id, waveform)
        state = self.stream_states[request_id]
        now_seconds = time.monotonic()
        state.playback_deadline_seconds = (
            max(state.playback_deadline_seconds or now_seconds, now_seconds)
            + waveform.numel() / SAMPLE_RATE_HZ
        )
        return payload

    def build_step_plan(
        self, participants: list[tuple[str, Zonos3StreamState]]
    ) -> list[tuple[int, int]] | None:
        """A final lead must resolve the full payload before planning the companion windows."""
        if participants[0][1].is_finished:
            return None
        else:
            return prefix_sample_ranges(participants, [])

    def run_step(
        self,
        participants: list[tuple[str, Zonos3StreamState]],
        plan: list[tuple[int, int]] | None,
    ) -> dict[str, torch.Tensor]:
        if plan is None:
            [(request_id, _)] = participants
            self.complete_stream_request(request_id, self.finish_stream(request_id))
            return {}
        else:
            sample_ranges = plan
        waveforms = decode_prefixes(
            self.batched_decode, participants, [], sample_ranges
        )
        for (_, state), (_, stop_sample) in zip(
            participants, sample_ranges, strict=True
        ):
            state.emitted_sample_count = stop_sample
        return {
            request_id: waveform
            for (request_id, _), waveform in zip(participants, waveforms, strict=True)
        }

    def release_stream_resources(
        self, request_id: str, state: Zonos3StreamState
    ) -> None:
        """A completed or aborted stream frees its slot; its last decode has finished on the device."""
        if state.decoder_stream is None:
            pass
        else:
            assert self.batched_decode.slots is not None
            self.batched_decode.slots.release(state.decoder_stream)
            state.decoder_stream = None

    def decode_delta(
        self, request_id: str, state: Zonos3StreamState, *, is_final: bool
    ) -> torch.Tensor | None:
        """The final decode flushes the held-back boundary from the finished result's codes; ready and finished streams join it, and earlier decodes run in run_step."""
        assert is_final
        result = self.stream_payloads[request_id].data
        assert isinstance(result, Zonos3GenerationResult)
        final_sample_count = result.codes.shape[1] * EXTERNAL_SAMPLES_PER_FRAME
        assert final_sample_count >= state.emitted_sample_count
        if final_sample_count == 0 and result.text is not None:
            # A request that generated only text streamed it already and has no waveform.
            return None
        elif final_sample_count == 0:
            return torch.zeros(NO_SPEECH_SAMPLE_COUNT)
        elif final_sample_count == state.emitted_sample_count:
            return None
        else:
            pass
        # note (zhaochenyang20): Only the lead aborts on failure. Ranking before grouping final payloads keeps later finishes from displacing a due stream.
        companions = extend_step(
            [(request_id, state)],
            self.stream_states,
            self.session_appends,
            include_finished=True,
            now_seconds=time.monotonic(),
            max_step_streams=self.max_step_streams,
            steady_chunk_frames=self.steady_chunk_frames,
        )[1:]
        participants = [(request_id, state)]
        final_codes = [result.codes]
        streaming_companions: list[tuple[str, Zonos3StreamState]] = []
        for companion_request_id, companion_state in companions:
            if companion_state.is_finished:
                companion_result = self.stream_payloads[companion_request_id].data
                assert isinstance(companion_result, Zonos3GenerationResult)
                participants.append((companion_request_id, companion_state))
                final_codes.append(companion_result.codes)
            else:
                streaming_companions.append((companion_request_id, companion_state))
        participants.extend(streaming_companions)
        sample_ranges = prefix_sample_ranges(participants, final_codes)
        waveform, *companion_waveforms = decode_prefixes(
            self.batched_decode, participants, final_codes, sample_ranges
        )
        state.emitted_sample_count = sample_ranges[0][1]
        for (
            (companion_request_id, companion_state),
            (_, companion_stop_sample),
            companion_waveform,
        ) in zip(participants[1:], sample_ranges[1:], companion_waveforms, strict=True):
            companion_state.emitted_sample_count = companion_stop_sample
            self.mark_stream_emitted(companion_request_id)
            if companion_state.is_finished:
                self.complete_stream_request(
                    companion_request_id,
                    [
                        self.stream_chunk_message(
                            companion_request_id, companion_waveform
                        ),
                        *self.terminal_messages(
                            companion_request_id,
                            self.stream_payloads[companion_request_id],
                            companion_state,
                        ),
                    ],
                )
            else:
                self.outbox.put(
                    self.stream_chunk_message(companion_request_id, companion_waveform)
                )
        return waveform

    def final_result_data(
        self, request_id: str, payload: StagePayload, state: Zonos3StreamState
    ) -> dict[str, str | int | dict[str, int] | list[TextTokenLogprob]]:
        result = payload.data
        assert isinstance(result, Zonos3GenerationResult)
        return result_metadata(result)
