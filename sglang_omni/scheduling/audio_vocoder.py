# SPDX-License-Identifier: Apache-2.0
"""Shared scheduling for streaming windows and padded codec batches."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.audio_stream import (
    AudioCodec,
    FinalAudioData,
    StreamVocoderState,
    WindowDecoder,
    build_stream_vocoder_chunk,
    flush_stream_vocoder_chunk,
    resolve_stream_overlap_tokens,
)
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler


@dataclass(kw_only=True)
class CodecPassPlan:
    """One replay shape and the unpadded frames each stream contributes to it."""

    padded_row_count: int
    padded_frame_count: int
    first_frame: int
    stream_indices: list[int]
    frame_counts: list[int]


class CodecSlotSchedule:
    """Own the stream slots and partition ragged codec inputs into fixed-shape passes.

    The scratch slot absorbs unused rows and is never handed to a stream. Stateless padding of shared histories is enabled only for codecs that opt into shared state.
    """

    def __init__(
        self,
        *,
        stream_slots: int,
        row_buckets: tuple[int, ...],
        pass_frame_buckets: tuple[int, ...],
        use_shared_codec_state: bool,
    ) -> None:
        for buckets in (row_buckets, pass_frame_buckets):
            if not buckets or buckets[0] < 1 or tuple(sorted(buckets)) != buckets:
                raise ValueError(
                    "Codec row and frame buckets must be positive and sorted"
                )
            else:
                pass
        self.row_buckets: tuple[int, ...] = row_buckets
        self.pass_frame_buckets: tuple[int, ...] = pass_frame_buckets
        self.scratch_slot: int = stream_slots
        self.history_pad_slot: int | None = (
            self.scratch_slot if use_shared_codec_state else None
        )
        self.free_slots: list[int] = list(reversed(range(stream_slots)))
        self.free_slots_lock: threading.Lock = threading.Lock()

    def acquire(self) -> int | None:
        """Return a free slot immediately, or None if all slots are in use."""
        with self.free_slots_lock:
            if self.free_slots:
                return self.free_slots.pop()
            else:
                return None

    def release(self, slot: int) -> None:
        with self.free_slots_lock:
            assert 0 <= slot < self.scratch_slot and slot not in self.free_slots, slot
            self.free_slots.append(slot)

    def plan_passes(self, frame_counts: list[int]) -> Iterator[CodecPassPlan]:
        """Give every nonempty stream one turn in input order before advancing any stream again."""
        max_rows = self.row_buckets[-1]
        max_frames = self.pass_frame_buckets[-1]
        # note (zhaochenyang20): Every continuing stream consumed the largest frame bucket on each prior turn, so all share the same offset.
        for first_frame in range(0, max(frame_counts, default=0), max_frames):
            pending_indices = [
                stream_index
                for stream_index, frame_count in enumerate(frame_counts)
                if first_frame < frame_count
            ]
            for first_row in range(0, len(pending_indices), max_rows):
                stream_indices = pending_indices[first_row : first_row + max_rows]
                pass_frame_counts = [
                    min(frame_counts[stream_index] - first_frame, max_frames)
                    for stream_index in stream_indices
                ]
                yield CodecPassPlan(
                    padded_row_count=self.row_buckets[
                        bisect_left(self.row_buckets, len(stream_indices))
                    ],
                    padded_frame_count=self.pass_frame_buckets[
                        bisect_left(self.pass_frame_buckets, max(pass_frame_counts))
                    ],
                    first_frame=first_frame,
                    stream_indices=stream_indices,
                    frame_counts=pass_frame_counts,
                )


def group_codec_rows(
    frame_counts: list[int], *, max_padding_frames: int
) -> list[list[int]]:
    """Group codec rows by frame count without exceeding the padding budget."""
    groups: list[list[int]] = []
    for index in sorted(range(len(frame_counts)), key=frame_counts.__getitem__):
        if (
            groups
            and frame_counts[index] - frame_counts[groups[-1][0]] <= max_padding_frames
        ):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def stack_padded_codec_frames(
    frame_tensors: list[torch.Tensor], *, padded_frame_count: int
) -> torch.Tensor:
    """Right-pad the frame axis of codes or spectra without changing devices or row order."""
    return torch.stack(
        [
            torch.nn.functional.pad(
                frames, (0, padded_frame_count - frames.shape[-1]), value=0
            )
            for frames in frame_tensors
        ]
    )


@dataclass(kw_only=True)
class CodecSynthesisRows:
    separate_rows: list[int]
    shared_rows: list[int]


def plan_codec_synthesis(
    rows: list[int] | range,
    frame_counts: list[int],
    *,
    final_rows: range | set[int],
    padded_frame_count: int,
) -> CodecSynthesisRows:
    """Separate short final rows whose last sample would otherwise see padding during synthesis."""
    separate_rows: list[int] = []
    shared_rows: list[int] = []
    for row in rows:
        if row in final_rows and frame_counts[row] < padded_frame_count:
            separate_rows.append(row)
        else:
            shared_rows.append(row)
    return CodecSynthesisRows(separate_rows=separate_rows, shared_rows=shared_rows)


class StreamingVocoderScheduler(StreamingSimpleScheduler, ABC):
    """Schedule codec windows while model subclasses provide final frame payloads."""

    def __init__(
        self,
        codec: AudioCodec,
        *,
        device: str,
        stream_stride: int,
        stream_followup_stride: int,
        stream_overlap_tokens: int | None,
        stream_crossfade_samples: int,
        max_batch_size: int,
        max_batch_wait_ms: int,
        decode_window: WindowDecoder | None,
    ) -> None:
        if stream_stride <= 0 or stream_followup_stride <= 0 or max_batch_size <= 0:
            raise ValueError(
                "stream_stride, stream_followup_stride, and max_batch_size must be > 0"
            )
        else:
            pass
        if stream_crossfade_samples < 0 or max_batch_wait_ms < 0:
            raise ValueError(
                "stream_crossfade_samples and max_batch_wait_ms must be >= 0"
            )
        else:
            pass

        self.codec: AudioCodec = codec
        self.device: torch.device = torch.device(device)
        self.stream_stride: int = stream_stride
        self.stream_followup_stride: int = stream_followup_stride
        self.stream_overlap_tokens: int = resolve_stream_overlap_tokens(
            codec, stream_overlap_tokens
        )
        self.stream_crossfade_samples: int = stream_crossfade_samples
        self.decode_window: WindowDecoder | None = decode_window
        self.stream_states: dict[str, StreamVocoderState] = {}

        super().__init__(
            self.vocode_payload,
            batch_compute_fn=self.vocode_payloads,
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
        )
        self.payloads: dict[str, StagePayload] = self.stream_payloads

    def is_streaming_payload(self, payload: StagePayload) -> bool:
        return bool(payload.request.params.get("stream"))

    def on_streaming_new_request(self, request_id: str, payload: StagePayload) -> None:
        """The scheduler supplies payload; codec state needs only the request id."""
        self.stream_states.setdefault(request_id, StreamVocoderState())

    def on_stream_chunk(
        self, request_id: str, chunk: StreamItem
    ) -> list[OutgoingMessage]:
        stream_state = self.stream_states.setdefault(request_id, StreamVocoderState())
        frame_codes = chunk.data
        if not isinstance(frame_codes, torch.Tensor):
            raise TypeError(
                f"Codec stream chunk for {request_id!r} must carry a torch.Tensor, "
                f"got {type(frame_codes).__name__}"
            )
        else:
            pass
        audio_chunk = build_stream_vocoder_chunk(
            stream_state,
            frame_codes,
            codec=self.codec,
            device=self.device,
            stream_stride=self.stream_stride,
            stream_followup_stride=self.stream_followup_stride,
            stream_overlap_tokens=self.stream_overlap_tokens,
            stream_crossfade_samples=self.stream_crossfade_samples,
            decode_window=self.decode_window,
        )
        if audio_chunk is None:
            return []
        else:
            pass
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=audio_chunk,
                metadata={"modality": "audio"},
            )
        ]

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage]:
        stream_state = self.stream_states.get(request_id)
        if stream_state is None:
            return []
        else:
            pass

        had_streamed_audio = stream_state.last_vocode_tokens > 0
        audio_chunk = flush_stream_vocoder_chunk(
            stream_state,
            codec=self.codec,
            device=self.device,
            stream_overlap_tokens=self.stream_overlap_tokens,
            stream_crossfade_samples=self.stream_crossfade_samples,
            decode_window=self.flush_decode_window(stream_state),
        )
        messages: list[OutgoingMessage] = []
        if audio_chunk is not None:
            messages.append(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data=audio_chunk,
                    metadata={"modality": "audio"},
                )
            )
        else:
            pass

        payload = self.payloads[request_id]
        if audio_chunk is None and not had_streamed_audio:
            result = self.vocode_payload(payload)
            messages.append(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data={
                        field_name: field_value
                        for field_name, field_value in result.data.items()
                        if field_name
                        in {
                            "audio_data",
                            "audio_waveform",
                            "audio_waveform_shape",
                            "audio_waveform_dtype",
                            "sample_rate",
                            "modality",
                        }
                    },
                    metadata={"modality": "audio"},
                )
            )
        else:
            pass

        messages.append(
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data=StagePayload(
                    request_id=payload.request_id,
                    request=payload.request,
                    data=self.final_result_data(payload),
                ),
            )
        )
        return messages

    def flush_decode_window(
        self, stream_state: StreamVocoderState
    ) -> WindowDecoder | None:
        """The decoder for the request's final window; models may bind it to the
        window the state describes."""
        return self.decode_window

    def clear_stream_state(self, request_id: str) -> None:
        self.stream_states.pop(request_id, None)

    def vocode_payload(self, payload: StagePayload) -> StagePayload:
        return self.vocode_payloads([payload])[0]

    def decode_codebook_codes(
        self, codebook_codes: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        code_batches = [frame_codes.to(self.device) for frame_codes in codebook_codes]
        frame_counts = [int(frame_codes.shape[-1]) for frame_codes in code_batches]
        batched_codebook_codes = stack_padded_codec_frames(
            code_batches, padded_frame_count=max(frame_counts)
        )

        with torch.no_grad():
            batched_audio = (
                self.codec.from_indices
                if self.decode_window is None
                else self.decode_window
            )(batched_codebook_codes)

        samples_per_frame = int(self.codec.frame_length)
        return [
            batched_audio[request_index, 0, : frame_count * samples_per_frame]
            .float()
            .cpu()
            for request_index, frame_count in enumerate(frame_counts)
        ]

    @abstractmethod
    def validate_non_streaming_payload(self, payload: StagePayload) -> None:
        """Validate the model's completed frame payload."""

    @abstractmethod
    def final_result_data(self, payload: StagePayload) -> FinalAudioData:
        """Build the model's final usage and finish metadata."""

    @abstractmethod
    def vocode_payloads(self, payloads: list[StagePayload]) -> list[StagePayload]:
        """Decode completed frame payloads in their original request order."""
