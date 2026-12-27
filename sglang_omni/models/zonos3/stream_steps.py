# SPDX-License-Identifier: Apache-2.0
"""Zonos3 stream state, playback priorities and causal prefix preparation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum

import torch

from sglang_omni.models.zonos3.batched_decode import (
    MAX_STEP_PADDING_FRAMES,
    Zonos3BatchedDecode,
)
from sglang_omni.models.zonos3.components.codec import (
    BOUNDARY_HOLDBACK_FRAMES,
    EXTERNAL_SAMPLES_PER_FRAME,
    SAMPLE_RATE_HZ,
)
from sglang_omni.models.zonos3.components.codec_stream import Zonos3DecoderStream
from sglang_omni.proto.session import SessionOperation
from sglang_omni.scheduling.audio_stream import (
    plan_codec_sample_ranges,
    stable_codec_sample_count,
)
from sglang_omni.scheduling.audio_vocoder import group_codec_rows

# note (zhaochenyang20): A second batch lets first chunks and finished streams share a step with longer prefixes; with final decodes moved onto the serving loop so queued chunks join them, SeedTTS EN first audio fell from 0.50 s to 0.43 s at the same C50 and throughput on one H100.
MAX_STEP_LENGTH_GROUPS = 2
# note (zhaochenyang20): A playing stream is decoded only once its buffered audio runs out within this long, so each decode of its whole prefix carries more frames; 0.4 s is the old urgency margin of a 6-frame chunk, and 0.8 s was no better on SeedTTS EN.
PLAYBACK_DECODE_HORIZON_SECONDS = 0.4
# note (XXXXRT666): On H200 a second chunk could buffer six seconds of audio, leaving the final behind new streams for five seconds. Give the final a turn after 2.4 s of playback while still serving streams running dry first.
FINAL_PLAYBACK_AGE_SECONDS = 2.4


@dataclass(kw_only=True)
class Zonos3StreamState:
    """Buffered codes [codebooks, frames] and cumulative frame and sample counts for one request."""

    code_chunks: list[torch.Tensor] = field(default_factory=list)
    frame_count: int = 0
    emitted_sample_count: int = 0
    initial_chunk_frames: int | None = None
    playback_deadline_seconds: float | None = None
    # The finished result arrived; its final decode waits for a serving-loop step.
    is_finished: bool = False
    # Taken at the stream's first decode when a slot is free; the stream then decodes only its new frames.
    decoder_stream: Zonos3DecoderStream | None = None

    def commit_samples(self, stop_sample: int) -> None:
        """Keep codes until this row commits, since an earlier companion can fail after decoding."""
        self.emitted_sample_count = stop_sample
        if self.decoder_stream is not None:
            self.code_chunks.clear()
        else:
            pass


class DecodeUrgency(IntEnum):
    """Serve streams running dry, aged finals, first audio, then buffered streams."""

    DUE = 0
    AGED_FINAL = 1
    UNPLAYED = 2
    BUFFERED = 3


def step_urgency(
    state: Zonos3StreamState, now_seconds: float
) -> tuple[DecodeUrgency, float]:
    """Order aged finals by playback start and other playing streams by deadline."""
    if state.playback_deadline_seconds is None:
        return (DecodeUrgency.UNPLAYED, 0.0)
    elif (
        state.playback_deadline_seconds <= now_seconds + PLAYBACK_DECODE_HORIZON_SECONDS
    ):
        return (DecodeUrgency.DUE, state.playback_deadline_seconds)
    elif state.is_finished:
        playback_start = (
            state.playback_deadline_seconds
            - state.emitted_sample_count / SAMPLE_RATE_HZ
        )
        if now_seconds - playback_start >= FINAL_PLAYBACK_AGE_SECONDS:
            return (DecodeUrgency.AGED_FINAL, playback_start)
        else:
            pass
    else:
        pass
    return (DecodeUrgency.BUFFERED, state.playback_deadline_seconds)


def is_chunk_ready(state: Zonos3StreamState, *, steady_chunk_frames: int) -> bool:
    """Whether the stream's unsent stable audio fills its next chunk: the initial chunk first, then steady ones."""
    assert state.initial_chunk_frames is not None
    if state.emitted_sample_count == 0:
        chunk_frames = state.initial_chunk_frames
    else:
        chunk_frames = steady_chunk_frames
    stable_samples = stable_codec_sample_count(
        state.frame_count,
        boundary_holdback_frames=BOUNDARY_HOLDBACK_FRAMES,
        samples_per_frame=EXTERNAL_SAMPLES_PER_FRAME,
    )
    return (
        stable_samples - state.emitted_sample_count
        >= chunk_frames * EXTERNAL_SAMPLES_PER_FRAME
    )


def extend_step(
    participants: list[tuple[str, Zonos3StreamState]],
    stream_states: Mapping[str, Zonos3StreamState],
    session_appends: Mapping[str, SessionOperation],
    *,
    include_finished: bool,
    now_seconds: float,
    max_step_streams: int,
    steady_chunk_frames: int,
) -> list[tuple[str, Zonos3StreamState]]:
    """Add streams in step_urgency order, up to max_step_streams prefixes in at most MAX_STEP_LENGTH_GROUPS length groups.

    A ready stream joins once it is due or has not played; a finished stream joins only when include_finished and no session append is pending.
    """
    participant_request_ids = {request_id for request_id, _ in participants}
    candidates = sorted(
        (
            (request_id, state)
            for request_id, state in stream_states.items()
            if request_id not in participant_request_ids
            and (
                (
                    not state.is_finished
                    and is_chunk_ready(state, steady_chunk_frames=steady_chunk_frames)
                    and step_urgency(state, now_seconds)[0] != DecodeUrgency.BUFFERED
                )
                or (
                    include_finished
                    and state.is_finished
                    and state.frame_count > 0
                    and request_id not in session_appends
                )
            )
        ),
        key=lambda candidate: step_urgency(candidate[1], now_seconds),
    )
    step = list(participants)
    for request_id, state in candidates:
        if (
            len(step) < max_step_streams
            and len(
                group_codec_rows(
                    [participant_state.frame_count for _, participant_state in step]
                    + [state.frame_count],
                    max_padding_frames=MAX_STEP_PADDING_FRAMES,
                )
            )
            <= MAX_STEP_LENGTH_GROUPS
        ):
            step.append((request_id, state))
        else:
            pass
    return step


def prefix_sample_ranges(
    participants: list[tuple[str, Zonos3StreamState]],
    final_codes: list[torch.Tensor],
) -> list[tuple[int, int]]:
    """The first rows correspond to final_codes in order. Their delayed codebooks can extend beyond the buffered prefix."""
    assert len(final_codes) <= len(participants)
    frame_counts = [state.frame_count for _, state in participants]
    for row, codes in enumerate(final_codes):
        frame_counts[row] = codes.shape[1]
    return plan_codec_sample_ranges(
        [state.emitted_sample_count for _, state in participants],
        frame_counts,
        exact_prefix_count=len(final_codes),
        boundary_holdback_frames=BOUNDARY_HOLDBACK_FRAMES,
        samples_per_frame=EXTERNAL_SAMPLES_PER_FRAME,
    )


def decode_prefixes(
    batched_decode: Zonos3BatchedDecode,
    participants: list[tuple[str, Zonos3StreamState]],
    final_codes: list[torch.Tensor],
    sample_ranges: list[tuple[int, int]],
) -> list[torch.Tensor]:
    """Decode final codes before live prefixes, acquiring slots only for new continuing streams."""
    assert len(final_codes) <= len(participants)
    # note (zhaochenyang20): The final payload can include delayed codebooks missing from the buffered prefix.
    prefixes = list(final_codes)
    prefix_start_frames = [0] * len(final_codes)
    for _, state in participants[len(final_codes) :]:
        prefix = torch.cat(state.code_chunks, dim=1)
        state.code_chunks = [prefix]
        prefixes.append(prefix)
        prefix_start_frames.append(state.frame_count - prefix.shape[1])

    slots = batched_decode.slots
    decoder_streams: list[Zonos3DecoderStream | None] = []
    for _, state in participants:
        if (
            slots is not None
            and state.decoder_stream is None
            and state.emitted_sample_count == 0
            and not state.is_finished
        ):
            with batched_decode.decode_lock, batched_decode.stream_context():
                state.decoder_stream = slots.acquire()
        else:
            pass
        decoder_streams.append(state.decoder_stream)
    return batched_decode.decode_waveforms(
        prefixes,
        sample_ranges,
        decoder_streams=decoder_streams,
        prefix_start_frames=prefix_start_frames,
    )
