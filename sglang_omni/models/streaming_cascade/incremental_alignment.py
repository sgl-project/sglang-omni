# SPDX-License-Identifier: Apache-2.0
"""Commit stable word intervals from a growing sentence waveform."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from sglang_omni.models.streaming_cascade.alignment import AlignmentBoundary
from sglang_omni.models.streaming_cascade.base import SPEECH_SAMPLE_RATE_HZ

# An alignment near the open PCM edge can be a forced match to an incomplete word.
ALIGNMENT_FRAME_GUARD_SAMPLES = SPEECH_SAMPLE_RATE_HZ * 480 // 1000
ALIGNMENT_PROBE_STRIDE_SAMPLES = SPEECH_SAMPLE_RATE_HZ * 240 // 1000


@dataclass(frozen=True, slots=True)
class AlignedPCM:
    samples: np.ndarray
    boundaries: tuple[AlignmentBoundary, ...] = ()
    is_final: bool = False


async def incremental_alignment(
    audio: AsyncGenerator[np.ndarray, None],
    first_samples: np.ndarray,
    align: Callable[[np.ndarray], Awaitable[list[AlignmentBoundary]]],
    alignment_limit_samples: int,
) -> AsyncGenerator[AlignedPCM, None]:
    """Release timed PCM after two agreeing alignments and fail open without timings."""
    buffered: list[np.ndarray] = []
    previous_boundaries: dict[int, AlignmentBoundary] = {}
    received_samples = committed_samples = committed_chars = 0
    next_probe_samples = ALIGNMENT_FRAME_GUARD_SAMPLES
    samples: np.ndarray | None = first_samples
    reader = asyncio.create_task(anext(audio, None))
    try:
        while samples is not None:
            buffered.append(samples)
            received_samples += len(samples)
            if received_samples > alignment_limit_samples:
                break
            elif received_samples >= next_probe_samples:
                next_probe_samples = received_samples + ALIGNMENT_PROBE_STRIDE_SAMPLES
                waveform = np.concatenate(buffered)
                # Unspoken words can repeat the last end or clip to the prefix.
                prefix = await align(waveform)
                boundaries = [
                    boundary
                    for index, boundary in enumerate(prefix)
                    if boundary.audio_end_samples < received_samples
                    and (
                        index == 0
                        or boundary.audio_end_samples
                        > prefix[index - 1].audio_end_samples
                    )
                ]
                if not boundaries or any(
                    boundary.text_start_chars is None
                    or boundary.audio_start_samples is None
                    for boundary in boundaries
                    if boundary.text_end_chars > committed_chars
                ):
                    break
                else:
                    pass
                stable: list[AlignmentBoundary] = []
                for boundary in boundaries:
                    if boundary.text_end_chars <= committed_chars:
                        continue
                    elif (
                        boundary.text_start_chars < committed_chars
                        or boundary.audio_start_samples < committed_samples
                        or boundary.audio_end_samples
                        > received_samples - ALIGNMENT_FRAME_GUARD_SAMPLES
                        or previous_boundaries.get(boundary.text_end_chars) != boundary
                    ):
                        break
                    else:
                        stable.append(boundary)
                previous_boundaries = {
                    boundary.text_end_chars: boundary for boundary in boundaries
                }
                if stable:
                    last = stable[-1]
                    yield AlignedPCM(
                        waveform[committed_samples : last.audio_end_samples],
                        tuple(stable),
                    )
                    committed_chars = last.text_end_chars
                    committed_samples = last.audio_end_samples
                else:
                    pass
            else:
                pass
            samples = await reader
            if samples is not None:
                reader = asyncio.create_task(anext(audio, None))
            else:
                pass
        if samples is not None:
            for chunk in buffered:
                if committed_samples < len(chunk):
                    yield AlignedPCM(chunk[committed_samples:])
                else:
                    pass
                committed_samples = max(0, committed_samples - len(chunk))
            buffered.clear()
            while (remaining := await reader) is not None:
                reader = asyncio.create_task(anext(audio, None))
                yield AlignedPCM(remaining)
        elif received_samples > committed_samples:
            waveform = np.concatenate(buffered)
            final = await align(waveform)
            yield AlignedPCM(
                waveform[committed_samples:],
                tuple(
                    # The final fit can move a word across the committed cut.
                    # Publish only the suffix; never retime audio already sent.
                    boundary.model_copy(
                        update={
                            "text_start_chars": max(
                                boundary.text_start_chars, committed_chars
                            ),
                            "audio_start_samples": max(
                                boundary.audio_start_samples, committed_samples
                            ),
                        }
                    )
                    for boundary in final
                    if boundary.text_start_chars is not None
                    and boundary.audio_start_samples is not None
                    and boundary.text_end_chars > committed_chars
                    and boundary.audio_end_samples > committed_samples
                ),
                is_final=True,
            )
        else:
            pass
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
