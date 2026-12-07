# SPDX-License-Identifier: Apache-2.0
"""Commit stable word intervals from a growing sentence waveform."""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sglang_omni.models.streaming_cascade.alignment import AlignmentBoundary
from sglang_omni.models.streaming_cascade.base import SPEECH_SAMPLE_RATE_HZ

# An alignment near the open PCM edge can be a forced match to an incomplete word.
ALIGNMENT_FRAME_GUARD_SAMPLES = SPEECH_SAMPLE_RATE_HZ * 480 // 1000
ALIGNMENT_PROBE_STRIDE_SAMPLES = SPEECH_SAMPLE_RATE_HZ * 240 // 1000


class AlignPCM(Protocol):
    async def __call__(
        self, samples: np.ndarray, *, is_final: bool
    ) -> list[AlignmentBoundary]: ...


@dataclass(frozen=True, slots=True)
class AlignedPCM:
    samples: np.ndarray
    boundaries: tuple[AlignmentBoundary, ...] = ()
    is_final: bool = False


async def incremental_alignment(
    audio: AsyncGenerator[np.ndarray, None],
    first_samples: np.ndarray,
    align: AlignPCM,
    alignment_limit_samples: int,
) -> AsyncGenerator[AlignedPCM, None]:
    """Release an eligible prefix only after two agreeing alignments."""
    buffered: list[np.ndarray] = []
    previous_boundaries: dict[int, AlignmentBoundary] = {}
    received_samples = committed_samples = committed_chars = 0
    next_probe_samples = ALIGNMENT_FRAME_GUARD_SAMPLES
    samples: np.ndarray | None = first_samples
    reader = asyncio.create_task(anext(audio, None))
    try:
        while samples is not None:
            received_samples += len(samples)
            if received_samples > alignment_limit_samples:
                if buffered:
                    yield AlignedPCM(np.concatenate(buffered)[committed_samples:])
                    buffered.clear()
                else:
                    pass
                yield AlignedPCM(samples)
                while (remaining := await reader) is not None:
                    reader = asyncio.create_task(anext(audio, None))
                    yield AlignedPCM(remaining)
                return
            else:
                pass
            buffered.append(samples)
            if received_samples >= next_probe_samples:
                next_probe_samples = received_samples + ALIGNMENT_PROBE_STRIDE_SAMPLES
                waveform = np.concatenate(buffered)
                boundaries = await align(waveform, is_final=False)
                stable: list[AlignmentBoundary] = []
                for boundary in boundaries:
                    if boundary.text_end_chars <= committed_chars:
                        continue
                    elif (
                        boundary.text_start_chars is None
                        or boundary.audio_start_samples is None
                        or boundary.text_start_chars < committed_chars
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
        if received_samples > committed_samples:
            waveform = np.concatenate(buffered)
            final = await align(waveform, is_final=True)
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
