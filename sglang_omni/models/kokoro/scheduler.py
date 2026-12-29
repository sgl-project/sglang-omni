# SPDX-License-Identifier: Apache-2.0
"""Kokoro request scheduling and segment delivery."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import torch

from sglang_omni.models.kokoro.config import DEFAULT_VOICE
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.serve.protocol import TTS_SPEED_MAX, TTS_SPEED_MIN
from sglang_omni.utils.audio_payload import audio_waveform_payload

SAMPLE_RATE = 24000


class SynthesizeSegments(Protocol):
    def __call__(
        self, text: str, voice: str, speed: float
    ) -> Iterator[torch.Tensor]: ...


class KokoroScheduler(SimpleScheduler[StagePayload, StagePayload]):
    """Serialize access to the language frontends and the shared model."""

    def __init__(self, synthesize_segments: SynthesizeSegments) -> None:
        super().__init__(self.synthesize)
        self.synthesize_segments = synthesize_segments

    @torch.inference_mode()
    def synthesize(self, payload: StagePayload) -> StagePayload:
        request = payload.request
        text = request.inputs
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Kokoro requires non-empty text")
        else:
            pass
        options = request.metadata.get("tts_params", {})
        if not isinstance(options, dict):
            raise ValueError("Invalid Kokoro speech parameters")
        else:
            pass
        name = str(options.get("voice", "default")).strip().casefold()
        if name in {"", "default"}:
            name = DEFAULT_VOICE
        else:
            pass
        speed = float(options.get("speed", 1.0))
        if not TTS_SPEED_MIN <= speed <= TTS_SPEED_MAX:
            raise ValueError(f"Invalid speed: {speed}")
        else:
            pass
        streaming = bool(request.params.get("stream"))
        segments: list[torch.Tensor] = []
        sample_count = 0
        results = self.synthesize_segments(text, name, speed)
        while not self.is_aborted(payload.request_id):
            samples = next(results, None)
            if samples is None:
                break
            elif self.is_aborted(payload.request_id):
                return payload
            else:
                sample_count += samples.numel()
            if streaming:
                self.outbox.put(
                    OutgoingMessage(
                        request_id=payload.request_id,
                        type="stream",
                        data=audio_waveform_payload(
                            samples, sample_rate=SAMPLE_RATE, modality="audio"
                        ),
                        metadata={"modality": "audio"},
                    )
                )
            else:
                segments.append(samples)
        else:
            return payload
        if not sample_count:
            raise ValueError("No pronounceable text for Kokoro")
        elif streaming:
            payload.data = {"modality": "audio", "sample_rate": SAMPLE_RATE}
        else:
            payload.data = audio_waveform_payload(
                torch.cat(segments), sample_rate=SAMPLE_RATE, modality="audio"
            )
        payload.data["finish_reason"] = "stop"
        return payload


def split_phonemes(phonemes: str, max_phonemes: int) -> Iterator[str]:
    """Keep the tail that KPipeline would truncate past the last voice embedding."""
    assert max_phonemes > 0
    while len(phonemes) > max_phonemes:
        boundary = phonemes.rfind(" ", 0, max_phonemes + 1)
        end = boundary if boundary > 0 else max_phonemes
        yield phonemes[:end]
        phonemes = phonemes[end:].lstrip()
    if phonemes:
        yield phonemes
    else:
        pass
