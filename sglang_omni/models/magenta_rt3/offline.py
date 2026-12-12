# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""Whole-recording Magenta RealTime 3: the request's audio and controls, lockstep generation and output alignment."""

from __future__ import annotations

import math
from typing import Literal, get_args

import torch

from sglang_omni.models.magenta_rt3.components.musiccoca import (
    SAMPLE_RATE_HZ as MUSICCOCA_SAMPLE_RATE_HZ,
)
from sglang_omni.models.magenta_rt3.components.spectrostream import (
    AUDIO_CHANNELS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
)
from sglang_omni.models.magenta_rt3.controls import (
    MagentaRT3Controls,
    StyleResolver,
    parse_controls,
)
from sglang_omni.models.magenta_rt3.engine import (
    MagentaRT3StreamEngine,
    waveform_to_int16,
)
from sglang_omni.preprocessing.transcription import (
    police_request_audio,
    resolve_audio_source,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.serve.realtime.schema import MagentaRT3SamplingConfig
from sglang_omni.utils.audio import load_audio
from sglang_omni.utils.audio_payload import audio_waveform_payload

OutputAlignment = Literal["content", "stream"]
DEFAULT_OUTPUT_ALIGNMENT: OutputAlignment = "content"
# Note (Junnan Li): Delaying the output this many frames lines its musical content up with the input, the offset the official notebook and app use for file input.
CONTENT_LEAD_FRAMES = 6
SAMPLING_KEYS = ("temperature", "top_k", "seed")
REQUEST_ERROR_PREFIX = "Magenta RT3 request:"
PCM16_SCALE = 32768.0


def request_audio_source(payload: StagePayload) -> object:
    """The one entry of audios that chat completions sends, or an audio_path-style input."""
    inputs = payload.request.inputs
    if isinstance(inputs, dict) and inputs.get("audios"):
        audios = inputs["audios"]
        if len(audios) != 1:
            raise ValueError(
                f"Magenta RT3 takes one input recording, got {len(audios)}"
            )
        else:
            return audios[0]
    else:
        return resolve_audio_source(payload)


def request_style_text(payload: StagePayload) -> str:
    """The text of the request's messages, the style prompt."""
    inputs = payload.request.inputs
    messages = inputs.get("messages", []) if isinstance(inputs, dict) else []
    texts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(
                part["text"]
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            pass
    return " ".join(text.strip() for text in texts if text.strip())


def prepare_request(
    payload: StagePayload, style_resolver: StyleResolver
) -> StagePayload:
    """Decode the recording to whole stereo frames plus one flush frame and resolve the controls.

    Any input rate is resampled to 48 kHz; mono is duplicated to both channels.
    """
    params = payload.request.params
    stage_params = params.get("stage_params", {}).get("preprocessing", {})
    merged = {**params, **stage_params}
    control_request = parse_controls(
        {key: merged[key] for key in SAMPLING_KEYS if merged.get(key) is not None},
        {
            key: merged[key]
            for key in MagentaRT3SamplingConfig.__annotations__
            if key in merged
        },
        style_text=request_style_text(payload),
    )
    if merged.get("style_audio") is not None:
        control_request = control_request.with_audio_prompt(
            style_resolver.embed_audio(
                torch.from_numpy(
                    load_audio(
                        police_request_audio(merged["style_audio"]),
                        source_name="Magenta RT3 style",
                        target_sample_rate=MUSICCOCA_SAMPLE_RATE_HZ,
                    )
                )
            )
        )
    else:
        pass
    controls = control_request.resolve(style_resolver)
    alignment = merged.get("output_alignment", DEFAULT_OUTPUT_ALIGNMENT)
    if alignment not in get_args(OutputAlignment):
        raise ValueError(
            f"output_alignment must be one of {get_args(OutputAlignment)}, got {alignment!r}"
        )
    else:
        pass
    channels = torch.from_numpy(
        load_audio(
            police_request_audio(request_audio_source(payload)),
            source_name="Magenta RT3",
            target_sample_rate=SAMPLE_RATE_HZ,
            mono=False,
        )
    )
    if channels.ndim == 1:
        channels = channels[None]
    else:
        pass
    if channels.shape[0] > AUDIO_CHANNELS:
        raise ValueError(
            f"Magenta RT3 takes mono or stereo audio, got {channels.shape[0]} channels"
        )
    elif channels.shape[1] < SAMPLES_PER_FRAME:
        raise ValueError(
            f"Magenta RT3 needs at least one 40 ms frame of audio, got {channels.shape[1]} samples at 48 kHz"
        )
    else:
        pass
    input_frames = math.ceil(channels.shape[1] / SAMPLES_PER_FRAME)
    waveform = torch.zeros(input_frames + 1, SAMPLES_PER_FRAME, AUDIO_CHANNELS)
    waveform.view(-1, AUDIO_CHANNELS)[: channels.shape[1]] = channels.T.expand(
        -1, AUDIO_CHANNELS
    )
    payload.data = {
        "waveform": waveform,
        "controls": controls.to_dict(),
        "output_alignment": alignment,
    }
    return payload


def align_output(
    stream_output: torch.Tensor, alignment: OutputAlignment
) -> torch.Tensor:
    """[frames, 1920, 2] model output, one frame per input frame → the same frame count, aligned."""
    if alignment == "stream":
        return stream_output
    else:
        aligned = torch.zeros_like(stream_output)
        aligned[CONTENT_LEAD_FRAMES:] = stream_output[
            : max(stream_output.shape[0] - CONTENT_LEAD_FRAMES, 0)
        ]
        return aligned


@torch.inference_mode()
def generate_batch(
    engine: MagentaRT3StreamEngine, payloads: list[StagePayload]
) -> list[StagePayload]:
    """Step every request's frames in lockstep, one row each, and return [2, samples] waveforms.

    The flush frame makes N input frames give N model frames: output frame t is
    the model's answer to input frame t.
    """
    waveforms: list[torch.Tensor] = [payload.data["waveform"] for payload in payloads]
    frame_counts = [waveform.shape[0] for waveform in waveforms]
    outputs = [
        torch.zeros(
            (frame_count, SAMPLES_PER_FRAME, AUDIO_CHANNELS), device=engine.device
        )
        for frame_count in frame_counts
    ]
    rows: list[int] = []
    try:
        for payload in payloads:
            rows.append(
                engine.open_row(MagentaRT3Controls.from_dict(payload.data["controls"]))
            )
        for frame in range(max(frame_counts)):
            positions = [
                position
                for position, frame_count in enumerate(frame_counts)
                if frame_count > frame
            ]
            frame_input = torch.stack(
                [waveforms[position][frame] for position in positions]
            )
            if engine.device.type != "cpu":
                frame_input = frame_input.pin_memory()
            else:
                pass
            frame_output = engine.step(
                [rows[position] for position in positions], frame_input
            )
            for index, position in enumerate(positions):
                outputs[position][frame].copy_(frame_output[index])
    finally:
        for row in rows:
            engine.close_row(row)
    for payload, output in zip(payloads, outputs, strict=True):
        aligned = align_output(output[1:], payload.data["output_alignment"])
        samples = waveform_to_int16(aligned.reshape(-1, AUDIO_CHANNELS)).cpu()
        payload.data = audio_waveform_payload(
            samples.T.float() / PCM16_SCALE,
            sample_rate=SAMPLE_RATE_HZ,
            modality="audio",
            source_hint="Magenta RT3",
            keep_channels=True,
        )
    return payloads


__all__ = [
    "CONTENT_LEAD_FRAMES",
    "DEFAULT_OUTPUT_ALIGNMENT",
    "OutputAlignment",
    "align_output",
    "generate_batch",
    "prepare_request",
]
