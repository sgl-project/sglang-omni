# SPDX-License-Identifier: Apache-2.0
"""The VibeVoice codec as stages of its own: caller frames are encoded ahead of the Haru backbone and model frames are decoded after it, on a GPU the backbone does not run on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from haru.config import HaruConfig
from haru.models.vibevoice_codec import VibeVoiceCodec, _Stack, open_stream
from safetensors import safe_open

from sglang_omni.models.haru.runner import PCM16_SCALE, CodecStream, pcm16_waveform
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionScheduler,
)
from sglang_omni.serve.realtime.types import MS_PER_SECOND
from sglang_omni.utils.device import resolve_concrete_device

CODEC_WEIGHT_PREFIX = "codec."


def strip_codec_stack(
    stack: _Stack, device: torch.device | str, dtype: torch.dtype
) -> None:
    # Note (Dayuxiaoshui): Keep a 0-element head parameter on the target device and dtype so VibeVoiceCodec.device and VibeVoiceCodec.dtype remain valid while open_stream allocates zero layers and zero state for the unused direction.
    stack._sequence = []  # noqa: leading-underscore
    for name in ("stem", "down", "up", "stages"):
        if hasattr(stack, name):
            delattr(stack, name)
        else:
            pass
    stack.head.weight = torch.nn.Parameter(
        torch.empty(0, device=device, dtype=dtype), requires_grad=False
    )
    stack.head.bias = torch.nn.Parameter(
        torch.empty(0, device=device, dtype=dtype), requires_grad=False
    )


def load_codec(
    model_path: str,
    device: str | None,
    gpu_id: int | None,
    direction: Literal["encoder", "decoder"] | None = None,
) -> tuple[HaruConfig, VibeVoiceCodec]:
    directory = Path(resolve_model_path(model_path))
    config = HaruConfig.from_file(directory / "config.json")
    weight_prefix = (
        CODEC_WEIGHT_PREFIX
        if direction is None
        else f"{CODEC_WEIGHT_PREFIX}{direction}."
    )
    index_file = directory / "model.safetensors.index.json"
    if index_file.is_file():
        # Note (Junnan Li): The index names the shard of every tensor, so only the shards that hold the codec are opened.
        weight_files = {
            filename
            for name, filename in json.loads(index_file.read_text())[
                "weight_map"
            ].items()
            if name.startswith(weight_prefix)
        }
    else:
        weight_files = {"model.safetensors"}
    concrete_device = resolve_concrete_device(device, gpu_id)
    dtype = getattr(torch, config.dtype)
    with torch.device("meta"):
        codec = VibeVoiceCodec(config.codec)
    weights: dict[str, torch.Tensor] = {}
    for filename in sorted(weight_files):
        with safe_open(str(directory / filename), framework="pt") as shard:
            for name in shard.keys():
                if name.startswith(weight_prefix):
                    weights[name.removeprefix(weight_prefix)] = shard.get_tensor(
                        name
                    ).to(device=concrete_device, dtype=dtype)
                else:
                    pass
    if direction is None:
        codec.load_state_dict(weights, strict=True, assign=True)
    else:
        unused_stack = codec.decoder if direction == "encoder" else codec.encoder
        strip_codec_stack(unused_stack, concrete_device, dtype)
        getattr(codec, direction).load_state_dict(weights, strict=True, assign=True)
    return config, codec.eval().requires_grad_(False)


class CodecStreamHooks(BatchedSessionHooks):
    """Holds one codec stream per open conversation, taken from streams built with the stage."""

    def __init__(self, codec_streams: list[CodecStream]) -> None:
        self.codec_streams = codec_streams
        self.streams: dict[SessionIdentity, CodecStream] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.streams[session_identity] = self.codec_streams.pop()

    def close(self, session_identity: SessionIdentity) -> None:
        codec_stream = self.streams.pop(session_identity)
        codec_stream.reset()
        self.codec_streams.append(codec_stream)


class CodecEncoderHooks(CodecStreamHooks):
    """Encodes each caller frame to the latent mean the backbone samples around."""

    def __init__(self, config: HaruConfig, codec_streams: list[CodecStream]) -> None:
        super().__init__(codec_streams)
        self.config = config

    @torch.no_grad()
    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        for append in appends:
            if append.chunk.payload:
                latent_mean = self.streams[append.context.session_identity].encode(
                    pcm16_waveform(append.chunk, self.config)
                )
                append.payload.data = {
                    "user_latent_mean": latent_mean.float().cpu().numpy().tobytes()
                }
            else:
                # Note (wbn): Frame zero comes from prompt prefill, before any caller samples.
                append.payload.data = {}
        return [append.payload for append in appends]


class VocoderHooks(CodecStreamHooks):
    """Decodes each model frame's latent and emits its audio with the text spoken in it."""

    def __init__(self, config: HaruConfig, codec_streams: list[CodecStream]) -> None:
        super().__init__(codec_streams)
        self.frame_duration_ms = (
            config.frame_samples * MS_PER_SECOND / config.sample_rate
        )
        self.frame_indices: dict[SessionIdentity, int] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        super().open(session_identity, request)
        self.frame_indices[session_identity] = 0

    def close(self, session_identity: SessionIdentity) -> None:
        super().close(session_identity)
        del self.frame_indices[session_identity]

    @torch.no_grad()
    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        frame_appends = [
            append
            for append in appends
            if isinstance(append.payload.data, dict) and "latent" in append.payload.data
        ]
        if frame_appends:
            audio = torch.cat(
                [
                    self.streams[append.context.session_identity].decode(
                        torch.frombuffer(
                            bytearray(append.payload.data["latent"]),
                            dtype=torch.float32,
                        ).view(1, 1, -1)
                    )
                    for append in frame_appends
                ]
            )
            pcm_rows = (
                (audio.float().clamp(-1.0, 1.0) * (PCM16_SCALE - 1))
                .round()
                .to(torch.int16)
                .cpu()
                .numpy()
                .astype("<i2", copy=False)
            )
            for append, pcm in zip(frame_appends, pcm_rows, strict=True):
                session_identity = append.context.session_identity
                frame_index = self.frame_indices[session_identity]
                append.context.emit(
                    TimedChunk(
                        modality="audio",
                        t_start_ms=frame_index * self.frame_duration_ms,
                        duration_ms=self.frame_duration_ms,
                        seq=frame_index,
                        payload={
                            "text": append.payload.data["text"],
                            "pcm": pcm.tobytes(),
                        },
                    )
                )
                self.frame_indices[session_identity] = frame_index + 1
                append.payload.data = {}
        else:
            pass
        return [append.payload for append in appends]


def create_codec_encoder(
    model_path: str,
    *,
    max_sessions: int,
    codec_backend: Literal["torch", "triton", "auto"],
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    config, codec = load_codec(model_path, device, gpu_id, direction="encoder")
    codec_streams = [
        open_stream(codec, backend=codec_backend) for _ in range(max_sessions)
    ]
    # Note (Junnan Li): A Triton codec stream captures its CUDA graphs on its first frame, so every stream runs one here, before the stage takes conversations.
    silence = torch.zeros((1, config.frame_samples))
    with torch.no_grad():
        for codec_stream in codec_streams:
            codec_stream.encode(silence)
            codec_stream.reset()
    return SessionScheduler(
        CodecEncoderHooks(config, codec_streams), max_open_sessions=max_sessions
    )


def create_vocoder(
    model_path: str,
    *,
    max_sessions: int,
    codec_backend: Literal["torch", "triton", "auto"],
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    config, codec = load_codec(model_path, device, gpu_id, direction="decoder")
    codec_streams = [
        open_stream(codec, backend=codec_backend) for _ in range(max_sessions)
    ]
    silence = torch.zeros((1, 1, config.latent_dim))
    with torch.no_grad():
        for codec_stream in codec_streams:
            codec_stream.decode(silence)
            codec_stream.reset()
    return SessionScheduler(
        VocoderHooks(config, codec_streams), max_open_sessions=max_sessions
    )
