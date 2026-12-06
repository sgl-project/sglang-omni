# SPDX-License-Identifier: Apache-2.0
"""Test the codec stages that encode and decode Haru frames beside the backbone."""

import threading
from types import SimpleNamespace

import torch
from haru.config import CodecConfig
from haru.models.vibevoice_codec import VibeVoiceCodec, open_stream

from sglang_omni.models.haru.codec_stages import CodecEncoderHooks, VocoderHooks
from sglang_omni.models.haru.config import (
    CODEC_ENCODER_STAGE,
    HARU_STAGE,
    VOCODER_STAGE,
    HaruPipelineConfig,
    HaruSplitCodecPipelineConfig,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext

FRAME_SAMPLES = 8
CONFIG = SimpleNamespace(frame_samples=FRAME_SAMPLES, sample_rate=24_000)
REQUEST = OmniRequest(inputs=None, params={})


class FakeCodecStream:
    def __init__(self) -> None:
        self.frames = 0

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        self.frames += 1
        return waveform[:, None, :2] + self.frames

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self.frames += 1
        return latents[:, 0] / 4 * self.frames

    def reset(self) -> None:
        self.frames = 0


def session_append(
    session: SessionIdentity, pcm: bytes, data: object, emitted: list[TimedChunk]
) -> SessionAppend:
    return SessionAppend(
        chunk=TimedChunk("audio", 0, 0, 0, pcm, format="pcm16"),
        payload=StagePayload(request_id="frame", request=REQUEST, data=data),
        context=SessionContext(
            session_identity=session, cancelled=threading.Event(), emit=emitted.append
        ),
    )


def test_the_encoder_hands_the_backbone_each_frame_latent_mean_and_no_latent_for_the_prompt() -> (
    None
):
    hooks = CodecEncoderHooks(CONFIG, [FakeCodecStream(), FakeCodecStream()])
    sessions = [SessionIdentity("a"), SessionIdentity("b")]
    for session in sessions:
        hooks.open(session, REQUEST)
    pcm = torch.full((FRAME_SAMPLES,), 16384, dtype=torch.int16).numpy().tobytes()

    prompt, frame = hooks.append_batch(
        [
            session_append(sessions[0], b"", None, []),
            session_append(sessions[1], pcm, None, []),
        ]
    )
    (second_frame,) = hooks.append_batch([session_append(sessions[1], pcm, None, [])])

    assert prompt.data == {}
    latent_means = [
        torch.frombuffer(
            bytearray(payload.data["user_latent_mean"]), dtype=torch.float32
        )
        for payload in (frame, second_frame)
    ]
    assert [latent_mean.tolist() for latent_mean in latent_means] == [
        [1.5, 1.5],
        [2.5, 2.5],
    ]


def test_the_vocoder_emits_each_conversation_frames_in_order_on_a_reset_stream() -> (
    None
):
    codec_streams = [FakeCodecStream()]
    hooks = VocoderHooks(CONFIG, codec_streams)
    latent = torch.tensor([1.0, -1.0]).numpy().tobytes()
    for open_index in range(2):
        session = SessionIdentity("a", open_index)
        hooks.open(session, REQUEST)
        emitted: list[TimedChunk] = []
        for text in ("Hel", "lo"):
            hooks.append_batch(
                [
                    session_append(
                        session, b"", {"latent": latent, "text": text}, emitted
                    )
                ]
            )
        hooks.close(session)

        assert [chunk.seq for chunk in emitted] == [0, 1]
        assert [chunk.payload["text"] for chunk in emitted] == ["Hel", "lo"]
        assert [
            torch.frombuffer(
                bytearray(chunk.payload["pcm"]), dtype=torch.int16
            ).tolist()
            for chunk in emitted
        ] == [[8192, -8192], [16384, -16384]]
        assert emitted[1].t_start_ms == emitted[0].duration_ms
    assert codec_streams[0].frames == 0


def test_only_the_split_layout_takes_the_codec_streams_off_the_backbone() -> None:
    split = HaruSplitCodecPipelineConfig(model_path="Haru-4B", max_sessions=3)

    assert split.session_route() == [CODEC_ENCODER_STAGE, HARU_STAGE, VOCODER_STAGE]
    assert split.stage_factory_kwargs(HARU_STAGE)["streams_codec"] is False
    assert split.stage_factory_kwargs(VOCODER_STAGE)["max_sessions"] == 3
    assert "streams_codec" not in HaruPipelineConfig(
        model_path="Haru-4B"
    ).stage_factory_kwargs(HARU_STAGE)


def test_torch_codec_streams_in_the_codec_stages_reset_after_stepping() -> None:
    codec = VibeVoiceCodec(
        CodecConfig(
            base_channels=2,
            encoder_depths=[1, 1, 1, 1, 1, 1, 1],
            decoder_depths=[1, 1, 1, 1, 1, 1, 1],
        )
    )
    config = SimpleNamespace(
        frame_samples=codec.config.frame_samples, sample_rate=24_000
    )
    session = SessionIdentity("torch-codec-session")
    pcm = bytes(2 * codec.config.frame_samples)
    latent = torch.zeros(codec.config.latent_dim).numpy().tobytes()
    encoder = CodecEncoderHooks(config, [open_stream(codec, backend="torch")])
    vocoder = VocoderHooks(config, [open_stream(codec, backend="torch")])
    for hooks, append in (
        (encoder, session_append(session, pcm, None, [])),
        (vocoder, session_append(session, b"", {"latent": latent, "text": ""}, [])),
    ):
        hooks.open(session, REQUEST)
        hooks.append_batch([append])
        hooks.close(session)

        assert len(hooks.codec_streams) == 1
