# SPDX-License-Identifier: Apache-2.0
"""Test that the Haru codec gives a live conversation what it gives a whole clip."""

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.haru.codec import VibeVoiceCodec, sessionwise_linear
from sglang_omni.models.haru.codec_stream import open_stream
from sglang_omni.models.haru.model_config import CodecConfig

FRAMES = 4


@pytest.mark.parametrize("layout", ["rows", "windows"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_sessionwise_linear_preserves_each_operand(
    layout: str, batch_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(17)
    frames, channels, kernel, stride = 4, 5, 3, 2
    if layout == "rows":
        x = torch.randn(batch_size * frames, channels, generator=generator)
        rows_per_session = frames
    else:
        source = torch.randn(
            batch_size, (frames - 1) * stride + kernel, channels, generator=generator
        )
        x = source.as_strided(
            (batch_size, frames, kernel * channels),
            (source.stride(0), stride * channels, 1),
        )
        rows_per_session = 1
    weight = torch.randn(7, x.shape[-1], generator=generator)
    bias = torch.randn(7, generator=generator)
    sessions = x.split(rows_per_session, dim=0)
    linear = F.linear
    expected = torch.cat([linear(session, weight, bias) for session in sessions], dim=0)
    operands = []

    def record_linear(session, actual_weight, actual_bias):
        operands.append((session, actual_weight, actual_bias))
        return linear(session, actual_weight, actual_bias)

    monkeypatch.setattr(F, "linear", record_linear)
    actual = sessionwise_linear(x, weight, bias, batch_size)

    assert torch.equal(actual, expected)
    assert len(operands) == batch_size
    for (session, actual_weight, actual_bias), original in zip(
        operands, sessions, strict=True
    ):
        assert session.shape == original.shape
        assert session.stride() == original.stride()
        assert actual_weight is weight
        assert actual_bias is bias
    if batch_size == 1:
        assert operands[0][0] is x
    else:
        pass


def test_frames_continue_the_clip_and_a_reset_starts_it_over() -> None:
    torch.manual_seed(0)
    codec = VibeVoiceCodec(
        CodecConfig(base_channels=2, encoder_depths=(1,) * 7, decoder_depths=(1,) * 7)
    ).double()
    for parameter in codec.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    frame_samples = codec.config.frame_samples
    clip = torch.randn(FRAMES * frame_samples)
    clip_latents = codec.encode(clip)
    with torch.no_grad():
        clip_waveform, _ = codec.decoder(clip_latents, codec.decoder.init_state(1))
    stream = open_stream(codec, backend="torch")

    for _ in range(2):
        latents = [stream.encode(frame[None]) for frame in clip.split(frame_samples)]
        waveforms = [stream.decode(latent) for latent in latents]
        stream.reset()

        torch.testing.assert_close(
            torch.cat(latents, dim=1), clip_latents, rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(
            torch.cat(waveforms, dim=1), clip_waveform, rtol=1e-3, atol=1e-3
        )
