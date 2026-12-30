# SPDX-License-Identifier: Apache-2.0
"""Test that the Haru codec gives a live conversation what it gives a whole clip."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.haru import codec_stream
from sglang_omni.models.haru.codec import VibeVoiceCodec, sessionwise_linear
from sglang_omni.models.haru.codec_stream import open_stream
from sglang_omni.models.haru.dynamic_codec import DynamicCodecDirection
from sglang_omni.models.haru.model_config import CodecConfig

FRAMES = 4


class FrameGraphStub:
    def __init__(self, width: int) -> None:
        self.input = torch.zeros(width, 2)
        self.states = [
            [torch.zeros(width, 2), torch.zeros(width, 1, 2)] for _ in range(2)
        ]
        self.live_state_index = 0

    def step(self, frames: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        self.input.copy_(frames)
        source = self.states[self.live_state_index]
        target = self.states[1 - self.live_state_index]
        target[0].copy_(source[0] + self.input)
        target[1].copy_(source[1] + self.input[:, None] * 2)
        self.live_state_index = 1 - self.live_state_index
        return target[0].to(dtype, copy=True)


def test_dynamic_state_follows_selected_slots_across_graph_swaps_and_reuse() -> None:
    capacity = 35
    graphs = {width: FrameGraphStub(width) for width in (1, 2, 4, 8, 10, 16, 32)}
    direction = DynamicCodecDirection(graphs, capacity, torch.float32)
    reference = [torch.zeros(capacity, 2), torch.zeros(capacity, 1, 2)]

    def step(slots: list[int]) -> None:
        frames = torch.arange(1, 2 * len(slots) + 1, dtype=torch.float32).view(-1, 2)
        expected = []
        for slot, frame in zip(slots, frames, strict=True):
            reference[0][slot] += frame
            reference[1][slot] += frame[None] * 2
            expected.append(reference[0][slot].clone())
        assert torch.equal(direction.step(slots, frames), torch.stack(expected))
        for actual, expected_state in zip(direction.state, reference, strict=True):
            assert torch.equal(actual, expected_state)

    step([4, 1, 7, 2])
    assert graphs[4].live_state_index == 1
    step([7, 4, 2])
    assert graphs[4].live_state_index == 0
    assert torch.count_nonzero(graphs[4].input[3:]) == 0
    for layer in graphs[4].states[graphs[4].live_state_index]:
        assert torch.count_nonzero(layer[3:]) == 0
    direction.reset(4)
    for layer in reference:
        layer[4].zero_()
    step([4, 1])
    step(list(reversed(range(capacity))))


@pytest.mark.parametrize(
    "backend,device,dtype,has_triton,expected",
    [
        ("torch", "cuda", torch.bfloat16, True, "torch"),
        ("auto", "cuda", torch.bfloat16, True, "triton"),
        ("auto", "cuda", torch.float32, True, "torch"),
        ("auto", "cpu", torch.bfloat16, False, "torch"),
        ("triton", "cuda", torch.bfloat16, True, "triton"),
        ("triton", "cpu", torch.bfloat16, False, None),
    ],
)
def test_codec_backend_uses_the_native_capability_rule(
    backend: str,
    device: str,
    dtype: torch.dtype,
    has_triton: bool,
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codec_stream, "HAS_CUDA_TRITON", has_triton)
    codec = SimpleNamespace(device=torch.device(device), dtype=dtype)
    if expected is None:
        with pytest.raises(RuntimeError, match="Triton codec backend"):
            codec_stream.resolve_codec_backend(codec, backend)
    else:
        assert codec_stream.resolve_codec_backend(codec, backend) == expected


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
