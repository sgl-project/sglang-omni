# SPDX-License-Identifier: Apache-2.0
"""The fast decoder loads from its weights file, decodes packed clips as the original decodes each alone, and its file loads as an encoder-only codec."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sglang_omni.client.audio import encode_pcm
from sglang_omni.models.irodori_tts import stages
from sglang_omni.models.irodori_tts.codec import DACVAECodec, is_fast_decoder_file
from sglang_omni.models.irodori_tts.fast_decoder import (
    FAST_DECODER_FORMAT,
    FAST_DECODER_TYPE,
    FAST_DECODER_VERSION,
    FastDecoder,
    apply_rotary,
)
from sglang_omni.models.irodori_tts.generator import GeneratedLatents, GeneratedSpeech
from sglang_omni.proto.request import OmniRequest, StagePayload
from tests.unit_test.irodori_tts.test_codec import tiny_codec

TINY_DECODER_CONFIG: dict[str, object] = {
    "latent_dim": 8,
    "dim": 16,
    "ffn_dim": 24,
    "num_layers": 3,
    "attention_layers": [1],
    "num_heads": 4,
    "num_kv_heads": 2,
    "window": 4,
    "kernel_size": 3,
    "upsample": 3,
    "n_fft": 16,
    "hop_length": 4,
    "sample_rate": 300,
    "rope_theta": 10000.0,
    "max_log_magnitude": 8.0,
    "output_gain": 0.92,
}
TINY_ENCODER_ARGUMENTS: dict[str, object] = {
    "encoder_dim": 4,
    "encoder_rates": [2, 3],
    "latent_dim": 16,
    "decoder_dim": 24,
    "decoder_rates": [3, 2],
    "codebook_dim": 8,
    "sample_rate": 600,
}


def tiny_payload() -> dict[str, object]:
    torch.manual_seed(0)
    decoder = FastDecoder(
        latent_dim=8,
        dim=16,
        ffn_dim=24,
        num_layers=3,
        attention_layers=[1],
        num_heads=4,
        num_kv_heads=2,
        window=4,
        kernel_size=3,
        upsample=3,
        n_fft=16,
        stft_hop_length=4,
        sample_rate=300,
        rope_theta=10000.0,
        max_log_magnitude=8.0,
        output_gain=0.92,
    )
    with torch.no_grad():
        for parameter in decoder.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.3)
    encoder_state = {
        name: tensor
        for name, tensor in tiny_codec().state_dict().items()
        if name.startswith(("encoder.", "quantizer.in_proj."))
    }
    return {
        "format": FAST_DECODER_FORMAT,
        "version": FAST_DECODER_VERSION,
        "encoder": {"kwargs": TINY_ENCODER_ARGUMENTS, "state_dict": encoder_state},
        "decoder": {
            "type": FAST_DECODER_TYPE,
            "config": TINY_DECODER_CONFIG,
            "state_dict": decoder.state_dict(),
        },
    }


def test_the_decoder_writes_hop_length_samples_per_frame_at_its_own_rate() -> None:
    decoder = FastDecoder.from_payload(tiny_payload())
    assert (decoder.sample_rate, decoder.hop_length) == (300, 12)
    with torch.inference_mode():
        audio = decoder.decode_clip(torch.randn(10, 8))
    assert audio.shape == (10 * 12,) and audio.dtype == torch.float32
    assert torch.isfinite(audio).all()


@pytest.mark.accelerator
@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="needs NVIDIA CUDA",
)
def test_decoder_pcm_matches_client_encoding_for_single_and_joined_clips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder = FastDecoder.from_payload(tiny_payload()).cuda()
    monkeypatch.setattr(stages, "load_clip_decoder", lambda *args: decoder)
    monkeypatch.setattr(stages, "warm_up_decoder", lambda *args: None)
    executor = stages.create_decoder_executor(
        "",
        device="cuda",
        gpu_id=0,
        dtype="float32",
        codec_path="",
        max_batch_size=2,
        max_batch_frames=128,
    )
    clip = GeneratedLatents(
        latents=torch.randn(10, 8, device="cuda"),
        target_samples=stages.CODEC_SAMPLE_RATE // 3,
        trim_tail=True,
    )

    def payload(count: int, pcm: bool) -> StagePayload:
        return StagePayload(
            request_id=str(count),
            request=OmniRequest(inputs="", params={}, metadata={"accept_pcm16": pcm}),
            data=GeneratedSpeech(clips=[clip] * count),
        )

    assert executor.batch_fn is not None
    mixed = executor.batch_fn([payload(1, False), payload(2, True)])
    encoded = executor.batch_fn([payload(1, True), payload(2, True)])
    for original, result in zip(mixed, encoded, strict=True):
        audio = np.frombuffer(original.data["audio_waveform"], dtype=np.float32)
        assert result.data["sample_rate"] == decoder.sample_rate
        assert result.data["audio_data"] == encode_pcm(audio, decoder.sample_rate)
    assert len(encoded[0].data["audio_data"]) == 2 * 100
    assert len(encoded[1].data["audio_data"]) == 2 * (200 + 90)


def dense_reference(decoder: FastDecoder, latents: torch.Tensor) -> torch.Tensor:
    """One clip through the original's formulation: a full attention mask over the clip and zero-padded convolutions."""
    states = decoder.in_proj(latents).repeat_interleave(decoder.upsample, dim=0)
    length = states.shape[0]
    positions = torch.arange(length, device=latents.device)
    angles = positions[:, None].float() * decoder.inv_freq
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    mask = (positions[:, None] - positions[None, :]).abs() <= decoder.window
    for layer in decoder.layers:
        normed = layer.operator_norm(states)
        attention = layer.self_attn
        if attention is not None:
            heads, kv_heads = attention.num_heads, attention.num_kv_heads
            groups = heads // kv_heads
            queries = attention.q_norm(
                attention.q_proj(normed).view(length, heads, -1)
            ).transpose(0, 1)
            keys = attention.k_norm(
                attention.k_proj(normed).view(length, kv_heads, -1)
            ).transpose(0, 1)
            values = attention.v_proj(normed).view(length, kv_heads, -1).transpose(0, 1)
            attended = torch.nn.functional.scaled_dot_product_attention(
                apply_rotary(queries, cos, sin),
                apply_rotary(keys, cos, sin).repeat_interleave(groups, dim=0),
                values.repeat_interleave(groups, dim=0),
                attn_mask=mask,
            )
            gate = torch.sigmoid(attention.g_proj(normed)).unsqueeze(-1)
            mixed = attention.o_proj(
                (attended.transpose(0, 1) * gate).reshape(length, -1)
            )
        else:
            conv = layer.conv
            assert conv is not None
            gate_in, gate_out, values = conv.in_proj(normed).chunk(3, dim=-1)
            mixed = conv.out_proj(gate_out * conv.conv((gate_in * values).T[None])[0].T)
        states = states + layer.post_operator_norm(mixed)
        states = states + layer.post_ffn_norm(
            layer.feed_forward(layer.ffn_norm(states))
        )
    log_magnitude, phase = decoder.head(decoder.norm(states)).T.chunk(2, dim=0)
    spectrum = torch.polar(
        log_magnitude.clamp(max=decoder.max_log_magnitude).exp(), phase
    )
    trim = (decoder.n_fft - decoder.stft_hop_length) // 2
    inside = torch.ones(length, dtype=torch.bool, device=latents.device)
    audio = decoder.inverse_stft(spectrum, inside)
    return audio[trim : trim + length * decoder.stft_hop_length]


def test_packed_clips_decode_as_each_clip_alone_through_the_original_formulation() -> (
    None
):
    decoder = FastDecoder.from_payload(tiny_payload())
    torch.manual_seed(1)
    clips = [torch.randn(frames, 8) for frames in (1, 7, 40, 23)]
    with torch.inference_mode():
        packed = decoder.decode_clips(clips)
        expected = [dense_reference(decoder, clip) for clip in clips]
    for actual, reference in zip(packed, expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)


def test_warmed_lengths_pad_like_graphs_and_decode_as_each_clip_alone() -> None:
    decoder = FastDecoder.from_payload(tiny_payload())
    torch.manual_seed(2)
    batches = [
        [torch.randn(frames, 8) for frames in counts]
        for counts in ((5,), (7, 3, 9), (20, 25), (60,))
    ]
    with torch.inference_mode():
        decoder.warm_up_lengths((64, 128))
        assert decoder.pack([5]).indices.shape[1] == 64
        for clips in batches:
            packed = decoder.decode_clips(clips)
            for actual, clip in zip(packed, clips, strict=True):
                torch.testing.assert_close(
                    actual, dense_reference(decoder, clip), atol=1e-5, rtol=1e-4
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_graph_replays_and_the_eager_fallback_decode_as_each_clip_alone() -> None:
    decoder = FastDecoder.from_payload(tiny_payload()).cuda()
    torch.manual_seed(2)
    batches = [
        [torch.randn(frames, 8, device="cuda") for frames in counts]
        for counts in ((5,), (7, 3, 9), (20, 25), (60,))
    ]
    with torch.inference_mode():
        decoder.capture_graphs((64, 128))
        for clips in batches:
            packed = decoder.decode_clips(clips)
            for actual, clip in zip(packed, clips, strict=True):
                torch.testing.assert_close(
                    actual, dense_reference(decoder, clip), atol=1e-4, rtol=1e-3
                )


def test_a_file_of_another_kind_is_refused() -> None:
    payload = tiny_payload()
    payload["version"] = FAST_DECODER_VERSION + 1
    with pytest.raises(ValueError, match="fast-decoder"):
        FastDecoder.from_payload(payload)


def test_the_file_loads_its_encoder_as_an_encoder_only_codec() -> None:
    payload = tiny_payload()
    assert is_fast_decoder_file(payload)
    codec = DACVAECodec.from_checkpoint(payload)
    assert not hasattr(codec, "decoder")
    waveforms = torch.randn(2, 6 * codec.hop_length)
    with torch.inference_mode():
        torch.testing.assert_close(
            codec.encode(waveforms), tiny_codec().encode(waveforms)
        )
