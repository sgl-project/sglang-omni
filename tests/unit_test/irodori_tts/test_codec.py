# SPDX-License-Identifier: Apache-2.0
"""The channels-last decoder matches the codec's modules in their checkpoint layout, and padded per-clip decoding keeps the clip's length."""

from __future__ import annotations

import torch

from sglang_omni.models.irodori_tts.codec import (
    DECODE_FRAME_MULTIPLE,
    DACVAECodec,
    normalize_reference_loudness,
)


def tiny_codec() -> DACVAECodec:
    torch.manual_seed(0)
    codec = DACVAECodec(
        encoder_dim=4,
        encoder_rates=[2, 3],
        latent_dim=16,
        decoder_dim=24,
        decoder_rates=[3, 2],
        codebook_dim=8,
        sample_rate=600,
    ).eval()
    with torch.no_grad():
        for parameter in codec.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.3)
        for name, parameter in codec.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
            else:
                pass
    return codec


def test_channels_last_decode_matches_the_module_path() -> None:
    codec = tiny_codec()
    latents = torch.randn(2, 9, 8)
    original_parameters = {
        name: parameter.detach().clone() for name, parameter in codec.named_parameters()
    }
    with torch.inference_mode():
        expected = codec.decode_reference(latents)
        actual = codec.decode(latents)
        again = codec.decode_reference(latents)
    assert actual.shape == (2, 9 * codec.hop_length)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    # note (onedaydayy): decode lays the shared weights out channels-last, so the module path can run other CPU kernels afterwards; its weights must stay exactly equal, its waveform only within kernel rounding.
    for name, parameter in codec.named_parameters():
        assert torch.equal(parameter, original_parameters[name]), name
    torch.testing.assert_close(again, expected, atol=1e-5, rtol=1e-4)


def test_a_clip_decodes_padded_and_is_cut_back_to_its_length() -> None:
    codec = tiny_codec()
    frames = 4 * DECODE_FRAME_MULTIPLE + 5
    latents = torch.randn(frames, 8)
    with torch.inference_mode():
        exact = codec.decode(latents[None])[0]
        clip = codec.decode_clip(latents)
    assert clip.shape == exact.shape == (frames * codec.hop_length,)
    # note (XXXXRT666): the padding reaches back only as far as the decoder's receptive field, under 30 frames for this codec
    head = (frames - 30) * codec.hop_length
    torch.testing.assert_close(clip[:head], exact[:head], atol=1e-5, rtol=1e-4)


def test_a_clip_shorter_than_one_loudness_block_is_still_normalized() -> None:
    sample_rate = 48000
    time = torch.arange(sample_rate // 5) / sample_rate
    clip = 0.01 * torch.sin(2 * torch.pi * 220 * time)
    normalized = normalize_reference_loudness(clip, sample_rate)
    assert normalized.shape == clip.shape
    assert torch.isfinite(normalized).all()
    assert 1.0 >= normalized.abs().max() > clip.abs().max()
