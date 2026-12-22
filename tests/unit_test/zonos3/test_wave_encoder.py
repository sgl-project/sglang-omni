# SPDX-License-Identifier: Apache-2.0
"""The trained wave encoder's serving copy and its latents in the prompt."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.zonos3 import wave_encoder as wave_encoder_module
from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.prompt import Zonos3ReferenceLatentHook, clip_codes
from sglang_omni.models.zonos3.reference_compression import ContextSegment
from sglang_omni.models.zonos3.wave_encoder import WaveEncoder, WaveLayer
from sglang_omni.scheduling.reference_encoder import ReferenceEncodeService

LAYOUT = {
    "sample_rate": 44100,
    "internal_sample_rate": 44160,
    "frame_samples": 2940,
    "internal_frame_samples": 2944,
    "patch_samples": 92,
    "lookahead": 4,
    "resample": {"lowpass_filter_width": 16, "rolloff": 0.99},
    "stages": [
        {"prefix": "encoder.0.stage", "heads": 2, "context": 300, "merge_after": 4},
        {"prefix": "encoder.4", "heads": 2, "context": 70, "merge_after": 4},
        {"prefix": "encoder.6", "heads": 4, "context": 9, "merge_after": 2},
    ],
}
# (input width or None, width, feedforward, output width) of the three stages; a stage reads the merged output of the one before.
STAGE_WIDTHS = ((92, 16, 32, 8), (None, 32, 48, 8), (32, 16, 32, 12))


def small_encoder() -> WaveEncoder:
    shapes: dict[str, tuple[int, ...]] = {}
    for stage, (input_width, width, feedforward, output_width) in zip(
        LAYOUT["stages"], STAGE_WIDTHS
    ):
        prefix = stage["prefix"]
        if input_width is not None:
            shapes[f"{prefix}.input_proj.weight"] = (width, input_width)
        else:
            pass
        for layer_index in range(2):
            shapes[f"{prefix}.layers.{layer_index}.ffn.0.weight"] = (feedforward, width)
        shapes[f"{prefix}.output_proj.weight"] = (output_width, width)
    torch.manual_seed(0)
    encoder = WaveEncoder(LAYOUT, shapes)
    for parameter in encoder.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return encoder.eval()


def rotate_absolute(
    values: torch.Tensor, phases: torch.Tensor, heads: int
) -> torch.Tensor:
    """Rotary positions on [tokens, heads, head_width] from float64 phases [tokens, head_width / 2]."""
    real, imaginary = values.double().view(values.shape[0], heads, -1, 2).unbind(-1)
    cosines, sines = phases.cos()[:, None], phases.sin()[:, None]
    return (
        torch.stack(
            (real * cosines - imaginary * sines, real * sines + imaginary * cosines),
            -1,
        )
        .flatten(-2)
        .float()
    )


def dense_layer(layer: WaveLayer, tokens: torch.Tensor) -> torch.Tensor:
    """The layer over a whole clip with one full attention matrix and absolute positions: the definition the banded blocks must equal."""
    count, width = tokens.shape
    query, key, value = (
        layer.qkv(layer.norm1(tokens)).view(count, 3, layer.heads, -1).unbind(1)
    )
    frequencies = torch.exp(
        torch.arange(layer.head_width // 2, dtype=torch.float64)
        * (-math.log(10000.0) * 2 / layer.head_width)
    )
    phases = torch.arange(count, dtype=torch.float64)[:, None] * frequencies[None]
    distance = torch.arange(count)[:, None] - torch.arange(count)[None]
    mask = (distance >= -layer.lookahead) & (distance < layer.context)
    attended = F.scaled_dot_product_attention(
        rotate_absolute(query, phases, layer.heads).transpose(0, 1),
        rotate_absolute(key, phases, layer.heads).transpose(0, 1),
        value.transpose(0, 1),
        attn_mask=mask,
    )
    tokens = tokens + layer.attention_scale * layer.attention_out(
        attended.transpose(0, 1).reshape(count, width)
    )
    return tokens + layer.ffn_scale * layer.ffn(layer.norm2(tokens))


@pytest.mark.parametrize("sample_count", [2940 * 3 + 17, 2940 * 41])
def test_banded_blocks_equal_whole_clip_attention(sample_count: int) -> None:
    """Blocks of queries with their band of keys, several passes a layer, give the latents of one attention over the whole clip."""
    encoder = small_encoder()
    torch.manual_seed(1)
    waveform = torch.randn(sample_count) * 0.1
    with (
        patch.object(wave_encoder_module, "QUERY_BLOCK_TOKENS", 64),
        patch.object(wave_encoder_module, "BLOCKS_PER_PASS", 3),
    ):
        latents = encoder.encode(waveform)
    frame_count = -(-sample_count // 2940)
    assert latents.shape == (frame_count, 24)
    padded = torch.zeros((frame_count + 3) * 2940)
    padded[2940 : 2940 + sample_count] = waveform
    with torch.no_grad():
        tokens = encoder.to_internal(padded[None])[0][
            2944 : (frame_count + 1) * 2944
        ].view(-1, 92)
        for name in encoder.stage_names:
            stage = encoder.encoder[name]
            tokens = stage.input_proj(tokens)
            for layer in stage.layers:
                tokens = dense_layer(layer, tokens)
            tokens = stage.output_proj(tokens)
            tokens = (
                tokens.view(-1, stage.merge_after, tokens.shape[1])
                .transpose(1, 2)
                .reshape(-1, stage.merge_after * tokens.shape[1])
            )
    assert torch.allclose(latents, tokens, rtol=1e-4, atol=1e-4)


def test_checkpoint_names_load_into_the_encoder() -> None:
    """The checkpoint names its stages encoder.0.stage and encoder.4; the module holds them under names without dots."""
    encoder = small_encoder()
    module_names = {
        name for name in encoder.state_dict() if name.startswith("encoder.")
    }
    weights = {}
    for name in module_names:
        stage_name, parameter_name = name.removeprefix("encoder.").split(".", 1)
        weights[f"{stage_name.replace('/', '.')}.{parameter_name}"] = (
            encoder.state_dict()[name]
        )
    assert "encoder.0.stage.layers.1.qkv.weight" in weights
    assert set(encoder.checkpoint_state(weights)) == module_names


def test_latent_clips_refuse_codes_and_keep_their_level() -> None:
    """A checkpoint with a wave encoder reads audio only, at the level it arrives at."""
    encoder = small_encoder()
    service = ReferenceEncodeService(Zonos3ReferenceLatentHook(encoder))
    config = SimpleNamespace(codebook_count=10, codebook_size=1024)
    with pytest.raises(ValueError, match="wave encoder"):
        clip_codes(
            {"vq_codes": [[0] * 4] * 10},
            config=config,
            reference_service=service,
            max_frames=100,
        )
    loud = torch.randn(1, 2940 * 6) * 2.0
    with (
        patch(
            "sglang_omni.models.zonos3.prompt.load_audio", return_value=loud[0].numpy()
        ),
        patch("sglang_omni.models.zonos3.prompt.MIN_REFERENCE_SECONDS", 0.1),
    ):
        latents = clip_codes(
            {"audio": b"clip"}, config=config, reference_service=service, max_frames=4
        )
    assert latents.shape == (24, 4)
    assert torch.allclose(
        latents.t(), encoder.encode(loud[0, : 4 * 2940]), rtol=1e-4, atol=1e-4
    )


def test_input_audio_rows_default_to_the_row_width() -> None:
    assert Zonos3Config(context_frames_per_row=8).input_audio_frames_per_row == 8
    assert (
        Zonos3Config(
            context_frames_per_row=8, input_audio_frames_per_row=4
        ).input_audio_frames_per_row
        == 4
    )
    assert (
        ContextSegment(
            codes=torch.zeros(9, 1024), first_row=0, frames_per_row=4
        ).row_count
        == 3
    )
