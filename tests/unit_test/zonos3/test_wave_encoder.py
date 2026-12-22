# SPDX-License-Identifier: Apache-2.0
"""The trained wave encoder's serving copy and its latents in the prompt."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from sglang_omni.models.zonos3.chat_format import ChatVocabulary
from sglang_omni.models.zonos3.chat_prompt import ChatTask, Zonos3ChatPreprocessor
from sglang_omni.models.zonos3.components.codec_encoder import Zonos3CodecEncoder
from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.prompt import Zonos3ReferenceLatentHook, encode_clip
from sglang_omni.models.zonos3.wave_encoder import (
    WaveEncoder,
    WaveLayer,
    load_wave_encoder,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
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
STAGE_WIDTHS = ((92, 16, 32, 8), (None, 32, 48, 8), (32, 16, 32, 12))


@pytest.fixture
def encoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WaveEncoder:
    """Load a small checkpoint with dotted prefixes and an optional input projection."""
    monkeypatch.setattr("sglang_omni.models.zonos3.wave_encoder.QUERY_BLOCK_TOKENS", 64)
    monkeypatch.setattr("sglang_omni.models.zonos3.wave_encoder.BLOCKS_PER_PASS", 3)
    generator = torch.Generator().manual_seed(0)
    weights: dict[str, torch.Tensor] = {}
    for stage, (input_width, width, feedforward_width, output_width) in zip(
        LAYOUT["stages"], STAGE_WIDTHS, strict=True
    ):
        prefix = stage["prefix"]
        if input_width is not None:
            weights[f"{prefix}.input_proj.weight"] = (
                torch.randn(width, input_width, generator=generator) * 0.3
            )
        else:
            pass
        for layer_index in range(2):
            shapes = {
                "norm1.weight": (width,),
                "norm1.bias": (width,),
                "norm2.weight": (width,),
                "norm2.bias": (width,),
                "qkv.weight": (3 * width, width),
                "attention_out.weight": (width, width),
                "attention_scale": (width,),
                "ffn_scale": (width,),
                "ffn.0.weight": (feedforward_width, width),
                "ffn.3.weight": (width, feedforward_width),
            }
            for name, shape in shapes.items():
                weights[f"{prefix}.layers.{layer_index}.{name}"] = (
                    torch.randn(shape, generator=generator) * 0.3
                )
        weights[f"{prefix}.output_proj.weight"] = (
            torch.randn(output_width, width, generator=generator) * 0.3
        )
    path = tmp_path / "wave_encoder.safetensors"
    save_file(weights, path, metadata={"layout": json.dumps(LAYOUT)})
    return load_wave_encoder(str(path), "cpu")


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
def test_banded_blocks_equal_whole_clip_attention(
    encoder: WaveEncoder, sample_count: int
) -> None:
    """Blocks of queries with their band of keys, several passes a layer, give the latents of one attention over the whole clip."""
    waveform = (
        torch.randn(sample_count, generator=torch.Generator().manual_seed(1)) * 0.1
    )
    latents = encoder.encode(waveform)
    frame_count = -(-sample_count // 2940)
    assert latents.shape == (frame_count, 24)
    padded = torch.zeros((frame_count + 3) * 2940)
    padded[2940 : 2940 + sample_count] = waveform
    with torch.no_grad():
        tokens = encoder.to_internal(padded[None])[0][
            2944 : (frame_count + 1) * 2944
        ].view(-1, 92)
        for stage in encoder.stages:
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


def test_latent_clips_refuse_codes_and_keep_their_level(encoder: WaveEncoder) -> None:
    """A checkpoint with a wave encoder reads audio only, at the level it arrives at."""
    service = ReferenceEncodeService(Zonos3ReferenceLatentHook(encoder))
    config = Zonos3Config(codebook_count=10, codebook_size=1024)
    with pytest.raises(ValueError, match="wave encoder"):
        encode_clip(
            {"vq_codes": [[0] * 4] * 10},
            config=config,
            reference_service=service,
            max_frames=100,
        )
    loud = torch.randn(1, 2940 * 9, generator=torch.Generator().manual_seed(2)) * 2.0
    with patch(
        "sglang_omni.models.zonos3.prompt.load_audio", return_value=loud[0].numpy()
    ):
        latents = encode_clip(
            {"audio": b"clip"}, config=config, reference_service=service, max_frames=4
        )
    assert latents.shape == (24, 4)
    assert torch.allclose(
        latents.t(), encoder.encode(loud[0, : 4 * 2940]), rtol=1e-4, atol=1e-4
    )


def chat_processor(
    encoder: WaveEncoder, input_frames_per_row: int
) -> Zonos3ChatPreprocessor:
    config = Zonos3Config(
        context_frames_per_row=8,
        speech_reference_frames_per_row=2,
        input_audio_frames_per_row=input_frames_per_row,
    )
    vocabulary = ChatVocabulary(
        tokenizer=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        text_token_offset=3,
        begin_of_text_id=1,
        end_of_text_id=2,
    )
    return Zonos3ChatPreprocessor(
        vocabulary=vocabulary,
        config=config,
        reference_encoder=Mock(spec=Zonos3CodecEncoder),
        max_new_tokens=128,
        max_reference_seconds=60,
        max_input_seconds=600,
        wave_encoder=encoder,
    )


@pytest.mark.parametrize(
    ("task", "input_frames_per_row", "expected_rows"),
    [("asr", 4, 3), ("translate", 4, 3), ("chat", 4, 3), ("tts", 4, 5), ("asr", 0, 2)],
)
def test_context_rows_follow_the_task(
    encoder: WaveEncoder, task: ChatTask, input_frames_per_row: int, expected_rows: int
) -> None:
    """Nine frames use three input rows, five voice rows or two rows at the legacy width."""
    processor = chat_processor(encoder, input_frames_per_row)
    config = processor.config
    waveform = torch.randn(9 * 2940, generator=torch.Generator().manual_seed(3))
    clip = {"audio": b"clip"}
    inputs = {"text": "", "references": [clip] if task == "tts" else []}
    options = {"task": task, "audio": clip}
    request = OmniRequest(
        inputs=inputs, params={"stage_params": {"preprocessing": options}}
    )
    with patch(
        "sglang_omni.models.zonos3.prompt.load_audio", return_value=waveform.numpy()
    ):
        prompt = processor(
            StagePayload(request_id="context", request=request, data=None)
        ).data
    (segment,) = prompt.context_segments
    assert segment.row_count == expected_rows
    torch.testing.assert_close(segment.frames, encoder.encode(waveform))
    rows = prompt.prompt_rows[segment.first_row : segment.first_row + expected_rows]
    assert torch.all(rows[:, -1] == config.text_pad_id)
    assert (
        prompt.prompt_rows[segment.first_row + expected_rows, -1] != config.text_pad_id
    )


def test_continuation_keeps_codec_codes(encoder: WaveEncoder) -> None:
    """Audio spans keep all supplied frames even when context clips require waveforms."""
    processor = chat_processor(encoder, input_frames_per_row=4)
    codes = torch.arange(90).view(10, 9)
    options = {"task": "continue_audio", "audio": {"vq_codes": codes.tolist()}}
    request = OmniRequest(
        inputs="", params={"stage_params": {"preprocessing": options}}
    )
    continuation = processor(
        StagePayload(request_id="continuation", request=request, data=None)
    ).data
    torch.testing.assert_close(continuation.span_prefix_codes, codes.t())

    history = {"text": "First", "vq_codes": codes.tolist()}
    request = OmniRequest(
        inputs="Next",
        params={
            "stage_params": {"preprocessing": {"task": "tts", "history": [history]}}
        },
    )
    prompt = processor(
        StagePayload(request_id="history", request=request, data=None)
    ).data
    assert not prompt.context_segments
    first_column = prompt.prompt_rows[:, 0]
    torch.testing.assert_close(
        first_column[first_column < processor.config.codebook_size], codes[0]
    )
