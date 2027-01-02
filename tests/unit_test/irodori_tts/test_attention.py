# SPDX-License-Identifier: Apache-2.0
"""The packed text backbones and latent encoders match padded and one-row runs."""

from __future__ import annotations

import threading

import pytest
import torch
from transformers import AutoConfig, AutoModel

from sglang_omni.models.irodori_tts.attention import (
    flash_kernels,
    pack_rows,
    unpack_rows,
    varlen_layout,
)
from sglang_omni.models.irodori_tts.encoders import TextBackbone
from sglang_omni.models.irodori_tts.model import Conditions
from tests.unit_test.irodori_tts.tiny import tiny_model, tiny_text_encoder_config

# note (XXXXRT666): longer than the tiny backbone's 8-token half window, so its sliding-window layers mask
LENGTHS = [5, 21, 13]


def test_packed_text_backbone_matches_transformers_on_the_padded_batch() -> None:
    torch.manual_seed(0)
    # note (XXXXRT666): every second layer uses the sliding window here
    fields = {**tiny_text_encoder_config(), "global_attn_every_n_layers": 2}
    backbone = TextBackbone(fields).eval()
    for parameter in backbone.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    model_type = fields.pop("model_type")
    padded_backbone = AutoModel.from_config(
        AutoConfig.for_model(model_type, **fields), attn_implementation="sdpa"
    ).eval()
    padded_backbone.load_state_dict(backbone.backbone.state_dict())
    assert "sliding_attention" in padded_backbone.config.layer_types
    width = max(LENGTHS)
    token_ids = torch.randint(4, 50, (len(LENGTHS), width))
    token_mask = torch.arange(width)[None] < torch.tensor(LENGTHS)[:, None]
    with torch.inference_mode():
        packed = backbone(token_ids, varlen_layout(LENGTHS, width, torch.device("cpu")))
        padded = padded_backbone(
            input_ids=token_ids, attention_mask=token_mask
        ).last_hidden_state
    torch.testing.assert_close(packed[token_mask], padded[token_mask])
    assert not packed[~token_mask].any()


def test_packed_speaker_encoder_matches_one_row_at_a_time() -> None:
    torch.manual_seed(0)
    model = tiny_model()
    width = max(LENGTHS)
    latents = torch.randn(len(LENGTHS), width, model.config.latent_dim)
    frame_mask = torch.arange(width)[None] < torch.tensor(LENGTHS)[:, None]
    with torch.inference_mode():
        batch_states, batch_mask = model.encode_speaker(latents, frame_mask, LENGTHS)
        for row, length in enumerate(LENGTHS):
            states, mask = model.encode_speaker(
                latents[row : row + 1, :length],
                frame_mask[row : row + 1, :length],
                [length],
            )
            tokens = states.shape[1]
            torch.testing.assert_close(batch_states[row, :tokens], states[0])
            assert torch.equal(batch_mask[row, :tokens], mask[0])
            assert not batch_mask[row, tokens:].any()


@pytest.fixture
def require_cuda_flash() -> None:
    if not (
        torch.cuda.is_available()
        and flash_kernels(torch.device("cuda"), torch.bfloat16) is not None
    ):
        pytest.skip("needs FlashAttention")


@pytest.mark.accelerator
@pytest.mark.usefixtures("require_cuda_flash")
def test_graphed_text_backbone_matches_eager_runs_within_a_bucket() -> None:
    torch.manual_seed(0)
    fields = {**tiny_text_encoder_config(), "global_attn_every_n_layers": 2}
    backbone = TextBackbone(fields).eval()
    for parameter in backbone.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    backbone = backbone.to("cuda", torch.bfloat16)
    device = torch.device("cuda")
    with torch.inference_mode():
        for lengths in ([5, 21, 13], [30], [2, 9, 1, 17], [21, 13, 5]):
            width = max(lengths)
            token_ids = torch.randint(4, 50, (len(lengths), width), device=device)
            layout = varlen_layout(lengths, width, device)
            graphed = backbone(token_ids, layout)
            eager = unpack_rows(
                backbone.packed_forward(pack_rows(token_ids, layout), layout),
                layout,
                len(lengths),
            )
            torch.testing.assert_close(graphed, eager)
    assert sorted(backbone.graphs.graphs) == [(32, 1), (32, 4), (64, 4)]


def test_condition_projection_matches_each_blocks_own_modules() -> None:
    model = tiny_model()
    text = torch.randn(2, 7, model.config.text_dim)
    speaker = torch.randn(2, 4, model.config.speaker_dim)
    conditions = Conditions(
        text=text,
        text_mask=torch.ones(2, 7, dtype=torch.bool),
        speaker=speaker,
        speaker_mask=torch.ones(2, 4, dtype=torch.bool),
        voice=None,
        voice_mask=None,
        style=None,
        style_mask=None,
        prefix=None,
        prefix_mask=None,
        prefix_positions=None,
    )
    with torch.inference_mode():
        projected = model.project_context(conditions)
        assert sorted(projected) == ["speaker", "text"]
        for name, states in (("text", text), ("speaker", speaker)):
            for layer, block in enumerate(model.blocks):
                attention = block.attention
                shape = (*states.shape[:2], attention.heads, attention.head_dim)
                keys = attention.k_norm(
                    attention.get_submodule(f"wk_{name}")(states).view(shape)
                )
                values = attention.get_submodule(f"wv_{name}")(states).view(shape)
                torch.testing.assert_close(projected[name].keys[layer], keys)
                torch.testing.assert_close(projected[name].values[layer], values)


@pytest.mark.accelerator
@pytest.mark.usefixtures("require_cuda_flash")
def test_encoder_graphs_capture_while_another_thread_uses_the_gpu() -> None:
    torch.manual_seed(0)
    backbone = (
        TextBackbone(tiny_text_encoder_config()).eval().to("cuda", torch.bfloat16)
    )
    device = torch.device("cuda")
    stop = threading.Event()
    errors = []

    def busy() -> None:
        # note (XXXXRT666): what the decoder stage's thread does meanwhile: allocate, copy in from pinned memory and read back on its own stream
        stream = torch.cuda.Stream(device)
        try:
            with torch.cuda.stream(stream):
                size = 1024
                while not stop.is_set():
                    staged = torch.arange(size, dtype=torch.float32).pin_memory()
                    on_device = staged.to(device, non_blocking=True)
                    (on_device * 2).sum().cpu()
                    size = size * 2 if size < 1 << 22 else 1024
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=busy)
    worker.start()
    try:
        with torch.inference_mode():
            for count in (3, 40, 70, 100, 150, 200):
                layout = varlen_layout([count], count, device)
                backbone(torch.randint(4, 50, (1, count), device=device), layout)
    finally:
        stop.set()
        worker.join()
    assert not errors
    assert len(backbone.graphs.graphs) == 6


def test_combined_captions_match_separate_voice_and_style_calls() -> None:
    torch.manual_seed(0)
    model = tiny_model()
    voice_ids = torch.tensor([[1, 10, 11, 12, 3, 3], [1, 13, 14, 3, 3, 3]])
    voice_lengths = [4, 3]
    style_ids = torch.tensor([[1, 20, 21, 22, 23, 24]])
    style_lengths = [6]
    combined_ids = torch.cat((voice_ids, style_ids), dim=0)
    combined_lengths = voice_lengths + style_lengths
    combined_mask = torch.arange(6)[None] < torch.tensor(combined_lengths)[:, None]
    with torch.inference_mode():
        voice_joint, style_joint = model.encode_captions(
            combined_ids, combined_mask, combined_lengths, voice_count=2
        )
        voice_only, none_style = model.encode_captions(
            voice_ids[:, :4], combined_mask[:2, :4], voice_lengths, voice_count=2
        )
        none_voice, style_only = model.encode_captions(
            style_ids, combined_mask[2:], style_lengths, voice_count=0
        )
    assert none_style is None and none_voice is None
    assert voice_joint is not None and voice_only is not None
    assert style_joint is not None and style_only is not None
    torch.testing.assert_close(voice_joint, voice_only)
    torch.testing.assert_close(style_joint, style_only)
