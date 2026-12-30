# SPDX-License-Identifier: Apache-2.0
"""T3 prefix construction and custom weight dispatch on tiny random weights, CPU only.

The SGLang Llama backbone stays stubbed: these tests exercise the T3 additions
(cond encoder, embeddings, position tables and the load_weights dispatch), which
is exactly what the AR engine runs them for.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

pytest.importorskip(
    "chatterbox", reason="the T3 conditioning modules need chatterbox-tts"
)

torch.manual_seed(0)


def init_backbone_stub(self, config, quant_config=None, prefix="") -> None:
    nn.Module.__init__(self)
    self.config = config
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    self.model = SimpleNamespace()


def build_model() -> object:
    from sglang_omni.models.chatterbox import sglang_model
    from sglang_omni.models.chatterbox.hf_config import ChatterboxConfig
    from sglang_omni.models.chatterbox.sglang_model import ChatterboxT3SGLangModel

    config = ChatterboxConfig(num_hidden_layers=1)
    with patch.object(sglang_model.LlamaForCausalLM, "__init__", init_backbone_stub):
        model = ChatterboxT3SGLangModel(config, quant_config=None, prefix="")
    # note: the perceiver's attention carries dropout; serving runs the engine in eval mode.
    model.eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.02)
    return model


def test_cond_prefix_has_the_thirty_four_token_layout() -> None:
    from sglang_omni.models.chatterbox.hf_config import COND_PREFIX_TOKENS

    model = build_model()
    speaker_emb = torch.zeros(1, 256)
    cond_prompt_tokens = torch.zeros(1, 150, dtype=torch.long)
    cond = model.embed_conditioning(speaker_emb, cond_prompt_tokens, 0.5)
    assert cond.shape == (1, COND_PREFIX_TOKENS, 1024)


def test_prefix_rows_carry_cond_text_and_bos() -> None:
    from sglang_omni.models.chatterbox.hf_config import (
        COND_PREFIX_TOKENS,
        SPEECH_BOS_TOKEN_ID,
    )

    model = build_model()
    text_tokens = torch.tensor([[255, 9, 10, 0]], dtype=torch.long)
    speaker_emb = torch.zeros(1, 256)
    prompt_tokens = torch.zeros(1, 150, dtype=torch.long)
    row = model.embed_prefix(speaker_emb, prompt_tokens, 0.5, text_tokens)[0]
    assert row.shape == (COND_PREFIX_TOKENS + 4 + 1, 1024)
    bos = row[-1]
    expected = model.speech_emb(
        torch.full((1, 1), SPEECH_BOS_TOKEN_ID, dtype=torch.long)
    ) + model.speech_pos_emb(torch.zeros(1, 1, dtype=torch.long))
    assert torch.allclose(bos, expected[0])


def test_the_uncond_row_zeroes_text_embeddings_but_keeps_positions() -> None:
    from sglang_omni.models.chatterbox.hf_config import COND_PREFIX_TOKENS

    model = build_model()
    text_tokens = torch.tensor([[255, 9, 10, 0]], dtype=torch.long)
    speaker_emb = torch.zeros(1, 256)
    prompt_tokens = torch.zeros(1, 150, dtype=torch.long)
    cond_row = model.embed_prefix(speaker_emb, prompt_tokens, 0.5, text_tokens)[0]
    uncond_row = model.embed_prefix(
        speaker_emb, prompt_tokens, 0.5, text_tokens, is_uncond=True
    )[0]
    assert cond_row.shape == uncond_row.shape
    assert not torch.allclose(cond_row, uncond_row)
    # note: the uncond row zeroes the text content, so its text segment holds only
    # the position embeddings; the cond row keeps content plus positions.
    positions_only = model.text_pos_emb(torch.arange(text_tokens.shape[1]))
    assert torch.allclose(uncond_row[COND_PREFIX_TOKENS:-1], positions_only)
    plain_text = model.text_emb(text_tokens)[0] + positions_only
    assert torch.allclose(cond_row[COND_PREFIX_TOKENS:-1], plain_text)
    # note: the cond block and the BOS stay identical across the two rows.
    assert torch.allclose(
        cond_row[:COND_PREFIX_TOKENS], uncond_row[:COND_PREFIX_TOKENS]
    )
    assert torch.allclose(cond_row[-1], uncond_row[-1])


def test_generated_token_embeds_continue_the_speech_position_table() -> None:
    model = build_model()
    tokens = torch.tensor([[7, 8]], dtype=torch.long)
    embeds = model.embed_speech_tokens(tokens, start_index=3)
    expected = model.speech_emb(tokens) + model.speech_pos_emb(torch.tensor([[3, 4]]))
    assert torch.allclose(embeds, expected)


def test_load_weights_splits_the_t3_additions_from_the_backbone() -> None:
    pass

    model = build_model()
    speech = torch.randn_like(model.speech_emb.weight)
    speech_pos = torch.randn_like(model.speech_pos_emb.weight)
    lm_head = torch.randn_like(model.lm_head.weight)
    backbone = [("model.layers.0.input_layernorm.weight", torch.ones(1024))]
    seen_backbone: list[tuple[str, torch.Tensor]] = []
    with patch.object(
        type(model).__mro__[1],
        "load_weights",
        lambda self, weights: seen_backbone.extend(weights),
    ):
        model.load_weights(
            [
                ("speech_emb.weight", speech),
                ("speech_pos_emb.weight", speech_pos),
                ("lm_head.weight", lm_head),
                *backbone,
            ]
        )
    assert torch.allclose(model.get_input_embeddings().weight, speech)
    assert torch.allclose(model.speech_pos_emb.weight, speech_pos)
    assert torch.allclose(model.lm_head.weight, lm_head)
    assert seen_backbone == backbone
