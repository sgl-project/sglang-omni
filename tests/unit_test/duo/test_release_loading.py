# SPDX-License-Identifier: Apache-2.0
"""Duo loads from the released checkpoints: Intent merges its adapter at load."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.duo.intent_srt import merged_intent_weights


def test_intent_merge_follows_peft_on_the_resized_vocabulary(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    hidden, vocab, adapted_vocab, rank = 16, 12, 10, 2
    base = {
        "model.language_model.embed_tokens.weight": torch.randn(
            vocab, hidden, generator=generator
        ).bfloat16(),
        "lm_head.weight": torch.randn(vocab, hidden, generator=generator).bfloat16(),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(
            hidden, hidden, generator=generator
        ).bfloat16(),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(
            hidden, hidden, generator=generator
        ).bfloat16(),
    }
    save_file(base, tmp_path / "model-00001.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model-00001.safetensors" for name in base}})
    )
    adapter = {
        "lm_head.lora_A.weight": torch.randn(rank, hidden, generator=generator),
        "lm_head.lora_B.weight": torch.randn(adapted_vocab, rank, generator=generator),
        "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            rank, hidden, generator=generator
        ),
        "model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
            hidden, rank, generator=generator
        ),
        "model.language_model.embed_tokens.token_adapter.trainable_tokens_delta": torch.randn(
            2, hidden, generator=generator
        ),
    }
    adapter = {name: tensor.bfloat16() for name, tensor in adapter.items()}
    config = {"r": rank, "lora_alpha": 4, "trainable_token_indices": [9, 7]}

    merged = dict(merged_intent_weights(tmp_path, adapter, config))

    embeddings = merged["model.language_model.embed_tokens.weight"]
    assert embeddings.shape == (adapted_vocab, hidden)
    assert torch.equal(
        embeddings[:7], base["model.language_model.embed_tokens.weight"][:7]
    )
    assert torch.equal(
        embeddings[[9, 7]],
        adapter[
            "model.language_model.embed_tokens.token_adapter.trainable_tokens_delta"
        ],
    )
    for module, rows in (
        ("lm_head", adapted_vocab),
        ("model.language_model.layers.0.self_attn.q_proj", hidden),
    ):
        delta = (
            adapter[f"{module}.lora_B.weight"].float()
            @ adapter[f"{module}.lora_A.weight"].float()
        ) * 2
        expected = base[f"{module}.weight"][:rows].clone()
        expected += delta.bfloat16()
        assert torch.equal(merged[f"{module}.weight"], expected)
    assert torch.equal(
        merged["model.language_model.layers.0.mlp.up_proj.weight"],
        base["model.language_model.layers.0.mlp.up_proj.weight"],
    )
