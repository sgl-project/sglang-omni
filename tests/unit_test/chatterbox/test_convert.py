# SPDX-License-Identifier: Apache-2.0
"""The T3 to serving checkpoint conversion."""

from __future__ import annotations

import json

import torch
from safetensors.torch import load_file, save_file

from sglang_omni.models.chatterbox.convert import convert_checkpoint, rename_t3_key


def test_keys_map_to_the_serving_names() -> None:
    assert rename_t3_key("tfmr.layers.3.self_attn.q_proj.weight") == (
        "model.layers.3.self_attn.q_proj.weight"
    )
    assert rename_t3_key("tfmr.norm.weight") == "model.norm.weight"
    assert rename_t3_key("speech_head.weight") == "lm_head.weight"
    assert rename_t3_key("text_emb.weight") == "text_emb.weight"
    assert rename_t3_key("speech_pos_emb.emb.weight") == "speech_pos_emb.weight"
    assert rename_t3_key("text_pos_emb.emb.weight") == "text_pos_emb.weight"
    assert rename_t3_key("cond_enc.spkr_enc.weight") == "cond_enc.spkr_enc.weight"
    assert rename_t3_key("tfmr.embed_tokens.weight") is None
    assert rename_t3_key("text_head.weight") is None


def test_conversion_writes_the_serving_checkpoint(tmp_path) -> None:
    (tmp_path / "input").mkdir()
    state = {
        "tfmr.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4),
        "tfmr.norm.weight": torch.ones(4),
        "tfmr.embed_tokens.weight": torch.zeros(8, 4),
        "text_head.weight": torch.zeros(3, 4),
        "speech_head.weight": torch.zeros(5, 4),
        "speech_emb.weight": torch.zeros(5, 4),
        "speech_pos_emb.emb.weight": torch.zeros(6, 4),
        "text_pos_emb.emb.weight": torch.zeros(6, 4),
        "cond_enc.spkr_enc.weight": torch.zeros(4, 3),
    }
    save_file(state, str(tmp_path / "input" / "t3_mtl23ls_v2.safetensors"))
    for component in (
        "s3gen.pt",
        "ve.pt",
        "mtl_tokenizer.json",
        "grapheme_mtl_merged_expanded_v1.json",
        "Cangjie5_TC.json",
        "conds.pt",
    ):
        (tmp_path / "input" / component).write_bytes(b"x")
    output = tmp_path / "output"

    convert_checkpoint(tmp_path / "input", output)

    converted = load_file(str(output / "model.safetensors"))
    assert set(converted) == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
        "speech_emb.weight",
        "speech_pos_emb.weight",
        "text_pos_emb.weight",
        "cond_enc.spkr_enc.weight",
    }
    config = json.loads((output / "config.json").read_text())
    assert config["architectures"] == ["ChatterboxMultilingualTTS"]
    assert config["model_type"] == "chatterbox_tts"
    assert config["chatterbox_components"] == [
        "s3gen.pt",
        "ve.pt",
        "mtl_tokenizer.json",
        "grapheme_mtl_merged_expanded_v1.json",
        "Cangjie5_TC.json",
        "conds.pt",
    ]
    for component in config["chatterbox_components"]:
        assert (output / component).exists()


def test_a_wrapped_state_unwraps(tmp_path) -> None:
    from sglang_omni.models.chatterbox.convert import unwrap_t3_state

    inner = {"tfmr.norm.weight": torch.ones(2)}
    assert unwrap_t3_state({"model": [inner]}) is inner
    assert unwrap_t3_state(inner) is inner
