# SPDX-License-Identifier: Apache-2.0
"""The weights of the LLaVA-OneVision-2.5 language model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.models import qwen3_5
from sglang.srt.runtime_context import get_context, get_parallel
from torch import nn
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from sglang_omni.models.llava_onevision2_5.hf_config import LlavaOnevision25Config
from sglang_omni.models.llava_onevision2_5.language_model import (
    LlavaOnevision25LanguageModel,
)


@pytest.mark.parametrize("fault", [None, "missing", "unexpected"])
def test_the_checkpoint_loads_whole_or_not_at_all(
    fault: str | None, checkpoint_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SGLang only logs a weight it does not know, and takes a fused weight for loaded when one of its parts arrived."""
    config = json.loads((checkpoint_directory / "config.json").read_text())
    text_settings = config["text_config"] | {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 96,
        "layer_types": config["text_config"]["layer_types"][:4],
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
    }
    # note (Yanchuan): the text model of transformers names its weights as the checkpoint does, but for the prefix.
    library_model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text_settings))
    weights = {
        name.replace("model.", "model.language_model.", 1): torch.randn(weight.shape)
        for name, weight in library_model.state_dict().items()
    }
    weights["model.visual.layernorm_pre.weight"] = torch.ones(8)
    attention = "model.language_model.layers.3.self_attn"
    parts = [weights[f"{attention}.{part}_proj.weight"] for part in "qkv"]
    if fault == "missing":
        names = ["lm_head.weight", f"{attention}.k_proj.weight"]
        for name in names:
            weights.pop(name)
    elif fault == "unexpected":
        names = ["model.language_model.layers.0.extra.weight", "mtp.norm.weight"]
        weights |= {name: torch.ones(1) for name in names}
    else:
        names = []
    # note (Yanchuan): the rotary embedding holds no weights, and a host without an accelerator has no kernel for it.
    monkeypatch.setattr(qwen3_5, "get_rope", lambda **settings: nn.Identity())
    one_rank = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    with (
        get_context().override_server_args(max_running_requests=2),
        get_parallel().override(
            tp_rank=0, pp_rank=0, attn_tp_rank=0, pp_group=one_rank
        ),
    ):
        model = LlavaOnevision25LanguageModel(
            LlavaOnevision25Config(text_config=text_settings)
        )

    if fault is None:
        model.load_weights(iter(weights.items()))
        assert torch.equal(model.model.layers[3].qkv_proj.weight, torch.cat(parts))
        assert torch.equal(model.lm_head.weight, weights["lm_head.weight"])
    else:
        message = re.escape(f"{fault} weights {names}")
        with pytest.raises(RuntimeError, match=message):
            model.load_weights(iter(weights.items()))
