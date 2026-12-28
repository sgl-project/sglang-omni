# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniCPM-o backbone dispatch in hf_config."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from sglang_omni.models.minicpm_o.hf_config import (
    MiniCPMOConfig,
    checkpoint_uses_hybrid_backbone,
    derive_text_config,
    full_attention_interval,
    is_qwen3_5_moe_backbone,
    text_config_dict,
)

# 40 layers with every fourth one full attention, as a 5.5 checkpoint declares it.
O5_5_LAYER_TYPES = [
    "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
    for index in range(40)
]
# The tokenizer and embedding widths differ by reserved slots; neither is the vocabulary size a test may assume.
O5_5_VOCAB_SIZE = 248168


def o5_5_config(**overrides: object) -> MiniCPMOConfig:
    fields = {
        "attention_bias": False,
        "text_model_type": "qwen3_5_moe_text",
        "layer_types": O5_5_LAYER_TYPES,
        "num_hidden_layers": 40,
        "vocab_size": O5_5_VOCAB_SIZE,
        "vision_config": {"model_type": "siglip_vision_model"},
    }
    fields.update(overrides)
    return MiniCPMOConfig(**fields)


def test_full_attention_interval_from_forty_layers() -> None:
    assert full_attention_interval(O5_5_LAYER_TYPES) == 4


def test_full_attention_interval_accepts_every_layer() -> None:
    assert full_attention_interval(["full_attention"] * 4) == 1


def test_full_attention_interval_is_none_without_layer_types() -> None:
    assert full_attention_interval(None) is None
    assert full_attention_interval([]) is None


def test_full_attention_interval_is_none_for_an_irregular_layout() -> None:
    layer_types = [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
    ]
    assert full_attention_interval(layer_types) is None


def test_full_attention_interval_is_none_without_any_full_layer() -> None:
    assert full_attention_interval(["linear_attention"] * 4) is None


def test_is_qwen3_5_moe_backbone_reads_the_checkpoint_field() -> None:
    assert is_qwen3_5_moe_backbone(o5_5_config())
    assert not is_qwen3_5_moe_backbone(MiniCPMOConfig(attention_bias=False))


def test_text_config_dict_carries_the_interval_for_o5_5() -> None:
    data = text_config_dict(o5_5_config())
    assert data["model_type"] == "qwen3_5_moe_text"
    assert data["architectures"] == ["Qwen3_5MoeForCausalLM"]
    assert data["full_attention_interval"] == 4
    assert data["vocab_size"] == O5_5_VOCAB_SIZE


def test_text_config_dict_drops_omni_sections() -> None:
    data = text_config_dict(o5_5_config())
    for key in ("vision_config", "audio_config", "tts_config", "slice_config"):
        assert key not in data


def test_text_config_dict_keeps_the_dense_backbone_name() -> None:
    data = text_config_dict(MiniCPMOConfig(attention_bias=False, hidden_size=4096))
    assert data["model_type"] == "qwen3"
    assert data["architectures"] == ["Qwen3ForCausalLM"]
    assert "full_attention_interval" not in data


def test_derive_text_config_builds_a_qwen3_config_for_the_dense_backbone() -> None:
    config = derive_text_config(MiniCPMOConfig(attention_bias=False, hidden_size=4096))
    assert isinstance(config, Qwen3Config)
    assert config.hidden_size == 4096


def test_derive_text_config_accepts_the_o5_5_backbone() -> None:
    config = derive_text_config(o5_5_config())
    assert isinstance(config, PretrainedConfig)
    assert config.model_type == "qwen3_5_moe_text"
    assert config.full_attention_interval == 4


def test_get_text_config_uses_the_engine_class_for_the_hybrid_backbone() -> None:
    # note (MayDomine): sglang's attention registry tests the text config's type
    # against its own classes; a plain PretrainedConfig leaves the GDN layers
    # on the full-attention backend, which fails during decode graph capture.
    qwen3_5 = pytest.importorskip("sglang.srt.configs.qwen3_5")
    qwen3_next = pytest.importorskip("sglang.srt.configs.qwen3_next")
    config = o5_5_config().get_text_config()
    assert isinstance(config, qwen3_5.Qwen3_5MoeTextConfig)
    assert isinstance(config, qwen3_next.Qwen3NextConfig)
    assert config.full_attention_interval == 4


def test_get_text_config_keeps_the_outer_config_when_attention_bias_is_not_false() -> (
    None
):
    # note (MayDomine): The talker sets attention_bias=true through
    # json_model_override_args to keep its Llama attention off the hybrid backend.
    config = o5_5_config(attention_bias=True)
    assert config.get_text_config() is config


def test_get_text_config_builds_a_qwen3_config_for_the_dense_backbone() -> None:
    config = MiniCPMOConfig(attention_bias=False, hidden_size=4096)
    assert isinstance(config.get_text_config(), Qwen3Config)


def test_derive_text_config_rejects_an_unknown_backbone() -> None:
    with pytest.raises(NotImplementedError):
        derive_text_config(MiniCPMOConfig(attention_bias=True))


def test_checkpoint_uses_hybrid_backbone_resolves_a_hub_repo_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-local HF repo id loads its config through AutoConfig, not a local Path check."""
    from sglang_omni.models.minicpm_o import hf_config

    calls: list[tuple[str, dict[str, object]]] = []

    class FakeAutoConfig:
        @classmethod
        def register(cls, *args: object, **kwargs: object) -> None:
            pass

        @classmethod
        def from_pretrained(cls, name: str, **kwargs: object) -> MiniCPMOConfig:
            calls.append((name, kwargs))
            return o5_5_config()

    monkeypatch.setattr(hf_config, "AutoConfig", FakeAutoConfig)

    assert checkpoint_uses_hybrid_backbone("openbmb/MiniCPM-o_5_5") is True
    assert calls == [("openbmb/MiniCPM-o_5_5", {})]


def test_checkpoint_uses_hybrid_backbone_handles_an_unresolvable_local_path(
    tmp_path: Path,
) -> None:
    assert checkpoint_uses_hybrid_backbone(tmp_path / "missing") is False


def test_thinker_forwards_3d_mrope_positions_for_the_hybrid_backbone() -> None:
    """5.5 passes forward_batch.mrope_positions into the language model; 4.5 keeps 1D positions."""
    from sglang_omni.models.minicpm_o.components.sglang_thinker import (
        MiniCPMOThinkerForCausalLM,
    )

    def run(hybrid: bool, mrope: torch.Tensor | None) -> torch.Tensor:
        thinker = object.__new__(MiniCPMOThinkerForCausalLM)
        thinker.hybrid_backbone = hybrid
        thinker.is_mrope_enabled = hybrid
        captured: dict[str, torch.Tensor] = {}

        class LanguageModel:
            lm_head = None

            def __call__(self, input_ids, positions, forward_batch, **kwargs):
                captured["positions"] = positions
                return torch.zeros(1, 1)

        thinker.language_model = LanguageModel()
        thinker.logits_processor = lambda *args: captured["positions"]
        positions = torch.arange(4)
        forward_batch = SimpleNamespace(mrope_positions=mrope)
        thinker.forward(torch.arange(4), positions, forward_batch)
        return captured["positions"]

    mrope = torch.arange(12).view(3, 4)
    assert torch.equal(run(True, mrope), mrope)
    linear = torch.arange(4)
    assert torch.equal(run(False, mrope), linear)
