# SPDX-License-Identifier: Apache-2.0
"""CPU loading tests for the Fun-CosyVoice3 fine-tuned backbone weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader import loader as sglang_loader
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from torch import nn
from transformers import Qwen2Config

from sglang_omni.models.fun_cosyvoice3 import (
    engine_builder,
    request_builders,
    sglang_model,
)


def init_backbone_stub(
    self: Qwen2ForCausalLM, config: Qwen2Config, quant_config=None, prefix: str = ""
) -> None:
    nn.Module.__init__(self)
    self.model = nn.Module()
    self.model.embed_tokens = nn.Embedding(4, config.hidden_size)


@pytest.mark.parametrize("is_cpu", [True, False])
def test_fine_tuned_weights_load_with_the_backbone_on_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    """The CPU engine failed at startup because llm.pt was reloaded after the load, into layers AMX had already packed."""
    blank_en = tmp_path / "CosyVoice-BlankEN"
    blank_en.mkdir()
    backbone = {"model.norm.weight": torch.zeros(8)}
    save_file(backbone, blank_en / "model.safetensors")
    torch.save({"llm.model.model.norm.weight": torch.ones(8)}, tmp_path / "llm.pt")
    config = Qwen2Config(hidden_size=8, architectures=["Qwen2ForCausalLM"])
    model_config = SimpleNamespace(
        model_path=str(blank_en), revision=None, hf_config=config
    )
    loaded = []
    monkeypatch.setattr(
        sglang_model, "current_platform", SimpleNamespace(is_cpu=lambda: is_cpu)
    )
    monkeypatch.setattr(sglang_model, "get_model", lambda: model_config)
    monkeypatch.setattr(Qwen2ForCausalLM, "__init__", init_backbone_stub)
    monkeypatch.setattr(
        Qwen2ForCausalLM, "load_weights", lambda self, weights: loaded.extend(weights)
    )
    monkeypatch.setattr(sglang_loader, "get_server_args", lambda: None)

    model = sglang_model.FunCosyVoice3SGLangModel(config)
    resolved = sglang_loader.DefaultModelLoader(LoadConfig()).resolve_model_weights(
        model_config, model
    )
    model.load_weights(backbone.items())

    assert [source.weight_files for source in resolved] == [
        (str(blank_en / "model.safetensors"),)
    ]
    if is_cpu:
        assert [(name, tensor.tolist()) for name, tensor in loaded] == [
            ("model.norm.weight", [0.0] * 8),
            ("model.norm.weight", [1.0] * 8),
        ]
        assert model.weight_update_blocked_reason is not None
    else:
        assert [(name, tensor.tolist()) for name, tensor in loaded] == [
            ("model.norm.weight", [0.0] * 8)
        ]
        assert model.weight_update_blocked_reason is None


def test_builder_does_not_reload_the_fine_tuned_weights_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = []

    class StubModel:
        def load_weights(self, weights) -> None:
            loaded.append(weights)

    monkeypatch.setattr(
        engine_builder, "current_platform", SimpleNamespace(is_cpu=lambda: True)
    )
    monkeypatch.setattr(
        engine_builder,
        "SpeechTokenizerV3",
        lambda *args, **kwargs: SimpleNamespace(
            extract_speech_token=lambda audio: None
        ),
    )
    monkeypatch.setattr(
        engine_builder, "SpeakerEncoder", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(engine_builder, "CosyVoice3Tokenizer", lambda path: object())
    monkeypatch.setattr(engine_builder.torch, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        request_builders, "set_cosyvoice3_preprocessing_context", lambda **kwargs: None
    )
    monkeypatch.setattr(engine_builder, "_ENGINE_HEADROOM_BYTES", 0)

    builder = engine_builder.FunCosyVoice3EngineBuilder()
    builder.checkpoint_root = "/tmp"
    builder.before_memory_pool(
        model_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=StubModel(),
                model_config=SimpleNamespace(vocab_size=0),
                pre_model_load_memory=80.0,
                mem_fraction_static=0.85,
                total_gpu_memory_fraction=None,
                kv_cache_bytes=None,
            )
        ),
        checkpoint_dir="/tmp",
        device="cpu",
        gpu_id=0,
        server_args=object(),
    )

    assert loaded == []
