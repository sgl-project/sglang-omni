# SPDX-License-Identifier: Apache-2.0
"""Checkpoint weight routing and hidden-state forwarding."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from torch import nn

from sglang_omni.models.dots_tts import sglang_model
from sglang_omni.models.dots_tts.hf_config import DotsTTSConfig
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel


class RecordingBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received: list[tuple[str, torch.Tensor]] = []

    def load_weights(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        self.received = list(weights)


def test_weight_loader_routes_every_checkpoint_namespace() -> None:
    class Flow(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for root in (
                "patch_encoder",
                "hidden_proj",
                "latent_proj",
                "coordinate_proj",
                "xvec_proj",
                "velocity_field_predictor",
                "eos_proj",
            ):
                setattr(self, root, nn.Linear(1, 1, bias=False))

    model = DotsTTSSGLangModel.__new__(DotsTTSSGLangModel)
    nn.Module.__init__(model)
    model.qwen2 = RecordingBackbone()
    model.config = SimpleNamespace(org_vocab_size=1)
    model.flow = Flow()
    flow_weights = [
        (name, torch.full_like(parameter, float(index + 1)))
        for index, (name, parameter) in enumerate(model.flow.named_parameters())
    ]
    codec_weights = [
        (f"{root}.unused", torch.ones(1))
        for root in (
            "audio_encoder",
            "dec_mi_layer",
            "decoder",
            "enc_mi_layer",
            "model",
            "post_proj",
            "pre_proj",
            "resample",
        )
    ]

    loaded = model.load_weights(
        [
            ("llm.model.embed_tokens.weight", torch.tensor([11.0])),
            *flow_weights,
            *codec_weights,
        ]
    )

    assert [name for name, tensor in model.qwen2.received] == [
        "model.embed_tokens.weight"
    ]
    assert loaded == {
        *(f"flow.{name}" for name, tensor in flow_weights),
    }
    for index, (_name, parameter) in enumerate(model.flow.named_parameters()):
        torch.testing.assert_close(
            parameter,
            torch.full_like(parameter, float(index + 1)),
        )

    name, parameter = next(iter(model.flow.named_parameters()))
    partial_weight = torch.full_like(parameter, 99.0)
    assert model.load_weights([(name, partial_weight)]) == {f"flow.{name}"}
    torch.testing.assert_close(parameter, partial_weight)

    with pytest.raises(AssertionError, match="Unexpected dots.tts checkpoint weight"):
        model.load_weights([("new_acoustic_block.weight", torch.ones(1, 1))])


class TransformerOnlyBackbone(nn.Module):
    def __init__(self, hidden: torch.Tensor | None) -> None:
        super().__init__()
        self.received_proxy_tensors: PPProxyTensors | None = None
        self.hidden = hidden
        self.received_embeddings: torch.Tensor | None = None

    def model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
        pp_proxy_tensors: PPProxyTensors | None,
    ) -> torch.Tensor:
        self.received_proxy_tensors = pp_proxy_tensors
        self.received_embeddings = input_embeds
        return input_embeds if self.hidden is None else self.hidden


def forward_model(hidden: torch.Tensor | None) -> DotsTTSSGLangModel:
    model = DotsTTSSGLangModel.__new__(DotsTTSSGLangModel)
    nn.Module.__init__(model)
    model.qwen2 = TransformerOnlyBackbone(hidden)
    return model


@pytest.mark.parametrize("explicit", [False, True])
def test_forward_prefill_skips_lm_head_and_keeps_full_hidden_rows(
    explicit: bool,
) -> None:
    hidden = torch.arange(12.0).reshape(6, 2)
    model = forward_model(hidden)
    embeds = torch.zeros(6, 2)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: True),
        input_embeds=None if explicit else embeds,
        extend_seq_lens=torch.tensor([4, 2]),
    )

    proxy_tensors = PPProxyTensors({"hidden_states": hidden})
    output = model.forward(
        pp_proxy_tensors=proxy_tensors,
        input_ids=torch.zeros(6, dtype=torch.long),
        positions=torch.arange(6),
        forward_batch=batch,
        input_embeds=embeds if explicit else None,
    )
    assert model.language_model is model.qwen2

    assert isinstance(output, LogitsProcessorOutput)
    torch.testing.assert_close(output.hidden_states, hidden)
    assert output.next_token_logits.shape == (2, 1)
    assert model.qwen2.received_embeddings is embeds
    assert model.qwen2.received_proxy_tensors is proxy_tensors


def test_forward_decode_skips_lm_head_and_returns_per_request_rows() -> None:
    hidden = torch.arange(6.0).reshape(3, 2)
    model = forward_model(hidden)
    embeds = torch.zeros(3, 2)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: False),
        input_embeds=embeds,
    )

    output = model.forward(
        input_ids=torch.zeros(3, dtype=torch.long),
        positions=torch.arange(3),
        forward_batch=batch,
        input_embeds=embeds,
    )

    assert isinstance(output, LogitsProcessorOutput)
    torch.testing.assert_close(output.hidden_states, hidden)
    assert output.next_token_logits.shape == (3, 1)


def test_graph_feedback_buffer_routes_decode_input_embeds() -> None:
    model = forward_model(None)
    model.qwen2.config = SimpleNamespace(hidden_size=4)
    model.qwen2.weight = nn.Parameter(torch.zeros(1))
    assert model.graph_feedback_buffer is None
    model.enable_graph_feedback(3)
    buffer = model.graph_feedback_buffer
    assert buffer is not None and buffer.shape == (3, 4)

    buffer[:2].copy_(torch.full((2, 4), 8.0))
    decode_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True, is_extend=lambda: False),
        input_embeds=None,
    )
    output = model.forward(torch.tensor([1, 2]), torch.tensor([0, 0]), decode_batch)
    torch.testing.assert_close(output.hidden_states, torch.full((2, 4), 8.0))
    assert model.qwen2.received_embeddings.data_ptr() == buffer.data_ptr()

    prefill_embeds = torch.full((1, 4), 2.0)
    prefill_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: False, is_extend=lambda: True),
        input_embeds=prefill_embeds,
        extend_seq_lens=torch.tensor([1]),
    )
    output = model.forward(torch.tensor([3]), torch.tensor([0]), prefill_batch)
    torch.testing.assert_close(output.hidden_states, prefill_embeds)
    assert model.qwen2.received_embeddings is prefill_embeds


@pytest.mark.parametrize("overlay", [False, True], ids=["standalone", "overlay"])
def test_short_embeddings_require_explicit_overlay_padding(
    overlay: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = DotsTTSConfig(
        llm_config={"vocab_size": 3, "hidden_size": 2}, name_or_path=str(tmp_path)
    )
    if overlay:
        config.allow_short_embed_padding = True
    else:
        pass
    backbone = RecordingBackbone()
    backbone.config = config.llm_config
    monkeypatch.setattr(sglang_model, "Qwen2ForCausalLM", Mock(return_value=backbone))
    monkeypatch.setattr(sglang_model, "DotsTTSFlowHead", Mock(return_value=nn.Module()))
    model = DotsTTSSGLangModel(config)
    if not overlay:
        with pytest.raises(ValueError, match="Embedding has 2 rows; expected 3"):
            model.load_weights([("llm.model.embed_tokens.weight", torch.ones(2, 2))])
        assert not backbone.received
        return
    else:
        pass
    loaded = model.load_weights(
        [
            ("llm.model.embed_tokens.weight", torch.ones(2, 2)),
            ("llm.lm_head.weight", torch.ones(2, 2)),
        ]
    )

    assert loaded == set()
    [(name, tensor)] = model.qwen2.received
    assert name == "model.embed_tokens.weight"
    torch.testing.assert_close(
        tensor, torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    )
