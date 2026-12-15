# SPDX-License-Identifier: Apache-2.0
"""Contract and CUDA graph tests for AmphionLive Stage 1 fusion and Thinker."""

from __future__ import annotations

from collections.abc import Iterable
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM as SGLangQwen3ForCausalLM
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM as SGLangQwen35ForCausalLM

from sglang_omni.models.amphionlive.fusion import YIELD_CONTROL_SLOT, DuplexHeads
from sglang_omni.models.amphionlive.reply_text import checked_tool_call
from sglang_omni.models.amphionlive.spec import YieldAudioSpec
from sglang_omni.models.amphionlive.thinker_backbone import (
    AmphionLiveQwen3ForCausalLM,
    AmphionLiveQwen35ForCausalLM,
)
from sglang_omni.models.amphionlive.user_fusion import AudioProjector, UserChannelFusion
from tests.unit_test.fixtures.accelerator import require_cuda


def test_causal_fusion_and_yield_incremental_matches_full() -> None:
    """Step-by-step causal fusion and yield head with history must match full forward."""
    torch.manual_seed(7)
    projector = AudioProjector(input_feature_size=16, hidden_size=32).eval()
    fusion = UserChannelFusion(
        hidden_size=32,
        fusion_hidden_size=16,
        window_frames=7,
        num_layers=2,
        num_heads=4,
        feed_forward_multiplier=2,
        open_user_norm=False,
    ).eval()
    heads = DuplexHeads(
        hidden_size=32,
        encoder_dimension=16,
        fusion_dimension=16,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=YieldAudioSpec(
            audio_dim=16,
            dim=16,
            window_frames=9,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=True,
            banded=True,
        ),
    ).eval()
    assert heads.audio_yield_head is not None
    with torch.no_grad():
        fusion.residual_scale.fill_(0.25)
        fusion.open_user_scale.fill_(0.15)
        heads.audio_yield_head.readout[-1].weight.uniform_(-0.2, 0.2)
        encoder_frames = torch.randn(1, 10, 16)
        text_embeddings = torch.randn(1, 10, 32)
        user_embeddings = projector(encoder_frames)
        is_closed = torch.tensor(
            [[True, True, False, False, True, True, False, True, False, True]]
        )
        fused_full, _ = fusion(text_embeddings, user_embeddings, is_closed)
        residual_logits, _ = heads.audio_yield_head(text_embeddings, encoder_frames)
        real_logits = (
            heads.control_head(text_embeddings)[..., YIELD_CONTROL_SLOT]
            + residual_logits
        )

        fusion_history: torch.Tensor | None = None
        yield_histories: list[torch.Tensor | None] = [None]
        fused_steps: list[torch.Tensor] = []
        for frame_index in range(10):
            fused_step, projected_step = fusion(
                text_embeddings[:, frame_index : frame_index + 1],
                user_embeddings[:, frame_index : frame_index + 1],
                is_closed[:, frame_index : frame_index + 1],
                history=fusion_history,
            )
            fused_steps.append(fused_step)
            fusion_history = (
                projected_step[:, -6:]
                if fusion_history is None
                else torch.cat([fusion_history, projected_step], dim=1)[:, -6:]
            )
            readout = heads.readout_yield_logits_batched(
                text_embeddings[:, frame_index],
                encoder_frames[:, frame_index],
                audio_histories=yield_histories,
                text_frames=[bool(is_closed[0, frame_index])],
                readouts=["real"],
                null_logit_penalties=[0.0],
            )
            yield_histories = readout.audio_histories
            torch.testing.assert_close(
                readout.selected_logits[0],
                real_logits[0, frame_index],
                atol=1e-5,
                rtol=1e-5,
            )
    torch.testing.assert_close(
        fused_full, torch.cat(fused_steps, dim=1), atol=1e-5, rtol=1e-5
    )


def test_checked_tool_call_contract() -> None:
    parsed = checked_tool_call(
        "<tool_call><function=delegate><parameter=task>check logs</parameter></function></tool_call>",
        delegate_mode="steer",
    )
    assert (parsed.name, parsed.arguments, parsed.delegate_mode) == (
        "delegate",
        {"task": "check logs"},
        "steer",
    )
    for malformed in (
        "<tool_call><function=delegate></function>",
        "<tool_call>garbage</tool_call>",
        "<tool_call><function=f><parameter=a>1</parameter><parameter=a>2</parameter></function></tool_call>",
    ):
        with pytest.raises(ValueError):
            checked_tool_call(malformed)


@pytest.mark.parametrize(
    ("model_class", "backbone_class", "norm_name"),
    [
        (
            AmphionLiveQwen3ForCausalLM,
            SGLangQwen3ForCausalLM,
            "model.language_model.norm.weight",
        ),
        (AmphionLiveQwen35ForCausalLM, SGLangQwen35ForCausalLM, "model.norm.weight"),
    ],
)
def test_duplex_head_weight_filter_and_static_decode_buffer(
    monkeypatch: pytest.MonkeyPatch,
    model_class: type[AmphionLiveQwen3ForCausalLM] | type[AmphionLiveQwen35ForCausalLM],
    backbone_class: type[SGLangQwen3ForCausalLM] | type[SGLangQwen35ForCausalLM],
    norm_name: str,
) -> None:
    """Backbone load filters duplex head prefixes and decode binds the static embeds buffer."""
    sample_weights = [
        ("fusion.up_proj.weight", torch.zeros(4, 4)),
        ("control_embedding.weight", torch.zeros(2, 4)),
        ("control_head.weight", torch.zeros(2, 4)),
        ("audio_proj.fc1.weight", torch.zeros(4, 4)),
        ("audio_yield_head.readout.0.weight", torch.zeros(4)),
        ("model.embed_tokens.weight", torch.zeros(8, 4)),
        ("model.language_model.norm.weight", torch.zeros(4)),
    ]
    embedding_layer = torch.nn.Embedding(8, 4)
    loaded_weight_names: list[str] = []

    def capture_weights(
        model_instance: SGLangQwen3ForCausalLM | SGLangQwen35ForCausalLM,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str] | None:
        assert isinstance(model_instance, model_class)
        loaded_weight_names.extend(weight_name for weight_name, _ in weights)
        return (
            set(loaded_weight_names)
            if backbone_class is SGLangQwen35ForCausalLM
            else None
        )

    monkeypatch.setattr(backbone_class, "load_weights", capture_weights)
    monkeypatch.setattr(backbone_class, "__init__", Mock(return_value=None))
    model = model_class(config=Mock())
    torch.nn.Module.__init__(model)
    monkeypatch.setattr(model, "get_input_embeddings", lambda: embedding_layer)
    model.load_weights(sample_weights)
    assert loaded_weight_names == ["model.embed_tokens.weight", norm_name]

    input_ids = torch.tensor([1, 2])
    batch = Mock(spec=ForwardBatch, forward_mode=ForwardMode.DECODE)
    forward = Mock()
    monkeypatch.setattr(backbone_class, "forward", forward)
    model.forward(input_ids, input_ids, batch)
    captured = forward.call_args.kwargs["input_embeds"]
    burst = torch.randn(2, 4)
    model.set_decode_input_embeddings(burst)
    model.forward(input_ids, input_ids, batch)
    assert forward.call_args.kwargs["input_embeds"].data_ptr() == captured.data_ptr()
    assert torch.equal(captured, burst)


@pytest.mark.accelerator
def test_dense_static_decode_embeds_buffer_cuda_graph_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA graph replay reads updated decode embeddings."""
    require_cuda()
    device = torch.device("cuda")

    class StubDenseGraphModel(AmphionLiveQwen3ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed: torch.nn.Embedding = torch.nn.Embedding(
                32, 16, device=device, dtype=torch.bfloat16
            )
            self.head: torch.nn.Linear = torch.nn.Linear(
                16, 32, bias=False, device=device, dtype=torch.bfloat16
            )
            self.pending_decode_embeddings = None
            self.decode_embeddings_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    def fake_super_forward(
        self: StubDenseGraphModel,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> torch.Tensor:
        hidden = input_embeds if input_embeds is not None else self.embed(input_ids)
        return self.head(hidden)

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "forward", fake_super_forward)
    model = StubDenseGraphModel().eval()
    model.ensure_decode_embeddings_buffer(4)
    decode_batch = Mock(spec=ForwardBatch, forward_mode=ForwardMode.DECODE)
    input_ids = torch.tensor([3, 7], dtype=torch.long, device=device)
    positions = torch.tensor([10, 11], dtype=torch.long, device=device)
    replay_output_buffer = torch.empty((2, 32), dtype=torch.bfloat16, device=device)

    model.set_decode_input_embeddings(None)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            warmup_logits = model.forward(
                input_ids=input_ids, positions=positions, forward_batch=decode_batch
            )
            replay_output_buffer.copy_(warmup_logits)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model.forward(
            input_ids=input_ids, positions=positions, forward_batch=decode_batch
        )
        replay_output_buffer.copy_(captured)

    fused_burst = torch.randn((2, 16), device=device, dtype=torch.bfloat16)
    model.set_decode_input_embeddings(fused_burst)
    graph.replay()
    torch.cuda.synchronize()
    assert (
        float(
            (replay_output_buffer.float() - model.head(fused_burst).float()).abs().max()
        )
        <= 1e-4
    )
