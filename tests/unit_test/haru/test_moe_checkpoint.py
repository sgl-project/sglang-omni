# SPDX-License-Identifier: Apache-2.0
"""Test that a mixture-of-experts Haru checkpoint loads whole and routes by its bias."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from haru.config import CodecConfig, HeadConfig
from haru.models.haru import AudioProjector
from haru.models.meanflow_head import MeanFlowHead
from haru.models.vibevoice_codec import VibeVoiceCodec
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
from sglang.srt.runtime_context import get_context, get_parallel

from sglang_omni.models.haru.sglang_model import HaruSGLangModel

HIDDEN = 64
EXPERTS = 8
EXPERTS_PER_TOKEN = 2
EXPERT_WIDTH = 32
VOCABULARY = 128
PAD, EOP = 100, 101
RUNNING_REQUESTS = 3
# SGLang builds rotary embeddings for full attention from accelerator kernels, so the CPU model has none.
LAYER_TYPES = ["linear_attention"] * 2
LM = {
    "model_type": "qwen3_5_moe_text",
    "vocab_size": VOCABULARY,
    "hidden_size": HIDDEN,
    "num_hidden_layers": len(LAYER_TYPES),
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "attn_output_gate": True,
    "full_attention_interval": 4,
    "layer_types": LAYER_TYPES,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "mamba_ssm_dtype": "float32",
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [2, 1, 1],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
    "num_experts": EXPERTS,
    "num_experts_per_tok": EXPERTS_PER_TOKEN,
    "moe_intermediate_size": EXPERT_WIDTH,
    "shared_expert_intermediate_size": EXPERT_WIDTH,
    "tie_word_embeddings": False,
}
CODEC = {
    "base_channels": 2,
    "encoder_depths": [1, 1, 1, 1, 1, 1, 1],
    "decoder_depths": [1, 1, 1, 1, 1, 1, 1],
}
HEAD = {"hidden_size": HIDDEN, "num_layers": 1}
RANK_AXES = (
    "tp",
    "pp",
    "dp",
    "attn_tp",
    "attn_dp",
    "attn_cp",
    "moe_ep",
    "moe_tp",
    "moe_dp",
)
GROUP_AXES = (
    "tp",
    "attn_tp",
    "attn_cp",
    "moe_ep",
    "moe_tp",
    "moe_dp",
    "shared_experts_tp",
)
HARU = {
    "model_type": "haru",
    "dtype": "float32",
    "pad_token_id": PAD,
    "eop_token_id": EOP,
    "router_bias": {"tensor": "lm.layers.N.mlp.expert_bias"},
    "lm": LM,
    "codec": CODEC,
    "head": HEAD,
}


@pytest.fixture(autouse=True)
def single_rank_runtime() -> Iterator[None]:
    with (
        get_context().override_server_args(max_running_requests=RUNNING_REQUESTS),
        get_parallel().override(
            **{f"{name}_rank": 0 for name in RANK_AXES},
            **{f"{name}_group": None for name in GROUP_AXES},
            pp_group=SimpleNamespace(
                world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
            ),
        ),
    ):
        yield


def build_model() -> HaruSGLangModel:
    return HaruSGLangModel(Qwen3_5MoeTextConfig(**LM, haru_config=HARU))


def checkpoint() -> dict[str, torch.Tensor]:
    """Random tensors under the names and shapes of the published checkpoint."""
    generator = torch.Generator().manual_seed(0)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator)

    key_width = LM["linear_num_key_heads"] * LM["linear_key_head_dim"]
    value_width = LM["linear_num_value_heads"] * LM["linear_value_head_dim"]
    weights = {
        "lm.embed_tokens.weight": random(VOCABULARY, HIDDEN),
        "lm.norm.weight": random(HIDDEN),
        "lm_head.weight": random(VOCABULARY, HIDDEN),
        "latent_scale": random(),
        "latent_bias": random(),
    }
    for index in range(len(LAYER_TYPES)):
        layer = f"lm.layers.{index}"
        weights |= {
            f"{layer}.input_layernorm.weight": random(HIDDEN),
            f"{layer}.post_attention_layernorm.weight": random(HIDDEN),
            f"{layer}.mlp.gate.weight": random(EXPERTS, HIDDEN),
            f"{layer}.mlp.expert_bias": random(EXPERTS),
            f"{layer}.mlp.experts.gate_up_proj": random(
                EXPERTS, 2 * EXPERT_WIDTH, HIDDEN
            ),
            f"{layer}.mlp.experts.down_proj": random(EXPERTS, HIDDEN, EXPERT_WIDTH),
            f"{layer}.mlp.shared_expert.gate_proj.weight": random(EXPERT_WIDTH, HIDDEN),
            f"{layer}.mlp.shared_expert.up_proj.weight": random(EXPERT_WIDTH, HIDDEN),
            f"{layer}.mlp.shared_expert.down_proj.weight": random(HIDDEN, EXPERT_WIDTH),
            f"{layer}.mlp.shared_expert_gate.weight": random(1, HIDDEN),
        }
        weights |= {
            f"{layer}.linear_attn.in_proj_qkv.weight": random(
                2 * key_width + value_width, HIDDEN
            ),
            f"{layer}.linear_attn.in_proj_z.weight": random(value_width, HIDDEN),
            f"{layer}.linear_attn.in_proj_a.weight": random(
                LM["linear_num_value_heads"], HIDDEN
            ),
            f"{layer}.linear_attn.in_proj_b.weight": random(
                LM["linear_num_value_heads"], HIDDEN
            ),
            f"{layer}.linear_attn.conv1d.weight": random(
                2 * key_width + value_width, 1, LM["linear_conv_kernel_dim"]
            ),
            f"{layer}.linear_attn.out_proj.weight": random(HIDDEN, value_width),
            f"{layer}.linear_attn.norm.weight": random(LM["linear_value_head_dim"]),
            f"{layer}.linear_attn.A_log": random(LM["linear_num_value_heads"]),
            f"{layer}.linear_attn.dt_bias": random(LM["linear_num_value_heads"]),
        }
    for prefix, module in (
        ("model_audio_proj", AudioProjector(64, HIDDEN)),
        ("user_audio_proj", AudioProjector(64, HIDDEN)),
        ("head", MeanFlowHead(HeadConfig(**HEAD))),
        ("codec", VibeVoiceCodec(CodecConfig(**CODEC))),
    ):
        weights |= {
            f"{prefix}.{name}": random(*tensor.shape)
            for name, tensor in module.state_dict().items()
        }
    return weights


def test_every_checkpoint_tensor_reaches_the_model() -> None:
    model = build_model()
    weights = checkpoint()

    loaded = model.load_weights(iter(weights.items()))

    assert "lm_head.weight" in loaded
    torch.testing.assert_close(model.lm_head.weight, weights["lm_head.weight"])
    torch.testing.assert_close(
        model.stream_weight, weights["lm_head.weight"][[PAD, EOP]]
    )
    for index, layer in enumerate(model.lm.layers):
        mlp = layer.mlp
        name = f"lm.layers.{index}.mlp"
        assert mlp.expert_bias.dtype == torch.float32
        torch.testing.assert_close(mlp.expert_bias, weights[f"{name}.expert_bias"])
        torch.testing.assert_close(mlp.gate.weight, weights[f"{name}.gate.weight"])
        torch.testing.assert_close(
            mlp.experts.w13_weight, weights[f"{name}.experts.gate_up_proj"]
        )
        torch.testing.assert_close(
            mlp.experts.w2_weight, weights[f"{name}.experts.down_proj"]
        )
    speech = model.state_dict()
    for name, tensor in weights.items():
        if not name.startswith(("lm.", "lm_head.")):
            torch.testing.assert_close(speech[name], tensor)
        else:
            pass


@pytest.mark.parametrize(
    "name", ["lm.layers.1.mlp.expert_bias", "lm_head.weight", "head.extra.weight"]
)
def test_a_checkpoint_that_does_not_match_the_model_is_refused(name: str) -> None:
    weights = checkpoint()
    if name in weights:
        weights.pop(name)
    else:
        weights[name] = torch.zeros(1)

    with pytest.raises(ValueError, match=name.rsplit(".", 1)[0]):
        build_model().load_weights(iter(weights.items()))


def test_bias_selects_experts_and_unbiased_logits_weigh_them() -> None:
    model = build_model()
    model.load_weights(iter(checkpoint().items()))
    mlp = model.lm.layers[0].mlp
    hidden = torch.randn(16, HIDDEN, generator=torch.Generator().manual_seed(2))
    logits = F.linear(hidden, mlp.gate.weight)
    experts = torch.topk(
        logits + mlp.expert_bias, EXPERTS_PER_TOKEN, dim=-1, sorted=False
    ).indices
    weights = logits.gather(-1, experts).softmax(-1)
    unbiased = torch.topk(logits, EXPERTS_PER_TOKEN, dim=-1).indices

    routed = mlp.topk(hidden, mlp.gate(hidden)[0])

    assert not torch.equal(experts.sort(-1).values, unbiased.sort(-1).values)
    assert torch.equal(routed.topk_ids, experts.int())
    assert torch.equal(routed.topk_weights, weights)


def test_the_frame_buffer_holds_a_row_for_every_running_request() -> None:
    assert build_model().frame_embeddings.shape == (RUNNING_REQUESTS, HIDDEN)


def test_a_tied_model_refuses_a_separate_output_head() -> None:
    lm = {**LM, "tie_word_embeddings": True}
    model = HaruSGLangModel(Qwen3_5MoeTextConfig(**lm, haru_config={**HARU, "lm": lm}))
    weights = checkpoint()

    with pytest.raises(ValueError, match="lm_head.weight"):
        model.load_weights(iter(weights.items()))


def test_bfloat16_router_computes_float32_logits_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compute float32 router logits once from bfloat16 hidden states."""
    checkpoint_weights = {
        name: (
            tensor if name.endswith("mlp.expert_bias") else tensor.to(torch.bfloat16)
        )
        for name, tensor in checkpoint().items()
    }
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        bfloat16_haru = {**HARU, "dtype": "bfloat16"}
        model = HaruSGLangModel(Qwen3_5MoeTextConfig(**LM, haru_config=bfloat16_haru))
        model.load_weights(iter(checkpoint_weights.items()))
    finally:
        torch.set_default_dtype(previous_dtype)

    for layer_index, layer in enumerate(model.lm.layers):
        mlp = layer.mlp
        assert mlp.gate.weight.dtype == torch.float32
        expected_gate_weight = checkpoint_weights[
            f"lm.layers.{layer_index}.mlp.gate.weight"
        ].float()
        assert torch.equal(mlp.gate.weight, expected_gate_weight)

    mlp = model.lm.layers[0].mlp
    hidden_states = torch.randn(
        16, HIDDEN, generator=torch.Generator().manual_seed(2)
    ).to(torch.bfloat16)
    expected_logits = F.linear(hidden_states.float(), mlp.gate.weight)
    expected_experts = torch.topk(
        expected_logits + mlp.expert_bias,
        EXPERTS_PER_TOKEN,
        dim=-1,
        sorted=False,
    ).indices
    expected_weights = expected_logits.gather(-1, expected_experts).softmax(-1)

    linear_call_count = 0
    real_linear = F.linear

    def counted_linear(
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nonlocal linear_call_count
        linear_call_count += 1
        return real_linear(input_tensor, weight, bias)

    monkeypatch.setattr(F, "linear", counted_linear)
    router_logits, router_bias = mlp.gate(hidden_states)
    routed = mlp.topk(hidden_states, router_logits)

    assert linear_call_count == 1
    assert router_bias is None
    assert router_logits.dtype == torch.float32
    assert torch.equal(router_logits, expected_logits)
    assert torch.equal(routed.topk_ids, expected_experts.int())
    assert torch.equal(routed.topk_weights, expected_weights)


def test_biased_topk_rejects_bfloat16_router_logits() -> None:
    model = build_model()
    model.load_weights(iter(checkpoint().items()))
    mlp = model.lm.layers[0].mlp
    hidden_states = torch.randn(
        4, HIDDEN, generator=torch.Generator().manual_seed(3)
    ).to(torch.bfloat16)
    bfloat16_logits = torch.randn(
        4, EXPERTS, generator=torch.Generator().manual_seed(4)
    ).to(torch.bfloat16)

    with pytest.raises(AssertionError, match="float32"):
        mlp.topk(hidden_states, bfloat16_logits)
