from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from transformers import PretrainedConfig

from sglang_omni.models.qwen3_omni.components.sglang_thinker import (
    Qwen3OmniThinkerForCausalLM,
)

EXPERT_PREFIX = "model.layers.0.mlp.experts"


@pytest.mark.parametrize("suffix", ["weight_packed", "weight_scale"])
@pytest.mark.parametrize(
    ("projection", "runtime_stem", "shard"),
    [("gate_proj", "w13", "w1"), ("up_proj", "w13", "w3"), ("down_proj", "w2", "w2")],
)
def test_split_mxfp4_expert_tensors_load_as_bytes(
    suffix: str, projection: str, runtime_stem: str, shard: str
) -> None:
    runtime_name = f"{EXPERT_PREFIX}.{runtime_stem}_{suffix}"
    param = torch.nn.Parameter(torch.empty(3, dtype=torch.uint8), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(runtime_name, param)],
    )
    checkpoint_tensor = torch.tensor([123, 127, 131], dtype=torch.uint8)

    Qwen3OmniThinkerForCausalLM.load_weights(
        thinker,
        [(f"thinker.{EXPERT_PREFIX}.1.{projection}.{suffix}", checkpoint_tensor)],
    )

    param.weight_loader.assert_called_once_with(
        param, checkpoint_tensor, runtime_name, shard_id=shard, expert_id=1
    )


@pytest.mark.parametrize(
    ("suffix", "runtime_dtype", "error"),
    [
        ("weight_packed", None, "has no parameter"),
        ("weight_scale", None, "has no parameter"),
        ("weight_scale", torch.float32, "needs a uint8 parameter"),
        ("weight_scale", torch.uint8, "needs a shard-aware loader"),
        ("weight_packed", torch.uint8, "needs a shard-aware loader"),
    ],
)
def test_split_expert_rejects_incompatible_runtime_parameter(
    suffix: str, runtime_dtype: torch.dtype | None, error: str
) -> None:
    params = {}
    if runtime_dtype is not None:
        params[f"{EXPERT_PREFIX}.w2_{suffix}"] = torch.empty(1, dtype=runtime_dtype)
    else:
        pass
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=params.items,
    )

    with pytest.raises(ValueError, match=error):
        checkpoint_tensor = torch.zeros(1, dtype=torch.uint8)
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [(f"{EXPERT_PREFIX}.1.down_proj.{suffix}", checkpoint_tensor)],
        )


def test_fused_bf16_experts_keep_gate_up_shard_order() -> None:
    runtime_name = f"{EXPERT_PREFIX}.w13_weight"
    param = torch.nn.Parameter(torch.empty(2, 6, 4, dtype=torch.bfloat16))
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(runtime_name, param)],
    )
    checkpoint_tensor = torch.arange(48, dtype=torch.bfloat16).reshape(2, 4, 6)

    Qwen3OmniThinkerForCausalLM.load_weights(
        thinker, [(f"{EXPERT_PREFIX}.gate_up_proj", checkpoint_tensor)]
    )

    calls = param.weight_loader.call_args_list
    assert [(call.args[3], call.args[4]) for call in calls] == [
        ("w1", 0),
        ("w1", 1),
        ("w3", 0),
        ("w3", 1),
    ]
    for call in calls:
        runtime_param, weight, name, shard, expert_id = call.args
        assert runtime_param is param
        assert name == runtime_name
        expected = checkpoint_tensor[expert_id].T.chunk(2)[shard == "w3"]
        torch.testing.assert_close(weight, expected)


@pytest.mark.parametrize("use_default_loader", [False, True])
def test_stacked_attention_requires_shard_aware_loader(
    use_default_loader: bool,
) -> None:
    runtime_name = "model.layers.0.self_attn.qkv_proj.weight"
    runtime_parameter = torch.nn.Parameter(torch.empty(6, 2))
    if use_default_loader:
        runtime_parameter.weight_loader = default_weight_loader
    else:
        pass
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(runtime_name, runtime_parameter)],
    )

    with pytest.raises(ValueError, match="needs a shard-aware loader"):
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [("model.layers.0.self_attn.q_proj.weight", torch.ones(2, 2))],
        )


@pytest.mark.parametrize("suffix", ["weight_packed", "weight_scale"])
def test_split_expert_rejects_out_of_range_expert(suffix: str) -> None:
    param = torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(f"{EXPERT_PREFIX}.w2_{suffix}", param)],
    )

    with pytest.raises(ValueError, match="does not match any configured expert"):
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [
                (
                    f"{EXPERT_PREFIX}.2.down_proj.{suffix}",
                    torch.zeros(1, dtype=torch.uint8),
                )
            ],
        )
    param.weight_loader.assert_not_called()


def test_split_expert_rejects_float_scale_for_byte_parameter() -> None:
    param = torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(f"{EXPERT_PREFIX}.w2_weight_scale", param)],
    )

    with pytest.raises(ValueError, match="must be uint8 E8M0 bytes"):
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [(f"{EXPERT_PREFIX}.1.down_proj.weight_scale", torch.ones(1))],
        )
    param.weight_loader.assert_not_called()


@pytest.mark.parametrize(
    ("projection", "runtime_stem", "shard"),
    [("gate_proj", "w13", "w1"), ("down_proj", "w2", "w2")],
)
def test_split_packed_weight_loads_into_fused_runtime_name(
    projection: str, runtime_stem: str, shard: str
) -> None:
    runtime_name = f"{EXPERT_PREFIX}.{runtime_stem}_weight"
    param = torch.nn.Parameter(torch.empty(3, dtype=torch.uint8), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(runtime_name, param)],
    )
    checkpoint_tensor = torch.tensor([1, 2, 3], dtype=torch.uint8)

    Qwen3OmniThinkerForCausalLM.load_weights(
        thinker,
        [(f"{EXPERT_PREFIX}.1.{projection}.weight_packed", checkpoint_tensor)],
    )

    param.weight_loader.assert_called_once_with(
        param, checkpoint_tensor, runtime_name, shard_id=shard, expert_id=1
    )


def test_split_packed_weight_rejects_non_byte_fused_runtime_name() -> None:
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [
            (f"{EXPERT_PREFIX}.w2_weight", torch.empty(1, dtype=torch.bfloat16))
        ],
    )

    with pytest.raises(ValueError, match="needs a uint8 parameter"):
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [
                (
                    f"{EXPERT_PREFIX}.1.down_proj.weight_packed",
                    torch.zeros(1, dtype=torch.uint8),
                )
            ],
        )


@pytest.mark.parametrize("runtime_suffix", ["weight_packed", "weight"])
def test_split_packed_weight_rejects_float_checkpoint_tensor(
    runtime_suffix: str,
) -> None:
    param = torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(f"{EXPERT_PREFIX}.w2_{runtime_suffix}", param)],
    )

    with pytest.raises(ValueError, match="does not match parameter"):
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [(f"{EXPERT_PREFIX}.1.down_proj.weight_packed", torch.zeros(1))],
        )
    param.weight_loader.assert_not_called()


@pytest.mark.parametrize(
    ("checkpoint_dtype", "runtime_dtype"),
    [(torch.uint8, torch.bfloat16), (torch.float32, torch.int32)],
)
def test_split_packed_weight_rejects_mismatched_dtypes(
    checkpoint_dtype: torch.dtype, runtime_dtype: torch.dtype
) -> None:
    param = torch.nn.Parameter(torch.empty(1, dtype=runtime_dtype), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(f"{EXPERT_PREFIX}.w2_weight_packed", param)],
    )

    with pytest.raises(ValueError, match="does not match parameter"):
        Qwen3OmniThinkerForCausalLM.load_weights(
            thinker,
            [
                (
                    f"{EXPERT_PREFIX}.1.down_proj.weight_packed",
                    torch.zeros(1, dtype=checkpoint_dtype),
                )
            ],
        )
    param.weight_loader.assert_not_called()


def test_split_packed_weight_accepts_integer_packed_format() -> None:
    runtime_name = f"{EXPERT_PREFIX}.w2_weight_packed"
    param = torch.nn.Parameter(torch.empty(1, dtype=torch.int32), requires_grad=False)
    param.weight_loader = Mock()
    thinker = SimpleNamespace(
        config=SimpleNamespace(num_experts=2),
        root_config=PretrainedConfig(),
        is_unused_checkpoint_weight=Qwen3OmniThinkerForCausalLM.is_unused_checkpoint_weight,
        named_parameters=lambda: [(runtime_name, param)],
    )
    checkpoint_tensor = torch.zeros(1, dtype=torch.int32)

    Qwen3OmniThinkerForCausalLM.load_weights(
        thinker, [(f"{EXPERT_PREFIX}.1.down_proj.weight_packed", checkpoint_tensor)]
    )

    param.weight_loader.assert_called_once_with(
        param, checkpoint_tensor, runtime_name, shard_id="w2", expert_id=1
    )
