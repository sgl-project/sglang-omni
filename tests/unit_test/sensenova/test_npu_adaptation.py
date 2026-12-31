# SPDX-License-Identifier: Apache-2.0
"""Exercise Ascend NPU adaptation paths in vendored SenseNova modules."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang")

import torch
import torch.nn.functional as F

from sglang_omni.vendor.sensenova_u1 import modeling_neo_chat, modeling_qwen3


@pytest.mark.parametrize("axis", ["time", "height", "width"])
@torch.no_grad()
def test_npu_rope_preserves_grouped_heads_and_axis_slices(
    axis: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(19)

    def heads(count: int) -> torch.Tensor:
        values = torch.randn(
            2, 17, count, 64, generator=generator, dtype=torch.bfloat16
        )
        if axis == "time":
            return values.transpose(1, 2)
        else:
            return values.chunk(2, dim=-1)[int(axis == "width")].transpose(1, 2)

    query, key = heads(32), heads(8)
    angles = torch.randn(2, 17, query.size(-1), generator=generator)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    inputs = query, key, cos, sin
    originals = [tensor.clone() for tensor in inputs]
    expected = modeling_qwen3.apply_rotary_pos_emb(*inputs)
    calls = []

    def rotary_mul(
        values: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, rotary_mode: str
    ) -> torch.Tensor:
        assert rotary_mode == "half"
        assert values.is_contiguous()
        assert cosine.shape == sine.shape == (2, 17, 1, query.size(-1))
        calls.append(values.size(2))
        first, second = values.chunk(2, dim=-1)
        return values * cosine + torch.cat((-second, first), dim=-1) * sine

    monkeypatch.setattr(modeling_qwen3, "USE_NPU_FUSED_ROPE", True)
    monkeypatch.setattr(torch.ops, "npu", SimpleNamespace(npu_rotary_mul=rotary_mul))
    with patch.object(torch.Tensor, "device", SimpleNamespace(type="npu")):
        actual = modeling_qwen3.apply_rotary_pos_emb(*inputs)
    assert calls == [32, 8]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(list(inputs), originals, rtol=0, atol=0)


@torch.no_grad()
def test_npu_rope_fallback_and_kernel_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    query = torch.ones(1, 4, 7, 32, dtype=torch.bfloat16)
    key = query[:, :2]
    cos = torch.zeros(1, 7, 32, dtype=query.dtype)
    sin = torch.ones_like(cos)
    inputs = query, key, cos, sin
    expected = modeling_qwen3.apply_rotary_pos_emb(*inputs)
    rotary_mul = Mock(side_effect=RuntimeError("NPU execution failed"))
    backend = SimpleNamespace(npu_rotary_mul=rotary_mul)
    monkeypatch.setattr(torch.ops, "npu", backend)
    monkeypatch.setattr(modeling_qwen3, "USE_NPU_FUSED_ROPE", True)
    modeling_qwen3.apply_rotary_pos_emb(*inputs)
    with patch.object(torch.Tensor, "device", SimpleNamespace(type="npu")):
        with patch.object(modeling_qwen3, "USE_NPU_FUSED_ROPE", False):
            disabled = modeling_qwen3.apply_rotary_pos_emb(*inputs)
        with torch.enable_grad():
            modeling_qwen3.apply_rotary_pos_emb(*inputs)
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            modeling_qwen3.apply_rotary_pos_emb(*inputs)
        modeling_qwen3.apply_rotary_pos_emb(query, key, cos.float(), sin)
        modeling_qwen3.apply_rotary_pos_emb(*(tensor[..., :16] for tensor in inputs))
        modeling_qwen3.apply_rotary_pos_emb(query, key, cos[:, :1], sin[:, :1])
        modeling_qwen3.apply_rotary_pos_emb(
            query.transpose(1, 2), key.transpose(1, 2), cos, sin, unsqueeze_dim=2
        )
        modeling_qwen3.apply_rotary_pos_emb(
            query[:, :1].expand(-1, 1000, -1, -1), key, cos, sin
        )
        with patch.object(torch.ops, "npu", SimpleNamespace()):
            fallback = modeling_qwen3.apply_rotary_pos_emb(*inputs)
        rotary_mul.assert_not_called()
        with pytest.raises(RuntimeError, match="NPU execution failed"):
            modeling_qwen3.apply_rotary_pos_emb(*inputs)
    torch.testing.assert_close(disabled, expected, rtol=0, atol=0)
    torch.testing.assert_close(fallback, expected, rtol=0, atol=0)


def test_right_aligns_bnsd_prefix_for_npu_fia() -> None:
    source = torch.tensor(
        [
            [[[1], [2], [99], [99], [99]]],
            [[[3], [4], [5], [6], [7]]],
        ]
    )
    destination = torch.zeros(2, 1, 8, 1, dtype=source.dtype)

    modeling_neo_chat._copy_right_aligned_prefix_bnsd(  # noqa: leading-underscore  # vendored helper under test
        destination, source, [2, 5]
    )

    assert destination[:, 0, :5, 0].tolist() == [
        [0, 0, 0, 1, 2],
        [3, 4, 5, 6, 7],
    ]
    assert destination[:, :, 5:].eq(0).all()


@torch.no_grad()
def test_fused_dense_mlp_matches_original(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packed weights must not outlive the decoder layer after offload."""
    config = SimpleNamespace(
        hidden_size=16,
        intermediate_size=24,
        hidden_act="silu",
    )
    with torch.random.fork_rng():
        torch.manual_seed(37)
        mlp = modeling_qwen3.Qwen3MLP(config).eval()
        hidden_states = torch.randn(2, 5, config.hidden_size)
        expected = mlp(hidden_states)

    monkeypatch.setattr(mlp, "can_use_npu_fused_mlp", lambda hidden_states: True)
    monkeypatch.setattr(
        torch.ops,
        "npu",
        SimpleNamespace(
            npu_swiglu=lambda gate_up, dim=-1: (
                F.silu(gate_up.chunk(2, dim=dim)[0]) * gate_up.chunk(2, dim=dim)[1]
            )
        ),
        raising=False,
    )
    actual = mlp(hidden_states)

    torch.testing.assert_close(actual, expected)
    assert set(mlp.state_dict()) == {
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
    }
    assert (
        mlp.gate_proj.weight.untyped_storage().data_ptr()
        == mlp.up_proj.weight.untyped_storage().data_ptr()
    )

    # note (Wes): Prefetch replaces the storage of the same parameters on each pass.
    for weight in (mlp.gate_proj.weight, mlp.up_proj.weight):
        monkeypatch.setattr(weight, "_sglang_layerwise_offloaded", True, raising=False)
    gate_weight = mlp.gate_proj.weight.detach()
    up_weight = mlp.up_proj.weight.detach()
    for scale in (1.0, 2.0):
        mlp.gate_proj.weight.data = gate_weight.clone()
        mlp.up_proj.weight.data = up_weight * scale
        torch.testing.assert_close(mlp(hidden_states), expected * scale)
        assert mlp._npu_gate_up_weight is None  # noqa: leading-underscore  # vendor
