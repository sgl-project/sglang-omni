# SPDX-License-Identifier: Apache-2.0
"""Dtype handling of the talker sparse MoE block with and without the AMX packed linear.

Kept in the CPU folder so the Intel CPU CI runs the real packed-kernel cases on Xeon.
"""
import pytest
import torch
from sglang.srt.utils import cpu_has_amx_support
from torch import nn

import sglang_omni.models.qwen3_omni.components.talker as talker_module


class RecordingLinear:
    """Stands in for a gate linear: records the activation dtype it is called with."""

    def __init__(
        self,
        weight: torch.Tensor,
        seen_dtypes: list[torch.dtype],
        use_intel_amx_backend: bool,
    ) -> None:
        self.weight = weight
        self.seen_dtypes = seen_dtypes
        self.use_intel_amx_backend = use_intel_amx_backend

    def __call__(self, x: torch.Tensor):
        self.seen_dtypes.append(x.dtype)
        return x[:, : self.weight.shape[0]].clone(), None


class PackedAmxLinear:
    """Gate linear backed by the real AMX packed kernel."""

    use_intel_amx_backend = True

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight.float()
        self.packed_weight = torch.ops.sgl_kernel.convert_weight_packed(weight)

    def __call__(self, x: torch.Tensor):
        return (
            torch.ops.sgl_kernel.weight_packed_linear(
                x, self.packed_weight, None, True
            ),
            None,
        )


def build_block(gate_linear) -> talker_module.Qwen3OmniMoeTalkerSparseMoeBlock:
    block = object.__new__(talker_module.Qwen3OmniMoeTalkerSparseMoeBlock)
    nn.Module.__init__(block)
    block.shared_expert = lambda x: x
    block.shared_expert_gate = gate_linear
    block.gate = lambda x: (x, None)
    block.topk = lambda x, logits: None
    block.experts = lambda x, topk: x
    return block


def run_sparse_moe_block(
    *, use_amx: bool, activation_dtype: torch.dtype
) -> tuple[torch.Tensor, list[torch.dtype]]:
    seen_dtypes: list[torch.dtype] = []
    block = build_block(RecordingLinear(torch.zeros(1, 4), seen_dtypes, use_amx))
    output = block.forward(torch.ones(2, 4, dtype=activation_dtype))
    return output, seen_dtypes


@pytest.mark.parametrize("activation_dtype", [torch.bfloat16, torch.float16])
def test_amx_block_keeps_the_activation_dtype_for_an_fp32_gate_weight(
    activation_dtype: torch.dtype,
) -> None:
    output, seen_dtypes = run_sparse_moe_block(
        use_amx=True, activation_dtype=activation_dtype
    )

    assert seen_dtypes == [activation_dtype]
    assert output.dtype == activation_dtype


def test_block_without_amx_casts_the_activation_to_the_gate_weight_dtype() -> None:
    output, seen_dtypes = run_sparse_moe_block(
        use_amx=False, activation_dtype=torch.bfloat16
    )

    assert seen_dtypes == [torch.float32]
    assert output.shape == (2, 4)


def test_amx_block_rejects_an_activation_dtype_the_packed_linear_cannot_take() -> None:
    with pytest.raises(ValueError, match="bf16 or fp16"):
        run_sparse_moe_block(use_amx=True, activation_dtype=torch.float32)


def test_block_without_amx_accepts_fp32_activations() -> None:
    output, seen_dtypes = run_sparse_moe_block(
        use_amx=False, activation_dtype=torch.float32
    )

    assert seen_dtypes == [torch.float32]
    assert output.dtype == torch.float32


@pytest.mark.skipif(
    not cpu_has_amx_support()
    or not hasattr(torch.ops.sgl_kernel, "convert_weight_packed"),
    reason="needs an AMX CPU and the sgl_kernel CPU ops",
)
class TestRealPackedKernel:
    @pytest.mark.parametrize("activation_dtype", [torch.bfloat16, torch.float16])
    def test_block_runs_through_the_packed_kernel(
        self, activation_dtype: torch.dtype
    ) -> None:
        block = build_block(PackedAmxLinear(torch.randn(1, 64, dtype=torch.bfloat16)))

        output = block.forward(torch.randn(3, 64, dtype=activation_dtype))

        assert output.dtype == activation_dtype
        assert output.shape == (3, 64)

    def test_fp32_activations_are_rejected_before_reaching_the_kernel(self) -> None:
        block = build_block(PackedAmxLinear(torch.randn(1, 64, dtype=torch.bfloat16)))

        with pytest.raises(ValueError, match="bf16 or fp16"):
            block.forward(torch.randn(3, 64, dtype=torch.float32))

    def test_the_kernel_itself_rejects_fp32_input(self) -> None:
        linear = PackedAmxLinear(torch.randn(1, 64, dtype=torch.bfloat16))

        with pytest.raises(RuntimeError, match="not implemented"):
            linear(torch.randn(3, 64, dtype=torch.float32))
