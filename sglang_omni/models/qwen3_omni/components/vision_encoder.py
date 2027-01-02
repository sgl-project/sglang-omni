# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni vision encoder with shared rotary and attention inputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from sglang.srt.layers.attention.vision import prepare_vision_attention_metadata
from transformers.initialization import no_init_weights
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeVisionEncoderConfig,
)

from sglang_omni.models.qwen3_omni.components.packed_attention import (
    PackedAttention,
    PackedAttentionBackend,
    resolve_packed_attention,
)
from sglang_omni.models.qwen3_omni.components.vision_attention import (
    Qwen3OmniVisionAttention,
)
from sglang_omni.models.qwen3_omni.components.vision_compat import (
    Qwen3OmniMoeVisionEncoderCompat,
    VisionRotaryInputs,
    VisionSequenceMetadata,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.interface import JointRopeInplaceKernel
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.utils.hf import instantiate_module


class Qwen3OmniVisionEncoder(Qwen3OmniMoeVisionEncoderCompat):
    def __init__(
        self,
        config: Qwen3OmniMoeVisionEncoderConfig,
        *,
        joint_rope_kernel: JointRopeInplaceKernel | None,
        packed_attention: PackedAttention | None,
    ) -> None:
        super().__init__(config)
        self.joint_rope_kernel: JointRopeInplaceKernel | None = joint_rope_kernel
        self.packed_attention: PackedAttention | None = packed_attention
        # note (yzxiao): Keep attention and its RoPE input format paired at construction.
        for block in self.blocks:
            block.attn = Qwen3OmniVisionAttention(
                block.attn,
                joint_rope_kernel=joint_rope_kernel,
                packed_attention=packed_attention,
            )

    def prepare_position_embeddings(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | VisionRotaryInputs:
        if self.joint_rope_kernel is None:
            return cos, sin
        else:
            half_rotary_dimension = cos.shape[-1] // 2
            # note (yzxiao): Recomputing FP32 coefficients would change BF16 semantics.
            return VisionRotaryInputs(
                cos_sin_cache=torch.cat(
                    (
                        cos[:, :half_rotary_dimension].float(),
                        sin[:, :half_rotary_dimension].float(),
                    ),
                    dim=-1,
                ).contiguous(),
                positions=torch.arange(
                    cos.shape[0], device=cos.device, dtype=torch.int64
                ),
            )

    def prepare_attention_metadata(
        self,
        sequence_patch_counts: tuple[int, ...],
        cumulative_sequence_lengths: torch.Tensor,
    ) -> dict[str, VisionSequenceMetadata]:
        # note (yzxiao): Reuse host lengths to avoid per-layer device synchronization.
        return {
            "sequence_metadata": VisionSequenceMetadata(
                sequence_patch_counts=sequence_patch_counts,
                packed_attention_metadata=(
                    prepare_vision_attention_metadata(
                        cumulative_sequence_lengths,
                        cumulative_sequence_lengths.device,
                        max_seqlen=max(sequence_patch_counts),
                    )
                    if self.packed_attention is not None
                    else None
                ),
            )
        }


class ResidualStreamLayerNorm(nn.LayerNorm):
    """Normalizes an fp32 residual stream in fp32 and hands the result on in the weights' dtype."""

    def __init__(self, norm: nn.LayerNorm) -> None:
        super().__init__(norm.normalized_shape, eps=norm.eps, device="meta")
        self.weight: nn.Parameter = norm.weight
        self.bias: nn.Parameter = norm.bias

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            hidden_states,
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(self.weight.dtype)


def keep_residual_stream_in_fp32(visual: Qwen3OmniMoeVisionEncoderCompat) -> None:
    """Embed the patches and add up the layers in fp32 on CUDA; attention and MLPs keep their dtype."""
    if current_platform.is_cuda() and visual.device.type == "cuda":
        # note (ratish): the layers after a rounding of the residual stream amplify it; in bf16 the embeddings end 5.9 % from the exact ones, this way 3.4 %.
        visual.patch_embed.float()
        visual.pos_embed.float()
        for block in visual.blocks:
            block.norm1 = ResidualStreamLayerNorm(block.norm1)
            block.norm2 = ResidualStreamLayerNorm(block.norm2)
        for merger in (visual.merger, *visual.deepstack_merger_list):
            merger.ln_q = ResidualStreamLayerNorm(merger.ln_q)
    else:
        pass


def instantiate_visual(
    vision_config: Qwen3OmniMoeVisionEncoderConfig,
    *,
    device: str,
    dtype: torch.dtype,
    native_visual_class: type[Qwen3OmniMoeVisionEncoderCompat],
    mm_attention_backend: PackedAttentionBackend | None = None,
) -> Qwen3OmniMoeVisionEncoderCompat:
    if torch.device(device).type != current_platform.device_type:
        return instantiate_module(native_visual_class, vision_config)
    else:
        # note (ratish): per-image Transformers attention reaches cuDNN on Hopper, whose output changes between processes.
        # note (moviw): FA4 by default only for vision, where it was measured on SM120; the audio encoder keeps Triton.
        packed_attention = resolve_packed_attention(
            torch.device(device),
            dtype,
            mm_attention_backend=mm_attention_backend,
            fa4_on_blackwell=True,
        )
        with no_init_weights():
            if type(current_platform) is XPUOmniPlatform:
                head_dimension = vision_config.hidden_size // vision_config.num_heads
                joint_rope_kernel = current_platform.get_joint_rope_inplace_kernel(
                    rotary_dimension=head_dimension
                )
            elif current_platform.device_type == "npu":
                # The Ascend wrapper rounds the coefficients to the Q/K dtype
                # before rotating, while vision's native path stays in FP32.
                joint_rope_kernel = None
            else:
                joint_rope_kernel = current_platform.get_joint_rope_inplace_kernel()
            return Qwen3OmniVisionEncoder._from_config(  # noqa: leading-underscore  # Transformers construction API
                vision_config,
                joint_rope_kernel=joint_rope_kernel,
                packed_attention=packed_attention,
            )
