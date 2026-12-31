# SPDX-License-Identifier: Apache-2.0
"""Zonos3 backbone on SGLang: gated delta nets, global attention every fourth layer, latent MoE; tensor-parallel ranks split each expert's intermediate units."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_moe_configs,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.runtime_context import get_parallel, get_schedule
from torch import nn

from sglang_omni.models.zonos3.backbone_kernels import (
    ROUTE_MAX_TOKENS,
    add_and_mix_chat_block,
    mix_blocks,
    mix_running_block,
    normalize_chat_router,
    route_tokens,
    select_experts,
    store_and_mix_values,
)
from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.hf_export import training_weights
from sglang_omni.models.zonos3.mixers import Zonos3Attention, Zonos3GatedDeltaNet
from sglang_omni.models.zonos3.nvfp4 import (
    BLOCK_SCALE_SUFFIX,
    COLUMNS_PER_BLOCK,
    GLOBAL_SCALE_SUFFIX,
    PACKED_SUFFIX,
    expert_suffix,
)
from sglang_omni.models.zonos3.reference_compression import (
    ContextSegment,
    Zonos3ContextDequantizer,
    Zonos3ContextEncoder,
    group_frames,
)
from sglang_omni.platforms import current_platform

# Checkpoint tensors stored with a leading split axis that the model fuses into one linear.
FUSED_CHECKPOINT_SUFFIXES = (".attention.wkv.weight", ".feed_forward.w_in.weight")
CHECKPOINT_RENAMES = (
    ("multi_embedder.embedders.", "embedders."),
    (".attention.out_weight", ".attention.norm.weight"),
    (".experts.gate_up_proj", ".experts.w13_weight"),
    (".experts.down_proj", ".experts.w2_weight"),
)
# The speaker embedding path is not used by the reference-prefix voice cloning layout.
UNUSED_CHECKPOINT_PREFIXES = ("speaker_projection.",)
# A training-time routing statistic.
UNUSED_CHECKPOINT_SUFFIXES = (".router.ent_denom",)
GATE_UP_CHECKPOINT_SUFFIX = ".experts.gate_up_proj"
DOWN_CHECKPOINT_SUFFIX = ".experts.down_proj"
# The runner fills this table every decode step, so the checkpoint has no tensor for it.
RUNTIME_PARAMETER_NAMES = frozenset({"decode_input_embedding.weight"})
# The frozen dequantizer loads from its own file.
DEQUANTIZER_PARAMETER_PREFIX = "context_dequantizer."
# Pad the audio head output dimension to a 16-column boundary so Hopper cuBLAS picks an SM90 kernel instead of SM80 align2.
MULTI_OUTPUT_ALIGNMENT = 16
# Token-mixer tensors whose heads are split across tensor-parallel ranks, by the axis that lists the heads.
HEAD_ROW_SUFFIXES = (
    ".attention.wq.weight",
    ".attention.gater.weight",
    ".attention.A_log",
    ".attention.dt_bias",
)
HEAD_COLUMN_SUFFIXES = (
    ".attention.wkv.weight",
    ".attention.temp",
    ".attention.wo.weight",
)


def rank_shard(
    checkpoint_name: str,
    tensor: torch.Tensor,
    config: Zonos3Config,
    *,
    rank: int,
    rank_count: int,
) -> torch.Tensor:
    """A tensor-parallel rank's part of a checkpoint tensor: its token-mixer heads and its share of every expert's intermediate units; every other tensor is whole on each rank.

    A packed projection splits each block, so a rank keeps its own query, key, value, gate and decay rows.
    """
    key_width = config.linear_num_key_heads * config.linear_key_head_dim
    value_width = config.linear_num_value_heads * config.linear_value_head_dim
    value_head_count = config.linear_num_value_heads

    def split_blocks(block_sizes: list[int], dim: int) -> torch.Tensor:
        return torch.cat(
            [
                block.chunk(rank_count, dim)[rank]
                for block in tensor.split(block_sizes, dim)
            ],
            dim,
        )

    if rank_count == 1:
        return tensor
    elif checkpoint_name.endswith(HEAD_ROW_SUFFIXES):
        return tensor.chunk(rank_count, 0)[rank]
    elif checkpoint_name.endswith(HEAD_COLUMN_SUFFIXES):
        return tensor.chunk(rank_count, 1)[rank]
    elif checkpoint_name.endswith(".attention.in_proj.weight"):
        block_sizes = [key_width, key_width, value_width, value_width]
        if tensor.shape[0] > sum(block_sizes):
            block_sizes += [value_head_count, value_head_count]
        else:
            pass
        return split_blocks(block_sizes, 0)
    elif checkpoint_name.endswith(".attention.ab_proj.weight"):
        return split_blocks([value_head_count, value_head_count], 0)
    elif checkpoint_name.endswith(".attention.conv.weight"):
        return split_blocks([key_width, key_width, value_width], 0)
    elif checkpoint_name.endswith(GATE_UP_CHECKPOINT_SUFFIX):
        return split_blocks([tensor.shape[1] // 2, tensor.shape[1] // 2], 1)
    elif checkpoint_name.endswith(DOWN_CHECKPOINT_SUFFIX):
        return tensor.chunk(rank_count, 2)[rank]
    else:
        return tensor


# Checkpoint tensors of the decoder stack, which the model nests under its backbone module.
BACKBONE_CHECKPOINT_PREFIXES = ("layers.", "block_attnres_queries", "out_norm.")
BACKBONE_PARAMETER_PREFIX = "model."
# note (zhaochenyang20): searched on one H100 for these experts (64 of them, 256-wide latent, 1536-wide) at the 1 to 64 token decode batches; the generic table was tuned for wider inputs, and the ten MoE layers took 284 us against 319 us at 12 tokens and 170 us against 239 us at 4, with outputs bitwise equal (16-row tiles accumulate the same products in the same order).
SMALL_BATCH_EXPERT_KERNEL_CONFIG = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 1,
    "num_warps": 4,
    "num_stages": 4,
}
SMALL_BATCH_EXPERT_MAX_TOKENS = 64
# note (XXXXRT666): searched on one H200 at 8 to 1024 tokens; every tile here gives bitwise the outputs of the small-batch tile. Above 64 tokens the experts took sglang's generic table, 69 to 79 us per call at 128 to 1024 prefill tokens against 51 to 68 us with these tiles, and three pipeline stages beat four by 3 to 9 % at 8 to 64 decode tokens. One H100 gained 1 to 4 % at 8 to 64 tokens, 6 to 10 % at 128 to 256 and 11 % at 1024.
HOPPER_EXPERT_KERNEL_CONFIGS = (
    (256, {**SMALL_BATCH_EXPERT_KERNEL_CONFIG, "num_stages": 3}),
    (
        768,
        {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 4,
        },
    ),
    (
        None,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 3,
        },
    ),
)
# note (zhaochenyang20): Wider output tiles with two pipeline stages improve the chat model's 8-to-32-token bf16 experts on H200 without changing their accumulation depth.
CHAT_EXPERT_KERNEL_CONFIG = {
    **SMALL_BATCH_EXPERT_KERNEL_CONFIG,
    "BLOCK_SIZE_N": 64,
    "num_stages": 2,
}
CHAT_EXPERT_MIN_TOKENS = 8
CHAT_EXPERT_MAX_TOKENS = 32

# How the routed experts are held, from ZONOS3_EXPERTS: "bf16" on the GPU (the default); "fp8" or "int8" quantized at
# load to float8 e4m3 or int8 in 128 x 128 blocks with float32 block scales, activations quantized per 128 columns at
# run time (the model on one GPU: fp8 needs an H100, int8 also runs on an A100); or "offload" (bf16 in pinned host
# memory, each layer's experts copied into one shared GPU buffer right before the layer runs: the exact bf16 model on
# one GPU, slowly, as a reference for the quantized ones); or "nvfp4" (a checkpoint's NVFP4 experts kept as stored, 4 bits
# a weight, and run on bf16 activations by sglang's Marlin kernel: the model on one GPU in about a third of the bf16
# expert memory, without requantizing).
EXPERT_MODE = os.environ.get("ZONOS3_EXPERTS", "bf16")
assert EXPERT_MODE in (
    "bf16",
    "fp8",
    "int8",
    "nvfp4",
    "offload",
), f"ZONOS3_EXPERTS={EXPERT_MODE!r}"
# A checkpoint's NVFP4 expert tensor suffix -> the suffix sglang's NVFP4 experts add to the weight's parameter name.
NVFP4_PARAMETER_SUFFIXES = {
    PACKED_SUFFIX: "",
    BLOCK_SCALE_SUFFIX: "_scale",
    GLOBAL_SCALE_SUFFIX: "_scale_2",
}
# Activation scales of sglang's NVFP4 experts, which the bf16-activation kernel does not read.
NVFP4_UNUSED_PARAMETER_SUFFIXES = (
    ".experts.w13_input_scale",
    ".experts.w2_input_scale",
)
# The offload mode keeps the experts of layers below ZONOS3_OFFLOAD_GPU_LAYERS on the GPU (default none), so a host with
# less memory than all the experts still runs the exact bf16 model.
OFFLOAD_GPU_LAYERS = int(os.environ.get("ZONOS3_OFFLOAD_GPU_LAYERS", "0"))
QUANT_BLOCK = (128, 128)
QUANT_MAX = {"fp8": torch.finfo(torch.float8_e4m3fn).max, "int8": 127.0}


def quantize_blocks(
    weight: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """weight [experts, rows, columns] -> (float8 e4m3 or int8 weight, float32 scale [experts, rows / 128, columns / 128])
    with weight ~= q * scale in every 128 x 128 block (the scale is the block's absolute maximum over the format's
    maximum; int8 rounds to the nearest step).
    """
    experts, rows, columns = weight.shape
    block_rows, block_columns = QUANT_BLOCK
    blocks = weight.float().view(
        experts, rows // block_rows, block_rows, columns // block_columns, block_columns
    )
    maximum = QUANT_MAX[mode]
    scale = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12) / maximum
    scaled = (blocks / scale[:, :, None, :, None]).clamp(-maximum, maximum)
    if mode == "fp8":
        quantized = scaled.to(torch.float8_e4m3fn)
    else:
        quantized = scaled.round().to(torch.int8)
    return quantized.view(experts, rows, columns), scale


class SharedExpertBuffers:
    """The offload mode's one GPU copy of a layer's experts, which every layer fills before it runs."""

    w13: torch.Tensor | None = None
    w2: torch.Tensor | None = None


class FloatRMSNorm(nn.Module):
    """RMS norm computed in float32; returns float32."""

    def __init__(
        self, hidden_size: int, epsilon: float, *, is_chat_router: bool = False
    ) -> None:
        super().__init__()
        # note (zhaochenyang20): the checkpoint stores this weight in bfloat16, so float32 holds it exactly and no step casts it.
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.epsilon = epsilon
        self.is_chat_router = is_chat_router

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self.is_chat_router
            and not self.training
            and hidden_states.ndim == 2
            and 8 <= hidden_states.shape[0] <= 16
            and hidden_states.shape[1] == 2560
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and current_platform.is_cuda()
            and hidden_states.is_contiguous()
            and not hidden_states.is_neg()
            and not hidden_states.requires_grad
            and self.weight.shape == (hidden_states.shape[1],)
            and self.weight.device == hidden_states.device
            and self.weight.dtype == torch.float32
            and self.weight.is_contiguous()
            and not self.weight.is_neg()
            and not self.weight.requires_grad
            and not torch.is_autocast_enabled("cuda")
        ):
            return normalize_chat_router(hidden_states, self.weight, self.epsilon)
        else:
            return F.rms_norm(
                hidden_states.float(),
                (hidden_states.shape[-1],),
                self.weight,
                self.epsilon,
            )


class Zonos3DenseFeedForward(nn.Module):
    def __init__(self, config: Zonos3Config) -> None:
        super().__init__()
        self.w_in = nn.Linear(
            config.hidden_size, 2 * config.dense_intermediate_size, bias=False
        )
        self.w_out = nn.Linear(
            config.dense_intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up, gate = self.w_in(hidden_states).chunk(2, dim=-1)
        return self.w_out(up * F.silu(gate))


class Zonos3Router(nn.Module):
    """Top-k on bias-corrected logits; weights are the renormalized softmax of the picks."""

    def __init__(self, config: Zonos3Config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.is_chat_format: bool = config.chat_format is not None
        self.rmsnorm_eda = FloatRMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            is_chat_router=self.is_chat_format
            and config.num_experts == 256
            and self.top_k == 8,
        )
        # note (zhaochenyang20): the checkpoint stores this weight in bfloat16, so float32 holds it exactly and no step casts it.
        self.router_linear = nn.Linear(
            config.hidden_size, config.num_experts, bias=False, dtype=torch.float32
        )
        self.balancing_biases = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32)
        )

    def forward(self, hidden_states: torch.Tensor) -> StandardTopKOutput:
        if (
            not self.is_chat_format
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and hidden_states.shape[0] <= ROUTE_MAX_TOKENS
        ):
            expert_weights, expert_ids, router_logits = route_tokens(
                hidden_states,
                self.rmsnorm_eda.weight,
                self.rmsnorm_eda.epsilon,
                self.router_linear.weight,
                self.balancing_biases,
                top_k=self.top_k,
            )
            return StandardTopKOutput(
                topk_weights=expert_weights,
                topk_ids=expert_ids,
                router_logits=router_logits,
            )
        else:
            pass
        router_logits = self.router_linear(self.rmsnorm_eda(hidden_states))
        expert_weights, expert_ids = select_experts(
            router_logits,
            self.balancing_biases,
            top_k=self.top_k,
            is_chat_format=self.is_chat_format,
        )
        return StandardTopKOutput(
            topk_weights=expert_weights,
            topk_ids=expert_ids,
            router_logits=router_logits,
        )


class Zonos3LatentMoE(nn.Module):
    """Experts run in a down-projected latent space."""

    def __init__(
        self,
        config: Zonos3Config,
        layer_id: int,
        quantization_config: QuantizationConfig | None,
    ) -> None:
        super().__init__()
        self.router = Zonos3Router(config)
        self.latent_down = nn.Linear(
            config.hidden_size, config.expert_latent_size, bias=False
        )
        self.latent_up = nn.Linear(
            config.expert_latent_size, config.hidden_size, bias=False
        )
        if EXPERT_MODE == "fp8" and quantization_config is None:
            from sglang.srt.layers.quantization.fp8 import Fp8Config

            quantization_config = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=list(QUANT_BLOCK),
            )
        elif EXPERT_MODE == "int8" and quantization_config is None:
            from sglang.srt.layers.quantization.blockwise_int8 import BlockInt8Config

            quantization_config = BlockInt8Config(
                is_checkpoint_int8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=list(QUANT_BLOCK),
            )
        elif EXPERT_MODE == "nvfp4" and quantization_config is None:
            quantization_config = ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                group_size=COLUMNS_PER_BLOCK,
                use_per_token_activation=False,
            )
            # The engine builder selects Marlin; any other backend would quantize activations with scales the checkpoint does not have.
            if not get_moe_runner_backend().is_marlin():
                raise ValueError(
                    f"ZONOS3_EXPERTS=nvfp4 runs on moe_runner_backend=marlin, not {get_moe_runner_backend().value}"
                )
            else:
                pass
        else:
            pass
        self.experts_on_host = (
            EXPERT_MODE == "offload" and layer_id >= OFFLOAD_GPU_LAYERS
        )
        # The small-batch tiles were searched for bf16 experts; quantized experts take sglang's table at every batch
        # when one is tuned for this GPU (tools/tune_moe_int8.py on an A100: 2 to 9 % faster than these tiles at 1 to 64
        # tokens, 1.2 to 2.6x faster than the generic table at 256 to 1024).
        self.small_batch_config = (
            None
            if EXPERT_MODE in ("fp8", "int8")
            and get_moe_configs(
                config.num_experts,
                config.moe_intermediate_size,
                f"{EXPERT_MODE}_w8a8",
                *QUANT_BLOCK,
            )
            else SMALL_BATCH_EXPERT_KERNEL_CONFIG
        )
        # Tiles by token count, each for counts up to its bound (None: any).
        self.expert_kernel_configs: tuple[
            tuple[int | None, dict[str, int] | None], ...
        ] = (
            ((None, None),)
            if EXPERT_MODE == "nvfp4"
            else (
                HOPPER_EXPERT_KERNEL_CONFIGS
                if self.small_batch_config is SMALL_BATCH_EXPERT_KERNEL_CONFIG
                and current_platform.is_cuda()
                and any(
                    name in torch.cuda.get_device_name() for name in ("H100", "H200")
                )
                else (
                    (SMALL_BATCH_EXPERT_MAX_TOKENS, self.small_batch_config),
                    (None, None),
                )
            )
        )
        self.is_chat_expert_kernel: bool = (
            config.chat_format is not None
            and current_platform.is_cuda()
            and EXPERT_MODE == "bf16"
            and quantization_config is None
            and get_parallel().tp_size == 1
        )
        # Experts on the host are built without GPU storage and point at the shared buffers.
        with (
            torch.device("meta")
            if self.experts_on_host
            else torch.device(torch.get_default_device())
        ):
            self.experts = FusedMoE(
                num_experts=config.num_experts,
                hidden_size=config.expert_latent_size,
                intermediate_size=config.moe_intermediate_size,
                layer_id=layer_id,
                top_k=config.num_experts_per_tok,
                reduce_results=True,
                quant_config=quantization_config,
            )
        # note (zhaochenyang20): Try the same 64-column tile on the two-rank Small shard.
        self.is_chat_expert_kernel = self.is_chat_expert_kernel or (
            config.chat_format is not None
            and current_platform.is_cuda()
            and EXPERT_MODE == "bf16"
            and quantization_config is None
            and get_parallel().tp_size == 2
            and tuple(self.experts.w13_weight.shape) == (256, 2560, 640)
        )
        if self.experts_on_host:
            shape13, shape2 = (
                self.experts.w13_weight.shape,
                self.experts.w2_weight.shape,
            )
            if SharedExpertBuffers.w13 is None:
                SharedExpertBuffers.w13 = torch.empty(
                    shape13, dtype=torch.bfloat16, device="cuda"
                )
                SharedExpertBuffers.w2 = torch.empty(
                    shape2, dtype=torch.bfloat16, device="cuda"
                )
            else:
                pass
            # New parameters over the shared buffers: torch rejects assigning a CUDA tensor to a meta parameter's data.
            self.experts.w13_weight = nn.Parameter(
                SharedExpertBuffers.w13, requires_grad=False
            )
            self.experts.w2_weight = nn.Parameter(
                SharedExpertBuffers.w2, requires_grad=False
            )
            self.host_w13 = torch.empty(
                shape13, dtype=torch.bfloat16, device="cpu", pin_memory=True
            )
            self.host_w2 = torch.empty(
                shape2, dtype=torch.bfloat16, device="cpu", pin_memory=True
            )
        else:
            pass

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.experts_on_host:
            # Copies on the compute stream, so the previous layer's experts are done with the buffer.
            SharedExpertBuffers.w13.copy_(self.host_w13, non_blocking=True)
            SharedExpertBuffers.w2.copy_(self.host_w2, non_blocking=True)
        else:
            pass
        if (
            self.is_chat_expert_kernel
            and hidden_states.dtype == torch.bfloat16
            and CHAT_EXPERT_MIN_TOKENS
            <= hidden_states.shape[0]
            <= CHAT_EXPERT_MAX_TOKENS
        ):
            kernel_config = CHAT_EXPERT_KERNEL_CONFIG
        else:
            kernel_config = next(
                config
                for max_tokens, config in self.expert_kernel_configs
                if max_tokens is None or hidden_states.shape[0] <= max_tokens
            )
        with override_config(kernel_config):
            expert_output = self.experts(
                self.latent_down(hidden_states), self.router(hidden_states)
            )
        return self.latent_up(expert_output)


class Zonos3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Zonos3Config,
        layer_id: int,
        quantization_config: QuantizationConfig | None,
    ) -> None:
        super().__init__()
        self.is_full_attention = layer_id in config.full_attention_layer_ids
        self.attention_norm = FloatRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = FloatRMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.is_full_attention:
            self.attention: Zonos3Attention | Zonos3GatedDeltaNet = Zonos3Attention(
                config, layer_id
            )
        else:
            self.attention = Zonos3GatedDeltaNet(config, layer_id)
        if layer_id == 0:
            self.feed_forward: Zonos3DenseFeedForward | Zonos3LatentMoE = (
                Zonos3DenseFeedForward(config)
            )
        else:
            self.feed_forward = Zonos3LatentMoE(config, layer_id, quantization_config)


class Zonos3Backbone(nn.Module):
    """Each sublayer reads a softmax mix of earlier outputs instead of a running residual: of every earlier sublayer output, or of the completed blocks of sublayers plus the running sum of its own block."""

    def __init__(
        self, config: Zonos3Config, quantization_config: QuantizationConfig | None
    ) -> None:
        super().__init__()
        self.config = config
        self.is_chat_format: bool = config.chat_format is not None
        hidden_size = config.hidden_size
        self.layers = nn.ModuleList(
            Zonos3DecoderLayer(config, layer_id, quantization_config)
            for layer_id in range(config.num_hidden_layers)
        )
        # One residual query per sublayer input plus the final output.
        self.query_count = 2 * config.num_hidden_layers + 1
        # note (zhaochenyang20): the checkpoint stores the queries in bfloat16, so float32 holds them exactly and no step casts them.
        self.block_attnres_queries = nn.Parameter(
            torch.empty(self.query_count, hidden_size, dtype=torch.float32)
        )
        self.out_norm = FloatRMSNorm(hidden_size, config.rms_norm_eps)
        # Layers whose mixer inputs a DFlash draft reads, in its feature order; empty without a draft.
        self.captured_layers: list[int] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Model-dtype hidden states [tokens, hidden] of input_embeds [tokens, hidden], and the captured layers' mixer inputs when the batch captures full hidden states for a draft.

        input_ids is unused; the prefill CUDA graph runner calls the backbone with it, and captures the tuple as it is.
        """
        if (
            self.captured_layers
            and forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
        ):
            mixer_inputs: dict[int, torch.Tensor | None] = dict.fromkeys(
                self.captured_layers
            )
            hidden_states = self.forward_block_residual(
                positions, forward_batch, input_embeds, mixer_inputs
            )
            return hidden_states, [
                mixer_inputs[layer] for layer in self.captured_layers
            ]
        elif self.config.residual_type == "block_attnres":
            return self.forward_block_residual(positions, forward_batch, input_embeds)
        else:
            return self.forward_full_residual(positions, forward_batch, input_embeds)

    def forward_block_residual(
        self,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
        mixer_inputs: dict[int, torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """A block is residual_block_sublayers sublayers; its first sublayer reads the completed blocks alone and starts the block's running sum."""
        token_count, hidden_size = input_embeds.shape
        epsilon = self.config.rms_norm_eps
        model_dtype = input_embeds.dtype
        fuse_mixer_addition = (
            self.is_chat_format
            and hidden_size == 2560
            and self.config.residual_block_sublayers == 8
            and 0 < token_count <= 64
            and model_dtype == torch.bfloat16
            and input_embeds.is_cuda
            and current_platform.is_cuda()
            and not self.training
            and not input_embeds.requires_grad
            and forward_batch.forward_mode.is_decode()
        )
        layers_per_block = self.config.residual_block_sublayers // 2
        block_count = math.ceil(len(self.layers) / layers_per_block)
        # The normed embeddings are the first completed block; the last block completes for the output mix.
        blocks = torch.empty(
            (token_count, block_count + 1, hidden_size),
            dtype=model_dtype,
            device=input_embeds.device,
        )
        running_block = F.rms_norm(
            input_embeds.float(), (hidden_size,), None, epsilon
        ).to(model_dtype)
        reuse_chunks = (
            5
            if fuse_mixer_addition and len(self.layers) == 48 and 8 <= token_count <= 16
            else 0
        )
        for block_index in range(block_count):
            blocks[:, block_index] = running_block
            first_layer = block_index * layers_per_block
            block_layers = self.layers[first_layer : first_layer + layers_per_block]
            queries = self.block_attnres_queries[
                2 * first_layer : 2 * (first_layer + len(block_layers))
            ]
            mixed, log_weight_sums = mix_blocks(
                blocks,
                block_index + 1,
                queries,
                epsilon=epsilon,
                reuse_chunks=reuse_chunks,
            )
            for layer_offset, layer in enumerate(block_layers):
                mixer_input = mix_running_block(
                    None if layer_offset == 0 else running_block,
                    queries[2 * layer_offset],
                    mixed,
                    log_weight_sums,
                    layer.attention_norm.weight,
                    query_index=2 * layer_offset,
                    source_epsilon=epsilon,
                    norm_epsilon=layer.attention_norm.epsilon,
                    output_dtype=model_dtype,
                    is_chat_format=self.is_chat_format,
                )
                if (
                    mixer_inputs is not None
                    and first_layer + layer_offset in mixer_inputs
                ):
                    mixer_inputs[first_layer + layer_offset] = mixer_input
                else:
                    pass
                if layer.is_full_attention:
                    mixer_output = layer.attention(
                        mixer_input, positions, forward_batch
                    )
                else:
                    mixer_output = layer.attention(mixer_input, forward_batch)
                if (
                    fuse_mixer_addition
                    and layer_offset > 0
                    and running_block.shape == mixer_output.shape == input_embeds.shape
                    and running_block.dtype == mixer_output.dtype == model_dtype
                    and running_block.device
                    == mixer_output.device
                    == input_embeds.device
                    and running_block.is_contiguous()
                    and mixer_output.is_contiguous()
                    and not running_block.requires_grad
                    and not mixer_output.requires_grad
                ):
                    feed_forward_input, running_block = add_and_mix_chat_block(
                        running_block,
                        mixer_output,
                        queries[2 * layer_offset + 1],
                        mixed,
                        log_weight_sums,
                        layer.ffn_norm.weight,
                        query_index=2 * layer_offset + 1,
                        source_epsilon=epsilon,
                        norm_epsilon=layer.ffn_norm.epsilon,
                    )
                else:
                    if layer_offset == 0:
                        running_block = mixer_output
                    else:
                        running_block = running_block + mixer_output
                    feed_forward_input = mix_running_block(
                        running_block,
                        queries[2 * layer_offset + 1],
                        mixed,
                        log_weight_sums,
                        layer.ffn_norm.weight,
                        query_index=2 * layer_offset + 1,
                        source_epsilon=epsilon,
                        norm_epsilon=layer.ffn_norm.epsilon,
                        output_dtype=model_dtype,
                        is_chat_format=self.is_chat_format,
                    )
                running_block = running_block + layer.feed_forward(feed_forward_input)
        blocks[:, block_count] = running_block
        output_query = self.block_attnres_queries[-1:]
        mixed, log_weight_sums = mix_blocks(
            blocks,
            block_count + 1,
            output_query,
            epsilon=epsilon,
            reuse_chunks=reuse_chunks,
        )
        return mix_running_block(
            None,
            output_query[0],
            mixed,
            log_weight_sums,
            self.out_norm.weight,
            query_index=0,
            source_epsilon=epsilon,
            norm_epsilon=self.out_norm.epsilon,
            output_dtype=model_dtype,
            is_chat_format=self.is_chat_format,
        )

    def forward_full_residual(
        self,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> torch.Tensor:
        token_count, hidden_size = input_embeds.shape
        epsilon = self.config.rms_norm_eps
        model_dtype = input_embeds.dtype
        # Keep sublayer outputs in model precision and compute the residual mix in float32.
        values = torch.empty(
            (token_count, self.query_count, hidden_size),
            dtype=model_dtype,
            device=input_embeds.device,
        )
        value_logits = torch.empty(
            (token_count, self.query_count, self.query_count),
            dtype=torch.float32,
            device=input_embeds.device,
        )
        mixer_input = store_and_mix_values(
            F.rms_norm(input_embeds.float(), (hidden_size,), None, epsilon).to(
                model_dtype
            ),
            values,
            self.block_attnres_queries,
            value_logits,
            self.layers[0].attention_norm.weight,
            value_index=0,
            store_epsilon=epsilon,
            mix_epsilon=self.layers[0].attention_norm.epsilon,
            output_dtype=model_dtype,
        )
        for layer_index, layer in enumerate(self.layers):
            sublayer_index = 2 * layer_index
            if layer.is_full_attention:
                mixer_output = layer.attention(mixer_input, positions, forward_batch)
            else:
                mixer_output = layer.attention(mixer_input, forward_batch)
            feed_forward_input = store_and_mix_values(
                mixer_output,
                values,
                self.block_attnres_queries,
                value_logits,
                layer.ffn_norm.weight,
                value_index=sublayer_index + 1,
                store_epsilon=epsilon,
                mix_epsilon=layer.ffn_norm.epsilon,
                output_dtype=model_dtype,
            )
            # The last layer's output is mixed for the final query under the output norm.
            if layer_index + 1 < len(self.layers):
                next_norm = self.layers[layer_index + 1].attention_norm
            else:
                next_norm = self.out_norm
            mixer_input = store_and_mix_values(
                layer.feed_forward(feed_forward_input),
                values,
                self.block_attnres_queries,
                value_logits,
                next_norm.weight,
                value_index=sublayer_index + 2,
                store_epsilon=epsilon,
                mix_epsilon=next_norm.epsilon,
                output_dtype=model_dtype,
            )
        return mixer_input


class Zonos3SGLangModel(nn.Module):
    """Frame embeddings in, backbone hidden states out; the runner computes the logits.

    Prefill reads summed frame embeddings from input_embeds; decode reads the leading rows of decode_input_embedding, which the runner fills with each request's last frame in batch order.
    """

    def __init__(
        self,
        config: Zonos3Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        """The signature is the SGLang model loader contract; prefix is unused."""
        super().__init__()
        self.config = config
        hidden_size = config.hidden_size
        self.embedders = nn.ModuleList(
            [
                nn.Embedding(config.audio_vocab_size, hidden_size)
                for _ in range(config.context_codebook_count)
            ]
            + [nn.Embedding(config.text_pad_id + 1, hidden_size)]
        )
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(bucket_count + 1, hidden_size)
            for bucket_count in config.condition_bucket_counts
        )
        # The prefill CUDA graph runner captures the module named model, which owns the layers.
        self.model = Zonos3Backbone(config, quant_config)
        self.multi_output = nn.Linear(
            hidden_size, config.codebook_count * config.audio_vocab_size, bias=False
        )
        self.padded_multi_output_weight: torch.Tensor | None = None
        if config.has_text_head:
            self.multi_output_text: nn.Linear | None = nn.Linear(
                hidden_size, config.text_pad_id, bias=False
            )
        else:
            self.multi_output_text = None
        self.context_dequantizer: Zonos3ContextDequantizer | None = None
        if config.context_frames_per_row > 0 and not config.wave_encoder_file:
            dequantizer_file = torch.load(
                config.context_dequantizer_file, map_location="cpu", weights_only=True
            )
            self.context_dequantizer = Zonos3ContextDequantizer(
                **dequantizer_file["shape"]
            ).float()
            self.context_dequantizer.load_state_dict(dequantizer_file["state"])
        else:
            pass
        if config.context_frames_per_row > 0:
            self.refcomp_projection: nn.Linear | None = nn.Linear(
                config.context_frames_per_row * config.context_latent_size, hidden_size
            )
            self.refcomp_transformer: Zonos3ContextEncoder | None = (
                Zonos3ContextEncoder(config)
            )
        else:
            self.refcomp_projection = None
            self.refcomp_transformer = None
        self.decode_input_embedding = nn.Embedding(
            get_schedule().max_running_requests, hidden_size
        )
        # A DFlash draft's features: the mixer inputs of these layers, then the backbone output (the layer count), in this order; None without a draft.
        self.draft_feature_layers: list[int] | None = None
        # Built on a draft's first use: the text rows' embeddings and the vocabulary-sharded text head it proposes through.
        self.text_row_embedding: nn.Embedding | None = None
        self.draft_text_head: ParallelLMHead | None = None
        self.requires_grad_(False)

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """SGLang's id i is the output of layer i, which block AttnRes has only as the next layer's mixer input; the last id is the backbone output."""
        if self.config.residual_type != "block_attnres":
            raise ValueError("Zonos3 DFlash capture needs block_attnres")
        elif layer_ids != sorted(set(layer_ids)) or not all(
            0 <= layer_id < self.config.num_hidden_layers for layer_id in layer_ids
        ):
            # Increasing ids keep the backbone output, the last layer's id, last among the features.
            raise ValueError(
                f"DFlash target layer ids {layer_ids} must increase within "
                f"[0, {self.config.num_hidden_layers})"
            )
        else:
            self.draft_feature_layers = [layer_id + 1 for layer_id in layer_ids]
            self.model.captured_layers = [
                layer
                for layer in self.draft_feature_layers
                if layer < self.config.num_hidden_layers
            ]

    def get_input_embeddings(self) -> nn.Embedding:
        """The embedding [text vocab + 1, hidden] of a text row: its text column plus the audio padding of the context codebooks; the last id is the text pad."""
        if self.text_row_embedding is None:
            config = self.config
            rows = torch.full(
                (config.text_pad_id + 1, config.codebook_count + 1),
                config.audio_pad_id,
                dtype=torch.int64,
                device=self.multi_output.weight.device,
            )
            rows[:, config.codebook_count] = torch.arange(
                config.text_pad_id + 1, device=rows.device
            )
            self.text_row_embedding = nn.Embedding.from_pretrained(
                self.embed_rows(rows).to(self.multi_output.weight.dtype), freeze=True
            )
        else:
            pass
        return self.text_row_embedding

    @property
    def lm_head(self) -> ParallelLMHead:
        """The text head sharded over the vocabulary, as SGLang's draft samplers read a target head."""
        if self.draft_text_head is None:
            assert self.multi_output_text is not None
            weight = self.multi_output_text.weight
            head = ParallelLMHead(
                self.config.text_pad_id, weight.shape[1], params_dtype=weight.dtype
            ).to(weight.device)
            head.weight_loader(head.weight, weight)
            self.draft_text_head = head
        else:
            pass
        return self.draft_text_head

    def verify_text_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Soft-capped float32 text logits [tokens, text vocab + 1]; the text pad column, the draft's mask token, is never chosen."""
        softcap = self.config.logit_softcap
        logits = softcap * torch.tanh(
            self.compute_text_logits(hidden_states).float() / softcap
        )
        return F.pad(logits, (0, 1), value=float("-inf"))

    def embed_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Float32 sum of the embedded columns of int64 frame rows [tokens, frame_width]: the leading context codebooks and the text column."""
        embeddings = self.embedders[-1](rows[:, self.config.codebook_count]).float()
        for column_index in range(self.config.context_codebook_count):
            embeddings = (
                embeddings + self.embedders[column_index](rows[:, column_index]).float()
            )
        return embeddings

    def embed_context(self, segment: ContextSegment) -> torch.Tensor:
        """Model-dtype row embeddings [rows, hidden] of one clip's compressed context."""
        assert self.refcomp_projection is not None
        assert self.refcomp_transformer is not None
        projection_weight = self.refcomp_projection.weight
        if self.context_dequantizer is None:
            assert segment.frames.is_floating_point()
            latents = segment.frames.to(projection_weight)
        else:
            latents = self.context_dequantizer(
                segment.frames.to(projection_weight.device)
            ).to(projection_weight.dtype)
        return self.refcomp_projection(
            group_frames(
                latents, segment.frames_per_row, self.config.context_frames_per_row
            )
        ) + self.refcomp_transformer(latents, segment.frames_per_row)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Model-dtype logits [tokens, codebooks, audio vocab] before the soft cap, which the sampler applies."""
        if self.padded_multi_output_weight is not None:
            raw_logits = F.linear(hidden_states, self.padded_multi_output_weight)[
                :, : self.multi_output.out_features
            ]
            return raw_logits.unflatten(
                1, (self.config.codebook_count, self.config.audio_vocab_size)
            )
        else:
            return self.multi_output(hidden_states).view(
                -1, self.config.codebook_count, self.config.audio_vocab_size
            )

    def compute_text_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Model-dtype text logits [tokens, text vocab]."""
        assert self.multi_output_text is not None
        return self.multi_output_text(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        omni_prefill_rids: list[str] | None = None,
    ) -> LogitsProcessorOutput:
        """omni_prefill_rids comes with the prefill embeddings; the hidden states do not depend on it."""
        is_verify = forward_batch.forward_mode.is_target_verify()
        if input_embeds is not None:
            pass
        elif is_verify:
            # A verify feeds text ids: the draft proposes text rows only.
            input_embeds = self.get_input_embeddings()(input_ids)
        elif forward_batch.forward_mode.is_decode():
            # note (zhaochenyang20): the runner's row ids count up from zero, so the rows are a view and the decode graph skips a gather kernel.
            input_embeds = self.decode_input_embedding.weight[: input_ids.shape[0]]
        else:
            raise RuntimeError("Zonos3 prefill needs the runner's frame embeddings")
        output = self.model(input_ids, positions, forward_batch, input_embeds)
        if isinstance(output, torch.Tensor):
            return LogitsProcessorOutput(
                next_token_logits=output.new_empty((output.shape[0], 1)),
                hidden_states=output,
            )
        else:
            # A draft's batch: the prefill CUDA graph replays the backbone, and this tail runs eagerly on its outputs.
            hidden_states, mixer_inputs = output
            return self.draft_features_output(
                hidden_states, list(mixer_inputs), forward_batch, is_verify
            )

    def draft_features_output(
        self,
        hidden_states: torch.Tensor,
        mixer_inputs: list[torch.Tensor],
        forward_batch: ForwardBatch,
        is_verify: bool,
    ) -> LogitsProcessorOutput:
        """Text logits of every verify row or each prefill's last row, and every row's draft features [tokens, features * hidden]: the captured mixer inputs, then the backbone output when the draft reads it, each RMS-normed as the draft trained on them."""
        assert self.draft_feature_layers is not None
        if self.draft_feature_layers[-1] == self.config.num_hidden_layers:
            mixer_inputs.append(hidden_states)
        else:
            pass
        features = torch.stack(mixer_inputs, dim=1).float()
        features = F.rms_norm(features, (features.shape[-1],)).to(hidden_states.dtype)
        if is_verify:
            logit_rows = hidden_states
        else:
            logit_rows = hidden_states[
                torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            ]
        return LogitsProcessorOutput(
            next_token_logits=self.verify_text_logits(logit_rows),
            hidden_states=features.flatten(1),
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Decode packed experts and restore training names before selecting each tensor-parallel shard."""
        parameters = dict(self.named_parameters())
        rank_count = get_parallel().tp_size
        rank = get_parallel().tp_rank
        loaded_names: set[str] = set()
        device = self.multi_output.weight.device
        for checkpoint_name, tensor in training_weights(
            weights, device, keep_packed_experts=EXPERT_MODE == "nvfp4"
        ):
            if checkpoint_name.startswith(
                UNUSED_CHECKPOINT_PREFIXES
            ) or checkpoint_name.endswith(UNUSED_CHECKPOINT_SUFFIXES):
                continue
            else:
                pass
            parameter_name = checkpoint_name
            for checkpoint_fragment, parameter_fragment in CHECKPOINT_RENAMES:
                parameter_name = parameter_name.replace(
                    checkpoint_fragment, parameter_fragment
                )
            if checkpoint_name.startswith(BACKBONE_CHECKPOINT_PREFIXES):
                parameter_name = f"{BACKBONE_PARAMETER_PREFIX}{parameter_name}"
            else:
                pass
            if EXPERT_MODE == "nvfp4" and ".experts." in parameter_name:
                self.load_packed_expert_tensor(
                    parameter_name, tensor, parameters, loaded_names
                )
                continue
            elif EXPERT_MODE != "bf16" and parameter_name.endswith(
                (".experts.w13_weight", ".experts.w2_weight")
            ):
                self.load_expert_weight(
                    parameter_name, tensor, parameters, loaded_names
                )
                continue
            else:
                pass
            parameter = parameters[parameter_name]
            tensor = rank_shard(
                checkpoint_name,
                tensor,
                self.config,
                rank=rank,
                rank_count=rank_count,
            )
            if checkpoint_name.endswith(FUSED_CHECKPOINT_SUFFIXES):
                tensor = tensor.reshape(parameter.shape)
            elif tensor.shape != parameter.shape:
                raise ValueError(
                    f"{checkpoint_name} has shape {tuple(tensor.shape)}; the model "
                    f"expects {tuple(parameter.shape)}"
                )
            else:
                pass
            parameter.data.copy_(tensor.to(parameter.dtype))
            loaded_names.add(parameter_name)
        missing_names = {
            name
            for name in set(parameters) - loaded_names - RUNTIME_PARAMETER_NAMES
            if not name.startswith(DEQUANTIZER_PARAMETER_PREFIX)
            and not name.endswith(NVFP4_UNUSED_PARAMETER_SUFFIXES)
        }
        if missing_names:
            raise ValueError(f"checkpoint is missing {sorted(missing_names)}")
        else:
            pass
        self.prepare_for_inference()

    def prepare_for_inference(self) -> None:
        """Build the packed and aligned weights once loading finishes; the original parameters become views of them."""
        for layer in self.model.layers:
            if isinstance(layer.attention, Zonos3Attention):
                layer.attention.prepare_for_inference()
            else:
                pass
        # note (XXXXRT666): ZONOS3-Mini's audio head has 40980 rows (4 mod 16), which fell back to an SM80 align2 CUTLASS GEMM on H200; padding 12 zero rows to 40992 enables SM90 Hopper GEMM (1.3-1.9x faster) with zero-copy strided logits read by sample_code_rows.
        remainder = self.multi_output.out_features % MULTI_OUTPUT_ALIGNMENT
        if self.multi_output.weight.is_cuda and remainder != 0:
            pad_rows = MULTI_OUTPUT_ALIGNMENT - remainder
            self.padded_multi_output_weight = F.pad(
                self.multi_output.weight.data, (0, 0, 0, pad_rows)
            )
            self.multi_output.weight.data = self.padded_multi_output_weight[
                : self.multi_output.out_features
            ]
        else:
            self.padded_multi_output_weight = None

    def load_packed_expert_tensor(
        self,
        parameter_name: str,
        tensor: torch.Tensor,
        parameters: dict[str, nn.Parameter],
        loaded_names: set[str],
    ) -> None:
        """One stored tensor of an NVFP4 expert matrix (packed e2m1 codes [experts, rows, columns / 2], e4m3 block scales [experts, rows, columns / 16] or an fp32 scale per expert), copied as stored into sglang's NVFP4 experts on one GPU (no tensor parallelism)."""
        assert (
            get_parallel().tp_size == 1
        ), "quantized and offload experts run on one GPU"
        suffix = expert_suffix(parameter_name)
        if suffix is None:
            raise ValueError(
                f"ZONOS3_EXPERTS=nvfp4 needs a checkpoint with NVFP4 experts; {parameter_name} is not packed"
            )
        else:
            parameter_name = (
                parameter_name.removesuffix(suffix) + NVFP4_PARAMETER_SUFFIXES[suffix]
            )
        parameter = parameters[parameter_name]
        if suffix == GLOBAL_SCALE_SUFFIX and parameter.dim() == 2:
            # The gate and up halves of a matrix share its scale.
            tensor = tensor[:, None].expand_as(parameter)
        else:
            pass
        if tensor.shape != parameter.shape or (
            suffix != GLOBAL_SCALE_SUFFIX and tensor.dtype != parameter.dtype
        ):
            raise ValueError(
                f"{parameter_name} is {tensor.dtype} {tuple(tensor.shape)}; the model "
                f"expects {parameter.dtype} {tuple(parameter.shape)}"
            )
        else:
            parameter.data.copy_(tensor)
            loaded_names.add(parameter_name)

    def load_expert_weight(
        self,
        parameter_name: str,
        tensor: torch.Tensor,
        parameters: dict[str, nn.Parameter],
        loaded_names: set[str],
    ) -> None:
        """An expert tensor [experts, rows, columns] of the fp8, int8 or offload mode, on one GPU (no tensor parallelism)."""
        assert (
            get_parallel().tp_size == 1
        ), "quantized and offload experts run on one GPU"
        module_name, weight_name = parameter_name.rsplit(".", 1)
        if EXPERT_MODE in ("fp8", "int8"):
            quantized, scale = quantize_blocks(
                tensor.to("cuda", non_blocking=True), EXPERT_MODE
            )
            parameters[parameter_name].data.copy_(quantized)
            parameters[f"{parameter_name}_scale_inv"].data.copy_(scale)
            loaded_names.update({parameter_name, f"{parameter_name}_scale_inv"})
        else:
            moe = self.get_submodule(module_name.removesuffix(".experts"))
            if moe.experts_on_host:
                host = moe.host_w13 if weight_name == "w13_weight" else moe.host_w2
                host.copy_(tensor.to(torch.bfloat16))
            else:
                parameters[parameter_name].data.copy_(tensor.to(torch.bfloat16))
            loaded_names.add(parameter_name)


EntryClass = Zonos3SGLangModel
