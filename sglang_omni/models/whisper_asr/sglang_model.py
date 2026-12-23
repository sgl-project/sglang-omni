# SPDX-License-Identifier: Apache-2.0
"""SGLang-native Whisper ASR model.

The Whisper encoder runs as the encoder side of an encoder-decoder SGLang
request. The decoder uses RadixAttention for both autoregressive self-attention
and cached cross-attention over encoder states, so normal SGLang KV cache,
CUDA Graph, and torch.compile paths apply to decode.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.layers.conv import Conv1dLayer
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import async_h2d, cpu_has_amx_support, is_flashinfer_available
from sglang.srt.utils.device import use_intel_amx_backend
from torch import nn
from transformers import WhisperConfig
from transformers.activations import ACT2FN

from sglang_omni.models.whisper_asr.encoder_cuda_graph import (
    WhisperEncoderCudaGraphRunner,
)
from sglang_omni.models.whisper_asr.shared_cross_attention import (
    WhisperSharedCrossAttentionController,
)
from sglang_omni.models.whisper_asr.start_of_transcript import WhisperStartOfTranscript
from sglang_omni.platforms import current_platform

if is_flashinfer_available():
    from sglang_omni.model_runner.decode_attention_metadata import (
        DecodeAttentionMetadata,
    )
else:
    pass

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import MultimodalDataItem
else:
    pass

# note (ratish): the FA4 kernels load cutlass at import, which only the CUDA build installs.
if current_platform.is_cuda():
    from sglang.kernels.ops.attention.flash_attn.cute.interface import flash_attn_func
else:
    flash_attn_func = None

try:
    from flashinfer.norm import layernorm as flashinfer_layer_norm
except (ImportError, AttributeError):
    flashinfer_layer_norm = None

logger = logging.getLogger(__name__)

_QKV_SHARDS = {"q_proj": 0, "k_proj": 1, "v_proj": 2}
_KV_SHARDS = {"k_proj": 0, "v_proj": 1}
AMX_LINEAR_OUTPUT_TILE = 16


class WhisperAMXLinear(nn.Linear):
    def __init__(self, input_features: int, output_features: int) -> None:
        super().__init__(input_features, output_features)
        self.amx_weight_method = PackWeightMethod(weight_names=["weight"])

    def pack_amx_weights(self) -> None:
        self.amx_weight_method.process_weights_after_loading(self)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if use_intel_amx_backend(self):
            input_shape = hidden_states.shape
            flattened_states = hidden_states.reshape(-1, self.in_features)
            output = torch.ops.sgl_kernel.weight_packed_linear(
                flattened_states,
                self.weight,
                self.bias,
                True,
            )
            return output.reshape(*input_shape[:-1], self.out_features)
        else:
            return super().forward(hidden_states)


class WhisperAMXLMHead(nn.Module):
    """Pre-packed CPU AMX LM head mirroring tied embed_tokens weights."""

    def __init__(self, embedding_weight: torch.Tensor) -> None:
        super().__init__()
        vocab_size, hidden_size = embedding_weight.shape
        remainder = vocab_size % AMX_LINEAR_OUTPUT_TILE
        if remainder != 0:
            padded_vocab_size = vocab_size + (AMX_LINEAR_OUTPUT_TILE - remainder)
            weight_data = torch.zeros(
                (padded_vocab_size, hidden_size),
                dtype=embedding_weight.dtype,
                device=embedding_weight.device,
            )
            weight_data[:vocab_size].copy_(embedding_weight.detach())
        else:
            weight_data = embedding_weight.detach().clone()
        self.weight = nn.Parameter(weight_data, requires_grad=False)
        self.amx_weight_method = PackWeightMethod(weight_names=["weight"])
        self.amx_weight_method.process_weights_after_loading(self)


class WhisperLayerNorm(nn.LayerNorm):
    """LayerNorm that dispatches eligible CPU inference inputs to SGLang."""

    def can_use_cpu_kernel(self, hidden_states: torch.Tensor) -> bool:
        return (
            hidden_states.device.type == "cpu"
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
            and hidden_states.ndim in (2, 3)
            and hidden_states.numel() > 0
            and hidden_states.is_contiguous()
            and len(self.normalized_shape) == 1
            and hidden_states.shape[-1] == self.normalized_shape[0]
            and self.weight is not None
            and self.bias is not None
            and self.weight.device == hidden_states.device
            and self.bias.device == hidden_states.device
            and self.weight.dtype == hidden_states.dtype
            and self.bias.dtype == hidden_states.dtype
            and self.weight.is_contiguous()
            and self.bias.is_contiguous()
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cpu")
            and cpu_has_amx_support()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            if (
                # fused_add_layernorm_cpu mutates residual in-place without a
                # Tensor(a!) schema annotation, so skip it under torch.compile.
                not torch.compiler.is_compiling()
                and self.can_use_cpu_kernel(hidden_states)
                and residual.device == hidden_states.device
                and residual.dtype == hidden_states.dtype
                and residual.shape == hidden_states.shape
                and residual.is_contiguous()
                and hasattr(torch.ops.sgl_kernel, "fused_add_layernorm_cpu")
            ):
                normalized = torch.ops.sgl_kernel.fused_add_layernorm_cpu(
                    hidden_states, residual, self.weight, self.bias, self.eps
                )
                return normalized, residual
            else:
                residual = residual + hidden_states
                return self.forward(residual), residual
        elif self.can_use_cpu_kernel(hidden_states) and hasattr(
            torch.ops.sgl_kernel, "layernorm_cpu"
        ):
            return torch.ops.sgl_kernel.layernorm_cpu(
                hidden_states, self.weight, self.bias, self.eps
            )
        else:
            return super().forward(hidden_states)


class WhisperDecoderLayerNorm(WhisperLayerNorm):
    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            return super().forward(hidden_states, residual)
        elif (
            not torch.compiler.is_compiling()
            and flashinfer_layer_norm is not None
            and os.environ.get("FLASHINFER_USE_CUDA_NORM") != "1"
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and self.weight is not None
            and self.bias is not None
            and self.weight.dtype == hidden_states.dtype
            and self.bias.dtype == hidden_states.dtype
        ):
            return flashinfer_layer_norm(
                hidden_states, self.weight, self.bias, self.eps
            )
        else:
            return super().forward(hidden_states)


def admits_audio(forward_batch: ForwardBatch) -> bool:
    """Whether this forward brings encoder states to cache for cross-attention.

    Decode and speculative verify read the K/V their request's prefill cached.
    """
    return not (
        forward_batch.forward_mode.is_decode()
        or forward_batch.forward_mode.is_target_verify()
        or all(forward_batch.encoder_cached)
    )


def load_projection_shard(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    shard: int,
    shard_size: int,
) -> None:
    target = param.data.narrow(0, shard * shard_size, shard_size)
    default_weight_loader(target, loaded_weight)


@torch.library.custom_op("sglang_omni::whisper_encoder_attention", mutates_args=())
def whisper_encoder_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, backend: str
) -> torch.Tensor:
    """Non-causal attention over [batch, frames, heads, head_dim] encoder states."""
    if backend not in ("auto", "sdpa", "fa4", "intel_amx"):
        raise ValueError(f"Unknown Whisper encoder attention backend: {backend}")
    else:
        pass
    can_use_amx = (
        backend in ("auto", "intel_amx")
        and query.device.type == "cpu"
        and query.dtype in (torch.float16, torch.bfloat16)
        and query.shape[-1] % 2 == 0
        and query.shape[0] > 0
        and query.shape[1] > 0
        and cpu_has_amx_support()
        and hasattr(torch.ops.sgl_kernel, "flash_attn_varlen_func")
    )
    can_use_fa4 = (
        flash_attn_func is not None
        and query.device.type == "cuda"
        and query.dtype in (torch.float16, torch.bfloat16)
        and query.shape[-1] == 64
        and torch.cuda.get_device_capability(query.device)[0] >= 9
    )
    if backend == "intel_amx" and not can_use_amx:
        raise RuntimeError(
            "Intel AMX requires the SGLang CPU kernel and eligible CPU inputs"
        )
    elif can_use_amx:
        batch_size, sequence_length, num_heads, head_dim = query.shape
        cumulative_sequence_lengths = torch.arange(
            0, (batch_size + 1) * sequence_length, sequence_length, dtype=torch.int32
        )
        attention_output = torch.ops.sgl_kernel.flash_attn_varlen_func(
            query.reshape(-1, num_heads, head_dim),
            key.reshape(-1, num_heads, head_dim),
            value.reshape(-1, num_heads, head_dim),
            cumulative_sequence_lengths,
            cumulative_sequence_lengths,
            sequence_length,
            sequence_length,
            False,
        )
        return attention_output.reshape(
            batch_size, sequence_length, num_heads, head_dim
        ).contiguous()
    elif backend == "fa4" and not can_use_fa4:
        raise RuntimeError("FA4 requires an installed backend and eligible CUDA inputs")
    elif backend != "sdpa" and can_use_fa4:
        attention_output = flash_attn_func(query, key, value, causal=False)
        if isinstance(attention_output, tuple):
            return attention_output[0].contiguous()
        else:
            return attention_output.contiguous()
    else:
        return (
            F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
            )
            .transpose(1, 2)
            .contiguous()
        )


@whisper_encoder_attention.register_fake
def whisper_encoder_attention_shape(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, backend: str
) -> torch.Tensor:
    return torch.empty_like(query, memory_format=torch.contiguous_format)


class WhisperEncoderAttention(nn.Module):
    def __init__(self, config: WhisperConfig) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.backend = config.to_dict().get("encoder_attention_backend", "auto")
        self.qkv_proj = whisper_linear(self.embed_dim, 3 * self.embed_dim)
        with torch.no_grad():
            self.qkv_proj.bias[self.embed_dim : 2 * self.embed_dim].zero_()
        self.out_proj = whisper_linear(self.embed_dim, self.embed_dim)

    def shape(self, states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = states.shape
        return states.reshape(batch_size, seq_len, self.num_heads, self.head_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query, key, value = self.qkv_proj(hidden_states).chunk(3, dim=-1)
        attn_output = whisper_encoder_attention(
            self.shape(query), self.shape(key), self.shape(value), self.backend
        )
        attn_output = attn_output.reshape(
            hidden_states.shape[0],
            hidden_states.shape[1],
            self.embed_dim,
        )
        return self.out_proj(attn_output)


class WhisperEncoderLayer(nn.Module):
    def __init__(self, config: WhisperConfig) -> None:
        super().__init__()
        self.self_attn = WhisperEncoderAttention(config)
        self.self_attn_layer_norm = WhisperLayerNorm(config.d_model)
        self.fc1 = whisper_linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = whisper_linear(config.encoder_ffn_dim, config.d_model)
        self.final_layer_norm = WhisperLayerNorm(config.d_model)
        self.activation_fn = ACT2FN[config.activation_function]

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.self_attn_layer_norm(hidden_states)
        else:
            hidden_states, residual = self.self_attn_layer_norm(hidden_states, residual)
        hidden_states = self.self_attn(hidden_states)

        hidden_states, residual = self.final_layer_norm(hidden_states, residual)
        hidden_states = self.fc2(self.activation_fn(self.fc1(hidden_states)))
        return hidden_states, residual


class WhisperEncoder(nn.Module):
    def __init__(self, config: WhisperConfig) -> None:
        super().__init__()
        self.config = config
        self.conv1 = Conv1dLayer(
            config.num_mel_bins,
            config.d_model,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = Conv1dLayer(
            config.d_model,
            config.d_model,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.embed_positions = nn.Embedding(config.max_source_positions, config.d_model)
        self.layers = nn.ModuleList(
            [WhisperEncoderLayer(config) for _ in range(config.encoder_layers)]
        )
        self.layer_norm = WhisperLayerNorm(config.d_model)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        # Note:(Chenchen Hong) move input_features to the conv weight's device
        # (not just dtype), else the CUDA conv1 raises a device-mismatch error.
        hidden_states = input_features.to(
            device=self.conv1.weight.device, dtype=self.conv1.weight.dtype
        )
        hidden_states = F.gelu(self.conv1(hidden_states))
        if (
            use_intel_amx_backend(self.conv2)
            and hidden_states.device.type == "cpu"
            and hasattr(self.conv2, "forward_cpu_nhwc")
        ):
            hidden_states = F.gelu(
                self.conv2.forward_cpu_nhwc(hidden_states.contiguous())
            )
        else:
            hidden_states = F.gelu(self.conv2(hidden_states))
            # note (ericligit05): elementwise ops keep their first input's strides, so a
            # permuted view here would leave every residual add and LayerNorm input of all
            # encoder layers in the conv's [B, C, T] layout.
            hidden_states = hidden_states.permute(0, 2, 1).contiguous()

        embed_pos = self.embed_positions.weight[: hidden_states.shape[1]]
        hidden_states = hidden_states + embed_pos.to(hidden_states.device)

        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual)
        if residual is not None:
            hidden_states, _ = self.layer_norm(hidden_states, residual)
            return hidden_states
        else:
            return self.layer_norm(hidden_states)


class WhisperSGLangSelfAttention(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        del quant_config, prefix
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.decoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv_proj = whisper_linear(self.embed_dim, 3 * self.embed_dim)
        with torch.no_grad():
            self.qkv_proj.bias[self.embed_dim : 2 * self.embed_dim].zero_()
        self.out_proj = whisper_linear(self.embed_dim, self.embed_dim)
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_heads,
            layer_id=layer_id,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        query, key, value = self.qkv_proj(hidden_states).chunk(3, dim=-1)
        query = query.view(-1, self.num_heads, self.head_dim)
        key = key.view(-1, self.num_heads, self.head_dim)
        value = value.view(-1, self.num_heads, self.head_dim)
        attn_output = self.attn(query, key, value, forward_batch)
        attn_output = attn_output.reshape(hidden_states.shape[:-1] + (self.embed_dim,))
        return self.out_proj(attn_output)


class WhisperSGLangCrossAttention(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        del quant_config, prefix
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.decoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.kv_proj = whisper_linear(self.embed_dim, 2 * self.embed_dim)
        with torch.no_grad():
            self.kv_proj.bias[: self.embed_dim].zero_()
        self.q_proj = whisper_linear(self.embed_dim, self.embed_dim)
        self.out_proj = whisper_linear(self.embed_dim, self.embed_dim)
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_heads,
            layer_id=layer_id,
            is_cross_attention=True,
        )
        self.shared_cross_attention: WhisperSharedCrossAttentionController | None = None

    def cache_encoder_states(
        self,
        cross_attention_states: torch.Tensor,
        cache_loc: torch.Tensor,
    ) -> None:
        key, value = self.kv_proj(cross_attention_states).chunk(2, dim=-1)
        key = key.view(-1, self.num_heads, self.head_dim)
        value = value.view(-1, self.num_heads, self.head_dim)
        get_attn_backend().token_to_kv_pool.set_kv_buffer(
            self.attn,
            KVWriteLoc(cache_loc),
            key,
            value,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        query = self.q_proj(hidden_states).view(-1, self.num_heads, self.head_dim)
        if self.shared_cross_attention is not None:
            shared_output = self.shared_cross_attention.forward_layer(
                query, self.attn, forward_batch
            )
        else:
            shared_output = None
        if shared_output is not None:
            attn_output = shared_output
        else:
            attn_output = self.attn(query, None, None, forward_batch)
        attn_output = attn_output.reshape(hidden_states.shape[:-1] + (self.embed_dim,))
        return self.out_proj(attn_output)


class WhisperDecoderLayer(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        num_decoder_layers = int(config.decoder_layers)
        self.self_attn = WhisperSGLangSelfAttention(
            config,
            layer_id=layer_idx,
            quant_config=quant_config,
        )
        self.self_attn_layer_norm = WhisperDecoderLayerNorm(config.d_model)
        self.encoder_attn = WhisperSGLangCrossAttention(
            config,
            layer_id=num_decoder_layers + layer_idx,
            quant_config=quant_config,
        )
        self.encoder_attn_layer_norm = WhisperDecoderLayerNorm(config.d_model)
        self.fc1 = whisper_linear(config.d_model, config.decoder_ffn_dim)
        self.fc2 = whisper_linear(config.decoder_ffn_dim, config.d_model)
        self.final_layer_norm = WhisperDecoderLayerNorm(config.d_model)
        self.activation_fn = ACT2FN[config.activation_function]

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.self_attn_layer_norm(hidden_states)
        else:
            hidden_states, residual = self.self_attn_layer_norm(hidden_states, residual)
        hidden_states = self.self_attn(hidden_states, forward_batch)

        hidden_states, residual = self.encoder_attn_layer_norm(hidden_states, residual)
        hidden_states = self.encoder_attn(hidden_states, forward_batch)

        hidden_states, residual = self.final_layer_norm(hidden_states, residual)
        hidden_states = self.fc2(self.activation_fn(self.fc1(hidden_states)))
        return hidden_states, residual


class WhisperDecoder(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_positions = nn.Embedding(
            config.max_target_positions,
            config.d_model,
        )
        self.layers = nn.ModuleList(
            [
                WhisperDecoderLayer(config, layer_idx=i, quant_config=quant_config)
                for i in range(config.decoder_layers)
            ]
        )
        self.layer_norm = WhisperDecoderLayerNorm(config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_input_ids(input_ids, positions)
            if input_embeds is None
            else input_embeds
        )
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, forward_batch, residual)
        if residual is not None:
            hidden_states, _ = self.layer_norm(hidden_states, residual)
            return hidden_states
        else:
            return self.layer_norm(hidden_states)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        return hidden_states + self.embed_positions(positions).to(hidden_states.device)


class WhisperDecoderModel(nn.Module):
    """The decoder side of WhisperModel, for a draft that reads another model's encoder."""

    def __init__(
        self,
        config: WhisperConfig,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.decoder = WhisperDecoder(config, quant_config=quant_config)

    def pack_amx_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, WhisperAMXLinear):
                module.pack_amx_weights()
            else:
                pass

    @property
    def layers(self) -> nn.ModuleList:
        return self.decoder.layers

    def cache_encoder_states(
        self,
        encoder_states: torch.Tensor,
        cache_loc: torch.Tensor,
    ) -> None:
        for layer in self.decoder.layers:
            layer.encoder_attn.cache_encoder_states(encoder_states, cache_loc)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.decoder(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
        )


class WhisperModel(WhisperDecoderModel):
    def __init__(
        self,
        config: WhisperConfig,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config, quant_config=quant_config)
        self.encoder = WhisperEncoder(config)


class WhisperForConditionalGeneration(nn.Module):
    decode_attention_metadata: DecodeAttentionMetadata | None = None

    def prepare_for_forward(self, forward_batch: ForwardBatch) -> None:
        if self.decode_attention_metadata is not None:
            self.decode_attention_metadata.observe_forward(forward_batch)
        else:
            pass

    def __init__(
        self,
        config: WhisperConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        del prefix
        super().__init__()
        self.config = config
        self.model = WhisperModel(config, quant_config=quant_config)
        self.proj_out = self.model.decoder.embed_tokens
        self.lm_head = self.proj_out
        self.logits_processor = LogitsProcessor(config)
        self.start_layer = 0
        self.end_layer = int(config.decoder_layers) * 2
        self.encoder_graph_runner: WhisperEncoderCudaGraphRunner | None = None
        self.start_of_transcript: WhisperStartOfTranscript | None = None

    def set_shared_cross_attention(
        self,
        controller: WhisperSharedCrossAttentionController,
    ) -> None:
        """Attach the shared beam cross-attention controller on all decoder layers."""
        for layer in self.model.decoder.layers:
            layer.encoder_attn.shared_cross_attention = controller

    def init_encoder_graphs(
        self,
        batch_buckets: list[int] | tuple[int, ...],
        input_feature_len: int,
    ) -> None:
        """Capture fixed-shape Whisper encoder batches after model setup."""
        if not batch_buckets:
            return
        else:
            pass
        self.encoder_graph_runner = WhisperEncoderCudaGraphRunner(
            self.model.encoder,
            num_mel_bins=int(self.config.num_mel_bins),
            input_feature_len=int(input_feature_len),
        )
        self.encoder_graph_runner.capture(batch_buckets)

    def run_encoder(self, audio_features: torch.Tensor) -> torch.Tensor:
        """Run the Whisper encoder with CUDA-graph replay when available."""
        if self.encoder_graph_runner is not None:
            try:
                return self.encoder_graph_runner.run(audio_features)
            except Exception:
                logger.exception(
                    "Whisper encoder CUDA graph replay failed; falling back to eager"
                )
        else:
            pass
        return self.model.encoder(audio_features)

    def encode_audio_features(self, items: list["MultimodalDataItem"]) -> torch.Tensor:
        """Batch-encode mel features into encoder states [B, T, H]."""
        if not items:
            raise ValueError(
                "Whisper encode_audio_features requires at least one audio item"
            )
        else:
            pass
        features: list[torch.Tensor] = []
        reference = next(self.model.encoder.parameters())
        for item in items:
            feature = item.feature
            if feature is None:
                raise RuntimeError(
                    "Whisper audio item is missing mel features; cannot encode"
                )
            else:
                pass
            if not isinstance(feature, torch.Tensor):
                feature = torch.as_tensor(feature)
            else:
                pass
            features.append(feature.to(device=reference.device, dtype=reference.dtype))
        return self.run_encoder(torch.cat(features, dim=0))

    def batch_audio_inputs(
        self,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor | None, list[int] | None]:
        if not admits_audio(forward_batch):
            return None, None
        else:
            pass

        features: list[torch.Tensor] = []
        encoder_lens: list[int] = []
        for index, mm_input in enumerate(forward_batch.mm_inputs):
            if forward_batch.encoder_cached[index] or mm_input is None:
                continue
            else:
                pass
            item_features = [
                item.feature for item in mm_input.mm_items if item.feature is not None
            ]
            if not item_features:
                continue
            else:
                pass
            features.append(torch.cat(item_features, dim=0))
            encoder_lens.append(int(forward_batch.encoder_lens_cpu[index]))

        if not features:
            return None, None
        else:
            pass
        return torch.cat(features, dim=0), encoder_lens

    def batch_precomputed_encoder_states(
        self,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor | None:
        """Collect pre-LM encoder hiddens into a flat cross-attn tensor."""
        if not admits_audio(forward_batch):
            return None
        else:
            pass

        parts: list[torch.Tensor] = []
        for index, mm_input in enumerate(forward_batch.mm_inputs):
            if forward_batch.encoder_cached[index] or mm_input is None:
                continue
            else:
                pass
            encoder_len = int(forward_batch.encoder_lens_cpu[index])
            for item in mm_input.mm_items:
                embedding = item.precomputed_embeddings
                if embedding is None:
                    continue
                else:
                    pass
                if not isinstance(embedding, torch.Tensor):
                    embedding = torch.as_tensor(embedding)
                else:
                    pass
                if embedding.dim() != 2 or embedding.shape[0] < encoder_len:
                    raise RuntimeError(
                        "Whisper precomputed encoder states "
                        f"{tuple(embedding.shape)} incompatible with "
                        f"encoder_len={encoder_len}"
                    )
                else:
                    pass
                parts.append(embedding[:encoder_len])
        if not parts:
            return None
        else:
            pass
        return torch.cat(parts, dim=0)

    @staticmethod
    def flat_encoder_result(
        encoder_states: torch.Tensor,
        encoder_lens: list[int],
    ) -> torch.Tensor:
        hidden_size = encoder_states.shape[-1]
        total_encoder_len = sum(encoder_lens)
        flat = torch.empty(
            total_encoder_len,
            hidden_size,
            device=encoder_states.device,
            dtype=encoder_states.dtype,
        )
        dst_start = 0
        for index, encoder_len in enumerate(encoder_lens):
            dst_end = dst_start + encoder_len
            flat[dst_start:dst_end] = encoder_states[index, :encoder_len]
            dst_start = dst_end
        return flat

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        del kwargs

        cross_attention_states = self.batch_precomputed_encoder_states(forward_batch)
        if cross_attention_states is None:
            audio_features, encoder_lens = self.batch_audio_inputs(forward_batch)
            if audio_features is not None and encoder_lens is not None:
                encoder_states = self.run_encoder(audio_features)
                cross_attention_states = self.flat_encoder_result(
                    encoder_states,
                    encoder_lens,
                )
            else:
                pass
        else:
            pass

        if cross_attention_states is not None:
            self.model.cache_encoder_states(
                cross_attention_states,
                forward_batch.encoder_out_cache_loc,
            )
        else:
            pass

        input_embeds = self.model.decoder.embed_input_ids(input_ids, positions)
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
        )
        if self.start_of_transcript is not None and forward_batch.forward_mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            rows = self.start_of_transcript.extend_rows(forward_batch)
            if rows.prompt_keys:
                hidden_rows = async_h2d(
                    rows.hidden_rows, dtype=torch.int64, device=hidden_states.device
                )
                self.start_of_transcript.record(
                    rows.prompt_keys,
                    self.start_of_transcript.score(
                        hidden_states.index_select(0, hidden_rows),
                        self.proj_out.weight,
                    ),
                )
            else:
                pass
        else:
            pass
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def pack_amx_lm_head(self) -> None:
        """Build a pre-packed AMX LM head on CPU while keeping embed_tokens unpacked."""
        embedding_weight = self.proj_out.weight
        if (
            current_platform.is_cpu()
            and embedding_weight.device.type == "cpu"
            and embedding_weight.dtype in (torch.float16, torch.bfloat16)
            and cpu_has_amx_support()
            and hasattr(torch.ops.sgl_kernel, "weight_packed_linear")
        ):
            packed_lm_head = WhisperAMXLMHead(embedding_weight)
            if use_intel_amx_backend(packed_lm_head):
                self.lm_head = packed_lm_head
            else:
                pass
        else:
            pass

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in weights:
            if name == "proj_out.weight":
                name = "model.decoder.embed_tokens.weight"
            else:
                pass
            projection = name.rsplit(".", 2)[-2]
            if ".self_attn." in name and projection in _QKV_SHARDS:
                target_name = name.replace(f".{projection}.", ".qkv_proj.", 1)
                param = params_dict[target_name]
                load_projection_shard(
                    param,
                    loaded_weight,
                    shard=_QKV_SHARDS[projection],
                    shard_size=self.config.d_model,
                )
                continue
            else:
                pass
            if ".encoder_attn." in name and projection in _KV_SHARDS:
                target_name = name.replace(f".{projection}.", ".kv_proj.", 1)
                param = params_dict[target_name]
                load_projection_shard(
                    param,
                    loaded_weight,
                    shard=_KV_SHARDS[projection],
                    shard_size=self.config.d_model,
                )
                continue
            else:
                pass
            if name not in params_dict:
                continue
            else:
                pass
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
        self.model.pack_amx_weights()
        self.pack_amx_lm_head()


def whisper_linear(input_features: int, output_features: int) -> nn.Linear:
    if current_platform.is_cpu():
        return WhisperAMXLinear(input_features, output_features)
    else:
        return nn.Linear(input_features, output_features)


EntryClass = WhisperForConditionalGeneration
