# SPDX-License-Identifier: Apache-2.0
"""Zonos3 token mixers: global GQA attention and the gated delta net, each split by head across tensor-parallel ranks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_reduce
from sglang.srt.layers.amx_utils import amx_process_weight_after_loading
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel
from torch import nn

from sglang_omni.models.zonos3.hf_config import Zonos3Config

QUERY_KEY_NORM_EPSILON = 1e-6


class Zonos3Attention(nn.Module):
    """GQA with weightless QK norm, per-head temperature, interleaved RoPE and a head gate; a rank holds its share of the heads."""

    def __init__(self, config: Zonos3Config, layer_id: int) -> None:
        super().__init__()
        rank_count = get_parallel().tp_size
        assert config.num_key_value_heads % rank_count == 0
        self.query_head_count = config.num_attention_heads // rank_count
        self.key_value_head_count = config.num_key_value_heads // rank_count
        self.head_dimension = config.head_dim
        self.query_dimension = self.query_head_count * self.head_dimension
        self.key_value_dimension = self.key_value_head_count * self.head_dimension
        hidden_size = config.hidden_size
        self.wq = nn.Linear(hidden_size, self.query_dimension, bias=False)
        self.wkv = nn.Linear(hidden_size, 2 * self.key_value_dimension, bias=False)
        self.wo = nn.Linear(self.query_dimension, hidden_size, bias=False)
        self.gater = nn.Linear(hidden_size, self.query_head_count, bias=False)
        self.temp = nn.Parameter(torch.empty(1, self.query_head_count, 1))
        self.packed_qkv_gate_weight: torch.Tensor | None = None
        self.cached_abs_temp: torch.Tensor | None = None
        self.rotary = get_rope(
            self.head_dimension,
            self.head_dimension,
            config.max_position_embeddings,
            int(config.rope_theta),
            is_neox_style=False,
        )
        self.attn = RadixAttention(
            self.query_head_count,
            self.head_dimension,
            self.head_dimension**-0.5,
            self.key_value_head_count,
            layer_id=layer_id,
        )

    def prepare_for_inference(self) -> None:
        """Pack the query, key-value and gate projections into one matrix, which their weights then view, and cache abs(temp) in model dtype."""
        # note (XXXXRT666): ZONOS3-Mini's full-attention q/kv/gate projections (512, 256, 16) pack into one 784-row aligned GEMM, cutting two launches and ~14 us per step on H200; caching abs(temp) removes two AbsFunctor launches per step.
        packed_rows = (
            self.query_dimension + 2 * self.key_value_dimension + self.query_head_count
        )
        if self.wq.weight.is_cuda and packed_rows % 8 == 0:
            projections = (self.wq, self.wkv, self.gater)
            self.packed_qkv_gate_weight = torch.cat(
                [projection.weight.data for projection in projections]
            )
            for projection, weight in zip(
                projections,
                self.packed_qkv_gate_weight.split(
                    [projection.out_features for projection in projections]
                ),
                strict=True,
            ):
                projection.weight.data = weight
        else:
            self.packed_qkv_gate_weight = None
        self.cached_abs_temp = self.temp.abs().to(self.wq.weight.dtype).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        token_count = hidden_states.shape[0]
        if self.packed_qkv_gate_weight is not None:
            projected = F.linear(hidden_states, self.packed_qkv_gate_weight)
            q_proj, k_proj, v, gate_logits = projected.split(
                [
                    self.query_dimension,
                    self.key_value_dimension,
                    self.key_value_dimension,
                    self.query_head_count,
                ],
                dim=-1,
            )
            gate = torch.sigmoid(gate_logits)
            q = q_proj.view(token_count, self.query_head_count, self.head_dimension)
            k = k_proj.view(token_count, self.key_value_head_count, self.head_dimension)
        else:
            gate = torch.sigmoid(self.gater(hidden_states))
            q = self.wq(hidden_states).view(
                token_count, self.query_head_count, self.head_dimension
            )
            k, v = self.wkv(hidden_states).chunk(2, dim=-1)
            k = k.reshape(token_count, self.key_value_head_count, self.head_dimension)
        abs_temp = (
            self.temp.abs().to(q.dtype)
            if self.cached_abs_temp is None
            else self.cached_abs_temp
        )
        q = (
            F.rms_norm(q, (self.head_dimension,), None, QUERY_KEY_NORM_EPSILON)
            * abs_temp
        )
        k = F.rms_norm(k, (self.head_dimension,), None, QUERY_KEY_NORM_EPSILON)
        q, k = self.rotary(
            positions,
            q.reshape(token_count, -1),
            k.reshape(token_count, -1),
        )
        attention_output = self.attn(q, k, v.contiguous(), forward_batch)
        attention_output = attention_output.view(
            token_count, self.query_head_count, self.head_dimension
        ) * gate.unsqueeze(-1)
        return tensor_model_parallel_all_reduce(
            self.wo(attention_output.reshape(token_count, -1))
        )


class Zonos3GatedDeltaNet(nn.Module):
    """Gated delta rule mixer; the input projection packs q, k, v and the output gate, and the decay and beta logits follow in it or come from their own projection.

    Each query and key head serves value_head_count / key_head_count value heads; a rank holds its share of both, so the heads it serves stay on it.
    """

    def __init__(self, config: Zonos3Config, layer_id: int) -> None:
        super().__init__()
        rank_count = get_parallel().tp_size
        assert config.linear_num_key_heads % rank_count == 0
        self.key_head_count = config.linear_num_key_heads // rank_count
        self.value_head_count = config.linear_num_value_heads // rank_count
        self.head_dimension = config.linear_key_head_dim
        self.value_dimension = self.value_head_count * self.head_dimension
        self.convolution_dimension = (
            2 * self.key_head_count * self.head_dimension + self.value_dimension
        )
        hidden_size = config.hidden_size
        self.in_proj = nn.Linear(
            hidden_size,
            self.convolution_dimension
            + self.value_dimension
            + (0 if config.has_split_linear_gates else 2 * self.value_head_count),
            bias=False,
        )
        self.ab_proj = (
            nn.Linear(hidden_size, 2 * self.value_head_count, bias=False)
            if config.has_split_linear_gates
            else None
        )
        self.conv = nn.Conv1d(
            self.convolution_dimension,
            self.convolution_dimension,
            config.linear_conv_kernel_dim,
            groups=self.convolution_dimension,
            bias=False,
        )
        self.A_log = nn.Parameter(
            torch.empty(self.value_head_count, dtype=torch.float32)
        )
        self.dt_bias = nn.Parameter(torch.empty(self.value_head_count))
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.key_head_count,
            num_k_heads=self.key_head_count,
            num_v_heads=self.value_head_count,
            head_q_dim=self.head_dimension,
            head_k_dim=self.head_dimension,
            head_v_dim=self.head_dimension,
            conv_weights=self.conv.weight.view(
                self.convolution_dimension, config.linear_conv_kernel_dim
            ),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        self.norm = RMSNormGated(
            self.head_dimension, eps=config.rms_norm_eps, norm_before_gate=True
        )
        self.wo = nn.Linear(self.value_dimension, hidden_size, bias=False)

    def prepare_for_inference(self) -> None:
        """SGLang's AMX convolution kernels read the weight in their packed layout; other devices keep the view."""
        self.attn.refresh_conv_weights(
            amx_process_weight_after_loading(self.conv.weight.data, is_conv=True)
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        token_count = hidden_states.shape[0]
        projected = self.in_proj(hidden_states)
        if self.ab_proj is None:
            mixed_qkv, output_gate, decay_logits, beta_logits = projected.split(
                [
                    self.convolution_dimension,
                    self.value_dimension,
                    self.value_head_count,
                    self.value_head_count,
                ],
                dim=-1,
            )
        else:
            mixed_qkv, output_gate = projected.split(
                [self.convolution_dimension, self.value_dimension], dim=-1
            )
            decay_logits, beta_logits = self.ab_proj(hidden_states).chunk(2, dim=-1)
        # note (zhaochenyang20): the decode convolution and recurrence kernels read the projection's columns by row stride, which dropped 27 copy kernels from each decode step; prefill keeps its packed copies.
        # note (wilsonzheng0327): verify runs the same convolution update and its recurrence over views of the projection's rows; the strided columns dropped 70 copy kernels, 125 us, from each 8-token ZONOS3-Small verify on two H200s with the greedy chat outputs unchanged.
        # The CPU kernels take contiguous inputs only.
        if not projected.is_cpu and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        ):
            core_output = self.attn(
                forward_batch, mixed_qkv=mixed_qkv, a=decay_logits, b=beta_logits
            )
        else:
            core_output = self.attn(
                forward_batch,
                mixed_qkv=mixed_qkv.contiguous(),
                a=decay_logits.contiguous(),
                b=beta_logits.contiguous(),
            )
        # The gated norm reads each token's head gates by row stride, so the gate stays a view of the projection; the CPU norm takes the gate in its input's shape.
        gated_output = self.norm(
            core_output.reshape(-1, self.head_dimension),
            (
                output_gate.reshape(-1, self.head_dimension)
                if output_gate.is_cpu
                else output_gate.view(
                    token_count, self.value_head_count, self.head_dimension
                )
            ),
        )
        return tensor_model_parallel_all_reduce(
            self.wo(gated_output.reshape(token_count, self.value_dimension))
        )
