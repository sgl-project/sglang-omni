# SPDX-License-Identifier: Apache-2.0
"""Self-contained Qwen2 talker backbone and CUDA-graphed multi-session KV runner."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_omni.models.amphionlive.dots_native.config import (
    DotsLlmConfig,
    DotsModelConfig,
)

DEFAULT_ROW_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
DEFAULT_LENGTH_BUCKETS = (256, 512, 1024, 2048)


def select_bucket(requested_size: int, buckets: tuple[int, ...]) -> int:
    for bucket_size in buckets:
        if requested_size <= bucket_size:
            return bucket_size
        else:
            pass
    raise ValueError(
        f"Requested size {requested_size} exceeds maximum bucket {buckets[-1]}"
    )


def build_row_buckets(max_rows: int) -> tuple[int, ...]:
    prefix = tuple(bucket for bucket in DEFAULT_ROW_BUCKETS if bucket < max_rows)
    return prefix + (int(max_rows),)


def rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    half_dim = tensor.shape[-1] // 2
    return torch.cat((-tensor[..., half_dim:], tensor[..., :half_dim]), dim=-1)


def apply_qwen2_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_expanded = cos.unsqueeze(1)
    sin_expanded = sin.unsqueeze(1)
    rotated_query = query * cos_expanded + rotate_half(query) * sin_expanded
    rotated_key = key * cos_expanded + rotate_half(key) * sin_expanded
    return rotated_query, rotated_key


class DotsRmsNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_float = hidden_states.to(torch.float32)
        variance = hidden_float.pow(2).mean(-1, keepdim=True)
        normalized = hidden_float * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * normalized.to(input_dtype)


class DotsQwen2RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, head_dim, 2, device=torch.device("cpu"), dtype=torch.float32
                )
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq
        if inv_freq.device != position_ids.device or inv_freq.dtype != torch.float32:
            inv_freq = 1.0 / (
                self.rope_theta
                ** (
                    torch.arange(
                        0,
                        self.head_dim,
                        2,
                        device=position_ids.device,
                        dtype=torch.float32,
                    )
                    / self.head_dim
                )
            )
            self.inv_freq = inv_freq
        else:
            pass
        freqs = torch.einsum("bt,d->btd", position_ids.float(), inv_freq)
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(dtype=hidden_states.dtype), angles.sin().to(
            dtype=hidden_states.dtype
        )


class DotsQwen2Attention(nn.Module):
    def __init__(self, config: DotsLlmConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=True
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=False
        )


class DotsQwen2Mlp(nn.Module):
    def __init__(self, config: DotsLlmConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class DotsQwen2DecoderLayer(nn.Module):
    def __init__(self, config: DotsLlmConfig) -> None:
        super().__init__()
        self.input_layernorm = DotsRmsNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DotsQwen2Attention(config)
        self.post_attention_layernorm = DotsRmsNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = DotsQwen2Mlp(config)


class DotsQwen2Model(nn.Module):
    """Qwen2 transformer stack matching checkpoint keys under llm.model.*."""

    def __init__(self, config: DotsLlmConfig, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DotsQwen2DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = DotsRmsNorm(config.hidden_size, eps=config.rms_norm_eps)
        head_dim = config.hidden_size // config.num_attention_heads
        self.rotary_emb = DotsQwen2RotaryEmbedding(
            head_dim=head_dim, rope_theta=config.rope_theta
        )


class DotsCoreProjections(nn.Module):
    """Projection heads connecting the talker LLM, speaker encoder, and DiT."""

    def __init__(self, config: DotsModelConfig) -> None:
        super().__init__()
        llm_hidden_size = config.llm.hidden_size
        fm_hidden_size = config.dit.hidden_size
        self.hidden_proj = nn.Linear(llm_hidden_size, fm_hidden_size)
        self.latent_proj = nn.Linear(config.latent_dim, fm_hidden_size)
        self.coordinate_proj = nn.Linear(config.latent_dim, fm_hidden_size)
        self.xvec_proj = nn.Sequential(
            nn.Linear(config.campplus_embedding_size, fm_hidden_size),
            nn.LayerNorm(fm_hidden_size),
        )
        self.eos_proj = nn.Sequential(
            nn.Linear(llm_hidden_size, llm_hidden_size),
            nn.SiLU(),
            nn.Linear(llm_hidden_size, 2),
        )

    def eos_probability(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.eos_proj(hidden_states[:, -1:, :]).float()
        return logits.softmax(dim=-1)[:, 0, 1]


class BatchedDotsLlm:
    """Multi-session static KV cache and CUDA-graphed step runner for dots Qwen2."""

    def __init__(
        self,
        model: DotsQwen2Model,
        *,
        max_rows: int = 32,
        max_sequence_length: int = 2048,
        length_buckets: tuple[int, ...] = DEFAULT_LENGTH_BUCKETS,
        enable_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        config = model.config
        embedding_weight = model.embed_tokens.weight
        self.device = embedding_weight.device
        self.dtype = embedding_weight.dtype
        self.max_rows = int(max_rows)
        self.total_rows = self.max_rows + 1
        self.scratch_row = self.total_rows - 1
        self.max_sequence_length = int(max_sequence_length)
        self.length_buckets = tuple(
            bucket for bucket in length_buckets if bucket < self.max_sequence_length
        ) + (self.max_sequence_length,)
        self.row_buckets = build_row_buckets(self.max_rows)
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_layers = config.num_hidden_layers
        self.hidden_size = config.hidden_size

        self.key_cache = torch.zeros(
            self.num_layers,
            self.total_rows,
            self.num_key_value_heads,
            self.max_sequence_length,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.value_cache = torch.zeros_like(self.key_cache)
        self.row_positions = [0] * self.total_rows
        self.free_rows = list(range(self.max_rows))[::-1]
        self.enable_cuda_graph = enable_cuda_graph and self.device.type == "cuda"

        max_bucket_rows = self.row_buckets[-1]
        self.step_input_embeds = torch.zeros(
            max_bucket_rows, 1, self.hidden_size, dtype=self.dtype, device=self.device
        )
        self.step_row_indices = torch.zeros(
            max_bucket_rows, dtype=torch.long, device=self.device
        )
        self.step_positions = torch.zeros(
            max_bucket_rows, dtype=torch.long, device=self.device
        )
        self.graphs: dict[
            tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]
        ] = {}
        self.graph_pool: tuple[int, int] | None = None

    def alloc_row(self) -> int:
        if not self.free_rows:
            raise RuntimeError("BatchedDotsLlm rows exhausted")
        else:
            row_index = self.free_rows.pop()
            self.row_positions[row_index] = 0
            return row_index

    def release_row(self, row_index: int | None) -> None:
        if (
            row_index is not None
            and row_index not in self.free_rows
            and row_index != self.scratch_row
        ):
            self.free_rows.append(row_index)
        else:
            pass

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(token_ids.to(self.device))

    @torch.inference_mode()
    def prefill(self, row_index: int, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Run eager causal prefill for one row and return normed hidden states."""
        with torch.autocast(self.device.type, enabled=False):
            return self.prefill_unchecked(row_index, inputs_embeds)

    def prefill_unchecked(
        self, row_index: int, inputs_embeds: torch.Tensor
    ) -> torch.Tensor:
        token_count = int(inputs_embeds.shape[1])
        start_position = self.row_positions[row_index]
        end_position = start_position + token_count
        if end_position > self.max_sequence_length:
            raise RuntimeError(
                f"Dots LLM row {row_index} exceeded max_sequence_length={self.max_sequence_length}"
            )
        else:
            pass
        positions = torch.arange(start_position, end_position, device=self.device)
        hidden_states = inputs_embeds.to(device=self.device, dtype=self.dtype)
        cos, sin = self.model.rotary_emb(hidden_states, positions.unsqueeze(0))
        causal_mask = torch.arange(end_position, device=self.device).unsqueeze(
            0
        ) <= positions.unsqueeze(1)
        for layer_index, layer in enumerate(self.model.layers):
            normed = layer.input_layernorm(hidden_states)
            attn = layer.self_attn
            query = (
                attn.q_proj(normed)
                .view(1, token_count, self.num_attention_heads, self.head_dim)
                .transpose(1, 2)
            )
            key = (
                attn.k_proj(normed)
                .view(1, token_count, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            value = (
                attn.v_proj(normed)
                .view(1, token_count, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            query, key = apply_qwen2_rope(query, key, cos, sin)
            self.key_cache[layer_index, row_index, :, start_position:end_position] = (
                key[0]
            )
            self.value_cache[layer_index, row_index, :, start_position:end_position] = (
                value[0]
            )
            attn_output = F.scaled_dot_product_attention(
                query,
                self.key_cache[
                    layer_index, row_index : row_index + 1, :, :end_position
                ],
                self.value_cache[
                    layer_index, row_index : row_index + 1, :, :end_position
                ],
                attn_mask=causal_mask,
                scale=attn.scaling,
                enable_gqa=True,
            )
            hidden_states = hidden_states + attn.o_proj(
                attn_output.transpose(1, 2).reshape(1, token_count, self.hidden_size)
            )
            hidden_states = hidden_states + layer.mlp(
                layer.post_attention_layernorm(hidden_states)
            )
        self.row_positions[row_index] = end_position
        return self.model.norm(hidden_states)

    def run_step_body(self, batch_bucket: int, length_bucket: int) -> torch.Tensor:
        with torch.autocast(self.device.type, enabled=False):
            return self.run_step_body_fp32_attn(batch_bucket, length_bucket)

    def run_step_body_fp32_attn(
        self, batch_bucket: int, length_bucket: int
    ) -> torch.Tensor:
        row_indices = self.step_row_indices[:batch_bucket]
        positions = self.step_positions[:batch_bucket]
        hidden_states = self.step_input_embeds[:batch_bucket]
        cos, sin = self.model.rotary_emb(hidden_states, positions.unsqueeze(1))
        mask = torch.where(
            torch.arange(length_bucket, device=self.device).unsqueeze(0)
            <= positions.unsqueeze(1),
            0.0,
            float("-inf"),
        )
        group_size = self.num_attention_heads // self.num_key_value_heads
        for layer_index, layer in enumerate(self.model.layers):
            normed = layer.input_layernorm(hidden_states)
            attn = layer.self_attn
            query = (
                attn.q_proj(normed)
                .view(batch_bucket, 1, self.num_attention_heads, self.head_dim)
                .transpose(1, 2)
            )
            key = (
                attn.k_proj(normed)
                .view(batch_bucket, 1, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            value = (
                attn.v_proj(normed)
                .view(batch_bucket, 1, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            query, key = apply_qwen2_rope(query, key, cos, sin)
            self.key_cache[layer_index][row_indices, :, positions] = key[:, :, 0]
            self.value_cache[layer_index][row_indices, :, positions] = value[:, :, 0]
            keys = self.key_cache[layer_index][row_indices, :, :length_bucket].reshape(
                batch_bucket * self.num_key_value_heads, length_bucket, self.head_dim
            )
            values = self.value_cache[layer_index][
                row_indices, :, :length_bucket
            ].reshape(
                batch_bucket * self.num_key_value_heads, length_bucket, self.head_dim
            )
            # Qwen2 attention logits are large; keep scores and weights in fp32 to avoid bf16 hidden drift.
            query_grouped = query.reshape(
                batch_bucket * self.num_key_value_heads, group_size, self.head_dim
            ).float()
            scores = (
                torch.bmm(query_grouped, keys.float().transpose(1, 2)) * attn.scaling
            )
            scores = scores.view(
                batch_bucket, self.num_attention_heads, length_bucket
            ) + mask.unsqueeze(1)
            weights = scores.softmax(dim=-1).view(
                batch_bucket * self.num_key_value_heads, group_size, length_bucket
            )
            attn_output = (
                torch.bmm(weights, values.float())
                .to(hidden_states.dtype)
                .reshape(batch_bucket, 1, self.hidden_size)
            )
            hidden_states = hidden_states + attn.o_proj(attn_output)
            hidden_states = hidden_states + layer.mlp(
                layer.post_attention_layernorm(hidden_states)
            )
        return self.model.norm(hidden_states)

    def capture_graph(
        self, batch_bucket: int, length_bucket: int
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        saved_rows = self.step_row_indices[:batch_bucket].clone()
        saved_positions = self.step_positions[:batch_bucket].clone()
        self.step_row_indices[:batch_bucket].fill_(self.scratch_row)
        self.step_positions[:batch_bucket].zero_()
        side_stream = torch.cuda.Stream(self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                self.run_step_body(batch_bucket, length_bucket)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
        else:
            pass
        with torch.cuda.graph(
            graph, pool=self.graph_pool, capture_error_mode="thread_local"
        ):
            output_buffer = self.run_step_body(batch_bucket, length_bucket)
        self.step_row_indices[:batch_bucket].copy_(saved_rows)
        self.step_positions[:batch_bucket].copy_(saved_positions)
        entry = (graph, output_buffer)
        self.graphs[(batch_bucket, length_bucket)] = entry
        return entry

    def capture_all(self) -> int:
        captured_count = 0
        if not self.enable_cuda_graph:
            return captured_count
        else:
            pass
        for batch_bucket in self.row_buckets:
            for length_bucket in self.length_buckets:
                if (batch_bucket, length_bucket) not in self.graphs:
                    self.capture_graph(batch_bucket, length_bucket)
                    captured_count += 1
                else:
                    pass
        return captured_count

    @torch.inference_mode()
    def step(self, row_indices: list[int], inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Run one token step for a batch of rows and return normed hidden states [batch, 1, hidden]."""
        batch_size = len(row_indices)
        for row_index in row_indices:
            if self.row_positions[row_index] >= self.max_sequence_length:
                raise RuntimeError(
                    f"Dots LLM row {row_index} reached max_sequence_length={self.max_sequence_length}"
                )
            else:
                pass
        batch_bucket = select_bucket(batch_size, self.row_buckets)
        max_next_length = max(self.row_positions[row] for row in row_indices) + 1
        length_bucket = select_bucket(max_next_length, self.length_buckets)
        pad_count = batch_bucket - batch_size
        padded_rows = row_indices + [self.scratch_row] * pad_count
        padded_positions = [self.row_positions[row] for row in row_indices] + [
            0
        ] * pad_count
        self.step_row_indices[:batch_bucket].copy_(
            torch.tensor(padded_rows, dtype=torch.long), non_blocking=True
        )
        self.step_positions[:batch_bucket].copy_(
            torch.tensor(padded_positions, dtype=torch.long), non_blocking=True
        )
        self.step_input_embeds[:batch_size].copy_(
            inputs_embeds.to(device=self.device, dtype=self.dtype)
        )
        if self.enable_cuda_graph:
            cached = self.graphs.get((batch_bucket, length_bucket))
            if cached is None:
                graph, output_buffer = self.capture_graph(batch_bucket, length_bucket)
            else:
                graph, output_buffer = cached
            graph.replay()
            result = output_buffer[:batch_size].clone()
        else:
            result = self.run_step_body(batch_bucket, length_bucket)[
                :batch_size
            ].clone()
        for row_index in row_indices:
            self.row_positions[row_index] += 1
        return result

    def row_cache_bytes(self) -> int:
        elements_per_row = (
            2
            * self.num_layers
            * self.num_key_value_heads
            * self.max_sequence_length
            * self.head_dim
        )
        return elements_per_row * self.key_cache.element_size()
