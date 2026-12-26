# SPDX-License-Identifier: Apache-2.0
"""Batch-1 text decoding for the SenseNova-U1 understanding decoder, and the append of a generated image to its KV cache.

The vendored forward launches thousands of small kernels per decoded token and is bound by the host. GraphDecoder replays a whole decode step, every layer with its KV write and attention, as one CUDA graph over fused weights. The original modules keep their weights as views into the fused tensors, so no weight memory is added and the vendored prefill and denoising paths still run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from sglang_omni.models.sensenova_u1.interleave.kernels import (
    AttentionConfig,
    AttentionScratch,
    add_rms_norm,
    decode_attention,
    gemv,
    qk_norm_rope_store,
    silu_mul,
)
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import (
    Qwen3ForCausalLM,
    apply_rotary_pos_emb,
    position_ids_from_indexes,
)

# Tokens of KV capacity a session adds whenever it fills its buffers.
KV_GROWTH_TOKENS = 2048
# Text tokens prefilled per piece, which bounds the mask and attention memory of a long prompt.
PREFILL_TEXT_CHUNK_TOKENS = 2048
# The KV capacity one CUDA graph supports, and the attention tiling measured best for contexts up to it on an A100-SXM4-80GB.
GRAPH_BUCKETS: tuple[tuple[int, AttentionConfig], ...] = (
    (
        16384,
        AttentionConfig(
            keys_per_split=64,
            keys_per_block=64,
            split_warps=4,
            splits_per_reduce_step=64,
            reduce_warps=4,
        ),
    ),
    (
        131072,
        AttentionConfig(
            keys_per_split=128,
            keys_per_block=128,
            split_warps=4,
            splits_per_reduce_step=64,
            reduce_warps=4,
        ),
    ),
)


class TokenStepper(Protocol):
    """Decodes one text token at a time on one KV cache."""

    def step(self, token: torch.Tensor, position: int) -> torch.Tensor:
        """Appends token at time index position and returns the logits of the next token, shape (vocabulary,)."""
        ...

    def close(self) -> None:
        """Leaves the decoded tokens in the KV cache the stepper was opened on."""
        ...


class TokenDecoder(Protocol):
    def open(self, cache: DynamicCache, token_budget: int) -> TokenStepper: ...


@dataclass(frozen=True, kw_only=True)
class DecoderShape:
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    intermediate: int
    vocabulary: int
    epsilon: float
    scale: float


@dataclass(frozen=True, kw_only=True)
class LayerWeights:
    qkv: torch.Tensor
    # (query_heads + kv_heads, 2, head_dim / 2): the norm of the time half and of the spatial half of each q and k head.
    qk_norm: torch.Tensor
    output_projection: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class FusedWeights:
    shape: DecoderShape
    layers: tuple[LayerWeights, ...]
    embedding: torch.Tensor
    final_norm: torch.Tensor
    lm_head: torch.Tensor
    cos_table: torch.Tensor
    # The sin table with the sign of rotate_half folded in, so the kernel rotates with a plain roll.
    signed_sin_table: torch.Tensor


@torch.no_grad()
def fuse_weights(language_model: Qwen3ForCausalLM, max_positions: int) -> FusedWeights:
    """Concatenates q/k/v and gate/up of every layer and rebinds the original weights as views into the fused tensors."""
    config = language_model.config
    decoder_layers = list(language_model.model.layers[: config.num_hidden_layers])
    first_attention = decoder_layers[0].self_attn
    assert not config.attention_bias and config.hidden_act == "silu", config
    shape = DecoderShape(
        layers=len(decoder_layers),
        query_heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        head_dim=first_attention.head_dim,
        hidden=config.hidden_size,
        intermediate=config.intermediate_size,
        vocabulary=language_model.lm_head.weight.shape[0],
        epsilon=config.rms_norm_eps,
        scale=first_attention.scaling,
    )
    half_dim = shape.head_dim // 2
    weight = first_attention.q_proj.weight
    positions = torch.arange(max_positions, device=weight.device)[None]
    probe = torch.zeros(1, 1, shape.hidden, device=weight.device, dtype=weight.dtype)
    cos, sin = first_attention.rotary_emb(probe, positions)
    assert cos.shape[-1] == half_dim, cos.shape
    layers = []
    for layer in decoder_layers:
        attention = layer.self_attn
        mlp = layer.mlp
        qkv = torch.cat(
            [attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight]
        )
        query_rows = attention.q_proj.weight.shape[0]
        key_rows = attention.k_proj.weight.shape[0]
        attention.q_proj.weight.data = qkv[:query_rows]
        attention.k_proj.weight.data = qkv[query_rows : query_rows + key_rows]
        attention.v_proj.weight.data = qkv[query_rows + key_rows :]
        gate_up = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])
        mlp.gate_proj.weight.data = gate_up[: shape.intermediate]
        mlp.up_proj.weight.data = gate_up[shape.intermediate :]
        query_norm = torch.stack([attention.q_norm.weight, attention.q_norm_hw.weight])
        key_norm = torch.stack([attention.k_norm.weight, attention.k_norm_hw.weight])
        qk_norm = torch.cat(
            [
                query_norm[None].expand(shape.query_heads, -1, -1),
                key_norm[None].expand(shape.kv_heads, -1, -1),
            ]
        ).contiguous()
        layers.append(
            LayerWeights(
                qkv=qkv,
                qk_norm=qk_norm,
                output_projection=attention.o_proj.weight,
                gate_up=gate_up,
                down=mlp.down_proj.weight,
                input_norm=layer.input_layernorm.weight,
                post_attention_norm=layer.post_attention_layernorm.weight,
            )
        )
    return FusedWeights(
        shape=shape,
        layers=tuple(layers),
        embedding=language_model.model.embed_tokens.weight,
        final_norm=language_model.model.norm.weight,
        lm_head=language_model.lm_head.weight,
        cos_table=cos[0].contiguous(),
        signed_sin_table=torch.cat(
            [-sin[0, :, : half_dim // 2], sin[0, :, half_dim // 2 :]], dim=-1
        ).contiguous(),
    )


@dataclass(frozen=True, kw_only=True)
class GraphBucket:
    max_keys: int
    attention_config: AttentionConfig
    scratch: AttentionScratch
    graph: torch.cuda.CUDAGraph


class GraphDecoder:
    """Decodes one token per CUDA graph replay; every buffer the graph reads, KV addresses included, lives at a fixed device address."""

    def __init__(self, weights: FusedWeights) -> None:
        self.weights = weights
        shape = weights.shape
        device = weights.embedding.device
        dtype = weights.embedding.dtype
        self.group = shape.query_heads // shape.kv_heads

        def zeros(size: int) -> torch.Tensor:
            return torch.zeros(size, dtype=dtype, device=device)

        self.token = torch.zeros(1, dtype=torch.long, device=device)
        self.residual = zeros(shape.hidden)
        self.normed = zeros(shape.hidden)
        self.qkv = zeros((shape.query_heads + 2 * shape.kv_heads) * shape.head_dim)
        self.query = zeros(shape.query_heads * shape.head_dim)
        self.attention_output = zeros(shape.query_heads * shape.head_dim)
        self.projected = zeros(shape.hidden)
        self.gate_up = zeros(2 * shape.intermediate)
        self.activated = zeros(shape.intermediate)
        self.mlp_output = zeros(shape.hidden)
        self.logits = zeros(shape.vocabulary)
        # (layers, 2) device addresses of the K and V buffers, each (kv_heads, capacity, head_dim).
        self.kv_addresses = torch.zeros(
            shape.layers, 2, dtype=torch.int64, device=device
        )
        # KV length before the step's write, time index of the step's token, KV capacity.
        self.state = torch.zeros(3, dtype=torch.int64, device=device)
        self.buckets = tuple(
            self.capture(max_keys, config) for max_keys, config in GRAPH_BUCKETS
        )
        self.max_keys = self.buckets[-1].max_keys
        self.active: GraphSession | None = None

    def run_layers(self, scratch: AttentionScratch, config: AttentionConfig) -> None:
        weights = self.weights
        shape = weights.shape
        self.residual.copy_(F.embedding(self.token, weights.embedding).view(-1))
        add_rms_norm(
            self.residual,
            None,
            weights.layers[0].input_norm,
            self.residual,
            self.normed,
            shape.epsilon,
        )
        for index, layer in enumerate(weights.layers):
            gemv(layer.qkv, self.normed, self.qkv)
            qk_norm_rope_store(
                self.qkv,
                layer.qk_norm,
                weights.cos_table,
                weights.signed_sin_table,
                self.query,
                self.kv_addresses,
                self.state,
                shape.epsilon,
                index,
                shape.query_heads,
                shape.kv_heads,
                shape.head_dim // 2,
            )
            decode_attention(
                self.query,
                self.kv_addresses,
                self.state,
                scratch,
                self.attention_output,
                shape.scale,
                index,
                shape.kv_heads,
                self.group,
                shape.head_dim,
                config,
            )
            gemv(layer.output_projection, self.attention_output, self.projected)
            add_rms_norm(
                self.residual,
                self.projected,
                layer.post_attention_norm,
                self.residual,
                self.normed,
                shape.epsilon,
            )
            gemv(layer.gate_up, self.normed, self.gate_up)
            silu_mul(self.gate_up, self.activated, shape.intermediate)
            gemv(layer.down, self.activated, self.mlp_output)
            next_norm = (
                weights.layers[index + 1].input_norm
                if index + 1 < shape.layers
                else weights.final_norm
            )
            add_rms_norm(
                self.residual,
                self.mlp_output,
                next_norm,
                self.residual,
                self.normed,
                shape.epsilon,
            )
        gemv(weights.lm_head, self.normed, self.logits)
        self.state[:2].add_(1)

    @torch.no_grad()
    def capture(self, max_keys: int, config: AttentionConfig) -> GraphBucket:
        shape = self.weights.shape
        device = self.residual.device
        scratch = AttentionScratch.allocate(
            kv_heads=shape.kv_heads,
            group=self.group,
            head_dim=shape.head_dim,
            max_keys=max_keys,
            config=config,
            device=device,
        )
        warmup_capacity = 64
        placeholder = torch.zeros(
            2 * shape.layers,
            shape.kv_heads,
            warmup_capacity,
            shape.head_dim,
            dtype=self.residual.dtype,
            device=device,
        )
        self.kv_addresses.copy_(
            torch.tensor(
                [
                    [placeholder[2 * i].data_ptr(), placeholder[2 * i + 1].data_ptr()]
                    for i in range(shape.layers)
                ],
                dtype=torch.int64,
            )
        )
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                self.state.copy_(torch.tensor([0, 0, warmup_capacity]))
                self.run_layers(scratch, config)
        torch.cuda.current_stream().wait_stream(side_stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.run_layers(scratch, config)
        torch.cuda.synchronize()
        return GraphBucket(
            max_keys=max_keys, attention_config=config, scratch=scratch, graph=graph
        )

    def open(self, cache: DynamicCache, token_budget: int) -> GraphSession:
        return GraphSession(self, cache, token_budget)


class GraphSession:
    """One cache decoded by the graph: its KV lives in buffers with free capacity until close writes it back."""

    def __init__(
        self, decoder: GraphDecoder, cache: DynamicCache, token_budget: int
    ) -> None:
        shape = decoder.weights.shape
        self.decoder = decoder
        self.cache = cache
        self.length = cache.get_seq_length()
        self.capacity = min(
            self.length + min(max(token_budget, 1), KV_GROWTH_TOKENS) + 1,
            decoder.max_keys,
        )
        if self.length + 1 > self.capacity:
            raise ValueError(
                f"Context of {self.length} tokens exceeds the decoder limit of {decoder.max_keys}"
            )
        else:
            pass
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        for layer in cache.layers[: shape.layers]:
            for source, buffers in (
                (layer.keys, self.keys),
                (layer.values, self.values),
            ):
                buffer = source.new_empty(
                    1, shape.kv_heads, self.capacity, shape.head_dim
                )
                buffer[:, :, : self.length].copy_(source)
                buffers.append(buffer)
        self.next_position: int | None = None
        self.bucket = self.select_bucket()

    def select_bucket(self) -> GraphBucket:
        return next(
            bucket
            for bucket in self.decoder.buckets
            if bucket.max_keys >= self.capacity
        )

    def grow(self) -> None:
        capacity = min(self.capacity + KV_GROWTH_TOKENS, self.decoder.max_keys)
        if capacity <= self.capacity:
            raise ValueError(
                f"Context exceeds the decoder limit of {self.decoder.max_keys} tokens"
            )
        else:
            pass
        for buffers in (self.keys, self.values):
            for index, old in enumerate(buffers):
                buffer = old.new_empty(1, old.shape[1], capacity, old.shape[3])
                buffer[:, :, : self.length].copy_(old[:, :, : self.length])
                buffers[index] = buffer
        self.capacity = capacity
        self.bucket = self.select_bucket()
        self.next_position = None

    def publish(self, position: int) -> None:
        decoder = self.decoder
        decoder.kv_addresses.copy_(
            torch.tensor(
                [
                    [key.data_ptr(), value.data_ptr()]
                    for key, value in zip(self.keys, self.values, strict=True)
                ],
                dtype=torch.int64,
            )
        )
        decoder.state.copy_(torch.tensor([self.length, position, self.capacity]))
        decoder.active = self

    def step(self, token: torch.Tensor, position: int) -> torch.Tensor:
        decoder = self.decoder
        if self.length + 1 > self.capacity:
            self.grow()
        else:
            pass
        if decoder.active is not self or position != self.next_position:
            self.publish(position)
        else:
            pass
        decoder.token.copy_(token)
        self.bucket.graph.replay()
        self.length += 1
        self.next_position = position + 1
        return decoder.logits

    def close(self) -> None:
        for layer, key, value in zip(self.cache.layers, self.keys, self.values):
            layer.keys = key[:, :, : self.length].contiguous()
            layer.values = value[:, :, : self.length].contiguous()
        self.keys = []
        self.values = []
        if self.decoder.active is self:
            self.decoder.active = None
        else:
            pass


class EagerSession:
    """The vendored forward, one token at a time, for models and devices the graph decoder does not cover."""

    def __init__(self, language_model: Qwen3ForCausalLM, cache: DynamicCache) -> None:
        self.language_model = language_model
        self.cache = cache

    @torch.no_grad()
    def step(self, token: torch.Tensor, position: int) -> torch.Tensor:
        # Without explicit indexes the vendored forward places a text token at current_index + 1.
        self.language_model.model.current_index = position - 1
        output = self.language_model(
            input_ids=token.view(1, 1),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        return output.logits[0, -1]

    def close(self) -> None:
        pass


class EagerDecoder:
    def __init__(self, language_model: Qwen3ForCausalLM) -> None:
        self.language_model = language_model

    def open(self, cache: DynamicCache, token_budget: int) -> EagerSession:
        return EagerSession(self.language_model, cache)


@torch.no_grad()
def append_tokens(
    language_model: Qwen3ForCausalLM,
    cache: DynamicCache,
    embeddings: torch.Tensor,
    indexes: torch.Tensor,
    *,
    bidirectional: bool,
) -> torch.Tensor:
    """Appends tokens that attend to the whole cache and, causally or as one bidirectional block, to each other; returns the final hidden state of the last token.

    The vendored forward expresses the image blocks of a sequence with a dense mask and eager attention, whose memory grows with the square of the sequence; split at the blocks, every piece runs in a fused attention kernel instead.
    """
    query_length = embeddings.shape[1]
    past_length = cache.get_seq_length()
    if bidirectional:
        attention_mask = None
    else:
        query_positions = torch.arange(query_length, device=embeddings.device)
        key_positions = torch.arange(
            past_length + query_length, device=embeddings.device
        )
        attention_mask = (
            key_positions[None, :] <= past_length + query_positions[:, None]
        )
    hidden_states = embeddings
    time_positions = position_ids_from_indexes(indexes, 0)
    height_positions = position_ids_from_indexes(indexes, 1)
    width_positions = position_ids_from_indexes(indexes, 2)
    for layer in language_model.model.layers[: language_model.config.num_hidden_layers]:
        attention = layer.self_attn
        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)
        projected_shape = (*normed.shape[:-1], -1, attention.head_dim)
        query_time, query_space = (
            attention.q_proj(normed).view(projected_shape).chunk(2, dim=-1)
        )
        key_time, key_space = (
            attention.k_proj(normed).view(projected_shape).chunk(2, dim=-1)
        )
        value = attention.v_proj(normed).view(projected_shape).transpose(1, 2)
        query_time = attention.q_norm(query_time).transpose(1, 2)
        key_time = attention.k_norm(key_time).transpose(1, 2)
        query_height, query_width = (
            attention.q_norm_hw(query_space).transpose(1, 2).chunk(2, dim=-1)
        )
        key_height, key_width = (
            attention.k_norm_hw(key_space).transpose(1, 2).chunk(2, dim=-1)
        )
        cos, sin = attention.rotary_emb(normed, time_positions)
        query_time, key_time = apply_rotary_pos_emb(query_time, key_time, cos, sin)
        cos, sin = attention.rotary_emb_hw(normed, height_positions)
        query_height, key_height = apply_rotary_pos_emb(
            query_height, key_height, cos, sin
        )
        cos, sin = attention.rotary_emb_hw(normed, width_positions)
        query_width, key_width = apply_rotary_pos_emb(query_width, key_width, cos, sin)
        query = torch.cat([query_time, query_height, query_width], dim=-1)
        key = torch.cat([key_time, key_height, key_width], dim=-1)
        key, value = cache.update(key, value, attention.layer_idx)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            scale=attention.scaling,
            enable_gqa=True,
        )
        hidden_states = residual + attention.o_proj(
            attended.transpose(1, 2).reshape(*normed.shape[:-1], -1)
        )
        hidden_states = hidden_states + layer.mlp(
            layer.post_attention_layernorm(hidden_states)
        )
    return language_model.model.norm(hidden_states[:, -1:])


def prefill_cache(
    language_model: Qwen3ForCausalLM, embeddings: torch.Tensor, indexes: torch.Tensor
) -> tuple[DynamicCache, torch.Tensor]:
    """The vendored block-causal prefill of a prompt, one piece per image block and per run of text; returns the cache and the logits of the next token."""
    cache = DynamicCache()
    time_positions = indexes[0].tolist()
    # Tokens sharing a time index form an image block; every text token has its own.
    boundaries = [
        index
        for index in range(1, len(time_positions))
        if time_positions[index] != time_positions[index - 1]
    ]
    runs = list(zip([0, *boundaries], [*boundaries, len(time_positions)], strict=True))
    pieces: list[tuple[int, int, bool]] = []
    for start, end in runs:
        if end - start > 1:
            pieces.append((start, end, True))
        elif (
            pieces
            and not pieces[-1][2]
            and end - pieces[-1][0] <= PREFILL_TEXT_CHUNK_TOKENS
        ):
            pieces[-1] = (pieces[-1][0], end, False)
        else:
            pieces.append((start, end, False))
    for start, end, bidirectional in pieces:
        hidden_state = append_tokens(
            language_model,
            cache,
            embeddings[:, start:end],
            indexes[:, start:end],
            bidirectional=bidirectional,
        )
    return cache, language_model.lm_head(hidden_state)[0, -1]
