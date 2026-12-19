# SPDX-License-Identifier: Apache-2.0
"""Condition encoders: the ModernBERT text and caption backbones with their projectors, and the latent encoders of the speaker reference and the preceding audio.

The backbones and latent encoders run their rows packed back to back, so attention reads no padding.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, PretrainedConfig

from sglang_omni.models.irodori_tts.attention import (
    VarlenLayout,
    flash_kernels,
    pack_rows,
    unpack_rows,
    varlen_attention,
)
from sglang_omni.models.irodori_tts.checkpoint import TextEncoderConfig
from sglang_omni.models.irodori_tts.kernels import gelu_and_mul, half_rotary_
from sglang_omni.models.irodori_tts.layers import RMSNorm, SwiGLU, rotary_angles, rotate

# note (XXXXRT666): the latent encoders scale their input projection down by 6, as in training
LATENT_INPUT_SCALE = 6.0
# note (XXXXRT666): one request's encoders launched hundreds of small kernels (the text backbone 760 for 2 ms of GPU work on H200), so admission waited on the host; the packed encoders replay a CUDA graph per bucket of packed tokens and rows instead
GRAPH_TOKEN_BUCKETS = (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
GRAPH_ROW_BUCKETS = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class PackedGraph:
    graph: torch.cuda.CUDAGraph
    inputs: torch.Tensor
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    output: torch.Tensor


@dataclass
class EncoderGraphMemory:
    """The memory pool and side stream that encoder graphs capture with.

    The encoders of one model replay one at a time on the generation stream and use a graph's output before the next replay, so their captures can share a pool.
    """

    pool: tuple[int, int] | None = None
    stream: torch.cuda.Stream | None = None


def bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    return next((size for size in buckets if size >= value), None)


class PackedEncoderGraphs:
    """CUDA graphs of a packed encoder run(packed (N, ...), layout) -> (N, ...), one per bucket of packed tokens and rows, captured on first use.

    A bucket's spare tokens form one more sequence and its spare rows are empty sequences after it, so FlashAttention keeps every real row apart from them. Without FlashAttention the encoder runs eagerly.
    """

    def __init__(
        self, run: Callable[[torch.Tensor, VarlenLayout], torch.Tensor]
    ) -> None:
        self.run = run
        self.graphs: dict[tuple[int, int], PackedGraph] = {}
        self.memory = EncoderGraphMemory()

    def __call__(
        self, packed: torch.Tensor, layout: VarlenLayout, dtype: torch.dtype
    ) -> torch.Tensor:
        """The encoder's (N, ...) output; a graph's output is overwritten by its next replay."""
        rows = layout.cu_seqlens.shape[0] - 1
        tokens = bucket(packed.shape[0], GRAPH_TOKEN_BUCKETS)
        row_slots = bucket(rows, GRAPH_ROW_BUCKETS)
        if (
            tokens is None
            or row_slots is None
            or flash_kernels(packed.device, dtype) is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return self.run(packed, layout)
        else:
            pass
        graph = self.graphs.get((tokens, row_slots))
        if graph is None:
            graph = self.capture(tokens, row_slots, packed)
        else:
            pass
        count = packed.shape[0]
        graph.inputs[:count].copy_(packed)
        graph.positions[:count].copy_(layout.positions)
        graph.cu_seqlens[: rows + 1].copy_(layout.cu_seqlens)
        graph.cu_seqlens[rows + 1 :].fill_(tokens)
        graph.graph.replay()
        return graph.output[:count]

    def capture(
        self, tokens: int, row_slots: int, example: torch.Tensor
    ) -> PackedGraph:
        device = example.device
        inputs = example.new_zeros((tokens, *example.shape[1:]))
        positions = torch.zeros(tokens, dtype=torch.long, device=device)
        cu_seqlens = torch.full(
            (row_slots + 2,), tokens, dtype=torch.int32, device=device
        )
        cu_seqlens[0] = 0
        layout = VarlenLayout(
            token_index=positions,
            positions=positions,
            cu_seqlens=cu_seqlens,
            max_length=tokens,
            width=tokens,
        )
        memory = self.memory
        if memory.stream is None:
            memory.stream = torch.cuda.Stream(device=device)
        else:
            pass
        if memory.pool is None:
            memory.pool = torch.cuda.graph_pool_handle()
        else:
            pass
        current = torch.cuda.current_stream(device)
        memory.stream.wait_stream(current)
        # note (XXXXRT666): one eager run first, so setup done on first use stays out of the capture; the output buffer lives outside the pool, so everything a capture allocates is free for the next one
        output = torch.empty_like(self.warm_up(inputs, layout, memory.stream))
        memory.stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(memory.stream):
            # note (XXXXRT666): the decoder stage runs CUDA work on other threads of the same process, which a global capture would reject; torch.cuda.graph would also synchronize the device and empty the allocator cache on every capture
            graph.capture_begin(pool=memory.pool, capture_error_mode="thread_local")
            try:
                output.copy_(self.run(inputs, layout))
            finally:
                graph.capture_end()
        current.wait_stream(memory.stream)
        captured = PackedGraph(graph, inputs, positions, cu_seqlens, output)
        self.graphs[(tokens, row_slots)] = captured
        return captured

    def warm_up(
        self, inputs: torch.Tensor, layout: VarlenLayout, stream: torch.cuda.Stream
    ) -> torch.Tensor:
        with torch.cuda.stream(stream):
            return self.run(inputs, layout)


class ModernBertEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, dim: int, eps: float) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.norm = nn.LayerNorm(dim, eps=eps, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.tok_embeddings(token_ids))


class ModernBertAttention(nn.Module):
    """Self-attention of packed rows; the rotary pairs each head's first half with its second half."""

    def __init__(self, dim: int, heads: int, window: int | None, theta: float) -> None:
        super().__init__()
        self.Wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.Wo = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads
        self.window = window
        self.theta = theta

    def forward(
        self, normed: torch.Tensor, residual: torch.Tensor, layout: VarlenLayout
    ) -> torch.Tensor:
        """residual + the attention output, for packed (N, dim) normed states."""
        projection = self.Wqkv(normed)
        half_rotary_(
            projection, layout.positions, self.heads, self.head_dim, self.theta
        )
        queries, keys, values = projection.unflatten(
            -1, (3, self.heads, self.head_dim)
        ).unbind(dim=1)
        attended = varlen_attention(
            queries, keys, values, layout, self.window, self.head_dim**-0.5
        )
        # note (XXXXRT666): the residual goes in as the matrix multiplication's addend, so no separate add runs
        return torch.addmm(residual, attended.flatten(1), self.Wo.weight.t())


class ModernBertMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.Wi = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.Wo = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, normed: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """residual + the gated GELU MLP of packed (N, dim) normed states."""
        return torch.addmm(residual, gelu_and_mul(self.Wi(normed)), self.Wo.weight.t())


class ModernBertLayer(nn.Module):
    def __init__(
        self, config: PretrainedConfig, index: int, window: int | None, theta: float
    ) -> None:
        super().__init__()
        dim = int(config.hidden_size)
        eps = float(config.norm_eps)
        # note (XXXXRT666): the first layer reads the normed embeddings without a norm of its own
        self.attn_norm = (
            nn.Identity() if index == 0 else nn.LayerNorm(dim, eps=eps, bias=False)
        )
        self.attn = ModernBertAttention(
            dim, int(config.num_attention_heads), window, theta
        )
        self.mlp_norm = nn.LayerNorm(dim, eps=eps, bias=False)
        self.mlp = ModernBertMLP(dim, int(config.intermediate_size))

    def forward(
        self, hidden_states: torch.Tensor, layout: VarlenLayout
    ) -> torch.Tensor:
        hidden_states = self.attn(self.attn_norm(hidden_states), hidden_states, layout)
        return self.mlp(self.mlp_norm(hidden_states), hidden_states)


class ModernBert(nn.Module):
    """ModernBERT over packed rows, with the module names of the transformers model, so the checkpoint's weights load as they are.

    The transformers model ran about 750 kernels per pass (a third of its time in the matrix multiplications and attention); this one runs nine per layer.
    """

    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        if (
            config.hidden_activation != "gelu"
            or config.norm_bias
            or config.attention_bias
            or config.mlp_bias
        ):
            raise ValueError(
                "Irodori-TTS text backbone expects ModernBERT with GELU and no biases"
            )
        else:
            pass
        dim = int(config.hidden_size)
        self.embeddings = ModernBertEmbeddings(
            int(config.vocab_size), dim, float(config.norm_eps)
        )
        # note (XXXXRT666): transformers keeps the half window, which flash attention windows count the same way
        windows = {
            "full_attention": None,
            "sliding_attention": int(config.sliding_window),
        }
        self.layers = nn.ModuleList(
            ModernBertLayer(
                config,
                index,
                windows[layer_type],
                float(config.rope_parameters[layer_type]["rope_theta"]),
            )
            for index, layer_type in enumerate(config.layer_types)
        )
        self.final_norm = nn.LayerNorm(dim, eps=float(config.norm_eps), bias=False)

    def forward(self, token_ids: torch.Tensor, layout: VarlenLayout) -> torch.Tensor:
        """States (N, dim) of packed (N,) token ids."""
        hidden_states = self.embeddings(token_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, layout)
        return self.final_norm(hidden_states)


class TextBackbone(nn.Module):
    """The ModernBERT encoder described by the config stored in the checkpoint; its weights come from the checkpoint."""

    def __init__(self, text_encoder_config: TextEncoderConfig) -> None:
        super().__init__()
        config_fields = dict(text_encoder_config)
        model_type = config_fields.pop("model_type")
        assert model_type == "modernbert", model_type
        self.backbone = ModernBert(AutoConfig.for_model(model_type, **config_fields))
        self.hidden_size = self.backbone.embeddings.norm.normalized_shape[0]
        self.graphs = PackedEncoderGraphs(self.packed_forward)

    def packed_forward(
        self, token_ids: torch.Tensor, layout: VarlenLayout
    ) -> torch.Tensor:
        """States (N, hidden) of packed (N,) token ids."""
        return self.backbone(token_ids, layout)

    def forward(self, token_ids: torch.Tensor, layout: VarlenLayout) -> torch.Tensor:
        """States (B, L, hidden) of right-padded token rows (B, L), zero at padding."""
        hidden_states = self.graphs(
            pack_rows(token_ids, layout),
            layout,
            self.backbone.embeddings.tok_embeddings.weight.dtype,
        )
        return unpack_rows(hidden_states, layout, token_ids.shape[0])


class ConditionProjector(nn.Module):
    """Linear map of backbone states plus a residual MLP into a condition space."""

    def __init__(
        self, backbone_dim: int, output_dim: int, hidden_ratio: float, eps: float
    ) -> None:
        super().__init__()
        hidden_dim = max(1, round(output_dim * hidden_ratio))
        self.projector = nn.Linear(backbone_dim, output_dim, bias=True)
        self.residual_norm = RMSNorm(backbone_dim, eps=eps)
        self.residual_up = nn.Linear(backbone_dim, hidden_dim, bias=True)
        self.residual_down = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(
        self, hidden_states: torch.Tensor, token_mask: torch.Tensor
    ) -> torch.Tensor:
        projected = self.projector(hidden_states) + self.residual_down(
            F.silu(self.residual_up(self.residual_norm(hidden_states)))
        )
        return projected * token_mask[:, :, None].to(projected.dtype)


class LatentSelfAttention(nn.Module):
    """Gated self-attention with QK norm and rotary patch positions over packed rows."""

    def __init__(self, dim: int, heads: int, eps: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm((heads, self.head_dim), eps=eps)
        self.k_norm = RMSNorm((heads, self.head_dim), eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layout: VarlenLayout,
        angles: torch.Tensor,
    ) -> torch.Tensor:
        """hidden_states (1, N, dim) and angles (1, N, head_dim / 2) of packed tokens."""
        _, token_count, dim = hidden_states.shape
        head_shape = (1, token_count, self.heads, self.head_dim)
        queries = rotate(self.q_norm(self.wq(hidden_states).view(head_shape)), angles)
        keys = rotate(self.k_norm(self.wk(hidden_states).view(head_shape)), angles)
        values = self.wv(hidden_states).view(head_shape)
        attended = varlen_attention(
            queries[0], keys[0], values[0], layout, window=None, scale=None
        )
        return self.wo(
            attended.reshape(1, token_count, dim)
            * torch.sigmoid(self.gate(hidden_states))
        )


class LatentEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, eps: float) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(dim, eps=eps)
        self.attention = LatentSelfAttention(dim, heads, eps)
        self.mlp_norm = RMSNorm(dim, eps=eps)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))

    def forward(
        self, hidden_states: torch.Tensor, layout: VarlenLayout, angles: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states), layout, angles
        )
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class LatentEncoder(nn.Module):
    """Transformer over patched codec latents (B, P, latent_dim * patch); output (B, P, dim), zero at masked patches."""

    def __init__(
        self,
        *,
        input_dim: int,
        dim: int,
        layers: int,
        heads: int,
        mlp_ratio: float,
        eps: float,
    ) -> None:
        super().__init__()
        self.head_dim = dim // heads
        self.in_proj = nn.Linear(input_dim, dim, bias=True)
        self.blocks = nn.ModuleList(
            LatentEncoderBlock(dim, heads, mlp_ratio, eps) for _ in range(layers)
        )
        self.graphs = PackedEncoderGraphs(self.packed_forward)

    def packed_forward(
        self, patches: torch.Tensor, layout: VarlenLayout
    ) -> torch.Tensor:
        """States (N, dim) of packed (N, input_dim) patches."""
        hidden_states = self.in_proj(patches[None]) / LATENT_INPUT_SCALE
        angles = rotary_angles(layout.positions[None], self.head_dim)
        for block in self.blocks:
            hidden_states = block(hidden_states, layout, angles)
        return hidden_states[0]

    def forward(self, patches: torch.Tensor, layout: VarlenLayout) -> torch.Tensor:
        hidden_states = self.graphs(
            pack_rows(patches, layout), layout, self.in_proj.weight.dtype
        )
        return unpack_rows(hidden_states, layout, patches.shape[0])
