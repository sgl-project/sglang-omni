# SPDX-License-Identifier: Apache-2.0
"""CUDA graph replay and packed varlen attention for the two BERT models in the text frontend."""

from __future__ import annotations

from array import array
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.nn.attention.varlen import varlen_attn
from transformers import BertModel

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

if current_platform.is_cuda():
    import triton
    import triton.language as tl
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
else:
    pass

# note (XXXXRT666): 64 tokens covers typical split contexts including punctuation and special tokens.
GRAPH_CONTEXT_TOKENS = 64
FAST_BERT_HEAD_DIM = 64
# note (XXXXRT666): 32 rows covers 1000-character documents in one captured graph replay on H200.
PACKED_GRAPH_ROW_CAPACITIES = (32, 8, 4, 1)
SINGLE_TOKEN_PUNCTUATION = frozenset(",.!?-")


def host_int64_tensor(values: list[int]) -> torch.Tensor:
    """Pack a Python int list into a contiguous CPU int64 tensor via array buffer."""
    if not values:
        return torch.empty(0, dtype=torch.int64, device="cpu")
    else:
        return torch.frombuffer(array("q", values), dtype=torch.int64)


class FastChineseBertTokenizer:
    """Direct vocab lookup for normalized Chinese strings where every character maps to one BERT token."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        self.cls_token_id: int | None = vocab.get("[CLS]")
        self.sep_token_id: int | None = vocab.get("[SEP]")
        self.character_to_id: dict[str, int] = {
            token: token_id
            for token, token_id in vocab.items()
            if len(token) == 1
            and ("\u4e00" <= token <= "\u9fff" or token in SINGLE_TOKEN_PUNCTUATION)
        }

    def encode_ids_batch(self, texts: list[str]) -> tuple[list[list[int]], list[bool]]:
        """Return token id rows and whether each row maps character index i directly to token i + 1."""
        cls_id = self.cls_token_id
        sep_id = self.sep_token_id
        if cls_id is None or sep_id is None:
            encodings = self.tokenizer.encode_batch(texts)
            return [encoding.ids for encoding in encodings], [False] * len(texts)
        else:
            pass
        char_map = self.character_to_id
        token_rows: list[list[int]] = [[] for _ in texts]
        is_direct = [False] * len(texts)
        fallback_indices: list[int] = []
        fallback_texts: list[str] = []
        for index, text in enumerate(texts):
            row = [cls_id]
            matched = True
            for character in text:
                token_id = char_map.get(character)
                if token_id is None:
                    matched = False
                    break
                else:
                    row.append(token_id)
            if matched:
                row.append(sep_id)
                token_rows[index] = row
                is_direct[index] = True
            else:
                fallback_indices.append(index)
                fallback_texts.append(text)
        if fallback_texts:
            for index, encoding in zip(
                fallback_indices,
                self.tokenizer.encode_batch(fallback_texts),
                strict=True,
            ):
                token_rows[index] = encoding.ids
        else:
            pass
        return token_rows, is_direct


if current_platform.is_cuda():

    @triton.jit
    def bert_add_layer_norm_kernel(
        update_pointer: tl.tensor,
        residual_pointer: tl.tensor,
        weight_pointer: tl.tensor,
        bias_pointer: tl.tensor,
        output_pointer: tl.tensor,
        HIDDEN_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        EPSILON: tl.constexpr,
    ) -> None:
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        valid = columns < HIDDEN_SIZE
        offsets = row_index * HIDDEN_SIZE + columns
        update = tl.load(update_pointer + offsets, mask=valid, other=0.0).to(tl.float32)
        residual = tl.load(residual_pointer + offsets, mask=valid, other=0.0).to(
            tl.float32
        )
        summed = update + residual
        mean = tl.sum(summed, axis=0) / HIDDEN_SIZE
        centered = tl.where(valid, summed - mean, 0.0)
        inverse_std = tl.rsqrt(
            tl.sum(centered * centered, axis=0) / HIDDEN_SIZE + EPSILON
        )
        weight = tl.load(weight_pointer + columns, mask=valid, other=0.0).to(tl.float32)
        bias = tl.load(bias_pointer + columns, mask=valid, other=0.0).to(tl.float32)
        normalized = (centered * inverse_std * weight + bias).to(tl.float16)
        tl.store(output_pointer + offsets, normalized, mask=valid)

else:
    pass


@dataclass(kw_only=True)
class BertGraph:
    input_ids: torch.Tensor
    attention_bias: torch.Tensor
    hidden_states: torch.Tensor
    graph: ReplayableGraph


@dataclass(frozen=True, kw_only=True)
class FusedBertLayer:
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor
    attention_output_weight: torch.Tensor
    attention_output_bias: torch.Tensor
    attention_norm_weight: torch.Tensor
    attention_norm_bias: torch.Tensor
    intermediate_weight: torch.Tensor
    intermediate_bias: torch.Tensor
    output_weight: torch.Tensor
    output_bias: torch.Tensor
    output_norm_weight: torch.Tensor
    output_norm_bias: torch.Tensor


@dataclass(kw_only=True)
class PackedBertGraph:
    row_capacity: int
    token_ids: torch.Tensor
    position_ids: torch.Tensor
    offsets: torch.Tensor
    valid_token_lengths: torch.Tensor
    hidden_states: torch.Tensor
    graph: ReplayableGraph


def supports_fast_bert(model: BertModel) -> bool:
    """Require NVIDIA SM80+ FP16 BERT with 64-channel attention heads and exact GELU."""
    weight = model.embeddings.word_embeddings.weight
    config = model.config
    head_dim = config.hidden_size // config.num_attention_heads
    return (
        current_platform.is_cuda()
        and weight.device.type == "cuda"
        and weight.dtype == torch.float16
        and torch.cuda.get_device_capability(weight.device)[0] >= 8
        and config.hidden_act == "gelu"
        and config.hidden_size % config.num_attention_heads == 0
        and head_dim == FAST_BERT_HEAD_DIM
    )


class FastBertEncoder:
    """Fused-QKV and varlen FlashAttention runner for HuggingFace BertModel on CUDA FP16."""

    @torch.no_grad()
    def __init__(self, model: BertModel) -> None:
        config = model.config
        embeddings = model.embeddings
        self.device = embeddings.word_embeddings.weight.device
        self.pad_token_id: int = config.pad_token_id
        self.hidden_size: int = config.hidden_size
        self.norm_block_size: int = triton.next_power_of_2(self.hidden_size)
        self.head_count: int = config.num_attention_heads
        self.head_dim: int = self.hidden_size // self.head_count
        self.layer_norm_epsilon: float = config.layer_norm_eps
        self.word_embedding_weight = embeddings.word_embeddings.weight
        self.position_embedding_weight = embeddings.position_embeddings.weight
        self.token_type_zero_bias = embeddings.token_type_embeddings.weight[0]
        self.embedding_norm_weight = embeddings.LayerNorm.weight
        self.embedding_norm_bias = embeddings.LayerNorm.bias
        self.use_fa3 = current_platform.supports_paged_fa3(self.device)
        self.layers: list[FusedBertLayer] = []
        for layer in model.encoder.layer:
            self_attention = layer.attention.self
            qkv_weight = torch.cat(
                (
                    self_attention.query.weight,
                    self_attention.key.weight,
                    self_attention.value.weight,
                ),
                dim=0,
            ).contiguous()
            qkv_bias = torch.cat(
                (
                    self_attention.query.bias,
                    self_attention.key.bias,
                    self_attention.value.bias,
                ),
                dim=0,
            ).contiguous()
            for projection, weight_slice, bias_slice in zip(
                (self_attention.query, self_attention.key, self_attention.value),
                qkv_weight.chunk(3),
                qkv_bias.chunk(3),
                strict=True,
            ):
                projection.weight.data = weight_slice
                projection.bias.data = bias_slice
            attention_output = layer.attention.output
            intermediate = layer.intermediate.dense
            feed_forward_output = layer.output
            self.layers.append(
                FusedBertLayer(
                    qkv_weight=qkv_weight,
                    qkv_bias=qkv_bias,
                    attention_output_weight=attention_output.dense.weight,
                    attention_output_bias=attention_output.dense.bias,
                    attention_norm_weight=attention_output.LayerNorm.weight,
                    attention_norm_bias=attention_output.LayerNorm.bias,
                    intermediate_weight=intermediate.weight,
                    intermediate_bias=intermediate.bias,
                    output_weight=feed_forward_output.dense.weight,
                    output_bias=feed_forward_output.dense.bias,
                    output_norm_weight=feed_forward_output.LayerNorm.weight,
                    output_norm_bias=feed_forward_output.LayerNorm.bias,
                )
            )
        self.packed_graphs: list[PackedBertGraph] = []

    def forward_varlen(
        self,
        token_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cumulative_sequence_lengths: torch.Tensor,
        max_sequence_length: int,
        valid_sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run all BERT layers over flat [total_tokens] inputs without padding waste."""
        hidden_states = (
            F.embedding(token_ids, self.word_embedding_weight)
            + F.embedding(position_ids, self.position_embedding_weight)
            + self.token_type_zero_bias
        )
        hidden_states = F.layer_norm(
            hidden_states,
            (self.hidden_size,),
            self.embedding_norm_weight,
            self.embedding_norm_bias,
            self.layer_norm_epsilon,
        )
        token_count = hidden_states.shape[0]
        output_buffer = torch.empty_like(hidden_states)
        for layer in self.layers:
            qkv = F.linear(hidden_states, layer.qkv_weight, layer.qkv_bias).view(
                token_count, 3, self.head_count, self.head_dim
            )
            query, key, value = qkv.unbind(1)
            if self.use_fa3:
                attended = flash_attn_varlen_func(
                    query,
                    key,
                    value,
                    cumulative_sequence_lengths,
                    cumulative_sequence_lengths,
                    max_sequence_length,
                    max_sequence_length,
                    seqused_k=valid_sequence_lengths,
                    num_splits=1 if valid_sequence_lengths is not None else 0,
                ).view(token_count, self.hidden_size)
            elif valid_sequence_lengths is None:
                attended = varlen_attn(
                    query,
                    key,
                    value,
                    cumulative_sequence_lengths,
                    cumulative_sequence_lengths,
                    max_sequence_length,
                    max_sequence_length,
                ).view(token_count, self.hidden_size)
            else:
                attended = varlen_attn(
                    query,
                    key,
                    value,
                    cumulative_sequence_lengths,
                    cumulative_sequence_lengths,
                    max_sequence_length,
                    max_sequence_length,
                    seqused_k=valid_sequence_lengths,
                ).view(token_count, self.hidden_size)
            attention_update = F.linear(
                attended, layer.attention_output_weight, layer.attention_output_bias
            )
            bert_add_layer_norm_kernel[(token_count,)](
                attention_update,
                hidden_states,
                layer.attention_norm_weight,
                layer.attention_norm_bias,
                output_buffer,
                self.hidden_size,
                self.norm_block_size,
                self.layer_norm_epsilon,
                num_warps=4,
            )
            hidden_states, output_buffer = output_buffer, hidden_states
            activated = F.gelu(
                F.linear(
                    hidden_states, layer.intermediate_weight, layer.intermediate_bias
                )
            )
            feed_forward_update = F.linear(
                activated, layer.output_weight, layer.output_bias
            )
            bert_add_layer_norm_kernel[(token_count,)](
                feed_forward_update,
                hidden_states,
                layer.output_norm_weight,
                layer.output_norm_bias,
                output_buffer,
                self.hidden_size,
                self.norm_block_size,
                self.layer_norm_epsilon,
                num_warps=4,
            )
            hidden_states, output_buffer = output_buffer, hidden_states
        return hidden_states

    @torch.no_grad()
    def capture_graphs(self, stream: torch.Stream, pool: tuple[int, int]) -> None:
        """Capture fixed-width varlen graphs for small and medium frontend batches."""
        captured: list[PackedBertGraph] = []
        with torch.cuda.stream(stream):
            for row_capacity in PACKED_GRAPH_ROW_CAPACITIES:
                token_ids = torch.zeros(
                    row_capacity * GRAPH_CONTEXT_TOKENS,
                    dtype=torch.int64,
                    device=self.device,
                )
                position_ids = torch.arange(
                    GRAPH_CONTEXT_TOKENS, dtype=torch.int64, device=self.device
                ).repeat(row_capacity)
                offsets = (
                    torch.arange(
                        row_capacity + 1, dtype=torch.int32, device=self.device
                    )
                    * GRAPH_CONTEXT_TOKENS
                )
                valid_token_lengths = torch.full(
                    (row_capacity,),
                    GRAPH_CONTEXT_TOKENS,
                    dtype=torch.int32,
                    device=self.device,
                )
                self.forward_varlen(
                    token_ids,
                    position_ids,
                    offsets,
                    GRAPH_CONTEXT_TOKENS,
                    valid_token_lengths,
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, stream=stream, pool=pool, capture_error_mode="thread_local"
                ):
                    hidden_states = self.forward_varlen(
                        token_ids,
                        position_ids,
                        offsets,
                        GRAPH_CONTEXT_TOKENS,
                        valid_token_lengths,
                    )
                captured.append(
                    PackedBertGraph(
                        row_capacity=row_capacity,
                        token_ids=token_ids,
                        position_ids=position_ids,
                        offsets=offsets,
                        valid_token_lengths=valid_token_lengths,
                        hidden_states=hidden_states,
                        graph=graph,
                    )
                )
        captured.sort(key=lambda item: item.row_capacity)
        self.packed_graphs = captured

    @torch.no_grad()
    def encode_packed(
        self, token_id_rows: list[list[int]]
    ) -> tuple[torch.Tensor, list[int]]:
        """Encode variable-length token rows and return flat [tokens, hidden] states plus each row's start offset."""
        row_count = len(token_id_rows)
        lengths = [len(row) for row in token_id_rows]
        max_length = max(lengths)
        for packed_graph in self.packed_graphs:
            if (
                row_count > packed_graph.row_capacity
                or max_length > GRAPH_CONTEXT_TOKENS
            ):
                continue
            else:
                pass
            padded_rows = [
                row + [self.pad_token_id] * (GRAPH_CONTEXT_TOKENS - len(row))
                for row in token_id_rows
            ]
            host_tokens = torch.tensor(padded_rows, dtype=torch.int64, device="cpu")
            packed_graph.token_ids[: row_count * GRAPH_CONTEXT_TOKENS].copy_(
                host_tokens.view(-1), non_blocking=True
            )
            host_lengths = torch.tensor(
                lengths + [0] * (packed_graph.row_capacity - row_count),
                dtype=torch.int32,
                device="cpu",
            )
            packed_graph.valid_token_lengths.copy_(host_lengths, non_blocking=True)
            packed_graph.graph.replay()
            row_offsets = [row * GRAPH_CONTEXT_TOKENS for row in range(row_count)]
            return packed_graph.hidden_states, row_offsets

        flat_token_ids: list[int] = []
        flat_position_ids: list[int] = []
        row_offsets: list[int] = []
        cumulative_lengths: list[int] = [0]
        running_offset = 0
        for row in token_id_rows:
            row_offsets.append(running_offset)
            flat_token_ids.extend(row)
            flat_position_ids.extend(range(len(row)))
            running_offset += len(row)
            cumulative_lengths.append(running_offset)
        packed_inputs = (
            host_int64_tensor(flat_token_ids + flat_position_ids)
            .view(2, -1)
            .to(self.device, non_blocking=True)
        )
        token_ids, position_ids = packed_inputs.unbind(0)
        cumulative_sequence_lengths = torch.frombuffer(
            array("i", cumulative_lengths), dtype=torch.int32
        ).to(self.device, non_blocking=True)
        hidden_states = self.forward_varlen(
            token_ids, position_ids, cumulative_sequence_lengths, max_length
        )
        return hidden_states, row_offsets


@torch.no_grad()
@CUDNN_ATTENTION_OFF
def capture_bert_graphs(
    model: BertModel, stream: torch.Stream, pool: tuple[int, int]
) -> list[BertGraph]:
    """Capture independent text rows on the frontend's serving stream."""
    graphs = []
    backend = current_platform.get_device_graph_backend(stream.device)
    assert backend is not None
    with torch.get_device_module(stream.device).stream(stream):
        for rows in (1, 4, 8):
            input_ids = torch.zeros(
                (rows, GRAPH_CONTEXT_TOKENS), dtype=torch.long, device=stream.device
            )
            # note (XXXXRT666): a prepared 4D mask avoids the host check for an all-valid batch during capture.
            attention_bias = torch.zeros_like(input_ids, dtype=model.dtype)
            mask = attention_bias[:, None, None, :]
            model(input_ids=input_ids, attention_mask=mask)
            with backend.capture(
                stream=stream, pool=pool, thread_local_errors=True
            ) as graph:
                hidden_states = model(
                    input_ids=input_ids, attention_mask=mask
                ).last_hidden_state
            graphs.append(
                BertGraph(
                    input_ids=input_ids,
                    attention_bias=attention_bias,
                    hidden_states=hidden_states,
                    graph=graph,
                )
            )
    return graphs


def bert_hidden_states(
    model: BertModel,
    graphs: list[BertGraph],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return each context's hidden states, keeping longer or larger batches on the original model."""
    rows, tokens = input_ids.shape
    for batch in graphs:
        if rows > batch.input_ids.shape[0] or tokens > GRAPH_CONTEXT_TOKENS:
            continue
        else:
            pass
        batch.input_ids[:rows, :tokens].copy_(input_ids)
        batch.attention_bias.fill_(torch.finfo(batch.attention_bias.dtype).min)
        bias = batch.attention_bias[:rows, :tokens]
        if attention_mask is None:
            bias.zero_()
        else:
            bias.masked_fill_(attention_mask, 0.0)
        batch.graph.replay()
        return batch.hidden_states[:rows, :tokens].clone()
    return model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
