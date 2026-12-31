# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS text-to-semantic decoder on SGLang.

Prefill attends over each request's phones bidirectionally and its semantic ids causally. Decode appends a KV pair per layer and row to the same pool.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVCache, KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from torch import nn

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.models.gpt_sovits.hf_config import ARCHITECTURE, GPTSoVITSConfig

SINUSOID_BASE = 10000.0
ResidualNorm = Callable[[torch.Tensor, torch.Tensor, nn.LayerNorm], torch.Tensor]
# note (XXXXRT666): a 9 MiB boolean mask keeps the 54-row document prefill batched on H200, with room for 64 rows of 384 tokens.
MAX_BATCHED_PREFILL_MASK_ELEMENTS = 64 * 384**2
# note (XXXXRT666): the mixed prefill lengths (197, 255, 309, 767) use just under three times the unpadded attention area.
MAX_PREFILL_AREA_RATIO = 3
CHECKPOINT_PREFIX = "model."
CHECKPOINT_LAYER_PREFIX = "h.layers."
CHECKPOINT_RENAMES = {
    "bert_proj.weight": "bert_projection.weight",
    "bert_proj.bias": "bert_projection.bias",
    "ar_text_embedding.word_embeddings.weight": "text_embedding.weight",
    "ar_text_position.alpha": "text_position_alpha",
    "ar_audio_embedding.word_embeddings.weight": "audio_embedding.weight",
    "ar_audio_position.alpha": "audio_position_alpha",
    "ar_predict_layer.weight": "semantic_head.weight",
}
CHECKPOINT_LAYER_RENAMES = {
    "self_attn.in_proj_weight": "qkv_projection.weight",
    "self_attn.in_proj_bias": "qkv_projection.bias",
    "self_attn.out_proj.weight": "output_projection.weight",
    "self_attn.out_proj.bias": "output_projection.bias",
    "linear1.weight": "up_projection.weight",
    "linear1.bias": "up_projection.bias",
    "linear2.weight": "down_projection.weight",
    "linear2.bias": "down_projection.bias",
    "norm1.weight": "attention_norm.weight",
    "norm1.bias": "attention_norm.bias",
    "norm2.weight": "feed_forward_norm.weight",
    "norm2.bias": "feed_forward_norm.bias",
}


def sine_position_table(position_count: int, hidden_size: int) -> torch.Tensor:
    """Float32 sinusoid table [positions, hidden], computed on the CPU so every device reads the same values."""
    positions = torch.arange(position_count, dtype=torch.float32, device="cpu")
    frequencies = torch.exp(
        torch.arange(0, hidden_size, 2, dtype=torch.float32, device="cpu")
        * -(math.log(SINUSOID_BASE) / hidden_size)
    )
    angles = positions.unsqueeze(1) * frequencies
    table = torch.zeros(position_count, hidden_size, dtype=torch.float32, device="cpu")
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles)
    return table


def prefix_language_model_mask(
    phone_count: int, sequence_length: int, device: torch.device
) -> torch.Tensor:
    """Bool [sequence, sequence], True where a query may attend: phones see all phones, semantic ids see phones and earlier semantic ids."""
    allowed = torch.ones(
        sequence_length, sequence_length, dtype=torch.bool, device=device
    ).tril_()
    allowed[:phone_count, :phone_count] = True
    return allowed


def padded_prefix_mask(
    positions: torch.Tensor, valid: torch.Tensor, phone_counts: torch.Tensor
) -> torch.Tensor:
    """Each row sees its complete phone prefix and only the causal part of its semantic history."""
    allowed = valid[:, None, :] & (
        (positions < phone_counts[:, None, None]) | (positions <= positions[:, None])
    )
    return allowed[:, None]


def residual_layer_norm(
    residual: torch.Tensor, update: torch.Tensor, norm: nn.LayerNorm
) -> torch.Tensor:
    return norm(residual + update)


def residual_projection(layer: nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
    # Ascend FP16 linear can round identical rows differently across batch slots.
    # Round once after the bias so seeded draws use the same residual update.
    if hidden_states.device.type == "npu" and hidden_states.dtype == torch.float16:
        projected = torch.mm(hidden_states, layer.weight.T, out_dtype=torch.float32)
        return (projected + layer.bias.float()).to(hidden_states.dtype)
    else:
        return layer(hidden_states)


class GPTSoVITSDecoderLayer(nn.Module):
    """Post-norm layer: fused-QKV attention, then a ReLU feed-forward, each closed by LayerNorm of the residual sum."""

    def __init__(self, config: GPTSoVITSConfig, layer_id: int) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.head_count = config.num_attention_heads
        self.head_dim = config.head_dim
        self.qkv_projection = nn.Linear(hidden_size, 3 * hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)
        self.up_projection = nn.Linear(hidden_size, config.intermediate_size)
        self.down_projection = nn.Linear(config.intermediate_size, hidden_size)
        self.attention_norm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)
        self.feed_forward_norm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)
        self.attention = RadixAttention(
            self.head_count,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.head_count,
            layer_id=layer_id,
        )

    def prefill_attention(
        self, projected: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Attend over equal-width rows and return their flattened token outputs."""
        heads = (
            projected.view(mask.shape[0], -1, 3, self.head_count, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attended = F.scaled_dot_product_attention(*heads, mask)
        return attended.transpose(1, 2).reshape(-1, self.head_count * self.head_dim)

    def close_block(
        self,
        hidden_states: torch.Tensor,
        attention_output: torch.Tensor,
        fused_norm: ResidualNorm | None = None,
    ) -> torch.Tensor:
        """Attention residual and norm, then the feed-forward residual and norm."""
        normalize = fused_norm if fused_norm is not None else residual_layer_norm
        projected = residual_projection(self.output_projection, attention_output)
        hidden_states = normalize(hidden_states, projected, self.attention_norm)
        if fused_norm is None:
            activated = F.relu(self.up_projection(hidden_states))
        else:
            # note (XXXXRT666): keep the bias one-dimensional so cuBLASLt can apply bias and ReLU in the projection epilogue.
            activated = torch._addmm_activation(  # noqa: SLF001  # leading-underscore: PyTorch API
                self.up_projection.bias,
                hidden_states,
                self.up_projection.weight.t(),
                use_gelu=False,
            )
        update = residual_projection(self.down_projection, activated)
        return normalize(hidden_states, update, self.feed_forward_norm)


class GPTSoVITSTextToSemanticModel(nn.Module):
    """Phones with BERT features and semantic ids in, semantic-id logits out."""

    def __init__(
        self,
        config: GPTSoVITSConfig,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        """The signature is the SGLang model loader contract; the decoder is never quantized."""
        super().__init__()
        assert quant_config is None, "GPT-SoVITS runs unquantized"
        self.config = config
        self.decode_norm: ResidualNorm | None = None
        hidden_size = config.hidden_size
        self.text_embedding = nn.Embedding(config.phone_vocab_size, hidden_size)
        self.bert_projection = nn.Linear(config.bert_feature_size, hidden_size)
        self.text_position_alpha = nn.Parameter(torch.ones(1))
        self.audio_embedding = nn.Embedding(config.vocab_size, hidden_size)
        self.audio_position_alpha = nn.Parameter(torch.ones(1))
        self.layers = nn.ModuleList(
            GPTSoVITSDecoderLayer(config, layer_id)
            for layer_id in range(config.num_hidden_layers)
        )
        self.semantic_head = nn.Linear(hidden_size, config.vocab_size, bias=False)
        # note (XXXXRT666): allocated under the loader's device and dtype; the values are the float32 CPU table rounded once
        position_table = torch.empty(config.max_position_embeddings, hidden_size)
        position_table.copy_(
            sine_position_table(config.max_position_embeddings, hidden_size)
        )
        self.register_buffer("position_table", position_table, persistent=False)
        # note (XXXXRT666): one row per request-pool row; allocate_request_state sizes it to the pool
        self.register_buffer(
            "request_phone_counts", torch.zeros(0, dtype=torch.int64), persistent=False
        )
        self.requires_grad_(False)

    def allocate_request_state(self, request_slot_count: int) -> None:
        """Size the per-request-slot phone counts; must run before decode graphs are captured."""
        self.request_phone_counts = torch.zeros(
            request_slot_count,
            dtype=torch.int64,
            device=self.position_table.device,
        )

    def embed_prompt(
        self,
        phone_ids: torch.Tensor,
        bert_features: torch.Tensor,
        semantic_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Input embeddings [phones + semantic ids, hidden]; phones and semantic ids each count positions from zero.

        bert_features is [bert_feature_size, phones].
        """
        phone_count = phone_ids.shape[0]
        semantic_count = semantic_ids.shape[0]
        dtype = self.position_table.dtype
        text_embeddings = self.text_embedding(phone_ids) + self.bert_projection(
            bert_features.T.to(dtype)
        )
        text_embeddings = (
            text_embeddings
            + self.text_position_alpha * self.position_table[:phone_count]
        )
        audio_embeddings = (
            self.audio_embedding(semantic_ids)
            + self.audio_position_alpha * self.position_table[:semantic_count]
        )
        return torch.cat([text_embeddings, audio_embeddings])

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Float32 logits [tokens, vocab]."""
        if hidden_states.dtype == torch.float32:
            logits = F.linear(hidden_states, self.semantic_head.weight)
            if out is not None:
                out.copy_(logits)
                return out
            else:
                return logits
        elif hidden_states.is_cuda:
            if out is not None:
                return torch.mm(
                    hidden_states,
                    self.semantic_head.weight.T,
                    out_dtype=torch.float32,
                    out=out,
                )
            else:
                return torch.mm(
                    hidden_states, self.semantic_head.weight.T, out_dtype=torch.float32
                )
        else:
            logits = self.semantic_head(hidden_states).float()
            if out is not None:
                out.copy_(logits)
                return out
            else:
                return logits

    @CUDNN_ATTENTION_OFF
    @torch.no_grad()
    def prefill(
        self,
        input_embeddings: torch.Tensor,
        phone_counts: list[int],
        sequence_lengths: list[int],
        kv_pool: KVCache,
        kv_locations: torch.Tensor,
    ) -> torch.Tensor:
        """Logits [requests, vocab] at each request's last position; every position's KV goes to kv_locations of the pool.

        Requests are packed along the first axis of input_embeddings and attend only to themselves.
        """
        device = input_embeddings.device
        head_count = self.config.num_attention_heads
        head_dim = self.config.head_dim
        request_count = len(sequence_lengths)
        token_count = sum(sequence_lengths)
        assert input_embeddings.shape[0] == token_count
        width = max(sequence_lengths)
        batch_attention = (
            request_count > 1
            and input_embeddings.is_cuda
            and torch.version.hip is None
            and input_embeddings.dtype == torch.float16
            and request_count * width**2
            <= min(
                MAX_BATCHED_PREFILL_MASK_ELEMENTS,
                MAX_PREFILL_AREA_RATIO * sum(length**2 for length in sequence_lengths),
            )
        )
        if batch_attention:
            lengths, phones = (
                torch.tensor(
                    [sequence_lengths, phone_counts], device="cpu", pin_memory=True
                )
                .to(device, non_blocking=True)
                .unbind()
            )
            positions = torch.arange(width, device=device)
            valid = positions < lengths[:, None]
            attention_mask = padded_prefix_mask(positions, valid, phones)
            # note (XXXXRT666): only attention uses padding. KV writes and the feed-forward layers keep the packed token order.
            starts = lengths.cumsum(0) - lengths
            padded_indices = (
                (starts[:, None] + positions).masked_fill_(~valid, 0).flatten()
            )
            gaps = torch.arange(request_count, device=device) * width - starts
            packed_indices = torch.arange(
                token_count, device=device
            ) + torch.repeat_interleave(gaps, lengths, output_size=token_count)
        else:
            attention_masks = [
                prefix_language_model_mask(phone_count, length, device).expand(
                    1, head_count, length, length
                )
                for phone_count, length in zip(phone_counts, sequence_lengths)
            ]
        write_location = KVWriteLoc(kv_locations)
        hidden_states = input_embeddings
        for layer in self.layers:
            projected = layer.qkv_projection(hidden_states)
            _, key, value = projected.view(-1, 3, head_count, head_dim).unbind(1)
            kv_pool.set_kv_buffer(layer.attention, write_location, key, value)
            if batch_attention:
                attention_output = layer.prefill_attention(
                    projected.index_select(0, padded_indices), attention_mask
                ).index_select(0, packed_indices)
            elif request_count == 1:
                attention_output = layer.prefill_attention(
                    projected, attention_masks[0]
                )
            else:
                attention_output = torch.cat(
                    [
                        layer.prefill_attention(row, mask)
                        for row, mask in zip(
                            projected.split(sequence_lengths), attention_masks
                        )
                    ]
                )
            hidden_states = layer.close_block(hidden_states, attention_output)
        last_positions = torch.tensor(sequence_lengths, device="cpu").cumsum(0) - 1
        return self.compute_logits(
            hidden_states[last_positions.to(device, non_blocking=True)]
        )

    def embed_decode(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        pool_rows: torch.Tensor,
    ) -> torch.Tensor:
        phone_counts = self.request_phone_counts[pool_rows]
        # note (XXXXRT666): padded graph rows also need positions inside the table.
        audio_positions = (positions - phone_counts).clamp(
            0, self.position_table.shape[0] - 1
        )
        return (
            self.audio_embedding(input_ids)
            + self.audio_position_alpha * self.position_table[audio_positions]
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        """Decode one semantic id per request; prefill goes through prefill, which the runner calls."""
        assert forward_batch.forward_mode.is_decode(), "GPT-SoVITS prefills in prefill"
        hidden_states = self.embed_decode(
            input_ids, positions, forward_batch.req_pool_indices
        )
        hidden_size = self.config.hidden_size
        for layer in self.layers:
            query, key, value = layer.qkv_projection(hidden_states).chunk(3, dim=-1)
            attention_output = layer.attention(query, key, value, forward_batch)
            hidden_states = layer.close_block(
                hidden_states, attention_output.view(-1, hidden_size), self.decode_norm
            )
        return LogitsProcessorOutput(
            next_token_logits=self.compute_logits(hidden_states)
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        parameters = dict(self.named_parameters())
        loaded_names: set[str] = set()
        for name, tensor in weights:
            parameter = parameters[name]
            if tensor.shape != parameter.shape:
                raise ValueError(
                    f"{name} has shape {tuple(tensor.shape)}; the model expects "
                    f"{tuple(parameter.shape)}"
                )
            else:
                pass
            parameter.copy_(tensor.to(parameter.dtype))
            loaded_names.add(name)
        missing_names = set(parameters) - loaded_names
        if missing_names:
            raise ValueError(f"checkpoint is missing {sorted(missing_names)}")
        else:
            pass


def export_text_to_semantic_checkpoint(checkpoint_path: Path, output_dir: Path) -> None:
    """Write config.json and model.safetensors from a GPT-SoVITS text-to-semantic .ckpt, keeping its weights bit-exact."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["config"]["model"]
    state_dict = checkpoint["weight"]
    if model_config["embedding_dim"] != model_config["hidden_dim"]:
        raise ValueError(
            "GPT-SoVITS text-to-semantic needs embedding_dim == hidden_dim"
        )
    else:
        pass
    tensors: dict[str, torch.Tensor] = {}
    for checkpoint_name, tensor in state_dict.items():
        name = checkpoint_name.removeprefix(CHECKPOINT_PREFIX)
        if name.startswith(CHECKPOINT_LAYER_PREFIX):
            layer_index, layer_name = name.removeprefix(CHECKPOINT_LAYER_PREFIX).split(
                ".", 1
            )
            name = f"layers.{layer_index}.{CHECKPOINT_LAYER_RENAMES[layer_name]}"
        else:
            name = CHECKPOINT_RENAMES[name]
        tensors[name] = tensor.contiguous()
    hidden_size = int(model_config["hidden_dim"])
    head_count = int(model_config["head"])
    config = GPTSoVITSConfig(
        architectures=[ARCHITECTURE],
        hidden_size=hidden_size,
        num_attention_heads=head_count,
        num_key_value_heads=head_count,
        num_hidden_layers=int(model_config["n_layer"]),
        head_dim=hidden_size // head_count,
        intermediate_size=int(tensors["layers.0.up_projection.weight"].shape[0]),
        vocab_size=int(model_config["vocab_size"]),
        phone_vocab_size=int(model_config["phoneme_vocab_size"]),
        bert_feature_size=int(tensors["bert_projection.weight"].shape[1]),
        eos_token_id=int(model_config["EOS"]),
        torch_dtype=str(tensors["semantic_head.weight"].dtype).removeprefix("torch."),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)
    save_file(tensors, output_dir / "model.safetensors")


EntryClass = GPTSoVITSTextToSemanticModel
