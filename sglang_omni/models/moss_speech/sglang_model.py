# SPDX-License-Identifier: Apache-2.0
"""Native shared-trunk, independent-text-tail, and independent-audio-tail model."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3DecoderLayer

from sglang_omni.models.moss_speech.hf_config import MossSpeechConfig
from sglang_omni.vendor.sglang.layers import (
    RMSNorm,
    VocabParallelEmbedding,
    layer_stack,
    residual_batch,
)

logger = logging.getLogger(__name__)

LAYER_BLOCKS = {
    "model.shared_block.layers.": "layers.",
    "model.text_block.layers.": "text_block.",
    "model.audio_block.layers.": "audio_block.",
}
FUSED_PROJECTIONS: dict[str, tuple[str, str | int]] = {
    "self_attn.q_proj.": ("self_attn.qkv_proj.", "q"),
    "self_attn.k_proj.": ("self_attn.qkv_proj.", "k"),
    "self_attn.v_proj.": ("self_attn.qkv_proj.", "v"),
    "mlp.gate_proj.": ("mlp.gate_up_proj.", 0),
    "mlp.up_proj.": ("mlp.gate_up_proj.", 1),
}


@dataclass
class MossSpeechModelOutput(LogitsProcessorOutput):
    text_logits: torch.Tensor | None = None
    audio_logits: torch.Tensor | None = None


class MossSpeechSGLangModel(torch.nn.Module):
    """Return both channel logits through the standard graph-compatible output."""

    def __init__(
        self,
        config: MossSpeechConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        init_device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if quant_config is not None:
            raise ValueError("MOSS-Speech inference does not support quantization")
        else:
            pass
        assert config.audio_vocab_size is not None
        self.config: MossSpeechConfig = config
        self.dtype: torch.dtype = torch.bfloat16
        self.hidden_size: int = config.hidden_size
        self.text_vocab_size: int = config.vocab_size
        self.audio_vocab_size: int = config.audio_vocab_size
        self.num_shared_layers: int = config.num_shared_layers
        self.num_modality_layers: int = config.num_modality_layers
        self.total_attention_layers: int = (
            config.num_shared_layers + 2 * config.num_modality_layers
        )
        self.head_dim: int = config.head_dim
        self.embed_tokens: VocabParallelEmbedding = VocabParallelEmbedding(
            self.text_vocab_size, self.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.audio_embed: VocabParallelEmbedding = VocabParallelEmbedding(
            self.audio_vocab_size, self.hidden_size, prefix=f"{prefix}.audio_embed"
        )
        with layer_stack():
            self.layers: torch.nn.ModuleList = torch.nn.ModuleList(
                Qwen3DecoderLayer(config, i, prefix=f"{prefix}.layers.{i}")
                for i in range(self.num_shared_layers)
            )
        with layer_stack():
            self.text_block: torch.nn.ModuleList = torch.nn.ModuleList(
                Qwen3DecoderLayer(
                    config,
                    self.num_shared_layers + i,
                    prefix=f"{prefix}.text_block.{i}",
                )
                for i in range(self.num_modality_layers)
            )
        with layer_stack():
            self.audio_block: torch.nn.ModuleList = torch.nn.ModuleList(
                Qwen3DecoderLayer(
                    config,
                    self.num_shared_layers + self.num_modality_layers + i,
                    prefix=f"{prefix}.audio_block.{i}",
                )
                for i in range(self.num_modality_layers)
            )
        self.text_norm: RMSNorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.audio_norm: RMSNorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.text_lm_head: ParallelLMHead = ParallelLMHead(
            self.text_vocab_size, self.hidden_size
        )
        self.audio_lm_head: ParallelLMHead = ParallelLMHead(
            self.audio_vocab_size, self.hidden_size
        )
        assert self.attention_layer_ids() == list(range(self.total_attention_layers))

    def rows_to_embeddings(self, rows: torch.Tensor) -> torch.Tensor:
        rows = rows.to(device=self.embed_tokens.weight.device, dtype=torch.long)
        text_tokens, audio_tokens = rows[:, 0], rows[:, 1]
        audio_positions = text_tokens == self.config.modality_pad_token_id
        text_embeddings = self.embed_tokens(text_tokens.masked_fill(audio_positions, 0))
        audio_embeddings = self.audio_embed(audio_tokens)
        text_selection = (~audio_positions).unsqueeze(-1).to(text_embeddings.dtype)
        return text_embeddings * text_selection + audio_embeddings * (
            1 - text_selection
        )

    def attention_layer_ids(self) -> list[int]:
        return [
            layer.self_attn.attn.layer_id
            for layer in list(self.layers)
            + list(self.text_block)
            + list(self.audio_block)
        ]

    @staticmethod
    def run_layers(
        layers: torch.nn.ModuleList,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        residual_batch.start(forward_batch)
        for layer in layers:
            hidden_states = layer(positions, hidden_states, forward_batch)
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        # Required by the shared prefill forwarding interface.
        omni_prefill_rids: list[str] | None = None,
    ) -> MossSpeechModelOutput:
        is_decode = forward_batch.forward_mode.is_decode()
        if input_embeds is not None:
            hidden_states = input_embeds
        elif is_decode:
            rows = torch.stack(
                (input_ids // self.audio_vocab_size, input_ids % self.audio_vocab_size),
                dim=1,
            )
            hidden_states = self.rows_to_embeddings(rows)
        else:
            raise ValueError("MOSS-Speech prefill requires dual-channel embeddings")
        if not is_decode:
            assert forward_batch.extend_seq_lens_cpu is not None
            assert sum(forward_batch.extend_seq_lens_cpu) == hidden_states.shape[0]
        else:
            pass
        shared_hidden_states = residual_batch.fold(
            self.run_layers(self.layers, positions, hidden_states, forward_batch),
            forward_batch,
        )
        # note (XXXXRT666): the fused RMSNorm updates its residual in place, so each tail needs its own copy of the shared output.
        text_hidden_states = residual_batch.final_norm(
            self.run_layers(
                self.text_block, positions, shared_hidden_states.clone(), forward_batch
            ),
            forward_batch,
            self.text_norm,
        )
        audio_hidden_states = residual_batch.final_norm(
            self.run_layers(
                self.audio_block, positions, shared_hidden_states, forward_batch
            ),
            forward_batch,
            self.audio_norm,
        )
        if is_decode:
            last_token_indices = slice(None)
        else:
            last_token_indices = (
                torch.tensor(
                    forward_batch.extend_seq_lens_cpu,
                    device=text_hidden_states.device,
                ).cumsum(0)
                - 1
            )
        text_logits = torch.nn.functional.linear(
            text_hidden_states[last_token_indices],
            self.text_lm_head.weight,
        )[:, : self.text_vocab_size]
        audio_logits = torch.nn.functional.linear(
            audio_hidden_states[last_token_indices],
            self.audio_lm_head.weight,
        )[:, : self.audio_vocab_size]
        return MossSpeechModelOutput(
            next_token_logits=text_logits,
            text_logits=text_logits,
            audio_logits=audio_logits,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        parameters = dict(self.named_parameters())
        loaded: set[tuple[str, str | int | None]] = set()
        for name, tensor in weights:
            target = name
            for checkpoint_prefix, native_prefix in LAYER_BLOCKS.items():
                target = target.replace(checkpoint_prefix, native_prefix)
            target = target.removeprefix("model.")
            shard: str | int | None = None
            for projection, (
                fused_projection,
                fused_shard,
            ) in FUSED_PROJECTIONS.items():
                if projection in target:
                    target, shard = (
                        target.replace(projection, fused_projection),
                        fused_shard,
                    )
                    break
                else:
                    pass
            if target not in parameters or (target, shard) in loaded:
                raise RuntimeError(f"Unexpected or repeated checkpoint key {name}")
            elif shard is None:
                default_weight_loader(parameters[target], tensor)
            else:
                parameters[target].weight_loader(parameters[target], tensor, shard)
            loaded.add((target, shard))
        # Each layer has eleven checkpoint tensors, next to two embeddings, two norms and two heads.
        expected_count = 6 + self.total_attention_layers * 11
        if len(loaded) != expected_count:
            raise RuntimeError(
                f"MOSS-Speech loaded {len(loaded)} of {expected_count} checkpoint tensors"
            )
        else:
            logger.info(f"MOSS-Speech loaded {expected_count} checkpoint tensors")


EntryClass = MossSpeechSGLangModel
ARCH_KEY = "MossSpeechForCausalLM"
