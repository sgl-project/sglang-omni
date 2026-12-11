# SPDX-License-Identifier: Apache-2.0
"""SGLang-native S2-Pro unified model: slow head (text) + fast head (codebook).
"""

from __future__ import annotations

import logging
import math
import os
import weakref
from functools import cached_property
from typing import TYPE_CHECKING, Iterable, Optional, Tuple

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.sampler import multinomial_with_seed
from torch import Tensor, nn
from transformers import PretrainedConfig

from sglang_omni.vendor.sglang.core import ForwardBatch
from sglang_omni.vendor.sglang.layers import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RadixAttention,
    RMSNorm,
    RowParallelLinear,
    VocabParallelEmbedding,
    get_rope,
)
from sglang_omni.vendor.sglang.models import apply_qk_norm
from sglang_omni.vendor.sglang.utils import make_layers

if TYPE_CHECKING:

    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder import (
        FishQwen3AudioDecoder,
    )
else:
    pass

logger = logging.getLogger(__name__)

# Note (Ratish): fixed top-k width keeps decode graph shape stable;
# per-request top_k is masked inside _decode_codebooks.
_GRAPH_TOP_K = 30
_NO_SEED = -1  # sentinel: keep the legacy unseeded torch.multinomial draw
_DEFAULT_TEMPERATURE = 0.8
_DEFAULT_TOP_P = 0.8
_DEFAULT_REP_PENALTY = 1.1
SLOW_PREFILL_GRAPH_ENV = "SGLANG_OMNI_S2PRO_PREFILL_SLOW_GRAPH"
# Above 128, hot-reference batches b4/b8 (about 180-470 tokens on H20) are
# host-bound in eager mode; buckets step by at most 25% to bound padding while
# larger extends stay eager.
SLOW_PREFILL_GRAPH_TOKENS = [
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    160,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
]


def slow_prefill_graph_enabled() -> bool:
    value = os.environ.get(SLOW_PREFILL_GRAPH_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{SLOW_PREFILL_GRAPH_ENV} must be exactly '0' or '1'")
    else:
        return value == "1"


class S2ProSlowARBody(nn.Module):
    """Non-owning Slow-AR body view for upstream PrefillCudaGraphRunner capture.

    Keeps the S2-Pro checkpoint parameter names intact while isolating VQ
    conditioning and codebook sampling outside the captured transformer body.
    """

    def __init__(self, owner: "S2ProSGLangTextModel") -> None:
        super().__init__()
        self.owner = weakref.ref(owner)

    @property
    def layers(self):
        return self.owner().layers

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[Tensor] = None,
    ) -> Tensor:
        owner = self.owner()
        if input_embeds is None:
            input_embeds = owner.embed_tokens(input_ids)
        else:
            pass
        return owner.forward_transformer(positions, input_embeds, forward_batch)


class S2ProAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_id: int,
        rope_base: float = 1000000.0,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.scaling = head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            num_heads,
            num_kv_heads,
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            head_dim,
            rotary_dim=head_dim,
            max_position=max_position_embeddings,
            base=rope_base,
            is_neox_style=False,
        )
        self.attn = RadixAttention(
            num_heads,
            head_dim,
            self.scaling,
            num_kv_heads=num_kv_heads,
            layer_id=layer_id,
        )
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        else:
            pass

    def forward(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        forward_batch: ForwardBatch,
    ) -> Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.qk_norm:
            q, k = apply_qk_norm(q, k, self.q_norm, self.k_norm, self.head_dim)
        else:
            pass
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class S2ProDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_id: int,
        rope_base: float = 1000000.0,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.self_attn = S2ProAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            layer_id=layer_id,
            rope_base=rope_base,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=rms_norm_eps,
            qk_norm=qk_norm,
        )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        gate_up, _ = self.gate_up_proj(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden_states = torch.nn.functional.silu(gate) * up
        del gate, up
        hidden_states, _ = self.down_proj(hidden_states)
        return hidden_states, residual


class S2ProSGLangTextModel(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        vocab_size: int = 155776,
        hidden_size: int = 2560,
        intermediate_size: int = 9728,
        num_layers: int = 36,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        rope_base: float = 1000000.0,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        qk_norm: bool = True,
        tie_word_embeddings: bool = True,
    ) -> None:
        super().__init__()

        if config is not None:
            tc = config.text_config
            vocab_size = tc.vocab_size
            hidden_size = tc.dim
            intermediate_size = tc.intermediate_size
            num_layers = tc.n_layer
            num_heads = tc.n_head
            num_kv_heads = tc.n_local_heads
            head_dim = tc.head_dim
            rope_base = tc.rope_base
            max_position_embeddings = tc.max_seq_len
            rms_norm_eps = tc.norm_eps
            qk_norm = tc.attention_qk_norm
            tie_word_embeddings = tc.tie_word_embeddings
        else:
            pass

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.tie_word_embeddings = tie_word_embeddings

        # Set via setup_vq_decode() after model load
        self.vq_ready = False

        self.embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size)
        self.start_layer = 0
        self.end_layer = num_layers
        self.layers = make_layers(
            num_layers,
            lambda idx, prefix: S2ProDecoderLayer(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                layer_id=idx,
                rope_base=rope_base,
                max_position_embeddings=max_position_embeddings,
                rms_norm_eps=rms_norm_eps,
                qk_norm=qk_norm,
            ),
            prefix="layers",
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)

        if not tie_word_embeddings:
            from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

            self.lm_head = ParallelLMHead(vocab_size, hidden_size)
        else:
            pass

    def setup_vq_decode(
        self,
        audio_decoder: "FishQwen3AudioDecoder",
        *,
        num_codebooks: int,
        codebook_size: int,
        semantic_begin_id: int,
        semantic_end_id: int,
        im_end_token_id: int,
        max_batch_size: int,
        rep_history_len: int = 16,
    ) -> None:
        """Attach audio decoder and allocate persistent GPU buffers."""
        device = self.embed_tokens.weight.device

        # Audio decoder (fast head)
        self.audio_decoder = audio_decoder
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks
        self.semantic_begin_id = semantic_begin_id
        self.semantic_end_id = semantic_end_id
        self.im_end_token_id = int(im_end_token_id)

        # Shared codebook embedding from audio decoder (for VQ input combination)
        self.vq_codebook_embeddings = audio_decoder.codebook_embeddings
        self.vq_codebook_offsets = audio_decoder.codebook_offsets.to(device)
        self.vq_scale = 1.0 / math.sqrt(num_codebooks + 1)

        # Input buffers: VQ codes from previous step (updated by ModelRunner)
        self.vq_codes = torch.zeros(
            max_batch_size, num_codebooks, dtype=torch.long, device=device
        )
        self.vq_mask = torch.zeros(max_batch_size, dtype=torch.bool, device=device)

        # Semantic bias: mask all non-semantic and non-EOS tokens
        bias = torch.full(
            (self.vocab_size,), -float("inf"), device=device, dtype=torch.bfloat16
        )
        bias[semantic_begin_id : semantic_end_id + 1] = 0.0
        bias[im_end_token_id] = 0.0
        self.semantic_bias = bias

        # Output buffers: written by _decode_codebooks, read by ModelRunner
        self.output_codes = torch.zeros(
            max_batch_size, num_codebooks + 1, dtype=torch.long, device=device
        )
        self.output_semantic_ids = torch.zeros(
            max_batch_size, dtype=torch.long, device=device
        )

        self.graph_top_k = _GRAPH_TOP_K
        self.sampling_temperature = torch.full(
            (max_batch_size,), _DEFAULT_TEMPERATURE, device=device
        )
        self.sampling_top_p = torch.full(
            (max_batch_size,), _DEFAULT_TOP_P, device=device
        )
        self.sampling_top_k = torch.full(
            (max_batch_size,), _GRAPH_TOP_K, dtype=torch.long, device=device
        )
        self.sampling_rep_penalty = torch.full(
            (max_batch_size,), _DEFAULT_REP_PENALTY, device=device
        )
        # Per-request seed (``_NO_SEED`` = unseeded) + AR step for reproducible
        # semantic-token sampling via multinomial_with_seed.
        self.sampling_seeds = torch.full(
            (max_batch_size,), _NO_SEED, dtype=torch.long, device=device
        )
        self.step_count = torch.zeros(max_batch_size, dtype=torch.long, device=device)
        self.ras_temperature = torch.full((max_batch_size,), 1.0, device=device)
        self.ras_top_p = torch.full((max_batch_size,), 0.9, device=device)
        self.prev_tokens = torch.zeros(
            max_batch_size, rep_history_len, dtype=torch.long, device=device
        )
        self.prev_token_count = torch.zeros(
            max_batch_size, dtype=torch.long, device=device
        )
        self.rep_history_len = rep_history_len
        self.async_decode_state_enabled = False
        self.rep_positions = torch.arange(rep_history_len, device=device)
        self.top_k_positions = torch.arange(_GRAPH_TOP_K, device=device)
        self.ras_range = torch.arange(4, 0, -1, device=device)

        self.vq_ready = True

    @property
    def vq_decode_max_batch_size(self) -> int:
        if not self.vq_ready:
            raise RuntimeError("VQ decode buffers are not initialized")
        else:
            pass
        return int(self.vq_codes.shape[0])

    def project_output_logits(self, hidden_states: Tensor) -> Tensor:
        if self.tie_word_embeddings:
            return torch.nn.functional.linear(hidden_states, self.embed_tokens.weight)
        else:
            return self.lm_head(hidden_states)

    @cached_property
    def model(self) -> S2ProSlowARBody:
        # Non-owning view so checkpoint parameter names remain unchanged.
        return S2ProSlowARBody(self)

    def forward_transformer(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        forward_batch: ForwardBatch,
    ) -> Tensor:
        residual = None
        for layer_idx in range(self.start_layer, self.end_layer):
            hidden_states, residual = self.layers[layer_idx](
                positions, hidden_states, forward_batch, residual
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def decode_prefill_codebooks(self, logits: Tensor, hidden_states: Tensor) -> None:
        from sglang_omni.models.fishaudio_s2_pro.prefill_codebook_graph import (
            replay_prefill_codebooks,
        )

        if replay_prefill_codebooks(self, logits, hidden_states):
            return
        else:
            self.decode_codebooks(logits, hidden_states)

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[Tensor] = None,
        omni_prefill_rids: Optional[list[str]] = None,
    ) -> LogitsProcessorOutput:
        del omni_prefill_rids
        if input_embeds is None and forward_batch.input_embeds is not None:
            input_embeds = forward_batch.input_embeds
        else:
            pass

        if input_embeds is not None:
            # Prefill: input_embeds from ModelRunner (with VQ injection)
            hidden_states = input_embeds
        else:
            hidden_states = self.embed_tokens(input_ids)

            # Decode: VQ combination from persistent buffers (CUDA-graph-safe)
            if self.vq_ready:
                bs = hidden_states.shape[0]
                vq_codes = self.vq_codes[:bs]
                vq_mask = self.vq_mask[:bs]
                offset_parts = vq_codes + self.vq_codebook_offsets[None, :]
                all_embeds = self.vq_codebook_embeddings(offset_parts)
                vq_sum = all_embeds.sum(dim=1).to(hidden_states.dtype)
                combined = (hidden_states + vq_sum) * self.vq_scale
                hidden_states = torch.where(
                    vq_mask.unsqueeze(-1), combined, hidden_states
                )
            else:
                pass

        # Transformer
        if forward_batch.forward_mode.is_extend() and slow_prefill_graph_enabled():
            hidden_states = self.model(
                input_ids, positions, forward_batch, hidden_states
            )
        else:
            hidden_states = self.forward_transformer(
                positions, hidden_states, forward_batch
            )

        # Extend: prune to last-token positions
        if forward_batch.forward_mode.is_extend():
            last_index = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            hidden_states = hidden_states[last_index]
        else:
            pass

        # Logits
        logits = self.project_output_logits(hidden_states)

        # Codebook decode: constrained sampling + batched codebook loop
        if self.vq_ready:
            if forward_batch.forward_mode.is_extend():
                self.decode_prefill_codebooks(logits, hidden_states)
            else:
                self.decode_codebooks(logits, hidden_states)
        else:
            pass

        return LogitsProcessorOutput(
            next_token_logits=logits,
            hidden_states=hidden_states,
        )

    @torch.no_grad()
    def decode_codebooks(self, logits: Tensor, hidden_states: Tensor) -> None:
        """Constrained semantic sampling + batched codebook generation.

        Semantic tokens use temperature/top-p sampling with RAS fallback.
        Codebook tokens remain deterministic because each codebook layer is
        conditioned on the sampled semantic token and previous codebook layers.
        """
        bs = logits.shape[0]

        biased_logits = logits + self.semantic_bias
        biased_logits = biased_logits.to(torch.bfloat16).to(torch.float32)

        count = self.prev_token_count[:bs]
        idx_base = count.unsqueeze(1) - self.ras_range.unsqueeze(0)
        idx_base = idx_base.clamp(min=0)
        last4 = torch.gather(self.prev_tokens[:bs], 1, idx_base)
        sorted_last4 = torch.sort(last4, dim=-1).values
        has_dup = (sorted_last4[:, 1:] == sorted_last4[:, :-1]).any(dim=-1)
        use_ras = has_dup & (count >= 4)

        temperature = torch.where(
            use_ras, self.ras_temperature[:bs], self.sampling_temperature[:bs]
        ).unsqueeze(1)
        top_p = torch.where(
            use_ras, self.ras_top_p[:bs], self.sampling_top_p[:bs]
        ).unsqueeze(1)

        prev = self.prev_tokens[:bs]
        scores = torch.gather(biased_logits, dim=-1, index=prev)
        rep_penalty = self.sampling_rep_penalty[:bs].unsqueeze(1)
        penalized = torch.where(scores < 0, scores * rep_penalty, scores / rep_penalty)
        valid_mask = self.rep_positions.unsqueeze(0) < count.unsqueeze(1)
        scores = torch.where(valid_mask, penalized, scores)
        biased_logits.scatter_(dim=-1, index=prev, src=scores.to(biased_logits.dtype))

        top_k_logits, top_k_indices = torch.topk(
            biased_logits, self.graph_top_k, dim=-1
        )
        effective_k = torch.where(
            self.sampling_top_k[:bs] > 0,
            self.sampling_top_k[:bs].clamp(max=self.graph_top_k),
            self.graph_top_k,
        )
        per_k_mask = self.top_k_positions.unsqueeze(0) >= effective_k.unsqueeze(1)
        top_k_logits = top_k_logits.masked_fill(per_k_mask, -float("inf"))

        cum_probs = torch.cumsum(
            torch.nn.functional.softmax(top_k_logits, dim=-1), dim=-1
        )
        top_p_mask = cum_probs > top_p
        top_p_mask[..., 0] = False
        top_k_logits = top_k_logits.masked_fill(top_p_mask, -float("inf"))
        probs = torch.nn.functional.softmax(
            top_k_logits / temperature.clamp(min=1e-5), dim=-1
        )
        # Seeded rows draw reproducibly from (seed, step); unseeded rows keep the
        # legacy torch.multinomial draw, so unseeded decode is unchanged.
        seeds = self.sampling_seeds[:bs]
        unseeded_choice = torch.multinomial(probs, num_samples=1)
        seeded_choice = multinomial_with_seed(
            torch.log(probs), seeds.clamp_min(0), self.step_count[:bs]
        )
        choice = torch.where((seeds >= 0).unsqueeze(-1), seeded_choice, unseeded_choice)
        semantic_token = top_k_indices.gather(-1, choice).squeeze(-1)

        # Batched codebook loop
        self.audio_decoder.reset_caches()
        fast_input = self.audio_decoder.project_in(hidden_states)
        fast_input = fast_input.unsqueeze(1)  # [bs, 1, fast_dim]
        self.audio_decoder.forward_kvcached(fast_input, codebook_idx=0)

        is_eos = semantic_token == self.im_end_token_id
        sem_id = (semantic_token - self.semantic_begin_id).clamp(
            min=0,
            max=self.codebook_size - 1,
        )
        sem_id = torch.where(is_eos, torch.zeros_like(sem_id), sem_id)
        cb_hidden = self.audio_decoder.embeddings(sem_id).unsqueeze(1)

        self.output_codes[:bs, 0] = semantic_token
        self.output_codes[:bs, 1] = sem_id

        for cb_idx in range(1, self.num_codebooks):
            cb_logits = self.audio_decoder.forward_kvcached(
                cb_hidden, codebook_idx=cb_idx
            )
            cb_logits = cb_logits[:, 0, : self.codebook_size]
            cb_token = torch.argmax(cb_logits, dim=-1)  # [bs]
            cb_hidden = self.audio_decoder.embeddings(cb_token).unsqueeze(1)
            self.output_codes[:bs, cb_idx + 1] = cb_token

        self.output_semantic_ids[:bs] = semantic_token

        if getattr(self, "async_decode_state_enabled", False):
            # The next launch can start before the host resolves this step.
            self.vq_codes[:bs].copy_(self.output_codes[:bs, 1:])
            previous = self.prev_tokens[:bs]
            count = self.prev_token_count[:bs]
            insert_at = count.clamp(max=self.rep_history_len - 1).unsqueeze(1)
            appended = previous.scatter(1, insert_at, semantic_token.unsqueeze(1))
            shifted = torch.cat((previous[:, 1:], semantic_token.unsqueeze(1)), dim=1)
            updated = torch.where(
                (count >= self.rep_history_len).unsqueeze(1), shifted, appended
            )
            self.prev_tokens[:bs].copy_(
                torch.where(is_eos.unsqueeze(1), previous, updated)
            )
            self.prev_token_count[:bs].copy_(
                torch.where(is_eos, count, (count + 1).clamp(max=self.rep_history_len))
            )
            self.step_count[:bs].add_((~is_eos).long())
        else:
            pass

    def get_embed_tokens(self):
        return self.embed_tokens

    def load_weights(self, weights: Iterable[Tuple[str, Tensor]]):
        """Load weights from fish_speech FishQwen3OmniForCausalLM checkpoint."""
        params_dict = dict(self.named_parameters())

        for name, loaded_weight in weights:
            if name.startswith("text_model.model."):
                name = name[len("text_model.model.") :]
            else:
                continue

            if self.load_remapped_weight(name, loaded_weight, params_dict):
                continue
            else:
                pass

            if name in params_dict:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            else:
                logger.debug("Skipping weight: %s", name)

    def load_remapped_weight(
        self,
        name: str,
        loaded_weight: Tensor,
        params_dict: dict[str, nn.Parameter],
    ) -> bool:
        remap = {
            "attention.wqkv.weight": None,
            "attention.wo.weight": "self_attn.o_proj.weight",
            "attention.q_norm.weight": "self_attn.q_norm.weight",
            "attention.k_norm.weight": "self_attn.k_norm.weight",
            "attention_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "feed_forward.w1.weight": ("gate_up_proj.weight", 0),
            "feed_forward.w3.weight": ("gate_up_proj.weight", 1),
            "feed_forward.w2.weight": "down_proj.weight",
            "embeddings.weight": "embed_tokens.weight",
            "norm.weight": "norm.weight",
        }
        for ckpt_suffix, target in remap.items():
            if not name.endswith(ckpt_suffix):
                continue
            else:
                pass
            prefix = name[: -len(ckpt_suffix)]
            if target is None:
                return self.load_fused_qkv(prefix, loaded_weight, params_dict)
            else:
                pass
            if isinstance(target, tuple):
                target_suffix, shard_id = target
            else:
                target_suffix, shard_id = target, None
            param = params_dict[prefix + target_suffix]
            if shard_id is not None:
                param.weight_loader(param, loaded_weight, shard_id)
            else:
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            return True
        return False

    def load_fused_qkv(
        self,
        prefix: str,
        wqkv: Tensor,
        params_dict: dict[str, nn.Parameter],
    ) -> bool:
        target_name = prefix + "self_attn.qkv_proj.weight"
        if target_name not in params_dict:
            return True
        else:
            pass
        param = params_dict[target_name]
        layer = self.layers[int(prefix.split(".")[1])]
        q_size = layer.self_attn.q_size
        kv_size = layer.self_attn.kv_size
        q, k, v = wqkv.split([q_size, kv_size, kv_size], dim=0)
        for shard_id, weight in [("q", q), ("k", k), ("v", v)]:
            param.weight_loader(param, weight, shard_id)
        return True


def default_weight_loader(param: nn.Parameter, loaded_weight: Tensor):
    param.data.copy_(loaded_weight)


EntryClass = S2ProSGLangTextModel
