# SPDX-License-Identifier: Apache-2.0
"""Chatterbox T3 Llama backbone for sglang-omni.

Prefill consumes externally composed input embeds (cond + text + BOS); decode feeds
speech_emb(input_ids) + the learned speech position table indexed by the row's
speech step. The cond encoder reuses the chatterbox package's T3CondEnc so weight
names and arithmetic stay identical to upstream.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaForCausalLM
from torch import nn

from sglang_omni.models.chatterbox import CHATTERBOX_INSTALL_HINT
from sglang_omni.models.chatterbox.hf_config import (
    MAX_SPEECH_TOKENS,
    MAX_TEXT_TOKENS,
    SPEECH_BOS_TOKEN_ID,
    SPEECH_VOCAB_SIZE,
    TEXT_VOCAB_SIZE,
)

CUSTOM_WEIGHT_NAMES = (
    "text_emb.weight",
    "speech_emb.weight",
    "text_pos_emb.weight",
    "speech_pos_emb.weight",
    "lm_head.weight",
)
CUSTOM_WEIGHT_PREFIX = "cond_enc."


@functools.lru_cache(maxsize=None)
def t3_cond_modules() -> tuple[type, type, type]:
    """The chatterbox conditioning classes, imported only in the model-loading process."""
    try:
        from chatterbox.models.t3.modules.cond_enc import T3Cond, T3CondEnc
        from chatterbox.models.t3.modules.t3_config import T3Config
    except ImportError as exc:
        raise RuntimeError(CHATTERBOX_INSTALL_HINT) from exc
    return T3Cond, T3CondEnc, T3Config


class ChatterboxT3SGLangModel(LlamaForCausalLM):
    """The T3 backbone: SGLang Llama layers plus T3's embeddings, heads and cond encoder."""

    def __init__(
        self,
        config: object,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix)
        hidden_size = config.hidden_size
        self.text_emb = nn.Embedding(TEXT_VOCAB_SIZE, hidden_size)
        self.speech_emb = nn.Embedding(SPEECH_VOCAB_SIZE, hidden_size)
        # note: upstream wraps the tables in LearnedPositionEmbeddings; the weights
        # land on plain Embeddings after the convert step renames the keys.
        self.text_pos_emb = nn.Embedding(MAX_TEXT_TOKENS + 2, hidden_size)
        self.speech_pos_emb = nn.Embedding(MAX_SPEECH_TOKENS + 4, hidden_size)
        _, T3CondEnc, T3Config = t3_cond_modules()
        self.cond_enc = T3CondEnc(T3Config.multilingual())
        # note: one row per request-pool slot; allocate_request_state sizes it to the pool
        self.register_buffer(
            "prompt_lengths", torch.zeros(0, dtype=torch.long), persistent=False
        )
        self.cached_params_dict = dict(self.named_parameters())

    def allocate_request_state(self, request_slot_count: int) -> None:
        """Size the per-pool-row prompt lengths; must run before any decode step."""
        self.prompt_lengths = torch.zeros(
            request_slot_count,
            dtype=torch.long,
            device=self.speech_pos_emb.weight.device,
        )

    @property
    def vocab_size(self) -> int:
        return SPEECH_VOCAB_SIZE

    @vocab_size.setter
    def vocab_size(self, value: int) -> None:
        pass

    def get_input_embeddings(self) -> nn.Embedding:
        return self.speech_emb

    def embed_conditioning(
        self,
        speaker_emb: torch.Tensor,
        cond_prompt_tokens: torch.Tensor | None,
        emotion_adv: float,
    ) -> torch.Tensor:
        """The cond prefix [spkr(1) | perceiver(32) | emotion_adv(1)] in model dtype."""
        T3Cond, _, _ = t3_cond_modules()
        cond_prompt_emb = None
        if cond_prompt_tokens is not None:
            cond_prompt_emb = self.speech_emb(cond_prompt_tokens)
            cond_prompt_emb = cond_prompt_emb + self.speech_pos_emb(
                torch.arange(cond_prompt_tokens.shape[1], device=speaker_emb.device)
            )
        else:
            pass
        t3_cond = T3Cond(
            speaker_emb=speaker_emb,
            cond_prompt_speech_tokens=cond_prompt_tokens,
            cond_prompt_speech_emb=cond_prompt_emb,
            emotion_adv=emotion_adv * torch.ones(1, 1, 1, device=speaker_emb.device),
        ).to(device=speaker_emb.device, dtype=self.speech_emb.weight.dtype)
        return self.cond_enc(t3_cond)

    def embed_prefix(
        self,
        speaker_emb: torch.Tensor,
        cond_prompt_tokens: torch.Tensor | None,
        emotion_adv: float,
        text_token_ids: torch.Tensor,
        *,
        is_uncond: bool = False,
    ) -> torch.Tensor:
        """One row's prefill embeds [cond | text(+pos) | BOS] of shape [1, prompt_len, hidden].

        The CFG uncond row zeroes the text embeddings but keeps their position
        embeddings, exactly like upstream T3.prepare_input_embeds.
        """
        device = self.speech_emb.weight.device
        cond_embeds = self.embed_conditioning(
            speaker_emb, cond_prompt_tokens, emotion_adv
        )
        text_embeds = self.text_emb(text_token_ids)
        if is_uncond:
            text_embeds = torch.zeros_like(text_embeds)
        else:
            pass
        text_embeds = text_embeds + self.text_pos_emb(
            torch.arange(text_token_ids.shape[1], device=device)
        )
        bos_embed = self.speech_emb(
            torch.full((1, 1), SPEECH_BOS_TOKEN_ID, dtype=torch.long, device=device)
        ) + self.speech_pos_emb(torch.zeros(1, 1, dtype=torch.long, device=device))
        return torch.cat([cond_embeds, text_embeds, bos_embed], dim=1)

    def embed_speech_tokens(
        self, speech_token_ids: torch.Tensor, start_index: int
    ) -> torch.Tensor:
        """Generated-token embeds; the learned speech position index continues from start_index."""
        embeddings = self.speech_emb(speech_token_ids)
        return embeddings + self.speech_pos_emb(
            torch.arange(
                start_index,
                start_index + speech_token_ids.shape[1],
                device=speech_token_ids.device,
            )
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
        omni_prefill_rids: list[str] | None = None,
    ) -> LogitsProcessorOutput:
        """Logits of each request's last position; omni_prefill_rids comes with the
        prefill embeddings and the logits do not depend on it."""
        del omni_prefill_rids
        fwd_mode = forward_batch.forward_mode
        if fwd_mode.is_decode():
            # note: speech PE index = position - prompt_len + 1, so the BOS fed at the
            # end of prefill takes index 0 and the first generated token takes 1.
            speech_index = (
                positions - self.prompt_lengths[forward_batch.req_pool_indices] + 1
            )
            speech_index = speech_index.clamp(0, self.speech_pos_emb.num_embeddings - 1)
            input_embeds = self.speech_emb(input_ids) + self.speech_pos_emb(
                speech_index
            )
        else:
            pass
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if fwd_mode.is_extend() and not fwd_mode.is_target_verify():
            extend_seq_lens = forward_batch.extend_seq_lens
            if extend_seq_lens is not None:
                last_indices = (
                    torch.cumsum(extend_seq_lens.to(hidden_states.device), dim=0) - 1
                )
            else:
                last_indices = torch.tensor(
                    [hidden_states.shape[0] - 1], device=hidden_states.device
                )
            hidden_states = hidden_states[last_indices]
        else:
            pass
        if hidden_states.is_cuda:
            # note: the head writes float32 logits so the sampler's in-place softmax keeps precision.
            logits = torch.mm(
                hidden_states, self.lm_head.weight.T, out_dtype=torch.float32
            )
        else:
            logits = self.lm_head(hidden_states)
        return LogitsProcessorOutput(
            next_token_logits=logits,
            hidden_states=hidden_states,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """The parent loader takes the model.* backbone; this class loads the T3 additions."""
        backbone_weights = []
        for name, loaded_weight in weights:
            if name in CUSTOM_WEIGHT_NAMES or name.startswith(CUSTOM_WEIGHT_PREFIX):
                parameter = self.cached_params_dict.get(name)
                if parameter is not None:
                    loader = getattr(parameter, "weight_loader", default_weight_loader)
                    loader(parameter, loaded_weight)
                else:
                    raise ValueError(f"Chatterbox checkpoint has unknown weight {name}")
                continue
            else:
                pass
            backbone_weights.append((name, loaded_weight))
        if backbone_weights:
            super().load_weights(backbone_weights)
        else:
            pass
