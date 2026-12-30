# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o speech generation with a SGLang Llama backbone."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import replace

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaForCausalLM
from torch import nn
from transformers import LlamaConfig, PretrainedConfig

from sglang_omni.models.minicpm_o.components.npu_talker_attention import (
    TalkerPagedAttention,
)
from sglang_omni.models.minicpm_o.components.talker import (
    MiniCPMTTSProjector,
    build_tts_condition,
)


class MiniCPMOTalkerForCausalLM(nn.Module):
    """MiniCPM-o TTS llama backbone emitting s3tokenizer codec tokens."""

    capture_aux_hidden_states: bool = False
    use_device_lengths: bool = False
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tts_config = config.tts_config
        if tts_config is None:
            raise ValueError("MiniCPM-o talker requires config.tts_config")
        else:
            pass
        if not isinstance(tts_config, dict):
            tts_config = tts_config.to_dict()
        else:
            pass
        cfg = tts_config
        if int(cfg.get("num_vq", 1)) != 1:
            raise ValueError(
                f"MiniCPM-o talker requires num_vq=1, checkpoint reports "
                f"{cfg.get('num_vq')}"
            )
        else:
            pass
        self.config = config
        self.num_audio_tokens = int(cfg["num_audio_tokens"])
        self.codec_eos_id = self.num_audio_tokens - 1
        self.text_eos_token_id = int(cfg["text_eos_token_id"])
        self.audio_bos_token_id = int(cfg["audio_bos_token_id"])
        self.normalize_projected_hidden = bool(
            cfg.get("normalize_projected_hidden", True)
        )
        # note (MayDomine): only the learned-LayerNorm variant consumes the
        # projector norm tensors; the released checkpoints train with l2_norm.
        self.normalize_projected_hidden_type = str(
            cfg.get("normalize_projected_hidden_type", "l2_norm")
        )
        # note (MayDomine): the released checkpoints drop the speaker channel.
        self.num_spk_embs = int(cfg.get("num_spk_embs", 0) or 0)
        self.disable_spk_emb = bool(cfg.get("disable_spk_emb", False))
        hidden_size = int(cfg["hidden_size"])

        # note (MayDomine): unspecified Llama fields must retain checkpoint HF defaults.
        llama_config = LlamaConfig(
            hidden_size=hidden_size,
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            hidden_act=cfg.get("hidden_act", "silu"),
            max_position_embeddings=int(cfg["max_position_embeddings"]),
            tie_word_embeddings=False,
        )
        self.llama = LlamaForCausalLM(
            llama_config,
            quant_config=quant_config,
            prefix=f"{prefix}.llama" if prefix else "llama",
        )
        self.emb_text = nn.Embedding(int(cfg["num_text_tokens"]), hidden_size)
        self.projector_semantic = MiniCPMTTSProjector(int(cfg["llm_dim"]), hidden_size)
        self.emb_code = nn.Embedding(self.num_audio_tokens, hidden_size)
        self.head_code = nn.Linear(hidden_size, self.num_audio_tokens, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb_code

    @property
    def model(self) -> nn.Module:
        # note (0xtoward): SGLang's prefill graph setup looks for the decoder here.
        return self.llama.model

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture the residual stream after each named layer for a DSpark draft."""
        self.capture_aux_hidden_states = True
        self.llama.model.layers_to_capture = [layer_id + 1 for layer_id in layer_ids]

    def build_condition_embeddings(
        self, tts_token_ids: torch.Tensor, tts_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Return (T+boundary, hidden) condition embeddings, including boundary tokens."""
        # note (MayDomine): the text end marker is part of the condition even when
        # the checkpoint names the layout tokens_and_hidden_merge. Without it the
        # MiniCPM-o 5.5 talker stops at the first clause and drops the sentence tail
        # (measured by ASR against the thinker text).
        boundary_tokens = (self.text_eos_token_id, self.audio_bos_token_id)
        return build_tts_condition(
            tts_token_ids,
            tts_hidden,
            text_embedding=self.emb_text,
            semantic_projector=self.projector_semantic,
            boundary_tokens=boundary_tokens,
            normalize_projected_hidden=self.normalize_projected_hidden,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        input_embeds_are_projected: bool = False,
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        """Consume projected embeddings; extra keywords follow the runner interface."""
        forward_mode = forward_batch.forward_mode
        # Decode and speculative verify feed sampled codec ids; prefill feeds condition embeddings.
        if forward_mode.is_decode() or forward_mode.is_target_verify():
            input_embeds = self.emb_code(input_ids)
        elif input_embeds is None:
            input_embeds = forward_batch.input_embeds
        else:
            pass

        if (
            self.use_device_lengths
            and forward_mode.is_decode()
            and get_forward_context().attn_backend.graph_mode
        ):
            active_context = get_forward_context()
            paged_attention = TalkerPagedAttention(
                active_context.attn_backend, input_ids.shape[0]
            )
            attention_scope = forward_context(
                replace(active_context, attn_backend=paged_attention)
            )
        else:
            attention_scope = nullcontext()
        with attention_scope:
            hidden_states = self.llama.model(
                input_ids=input_ids,
                positions=positions,
                forward_batch=forward_batch,
                input_embeds=input_embeds,
            )
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
            captured_hidden_states = torch.cat(aux_hidden_states, dim=-1)
        else:
            captured_hidden_states = None

        if forward_mode.is_extend() and not forward_mode.is_target_verify():
            extend_seq_lens = forward_batch.extend_seq_lens
            if extend_seq_lens is not None:
                last_indices = (
                    torch.cumsum(extend_seq_lens.to(device=hidden_states.device), dim=0)
                    - 1
                )
            else:
                last_indices = torch.tensor(
                    [hidden_states.shape[0] - 1], device=hidden_states.device
                )
            hidden_states = hidden_states[last_indices]
        else:
            pass

        logits = self.head_code(hidden_states)
        # note (ratish): every draw of the talker samples from fp32 logits, as its sample graphs do.
        return LogitsProcessorOutput(
            next_token_logits=logits.float(),
            hidden_states=(
                hidden_states
                if captured_hidden_states is None
                else captured_hidden_states
            ),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        backbone_weights: list[tuple[str, torch.Tensor]] = []
        direct_params = dict(self.named_parameters())
        head_g: torch.Tensor | None = None
        head_v: torch.Tensor | None = None

        for name, tensor in weights:
            if not name.startswith("tts."):
                continue
            else:
                pass
            stripped = name.removeprefix("tts.")
            if stripped.startswith("model."):
                backbone_weights.append((stripped, tensor))
                continue
            else:
                pass
            # note (MayDomine): the speaker channel is disabled in the shipped
            # checkpoints (num_spk_embs=0); its projector and norm stay unused.
            if stripped.startswith("projector_spk.") or stripped.startswith(
                "projector_spk_norm."
            ):
                if self.num_spk_embs > 0 and not self.disable_spk_emb:
                    raise ValueError(
                        "MiniCPM-o talker config enables the speaker embedding "
                        "channel, which this loader does not implement"
                    )
                else:
                    pass
                continue
            else:
                pass
            if stripped == "emb_code.0.weight":
                stripped = "emb_code.weight"
            elif stripped == "head_code.0.parametrizations.weight.original0":
                head_g = tensor
                continue
            elif stripped == "head_code.0.parametrizations.weight.original1":
                head_v = tensor
                continue
            else:
                pass
            # note (MayDomine): trained LayerNorms over the projector output exist in
            # every checkpoint but only run when the config selects layer_norm.
            if stripped.startswith("projector_semantic_norm."):
                if self.normalize_projected_hidden_type == "layer_norm":
                    raise ValueError(
                        "MiniCPM-o talker config selects layer_norm normalization, "
                        "which this loader does not implement"
                    )
                else:
                    continue
            else:
                pass
            parameter = direct_params.get(stripped)
            assert (
                parameter is not None
            ), f"Unexpected MiniCPM-o tts checkpoint weight {name!r}"
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            loader(parameter, tensor)
            loaded.add(stripped)

        self.llama.load_weights(backbone_weights)
        loaded.update(f"llama.{name}" for name, _ in backbone_weights)

        if head_g is None or head_v is None:
            raise ValueError(
                "MiniCPM-o checkpoint is missing weight-norm talker head "
                "parameters (tts.head_code.0.parametrizations.weight.*)"
            )
        else:
            pass
        restored = torch._weight_norm(
            head_v, head_g, dim=0
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.head_code.weight.data.copy_(
            restored.to(
                device=self.head_code.weight.device,
                dtype=self.head_code.weight.dtype,
            )
        )
        loaded.add("head_code.weight")
        return loaded


EntryClass = MiniCPMOTalkerForCausalLM

__all__ = ["MiniCPMOTalkerForCausalLM", "EntryClass"]
