# SPDX-License-Identifier: Apache-2.0
"""Run the MiniCPM-o text backbone on SGLang's Qwen3 model."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
import torch.nn as nn
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_5 import Qwen3_5MoeForCausalLM
from sglang.srt.runtime_context import (
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
)
from transformers import PretrainedConfig

from sglang_omni.models.minicpm_o.hf_config import (
    derive_text_config,
    is_qwen3_5_moe_backbone,
    text_config_dict,
)

# note (0xtoward): rows kept for the talker: every running request's verify block, or one prefill chunk.
SPECULATIVE_HIDDEN_ROWS = 8192

NON_TEXT_PREFIXES = (
    "vpm.",
    "resampler.",
    "apm.",
    "audio_projection_layer.",
    "tts.",
)


class MiniCPMOThinkerForCausalLM(nn.Module):
    """MiniCPM-o text backbone without the multimodal towers."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.root_config = config
        self.hybrid_backbone = is_qwen3_5_moe_backbone(config)
        # note (0xtoward): The 5.5 hybrid backbone consumes 3D canvas MRoPE; the dense 4.5
        # backbone keeps linear positions.
        self.is_mrope_enabled = self.hybrid_backbone
        if self.hybrid_backbone:
            self.config = Qwen3_5MoeTextConfig(**text_config_dict(config))
            self.language_model = Qwen3_5MoeForCausalLM(
                self.config,
                quant_config,
                prefix=prefix,
            )
            self.language_model.is_mrope_enabled = self.is_mrope_enabled
            # note (MayDomine): The hybrid backbone returns hidden states and owns no
            # logits processor, so the wrapper runs one to match the dense path.
            self.logits_processor = LogitsProcessor(self.config)
            if getattr(self.language_model, "lm_head", None) is None:
                if get_parallel().pp_group.is_last_rank:
                    # note (MayDomine): The hybrid backbone builds no output head, while this
                    # checkpoint ties nothing and carries a real lm_head tensor of its own.
                    self.language_model.lm_head = ParallelLMHead(
                        self.config.vocab_size,
                        self.config.hidden_size,
                        quant_config=quant_config,
                        org_num_embeddings=self.config.vocab_size,
                        prefix=add_prefix("lm_head", prefix),
                    )
                else:
                    self.language_model.lm_head = None
            else:
                pass
        else:
            self.config = derive_text_config(config)
            self.language_model = Qwen3ForCausalLM(
                self.config,
                quant_config,
                prefix=prefix,
            )
        self.speculative_hidden_rows: torch.Tensor | None = None
        self.prefill_hidden_rows: torch.Tensor | None = None
        self.capture_hidden_for_talker: bool = False

    @property
    def thinker(self) -> "MiniCPMOThinkerForCausalLM":
        # note (MayDomine): the shared thinker runner expects this backbone view.
        return self

    @property
    def model(self) -> nn.Module:
        if self.hybrid_backbone:
            # note (MayDomine): The hybrid backbone holds its blocks directly and has no
            # model submodule to unwrap.
            return self.language_model
        else:
            pass
        return self.language_model.model

    @property
    def lm_head(self) -> nn.Module | None:
        return getattr(self.language_model, "lm_head", None)

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.language_model.get_embed_and_head()

    def keep_speculative_hidden_rows(
        self,
        module: nn.Module,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> None:
        """Keep every verify row and every prefill row in fixed buffers."""
        forward_batch = args[2] if len(args) > 2 else kwargs["forward_batch"]
        hidden = output[0] if isinstance(output, tuple) else output
        forward_mode = forward_batch.forward_mode
        if forward_mode.is_target_verify():
            self.speculative_hidden_rows[: hidden.shape[0]].copy_(hidden)
        elif forward_mode.is_extend():
            self.prefill_hidden_rows[: hidden.shape[0]].copy_(hidden)
        else:
            pass

    def set_eagle3_layers_to_capture(self, layer_ids: list[int] | None = None) -> None:
        self.language_model.set_eagle3_layers_to_capture(layer_ids)
        self.keep_hidden_rows_for_talker()

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if self.hybrid_backbone:
            # note (Shichang Liao): The bare Qwen3.5 stack captures layer inputs, while the draft names layer outputs.
            last_layer = len(self.language_model.layers) - 1
            if layer_ids != sorted(set(layer_ids)) or not all(
                0 <= layer_id < last_layer for layer_id in layer_ids
            ):
                raise ValueError(
                    f"Draft target layer IDs must be strictly increasing in [0, {last_layer}), got {layer_ids}"
                )
            else:
                self.language_model.set_dflash_layers_to_capture(
                    [layer_id + 1 for layer_id in layer_ids]
                )
        else:
            self.language_model.set_dflash_layers_to_capture(layer_ids)
        self.keep_hidden_rows_for_talker()

    def keep_hidden_rows_for_talker(self) -> None:
        # A draft setting its capture layers twice must not add a second hook.
        if (
            not self.capture_hidden_for_talker
            or self.speculative_hidden_rows is not None
        ):
            return
        else:
            pass
        # note (0xtoward): captured verify and prefill graphs rewrite these fixed buffers on replay.
        head = self.lm_head
        if head is None:
            return
        else:
            pass
        weight = head.weight
        self.speculative_hidden_rows = torch.empty(
            SPECULATIVE_HIDDEN_ROWS,
            self.config.hidden_size,
            dtype=weight.dtype,
            device=weight.device,
        )
        prefill_rows = (
            max_prefill_buffer_tokens()
            or get_schedule().max_prefill_tokens
            or SPECULATIVE_HIDDEN_ROWS
        )
        self.prefill_hidden_rows = torch.empty(
            max(SPECULATIVE_HIDDEN_ROWS, prefill_rows),
            self.config.hidden_size,
            dtype=weight.dtype,
            device=weight.device,
        )
        self.model.register_forward_hook(
            self.keep_speculative_hidden_rows, with_kwargs=True
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        # note (Junnan Li): Request ids are part of the prefill interface; text-only prefill ignores them.
        if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        else:
            pass
        hidden_states = self.language_model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )
        if self.hybrid_backbone:
            if isinstance(hidden_states, tuple):
                hidden_states, aux_hidden_states = hidden_states
            else:
                aux_hidden_states = None
            # note (MayDomine): A pipeline-parallel partial return is already the
            # engine's own output shape, so only a local hidden state is processed.
            if not isinstance(hidden_states, torch.Tensor):
                return hidden_states
            else:
                pass
            return self.logits_processor(
                input_ids,
                hidden_states,
                self.language_model.lm_head,
                forward_batch,
                aux_hidden_states,
            )
        else:
            pass
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        def _text_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if name.startswith(NON_TEXT_PREFIXES):
                    continue
                else:
                    pass
                if name.startswith("llm."):
                    name = name[len("llm.") :]
                else:
                    continue
                if self.hybrid_backbone and name.startswith("model."):
                    # note (MayDomine): The hybrid backbone holds its blocks directly, so the
                    # checkpoint's model. prefix has no owner in that module.
                    name = name[len("model.") :]
                else:
                    pass
                yield name, loaded_weight

        self.language_model.load_weights(_text_weights())


EntryClass = MiniCPMOThinkerForCausalLM
