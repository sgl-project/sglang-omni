# SPDX-License-Identifier: Apache-2.0

"""Fun-CosyVoice3 LLM backbone for sglang-omni."""

from __future__ import annotations

import os
from collections.abc import Iterable

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from sglang.srt.runtime_context import get_exec, get_model
from torch import nn
from transformers import Qwen2Config

from sglang_omni.platforms import current_platform
from sglang_omni.sampling.sampler_compile import (
    SamplerCompileForms,
    compile_sampler_functions,
)

VOCAB_SIZE = 6561
TOTAL_VOCAB_SIZE = VOCAB_SIZE + 200

SOS_ID = VOCAB_SIZE + 0
EOS_ID = VOCAB_SIZE + 1
TASK_ID = VOCAB_SIZE + 2
FILL_ID = VOCAB_SIZE + 3

CONTROL_TOKEN_IDS: tuple[int, ...] = tuple(range(VOCAB_SIZE, TOTAL_VOCAB_SIZE))


class FunCosyVoice3SGLangModel(Qwen2ForCausalLM):

    def __init__(
        self,
        config: Qwen2Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix)
        self.text_embed_tokens = self.model.embed_tokens
        self.speech_embedding = nn.Embedding(TOTAL_VOCAB_SIZE, config.hidden_size)
        self.llm_decoder = nn.Linear(config.hidden_size, TOTAL_VOCAB_SIZE, bias=False)
        self.cached_params_dict = dict(self.named_parameters())

    @property
    def vocab_size(self) -> int:
        return TOTAL_VOCAB_SIZE

    @vocab_size.setter
    def vocab_size(self, value: int) -> None:
        pass

    def get_input_embeddings(self) -> nn.Embedding:
        return self.speech_embedding

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture the residual stream after each named layer for a DSpark draft."""
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = [layer_id + 1 for layer_id in layer_ids]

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
        fwd_mode = forward_batch.forward_mode
        # Decode and speculative verify feed sampled speech ids; prefill feeds embeds.
        if fwd_mode.is_decode() or fwd_mode.is_target_verify():
            input_embeds = self.speech_embedding(input_ids)
        else:
            pass

        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if self.capture_aux_hidden_states:
            hidden_states, auxiliary_hidden_states = hidden_states
            captured_hidden_states = torch.cat(auxiliary_hidden_states, dim=-1)
        else:
            captured_hidden_states = None

        if fwd_mode.is_extend() and not fwd_mode.is_target_verify():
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

        if current_platform.is_cuda() or current_platform.is_rocm():
            # note (ratish): the sampler applies the temperature and the softmax in place
            # in the logits' dtype, so the head writes float32 logits.
            logits = torch.mm(
                hidden_states, self.llm_decoder.weight.T, out_dtype=torch.float32
            )
        else:
            logits = self.llm_decoder(hidden_states)
        return LogitsProcessorOutput(
            next_token_logits=logits,
            hidden_states=(
                hidden_states
                if captured_hidden_states is None
                else captured_hidden_states
            ),
        )

    def precompile_kernels_after_loading(self) -> None:
        """Compile the repetition penalty every default request applies, on the float32
        logits forward writes, and load FlashInfer's sampling module when it draws the
        unseeded requests."""
        compile_sampler_functions(
            SamplerCompileForms(
                device=self.llm_decoder.weight.device,
                vocab_size=TOTAL_VOCAB_SIZE,
                penalized_logits_dtype=torch.float32,
                should_load_flashinfer_sampling=(
                    get_exec().kernel.sampling_backend == "flashinfer"
                ),
            )
        )

    @property
    def weight_update_blocked_reason(self) -> str | None:
        if current_platform.is_cpu():
            return "Fun-CosyVoice3 weight updates are disabled on CPU because AMX packs the backbone after the load and cannot restore it; restart the worker with new weights"
        else:
            return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        if current_platform.is_cpu():
            # AMX packs the backbone right after this load and cannot unpack it, so the fine-tuned weights load with it.
            llm_pt_path = os.path.join(
                os.path.dirname(get_model().model_path), "llm.pt"
            )
            state_dict = torch.load(llm_pt_path, map_location="cpu", weights_only=True)
            weights = [*weights, *state_dict.items()]
        else:
            pass
        backbone_weights = []

        for name, loaded_weight in weights:
            # note: Qwen2 backbone inside CosyVoice3LM uses llm.model.model.* prefix
            backbone_prefix = "llm.model.model."
            if name.startswith(backbone_prefix):
                backbone_weights.append(
                    ("model." + name[len(backbone_prefix) :], loaded_weight)
                )
                continue
            else:
                pass

            # note: skip Qwen2 text lm_head — CosyVoice3 uses llm_decoder instead
            if name == "llm.model.lm_head.weight":
                continue
            else:
                pass

            if name in (
                "speech_embedding.weight",
                "llm_decoder.weight",
                "llm_decoder.bias",
            ):
                param = self.cached_params_dict.get(name)
                if param is not None:
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, loaded_weight)
                else:
                    pass
                continue
            else:
                pass

            # note (PoTaTo): pass through HF safetensors keys (model.*) to Qwen2 backbone
            backbone_weights.append((name, loaded_weight))

        if backbone_weights:
            super().load_weights(backbone_weights)
        else:
            pass


EntryClass = FunCosyVoice3SGLangModel
