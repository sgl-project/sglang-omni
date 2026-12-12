# SPDX-License-Identifier: Apache-2.0
"""Native Ling V3 thinker with audio-conditioned prefill."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from transformers import PretrainedConfig

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.types import SchedulerRequest


def hold_short_convolutions_in_activation_dtype(model: torch.nn.Module) -> None:
    """Rebuild every linear-attention short convolution in the activation dtype.

    The CPU convolution kernels dispatch over reduced floating types alone and
    require the weight to carry the activation dtype, while the linear-attention
    layer allocates this weight as float32 for the accelerator kernels. The
    checkpoint stores it in the activation dtype, so the rebuilt weight holds
    every value the checkpoint does.
    """
    activation_dtype = torch.get_default_dtype()
    for module in model.modules():
        convolution = getattr(module, "qkv_conv1d", None)
        attention = getattr(module, "attn", None)
        if convolution is None or not isinstance(attention, RadixLinearAttention):
            continue
        else:
            pass
        weight = convolution.weight
        if weight.dtype == activation_dtype:
            continue
        else:
            pass
        rebuilt = torch.nn.Parameter(
            weight.data.to(activation_dtype), requires_grad=False
        )
        # Carries the weight loader and the shard dimensions the loader reads.
        rebuilt.__dict__ = weight.__dict__
        convolution.weight = rebuilt
        attention.refresh_conv_weights(rebuilt)


class Ming3AudioThinker(BailingMoeV3ForCausalLM):
    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        if current_platform.is_cpu():
            hold_short_convolutions_in_activation_dtype(self)
        else:
            pass

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        omni_prefill_rids: list[str] | None = None,
    ) -> LogitsProcessorOutput | PPProxyTensors:
        """Adapt prefill embeddings; omni_prefill_rids belongs to Omni's interface."""
        return super().forward(
            input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
        )

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture the output of each named layer, which the DSpark hook already does here."""
        self.set_dspark_layers_to_capture(layer_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            (name, weight)
            for name, weight in weights
            if name.startswith(
                ("model.layers.", "model.word_embeddings.", "model.norm.", "lm_head.")
            )
        )


class Ming3AudioMTP(BailingMoeForCausalLMNextN):
    """Ling V3 MTP with the thinker's audio-conditioned prompt embeddings."""

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        input_embeddings = forward_batch.mm_input_embeds
        if (
            input_embeddings is not None
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            # note (YzXiao): Draft prefill shifts prompt embeddings left, leaving each request's new tail token unfilled.
            last_token_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeddings[last_token_indices] = self.model.word_embeddings(
                input_ids[last_token_indices]
            )
        else:
            pass
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds=input_embeddings
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )


class Ming3AudioModelRunner(ModelRunner):
    speculative_ignores_request_seed = True
    supports_speculative_async_decode = True

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        embeddings = self.model.get_input_embeddings()(forward_batch.input_ids)
        offset = 0
        for request, length, prefix_length in zip(
            requests,
            forward_batch.extend_seq_lens_cpu,
            forward_batch.extend_prefix_lens_cpu,
            strict=True,
        ):
            conditioning = request.data.model_inputs
            positions = conditioning["audio_positions"]
            selected = (positions >= prefix_length) & (
                positions < prefix_length + length
            )
            rows = positions[selected].to(embeddings.device) - prefix_length + offset
            audio_embeddings = conditioning["audio_embeddings"]
            embeddings[rows] = audio_embeddings[selected].to(embeddings)
            offset += length
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=embeddings)
        )
