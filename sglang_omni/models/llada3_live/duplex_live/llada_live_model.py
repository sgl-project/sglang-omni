"""Select the language backbone from the unmodified multimodal LLaDA-Live checkpoint."""

from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from sglang.srt.models.registry import ModelRegistry
from transformers import AutoConfig

from sglang_omni.model_runner.sglang_model_runner import filter_weights_by_prefix
from sglang_omni.models.llada3_live.sglang_ext.configs.llada_live import (
    LLaDA3LiveConfig,
)


class LLaDA3LiveTextModel(BailingMoeV3ForCausalLM):
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
        omni_prefill_rids=None,
    ):
        return super().forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def load_weights(self, weights, is_nextn=False):
        loaded = super().load_weights(
            filter_weights_by_prefix(weights, "thinker.language_model."),
            is_nextn=is_nextn,
        )
        if not loaded:
            raise ValueError("No language_model weights in the LLaDA-Live checkpoint")
        else:
            pass
        return loaded


def register_llada_live_backbone():
    # ModelConfig keeps the recognized Bailing architecture for hybrid cache
    # selection. This registry is private to the LLaDA-Live stage's OS process.
    ModelRegistry.models["BailingMoeV3ForCausalLM"] = LLaDA3LiveTextModel
    AutoConfig.register(LLaDA3LiveConfig.model_type, LLaDA3LiveConfig, exist_ok=True)
