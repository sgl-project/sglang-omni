# SPDX-License-Identifier: Apache-2.0
"""VibeVoice audio encoders and SGLang Qwen2 decoder."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import general_mm_embed_routine
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from torch import nn
from transformers import AutoModel, VibeVoiceAsrConfig
from transformers.models.vibevoice_asr.modeling_vibevoice_asr import (
    VibeVoiceAsrModel,
    VibeVoiceAsrMultiModalProjector,
    VibeVoiceAsrPreTrainedModel,
)


class VibeVoiceAsrForConditionalGeneration(nn.Module):
    def __init__(
        self,
        config: VibeVoiceAsrConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.audio = VibeVoiceAudioEncoder(config)
        self.language_model = Qwen2ForCausalLM(
            config.text_config,
            quant_config,
            prefix=add_prefix("language_model", prefix),
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        embeddings = []
        for item in items:
            waveform = item.feature.to(device=self.audio.device, dtype=self.audio.dtype)
            encoded = self.audio.get_audio_features(waveform).pooler_output
            embeddings.append(encoded.reshape(-1, self.config.text_config.hidden_size))
        return torch.cat(embeddings, dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        return general_mm_embed_routine(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            multimodal_model=self,
            language_model=self.language_model,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        audio_parameters = dict(self.audio.named_parameters())

        def text_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if name.startswith("language_model."):
                    yield name.removeprefix("language_model."), tensor
                else:
                    default_weight_loader(audio_parameters[name], tensor)

        self.language_model.load_weights(text_weights())


class VibeVoiceAudioEncoder(VibeVoiceAsrModel):
    """Keep the checkpoint's two causal encoders without allocating a second decoder."""

    def __init__(self, config: VibeVoiceAsrConfig) -> None:
        VibeVoiceAsrPreTrainedModel.__init__(self, config)
        self.acoustic_tokenizer_encoder = AutoModel.from_config(
            config.acoustic_tokenizer_encoder_config
        )
        self.semantic_tokenizer_encoder = AutoModel.from_config(
            config.semantic_tokenizer_encoder_config
        )
        self.multi_modal_projector = VibeVoiceAsrMultiModalProjector(config)
