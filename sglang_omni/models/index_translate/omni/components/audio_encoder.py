# SPDX-License-Identifier: Apache-2.0
"""Audio tower plus connector component for Index-Translate-Omni."""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn as nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)

from sglang_omni.models.index_translate.audio import build_connector_from_state_dict
from sglang_omni.models.index_translate.checkpoint_omni import (
    prepare_split_views,
    read_json_object,
)
from sglang_omni.models.weight_loader import (
    load_module,
    load_weights_by_prefix,
    resolve_dtype,
)
from sglang_omni.utils import instantiate_module

AUDIO_TOWER_PREFIX = "audio_model."
CONNECTOR_PREFIX = "connector."


class AudioEncoderResult(TypedDict, total=False):
    audio_embeds: torch.Tensor
    audio_feature_lengths: torch.Tensor


def build_audio_config(
    config_data: dict[str, object]
) -> Qwen3OmniMoeAudioEncoderConfig:
    return Qwen3OmniMoeAudioEncoderConfig(**config_data)


class IndexOmniAudioEncoder(nn.Module):
    """AuT encoder and audio connector loaded from the audio component view."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
    ) -> None:
        super().__init__()
        torch_dtype = resolve_dtype(dtype)
        views = prepare_split_views(model_path)
        config_data = read_json_object(views.audio / "config.json")
        audio_config = build_audio_config(config_data)
        tower = instantiate_module(Qwen3OmniMoeAudioEncoder, audio_config)
        self.audio_tower = load_module(
            tower,
            str(views.audio),
            prefix=AUDIO_TOWER_PREFIX,
            dtype=torch_dtype,
            device=device,
            strict=True,
        )
        connector_state = load_weights_by_prefix(
            str(views.audio),
            prefix=CONNECTOR_PREFIX,
            local_files_only=True,
        )
        self.connector = build_connector_from_state_dict(connector_state)
        self.connector = self.connector.to(device=device, dtype=torch_dtype)
        self.connector.eval()

    def forward(
        self,
        *,
        input_features: torch.Tensor,
        feature_attention_mask: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
    ) -> AudioEncoderResult:
        if input_features.dim() == 3:
            if input_features.shape[0] != 1:
                raise ValueError(
                    "Index-Omni audio encoder handles one clip per forward call"
                )
            else:
                features = input_features[0]
        else:
            features = input_features
        lengths = audio_feature_lengths
        if lengths is None:
            if feature_attention_mask is None:
                lengths = torch.tensor([features.shape[-1]], dtype=torch.long)
            elif feature_attention_mask.dim() == 2:
                lengths = feature_attention_mask.to(dtype=torch.long).sum(dim=1)
            elif feature_attention_mask.dim() == 1:
                lengths = feature_attention_mask.to(dtype=torch.long).sum().view(1)
            else:
                raise ValueError(
                    "audio feature_attention_mask must be one or two dimensional"
                )
        else:
            pass
        device = self.audio_tower.conv2d1.weight.device
        tower_dtype = self.audio_tower.conv2d1.weight.dtype
        features = features.to(device=device, dtype=tower_dtype)
        lengths = lengths.to(device=device, dtype=torch.long)
        with torch.no_grad():
            encoded = self.audio_tower(features, feature_lens=lengths).last_hidden_state
            connector_parameter = next(self.connector.parameters())
            audio_embeds = self.connector(
                encoded.to(
                    device=connector_parameter.device,
                    dtype=connector_parameter.dtype,
                )
            )
        return {"audio_embeds": audio_embeds}


__all__ = ["AudioEncoderResult", "IndexOmniAudioEncoder", "build_audio_config"]
