# SPDX-License-Identifier: Apache-2.0
"""Vision-only component for Index-Translate-Omni."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TypedDict

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeVisionConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel

from sglang_omni.models.index_translate.checkpoint_omni import (
    prepare_split_views,
    read_json_object,
)
from sglang_omni.models.weight_loader import load_module, resolve_dtype
from sglang_omni.utils import instantiate_module

VISUAL_PREFIXES = ("model.visual.", "visual.")


class ImageEncoderResult(TypedDict, total=False):
    image_embeds: torch.Tensor
    image_grid_thw: torch.Tensor


def build_vision_config(config_data: dict[str, object]) -> PretrainedConfig:
    model_type = config_data.get("model_type")
    if model_type == "qwen3_5_moe_vision":
        return Qwen3_5MoeVisionConfig(**config_data)
    else:
        return Qwen3_5VisionConfig(**config_data)


class IndexOmniImageEncoder(nn.Module):
    """Qwen3.5-VL vision tower loaded from its own view."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = torch.float32,
    ) -> None:
        super().__init__()
        torch_dtype = resolve_dtype(torch.float32 if dtype is None else dtype)
        views = prepare_split_views(model_path)
        config_data = read_json_object(views.vision / "config.json")
        vision_config = build_vision_config(config_data)
        if getattr(vision_config, "deepstack_visual_indexes", None):
            raise ValueError(
                "Index-Omni split image encoder does not support deepstack vision layers"
            )
        else:
            pass
        if vision_config.model_type == "qwen3_5_moe_vision":
            vision_class = Qwen3_5MoeVisionModel
        else:
            vision_class = Qwen3_5VisionModel
        visual = instantiate_module(vision_class, vision_config)
        self.visual = load_module(
            visual,
            str(views.vision),
            prefix=VISUAL_PREFIXES,
            dtype=torch_dtype,
            device=device,
            strict=True,
        )
        self.spatial_merge_size = int(vision_config.spatial_merge_size)
        self.out_hidden_size = int(vision_config.out_hidden_size)

    def forward(
        self,
        *,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> ImageEncoderResult:
        pixel_values = pixel_values.to(
            device=self.visual.device, dtype=self.visual.dtype
        )
        image_grid_thw = image_grid_thw.to(
            device=self.visual.device,
            dtype=torch.long,
        )
        if self.visual.device.type == "cuda":
            autocast_context = torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            autocast_context = nullcontext()
        with autocast_context:
            outputs = self.visual(pixel_values, grid_thw=image_grid_thw)
        if isinstance(outputs, tuple):
            image_embeds = outputs[0]
        else:
            image_embeds = outputs.pooler_output
        return {"image_embeds": image_embeds, "image_grid_thw": image_grid_thw}


__all__ = ["ImageEncoderResult", "IndexOmniImageEncoder", "build_vision_config"]
