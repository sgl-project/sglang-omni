# SPDX-License-Identifier: Apache-2.0
"""Index-Echo on SGLang: Qwen3-Omni AuT, audio connector and Qwen3.5 decoder."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeAudioEncoderConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.mm_utils import prepare_mm_inputs
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from sglang.srt.runtime_context import get_model
from torch import nn
from transformers import PretrainedConfig

from sglang_omni.models.index_translate.audio import build_connector
from sglang_omni.models.index_translate.constants import ECHO_ARCH

logger = logging.getLogger(__name__)


def model_directory(config: PretrainedConfig) -> Path:
    """Find the checkpoint view directory that holds audio_config.json."""
    candidates = [str(getattr(config, "name_or_path", "") or "")]
    try:
        candidates.append(get_model().model_path)
    except ValueError:
        pass
    for candidate in candidates:
        if candidate and (Path(candidate) / "audio_config.json").is_file():
            return Path(candidate)
        else:
            pass
    raise FileNotFoundError(
        "Index-Echo needs audio_config.json next to the model config; "
        f"looked in {candidates}"
    )


class IndexEchoForConditionalGeneration(Qwen3_5ForCausalLM):
    """Multimodal Echo model: audio tower, connector and Qwen3.5 decoder."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix)
        checkpoint_directory = model_directory(config)
        audio_config_data = json.loads(
            (checkpoint_directory / "audio_config.json").read_text(encoding="utf-8")
        )
        audio_config_data = {**audio_config_data, "attn_implementation": "eager"}
        self.audio_tower = Qwen3OmniMoeAudioEncoder(
            Qwen3OmniMoeAudioEncoderConfig(**audio_config_data)
        )
        self.connector = build_connector(checkpoint_directory / "connector.safetensors")

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        device = self.audio_tower.conv2d1.weight.device
        tower_dtype = self.audio_tower.conv2d1.weight.dtype
        connector_dtype = next(self.connector.parameters()).dtype
        outputs: list[torch.Tensor] = []
        for item in items:
            mel = item.feature
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            else:
                pass
            if isinstance(mel, torch.Tensor):
                mel = mel.to(device=device, dtype=tower_dtype)
            else:
                raise ValueError("Index-Echo audio item has no mel feature tensor")
            feature_lens = torch.tensor(
                [mel.shape[-1]], device=device, dtype=torch.long
            )
            encoded = self.audio_tower(mel, feature_lens=feature_lens).last_hidden_state
            outputs.append(self.connector(encoded.to(connector_dtype)))
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: object,
    ) -> torch.Tensor | PPProxyTensors:
        del kwargs
        input_embeddings = prepare_mm_inputs(
            input_ids,
            forward_batch,
            self,
            {},
            data_embedding_funcs={Modality.AUDIO: self.get_audio_feature},
        )
        return super().forward(input_ids, positions, forward_batch, input_embeddings)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        audio_params = dict(self.audio_tower.named_parameters())
        connector_params = dict(self.connector.named_parameters())
        audio_loaded: set[str] = set()
        connector_loaded: set[str] = set()

        def load_audio(name: str, tensor: torch.Tensor) -> bool:
            mapped = name.removeprefix("audio_tower.")
            shard: str | None = None
            for projection in ("q", "k", "v"):
                if f".{projection}_proj." in mapped:
                    mapped = mapped.replace(f".{projection}_proj.", ".qkv_proj.")
                    shard = projection
                    break
                else:
                    pass
            if ".out_proj." in mapped:
                mapped = mapped.replace(".out_proj.", ".proj.")
            else:
                pass
            parameter = audio_params.get(mapped)
            if parameter is None:
                return False
            else:
                pass
            if shard is not None:
                parameter.weight_loader(parameter, tensor, shard)
            else:
                default_weight_loader(parameter, tensor)
            audio_loaded.add(mapped)
            return True

        def load_connector(name: str, tensor: torch.Tensor) -> bool:
            parameter = connector_params.get(name)
            if parameter is None:
                return False
            else:
                pass
            default_weight_loader(parameter, tensor)
            connector_loaded.add(name)
            return True

        def language_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if name in connector_params:
                    load_connector(name, tensor)
                    continue
                elif name == "lm_head.weight" or name.startswith("model."):
                    if name.startswith("model.language_model."):
                        name = name.replace("model.language_model.", "model.", 1)
                    elif name.startswith("model.visual.") or name.startswith(
                        "model.mtp."
                    ):
                        continue
                    else:
                        pass
                    yield name, tensor
                    continue
                elif name.startswith("mtp."):
                    continue
                elif load_audio(name, tensor):
                    continue
                else:
                    logger.warning(f"Index-Echo: dropping unknown weight {name}")

        loaded = super().load_weights(language_weights())
        loaded |= audio_loaded
        loaded |= {f"connector.{name}" for name in connector_loaded}

        missing_audio = set(audio_params) - audio_loaded
        if missing_audio:
            raise ValueError(
                f"Index-Echo: missing {len(missing_audio)} audio-tower weights, "
                f"e.g. {sorted(missing_audio)[:5]}"
            )
        else:
            pass
        missing_connector = set(connector_params) - connector_loaded
        if missing_connector:
            raise ValueError(
                f"Index-Echo: missing connector weights: {sorted(missing_connector)}"
            )
        else:
            pass
        return loaded


__all__ = ["ECHO_ARCH", "IndexEchoForConditionalGeneration", "model_directory"]
