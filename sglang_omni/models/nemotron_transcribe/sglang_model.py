# SPDX-License-Identifier: Apache-2.0
"""Native perception embeddings and the SGLang NemotronH language decoder."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator

import torch
import torch.nn as nn
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    prepare_mm_inputs,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.nemotron_h import NemotronHForCausalLM
from sglang.srt.multimodal.modality import Modality

from sglang_omni.models.nemotron_transcribe.checkpoint_contract import (
    classify_checkpoint_name,
)
from sglang_omni.models.nemotron_transcribe.cpu_moe import use_cpu_experts
from sglang_omni.models.nemotron_transcribe.decoder_weights import (
    checkpoint_to_language_model_weights,
)
from sglang_omni.models.nemotron_transcribe.hf_config import NemotronTranscribeConfig
from sglang_omni.models.nemotron_transcribe.perception import (
    AudioPerception,
    build_audio_perception,
    load_perception_weights,
)
from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)

PERCEPTION_DTYPE = torch.bfloat16


def build_perception(config: NemotronTranscribeConfig) -> AudioPerception:
    """Build the native perception module from the checkpoint config sections."""
    if not config.pe_encoder_config:
        raise ValueError("Nemotron Transcribe checkpoint has no pe_encoder_config")
    else:
        pass
    return build_audio_perception(config.perception, config.pe_encoder_config)


class NemotronTranscribeForConditionalGeneration(nn.Module):
    # note (yhayaran): SGLang reads these from the top-level class to find each ModelOpt layer's format.
    packed_modules_mapping = dict(NemotronHForCausalLM.packed_modules_mapping)
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_prefix={"backbone.": "language_model.model."}
    )

    def __init__(
        self,
        config: NemotronTranscribeConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.audio_token_id = int(config.audio_token_id)
        self.perception = build_perception(config)
        self.language_model = NemotronHForCausalLM(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
        )
        if current_platform.is_cpu():
            # SGLang 1.0.0 cannot route or run this decoder's experts on CPU.
            use_cpu_experts(self.language_model)
        else:
            pass
        self.pattern = MultiModalityDataPaddingPatternMultimodalTokens()
        self.encoder_max_batch_size: int | None = None

    @property
    def pp_group(self) -> GroupCoordinator:
        return self.language_model.pp_group

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.language_model.get_embed_and_head()

    def set_embed_and_head(self, embed: torch.Tensor, head: torch.Tensor) -> None:
        self.language_model.set_embed_and_head(embed, head)

    def precompile_kernels_after_loading(self) -> None:
        self.language_model.precompile_kernels_after_loading()

    def prepare_before_cuda_graph_capture(self, model_runner: ModelRunner) -> None:
        self.language_model.prepare_before_cuda_graph_capture(model_runner)

    def pad_input_ids(
        self, input_ids: list[int], mm_inputs: MultimodalInputs
    ) -> list[int]:
        return self.pattern.pad_input_tokens(input_ids, mm_inputs)

    @torch.no_grad()
    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        """Encode audio items in bounded batches; output follows item order."""
        assert self.encoder_max_batch_size is not None
        outputs = []
        for start in range(0, len(items), self.encoder_max_batch_size):
            outputs.extend(
                self.encode_audio_batch(
                    items[start : start + self.encoder_max_batch_size]
                )
            )
        return torch.cat(outputs, dim=0)

    def encode_audio_batch(self, items: list[MultimodalDataItem]) -> list[torch.Tensor]:
        device = next(self.perception.parameters()).device
        waves = [
            torch.as_tensor(item.feature).reshape(-1).to(device, torch.float32)
            for item in items
        ]
        lengths = torch.tensor([w.numel() for w in waves], device=device)
        batch = torch.zeros(
            len(waves), max(wave.numel() for wave in waves), device=device
        )
        for i, wave in enumerate(waves):
            batch[i, : wave.numel()] = wave

        embs, emb_lens = self.perception(
            input_signal=batch, input_signal_length=lengths
        )

        outputs = []
        for i, item in enumerate(items):
            expected = int(item.model_specific_data["num_audio_tokens"])
            emb = embs[i, : int(emb_lens[i])].to(PERCEPTION_DTYPE)
            if emb.shape[0] != expected:
                raise RuntimeError(
                    f"Audio encoder produced {emb.shape[0]} embeddings for {expected} placeholders"
                )
            else:
                pass
            outputs.append(emb)
        return outputs

    def compose_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        language_model_kwargs: dict[str, object],
    ) -> torch.Tensor:
        # note (yhayaran): get_audio_feature runs here only when the pre-LM encoder is disabled.
        return prepare_mm_inputs(
            input_ids,
            forward_batch,
            self.language_model,
            language_model_kwargs,
            data_embedding_funcs={Modality.AUDIO: self.get_audio_feature},
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        kwargs.pop("omni_prefill_rids", None)
        kwargs.pop("input_embeds_are_projected", None)
        kwargs["positions"] = positions
        if input_embeds is None:
            input_embeds = self.compose_input_embeds(input_ids, forward_batch, kwargs)
        else:
            pass
        return self.language_model(
            input_ids=None,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        perception_weights: dict[str, torch.Tensor] = {}

        def language_model_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                kind, parameter_name = classify_checkpoint_name(name)
                if kind == "perception":
                    perception_weights[parameter_name] = tensor
                elif kind == "skip":
                    continue
                else:
                    yield name, tensor

        self.language_model.load_weights(
            checkpoint_to_language_model_weights(language_model_weights())
        )

        load_perception_weights(self.perception, perception_weights, PERCEPTION_DTYPE)
        logger.info(f"Loaded {len(perception_weights)} perception tensors")


EntryClass = NemotronTranscribeForConditionalGeneration
