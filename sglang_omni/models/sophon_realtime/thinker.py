# SPDX-License-Identifier: Apache-2.0
"""DuplexJev thinker of Sophon-Realtime: speech in, reply text out.

The audio tower is the Qwen3-ASR encoder read after ln_post, the projector stacks two encoder frames before RMSNorm, linear, SwiGLU, RMSNorm and linear (Ultravox layout and weight names), and the language model is Qwen3, or the hybrid Qwen3.5 of Sophon-Realtime v2.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig
from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeAudioEncoderConfig
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    safetensors_weights_iterator,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
from sglang.srt.multimodal.modality import Modality
from torch import nn

from sglang_omni.models.sophon_realtime.hf_config import (
    DuplexJevConfig,
    SophonAudioEncoderConfig,
)
from sglang_omni.models.sophon_realtime.processing import encoder_output_lengths

PROJECTOR_NORM_EPSILON = 1e-6
LANGUAGE_MODEL_PREFIX = "language_model."
AUDIO_TOWER_PREFIX = "audio_tower."
PROJECTOR_PREFIX = "multi_modal_projector."
VISION_PREFIX = "model.visual."
STACKED_ATTENTION_WEIGHTS = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
)


class NoProjection(nn.Module):
    """The encoder's proj1 and proj2, which DuplexJev reads past; called as layer(hidden_states)[0]."""

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        return hidden_states, None


def audio_encoder_config(
    audio_config: SophonAudioEncoderConfig,
) -> Qwen3OmniMoeAudioEncoderConfig:
    values = {
        name: value
        for name, value in audio_config.to_dict().items()
        if name not in ("model_type", "architectures")
    }
    return Qwen3OmniMoeAudioEncoderConfig(**{**values, "attn_implementation": "eager"})


class DuplexJevAudioTower(Qwen3OmniMoeAudioEncoder):
    def __init__(self, config: Qwen3OmniMoeAudioEncoderConfig) -> None:
        super().__init__(config)
        self.proj1 = NoProjection()
        self.act = nn.Identity()
        self.proj2 = NoProjection()


class SwiGLU(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values, gate = hidden_states.chunk(2, dim=-1)
        return F.silu(gate) * values


class DuplexJevProjector(nn.Module):
    def __init__(
        self,
        config: DuplexJevConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        if config.projector_act != "swiglu":
            raise ValueError(f"unsupported projector_act {config.projector_act!r}")
        else:
            pass
        self.stack_factor = config.stack_factor
        input_size = config.audio_config.d_model * self.stack_factor
        output_size = config.text_config.hidden_size
        self.ln_pre = RMSNorm(input_size, eps=PROJECTOR_NORM_EPSILON)
        self.linear_1 = ReplicatedLinear(
            input_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("linear_1", prefix),
        )
        self.act = SwiGLU()
        gated_size = config.hidden_size // 2
        self.linear_2 = ReplicatedLinear(
            gated_size,
            output_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("linear_2", prefix),
        )
        if config.projector_ln_mid:
            self.ln_mid: RMSNorm | nn.Identity = RMSNorm(
                gated_size, eps=PROJECTOR_NORM_EPSILON
            )
            self.ln_post: RMSNorm | nn.Identity = nn.Identity()
        else:
            self.ln_mid = nn.Identity()
            self.ln_post = RMSNorm(output_size, eps=PROJECTOR_NORM_EPSILON)

    def forward(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        """Audio-token embeddings of one chunk's encoder frames, one per stack_factor frames."""
        frame_count, channels = encoder_frames.shape
        padding_frames = -frame_count % self.stack_factor
        stacked = F.pad(encoder_frames, (0, 0, 0, padding_frames)).reshape(
            (frame_count + padding_frames) // self.stack_factor,
            channels * self.stack_factor,
        )
        hidden_states, _ = self.linear_1(self.ln_pre(stacked))
        hidden_states = self.ln_mid(self.act(hidden_states))
        hidden_states, _ = self.linear_2(hidden_states)
        return self.ln_post(hidden_states)


class HybridLanguageModel(nn.Module):
    """The Qwen3.5 backbone of Sophon-Realtime v2 with its output head: SGLang's Qwen3_5ForCausalLM is the decoder alone."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3_5ForCausalLM(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.model.get_input_embeddings()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        decoder_weights: list[tuple[str, torch.Tensor]] = []
        for name, weight in weights:
            if name.startswith("lm_head."):
                parameter = self.lm_head.weight
                getattr(parameter, "weight_loader", default_weight_loader)(
                    parameter, weight
                )
            else:
                decoder_weights.append((name.removeprefix("model."), weight))
        self.model.load_weights(decoder_weights)


class DuplexJevForConditionalGeneration(nn.Module):
    def __init__(
        self,
        config: DuplexJevConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.audio_tower = DuplexJevAudioTower(
            audio_encoder_config(config.audio_config)
        )
        self.multi_modal_projector = DuplexJevProjector(
            config, quant_config, prefix=add_prefix("multi_modal_projector", prefix)
        )
        if isinstance(config.text_config, Qwen3_5TextConfig):
            backbone: type[Qwen3ForCausalLM] | type[HybridLanguageModel] = (
                HybridLanguageModel
            )
        else:
            backbone = Qwen3ForCausalLM
        rope = (
            getattr(config.text_config, "rope_parameters", None)
            or getattr(config.text_config, "rope_scaling", None)
            or {}
        )
        # note (BKtensor): the Qwen3.5 backbone rotates by (t, h, w) positions: the runner hands every model
        # 1-D positions, and a model that rotates by sections takes the multimodal ones itself (as Qwen3-VL does).
        self.is_mrope_enabled = "mrope_section" in rope
        self.language_model = backbone(
            config.text_config,
            quant_config,
            prefix=add_prefix("language_model", prefix),
        )
        if config.vision_config:
            self.visual: Qwen3VLMoeVisionModel | None = Qwen3VLMoeVisionModel(
                Qwen3_5VisionConfig(**config.vision_config),
                quant_config=None,
                norm_eps=getattr(config.text_config, "rms_norm_eps", 1e-6),
                prefix=add_prefix("visual", prefix),
            )
        else:
            self.visual = None
        self.padding_pattern = MultiModalityDataPaddingPatternMultimodalTokens()

    def pad_input_ids(
        self, input_ids: list[int], mm_inputs: MultimodalInputs
    ) -> list[int]:
        return self.padding_pattern.pad_input_tokens(input_ids, mm_inputs)

    def embed_audio_chunks(
        self, features: torch.Tensor, mel_lengths: list[int], token_lengths: list[int]
    ) -> torch.Tensor:
        """Audio-token embeddings of one clip's chunks, token_lengths[i] for chunk i."""
        tower = self.audio_tower
        device = next(tower.parameters()).device
        mel_lengths_tensor = torch.tensor(mel_lengths, dtype=torch.long, device=device)
        packed_mel = torch.cat(
            [features[i, :, :frames] for i, frames in enumerate(mel_lengths)], dim=-1
        ).to(device=device, dtype=tower.dtype)
        hidden_states = tower(
            packed_mel, feature_lens=mel_lengths_tensor
        ).last_hidden_state
        # note (BKtensor): the eager encoder keeps a batch dimension of one
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        encoder_frames = encoder_output_lengths(
            mel_lengths_tensor.cpu(), 2 * tower.n_window
        ).tolist()
        embeddings: list[torch.Tensor] = []
        for chunk_frames, chunk_tokens in zip(
            hidden_states.split(encoder_frames, dim=0), token_lengths
        ):
            chunk_embeddings = self.multi_modal_projector(chunk_frames)
            missing_tokens = max(0, chunk_tokens - chunk_embeddings.shape[0])
            chunk_embeddings = F.pad(chunk_embeddings, (0, 0, 0, missing_tokens))
            embeddings.append(chunk_embeddings[:chunk_tokens])
        return torch.cat(embeddings)

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return torch.cat(
            [
                self.embed_audio_chunks(
                    item.feature,
                    item.model_specific_data["mel_lengths"],
                    item.model_specific_data["token_lengths"],
                )
                for item in items
            ]
        )

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        """Image-token embeddings: the vision tower's patches merged by spatial_merge_size squared."""
        assert self.visual is not None
        pixel_values = torch.cat([item.feature for item in items]).to(
            device=self.visual.device, dtype=self.visual.dtype
        )
        grid_thw = torch.cat(
            [item.model_specific_data["image_grid_thw"] for item in items]
        ).to(self.visual.device)
        return self.visual(pixel_values, grid_thw=grid_thw)

    @property
    def lm_head(self) -> ParallelLMHead:
        return self.language_model.lm_head

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.language_model.get_input_embeddings()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: object,
    ) -> torch.Tensor:
        if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        else:
            pass
        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            data_embedding_funcs={
                Modality.AUDIO: self.get_audio_feature,
                Modality.IMAGE: self.get_image_feature,
            },
            positions=positions,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        parameters = dict(self.named_parameters(remove_duplicate=False))
        language_model_weights: list[tuple[str, torch.Tensor]] = []
        for name, weight in weights:
            if name.startswith(LANGUAGE_MODEL_PREFIX):
                language_model_weights.append(
                    (name.removeprefix(LANGUAGE_MODEL_PREFIX), weight)
                )
            elif name.startswith(AUDIO_TOWER_PREFIX):
                self.load_audio_tower_weight(parameters, name, weight)
            elif name.startswith(PROJECTOR_PREFIX):
                parameter = parameters[name]
                loader = getattr(parameter, "weight_loader", default_weight_loader)
                loader(parameter, weight)
            else:
                raise KeyError(f"unexpected checkpoint weight {name}")
        self.language_model.load_weights(language_model_weights)
        if self.visual is not None and self.config.vision_weights:
            self.load_vision_weights(parameters, self.config.vision_weights)
        else:
            pass

    def load_vision_weights(
        self, parameters: dict[str, nn.Parameter], path: str
    ) -> None:
        """The vision tower from its own file, in Qwen3.5 checkpoint names (model.visual.*)."""
        for name, weight in safetensors_weights_iterator([path]):
            name = name.replace(VISION_PREFIX, "visual.").replace(
                "attn.qkv.", "attn.qkv_proj."
            )
            parameter = parameters[name]
            getattr(parameter, "weight_loader", default_weight_loader)(
                parameter, weight
            )

    def load_audio_tower_weight(
        self,
        parameters: dict[str, nn.Parameter],
        name: str,
        weight: torch.Tensor,
    ) -> None:
        name = name.replace("out_proj", "proj")
        for parameter_name, weight_name, shard in STACKED_ATTENTION_WEIGHTS:
            if weight_name in name:
                parameter = parameters[name.replace(weight_name, parameter_name)]
                parameter.weight_loader(parameter, weight, shard)
                return
            else:
                pass
        parameter = parameters[name]
        getattr(parameter, "weight_loader", default_weight_loader)(parameter, weight)


class DuplexJevHybridForConditionalGeneration(DuplexJevForConditionalGeneration):
    """The architecture name the Sophon-Realtime v2 (Qwen3.5 backbone) checkpoint declares; the same model."""


EntryClass = [
    DuplexJevForConditionalGeneration,
    DuplexJevHybridForConditionalGeneration,
]
